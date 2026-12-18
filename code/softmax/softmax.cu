#include "../common/common.cuh"
#include <cfloat>

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for(int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for(int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}

template <bool IS_MAX>
__device__ float block_reduce(float v, float* buf) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = IS_MAX? warp_max(v): warp_sum(v);
    __syncthreads();
    if(lane == 0) buf[wid]  = v;
    __syncthreads();
    float init = IS_MAX? -FLT_MAX: 0.f;
    v = (lane < nw)? buf[lane]: init;
    return IS_MAX? warp_max(v): warp_sum(v);
}

__global__ void softmax_3pass(const float* __restrict__ x, float* __restrict__ y, int cols) {
    __shared__ float buf[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;
    float m = -FLT_MAX;
    for(int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, xr[c]);
    m = block_reduce<true>(m, buf);
    float s = 0.f;
    for(int c = threadIdx.x; c < cols; c += blockDim.x) s += expf(xr[c] - m);
    s = block_reduce<false>(s, buf);
    float inv = 1.f / s;
    for(int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = expf(xr[c] - m) * inv;
}

__device__ __forceinline__ void ms_merge(float& m ,float& s, float m2, float s2) {
    float mn = fmaxf(m, m2);
    s = s * expf(m - mn) + s2 * expf(m2 - mn);
    m = mn;
}

__global__ void softmax_online(const float* __restrict__ x, float* __restrict__ y, int cols) {
    __shared__ float bm[32], bs[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;
    float m = -FLT_MAX, s = 0.f;
    for(int c = threadIdx.x; c < cols; c += blockDim.x) {
        float mn = fmaxf(xr[c], m);
        s = s * expf(m - mn) + expf(xr[c] - mn);
        m = mn;
    }
#pragma unroll
    for(int o = 16; o > 0; o >>= 1) {
        ms_merge(m, s, __shfl_xor_sync(0xffffffff, m, o), __shfl_xor_sync(0xffffffff, s, o));
    }
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if(lane == 0) bm[wid] = m, bs[wid] = s;
    __syncthreads();
    m = lane < nw? bm[lane] : -FLT_MAX;
    s = lane < nw? bs[lane] : 0.f;
#pragma unroll
    for(int o = 16; o > 0; o >>= 1) {
        ms_merge(m, s, __shfl_xor_sync(0xffffffff, m, o), __shfl_xor_sync(0xffffffff, s, o));
    }
    float inv = 1.f / s;
    for(int c = threadIdx.x; c < cols; c += blockDim.x) {
        yr[c] = expf(xr[c] - m) * inv;
    }
}

template <int V>
__global__ void softmax_reg(const float* __restrict__ x, float* __restrict__ y, int cols) {
    __shared__ float buf[32];
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)blockIdx.x * cols);
    float4* yr = reinterpret_cast<float4*>(y + (size_t)blockIdx.x * cols);
    float4 v[V];
    float m = -FLT_MAX;
    int n4 = cols / 4;
#pragma unroll
    for(int k = 0; k < V; k++) {
        int c = threadIdx.x + k * blockDim.x;
        v[k] = c < n4? xr[c] : make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX);
        m = fmaxf(fmaxf(fmaxf(v[k].x, v[k].y), fmaxf(v[k].z, v[k].w)), m);
    }
    m = block_reduce<true>(m, buf);
    float s = 0.f;
#pragma unroll
    for(int k = 0; k < V; k++) {
        int c = threadIdx.x + k * blockDim.x;
        if(c < n4) {
            s += expf(v[k].x - m) + expf(v[k].y - m) + expf(v[k].z - m) + expf(v[k].w - m);
        }
    }
    s = block_reduce<false>(s, buf);
    float inv = 1.f / s;
#pragma unroll
    for(int k = 0; k < V; k++) {
        int c = threadIdx.x + k * blockDim.x;
        if(c < n4) {
            yr[c] = make_float4(expf(v[k].x - m) * inv, expf(v[k].y - m) * inv, expf(v[k].z - m) * inv, expf(v[k].w - m) * inv);
        }
    }
}

// ======================= 主机端：CPU 参考、main =======================
static void softmax_cpu(const float* x, float* y, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + (size_t)r * cols;
    float* yr = y + (size_t)r * cols;
    double m = -1e300, s = 0;
    for (int j = 0; j < cols; ++j) m = std::max(m, (double)xr[j]);
    for (int j = 0; j < cols; ++j) s += std::exp(xr[j] - m);
    for (int j = 0; j < cols; ++j) yr[j] = (float)(std::exp(xr[j] - m) / s);
  }
}

int main(int argc, char** argv) {
  std::string mode = run_mode(argc, argv);
  // 16384×4096 用来测带宽；64 行的两组每行塞一个 1000 的大 logit，检查数值稳定性
  for (auto shape : std::vector<std::pair<int, int>>{{16384, 4096}, {64, 1000}, {64, 4096}}) {
    int R = shape.first, C = shape.second;
    std::vector<float> hx((size_t)R * C), ref(hx.size());
    fill_rand(hx, -10, 10, 5);
    if (R == 64)
      for (int r = 0; r < R; ++r) hx[(size_t)r * C + r % C] = 1000.f;
    softmax_cpu(hx.data(), ref.data(), R, C);
    DevBuf<float> x(hx), y(hx.size());
    auto k3 = [&] { softmax_3pass<<<R, 256>>>(x.d, y.d, C); };
    auto ko = [&] { softmax_online<<<R, 256>>>(x.d, y.d, C); };
    auto kr = [&] { softmax_reg<4><<<R, 256>>>(x.d, y.d, C); };  // 256 线程 × 4 个 float4 = 最多 4096 列

    k3();
    double e3 = rel_err(y.down(), ref);
    ko();
    double eo = rel_err(y.down(), ref);
    printf("softmax R=%d C=%d  err 3pass %.2e online %.2e", R, C, e3, eo);
    if (C % 4 == 0 && C <= 4096) {
      kr();
      printf(" reg %.2e", rel_err(y.down(), ref));
    } else {
      printf(" reg skip");
    }
    // FP32 的 exp 在 x > 88.7 左右就溢出成 inf，没减 max 的实现在 1000 这一列会得到 inf / inf = NaN
    bool nan = false;
    for (float v : y.down()) nan |= std::isnan(v);
    printf(" nan=%d\n", nan);

    if (mode != "check" && R == 16384) {
      double bytes = 4.0 * 2.0 * R * C;  // 理想情况：读一遍 x、写一遍 y
      float t3 = time_kernel(k3), to = time_kernel(ko), tr = time_kernel(kr);
      printf("  3pass %.1f us %.0f GB/s | online %.1f us %.0f GB/s | reg %.1f us %.0f GB/s\n",
             t3 * 1e3, gbps(bytes, t3), to * 1e3, gbps(bytes, to), tr * 1e3, gbps(bytes, tr));
    }
  }
  return 0;
}
