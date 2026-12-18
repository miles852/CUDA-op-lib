#include "../common/common.cuh"

constexpr float EPS = 1e-6f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for(int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__device__ float block_sum(float v, float* buf) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if(lane == 0) buf[wid] = v;
    __syncthreads();
    v = lane < nw? buf[lane]: 0.f;
    return warp_sum(v);
}

__global__ void rmsnorm_2pass(const float* __restrict__ x, const float* __restrict__ w,
                              float* __restrict__ y, int cols) {
    __shared__ float buf[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    float* yr = y + (size_t)blockIdx.x * cols;
    float ss = 0.f;
    for(int c = threadIdx.x; c < cols; c += blockDim.x) ss += xr[c] * xr[c];
    float inv = rsqrtf(block_sum(ss, buf) / cols + EPS);
    for(int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = xr[c] * w[c] * inv;    
}

__global__ void rmsnorm_2pass_vec(const float* __restrict__ x, const float* __restrict__ w,
                                  float* __restrict__ y, int cols) {
    __shared__ float buf[32];
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)blockIdx.x * cols);
    const float4* wr = reinterpret_cast<const float4*>(w);
    float4* yr = reinterpret_cast<float4*>(y + (size_t)blockIdx.x * cols);
    float ss = 0.f;
    int n4 = cols / 4;
    for(int c = threadIdx.x; c < n4; c += blockDim.x) {
        float4 v = xr[c];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float inv = rsqrtf(block_sum(ss, buf) / cols + EPS);
    for(int c = threadIdx.x; c < n4; c += blockDim.x) {
        float4 x4 = xr[c], w4 = wr[c];
        yr[c] = make_float4(x4.x * inv * w4.x, x4.y * inv * w4.y, x4.z * inv * w4.z, x4.w * inv * w4.w);
    }
}

template<int V>
__global__ void rmsnorm_reg(const float* __restrict__ x, const float* __restrict__ w,
                            float* __restrict__ y, int cols) {
    __shared__ float buf[32];
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t)blockIdx.x * cols);
    const float4* wr = reinterpret_cast<const float4*>(w);
    float4* yr = reinterpret_cast<float4*>(y + (size_t)blockIdx.x * cols);
    float ss = 0.f;
    float4 v[V];
    int n4 = cols / 4;
#pragma unroll
    for(int k = 0; k < V; k++) {
        int i = threadIdx.x + k * blockDim.x;
        v[k] = i < n4 ? xr[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        ss += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w; 
    }
    float inv = rsqrtf(block_sum(ss, buf) / cols + EPS);
#pragma unroll
    for(int k = 0; k < V; k++) {
        int i = threadIdx.x + k * blockDim.x;
        if(i < n4) {
            float4 g = wr[i];
            yr[i] = make_float4(v[k].x * g.x * inv, v[k].y * g.y * inv, v[k].z * g.z * inv, v[k].w * g.w * inv);
        }
    }
}

// ======================= 主机端：CPU 参考、main =======================
static void rmsnorm_cpu(const float* x, const float* w, float* y, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + (size_t)r * cols;
    double ss = 0;
    for (int j = 0; j < cols; ++j) ss += (double)xr[j] * xr[j];
    double inv = 1.0 / std::sqrt(ss / cols + EPS);
    for (int j = 0; j < cols; ++j) y[(size_t)r * cols + j] = (float)(xr[j] * inv * w[j]);
  }
}

int main(int argc, char** argv) {
  std::string mode = run_mode(argc, argv);
  // 16384×4096 测带宽（LLaMA-7B 的 hidden=4096）；37×1023 走标量版（列数不是 4 的倍数）；64×8192 测 V=8
  for (auto shape : std::vector<std::pair<int, int>>{{16384, 4096}, {37, 1023}, {64, 8192}}) {
    int R = shape.first, C = shape.second;
    std::vector<float> hx((size_t)R * C), hw(C), ref(hx.size());
    fill_rand(hx, -2, 2, 51);
    fill_rand(hw, 0.5f, 1.5f, 52);
    rmsnorm_cpu(hx.data(), hw.data(), ref.data(), R, C);
    DevBuf<float> x(hx), w(hw), y(hx.size());
    auto k1 = [&] { rmsnorm_2pass<<<R, 256>>>(x.d, w.d, y.d, C); };
    auto k2 = [&] { rmsnorm_2pass_vec<<<R, 256>>>(x.d, w.d, y.d, C); };
    auto k3 = [&] {
      if (C <= 4096) rmsnorm_reg<4><<<R, 256>>>(x.d, w.d, y.d, C);   // 256 线程 × 4 个 float4 = 4096 列
      else rmsnorm_reg<8><<<R, 256>>>(x.d, w.d, y.d, C);             // 最多 8192 列
    };

    k1();
    printf("rmsnorm R=%d C=%d  err 2pass %.2e", R, C, rel_err(y.down(), ref));
    if (C % 4 == 0) {
      k2();
      printf(" 2pass_vec %.2e", rel_err(y.down(), ref));
      k3();
      printf(" reg %.2e\n", rel_err(y.down(), ref));
    } else {
      printf(" vec/reg skip (C %% 4 != 0)\n");
    }

    if (mode != "check" && R == 16384) {
      double bytes = 4.0 * (2.0 * R * C + C);  // 理想情况：读一遍 x 和 w、写一遍 y
      float t1 = time_kernel(k1), t2 = time_kernel(k2), t3 = time_kernel(k3);
      printf("  2pass %.1f us %.0f GB/s | 2pass_vec %.1f us %.0f GB/s | reg %.1f us %.0f GB/s\n",
             t1 * 1e3, gbps(bytes, t1), t2 * 1e3, gbps(bytes, t2), t3 * 1e3, gbps(bytes, t3));
    }
  }
  return 0;
}
