#include "../common/common.cuh"

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for(int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__global__ void gemv_warp_row(const float* __restrict__ A, const float* __restrict__ x,
                              float* __restrict__ y, int M, int N) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if(r >= M) return;
    const float* Ar = A + (size_t)r * N;
    float acc = 0.f;
    if((N & 3) == 0) {
        const float4* a4 = reinterpret_cast<const float4*>(Ar);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for(int j = lane; j < N / 4; j += 32) {
            float4 a = a4[j], b = x4[j];
            acc += a.x * b.x + a.w * b.w + a.y * b.y + a.z * b.z; 
        }
    } else {
        for(int j = lane; j < N; j += 32) acc += Ar[j] * x[j];
    }
    acc = warp_sum(acc);
    if(lane == 0) y[r] = acc;
}

__global__ void gemv_int8_warp(const int8_t* __restrict__ W, const float* __restrict__ scale,
                               const float* __restrict__ x, float* __restrict__ y, int M, int N) {
    int r = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if(r >= M) return;
    float acc = 0.f;
    const int8_t* Wr = W + (size_t)r * N;
    const int4* W16 = reinterpret_cast<const int4*>(Wr);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for(int j = lane; j < N / 16; j += 32) {
        int4 p = W16[j];
        const int8_t* q = reinterpret_cast<const int8_t*>(&p);
#pragma unroll
        for(int u = 0; u < 4; u++) {
            float4 b = x4[j * 4 + u];
            acc += q[u * 4] * b.x + q[u * 4 + 1] * b.y + q[u * 4 + 2] * b.z + q[u * 4 + 3] * b.w;
        }
    }
    acc = warp_sum(acc);
    if(lane == 0) y[r] = scale[r] * acc;
}

template <int R>
__global__ void gemv_int8_warp_r(const int8_t* __restrict__ W, const float* __restrict__ scale, 
                                 const float* __restrict__ x, float* __restrict__ y, int M, int N) {
    int r0 = (blockDim.x * blockIdx.x + threadIdx.x) / 32 * R;
    int lane = threadIdx.x % 32;
    if(r0 >= M) return;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[R] = {};
    for(int j = lane; j < N / 16; j += 32) {
        float4 xv[4] = {};
#pragma unroll
        for(int u = 0; u < 4; u++) xv[u] = x4[j * 4 + u];
#pragma unroll
        for(int rr = 0; rr < R; ++rr) {
            const int4 p = reinterpret_cast<const int4*>(W + (size_t)(r0 + rr) * N)[j];
            const int8_t* q = reinterpret_cast<const int8_t*>(&p);
#pragma unroll
            for(int u = 0; u < 4; ++u) 
                acc[rr] += xv[u].x * q[u * 4] + xv[u].y * q[u * 4 + 1] + xv[u].z * q[u * 4 + 2] + xv[u].w * q[u * 4 + 3]; 
        }
    }
#pragma unroll
    for(int rr = 0; rr < R; ++rr) {
        float v = warp_sum(acc[rr]);
        if(lane == 0) y[r0 + rr] = v * scale[r0 + rr];
    }
}

static void gemv_cpu(const float* A, const float* x, float* y, int M, int N) {
  for (int i = 0; i < M; ++i) {
    double acc = 0;
    for (int j = 0; j < N; ++j) acc += (double)A[(size_t)i * N + j] * x[j];
    y[i] = (float)acc;
  }
}

static void quantize_rows(const std::vector<float>& W, int M, int N, std::vector<int8_t>& q,
                          std::vector<float>& scale, std::vector<float>& dq) {
  for (int r = 0; r < M; ++r) {
    const float* w = W.data() + (size_t)r * N;
    float mx = 0;
    for (int j = 0; j < N; ++j) mx = std::max(mx, std::fabs(w[j]));
    scale[r] = mx / 127.f;  // 对称量化：零点为 0，绝对值最大的元素映射到 ±127
    for (int j = 0; j < N; ++j) {
      int v = (int)std::lround(w[j] / scale[r]);
      q[(size_t)r * N + j] = (int8_t)std::max(-127, std::min(127, v));  // 不用 -128，正负范围对称
      dq[(size_t)r * N + j] = q[(size_t)r * N + j] * scale[r];
    }
  }
}

int main(int argc, char** argv) {
  std::string mode = run_mode(argc, argv);
  int M = 8192, N = 8192;
  size_t n = (size_t)M * N;
  std::vector<float> hW(n), hx(N), hs(M), hdq(n), ref(M);
  std::vector<int8_t> hq(n);
  fill_rand(hW, -1, 1, 41);
  fill_rand(hx, -1, 1, 42);
  quantize_rows(hW, M, N, hq, hs, hdq);
  gemv_cpu(hdq.data(), hx.data(), ref.data(), M, N);  // 参考值用反量化后的权重算，只衡量 kernel 本身的误差

  DevBuf<float> W(hW), x(hx), s(hs), y(M);
  DevBuf<int8_t> Q(hq);
  // 一个 warp 一行：共 M 个 warp、M*32 个线程，每个 block 256 线程 = 8 行；4 rows/warp 版 warp 数降为 M/4
  int blocks = (M * 32 + 255) / 256;
  auto fp32 = [&] { gemv_warp_row<<<blocks, 256>>>(W.d, x.d, y.d, M, N); };
  auto int8 = [&] { gemv_int8_warp<<<blocks, 256>>>(Q.d, s.d, x.d, y.d, M, N); };
  auto int8r = [&] { gemv_int8_warp_r<4><<<(M / 4 * 32 + 255) / 256, 256>>>(Q.d, s.d, x.d, y.d, M, N); };

  int8();
  double e8 = rel_err(y.down(), ref);
  int8r();
  double e8r = rel_err(y.down(), ref);
  printf("gemv_int8 %dx%d  err vs dequant ref: 1 row/warp %.1e, 4 rows/warp %.1e\n", M, N, e8, e8r);
  if (mode == "check") return 0;

  float t32 = time_kernel(fp32), t8 = time_kernel(int8), t8r = time_kernel(int8r);
  double b32 = n * 4.0 + (N + M) * 4.0;      // FP32 W + x + y
  double b8 = n * 1.0 + (N + 2.0 * M) * 4.0;  // int8 W + x + scale + y
  printf("  fp32 %.1f us %.0f GB/s | int8 %.1f us %.0f GB/s (%.2fx) | int8 4 rows/warp %.1f us %.0f GB/s (%.2fx)\n",
         t32 * 1e3, gbps(b32, t32), t8 * 1e3, gbps(b8, t8), t32 / t8, t8r * 1e3, gbps(b8, t8r), t32 / t8r);
  return 0;
}