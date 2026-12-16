#include "../common/common.cuh"

__global__ void add_bias_mod(const float* __restrict__ x, const float* __restrict__ b,
                             float* __restrict__ y, int M, int N) {
    size_t tid = (size_t)blockDim.x * blockIdx.x + threadIdx.x;
    for(size_t i = tid; i < (size_t)M * N; i += (size_t)blockDim.x * gridDim.x) {
        y[i] = x[i] + b[i % N];
    }
}

__global__ void add_bias_vec(const float* __restrict__ x, const float* __restrict__ b,
                             float* __restrict__ y, int M, int N) {
    int c4 = blockDim.x * blockIdx.x + threadIdx.x;
    if(c4 >= N / 4) return;
    float4 bb = reinterpret_cast<const float4*>(b)[c4];
    for(int r = blockIdx.y; r < M; r += gridDim.y) {
        size_t off = (size_t)r * (N / 4) + c4;
        float4 x4 = reinterpret_cast<const float4*>(x)[off];
        x4.x += bb.x, x4.y += bb.y, x4.z += bb.z; x4.w += bb.w;
        reinterpret_cast<float4*>(y)[off] = x4; 
    }
}

static void add_bias_cpu(const float* x, const float* b, float* y, int M, int N) {
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) y[(size_t)i * N + j] = x[(size_t)i * N + j] + b[j];
}

int main(int argc, char** argv) {
  std::string mode = run_mode(argc, argv);
  int sms = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  // 8192×8192 用来测带宽；37×1023 是不整齐的形状，只有 mod 版能跑
  for (auto shape : std::vector<std::pair<int, int>>{{8192, 8192}, {37, 1023}}) {
    int M = shape.first, N = shape.second;
    std::vector<float> hx((size_t)M * N), hb(N), ref(hx.size());
    fill_rand(hx, -1, 1, 3);
    fill_rand(hb, -1, 1, 4);
    add_bias_cpu(hx.data(), hb.data(), ref.data(), M, N);
    DevBuf<float> x(hx), b(hb), y(hx.size());
    // mod 版：一维 grid，SM 数 × 8 个 block，grid-stride 覆盖全部元素
    auto modk = [&] { add_bias_mod<<<sms * 8, 512>>>(x.d, b.d, y.d, M, N); };
    // vec 版：grid.x 覆盖 N/4 个 float4 列，grid.y 最多 4096 个 block 行，超出的行由 kernel 里的循环处理
    auto veck = [&] {
      dim3 grid((N / 4 + 255) / 256, std::min(M, 4096));
      add_bias_vec<<<grid, 256>>>(x.d, b.d, y.d, M, N);
    };

    modk();
    printf("add_bias M=%d N=%d  err mod %.2e", M, N, rel_err(y.down(), ref));
    if (N % 4 == 0) {
      veck();
      printf(" vec %.2e\n", rel_err(y.down(), ref));
    } else {
      printf(" vec skip (N %% 4 != 0)\n");
    }

    if (mode != "check" && M == 8192) {
      double bytes = 4.0 * (2.0 * M * N + N);  // 读 x、写 y、读 b
      float t0 = time_kernel(modk), t1 = time_kernel(veck);
      printf("  mod %.1f us %.0f GB/s | vec %.1f us %.0f GB/s\n",
             t0 * 1e3, gbps(bytes, t0), t1 * 1e3, gbps(bytes, t1));
    }
  }
  return 0;
}