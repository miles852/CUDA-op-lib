#include <cublas_v2.h>
#include "../common/common.cuh"

__global__ void transpose_naive(const float* __restrict__ A, float* __restrict__ B, int M, int N) {
    int c = blockDim.x * blockIdx.x + threadIdx.x, r = blockDim.y * blockIdx.y + threadIdx.y;
    if(c < N && r < M) B[(size_t)c * M + r] = A[(size_t)r * N + c];
}

template<int PAD>
__global__ void transpose_smem(const float* __restrict__ A, float* __restrict__ B, int M, int N) {
    constexpr int T = 32, R = 8;
    __shared__ float buf[T][T + PAD];
    int c = blockIdx.x * T + threadIdx.x, r0 = blockIdx.y * T;
#pragma unroll
    for(int k = threadIdx.y; k < T; k += R) {
        if(r0 + k < M && c < N) buf[k][threadIdx.x] = A[(size_t)N * (r0 + k) + c];
    }
    __syncthreads();
    int oc = blockIdx.y * T + threadIdx.x, or0 = blockIdx.x * T;
#pragma unroll
    for(int k = threadIdx.y; k < T; k += R) {
        if(oc < M && or0 + k < N) B[(size_t)M * (or0 + k) + oc] = buf[threadIdx.x][k];
    }
}

__global__ void transpose_vec(const float* __restrict__ A, float* __restrict__ B, int M, int N) {
  constexpr int T = 64;
  __shared__ float s[T][T + 1];
  int tx = threadIdx.x, ty = threadIdx.y;  // 16×16
  int r0 = blockIdx.y * T, c0 = blockIdx.x * T;  // tile 在 A 中的左上角
  // 阶段 1：线程 (tx, ty) 读 tile 的第 ty、ty+16、ty+32、ty+48 行，每行取第 tx*4 .. tx*4+3 列（一个 float4）。
  // 16 个 tx 正好覆盖一行 64 个 float
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int r = ty + k * 16;
    float4 v = *reinterpret_cast<const float4*>(&A[(size_t)(r0 + r) * N + c0 + tx * 4]);
    s[r][tx * 4 + 0] = v.x; s[r][tx * 4 + 1] = v.y; s[r][tx * 4 + 2] = v.z; s[r][tx * 4 + 3] = v.w;
  }
  __syncthreads();
  // 阶段 2：B 的 tile 左上角是 (c0, r0)。线程写 B 第 c0+r 行的第 r0+tx*4 .. +3 列，
  // 这 4 个值是 A 的第 tx*4 .. tx*4+3 行、第 r 列，即 shared 里同一列上下相邻的 4 个元素
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int r = ty + k * 16;  // B 这一 tile 里的行号 = A 的列号
    float4 v = make_float4(s[tx * 4 + 0][r], s[tx * 4 + 1][r], s[tx * 4 + 2][r], s[tx * 4 + 3][r]);
    *reinterpret_cast<float4*>(&B[(size_t)(c0 + r) * M + r0 + tx * 4]) = v;
  }
}

// ======================= 主机端：main（正确性 + 性能，对照 cublasSgeam） =======================
int main(int argc, char** argv) {
  std::string mode = run_mode(argc, argv);
  cublasHandle_t h;
  cublasCreate(&h);
  const float one = 1.f, zero = 0.f;
  // 8192×8192 测带宽；1000×777 检查不整除 tile 的边界（v3 跳过）；4096×8192 检查非方阵
  for (auto shape : std::vector<std::pair<int, int>>{{8192, 8192}, {1000, 777}, {4096, 8192}}) {
    int M = shape.first, N = shape.second;
    std::vector<float> hA((size_t)M * N), ref(hA.size());
    fill_rand(hA, -1, 1, 71);
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j) ref[(size_t)j * M + i] = hA[(size_t)i * N + j];
    DevBuf<float> A(hA), B(hA.size());
    dim3 g32((N + 31) / 32, (M + 31) / 32);  // v1 / v2：每个 block 一个 32×32 tile
    // v0 每个线程只搬一个元素，32×8 的 block 覆盖 32×8 的区域，grid 按 8 行切
    auto v0 = [&] { transpose_naive<<<dim3((N + 31) / 32, (M + 7) / 8), dim3(32, 8)>>>(A.d, B.d, M, N); };
    auto v1 = [&] { transpose_smem<0><<<g32, dim3(32, 8)>>>(A.d, B.d, M, N); };
    auto v2 = [&] { transpose_smem<1><<<g32, dim3(32, 8)>>>(A.d, B.d, M, N); };
    auto v3 = [&] { transpose_vec<<<dim3(N / 64, M / 64), dim3(16, 16)>>>(A.d, B.d, M, N); };
    // 行主序 A(M×N) 在 cuBLAS 看来是列主序 N×M 的 Aᵀ；要得到行主序 B(N×M) = 列主序 M×N 的 A，即 op(Aᵀ) = 转置
    auto vc = [&] { cublasSgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, &one, A.d, N, &zero, B.d, M, B.d, M); };

    printf("transpose %dx%d  err", M, N);
    for (auto& p : std::vector<std::pair<const char*, std::function<void()>>>{
             {"naive", v0}, {"smem", v1}, {"smem_pad", v2}, {"vec64", v3}, {"cublas_geam", vc}}) {
      if (std::string(p.first) == "vec64" && (M % 64 || N % 64)) { printf(" vec64 skip"); continue; }
      CUDA_CHECK(cudaMemset(B.d, 0, B.n * 4));  // 先清零，避免上一个版本的结果掩盖本版本漏写的位置
      p.second();
      printf(" %s %.1e", p.first, rel_err(B.down(), ref));
    }
    printf("\n");
    if (mode != "check" && M == 8192 && N == 8192) {
      double bytes = 2.0 * 4 * M * N;  // 读 A、写 B
      float t0 = time_kernel(v0), t1 = time_kernel(v1), t2 = time_kernel(v2), t3 = time_kernel(v3), tc = time_kernel(vc);
      printf("  naive %.1f us %.0f GB/s | smem %.1f us %.0f GB/s | smem_pad %.1f us %.0f GB/s | "
             "vec64 %.1f us %.0f GB/s | cublasSgeam %.1f us %.0f GB/s\n",
             t0 * 1e3, gbps(bytes, t0), t1 * 1e3, gbps(bytes, t1), t2 * 1e3, gbps(bytes, t2),
             t3 * 1e3, gbps(bytes, t3), tc * 1e3, gbps(bytes, tc));
    }
  }
  cublasDestroy(h);
  return 0;
}