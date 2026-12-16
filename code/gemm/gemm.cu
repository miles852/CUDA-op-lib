#include "../common/common.cuh"

__global__ void gemm_v0(const float* __restrict__ A, const float* __restrict__ B,
                        float* __restrict__ C, int M, int N, int K) {
    int r = blockDim.y * blockIdx.y + threadIdx.y;
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    if(r >= M || c >= N) return;
    float acc = 0.f;
    for(int k = 0; k < K; ++k) {
        acc += A[(size_t)r * K + k] * B[(size_t)k * N + c];
    }
    C[(size_t)r * N + c] = acc;
}

