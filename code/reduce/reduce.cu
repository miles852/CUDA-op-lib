#include <cub/cub.cuh>
#include "../common/common.cuh"

__device__ __forceinline__ float warp_sum(float v) {
    for(int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

__global__ void reduce_atomic(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockDim.x * blockIdx.x + threadIdx.x;
    if(i < n) atomicAdd(out, x[i]);
}

template<int BS>
__global__ void reduce_smem(const float* __restrict x, float* __restrict__ part, size_t n) {
    __shared__ float buf[BS];
    size_t i = (size_t)blockIdx.x * BS + threadIdx.x;
    buf[threadIdx.x] = i < n ? x[i] : 0.f;
    __syncthreads();
    for(int stride = BS / 2; stride > 0; stride >>= 1) {
        if(threadIdx.x < stride) {
            buf[threadIdx.x] += buf[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if(threadIdx.x == 0) part[blockIdx.x] = buf[0];
}

__device__ __forceinline__ float block_sum(float v, float* buf) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, uw = blockDim.x >> 5;
    v = warp_sum(v);
    if(lane == 0) buf[wid] = v;
    __syncthreads();
    if(wid == 0) v = warp_sum(lane < uw ? buf[lane] : 0.f);
    return v;
}

__global__ void reduce_shfl_atomic(const float* __restrict__ x, float* __restrict__ out, size_t n) {
    __shared__ float buf[32];
    float acc = 0.f;
    size_t i = (size_t)blockDim.x * blockIdx.x + threadIdx.x;
    for(; i < n; i += (size_t)blockDim.x * gridDim.x) acc += x[i];
    acc = block_sum(acc, buf);
    if(threadIdx.x == 0) atomicAdd(out, acc);
}

template<int U>
__global__ void reduce_vec_part(const float* __restrict__ x, float* __restrict__ part, size_t n) {
    __shared__ float buf[32];
    const float4* x4 = reinterpret_cast<const float4*>(x);
    size_t n4 = n / 4, stride = (size_t)blockDim.x * gridDim.x, tid = (size_t)blockDim.x * blockIdx.x + threadIdx.x;
    float a[U] = {};
    size_t i = tid;
    for(; i + (U - 1) * stride < n4; i += stride * U) {
        float4 v[U];
#pragma unroll
        for(int u = 0; u < U; u++) v[u] = x4[i + u * stride];
#pragma unroll
        for(int u = 0; u < U; u++) a[u] += v[u].x + v[u].y + v[u].z + v[u].w;

    }
    for(; i < n4; i += stride) {
        float4 v = x4[i];
        a[0] += v.x + v.y + v.z + v.w;
    }
    for(size_t j = n4 * 4 + tid; j < n ; j += stride) a[0] += x[j];
    float acc = 0.f;
#pragma unroll
    for(int u = 0; u < U; u++) acc += a[u];
    acc = block_sum(acc, buf);
    if(threadIdx.x == 0) part[blockIdx.x] = acc;
}

__global__ void reduce_final(const float* __restrict__ part, float* __restrict__ out, int n) {
    __shared__ float buf[32];
    float acc = 0.f;
    for(int i = threadIdx.x; i < n; i += blockDim.x) acc += part[i];
    acc = block_sum(acc, buf);
    if(threadIdx.x == 0) *out = acc;
}

// ======================= 主机端：main（正确性 + 性能，对照 CUB） =======================
int main(int argc, char** argv) {
  std::string mode = run_mode(argc, argv);
  int sms = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  // 2^26 测带宽；2^20 + 37 检查不是 4 的倍数、也不是 block 大小倍数的尾部
  for (size_t n : {(size_t)1 << 26, ((size_t)1 << 20) + 37}) {
    std::vector<float> hx(n);
    fill_rand(hx, -1, 1, 61);
    double ref = 0, sabs = 0;
    for (float v : hx) { ref += v; sabs += std::fabs(v); }
    DevBuf<float> x(hx), out(1);
    const int BS = 256, grid_s = (int)((n + BS - 1) / BS), grid_3 = sms * 4, grid_4 = sms * 8;  // 每个 SM 4 / 8 个 block
    DevBuf<float> part(std::max(grid_s, grid_4));  // 部分和数组，按最多的那个版本分配
    // CUB 的两步用法：先传 nullptr 查询需要的临时显存大小，分配好之后再真正计算
    size_t cub_bytes = 0;
    cub::DeviceReduce::Sum(nullptr, cub_bytes, x.d, out.d, (int)n);
    DevBuf<char> cub_tmp(cub_bytes);

    // v0 / v2 用 atomicAdd 往 out 上累加，每次运行前要先清零；清零也算进计时
    auto v0 = [&] { cudaMemsetAsync(out.d, 0, 4); reduce_atomic<<<grid_s, BS>>>(x.d, out.d, n); };
    // v1 每个元素一个线程，2^26 / 256 = 262144 个部分和，再用一个 1024 线程的 block 加起来
    auto v1 = [&] { reduce_smem<BS><<<grid_s, BS>>>(x.d, part.d, n); reduce_final<<<1, 1024>>>(part.d, out.d, grid_s); };
    auto v2 = [&] { cudaMemsetAsync(out.d, 0, 4); reduce_shfl_atomic<<<sms * 4, BS>>>(x.d, out.d, n); };
    // v3 / v4 只有 SM 数 × 4 / × 8 个部分和，第二段的开销可以忽略
    auto v3 = [&] { reduce_vec_part<1><<<grid_3, BS>>>(x.d, part.d, n); reduce_final<<<1, 1024>>>(part.d, out.d, grid_3); };
    auto v4 = [&] { reduce_vec_part<2><<<grid_4, BS>>>(x.d, part.d, n); reduce_final<<<1, 1024>>>(part.d, out.d, grid_4); };
    auto vc = [&] { cub::DeviceReduce::Sum(cub_tmp.d, cub_bytes, x.d, out.d, (int)n); };
    auto err = [&] { return std::fabs(out.down()[0] - ref) / sabs; };

    printf("reduce n=%zu  err", n);
    for (auto& p : std::vector<std::pair<const char*, std::function<void()>>>{
             {"atomic", v0}, {"smem", v1}, {"shfl_atomic", v2}, {"vec_2stage", v3}, {"vec_unroll2", v4}, {"cub", vc}}) {
      p.second();
      printf(" %s %.1e", p.first, err());
    }
    printf("\n");
    if (mode != "check" && n == (size_t)1 << 26) {
      double bytes = 4.0 * n;
      float t0 = time_kernel(v0, 1, 5);  // 一次要 100 ms 以上，只跑 5 次
      float t1 = time_kernel(v1), t2 = time_kernel(v2), t3 = time_kernel(v3), t4 = time_kernel(v4), tc = time_kernel(vc);
      printf("  atomic %.1f us %.0f GB/s | smem %.1f us %.0f GB/s | shfl_atomic %.1f us %.0f GB/s\n",
             t0 * 1e3, gbps(bytes, t0), t1 * 1e3, gbps(bytes, t1), t2 * 1e3, gbps(bytes, t2));
      printf("  vec_2stage %.1f us %.0f GB/s | vec_unroll2 %.1f us %.0f GB/s | cub %.1f us %.0f GB/s\n",
             t3 * 1e3, gbps(bytes, t3), t4 * 1e3, gbps(bytes, t4), tc * 1e3, gbps(bytes, tc));
    }
  }
  return 0;
}
