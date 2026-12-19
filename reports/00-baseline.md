- FP32理论峰值: 84.0 TFLOPS
- 理论带宽: 1TB/s 实测copy带宽: 0.899 TB/s
- 脊点: 84 FLOP/B

## Roofline
| 算子 | FLOPs | 最少字节 | I ( FLOP/B ) | 判定 |
| :--- | :--- | :--- | :--- | :--- |
| GEMV | 2MN | 4(MN + M + N) | 0.5 | 访存受限 |
| GEMM | 2MNK | 4(MK + KN + MN) | M=K=N=1024, 170.67 | 计算受限 |
| ADD BIAS | MN | 4(MN + N + MN) | 0.125 | 访存受限 |
| softmax | 3N | 16N | 0.1875 | 访存受限 |
| RMSNorm | 2N | 4(N + N + N) | 1 / 12 | 访存受限 |
| reduce | N - 1 | 4N | 0.25| 访存受限 |
| transpose | 0 | 8MN | 0 | 访存受限 |