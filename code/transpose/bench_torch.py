"""矩阵转置的 PyTorch 对照组：8192×8192 FP32，y.copy_(x.t())，即把转置视图拷成连续内存。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import torch  # noqa: E402
from bench_util import gbps, header, rel_err, time_ms, uniform, dev  # noqa: E402,F401

M = N = 8192
x = uniform((M, N), -1, 1, 71)
y = torch.empty(N, M, device=dev)
header()
fn = lambda: y.copy_(x.t())  # noqa: E731
fn()
err = (y - x.t()).abs().max().item()
t = time_ms(fn)
print(f"transpose {M}x{N}  y.copy_(x.t()) {t * 1e3:.1f} us {gbps(2.0 * 4 * M * N, t):.0f} GB/s  err {err:.1e}")
