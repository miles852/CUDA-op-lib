"""INT8 权重 GEMV 的 PyTorch 对照组：torch._weight_int8pack_mm（int8 权重 + 按输出通道 scale）。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import torch  # noqa: E402
from bench_util import gbps, header, rel_err, time_ms, uniform, dev  # noqa: E402,F401


M = N = 8192
W, x = uniform((M, N), -1, 1, 41), uniform((1, N), -1, 1, 42)
# 和 gemv_int8.cu 相同的逐行对称量化：scale = max|w| / 127，round 后截到 [-127, 127]
scale = W.abs().amax(dim=1) / 127
q = torch.clamp(torch.round(W / scale[:, None]), -127, 127).to(torch.int8)
ref = x.double() @ (q.double() * scale.double()[:, None]).T
header()
fn = lambda: torch._weight_int8pack_mm(x, q, scale)  # noqa: E731
y = fn()
t = time_ms(fn)
nbytes = M * N * 1.0 + (N + 2.0 * M) * 4
print(f"gemv_int8 {M}x{N}  torch._weight_int8pack_mm {t * 1e3:.1f} us {gbps(nbytes, t):.0f} GB/s  err {rel_err(y, ref):.1e}")
