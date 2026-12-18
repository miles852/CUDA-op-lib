"""RMSNorm 的 PyTorch 对照组：16384×4096 FP32，torch.nn.functional.rms_norm（CUDA 上是一个融合 kernel）。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import torch  # noqa: E402
from bench_util import gbps, header, rel_err, time_ms, uniform, dev  # noqa: E402,F401
import torch.nn.functional as F  # noqa: E402

R, C, eps = 16384, 4096, 1e-6
x, w = uniform((R, C), -2, 2, 51), uniform((C,), 0.5, 1.5, 52)
header()
fn = lambda: F.rms_norm(x, (C,), w, eps)  # noqa: E731  没有 out= 版本，输出由缓存分配器复用
y = fn()
xd = x.double()
ref = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + eps) * w.double()
t = time_ms(fn)
print(f"rmsnorm {R}x{C}  F.rms_norm {t * 1e3:.1f} us {gbps(4.0 * (2.0 * R * C + C), t):.0f} GB/s  err {rel_err(y, ref):.1e}")
