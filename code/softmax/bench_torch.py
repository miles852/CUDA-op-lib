"""Softmax 的 PyTorch 对照组：16384×4096 FP32，按行 torch.softmax。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import torch  # noqa: E402
from bench_util import gbps, header, rel_err, time_ms, uniform, dev  # noqa: E402,F401


R, C = 16384, 4096
x = uniform((R, C), -10, 10, 5)
y = torch.empty_like(x)
header()
torch.softmax(x, dim=-1, out=y)
t = time_ms(lambda: torch.softmax(x, dim=-1, out=y))
err = rel_err(y, torch.softmax(x.double(), dim=-1))
print(f"softmax {R}x{C}  torch.softmax {t * 1e3:.1f} us {gbps(4.0 * 2 * R * C, t):.0f} GB/s  err {err:.1e}")
