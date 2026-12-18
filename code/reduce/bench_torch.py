"""全局求和的 PyTorch 对照组：2^26 个 FP32，torch.sum。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import torch  # noqa: E402
from bench_util import gbps, header, rel_err, time_ms, uniform, dev  # noqa: E402,F401

n = 1 << 26
x = uniform((n,), -1, 1, 61)
header()
fn = lambda: torch.sum(x)  # noqa: E731
s = fn()
xd = x.double()
err = abs(s.item() - xd.sum().item()) / xd.abs().sum().item()
t = time_ms(fn)
print(f"reduce n={n}  torch.sum {t * 1e3:.1f} us {gbps(4.0 * n, t):.0f} GB/s  err {err:.1e}")
