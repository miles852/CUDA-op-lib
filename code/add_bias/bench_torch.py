import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import torch  # noqa: E402
from bench_util import gbps, header, rel_err, time_ms, uniform, dev  # noqa: E402,F401

M = N = 8192
x, b = uniform((M, N), -1, 1, 3), uniform((N,), -1, 1, 4)
y = torch.empty_like(x)
header()
torch.add(x, b, out=y)
t = time_ms(lambda: torch.add(x, b, out=y))
err = rel_err(y, x.double() + b.double())
print(f"add_bias {M}x{N}  torch.add {t * 1e3:.1f} us {gbps(4.0 * (2.0 * M * N + N), t):.0f} GB/s  err {err:.1e}")