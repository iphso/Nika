"""§13 speed: one stock ConvOperator (24->48->12) fwd+bwd at the training shape: eager vs whole-op fused, + tile sweep."""
import copy
import sys
import torch
import common  # noqa
from common import cuda_time
from nika import ConvOperator
import fusedop
from fusedop import swap_train_ops, OPTiles

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
B, H, W = 5, 270, 480
op = ConvOperator(24, 12, 48)
x = torch.randn(B, 24, H, W, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
t = torch.rand(B, device="cuda")
gy = torch.randn(B, 12, H, W, device="cuda").contiguous(memory_format=torch.channels_last)


def mk(T):
    m = copy.deepcopy(op)
    swap_train_ops(m, tiles=T)
    return m


def run(m):
    return cuda_time(lambda: m(x, t), iters=20, warmup=3), cuda_time(lambda: m(x, t).backward(gy), iters=20, warmup=3)


class X3(OPTiles):
    prec = "tf32x3"
    e = (1, 16, 4, 1)


for name, m in (("eager", op), ("fused tf32", mk(OPTiles)), ("fused tf32x3", mk(X3))):
    try:
        f, fb = run(m)
        print(f"{name:14} fwd {f:.3f}  fwd+bwd {fb:.3f} ms", flush=True)
    except Exception as e:  # noqa
        print(f"{name:14} {type(e).__name__}", flush=True)
from torch.profiler import profile, ProfilerActivity
m = mk(OPTiles)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(5):
        m(x, t).backward(gy)
    torch.cuda.synchronize()
for e in sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:12]:
    print(f"     {e.key[:70]:70} {e.device_time_total / 5 / 1e3:.3f} ms/iter")
if "sweep" not in sys.argv:
    sys.exit()
opts = [(2, 32, 4, 1), (2, 32, 8, 1), (1, 32, 8, 1), (2, 16, 8, 1), (2, 16, 4, 1), (1, 32, 4, 1), (4, 32, 8, 1), (1, 16, 4, 1),
        (8, 16, 8, 1), (2, 64, 8, 1), (2, 32, 4, 2)]
best = {}
for key, cand in [(k, opts) for k in "abcdef"] + [("nprog_per_sm", [1, 2, 4, 8])] + [("prec", ["tf32", "tf32x3"]), ("e", [(1, 32, 4, 1), (1, 16, 4, 1), (2, 16, 4, 1)])]:
    res = {}
    for o in cand:
        T = type("T", (OPTiles,), {**best, key: o})
        try:
            res[o] = run(mk(T))[1]
        except Exception as e:  # noqa
            print(f"   {key}={o}: {type(e).__name__}", flush=True)
            continue
        print(f"   {key}={o}: fwd+bwd {res[o]:.3f} ms", flush=True)
    if key != "prec":
        best[key] = min(res, key=res.get)
    print(f"   best {key} = {min(res, key=res.get)} {min(res.values()):.3f}", flush=True)
print("BEST", best)
