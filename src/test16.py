"""§16 fusedup with n-block refiners: forward + grads vs an fp64 reference (refiner fp32), for n = 1..4; n = 1 is also
compared against the committed 1-block version if src/_fusedup_head.py exists. Then fwd+bwd time, eager vs fused,
interleaved in one process (on a shared GPU only the ratio means anything, and only roughly).

  dk.sh test16.py [--time]"""
import copy
import os
import sys

import torch

ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
import common
from common import cuda_time
import fusedbw
import fusedup

dev = "cuda"


def tf32(on):
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on


def make(n):
    from refine import RefinedUpres
    torch.manual_seed(0)
    m = common.build_r0(dev, refine={"blocks": n, "compile": False})
    up = next(x for x in m.modules() if isinstance(x, RefinedUpres))
    up.bf16 = False
    with torch.no_grad():                 # zero-init layers off zero, so every grad path is live
        for p in up.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return up


def run(mod, u, g):
    uu = u.clone().requires_grad_(True)
    for p in mod.parameters():
        p.grad = None
    o = mod(uu)
    o.backward(g)
    return [o.detach()] + [p.grad.clone() for p in mod.parameters()] + [uu.grad]


def check(n):
    up = make(n)
    names = ["out"] + [k for k, _ in up.named_parameters()] + ["u"]
    torch.manual_seed(1)
    u = torch.randn(3, 12, 134, 250, device=dev)          # both sides leave partial tiles
    g = torch.randn(3, 3, 134 * up.k, 250 * up.k, device=dev)
    up64 = copy.deepcopy(up).double()
    object.__setattr__(up64, "_ref_fn", up64.ref)
    # RefinedUpres casts the refiner output with .float(); keep the reference in fp64
    import torch.nn.functional as F
    up64.forward = lambda x: (lambda y: y + F.pixel_shuffle(up64.ref(F.pixel_unshuffle(y, up64.k)), up64.k))(up64.upres(x))
    ref = run(up64, u.double(), g.double())

    def rep(tag, got):
        assert all(a is not None and a.shape == b.shape for a, b in zip(got, ref)), tag
        e = [((a.double() - b).norm() / b.norm().clamp_min(1e-30)).item() for a, b in zip(got, ref)]
        w = sorted(zip(e[1:], names[1:]))[-2:]
        print(f"n={n} {tag:12} out {e[0]:.1e}  grads median {sorted(e[1:])[len(e) // 2]:.1e}  worst "
              + ", ".join(f"{k} {v:.1e}" for v, k in reversed(w)), flush=True)
        return max(e[1:])
    tf32(False); rep("eager fp32", run(up, u, g))
    tf32(True); rep("eager tf32", run(up, u, g))
    old = None
    if n == 1 and os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_fusedup_head.py")):
        import _fusedup_head as fh
        fh.swap_upres(up)
        old = run(up, u, g)
        rep("fused HEAD", old)
        up.__dict__.pop("forward")
    assert fusedup.swap_upres(up) == 1
    new = run(up, u, g)
    worst = rep("fused", new)
    if old is not None:
        print("n=1 max |new - HEAD| rel:", max(((a - b).norm() / b.norm()).item() for a, b in zip(new, old)), flush=True)
    assert worst < 1e-2, worst
    return up


def timing(up, n):
    u = torch.randn(2, 12, 270, 480, device=dev).contiguous(memory_format=torch.channels_last).requires_grad_(True)
    g = torch.randn(2, 3, 270 * up.k, 480 * up.k, device=dev)
    up.bf16 = True                         # the eager default recipe (uncompiled here)
    fused = up.__dict__["forward"]
    r = {"eager": [], "fused": []}
    for _ in range(5):
        for tag in r:
            if tag == "eager":
                up.__dict__.pop("forward", None)
            else:
                up.__dict__["forward"] = fused
            r[tag].append(cuda_time(lambda: up(u).backward(g), iters=8, warmup=2))
    e, f = (sorted(r[t])[2] for t in ("eager", "fused"))
    print(f"n={n} B 2 fwd+bwd: eager {e:.2f} ms  fused {f:.2f} ms  x{e / f:.2f}   "
          f"max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for n in (1, 2, 3, 4, 8):
        up = check(n)
        if "--time" in ARGS:
            timing(up, n)
        del up
        torch.cuda.empty_cache()
    print("PASS", flush=True)
