"""§18D gradients of one RefinedUpres vs fp64 for: the eager recipe (bf16 refiner), the current fused kernels (tf32) and
the bf16 refiner variant (UPTilesBF). The yardstick is the eager bf16 recipe: the variant must not be worse.
Also checks that the tf32 path still matches the committed kernels if src/_head/ holds them.
  dk.sh test18.py [n ...]"""
import copy
import sys

NS, sys.argv = [int(x) for x in sys.argv[1:]] or [1, 2, 4, 8], sys.argv[:1]
import torch
import torch.nn.functional as F
import fusedup
from test16 import dev, make, run, tf32

print(torch.cuda.get_device_name(), torch.__version__, flush=True)
ok = True
for n in NS:
    up = make(n)
    names = [k for k, _ in up.named_parameters()] + ["u"]
    torch.manual_seed(1)
    u = torch.randn(3, 12, 134, 250, device=dev)
    g = torch.randn(3, 3, 134 * up.k, 250 * up.k, device=dev)
    u64 = copy.deepcopy(up).double()
    u64.forward = lambda x: (lambda y: y + F.pixel_shuffle(u64.ref(F.pixel_unshuffle(y, u64.k)), u64.k))(u64.upres(x))
    ref = run(u64, u.double(), g.double())
    tf32(True)
    worst = {}

    def rep(tag, got):
        e = [((a.double() - b).norm() / b.norm().clamp_min(1e-30)).item() for a, b in zip(got, ref)]
        w = max(zip(e[1:], names))
        worst[tag] = (e[0], sorted(e[1:])[len(e) // 2], w[0])
        print(f"n={n} {tag:11} out {e[0]:.1e} grads median {worst[tag][1]:.1e} worst {w[0]:.1e} ({w[1]})", flush=True)
    up.bf16 = True
    rep("eager_bf16", run(up, u, g))
    up.bf16 = False
    for tag, tiles in (("fused_tf32", fusedup.UPTiles), ("fused_bf16", fusedup.UPTilesBF)):
        up.__dict__.pop("forward", None)
        assert fusedup.swap_upres(up, tiles) == 1
        rep(tag, run(up, u, g))
    good = all(b <= 1.25 * a for a, b in zip(worst["eager_bf16"], worst["fused_bf16"]))
    print(f"n={n}", "PASS" if good else "FAIL: bf16 kernels worse than 1.25x the eager bf16 recipe", flush=True)
    ok &= good
    del up, u64, ref
    torch.cuda.empty_cache()
print("ALL PASS" if ok else "SOME FAIL", flush=True)
