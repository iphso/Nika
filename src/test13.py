"""§13 correctness: whole-operator training op (fusedop, --op) or §12 DwMlp vs fp64 eager."""
import copy
import sys
import torch
import common  # noqa
from nika import ConvOperator
import fusedbw, fusedop
swap_train_ops = fusedop.swap_train_ops if "--op" in sys.argv else fusedbw.swap_train_ops


def rel(a, b):
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


def check(hd, B=3, H=37, W=70, cin=24, cout=12):
    torch.manual_seed(0)
    op = ConvOperator(cin, cout, hd)
    with torch.no_grad():
        for p in op.parameters():
            p.add_(0.1 * torch.randn_like(p))
    x = torch.randn(B, cin, H, W, device="cuda")
    t = torch.rand(B, device="cuda")
    gy = torch.randn(B, cout, H, W, device="cuda")
    ref = copy.deepcopy(op).double()
    xr = x.double().requires_grad_(True)
    ref(xr, t.double()).backward(gy.double())
    names = ["gx"] + [n for n, _ in op.named_parameters()]
    rgr = [xr.grad] + [p.grad for p in ref.parameters()]
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = {}
    for name in ("eager_tf32", "fused"):
        if name == "fused" and "--x3" in sys.argv:
            fusedop.OPTiles.prec = "tf32x3"; fusedop.OPTiles.d = (1, 32, 4, 1)
        m = copy.deepcopy(op)
        if name == "fused":
            assert swap_train_ops(m) == 1
        xx = x.clone().requires_grad_(True)
        y = m(xx, t)
        y.backward(gy)
        out[name] = (y, [xx.grad] + [p.grad for p in m.parameters()])
    yr = ref(x.double(), t.double())
    print(f"hd={hd}: rel err vs fp64 (eager tf32 | fused)   y {rel(out['eager_tf32'][0].double(), yr):.2e} | "
          f"{rel(out['fused'][0].double(), yr):.2e}")
    for i, n in enumerate(names):
        a, b = out["eager_tf32"][1][i], out["fused"][1][i]
        if rgr[i] is None:
            continue
        print(f"   {n:28} {rel(a.double(), rgr[i]):.2e} | {rel(b.double(), rgr[i]):.2e}")


for hd in [int(a) for a in sys.argv[1:] if a[0] != "-"] or [48]:
    check(hd)
