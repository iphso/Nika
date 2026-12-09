"""Equivalence and gradient sanity tests for the BitNode library.  python test_bitnodes.py [cpu|cuda]

1. train-forward == exported program (int32 executor), bit-exact on r, for every node kind, with randomised logits
   so every instruction in the menus is selected somewhere.
2. BRS surrogate == least-squares slope of the bitwise instruction over uniform B-bit inputs (closed form check).
3. backward runs, all grads finite, every parameter kind gets gradient.
"""
import sys

import torch

from bitnodes.nodes import BitSpatial, BitAct, BitMix
from bitnodes.exec import execute
from bitnodes import intops


def scramble(m, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(("ulog", "tlog")) or ".blog." in n or n.endswith("mtheta"):
                p.copy_(torch.randn(p.shape, generator=g) * 3)
            if n.endswith(".c"):
                p.copy_(torch.randn(p.shape, generator=g) * 4)


def check_equiv(dev):
    torch.manual_seed(0)
    x = torch.randn(2, 16, 23, 31, device=dev) * 2
    cases = [("spatial", BitSpatial(16, ks=7, N=8).to(dev)), ("spatial5", BitSpatial(16, ks=5, N=4, b=6).to(dev)),
             ("act", BitAct(16, N=4).to(dev)), ("mix", BitMix(16, 12, N=8).to(dev))]
    for name, m in cases:
        m(x)                                  # lazy quant init
        scramble(m, 1)
        with torch.no_grad():
            r_train = None
            y = m(x)

            # integer root from the training path: recompute pre-dequant
            def hook(mod, inp, out):
                nonlocal r_train
                r_train = inp[0]
            h = m.dq.register_forward_hook(hook)
            m(x)
            h.remove()
        prog = m.export()
        ye, re = execute(prog, x, return_int=True)
        exact = torch.equal(r_train.to(torch.int32), re) and torch.equal(r_train, r_train.round())
        dy = (y.float() - ye).abs().max().item()
        used = m.tree.usage()
        print(f"  {name:9s} int-exact={exact} max|dy|={dy:.2e} instructions used={sorted(used)}")
        assert exact, name
        assert dy <= 1e-5 * max(1.0, ye.abs().max().item()), name


def check_brs():
    B = 8
    xs = torch.arange(-(2 ** (B - 1)), 2 ** (B - 1)).float()
    intops.set_surrogate("brs", B)
    worst = 0.0
    for y in [-128, -1, 0, 1, 3, 77, -77, 127, 64, -64]:
        yt = torch.full_like(xs, y)
        for op in ("and", "or", "xor"):
            f = intops.BINARY[op][0](xs, yt)
            slope = ((f - f.mean()) * (xs - xs.mean())).sum() / ((xs - xs.mean()) ** 2).sum()
            pred = intops.BINARY[op][1](xs[:1], yt[:1])[0].item()
            worst = max(worst, abs(slope.item() - pred))
    print(f"  BRS vs exact regression slope, B=8: worst |diff| = {worst:.2e}")
    assert worst < 0.02
    intops.set_surrogate("brs", 10)


def check_grads(dev):
    x = torch.randn(2, 16, 19, 21, device=dev, requires_grad=True)
    for m in (BitSpatial(16).to(dev), BitAct(16).to(dev), BitMix(16, 8).to(dev)):
        m(x.detach())
        scramble(m, 2)
        y = m(x)
        (y.float() ** 2).mean().backward()
        bad = [n for n, p in m.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        nz = {n: float(p.grad.abs().sum()) > 0 for n, p in m.named_parameters() if p.grad is not None}
        print(f"  {m.kind:8s} grads finite: {not bad}; zero-grad params: {[n for n, v in nz.items() if not v]}; "
              f"x.grad finite {bool(torch.isfinite(x.grad).all())}")
        assert not bad
        x.grad = None


if __name__ == "__main__":
    dev = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")
    print("equivalence:")
    check_equiv(dev)
    print("surrogate:")
    check_brs()
    print("gradients:")
    check_grads(dev)
    print("ALL OK")
