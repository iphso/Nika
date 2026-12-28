"""§22: sparse / multi-core Tucker heads at a fixed parameter budget. Run like bitrun.py, plus

  python sparsecore.py --sparse '<json>' <every bitrun.py argument>
  python sparsecore.py --selftest

--sparse json: {"real": <spec>, "spec": <spec>}; a missing side keeps its stock dense head.
  {"r": 150, "match": true}               core 150^3, a fixed random subset of entries kept (count solved to the stock head's budget)
  {"r": 150, "dense": 0.5, "match": true} same, with half of the kept entries in a dense leading block, the rest random outside it
  {"n": 4, "match": true}                 n smaller dense Tuckers summed (= one block-diagonal core); block rank solved to the budget
  {"r": 150}                              dense, no matching (ceiling control)
  {"r": 143, "qbits": 2, "qon": 0.5}      §23: dense core stored at n bits per entry; straight-through quantizer in the forward from
                                          fraction qon of the schedule on (0 = from the first step)
The support is random, fixed before training and seeded, so it costs no parameters and no index storage.
Dropped entries are masked in the forward, not removed: G keeps its shape, so SOAP preconditions it per axis exactly
as it does the stock core. n_params in results.json therefore counts masked entries; the real count is sparse.json.
"""
import json
import os
import sys

import torch
import torch.nn as nn

import common  # noqa: F401  (sys.path)
from nika import TuckerFactor, tucker_construct


# §23 quantizer: 2^n uniform mid-rise levels, step = GSTEP[n] x rms of the core's time slice (MSE-optimal for a Gaussian),
# so the decoder needs n bits per entry plus one fp16 step per slice. Re and im share the step.
GSTEP = {1: 1.5958, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 8: 0.0308}
Q = {"frac": 0.0}                                            # schedule progress, updated by the optimizer hook


def quantize_core(parts, n):
    """parts: [G] or [G_real, G_imag], each [rt, rc, rh, rw] -> same, on the n-bit grid (values, no gradient)"""
    with torch.no_grad():
        ms = sum(p.float().pow(2).mean(dim=(1, 2, 3), keepdim=True) for p in parts) / len(parts)
        s = (GSTEP[n] * ms.sqrt()).half().float().clamp_min(6e-8)
        L = 2 ** (n - 1)
        return [((p / s).floor() + 0.5).clamp(-L + 0.5, L - 0.5) * s for p in parts]


class Core(nn.Module):
    """One Tucker term: factors on every axis and a core with an optional fixed support."""

    def __init__(self, dims, ranks, cplx, keep=None, dense=0.0, seed=0, device="cuda", qbits=0, qon=0.0):
        super().__init__()
        self.cplx, self.qbits, self.qon = cplx, qbits, qon
        (C, H, W, T), (rc, rh, rw, rt) = dims, ranks
        for nme, d, r in (("UH", H, rh), ("UW", W, rw), ("UC", C, rc), ("UT", T, rt)):
            setattr(self, nme, TuckerFactor(d, r, is_complex=cplx, device=device))
        shp = (rt, rc, rh, rw)
        if cplx:
            self.G_real = nn.Parameter(torch.randn(shp, device=device) * 1e-2)
            self.G_imag = nn.Parameter(torch.zeros(shp, device=device))
        else:
            self.G = nn.Parameter(torch.randn(shp, device=device) * 1e-2)
        self.side = 0
        mask = None
        if keep is not None:
            n = rt * rc * rh * rw
            assert 0 < keep <= n, (keep, n)
            score = torch.rand(shp, generator=torch.Generator().manual_seed(seed))
            if dense:
                self.side = int((dense * keep / rc) ** (1 / 3))
                score[:self.side, :, :self.side, :self.side] += 1.0
            mask = torch.zeros(n)
            mask[score.flatten().topk(keep).indices] = 1.0
            mask = mask.view(shp).to(device)
        self.register_buffer("mask", mask, persistent=True)

    def n_eff(self):
        n = sum(p.numel() for p in self.parameters())
        return n if self.mask is None else n - int((self.mask == 0).sum()) * (2 if self.cplx else 1)

    def forward(self, t):
        parts = [self.G_real, self.G_imag] if self.cplx else [self.G]
        if self.qbits and Q["frac"] >= self.qon:
            parts = [p + (q - p).detach() for p, q in zip(parts, quantize_core(parts, self.qbits))]
        G = torch.complex(*parts) if self.cplx else parts[0]
        if self.mask is not None:
            G = G * self.mask
        return tucker_construct(self.UT.get(t), self.UC(), self.UH(), self.UW(), G)


class RealSum(nn.Module):
    def __init__(self, cores):
        super().__init__()
        self.cores = nn.ModuleList(cores)

    def forward(self, t):
        return sum(c(t) for c in self.cores).contiguous()


class SpecSum(nn.Module):
    """ComplexTucker's forward with the Tucker part replaced by a sum of Cores (same grid product, same irfft2)."""

    def __init__(self, cores, feature_grid):
        super().__init__()
        self.cores, self.feature_grid = nn.ModuleList(cores), feature_grid

    def forward(self, t, zero_tucker=False, zero_grid=False):
        assert not zero_tucker and not zero_grid
        x = sum(c(t) for c in self.cores) * torch.complex(*self.feature_grid(t).chunk(2, dim=1))
        return torch.fft.irfft2(x, norm="ortho").real.contiguous()


def count(m):
    return sum(p.numel() for p in m.parameters())


def make_head(spec, shape, budget, cplx, feature_grid, device):
    """budget: parameters of the stock head's Tucker part (factors + core)."""
    C, H, W, T = shape
    dims = (C, H, W // 2 + 1 if cplx else W, T)
    x = 2 if cplx else 1
    fac = lambda r: x * (3 * C + r * (dims[1] + dims[2] + dims[3]))
    n, rc = int(spec.get("n", 1)), 3
    if n > 1:
        r = max(r for r in range(2, 200) if n * (fac(r) + x * rc * r ** 3) <= budget)
        cores = [Core(dims, (rc, r, r, r), cplx, device=device) for _ in range(n)]
    else:
        r = int(spec["r"])
        keep = (budget - fac(r)) // x if spec.get("match") else None
        if keep is not None and keep >= rc * r ** 3:
            keep = None
        cores = [Core(dims, (rc, r, r, r), cplx, keep, spec.get("dense", 0.0), 1000 + cplx, device,
                      spec.get("qbits", 0), spec.get("qon", 0.0))]
    info = {"n": n, "r": r, "budget": budget, "eff": sum(c.n_eff() for c in cores), "side": cores[0].side,
            "density": 1.0 if cores[0].mask is None else float(cores[0].mask.mean())}
    return (SpecSum(cores, feature_grid) if cplx else RealSum(cores)), info


def swap_heads(model, sp, device):
    infos = []
    for b in model.models:
        for side, attr in (("real", "real_tucker"), ("spec", "complex_tucker")):
            if not sp.get(side):
                continue
            old = getattr(b, attr)
            grid = getattr(old, "feature_grid", None)
            budget = count(old) - (count(grid) if grid is not None else 0)
            new, info = make_head(sp[side], b.internal_shape, budget, side == "spec", grid, device)
            setattr(b, attr, new)
            infos.append(dict(info, side_name=side))
    masked = sum(int((c.mask == 0).sum()) * (2 if c.cplx else 1) for c in model.modules()
                 if isinstance(c, Core) and c.mask is not None)
    return {"heads": infos, "n_params_eff": count(model) - masked, "n_params_raw": count(model)}


def main():
    argv = sys.argv
    i = argv.index("--sparse")
    sp = json.loads(argv[i + 1])
    del argv[i:i + 2]
    out = argv[argv.index("--out") + 1]
    import bitrun
    import fit
    stock = fit.build_model

    def build(cfg_name, H, W, T, C, device, overrides=None):
        m = stock(cfg_name, H, W, T, C, device, overrides)
        info = swap_heads(m, sp, device)
        os.makedirs(out, exist_ok=True)
        json.dump(dict(info, spec=sp), open(os.path.join(out, "sparse.json"), "w"))
        print("sparsecore:", json.dumps(info), flush=True)
        return m
    fit.build_model = build
    import math
    peak, floor, wu = float(argv[argv.index("--lr") + 1]), 0.1, 0.05          # fit.py's defaults
    stock_step, st = bitrun.BitSOAP.step, {"top": 0.0}

    def step(self, closure=None):                             # progress read back from the cosine schedule
        f = self.param_groups[0]["lr"] / peak
        st["top"] = max(st["top"], f)
        if st["top"] > 0.98 and f < 0.98:
            new = wu + (1 - wu) * math.acos(max(-1.0, min(1.0, 2 * (f - floor) / (1 - floor) - 1))) / math.pi
            if int(new * 10) > int(Q["frac"] * 10):
                print(f"sparsecore: progress {new:.2f}", flush=True)
            Q["frac"] = new
        return stock_step(self, closure)
    bitrun.BitSOAP.step = step
    bitrun.main()


def selftest():
    from nika import RealTucker, ComplexTucker
    torch.manual_seed(0)
    dev, shape, t = "cpu", [4, 30, 40, 22], torch.rand(5)
    a, b = RealTucker(shape, [3, 9, 9, 9], device=dev), ComplexTucker(shape, [3, 8, 8, 8], 2, device=dev)
    ba, bb = count(a), count(b) - count(b.feature_grid)
    ra, ia = make_head({"r": 9}, shape, ba, False, None, dev)
    rb, ib = make_head({"r": 8}, shape, bb, True, b.feature_grid, dev)
    ra.cores[0].load_state_dict(a.state_dict(), strict=False)
    rb.cores[0].load_state_dict({k: v for k, v in b.state_dict().items() if "grid" not in k}, strict=False)
    assert torch.equal(ra(t), a(t)) and torch.equal(rb(t), b(t)), "dense single core != stock head"
    assert ia["eff"] == ba and ib["eff"] == bb, "dense count"
    # a block-diagonal core is the sum of its blocks
    two = RealSum([Core((4, 30, 40, 22), (3, 5, 5, 5), False, device=dev) for _ in range(2)])
    for spec in ({"r": 14, "match": True}, {"r": 14, "dense": 0.5, "match": True}, {"n": 3, "match": True}):
        for cplx, bud, g in ((False, ba, None), (True, bb, b.feature_grid)):
            if "r" in spec:
                spec = dict(spec, r=11)
            h, i = make_head(spec, shape, bud, cplx, g, dev)
            h(t).pow(2).sum().backward()
            c = h.cores[0]
            gr = (c.G_real if cplx else c.G).grad
            if c.mask is not None:
                assert i["eff"] in (bud, bud - 1) and bool((gr[c.mask == 0] == 0).all()) and bool((gr[c.mask > 0] != 0).all())
                s = i["side"]
                assert not s or bool((c.mask[:s, :, :s, :s] == 1).all())
            assert i["eff"] <= bud
            print(spec, "spec" if cplx else "real", i)
    assert two(t).shape == a(t).shape
    x = [torch.randn(4, 3, 60, 60) * 3.0, torch.randn(4, 3, 60, 60) * 3.0]
    for n, want in ((1, 0.3634), (2, 0.1188), (3, 0.03744), (4, 0.01154), (5, 0.003495), (8, 8.769e-5)):
        if n == 8:                                           # 10% of its error is clipping beyond 3.9 sigma: needs a large sample
            x = [torch.randn(4, 3, 700, 700) * 3.0, torch.randn(4, 3, 700, 700) * 3.0]
        q = quantize_core(x, n)
        d = float(sum((u - v).pow(2).mean() for u, v in zip(q, x)) / 2 / 9)
        assert abs(d / want - 1) < 0.06 and len(q[0][0].unique()) == 2 ** n, (n, d, len(q[0][0].unique()))
    h, _ = make_head({"r": 9, "qbits": 2, "qon": 0.5}, shape, ba, False, None, dev)
    y0 = h(t)
    Q["frac"] = 0.6
    y1 = h(t)
    c = h.cores[0]
    assert not torch.equal(y0, y1)
    y1.pow(2).sum().backward()
    assert bool((c.G.grad != 0).any())
    c.G.data = quantize_core([c.G.data], 2)[0]
    Q["frac"] = 0.0
    assert torch.equal(h(t), y1), "stored core != training forward"
    print("SELFTEST PASS")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
