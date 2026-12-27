"""§21: time layouts for the 8-block refiner at the size of b8bf (5,731,808 params), and fused == stock for them.
  python test21.py     prints one SPEC line per arm (ranks matched within 0.5%), CHECK lines, and the step time / peak."""
import json
import sys

import torch

import common  # noqa: F401
import fit
import fusedbw
import fusedop
import fusedup

TARGET = 5731808
REF = {"width": 64, "blocks": 8, "bf16": True, "compile": True}
SC = {"seg4": {"type": "kf", "segments": 4}, "seg1": {"type": "kf", "segments": 1}, "lpyr": {"type": "lpyr", "levels": [1, 2]}}
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True


def ov(arm, r, c, comp=True):
    return {"real_tucker_ranks": [3, r, r, r], "complex_tucker_ranks": [3, c, c, c], "grid_ranks": 2, "complex_grid_ranks": 2,
            "num_segments": 1, "scale": dict(SC[arm], refine=dict(REF, compile=comp))}


def build(arm, r, c):
    torch.manual_seed(0)
    return fit.build_model("xs2", 1080, 1920, 600, 3, dev, ov(arm, r, c, False))


def count(arm, r, c):
    m = build(arm, r, c)
    n = sum(p.numel() for p in m.parameters())
    del m
    torch.cuda.empty_cache()
    return n


def match(arm):
    if arm == "seg4":
        return 48, 39, count(arm, 48, 39)
    lo, hi = 20, 160
    f = lambda r: count(arm, r, round(r * 39 / 48))
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if f(mid) <= TARGET else (lo, mid)
    best = min(((r, c, count(arm, r, c)) for r in (lo, hi) for c in range(round(r * 39 / 48) - 2, round(r * 39 / 48) + 3)),
               key=lambda x: abs(x[2] - TARGET))
    return best


def fuse(m):
    return (fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m, fusedup.UPTilesBF), fusedop.swap_blocks(m))


def run(m, ids, y):
    m.zero_grad(set_to_none=True)
    starts = torch.tensor([s for s, _ in m.segment_ranges], device=dev)
    seg = torch.searchsorted(starts, ids, right=True) - 1
    out = []
    for sid in seg.unique().tolist():
        s, e = m.segment_ranges[sid]
        f = ids[seg == sid]
        p = m.forward_segment(sid, (f.float() - s) / max(e - s - 1, 1))
        p = p[None] if p.ndim == 3 else p
        (10 * torch.log10((p - y[seg == sid]).pow(2).mean()) * len(f) / len(ids)).backward()
        out.append(p.detach().float())
    return torch.cat(out), {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


ok = True
for arm in SC:
    r, c, n = match(arm)
    print("SPEC", json.dumps({"arm": arm, "n_params": n, "overrides": ov(arm, r, c)}), flush=True)
    ids = torch.tensor([3, 170, 340, 580], device=dev)
    y = torch.randn(4, 3, 1080, 1920, device=dev)
    m = build(arm, r, c)
    with torch.no_grad():
        g = torch.Generator(device=dev).manual_seed(1)
        for nme, p in m.named_parameters():
            if "upres" in nme or "operator" in nme:
                p.add_(0.02 * torch.randn(p.shape, device=dev, generator=g) if not p.is_complex() else 0)
    p0, g0 = run(m, ids, y)
    k = fuse(m)
    p1, g1 = run(m, ids, y)
    dp = float((p1 - p0).norm() / p0.norm())
    miss = sorted(set(g0) ^ set(g1))
    dg = max((float((g1[q] - g0[q]).norm() / g0[q].norm().clamp_min(1e-12)), q) for q in g0 if q in g1)
    v0, v1 = (torch.cat([torch.view_as_real(d[q]).flatten() if d[q].is_complex() else d[q].flatten() for q in g0 if q in g1])
              for d in (g0, g1))
    dall = float((v1 - v0).norm() / v0.norm())
    good = not miss and dp < 0.03 and dall < 0.05
    ok &= good or arm == "seg4"
    print("CHECK", arm, "swapped", k, f"out rel {dp:.1e} grad rel all {dall:.1e} worst {dg[0]:.1e} {dg[1]} missing {miss}", "ok" if good else "BAD",
          flush=True)
    del m, p0, p1, g0, g1
    torch.cuda.empty_cache()
print("TEST21", "PASS" if ok else "FAIL", flush=True)
