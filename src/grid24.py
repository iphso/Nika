"""§24 the paper's full grid with the new Nika: Bunny 0.75 / 1.5 / 3M (seeds 1-3) and UVG 3 / 6 / 12M (7 videos, seed 1), 30 min.

One recipe in every cell (§21c's: 8-block bf16 refiner, fused kernels, unsegmented, logmse, lr 0.01, 5% warmup); only the Tucker
ranks change with size. Each cell's target is the paper NIKA's own parameter count in that cell (rebuilt here from its config), and
the memory caps are the paper's (Bunny 6.2 GiB, UVG 23 GiB).

  python grid24.py match                 -> ../runs/match24.json (CPU)
  python grid24.py specs [bunny_frames]  -> spec lines for cluster/array.sbatch
  python grid24.py check                 fused == stock at each Bunny size (GPU)"""
import contextlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MATCH = os.path.join(HERE, "..", "runs", "match24.json")
B = "/scratch/USER/nika_bitnodes/runs/grid24"
SCR = "/scratch/USER/nerv_bench/data"
WORK = "/work/GROUP/nika_bitnodes/data/uvg"
VIDS = {v: f"{WORK if v in ('beauty', 'honey', 'shake') else SCR + '/uvg'}/{v}"
        for v in ("ready", "jockey", "yacht", "bosphorus", "beauty", "honey", "shake")}
SHAPE = {"bunny": (720, 1280, 132), "uvg": (1080, 1920, 600)}
# paper NIKA (bench/methods.py; feature_test doubles the grid ranks on Bunny)
PAPER = {("bunny", "0.75"): ("xxs1", {"grid_ranks": 4}), ("bunny", "1.5"): ("xxs2", {"grid_ranks": 4}), ("bunny", "3"): ("xxs4", {"grid_ranks": 4}),
         ("uvg", "3"): ("xs2", {}), ("uvg", "6"): ("xs4", {}), ("uvg", "12"): ("xs8", {})}
CAP = {"bunny": "6.2", "uvg": "23"}


def ov(r, c, comp=True):
    return {"real_tucker_ranks": [3, r, r, r], "complex_tucker_ranks": [3, c, c, c], "grid_ranks": 2, "complex_grid_ranks": 2, "num_segments": 1,
            "scale": {"type": "kf", "segments": 1, "refine": {"width": 64, "blocks": 8, "bf16": True, "compile": comp}}}


def count(cfg, fam, o):
    import common  # noqa: F401
    from fit import build_model
    with contextlib.redirect_stdout(io.StringIO()):
        m = build_model(cfg, *SHAPE[fam], 3, "cpu", o)
    return sum(p.numel() for p in m.parameters())


def match():
    out = {}
    for (fam, size), (cfg, po) in PAPER.items():
        tgt = count(cfg, fam, po)
        f = lambda r, c: count("xs2", fam, ov(r, c, False))
        cr = lambda r: round(r * 73 / 91)               # §21c's real : spectral ratio
        if (fam, size) == ("uvg", "6"):
            r, c = 91, 73                               # §21c, already run
        else:
            lo, hi = 4, 200
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (mid, hi) if f(mid, cr(mid)) <= tgt else (lo, mid)
            r, c = min(((r, c) for r in (lo, hi) for c in range(cr(r) - 2, cr(r) + 3)), key=lambda q: abs(f(*q) - tgt))
        n = f(r, c)
        out[f"{fam}|{size}"] = {"r": r, "c": c, "n": n, "paper_n": tgt, "rel": n / tgt - 1}
        print(fam, size, out[f"{fam}|{size}"], flush=True)
    json.dump(out, open(MATCH, "w"), indent=1)


def row(fam, size, vid, path, seed, m, frames, minutes=30, root=B):
    name = f"{fam}{size}/{vid}_s{seed}"
    return {"name": name, "args": ["--bit", "{}", "--mem_gib", CAP[fam], "--fused_bf16", "--file", path, "--config", "xs2",
            "--overrides", json.dumps(ov(m["r"], m["c"])), "--lr", "0.01", "--frames", str(frames), "--time_budget", str(minutes),
            "--eval_frac", "0.05", "--loss", "logmse", "--seed", str(seed), "--out", f"{root}/{name}"]}


def specs(bf):
    M = json.load(open(MATCH))
    for size in ("0.75", "1.5", "3"):
        for s in (1, 2, 3):
            print(json.dumps(row("bunny", size, "bunny", f"{SCR}/bunny", s, M[f"bunny|{size}"], bf)))
    for size in ("3", "12"):                            # uvg 6 = the §21c runs
        for v, p in VIDS.items():
            print(json.dumps(row("uvg", size, v, p, 1, M[f"uvg|{size}"], 16)))


def check():
    import torch
    import common  # noqa: F401
    import fit
    import fusedbw
    import fusedop
    import fusedup
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    H, W, T = SHAPE["bunny"]
    ok = True
    for size in ("0.75", "1.5", "3"):
        q = json.load(open(MATCH))[f"bunny|{size}"]
        torch.manual_seed(0)
        m = fit.build_model("xs2", H, W, T, 3, dev, ov(q["r"], q["c"], False))
        g = torch.Generator(device=dev).manual_seed(1)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if ("upres" in n or "operator" in n) and not p.is_complex():
                    p.add_(0.02 * torch.randn(p.shape, device=dev, generator=g))
        ids = torch.tensor([0, 40, 131], device=dev)
        y = torch.randn(3, 3, H, W, device=dev)

        def run():
            m.zero_grad(set_to_none=True)
            p = m.forward_segment(0, ids.float() / (T - 1))
            (10 * torch.log10((p - y).pow(2).mean())).backward()
            gr = {n: (torch.view_as_real(p.grad) if p.grad.is_complex() else p.grad).detach().float().flatten().clone()
                  for n, p in m.named_parameters() if p.grad is not None}
            return p.detach().float(), gr
        p0, g0 = run()
        k = (fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m, fusedup.UPTilesBF), fusedop.swap_blocks(m))
        p1, g1 = run()
        a, b = torch.cat(list(g0.values())), torch.cat([g1[n] for n in g0])
        dp, dg = float((p1 - p0).norm() / p0.norm()), float((b - a).norm() / a.norm())
        good = set(g0) == set(g1) and dp < 0.03 and dg < 0.05
        ok &= good
        print("CHECK bunny", size, "swapped", k, f"out {dp:.1e} grad {dg:.1e}", "ok" if good else "BAD", flush=True)
        del m, p0, p1, g0, g1, a, b
        torch.cuda.empty_cache()
    print("CHECK24", "PASS" if ok else "FAIL", flush=True)
    sys.exit(not ok)


if __name__ == "__main__":
    {"match": match, "check": check, "specs": lambda: specs(int(sys.argv[2]) if len(sys.argv) > 2 else 16)}[sys.argv[1]]()
