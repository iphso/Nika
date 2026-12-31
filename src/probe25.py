"""§25 why does HiNeRV out-scale us on Bunny but not on UVG?
  probe25.py crops                -> UVG clips cut to Bunny's shape (first 132 frames, centre 720 x 1280): CROPS/<vid>/bunny/*.png
  probe25.py specs                -> our spec lines (lr sweep, probes, crops)
  probe25.py check                -> fused == stock for each probe architecture (GPU)
  probe25.py run <bitrun args>    -> bitrun.main with [--latent_c N] (channels per head of the latent; stock 4)"""
import contextlib
import glob
import io
import json
import os
import sys

import common  # noqa: F401
import scaling
import grid24 as g
import sitecfg

ROOT = sitecfg.SCRATCH
CROPS = f"{ROOT}/data25"
RUNS = f"{ROOT}/runs/scale25"
CROP_VIDS = ("jockey", "bosphorus", "shake")
_orig = scaling.build_scaled


def set_latent(c):
    scaling.build_scaled = lambda spec, ts, *a, **k: _orig(spec, [c, *ts[1:]], *a, **k)


def arm(name, r, comp=True):
    c = round(r * 73 / 91)
    o = g.ov(r, c, comp)
    lat = 4
    if name == "lat8":                  # 2x latent channels per head, 2x channel rank
        lat = 8
        o["real_tucker_ranks"][0] = o["complex_tucker_ranks"][0] = 6
    elif name == "deep16":              # 2x refiner depth
        o["scale"]["refine"]["blocks"] = 16
    elif name == "seg4":                # the paper's segmentation, shared refiner
        o["num_segments"] = o["scale"]["segments"] = 4
    elif name == "both":                # deep16 + seg4
        o["scale"]["refine"]["blocks"] = 16
        o["num_segments"] = o["scale"]["segments"] = 4
    return o, lat


def count(name, r, fam="bunny"):
    o, lat = arm(name, r, False)
    set_latent(lat)
    with contextlib.redirect_stdout(io.StringIO()):
        n = g.count("xs2", fam, o)
    set_latent(4)
    return n


def solve(name, tgt, fam="bunny"):
    r = 8
    while count(name, r + 1, fam) <= tgt:
        r += 1
    return r if tgt - count(name, r, fam) < count(name, r + 1, fam) - tgt else r + 1


def crops():
    from PIL import Image
    for v in CROP_VIDS:
        out = f"{CROPS}/{v}/bunny"
        os.makedirs(out, exist_ok=True)
        for i, f in enumerate(sorted(glob.glob(g.VIDS[v] + "/*.png"))[:132]):
            p = f"{out}/frame_{i + 1:05d}.png"
            if not os.path.exists(p):
                Image.open(f).convert("RGB").crop((320, 180, 1600, 900)).save(p, compress_level=1)
        print(v, len(glob.glob(out + "/*.png")), flush=True)


def specs(frames=None):
    M = json.load(open(g.MATCH))
    q = M["bunny|3"]
    bun = f"{g.SCR}/bunny"
    out = []

    def add(name, path, seed, m, lr="0.01", over=None, lat=4, fr=12):
        r = g.row("bunny", "", "x", path, seed, m, fr, root=RUNS)
        a = r["args"]
        a[a.index("--lr") + 1] = lr
        a[a.index("--out") + 1] = f"{RUNS}/{name}"
        if over:
            a[a.index("--overrides") + 1] = json.dumps(over)
        out.append({"name": name, "args": (["--latent_c", str(lat)] if lat != 4 else []) + a})
    for lr in ("0.005", "0.0025", "0.00125"):
        for s in (1, 2, 3):
            add(f"lr{lr}/bunny3_s{s}", bun, s, q, lr)
    for n in ("lat8", "deep16", "seg4"):
        r = solve(n, q["paper_n"])
        o, lat = arm(n, r)
        print(n, "r", r, "params", count(n, r), file=sys.stderr)
        add(f"{n}/bunny3_s1", bun, 1, q, over=o, lat=lat, fr=(frames or {}).get(n, 12))
    for v in CROP_VIDS:
        for size in ("0.75", "3"):
            add(f"crop/{v}_{size}_s1", f"{CROPS}/{v}/bunny", 1, M[f"bunny|{size}"])
    return out


def specs2():
    """repeats of the probes that cleared +0.20, their combination, and the 8-frame control for deep16"""
    q = json.load(open(g.MATCH))["bunny|3"]
    out = []

    def add(n, s, fr):
        r = g.row("bunny", "", "x", f"{g.SCR}/bunny", s, q, fr, root=RUNS)
        a = r["args"]
        a[a.index("--out") + 1] = f"{RUNS}/{n}/bunny3_s{s}"
        if n != "base8":
            k = solve(n, q["paper_n"])
            print(n, "r", k, "params", count(n, k), file=sys.stderr)
            a[a.index("--overrides") + 1] = json.dumps(arm(n, k)[0])
        out.append({"name": f"{n}/bunny3_s{s}", "args": a})
    for n, ss, fr in (("deep16", (2, 3), 8), ("seg4", (2, 3), 12), ("both", (1, 2, 3), 8), ("base8", (1,), 8)):
        for s in ss:
            add(n, s, fr)
    return out


def specs3(uf, minutes=30, vids=None):
    """§25F: deep16 unsegmented at UVG 6M (uf frames per step) and Bunny 1.5M"""
    M = json.load(open(g.MATCH))
    out = []
    q = M["uvg|6"]
    k = solve("deep16", q["paper_n"], "uvg")
    print("uvg6 deep16 r", k, "params", count("deep16", k, "uvg"), "target", q["paper_n"], file=sys.stderr)
    for v in vids or g.VIDS:
        a = g.row("uvg", "6", v, g.VIDS[v], 1, q, uf, minutes=minutes, root=RUNS)["args"]
        a[a.index("--overrides") + 1] = json.dumps(arm("deep16", k)[0])
        a[a.index("--out") + 1] = f"{RUNS}/deep16/uvg6_{v}_s1"
        out.append({"name": f"deep16/uvg6_{v}_s1", "args": a})
    q = M["bunny|1.5"]                  # seg4 / both do not fit 0.75M or 1.5M (4 decoders: see table), deep16 not 0.75M
    k = solve("deep16", q["paper_n"])
    for s in (1, 2, 3):
        a = g.row("bunny", "1.5", "bunny", f"{g.SCR}/bunny", s, q, 8, root=RUNS)["args"]
        a[a.index("--overrides") + 1] = json.dumps(arm("deep16", k)[0])
        a[a.index("--out") + 1] = f"{RUNS}/deep16/bunny1.5_s{s}"
        out.append({"name": f"deep16/bunny1.5_s{s}", "args": a})
    return out


def table():
    M = json.load(open(g.MATCH))
    for size in ("0.75", "1.5"):
        t = M[f"bunny|{size}"]["paper_n"]
        for n in ("deep16", "seg4", "both"):
            k = solve(n, t)
            print("TABLE bunny", size, n, "r", k, "c", round(k * 73 / 91), "params", count(n, k), "target", t, "r=8 count", count(n, 8), flush=True)


def speed():
    """relative decode cost, same fused path for every arm (one frame at a time, no_grad)"""
    import time
    import torch
    import fit
    import fusedbw
    import fusedop
    import fusedup
    dev = torch.device("cuda")
    H, W, T = g.SHAPE["bunny"]
    q = json.load(open(g.MATCH))["bunny|3"]
    for n in ("base", "deep16", "seg4", "both"):
        o = g.ov(q["r"], q["c"], False) if n == "base" else arm(n, solve(n, q["paper_n"]), False)[0]
        m = fit.build_model("xs2", H, W, T, 3, dev, o)
        fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m, fusedup.UPTilesBF), fusedop.swap_blocks(m)
        t = torch.tensor([0.3], device=dev)
        with torch.no_grad():
            for i in range(60):
                if i == 20:
                    torch.cuda.synchronize()
                    t0 = time.time()
                m.forward_segment(0, t)
            torch.cuda.synchronize()
        print("SPEED", n, f"{(time.time() - t0) / 40 * 1000:.2f} ms/frame", flush=True)
        del m
        torch.cuda.empty_cache()


def check(names=("lat8", "deep16", "seg4")):
    import torch
    import fit
    import fusedbw
    import fusedop
    import fusedup
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    H, W, T = g.SHAPE["bunny"]
    ok = True
    for n in names:
        o, lat = arm(n, solve(n, json.load(open(g.MATCH))["bunny|3"]["paper_n"]), False)
        set_latent(lat)
        torch.manual_seed(0)
        m = fit.build_model("xs2", H, W, T, 3, dev, o)
        set_latent(4)
        gen = torch.Generator(device=dev).manual_seed(1)
        with torch.no_grad():
            for k, p in m.named_parameters():
                if ("upres" in k or "operator" in k) and not p.is_complex():
                    p.add_(0.02 * torch.randn(p.shape, device=dev, generator=gen))
        t = torch.tensor([0.0, 0.3, 1.0], device=dev)
        y = torch.randn(3, 3, H, W, device=dev)

        def run():
            m.zero_grad(set_to_none=True)
            p = m.forward_segment(0, t)
            (10 * torch.log10((p - y).pow(2).mean())).backward()
            return p.detach().float(), {k: q.grad.detach().float().flatten().clone() for k, q in m.named_parameters() if q.grad is not None}
        p0, g0 = run()
        k = (fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m, fusedup.UPTilesBF), fusedop.swap_blocks(m))
        p1, g1 = run()
        a, b = torch.cat(list(g0.values())), torch.cat([g1[z] for z in g0])
        dp, dg = float((p1 - p0).norm() / p0.norm()), float((b - a).norm() / a.norm())
        good = set(g0) == set(g1) and dp < 0.03 and dg < 0.05
        ok &= good
        print("CHECK", n, "swapped", k, f"out {dp:.1e} grad {dg:.1e}", "ok" if good else "BAD", flush=True)
        del m, p0, p1, g0, g1, a, b
        torch.cuda.empty_cache()
    print("CHECK25", "PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "crops":
        crops()
    elif c == "check":
        check(*([sys.argv[2:]] if len(sys.argv) > 2 else []))
    elif c == "speed":
        speed()
    elif c == "table":
        table()
    elif c == "specs3":
        for r in specs3(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 30, sys.argv[4:] or None):
            print(sitecfg.dumps(r))
    elif c == "specs2":
        for r in specs2():
            print(sitecfg.dumps(r))
    elif c == "specs":
        for r in specs(json.loads(sys.argv[2]) if len(sys.argv) > 2 else None):
            print(sitecfg.dumps(r))
    elif c == "run":
        av = sys.argv[2:]
        if "--latent_c" in av:
            i = av.index("--latent_c")
            set_latent(int(av[i + 1]))
            del av[i:i + 2]
        import bitrun
        sys.argv = ["bitrun.py"] + av
        bitrun.main()
