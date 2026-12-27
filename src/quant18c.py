"""§18E confirmation of §18C's mixed recipe on videos it was NOT chosen on: b1 / b4 (explore17) and b8 (explore18), 120 min, seed 1,
beauty / bosphorus / honey / shake / yacht. Same quantizer, frames and scoring as quant18b.py; recipe fixed in advance:
8-bit basis (Tucker + grids) + decoder, fp16 operators + refiner.
  python quant18c.py <runs> --json out.json"""
import argparse
import json
import os

import bench17d                                  # hides argv from explore08; keeps it in ARGV
import torch
from bench17d import build
from depth17 import DATA, OTHERS, RESTAGED, VOL
from prec10 import score
from quant18b import G, REC, apply

ARMS = ("b1", "b4", "b8")
USE = {"fp32": None, "fp16": REC["fp16"], "mixed": REC["Q8_basis_dec"], "Q8_all": dict.fromkeys(G, 8)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--json", required=True)
    a = ap.parse_args(bench17d.ARGV)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    from well_data import load_trajectory
    dev, res, missing = torch.device("cuda"), {}, []
    for vid in OTHERS:
        raw, _, _ = load_trajectory(f"{VOL if vid in RESTAGED else DATA}/{vid}", 0)
        v = torch.from_numpy(raw)
        mean, std = v.mean(dim=(0, 2, 3)), v.std(dim=(0, 2, 3)).clamp_min(1e-12)
        px = (v.min(), (v.max() - v.min()).clamp_min(1e-12))
        vz = (v - mean[None, :, None, None]) / std[None, :, None, None]
        del v, raw
        mean, std = mean.to(dev), std.to(dev)
        idx = list(range(0, vz.shape[0], a.every))
        for arm in ARMS:
            rd = f"{a.runs}/{'explore18' if arm == 'b8' else 'explore17'}/{vid}/{arm}_t120_s1"
            if not (os.path.exists(f"{rd}/bitnodes.json") and os.path.exists(f"{rd}/bitmodel.pt")):
                missing.append(rd)
                print("MISSING", rd, flush=True)
                continue
            ev = json.load(open(f"{rd}/eval.json"))
            sd0 = torch.load(f"{rd}/bitmodel.pt", map_location=dev)
            m = build(ev["info"]["overrides"], f"{rd}/bitmodel.pt", dev, T=vz.shape[0])
            with torch.no_grad():        # all frames must reproduce the logged PSNR; phase k = every 5th frame from k
                full = float(score(m, vz, list(range(vz.shape[0])), mean, std, px))
                ph = [round(float(score(m, vz, list(range(k, vz.shape[0], a.every)), mean, std, px)), 3) for k in range(a.every)]
            print("CHECK", vid, arm, "all frames", round(full, 4), "logged", round(ev["final"]["summary"]["psnr"], 4), "phases", ph,
                  flush=True)
            r = {}
            for name, rec in USE.items():
                b = apply(m, sd0, rec) if rec else 4 * sum(p.numel() for p in m.parameters())
                with torch.no_grad():
                    r[name] = [round(float(score(m, vz, idx, mean, std, px)), 4), b]
            res[f"{vid}/{arm}"] = r
            print("RESULT", vid, arm, json.dumps(r), flush=True)
            json.dump(res, open(a.json, "w"), indent=1)
            del m, sd0
            torch.cuda.empty_cache()
    if missing:
        raise SystemExit(f"INCOMPLETE: {len(missing)} runs missing")
    ok = True
    for arm in ARMS:
        loss = sum(res[f"{v}/{arm}"]["fp32"][0] - res[f"{v}/{arm}"]["mixed"][0] for v in OTHERS) / len(OTHERS)
        ok &= loss <= 0.10
        print(f"{arm} mean mixed loss {loss:.3f} dB (bar 0.10)")
    gap = {k: sum(res[f"{v}/b8"][k][0] - res[f"{v}/b1"][k][0] for v in OTHERS) / len(OTHERS) for k in USE}
    ok &= abs(gap["mixed"] - gap["fp32"]) <= 0.10
    print("b8 - b1 mean gap", {k: round(x, 3) for k, x in gap.items()})
    print("VERDICT", "PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
