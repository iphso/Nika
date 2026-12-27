"""§18C follow-up (EXPLORATORY, designed after seeing quant18's Q8 losses): which weights cause the 8-bit loss, and does a
mixed recipe keep the depth gain? Same runs, frames and scoring as quant18.py. A recipe = bits per group; 16 = fp16.
Groups: basis (Tucker + grids), opin (the operators' input 1x1, §10's bf16-sensitive layer), op (rest of the operators),
dec (segment decoder), ref (shared refiner).
  python quant18b.py <runs> <uvg frame root> --json out.json"""
import argparse
import json

import bench17d
import torch
from bench17d import build
from bpp import coded_bytes, quant
from prec10 import score
from quant18 import RUNS

G = ("basis", "opin", "op", "dec", "ref")


def group(k):
    if "upres.ref." in k:
        return "ref"
    if "upres." in k:
        return "dec"
    if "operators." in k:
        return "opin" if "operator_head.0." in k else "op"
    return "basis"


REC = {"fp16": dict.fromkeys(G, 16)}
REC.update({f"Q8_{g}": {**REC["fp16"], g: 8} for g in G})
REC["Q8_basis_dec"] = {**REC["fp16"], "basis": 8, "dec": 8}
for n in (10, 12):
    REC[f"Q8_basis_nets{n}"] = {**dict.fromkeys(G, n), "basis": 8}
REC["Q10_all"] = dict.fromkeys(G, 10)


@torch.no_grad()
def apply(m, sd0, rec):
    m.load_state_dict(sd0)
    tot = 0
    for k, p in m.named_parameters():
        x, n = p.detach().float(), rec[group(k)]
        if x.ndim > 1 and n < 16:
            q, dq, ns = quant(x.cpu(), n)
            tot += coded_bytes(q) + 2 * ns
        else:
            dq = x.half().float()
            tot += 2 * x.numel()
        p.copy_(dq.to(p))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("frames")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--json", required=True)
    a = ap.parse_args(bench17d.ARGV)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    from well_data import load_trajectory
    dev, res, cur = torch.device("cuda"), {}, None
    for arm, vid, s in RUNS:
        if vid != cur:
            raw, _, _ = load_trajectory(f"{a.frames}/{vid}", 0)
            v = torch.from_numpy(raw)
            mean, std = v.mean(dim=(0, 2, 3)), v.std(dim=(0, 2, 3)).clamp_min(1e-12)
            px = (v.min(), (v.max() - v.min()).clamp_min(1e-12))
            vz = (v - mean[None, :, None, None]) / std[None, :, None, None]
            del v, raw
            mean, std, cur = mean.to(dev), std.to(dev), vid
            idx = list(range(0, vz.shape[0], a.every))
        rd = f"{a.runs}/{'explore17' if arm == 'b8' else 'explore16'}/{vid}/{arm}_t120_s{s}"
        ev = json.load(open(f"{rd}/eval.json"))
        sd0 = torch.load(f"{rd}/bitmodel.pt", map_location=dev)
        m = build(ev["info"]["overrides"], f"{rd}/bitmodel.pt", dev)
        r = {}
        for name, rec in {"fp32": None, **REC}.items():
            b = apply(m, sd0, rec) if rec else 4 * sum(p.numel() for p in m.parameters())
            with torch.no_grad():
                r[name] = [round(float(score(m, vz, idx, mean, std, px)), 4), b]
        res[f"{vid}/{arm}_s{s}"] = r
        print("RESULT", vid, arm, s, json.dumps(r), flush=True)
        json.dump(res, open(a.json, "w"), indent=1)
        del m, sd0
        torch.cuda.empty_cache()
    print("DONE", len(res), flush=True)


if __name__ == "__main__":
    main()
