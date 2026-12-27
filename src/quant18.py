"""§18C trained checkpoints vs depth: (1) weight quantization, (2) PSNR through the fused deploy.

  python quant18.py <runs dir with explore16/ explore17/> <uvg frame root> --json out.json

Weights only (activations as trained), nika-well bpp.quant: per-channel symmetric n-bit, 1-D tensors fp16.
Variants: Q8 / Q6 on everything, on the refiner only, on everything but the refiner. PSNR on every 5th frame, eager
model at the trained precision; delta vs the unquantized model. Bytes count the shared refiner ONCE (state_dict
repeats it per segment, so bpp.py's own totals overcharge deep refiners)."""
import argparse
import json
import os

import bench17d                                  # hides argv from explore08; keeps it in ARGV
import torch
from bench04 import Shim, deployed
from bench17d import build
from bpp import coded_bytes, quant
from prec10 import score

RUNS = [(a, v, s) for v in ("ready", "jockey") for a in ("b1", "b2", "b4", "b8") for s in (1, 2)]


@torch.no_grad()
def quantized(m, sd0, n, part):
    """load the n-bit weights of part (all / ref / rest) into m; returns the coded bytes of the whole model"""
    m.load_state_dict(sd0)
    tot = 0
    for k, p in m.named_parameters():            # shared parameters appear once
        hit = part == "all" or (("upres.ref." in k) == (part == "ref"))
        x = p.detach().float()
        if x.ndim > 1:
            q, dq, ns = quant(x.cpu(), n)
            tot += coded_bytes(q) + 2 * ns
        else:
            dq = x.half().float()
            tot += 2 * x.numel()
        if hit:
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
    import torch._dynamo.config as dc
    dc.recompile_limit = 64
    dc.fail_on_recompile_limit_hit = True
    from well_data import load_trajectory
    dev = torch.device("cuda")
    res, cur = {}, None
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

        def psnr(mod):
            with torch.no_grad():
                return round(float(score(mod, vz, idx, mean, std, px)), 4)
        r = {"logged_all_frames": ev["final"]["summary"]["psnr"], "params": sum(p.numel() for p in m.parameters()),
             "eager": psnr(m)}
        for n in (8, 6):
            for part in ("all", "ref", "rest"):
                b = quantized(m, sd0, n, part)
                r[f"Q{n}_{part}"] = psnr(m)
                if part == "all":
                    r[f"Q{n}_bytes"] = b
        m.load_state_dict(sd0)
        assert psnr(m) == r["eager"]
        from fused2 import swap_deploy
        swap_deploy(m, dot="bf16", mixed=True)
        r["fused"] = psnr(Shim(m, deployed(m, "bf16")[0]))
        res[f"{vid}/{arm}_s{s}"] = r
        print("RESULT", vid, arm, s, json.dumps(r), flush=True)
        json.dump(res, open(a.json, "w"), indent=1)
        del m, sd0
        torch._dynamo.reset()
        torch.cuda.empty_cache()
    print("DONE", len(res), flush=True)


if __name__ == "__main__":
    main()
