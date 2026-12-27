"""§17 decode time vs refiner depth. b1 / b2 / b4: the §16 ready 120-min s1 runs (also PSNR through each deploy);
b8: random weights, time only. Variants: stock_train (compiled eager model, train precision) and fused10_mixed (§10 deploy;
refiner blocks between the first and last run as plain fused ConvNeXt kernels). One model at a time with a dynamo
reset in between, 3 rounds (the second in reverse order), median.

  python bench17d.py <explore16 dir> <ready frame dir> [--every 5] [--json out.json]"""
import argparse
import json
import os
import sys

import torch

ARGV, sys.argv = sys.argv[1:], sys.argv[:1]      # explore08 parses sys.argv at import
import common  # noqa: F401
import depth17  # noqa: F401  (registers b8)
from bench04 import Shim, deployed
from common import cuda_time
from explore08 import match, n_params, overrides
from fit import build_model
from prec10 import score
from prof01 import fp32_complex


def build(o, sd, dev, T=600):
    o = json.loads(json.dumps(o))
    o["scale"]["refine"]["compile"] = False
    torch.manual_seed(0)
    m = build_model("xs2", 1080, 1920, T, 3, dev, o)
    if sd is not None:
        m.load_state_dict(torch.load(sd, map_location=dev))
    return m.eval()


def check(dev):
    """fused10_mixed vs the eager model (perturbed random weights, uncompiled), one frame; no data needed"""
    from fused2 import swap_deploy
    for arm in ("b1", "b2", "b4", "b8"):
        m = build(match(arm, n_params(overrides("c0")))[0], None, dev)
        t = torch.tensor([0.31], device=dev)
        with torch.no_grad():
            for p in m.models[0].upres.parameters():
                p.add_(0.02 * torch.randn_like(p))
            y0 = m.forward_segment(0, t).float()
            n = swap_deploy(m, dot="bf16", mixed=True)
            fp32_complex(m)                     # as bench04.deployed does
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y1 = m.forward_segment(0, t).float()
        print(f"CHECK {arm} swapped {n} shapes {tuple(y0.shape)} {tuple(y1.shape)} rel diff "
              f"{((y1 - y0).norm() / y0.norm()).item():.1e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("frames")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--time_only", action="store_true")
    ap.add_argument("--json", default=None)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    if ARGV == ["--check"]:
        return check(dev)
    a = ap.parse_args(ARGV)
    import torch._dynamo.config as dc
    dc.recompile_limit = 64
    dc.fail_on_recompile_limit_hit = True       # past the limit dynamo silently runs eager (first run, job 2368389)

    def make(arm, var):
        rd = os.path.join(a.runs, "ready", f"{arm}_t120_s1")
        trained = arm != "b8"
        o = json.load(open(f"{rd}/eval.json"))["info"]["overrides"] if trained else match(arm, n_params(overrides("c0")))[0]
        m = build(o, f"{rd}/bitmodel.pt" if trained else None, dev)
        if var == "fused10_mixed":
            from fused2 import swap_deploy
            swap_deploy(m, dot="bf16", mixed=True)
        return m, deployed(m, "bf16" if var == "fused10_mixed" else "train")[0]

    keys = [(arm, var) for arm in ("b1", "b2", "b4", "b8") for var in ("stock_train", "fused10_mixed")]
    res = {f"{x}/{v}": {} for x, v in keys}
    ts = {}
    for order in (keys, keys[::-1], keys):      # one model at a time, dynamo reset in between; 3 rounds
        for arm, var in order:
            m, fwd = make(arm, var)
            for B in (1, 8):
                t = torch.linspace(0.1, 0.9, B, device=dev)
                ts.setdefault((arm, var, B), []).append(cuda_time(lambda: fwd(0, t), iters=40, warmup=15) / B)
            del m, fwd
            torch._dynamo.reset()
            torch.cuda.empty_cache()
    for (arm, var, B), x in ts.items():
        x.sort()
        res[f"{arm}/{var}"].update({f"bs{B}_ms": round(x[1], 4), f"bs{B}_range": [round(x[0], 4), round(x[-1], 4)]})
    if not a.time_only:
        from well_data import load_trajectory
        vid, _, _ = load_trajectory(a.frames, 0)
        v = torch.from_numpy(vid)
        mean, std = v.mean(dim=(0, 2, 3)), v.std(dim=(0, 2, 3)).clamp_min(1e-12)
        px = (v.min(), (v.max() - v.min()).clamp_min(1e-12))
        vz = (v - mean[None, :, None, None]) / std[None, :, None, None]
        del v, vid
        mean, std = mean.to(dev), std.to(dev)
        idx = list(range(0, vz.shape[0], a.every))
        for arm, var in keys:
            if arm != "b8":
                m, fwd = make(arm, var)
                res[f"{arm}/{var}"]["psnr"] = round(score(Shim(m, fwd), vz, idx, mean, std, px), 4)
                del m, fwd
                torch._dynamo.reset()
    for k, r in res.items():
        print("RESULT", k, json.dumps(r), flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
