"""§20 CNN probe, stabilised. Same net and split as nika-well probe36 (3 frames in, depth 10 = RF 21 px, width 64, even 8-frame chunks
train, odd held out), but trained so it cannot silently collapse: target scaled to unit RMS, warmup + cosine, gradient clipping,
fixed steps, two inits. probe36's own runs gave train gain <= 0.004 dB on 7 of 14 decodes (its zero-output solution).

  R28=<out dir with pred/> UVG=<frames root> python probe20.py <video> <arm> <steps> <init seed> <out.json>
  python probe20.py gate <video> <frame dir> <run dir>...     (decode with the refiner in bf16 vs fp32: why is the eager decode low?)"""
import json
import math
import os
import sys

ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
import numpy as np
import torch
import torch.nn.functional as F

import common  # noqa: F401

dev = torch.device("cuda")


def probe(v, arm, steps, seed, out):
    from ops35 import CHUNK, f32, load_gt, load_pred, triple
    from probe36 import CNN
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    gt, pred = load_gt(v, dev), load_pred(v, arm, dev)
    T, C, H, W = gt.shape
    ch = np.arange(T) // CHUNK
    tr, te = np.where(ch % 2 == 0)[0], np.where(ch % 2 == 1)[0]
    rms = math.sqrt(np.mean([float((f32(gt[t]) - f32(pred[t])).pow(2).mean()) for t in tr[::8]]))
    torch.manual_seed(seed)
    net = CNN(C, 3, 64, 10).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    cs, curve, run = 256, [], []
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / steps))
        P, R = [], []
        for t in tr[torch.randint(0, len(tr), (8,), generator=gen).numpy()]:
            y, x = (int(torch.randint(0, n - cs + 1, (1,), generator=gen)) // 4 * 4 for n in (H, W))
            p = triple(pred, int(t))[:, :, y:y + cs, x:x + cs]
            P.append(p)
            R.append(f32(gt[t, :, y:y + cs, x:x + cs]) - p[1])
        R = torch.stack(R) / rms
        loss = F.mse_loss(net(torch.stack(P)), R)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        run.append((loss.detach(), R.pow(2).mean()))
        if (s + 1) % 2000 == 0:
            a, b = (float(torch.stack(z).mean()) for z in zip(*run))
            curve.append(10 * math.log10(b / a))
            run = []
            print(v, arm, s + 1, f"batch gain {curve[-1]:.3f} dB", flush=True)
    res = {"video": v, "arm": arm, "steps": steps, "seed": seed, "curve": curve}
    with torch.no_grad():
        for nm, fr in (("tr", tr[::4]), ("te", te)):
            e0 = e1 = 0.0
            for t in fr:
                p = triple(pred, int(t))
                r = f32(gt[t]) - p[1]
                e0 += float(r.double().pow(2).sum())
                e1 += float((r - net(p[None])[0] * rms).double().pow(2).sum())
            res[f"dB_{nm}"] = 10 * math.log10(e0 / e1)
    print("PROBE", json.dumps({k: x for k, x in res.items() if k != "curve"}), flush=True)
    json.dump(res, open(out, "w"))


@torch.no_grad()
def gate(v, frames, *rds):
    from bench17d import build
    from fit import make_decoder
    from well_data import load_trajectory
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    x = torch.from_numpy(load_trajectory(frames, 0)[0])
    mean, std = x.mean(dim=(0, 2, 3)).to(dev), x.std(dim=(0, 2, 3)).clamp_min(1e-12).to(dev)
    for rd in rds:
        ev = json.load(open(f"{rd}/eval.json"))
        for bf in (True, False):
            o = json.loads(json.dumps(ev["info"]["overrides"]))
            o["scale"]["refine"]["bf16"] = bf
            dec = make_decoder(build(o, f"{rd}/bitmodel.pt", dev, T=x.shape[0]))
            fr = []
            for a in range(0, x.shape[0], 8):
                i = torch.arange(a, min(a + 8, x.shape[0]))
                p = (dec(i.to(dev)).float() * std[None, :, None, None] + mean[None, :, None, None]).clamp(0, 1)
                fr.append(10 * torch.log10(1 / (p - x[i].to(dev)).pow(2).flatten(1).mean(1)))
            print("REFGATE", rd.split("runs/")[-1], "refiner", "bf16" if bf else "tf32", f"{float(torch.cat(fr).mean()):.3f}",
                  "logged", round(ev["final"]["summary"]["psnr_frame"], 3), flush=True)


if __name__ == "__main__":
    if ARGS[0] == "gate":
        gate(*ARGS[1:])
    else:
        probe(ARGS[0], ARGS[1], int(ARGS[2]), int(ARGS[3]), ARGS[4])
