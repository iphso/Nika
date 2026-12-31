"""§25D error by region: per-frame 8x8 block MSE of our runs (decoded here) next to HiNeRV's (hin25.py's blockmse.pt), split by how much each block moves.
  region25.py            -> one json line per (clip, size): block-activity quintiles, share of total MSE and PSNR in each, ours / HiNeRV"""
import contextlib
import glob
import io
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import common  # noqa: F401
import fit
import grid24 as g
import probe25 as p25

dev = torch.device("cuda")
R = p25.RUNS


def gt(d):
    fs = sorted(glob.glob(d + "/*.png"))
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in fs])).permute(0, 3, 1, 2)


@torch.no_grad()
def ours(path, v, over):
    with contextlib.redirect_stdout(io.StringIO()):
        m = fit.build_model("xs2", 720, 1280, 132, 3, dev, over)
    m.load_state_dict(torch.load(path + "/bitmodel.pt", map_location=dev))
    m.eval()
    x = v.float() / 255
    mu, sd = x.mean((0, 2, 3)), torch.stack([x[:, c].double().std() for c in range(3)]).float()
    out = []
    for i in range(132):
        p = m.forward_segment(0, torch.tensor([i / 131], device=dev))
        p = p.reshape(1, 3, 720, 1280).float() * sd.to(dev)[None, :, None, None] + mu.to(dev)[None, :, None, None]
        e = (p.clamp(0, 1) - x[i:i + 1].to(dev)).pow(2).mean(1, keepdim=True)
        out.append(F.avg_pool2d(e, 8)[:, 0].cpu())
    return torch.cat(out)


M = json.load(open(g.MATCH))
db = lambda m: round(float(-10 * torch.log10(m)), 2)
for clip in ("bunny",) + p25.CROP_VIDS:
    d = f"{g.SCR}/bunny" if clip == "bunny" else f"{p25.CROPS}/{clip}/bunny"
    v = gt(d)
    L = F.avg_pool2d((v.float() * torch.tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True), 8)[:, 0]
    st = L.std(0)                                                   # over the clip
    ch = (L[1:] - L[:-1]).abs().mean(0)                             # frame to frame
    for size in ("0.75", "3"):
        q = M[f"bunny|{size}"]
        path = f"{g.B}/bunny{size}/bunny_s1" if clip == "bunny" else f"{R}/crop/{clip}_{size}_s1"
        hp = f"{R}/hinerv/{clip}_{size}_s1/blockmse.pt"
        if not (os.path.exists(path + "/bitmodel.pt") and os.path.exists(hp)):
            print("missing", clip, size)
            continue
        eo, eh = ours(path, v, g.ov(q["r"], q["c"], False)), torch.load(hp)
        rec = {"clip": clip, "size": size, "psnr_ours": round(float((-10 * torch.log10(eo.mean((1, 2)))).mean()), 3), "psnr_hin": round(float((-10 * torch.log10(eh.mean((1, 2)))).mean()), 3)}
        for nm, a in (("std", st), ("step", ch)):
            qs = torch.quantile(a.flatten(), torch.tensor([.2, .4, .6, .8]))
            b = torch.bucketize(a, qs)
            rec[nm] = [{"act": round(float(a[b == k].mean()), 2), "ours": db(eo[:, b == k].mean()), "hin": db(eh[:, b == k].mean()),
                        "share_ours": round(float(eo[:, b == k].sum() / eo.sum()), 3), "share_hin": round(float(eh[:, b == k].sum() / eh.sum()), 3)} for k in range(5)]
        print(json.dumps(rec), flush=True)
