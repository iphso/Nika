"""§25 how static / noisy / hard is each clip? CPU. python static25.py name=dir ... -> one json line each
Luma in 0-255. act = per-pixel temporal std over the first 132 frames, on 8x8 block means (so sensor noise averages out).
static_frac = share of blocks with act < 1; dpsnr = PSNR of 'repeat the previous frame'; bgpsnr = PSNR of the temporal-mean image;
noise = median over blocks of the std of the high-pass frame difference / sqrt 2 in the calmest 20% of blocks."""
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image


def lum(p):
    a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
    return a @ np.array([.299, .587, .114], dtype=np.float32)


def block(x, k=8):
    H, W = x.shape[-2] // k * k, x.shape[-1] // k * k
    return x[..., :H, :W].reshape(*x.shape[:-2], H // k, k, W // k, k)


for a in sys.argv[1:]:
    name, d = a.split("=")
    fs = sorted(glob.glob(d + "/*.png"))[:132]
    with ThreadPoolExecutor(8) as ex:
        v = np.stack(list(ex.map(lum, fs)))
    p = lambda m: float(10 * np.log10(255 ** 2 / max(m, 1e-9)))
    b = block(v).mean((-3, -1))
    act = b.std(0)
    dif = v[1:] - v[:-1]
    hp = dif - 0.25 * (np.roll(dif, 1, 1) + np.roll(dif, -1, 1) + np.roll(dif, 1, 2) + np.roll(dif, -1, 2))
    nb = np.sqrt((block(hp) ** 2).mean((-3, -1)).mean(0) / 1.25 / 2)
    calm = act <= np.quantile(act, 0.2)
    gx = np.abs(np.diff(v[::16], axis=2)).mean()
    print(json.dumps({"video": name, "shape": v.shape, "static_frac": round(float((act < 1).mean()), 3), "static_frac2": round(float((act < 2).mean()), 3),
                      "act_med": round(float(np.median(act)), 2), "dpsnr": round(p((dif ** 2).mean()), 2),
                      "bgpsnr": round(p(((v - v.mean(0)) ** 2).mean()), 2), "noise": round(float(np.median(nb[calm])), 2), "gradx": round(float(gx), 2)}), flush=True)
