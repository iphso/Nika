"""§20 residual anatomy of the 30-minute models: what is still wrong after the refiner, and what did depth fix?

  python resid20.py <video> <frame dir> <runs dir> <out dir>

Arms (seed 1): c0f (1 block), b4bf, b8bf at 30 min; b1, b8 at 120 min (undertrained vs structural); ready / jockey also b8 120 min
seed 2 (seed-shared error). Definitions follow nika-well §28 / §35 / §37 / §48b so the numbers can be compared.
Writes <out>/<video>.json, <out>/pred/<arm>.npy (uint8, c0f_t30 and b8bf_t30 only, for probe36), <out>/<video>_maps.npz, <out>/<video>.png."""
import json
import os
import sys

ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
import numpy as np
import torch
import torch.nn.functional as F

import common  # noqa: F401
from bench17d import build
from fit import make_decoder
from well_data import load_trajectory

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
dev = torch.device("cuda")
FS = [0, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1]          # cycles/px, radial; 1/8 = the 4x latent's Nyquist
FT = [0, 1e-9, 1 / 128, 1 / 32, 1 / 8, 0.51]                        # cycles/frame; first bin = static
NB = 5


def runs(v, root):
    a = {"c0f_t30": f"explore15/{v}/c0f_t30_s1", "b4bf_t30": f"explore19/{v}/b4bf_t30_s1", "b8bf_t30": f"explore19/{v}/b8bf_t30_s1"}
    rj = v in ("ready", "jockey")
    a["b1_t120"] = f"explore{16 if rj else 17}/{v}/b1_t120_s1"
    a["b8_t120"] = f"explore{17 if rj else 18}/{v}/b8_t120_s1"
    if rj:
        a["b8_t120_s2"] = f"explore17/{v}/b8_t120_s2"
    return {k: os.path.join(root, p) for k, p in a.items()}


def f32(u8):
    return u8.float() / 255


@torch.no_grad()
def decode(rd, vid, mean, std, T):
    ev = json.load(open(f"{rd}/eval.json"))
    m = build(ev["info"]["overrides"], f"{rd}/bitmodel.pt", dev, T=T)
    dec = make_decoder(m)
    out = torch.empty(vid.shape, dtype=torch.uint8, device=dev)
    fr = []
    for a in range(0, T, 8):
        idx = torch.arange(a, min(a + 8, T), device=dev)
        p = (dec(idx).float() * std[None, :, None, None] + mean[None, :, None, None]).clamp(0, 1)
        fr.append(10 * torch.log10(1 / (p - f32(vid[idx])).pow(2).flatten(1).mean(1).clamp_min(1e-10)))
        out[idx] = (p * 255).round().to(torch.uint8)
    got, ref = float(torch.cat(fr).mean()), ev["final"]["summary"].get("psnr_frame")
    ok = ref is not None and abs(got - ref) < 0.05
    print(f"GATE psnr_frame {got:.3f} vs logged {ref} {'ok' if ok else 'MISMATCH'}", flush=True)
    segs = [list(map(int, s)) for s in m.segment_ranges]
    del m, dec
    torch.cuda.empty_cache()
    return out, {"psnr_frame": got, "logged_psnr_frame": ref, "gate_ok": ok, "epochs": ev["epochs_done"],
                 "s_per_epoch": ev["s_per_epoch"], "segments": segs}


@torch.no_grad()
def bands(get, T, H, W):
    """[n_fs, n_ft] energy, summing to the mean square of the (channel-mean-free if asked) field; 3 channels averaged."""
    fy, fx = torch.fft.fftfreq(H, device=dev)[:, None], torch.fft.rfftfreq(W, device=dev)[None]
    bs = torch.bucketize(torch.sqrt(fy ** 2 + fx ** 2), torch.tensor(FS[1:-1], device=dev), right=True)
    bt = torch.bucketize(torch.fft.fftfreq(T, device=dev).abs(), torch.tensor(FT[1:-1], device=dev), right=True)
    w = torch.full((W // 2 + 1,), 2.0, device=dev)
    w[0] = 1
    if W % 2 == 0:
        w[-1] = 1
    out = torch.zeros(len(FS) - 1, len(FT) - 1, dtype=torch.float64, device=dev)
    for c in range(3):
        X = torch.fft.rfft2(get(c))                                  # [T, H, W/2+1]
        for a in range(0, X.shape[2], 128):                          # time FFT in x-frequency slabs
            P = torch.fft.fft(X[:, :, a:a + 128], dim=0).abs().pow(2) * w[a:a + 128]
            for j in range(out.shape[1]):
                Pj = P[bt == j].sum(0, dtype=torch.float64)
                out[:, j] += torch.bincount(bs[:, a:a + 128].flatten(), Pj.flatten(), out.shape[0])
        del X
    return (out / (T * H * W) ** 2 / 3).cpu().numpy()


@torch.no_grad()
def main():
    v, frames, root, outd = ARGS
    os.makedirs(f"{outd}/pred", exist_ok=True)
    arr, _, _ = load_trajectory(frames, 0)
    x = torch.from_numpy(arr)
    mean, std = x.mean(dim=(0, 2, 3)).to(dev), x.std(dim=(0, 2, 3)).clamp_min(1e-12).to(dev)      # as fit.py
    T, C, H, W = x.shape
    gt = torch.empty(x.shape, dtype=torch.uint8, device=dev)
    for t in range(T):
        gt[t] = (x[t].to(dev) * 255).round().to(torch.uint8)
    assert (f32(gt[0]).cpu() - x[0]).abs().max() < 1e-6
    del x, arr
    P, res = {}, {"video": v, "shape": [T, C, H, W], "fs": FS, "ft": FT, "arms": {}}
    for k, rd in runs(v, root).items():
        if not os.path.exists(f"{rd}/bitmodel.pt"):
            print("MISSING", rd, flush=True)
            continue
        P[k], res["arms"][k] = decode(rd, gt, mean, std, T)
    names = list(P)
    n = len(names)

    # --- 3D spectra: error share per band, and how much of GT's band energy is reproduced
    mu = torch.stack([f32(gt[:, c]).mean() for c in range(3)])
    Bg = bands(lambda c: f32(gt[:, c]) - mu[c], T, H, W)
    res["gt_bands"] = Bg.tolist()
    # white-noise level that would explain GT's most noise-like corner (fs > 1/4, ft > 1/8): only a rough reference
    for k in names:
        Br = bands(lambda c: f32(gt[:, c]) - f32(P[k][:, c]), T, H, W)
        Bp = bands(lambda c: f32(P[k][:, c]) - mu[c], T, H, W)
        cross = (Bg + Bp - Br) / 2                                   # Re <G, P> per band
        res["arms"][k].update(bands=Br.tolist(), pred_bands=Bp.tolist(), mse=float(Br.sum()),
                              wiener_mse=float((Bg - np.clip(cross, 0, None) ** 2 / np.maximum(Bp, 1e-20)).sum()))
        print("bands", k, "mse", f"{Br.sum():.3e}", "by fs", np.round(Br.sum(1) / Br.sum(), 3).tolist(),
              "by ft", np.round(Br.sum(0) / Br.sum(), 3).tolist(), flush=True)

    # --- one pass over frames: strata, cells, phase, correlations, maps
    z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)
    k1 = torch.exp(-torch.arange(-3, 4, device=dev).float() ** 2 / 2)
    k1 = k1 / k1.sum()

    def blur(y):                                                     # y [C, H, W], sigma 1
        y = F.conv2d(F.pad(y[:, None], (3, 3, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1))
        return F.conv2d(F.pad(y, (0, 0, 3, 3), mode="replicate"), k1.view(1, 1, -1, 1))[:, 0]

    def struct_motion(t):
        g = blur(f32(gt[t]))
        gx, gy = F.pad(g[:, :, 1:] - g[:, :, :-1], (0, 1)), F.pad(g[:, 1:] - g[:, :-1], (0, 0, 0, 1))
        mo = (f32(gt[min(t + 1, T - 1)]) - f32(gt[max(t - 1, 0)])).abs().mean(0)
        return torch.sqrt(gx ** 2 + gy ** 2).mean(0), mo
    S, M = [], []
    gen = torch.Generator(device=dev).manual_seed(0)
    for t in np.linspace(1, T - 2, 16).round().astype(int):
        s, m = struct_motion(int(t))
        i = torch.randint(0, s.numel(), (120_000,), device=dev, generator=gen)
        S.append(s.flatten()[i])
        M.append(m.flatten()[i])
    q = torch.linspace(0, 1, NB + 1, device=dev)[1:-1]
    qs, qm = torch.quantile(torch.cat(S), q), torch.quantile(torch.cat(M), q)
    E, cnt = z(n, NB * NB), z(NB * NB)
    CELL = (2, 4, 8, 16)
    cell, cross, lag = z(n, len(CELL)), z(n, n), z(n)
    phase, fm, emap = z(n, 4, 4), z(n, T), z(n, H // 8, W // 8)
    blk = torch.empty(n, T, H // 8, W // 8, device=dev)
    chan = z(n, C)
    fr2 = torch.sqrt(torch.fft.fftfreq(H, device=dev)[:, None] ** 2 + torch.fft.rfftfreq(W, device=dev)[None] ** 2)
    b2 = torch.bucketize(fr2, torch.tensor(FS[1:-1], device=dev), right=True)
    w2 = torch.full_like(fr2, 2.0)
    w2[:, 0] = 1
    w2[:, -1] = 1
    bcross = z(len(FS) - 1, n, n)
    prev = None
    for t in range(T):
        g = f32(gt[t])
        r = torch.stack([g - f32(P[k][t]) for k in names])           # [n, C, H, W]
        e = r.double().pow(2).sum(1)                                 # [n, H, W]
        s, m = struct_motion(t)
        ix = (torch.bucketize(s, qs) * NB + torch.bucketize(m, qm)).flatten()
        cnt += torch.bincount(ix, minlength=NB * NB)
        for i in range(n):
            E[i] += torch.bincount(ix, e[i].flatten(), NB * NB)
        phase += e.view(n, H // 4, 4, W // 4, 4).sum((1, 3))
        b = F.avg_pool2d(e.float()[:, None], 8)[:, 0] / C
        blk[:, t] = b
        emap += b
        fm[:, t] = e.mean((1, 2)) / C
        chan += r.double().pow(2).mean((2, 3))
        for j, c in enumerate(CELL):
            rr = r[..., :H // c * c, :W // c * c]
            cell[:, j] += c * c * F.avg_pool2d(rr, c).double().pow(2).sum((1, 2, 3))
        fl = r.flatten(1)
        cross += (fl @ fl.T).double()
        if prev is not None:
            lag += (fl.double() * prev.flatten(1).double()).sum(1)
        prev = r
        if t % 4 == 0:
            X = torch.fft.rfft2(r)
            for i in range(n):
                for j in range(i, n):
                    c = ((X[i] * X[j].conj()).real.sum(0) * w2).double()
                    y = torch.bincount(b2.flatten(), c.flatten(), len(FS) - 1)
                    bcross[:, i, j] += y
                    if j != i:
                        bcross[:, j, i] += y
    tot = torch.diagonal(cross)
    d = torch.sqrt(torch.diagonal(bcross, dim1=1, dim2=2))
    res.update(names=names, corr=(cross / torch.sqrt(tot[:, None] * tot[None])).tolist(),
               band_corr=(bcross / (d[:, :, None] * d[:, None])).tolist(), structure_edges_255=(qs * 255).tolist(),
               motion_edges_255=(qm * 255).tolist(), strata_pixels=(cnt / cnt.sum()).view(NB, NB).tolist())
    for i, k in enumerate(names):
        a = res["arms"][k]
        fi = blk[i].flatten()
        so = torch.sort(fi, descending=True)[0].double()
        mp = emap[i] / T
        ms = torch.sort(mp.flatten(), descending=True)[0]
        ph = phase[i] / phase[i].mean()
        edge = torch.ones(4, 4, dtype=torch.bool, device=dev)
        edge[1:3, 1:3] = False
        near = torch.zeros(T, dtype=torch.bool, device=dev)
        for x0, x1 in a["segments"]:
            for y in (x0, x1 - 1):
                if 2 < y < T - 3:
                    near[max(0, y - 1):y + 2] = True
        a.update(strata_share=(E[i] / E[i].sum()).view(NB, NB).tolist(),
                 strata_mse=(E[i] / cnt.clamp_min(1) / C).view(NB, NB).tolist(),
                 cell_share={c: float(cell[i, j] / tot[i]) for j, c in enumerate(CELL)}, lag1=float(lag[i] / tot[i]),
                 phase=ph.tolist(), phase_edge_over_interior=float(ph[edge].mean() / ph[~edge].mean()),
                 frame_mse=fm[i].tolist(), chan_mse=(chan[i] / T).tolist(),
                 seam_mse_ratio=float(fm[i][near].mean() / fm[i][~near].mean()) if near.any() else None,
                 border8_mse_ratio=float(torch.cat([mp[0], mp[-1], mp[:, 0], mp[:, -1]]).mean() / mp[1:-1, 1:-1].mean()),
                 worst_blocks={"xyt_1pct": float(so[:len(so) // 100].sum() / so.sum()), "xyt_10pct": float(so[:len(so) // 10].sum() / so.sum()),
                               "map_10pct": float(ms[:len(ms) // 10].sum() / ms.sum())})
        print(k, json.dumps({q_: a[q_] for q_ in ("psnr_frame", "cell_share", "lag1", "phase_edge_over_interior", "seam_mse_ratio",
                                                  "border8_mse_ratio", "worst_blocks")}), flush=True)
    print("corr", names, np.round(np.array(res["corr"]), 3).tolist(), flush=True)
    json.dump(res, open(f"{outd}/{v}.json", "w"))
    np.savez_compressed(f"{outd}/{v}_maps.npz", names=names, emap=(emap / T).float().cpu().numpy())
    for k in ("c0f_t30", "b8bf_t30"):
        if k in P:
            np.save(f"{outd}/pred/{k}.npy", P[k].cpu().numpy())
    # picture: the 256 px window where b8bf's error is largest at its median frame, GT / c0f / b8bf / |error| x8 of both
    if "b8bf_t30" in P and "c0f_t30" in P:
        from PIL import Image
        i = names.index("b8bf_t30")
        t = int(torch.argsort(fm[i])[T // 2])
        wm = F.avg_pool2d(blk[i, t][None, None], 32, 8)[0, 0]
        y, xx = divmod(int(wm.argmax()), wm.shape[1])
        y, xx = y * 64, xx * 64
        cr = lambda u: f32(u[t, :, y:y + 256, xx:xx + 256])
        g = cr(gt)
        row = [g, cr(P["c0f_t30"]), cr(P["b8bf_t30"])] + [((g - cr(P[k])).abs() * 8).clamp(0, 1) for k in ("c0f_t30", "b8bf_t30")]
        im = (torch.cat(row, 2).permute(1, 2, 0) * 255).byte().cpu().numpy()
        Image.fromarray(im).save(f"{outd}/{v}.png")
        print("crop", {"frame": t, "y": y, "x": xx}, flush=True)
    print("DONE", v, flush=True)


if __name__ == "__main__":
    main()
