"""§23B scorer: every explore23 run as a decoder would see it. Cores on their stored n-bit grid, everything else by §18C's recipe
(factors, grids, decoder 8-bit; operators + refiner + 1-D fp16), whole-model bytes, psnr_frame on every 5th frame.
  python score23.py <vid> --json out.json [--root explore23] [--minutes 30]"""
import argparse
import json
import os

import torch

import common
from bpp import coded_bytes
from quant23 import RUNS, ec, fix, get_G, heads, load, planes, rest_bytes, set_G
from sparsecore import quantize_core


# float-trained runs of the stock model at other sizes (§23D); scored exactly like ref
FLOAT = {"ref": "explore21/{v}/seg1_b8bf_c23_t30_s1", "s3": "grid24/uvg3/{v}_s1", "s4": "sweep23d/uvg4/{v}_s1", "s12": "grid24/uvg12/{v}_s1"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid")
    ap.add_argument("--json", required=True)
    ap.add_argument("--root", default="explore23")
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--arms", default="f5,q4,q2,q2h,q1", help="ref / s3 / s4 / s12 = float runs, put on the same n-bit grids after training")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    from fit import make_decoder
    from well_data import load_trajectory
    dev = torch.device("cuda")
    raw, _, _ = load_trajectory(f"{common.UVG}/{a.vid}", 0)
    v = torch.from_numpy(raw)
    mean = v.mean(dim=(0, 2, 3)).to(dev)[None, :, None, None]
    std = v.std(dim=(0, 2, 3)).clamp_min(1e-12).to(dev)[None, :, None, None]
    sub = list(range(0, v.shape[0], 5))

    @torch.no_grad()
    def score(m):
        dec, ps = make_decoder(m), []
        for i in range(0, len(sub), 8):
            ii = sub[i:i + 8]
            p = (dec(torch.tensor(ii, device=dev)).float() * std + mean).clamp(0, 1)
            ps.append(10 * torch.log10(1 / (p - v[ii].to(dev)).pow(2).flatten(1).mean(1).double().clamp_min(1e-10)))
        return float(torch.cat(ps).mean())

    res = {}
    for arm in a.arms.split(","):
        rd = f"{RUNS}/{FLOAT[arm].format(v=a.vid)}" if arm in FLOAT else f"{RUNS}/{a.root}/{a.vid}/{arm}_t{a.minutes}_s1"
        if not os.path.exists(f"{rd}/bitmodel.pt"):
            print("MISSING", rd, flush=True)
            continue
        m, ev = load(rd, arm not in FLOAT, dev)
        H = heads(m)
        n = getattr(H[0], "qbits", 0)
        for h in H:
            h.qbits = 0                                       # from here on the stored values are used as they are
        G0 = [get_G(h) for h in H]
        r = {"logged": ev["final"]["summary"]["psnr_frame"], "epochs": ev["epochs_done"], "n_params": ev["info"]["n_params"],
             "latent": score(m), "bits": n, "points": []}
        if n:
            Gq = [torch.complex(*quantize_core([G.real, G.imag], n)) if G.is_complex() else quantize_core([G], n)[0] for G in G0]
            with torch.no_grad():
                for h, G in zip(H, Gq):
                    set_G(h, G)
            r["cores_q"] = score(m)                           # must reproduce the logged number
        rb = rest_bytes(m, True)
        r["rest"] = rb
        rest = sum(rb.values())

        def add(name, nb, G=None):
            if G is not None:
                with torch.no_grad():
                    for h, g in zip(H, G):
                        set_G(h, g)
            r["points"].append({"q": name, "psnr": score(m), "bytes": rest + sum(nb), "core_bytes": sum(nb)})
        if n:
            fl = [(planes(G).numel() * n + 7) // 8 + 2 * G.shape[0] for G in G0]
            add(f"fixed{n}", fl)
            cb = []
            for G in Gq:                                      # same values, one entropy-code table per time slice
                P = planes(G).transpose(0, 1)
                cb.append(sum(min(coded_bytes(((s / s.abs().min()).round()).to(torch.int32).cpu()), (s.numel() * n + 7) // 8 + 2)
                              for s in P) + 2 * G.shape[0])
            add(f"fixed{n}+ec", cb)
        else:
            for b in (8, 4, 3) if arm in FLOAT else ():          # the training quantizer itself, applied after training
                Gp = [torch.complex(*quantize_core([G.real, G.imag], b)) if G.is_complex() else quantize_core([G], b)[0] for G in G0]
                add(f"grid{b}", [(planes(G).numel() * b + 7) // 8 + 2 * G.shape[0] for G in G0], Gp)
            for b in (3, 4, 5, 6, 8) if arm in FLOAT else (4, 5, 6):
                o = [fix(G, b) for G in G0]
                add(f"fix{b}", [x[1] for x in o], [x[0] for x in o])
            for k in range(8):
                o = [ec(G, float(planes(G).std()) * 2 ** (-k / 2)) for G in G0]
                add(f"ec{k}", [x[1] for x in o], [x[0] for x in o])
        res[arm] = r
        print("RESULT", a.vid, arm, json.dumps(r), flush=True)
        json.dump(res, open(a.json, "w"), indent=1)
        del m
        torch.cuda.empty_cache()
    print("DONE", a.vid, len(res), flush=True)


if __name__ == "__main__":
    main()
