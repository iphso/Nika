"""§9 tile sweep for the fused2 upres kernels (dec / fin) and the plain fused ConvNeXt at wider widths.

  python ubench09.py [out.json] [--quick]
Per kernel, per io dtype, per width: best (TH, TW, num_warps, num_stages) of a sweep, with regs / spills of the
chosen config. B = 8, 270 x 480.
"""
import itertools
import json
import sys

import torch
import triton

import common
from common import cuda_time
from fused2 import FusedUpresK, _cnx_dec, _cnx_fin
from diag09 import perturb

TILES = [(4, 16), (8, 16), (4, 32), (8, 8), (16, 8), (2, 32), (4, 8), (2, 16)]
WARPS = (4, 8)
STAGES = (1, 2)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "ubench09.json"
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    B = 8
    res = []
    for arm, ov, ref in (("r0", None, {"compile": False}), ("h96", {"conv_hidden": 96}, {"compile": False}),
                         ("h64", {"conv_hidden": 64}, {"compile": False})):
        m = common.build_r0(dev, overrides=ov, refine=ref)
        ru = m.models[0].upres
        perturb(ru)
        C = ru.upres.convnext.dw_conv.in_channels
        for io in (torch.float32, torch.bfloat16):
            x = torch.randn(B, C, 270, 480, device=dev).to(io).contiguous(memory_format=torch.channels_last)
            for p1 in ("tf32", "bf16") if io == torch.float32 else ("bf16",):
                best, rows = sweep_dec(ru, x, p1)
                r = dict(arm=arm, kernel="dec", C=C, io=str(io)[6:], p1=p1, us_per_frame=round(1e3 * best["ms"] / B, 1),
                         best=best)
                print(json.dumps(r), flush=True)
                res.append(r)
        if arm == "r0":
            a = torch.randn(B, 64, 270, 480, device=dev).to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
            z = torch.randn(B, 48, 270, 480, device=dev).contiguous(memory_format=torch.channels_last)
            best, rows = sweep_fin(ru, a, z)
            r = dict(arm=arm, kernel="fin", C=64, io="bfloat16", us_per_frame=round(1e3 * best["ms"] / B, 1), best=best)
            print(json.dumps(r), flush=True)
            res.append(r)
            for dt in (torch.float32, torch.bfloat16):
                xx = torch.randn(B, 48, 270, 480, device=dev).to(dt)
                ms = cuda_time(lambda: xx.clone(), iters=20)
                print(json.dumps(dict(kernel="copy48", io=str(dt)[6:], us_per_frame=round(1e3 * ms / B, 1))))
    json.dump(res, open(out, "w"), indent=1)


def _timed(launch):
    """launch(t) -> compiled kernel handle; returns (best, rows) over the tile sweep."""
    best, rows = None, []
    for (th, tw), nw, ns in itertools.product(TILES, WARPS, STAGES):
        t = (th, tw, nw, ns)
        try:
            k = launch(t)
            torch.cuda.synchronize()
            ms = cuda_time(lambda: launch(t), iters=15, warmup=3)
        except Exception:  # noqa: BLE001
            continue
        r = dict(th=th, tw=tw, nw=nw, ns=ns, ms=ms, regs=k.n_regs, spills=k.n_spills)
        rows.append(r)
        if best is None or ms < best["ms"]:
            best = r
    return best, rows


def sweep_dec(ru, x, p1):
    f = FusedUpresK(ru, dot="bf16", p1=p1)
    d = f.dec
    B, C, H, W = x.shape
    z = torch.empty((B, f.C1, H, W), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    a = torch.empty((B, f.C2, H, W), device=x.device, dtype=torch.bfloat16, memory_format=torch.channels_last)

    def launch(t):
        th, tw, nw, ns = t
        return _cnx_dec[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
            x, z, a, d.dw, d.db, d.lnw, d.lnb, d.w1, d.b1, d.w2, d.b2, f.wpo, f.bpo, f.win, f.bin, H, W,
            d.eps, C=C, CP=d.CP, HID=d.HID, HC=d.hc, K=d.K, C1=f.C1, C1P=f.C1P, C2=f.C2, C2P=f.C2P,
            TH=th, TW=tw, DOT_BF16=True, P1_BF16=p1 == "bf16", Z_BF16=x.dtype == torch.bfloat16,
            num_warps=nw, num_stages=ns)
    return _timed(launch)


def sweep_fin(ru, a, z):
    f = FusedUpresK(ru, dot="bf16")
    g = f.fin
    B, C, H, W = a.shape
    k = f.k
    o = torch.empty((B, f.C1 // (k * k), H * k, W * k), device=a.device, dtype=torch.float32)

    def launch(t):
        th, tw, nw, ns = t
        return _cnx_fin[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
            a, z, o, g.dw, g.db, g.lnw, g.lnb, g.w1, g.b1, g.w2, g.b2, f.wout, f.bout, H, W, g.eps,
            C=C, CP=g.CP, HID=g.HID, HC=g.hc, K=g.K, C1=f.C1, C1P=f.C1P, KS=k, TH=th, TW=tw, DOT_BF16=True,
            num_warps=nw, num_stages=ns)
    return _timed(launch)


if __name__ == "__main__":
    main()
