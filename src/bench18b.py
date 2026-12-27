"""§18D round 2: x and ga stored in bf16 for the dw7 weight grad (b2) and b3, tf32 forward dots.
  python bench18b.py out.json"""
import itertools
import json
import sys

import torch
import triton
from common import cuda_time
from fusedbw import _cnx_b1, _cnx_b2, _cnx_b3, _cnx_fwd, _nsm

dev, B, C, H, W, K, HID, CP = "cuda", 5, 64, 270, 480, 7, 256, 64
f = dict(device=dev, dtype=torch.float32)
nsm = _nsm(dev)
P = B * H * W
torch.manual_seed(0)
x, gy, ga = (torch.randn(B, H, W, C, **f) for _ in range(3))
out = torch.empty(B, H, W, C, **f)
rs = torch.rand(B, H, W, **f)
dw, w1, w2 = 0.02 * torch.randn(K * K, CP, **f), 0.1 * torch.randn(CP, HID, **f), 0.1 * torch.randn(HID, CP, **f)
v, vh = torch.randn(CP, **f), torch.randn(HID, **f)
res = {}


def go(stage, prec, cfg, mk):
    try:
        k = mk()
        ms = cuda_time(mk, iters=9, warmup=2)
        sp = (getattr(k, "n_regs", None), getattr(k, "n_spills", None))
    except Exception as e:
        print("FAIL", stage, prec, cfg, repr(e)[:120], flush=True)
        return
    res.setdefault(f"{stage}/{prec}", []).append([round(ms, 4), cfg, sp])


HB = dict(device=dev, dtype=torch.bfloat16)
xb, gab, xhb = x.to(torch.bfloat16), ga.to(torch.bfloat16), torch.randn(B, H, W, C, **HB)


def fwd(sx, th, tw, nw):
    buf = torch.empty(B, H, W, C, **HB)
    return lambda: _cnx_fwd[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
        x, out, xhb, rs, dw, v, v, v, w1, vh, w2, v, H, W, 1e-6, C=C, CP=CP, HID=HID, HC=64, K=K, TH=th, TW=tw,
        SAVE=True, BF=False, XB=buf if sx else None, SX=sx, num_warps=nw, num_stages=1)


def b2(dwb, th, tw, nw, nps, nch):
    npg = min(B * triton.cdiv(H, th) * triton.cdiv(W, tw), nps * nsm)
    gxn = torch.randn(nch, B, H, W, C, **HB)
    a, b, d = (torch.empty(npg, CP, **f) for _ in range(3))
    pdw = torch.zeros(npg, K * K, CP, **f)
    go_ = torch.empty(B, H, W, C, **(HB if dwb else f))
    return lambda: _cnx_b2[(npg,)](xb if dwb else x, xhb, rs, gxn, go_, a, b, pdw, d, v, B, H, W, P * C, npg, C=C, CP=CP,
                                   K=K, NCH=nch, TH=th, TW=tw, GDW=True, num_warps=nw, num_stages=1)


def b3(dwb, th, tw, nw):
    return lambda: _cnx_b3[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](gab if dwb else ga, gy, out, dw, H, W, C=C, CP=CP,
                                                                        K=K, TH=th, TW=tw, num_warps=nw, num_stages=1)


def main():
    print(torch.cuda.get_device_name(), flush=True)
    for sx in (False, True):
        for th, tw in ((1, 16), (1, 32), (2, 16), (4, 8), (4, 16)):
            go("fwd", f"xhbf_sx{int(sx)}", [th, tw, 4], fwd(sx, th, tw, 4))
    for dwb in (False, True):
        for (th, tw), nw, nps, nch in itertools.product(((1, 32), (2, 16), (2, 32), (4, 16), (2, 64), (4, 32), (8, 16)), (1, 2, 4),
                                                        (4, 8), (4, 2)):
            go(f"b2_nch{nch}", "bf_dw" if dwb else "fp32_dw", [th, tw, nw, nps], b2(dwb, th, tw, nw, nps, nch))
        for (th, tw), nw in itertools.product(((2, 32), (8, 16), (4, 8), (2, 16), (4, 16), (4, 32)), (4, 8)):
            go("b3", "bf_dw" if dwb else "fp32_dw", [th, tw, nw], b3(dwb, th, tw, nw))
    for k, r in res.items():
        r.sort(key=lambda e: e[0])
        print(k, r[:4], flush=True)
    json.dump(res, open(sys.argv[1], "w"))


if __name__ == "__main__":
    main()
