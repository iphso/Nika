"""§18D per-kernel tile sweep of one C = 64 refiner block (5 x 270 x 480), tf32 vs bf16. Each precision gets its own best
tiles, so the speedup is not against an untuned baseline.  python bench18.py out.json"""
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


def fwd(bf, th, tw, nw, hc):
    xh = torch.empty(B, H, W, C, device=dev, dtype=torch.bfloat16 if bf else torch.float32)
    return lambda: _cnx_fwd[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
        x, out, xh, rs, dw, v, v, v, w1, vh, w2, v, H, W, 1e-6, C=C, CP=CP, HID=HID, HC=hc, K=K, TH=th, TW=tw,
        SAVE=True, BF=bf, num_warps=nw, num_stages=1)


def b1(bf, bm, hc, nw, nps):
    dt = torch.bfloat16 if bf else torch.float32
    nch = HID // hc
    npg = min(triton.cdiv(P, bm), nps * nsm)
    xh, gxn = torch.randn(B, H, W, C, **f).to(dt), torch.empty(nch, B, H, W, C, device=dev, dtype=dt)
    p1, p2 = torch.empty(npg, CP, HID, **f), torch.empty(npg, HID, CP, **f)
    q1, q2 = torch.empty(npg, HID, **f), torch.empty(npg, CP, **f)
    return lambda: _cnx_b1[(npg, nch)](xh, gy, gxn, p1, q1, p2, q2, v, v, w1, vh, w2, P, npg, C=C, CP=CP, HID=HID,
                                       HC=hc, BM=bm, BF=bf, num_warps=nw, num_stages=1)


def b2(bf, th, tw, nw, nps, nch):
    dt = torch.bfloat16 if bf else torch.float32
    npg = min(B * triton.cdiv(H, th) * triton.cdiv(W, tw), nps * nsm)
    xh, gxn = torch.randn(B, H, W, C, **f).to(dt), torch.randn(nch, B, H, W, C, **f).to(dt)
    a, b, d = (torch.empty(npg, CP, **f) for _ in range(3))
    pdw = torch.zeros(npg, K * K, CP, **f)
    return lambda: _cnx_b2[(npg,)](x, xh, rs, gxn, out, a, b, pdw, d, v, B, H, W, P * C, npg, C=C, CP=CP, K=K, NCH=nch,
                                   TH=th, TW=tw, GDW=True, num_warps=nw, num_stages=1)


def b3(th, tw, nw):
    return lambda: _cnx_b3[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](ga, gy, out, dw, H, W, C=C, CP=CP, K=K, TH=th,
                                                                        TW=tw, num_warps=nw, num_stages=1)


def main():
    print(torch.cuda.get_device_name(), flush=True)
    HW = [(1, 16), (1, 32), (2, 16), (4, 8), (2, 32), (4, 16), (8, 8), (4, 32), (8, 16)]
    for bf, pr in ((False, "tf32"), (True, "bf16")):
        for (th, tw), nw, hc in itertools.product(HW, (4, 8), (64, 128)):
            go("fwd", pr, [th, tw, nw, hc], fwd(bf, th, tw, nw, hc))
        for bm, hc, nw, nps in itertools.product((32, 64, 128), (64, 128, 256), (4, 8), (1, 2, 4)):
            go("b1", pr, [bm, hc, nw, nps], b1(bf, bm, hc, nw, nps))
            torch.cuda.empty_cache()
        for nch in (4, 2, 1):
            for (th, tw), nw, nps in itertools.product(((1, 32), (2, 16), (2, 32), (4, 16)), (2, 4), (2, 4, 8)):
                go(f"b2_nch{nch}", pr, [th, tw, nw, nps], b2(bf, th, tw, nw, nps, nch))
        print("done", pr, flush=True)
    for (th, tw), nw in itertools.product(HW, (4, 8)):
        go("b3", "any", [th, tw, nw], b3(th, tw, nw))
    # the current defaults, timed the same way
    cur = {"fwd": cuda_time(fwd(False, 8, 16, 8, 64), 21), "b1": cuda_time(b1(False, 32, 64, 4, 2), 21),
           "b2": cuda_time(b2(False, 2, 32, 4, 2, 4), 21), "b3": cuda_time(b3(4, 16, 4), 21)}
    print("CURRENT", {k: round(t, 3) for k, t in cur.items()}, "sum", round(sum(cur.values()), 3), flush=True)
    for k, r in res.items():
        r.sort(key=lambda e: e[0])
        print(k, r[:4], flush=True)
    json.dump({"current": cur, "sweep": res}, open(sys.argv[1], "w"))


if __name__ == "__main__":
    main()
