"""§14 whole-RefinedUpres training op: the 1x1 convs, residual add and pixel shuffle fused into the ConvNeXt kernels.

RefinedUpres(where="out", passes 1) = PS(z + R(z)):
    a = Pin u                    (Cin -> C1, eager cuDNN 1x1 in forward)
    y = CNX_C1(a);  z = Po y + bpo;  c = Ri z + bri          <- one kernel: dec ConvNeXt fwd + 2 dots epilogue
    d = CNX_C2(c);  out = PS_k(z + Ro d + bro)               <- one kernel: ref ConvNeXt fwd + dot + add + shuffle
backward:
    G   gv = PU_k(gout); gd = gv Ro^T; gRo, gbro                                  (reads gout in shuffled order)
    CNX_C2 b1, b2 (fusedbw) -> ga2
    B3R gc = gd + dw7^T ga2; gz = gv + gc Ri^T; gy = gz Po^T; gRi, gbri, gPo, gbpo    (ref b3 + glue)
    CNX_C1 b1, b2 -> ga1
    B3D ga = gy + dw7^T ga1; gu = ga Pin^T; gPin, gbpin                             (dec b3 + project_in bwd)
§16: refiners with n > 1 ConvNeXt blocks. Ri stays fused with the first block's b3 and Ro with the last block's fwd; the
blocks in between are chained through the plain fusedbw kernels (_cnx_fwd / _cnx_b3).
All activations NHWC fp32; dots tf32 (as eager with allow_tf32). Per-program weight-grad partials summed by torch.
"""
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import fusedbw
from fusedbw import CNXTiles, CNXTilesBF, _q, _pack, _cnx_bw_ga, _cnx_fwd, _cnx_b3, _nsm, _t

PREC = "tf32"
DEBUG = False
SPILLS = {}


def _rec(name, k):
    if DEBUG:
        SPILLS[name] = (k.n_regs, k.n_spills)


@triton.jit
def _fence(x):
    return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=False, pack=1)


@triton.jit
def _up_fwd(X, Y, XH, RS, DW, DB, LNW, LNB, W1, B1, W2, B2, H, W, eps, WA, BA, WB, BB, Z, O, NK,
            C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, K: tl.constexpr,
            TH: tl.constexpr, TW: tl.constexpr, ZC: tl.constexpr, ZP: tl.constexpr, C2: tl.constexpr,
            C2P: tl.constexpr, KS: tl.constexpr, EPI: tl.constexpr, PREC: tl.constexpr, BF: tl.constexpr = False, XB=None, SX: tl.constexpr = False):
    """fusedbw._cnx_fwd (SAVE) + epilogue. EPI 1: z = y WA + BA (stored [P, ZC]), c = z WB + BB (stored [P, C2]).
    EPI 2: out = PS_KS(Z + y WA + BA) stored NCHW [B, ZC / KS^2, H KS, W KS]."""
    BM: tl.constexpr = TH * TW
    R: tl.constexpr = K // 2
    pid = tl.program_id(0)
    bi = tl.program_id(1)
    ntw = tl.cdiv(W, TW)
    r = tl.arange(0, BM)
    yy = (pid // ntw) * TH + r // TW
    xx = (pid % ntw) * TW + r % TW
    pin = (yy < H) & (xx < W)
    c = tl.arange(0, CP)
    cin = c < C
    b64 = bi.to(tl.int64)
    pix = yy * W + xx
    base = b64 * H * W * C
    off = base + pix[:, None] * C + c[None, :]
    msk = pin[:, None] & cin[None, :]
    acc = tl.zeros([BM, CP], dtype=tl.float32) + tl.load(DB + c)[None, :]
    for dy in tl.range(0, NK, loop_unroll_factor=1):
        sy = yy + (dy - R)
        my = (sy >= 0) & (sy < H)
        for dx in tl.static_range(K):
            sx = xx + (dx - R)
            m = my & (sx >= 0) & (sx < W)
            t = tl.load(X + base + (sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :], other=0.0)
            acc += t * tl.load(DW + (dy * K + dx) * CP + c)[None, :]
    acc = _fence(acc)
    mean = tl.sum(acc, 1) / C
    d = tl.where(cin[None, :], acc - mean[:, None], 0.0)
    rstd = tl.rsqrt(tl.sum(d * d, 1) / C + eps)
    xhat = d * rstd[:, None]
    tl.store(XH + off, xhat, mask=msk)
    tl.store(RS + b64 * H * W + pix, rstd, mask=pin)
    xn = xhat * tl.load(LNW + c)[None, :] + tl.load(LNB + c)[None, :]
    out = tl.zeros([BM, CP], dtype=tl.float32)
    hc = tl.arange(0, HC)
    for j in tl.static_range(HID // HC):
        w1 = tl.load(W1 + c[:, None] * HID + (j * HC + hc)[None, :])
        h = tl.dot(_q(xn, BF), _q(w1, BF)) + tl.load(B1 + j * HC + hc)[None, :]
        h = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))
        w2 = tl.load(W2 + (j * HC + hc)[:, None] * CP + c[None, :])
        out += tl.dot(_q(h, BF), _q(w2, BF))
    xc = tl.load(X + off, mask=msk, other=0.0)
    out = _fence(out) + tl.load(B2 + c)[None, :] + xc
    tl.store(Y + off, out, mask=msk)
    if SX:
        tl.store(XB + off, xc, mask=msk)
    q = tl.arange(0, ZP)
    qin = q < ZC
    zm = pin[:, None] & qin[None, :]
    zoff = b64 * H * W * ZC + pix[:, None] * ZC + q[None, :]
    wa = tl.load(WA + c[:, None] * ZP + q[None, :])
    zz = _fence(tl.dot(_fence(out), wa, input_precision=PREC)) + tl.load(BA + q)[None, :]
    if EPI == 1:
        tl.store(Z + zoff, zz, mask=zm)
        o2 = tl.arange(0, C2P)
        wb = tl.load(WB + q[:, None] * C2P + o2[None, :])
        cc = tl.dot(_fence(zz), wb, input_precision=PREC) + tl.load(BB + o2)[None, :]
        tl.store(O + b64 * H * W * C2 + pix[:, None] * C2 + o2[None, :], cc, mask=pin[:, None] & (o2 < C2)[None, :])
    else:
        v = zz + tl.load(Z + zoff, mask=zm, other=0.0)
        HK = H * KS
        WK = W * KS
        ch = q // (KS * KS)
        i = (q // KS) % KS
        jx = q % KS
        ooff = b64 * (ZC // (KS * KS)) * HK * WK + ch[None, :] * HK * WK + (yy[:, None] * KS + i[None, :]) * WK \
            + xx[:, None] * KS + jx[None, :]
        tl.store(O + ooff, v, mask=zm)


@triton.jit
def _pu_load(GO, b64, yy, xx, pin, q, qin, H, W, ZC: tl.constexpr, KS: tl.constexpr):
    """gv[p, q] = gout[b, q // KS^2, y KS + (q // KS) % KS, x KS + q % KS]   (PU_KS of an NCHW full-res tensor)"""
    HK = H * KS
    WK = W * KS
    ch = q // (KS * KS)
    i = (q // KS) % KS
    jx = q % KS
    off = b64 * (ZC // (KS * KS)) * HK * WK + ch[None, :] * HK * WK + (yy[:, None] * KS + i[None, :]) * WK \
        + xx[:, None] * KS + jx[None, :]
    return tl.load(GO + off, mask=pin[:, None] & qin[None, :], other=0.0)


@triton.jit
def _up_g(GO, D, GD, RO, PRO, PBRO, Bn, H, W, NPROG,
          C2: tl.constexpr, C2P: tl.constexpr, ZC: tl.constexpr, ZP: tl.constexpr, KS: tl.constexpr,
          TH: tl.constexpr, TW: tl.constexpr, PREC: tl.constexpr):
    """refiner output-conv backward: gd = PU(gout) Ro^T, gRo = d^T PU(gout), gbro."""
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    o = tl.arange(0, C2P)
    oin = o < C2
    q = tl.arange(0, ZP)
    qin = q < ZC
    rot = tl.load(RO + o[None, :] * ZP + q[:, None])               # [ZP, C2P] = Ro^T
    gro = tl.zeros([C2P, ZP], dtype=tl.float32)
    gbro = tl.zeros([ZP], dtype=tl.float32)
    for t in range(pid, Bn * ntile, NPROG):
        bi = t // ntile
        tt = t % ntile
        yy = (tt // ntw) * TH + r // TW
        xx = (tt % ntw) * TW + r % TW
        pin = (yy < H) & (xx < W)
        b64 = bi.to(tl.int64)
        gv = _pu_load(GO, b64, yy, xx, pin, q, qin, H, W, ZC, KS)
        off = b64 * H * W * C2 + (yy * W + xx)[:, None] * C2 + o[None, :]
        m2 = pin[:, None] & oin[None, :]
        d = tl.load(D + off, mask=m2, other=0.0)
        tl.store(GD + off, tl.dot(gv, rot, input_precision=PREC), mask=m2)
        gro += tl.dot(tl.trans(d), gv, input_precision=PREC)
        gbro += tl.sum(gv, 0)
    pb = pid.to(tl.int64)
    tl.store(PRO + pb * C2P * ZP + o[:, None] * ZP + q[None, :], gro)
    tl.store(PBRO + pb * ZP + q, gbro)


@triton.jit
def _b3_acc(GA, GY, DW, base, yy, xx, pin, c, cin, H, W, NK, C: tl.constexpr, CP: tl.constexpr, K: tl.constexpr,
            BM: tl.constexpr):
    """gx = gy + dw7^T(ga) for one tile (runtime dy loop: keeps the 7 x 7 loads from all being hoisted)."""
    R: tl.constexpr = K // 2
    acc = tl.load(GY + base + (yy * W + xx)[:, None] * C + c[None, :], mask=pin[:, None] & cin[None, :], other=0.0)
    for dy in tl.range(0, NK, loop_unroll_factor=1):
        sy = yy - (dy - R)
        my = (sy >= 0) & (sy < H)
        for dx in tl.static_range(K):
            sx = xx - (dx - R)
            m = my & (sx >= 0) & (sx < W)
            t = tl.load(GA + base + (sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :], other=0.0)
            acc += t * tl.load(DW + (dy * K + dx) * CP + c)[None, :]
    return tl.where(pin[:, None], acc, 0.0)          # pixels past the frame edge: zero (they feed the bias sums)


@triton.jit
def _up_b3r(GA, GD, DW, GO, Z, RI, Y1, PO, GY1, PRI, PBRI, PPO, PBPO, Bn, H, W, NPROG, NK,
            C2: tl.constexpr, C2P: tl.constexpr, K: tl.constexpr, ZC: tl.constexpr, ZP: tl.constexpr,
            C1: tl.constexpr, C1P: tl.constexpr, KS: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr,
            PREC: tl.constexpr):
    """refiner ConvNeXt b3 + glue: gc = gd + dw7^T ga; gz = PU(gout) + gc Ri^T; gy1 = gz Po^T (stored);
    gRi = z^T gc, gbri, gPo = y1^T gz, gbpo."""
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    o = tl.arange(0, C2P)
    oin = o < C2
    q = tl.arange(0, ZP)
    qin = q < ZC
    c1 = tl.arange(0, C1P)
    c1in = c1 < C1
    rit = tl.load(RI + q[None, :] * C2P + o[:, None])               # [C2P, ZP] = Ri^T
    pot = tl.load(PO + c1[None, :] * ZP + q[:, None])               # [ZP, C1P] = Po^T
    gri = tl.zeros([ZP, C2P], dtype=tl.float32)
    gbri = tl.zeros([C2P], dtype=tl.float32)
    gpo = tl.zeros([C1P, ZP], dtype=tl.float32)
    gbpo = tl.zeros([ZP], dtype=tl.float32)
    for t in range(pid, Bn * ntile, NPROG):
        bi = t // ntile
        tt = t % ntile
        yy = (tt // ntw) * TH + r // TW
        xx = (tt % ntw) * TW + r % TW
        pin = (yy < H) & (xx < W)
        b64 = bi.to(tl.int64)
        pix = yy * W + xx
        gc = _fence(_b3_acc(GA, GD, DW, b64 * H * W * C2, yy, xx, pin, o, oin, H, W, NK, C2, C2P, K, BM))
        gv = _pu_load(GO, b64, yy, xx, pin, q, qin, H, W, ZC, KS)
        z = tl.load(Z + b64 * H * W * ZC + pix[:, None] * ZC + q[None, :], mask=pin[:, None] & qin[None, :],
                    other=0.0)
        gz = _fence(gv + tl.dot(gc, rit, input_precision=PREC))
        gri += tl.dot(tl.trans(z), gc, input_precision=PREC)
        gbri += tl.sum(gc, 0)
        off1 = b64 * H * W * C1 + pix[:, None] * C1 + c1[None, :]
        m1 = pin[:, None] & c1in[None, :]
        y1 = tl.load(Y1 + off1, mask=m1, other=0.0)
        tl.store(GY1 + off1, tl.dot(gz, pot, input_precision=PREC), mask=m1)
        gpo += tl.dot(tl.trans(y1), gz, input_precision=PREC)
        gbpo += tl.sum(gz, 0)
    pb = pid.to(tl.int64)
    tl.store(PRI + pb * ZP * C2P + q[:, None] * C2P + o[None, :], gri)
    tl.store(PBRI + pb * C2P + o, gbri)
    tl.store(PPO + pb * C1P * ZP + c1[:, None] * ZP + q[None, :], gpo)
    tl.store(PBPO + pb * ZP + q, gbpo)


@triton.jit
def _up_b3d(GA, GY, DW, U, PI, GU, PPI, PBPI, Bn, H, W, NPROG, NK,
            C1: tl.constexpr, C1P: tl.constexpr, K: tl.constexpr, CI: tl.constexpr, CIP: tl.constexpr,
            TH: tl.constexpr, TW: tl.constexpr, PREC: tl.constexpr):
    """decoder ConvNeXt b3 + project_in backward: ga = gy + dw7^T ga1; gu = ga Pin^T (stored); gPin = u^T ga, gbpin."""
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    c = tl.arange(0, C1P)
    cin = c < C1
    i = tl.arange(0, CIP)
    iin = i < CI
    pit = tl.load(PI + i[None, :] * C1P + c[:, None])               # [C1P, CIP] = Pin^T
    gpi = tl.zeros([CIP, C1P], dtype=tl.float32)
    gbpi = tl.zeros([C1P], dtype=tl.float32)
    for t in range(pid, Bn * ntile, NPROG):
        bi = t // ntile
        tt = t % ntile
        yy = (tt // ntw) * TH + r // TW
        xx = (tt % ntw) * TW + r % TW
        pin = (yy < H) & (xx < W)
        b64 = bi.to(tl.int64)
        pix = yy * W + xx
        ga = _fence(_b3_acc(GA, GY, DW, b64 * H * W * C1, yy, xx, pin, c, cin, H, W, NK, C1, C1P, K, BM))
        offi = b64 * H * W * CI + pix[:, None] * CI + i[None, :]
        mi = pin[:, None] & iin[None, :]
        u = tl.load(U + offi, mask=mi, other=0.0)
        tl.store(GU + offi, tl.dot(ga, pit, input_precision=PREC), mask=mi)
        gpi += tl.dot(tl.trans(u), ga, input_precision=PREC)
        gbpi += tl.sum(ga, 0)
    pb = pid.to(tl.int64)
    tl.store(PPI + pb * CIP * C1P + i[:, None] * C1P + c[None, :], gpi)
    tl.store(PBPI + pb * C1P + c, gbpi)


class UPTiles:
    # (th, tw, warps, stages)
    fwd1 = (4, 32, 8, 1)          # decoder ConvNeXt + Po/Ri epilogue
    fwd2 = (4, 8, 4, 1)           # refiner ConvNeXt + Ro/add/shuffle epilogue
    g = (4, 16, 4, 1)
    b3r = (4, 16, 8, 1)
    b3d = (4, 16, 4, 1)
    nprog_per_sm = 8              # §14 sweep (B 4 x 270 x 480): 8.47 ms fwd+bwd vs 11.23 (§12 swap)
    cnx = CNXTiles                # b1 / b2 of the decoder ConvNeXt block
    ref = CNXTiles                # the refiner blocks


class UPTilesBF(UPTiles):
    """§18D: bf16 MLP dots and buffers in the refiner blocks; decoder and the 1x1 glue unchanged"""
    ref = CNXTilesBF


def _np2(n):
    return max(16, triton.next_power_of_2(n))


def _wk(conv, rows, cols, transpose=True):
    """1x1 conv weight [O, I, 1, 1] -> padded [rows, cols] fp32 with [i, o] = W[o, i] (transpose) ."""
    w = conv.weight.detach().reshape(conv.weight.shape[0], -1).float()
    out = torch.zeros(rows, cols, device=w.device, dtype=torch.float32)
    out[:w.shape[1], :w.shape[0]] = w.t()
    return out


def _bk(conv, n):
    out = torch.zeros(n, device=conv.bias.device, dtype=torch.float32)
    out[:conv.bias.shape[0]] = conv.bias.detach()
    return out


def _cl(*s, dev):
    if len(s) == 4:
        return torch.empty(*s, device=dev, dtype=torch.float32, memory_format=torch.channels_last)
    return torch.empty(*s, device=dev, dtype=torch.float32)


def _np(n_tiles, nps, nsm):
    return min(n_tiles, nps * nsm)


class _UpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, *args):
        mod, tiles = args[-2], args[-1]
        up, ref = mod.upres, mod.ref
        pin, dec, po, ri, ro = up.project_in, up.convnext, up.project_out, ref.inp, ref.out
        k = mod.k
        uc = u.contiguous(memory_format=torch.channels_last)
        B, CI, H, W = uc.shape
        dev = u.device
        a = F.conv2d(uc, pin.weight, pin.bias).contiguous(memory_format=torch.channels_last)
        p1, C1, C1P, K1, HID1, eps1 = _pack(dec)
        packs = [_pack(blk) for blk in ref.blocks]
        p2, C2, C2P, K2, HID2, eps2 = packs[-1]             # last refiner block (fused with Ro in fwd2)
        ZC = po.weight.shape[0]
        ZP = _np2(ZC)
        CIP = _np2(CI)
        wk = dict(po=_wk(po, C1P, ZP), bpo=_bk(po, ZP), ri=_wk(ri, ZP, C2P), bri=_bk(ri, C2P),
                  ro=_wk(ro, C2P, ZP), bro=_bk(ro, ZP), pi=_wk(pin, CIP, C1P))
        y1, xh1 = _cl(B, C1, H, W, dev=dev), _cl(B, C1, H, W, dev=dev)
        rs1 = _cl(B, H, W, dev=dev)
        z = _cl(B, ZC, H, W, dev=dev)
        cc = _cl(B, C2, H, W, dev=dev)
        th, tw, nw, ns = tiles.fwd1
        k_fwd1 = _up_fwd[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
            a, y1, xh1, rs1, p1["dw"], p1["db"], p1["lnw"], p1["lnb"], p1["w1"], p1["b1"], p1["w2"], p1["b2"],
            H, W, eps1, wk["po"], wk["bpo"], wk["ri"], wk["bri"], z, cc, K1,
            C=C1, CP=C1P, HID=HID1, HC=tiles.cnx.hc, K=K1, TH=th, TW=tw, ZC=ZC, ZP=ZP, C2=C2, C2P=C2P, KS=k, EPI=1,
            PREC=PREC, num_warps=nw, num_stages=ns)
        _rec("fwd1", k_fwd1)
        rt = tiles.ref
        xdt = torch.bfloat16 if rt.bf else torch.float32
        xhb_ = lambda C: torch.empty(B, C, H, W, device=dev, dtype=xdt, memory_format=torch.channels_last)
        xb_ = lambda C: torch.empty(B, C, H, W, device=dev, dtype=torch.bfloat16,
                                    memory_format=torch.channels_last) if rt.bf_dw else None
        inner = []                                          # (x, xhat, rstd) of refiner blocks 0 .. n-2
        for p, C, CP, K, HID, eps in packs[:-1]:
            yb, xhb, rsb = _cl(B, C, H, W, dev=dev), xhb_(C), _cl(B, H, W, dev=dev)
            xb = xb_(C)
            th, tw, nw, ns = _t(rt, "fwd", CP)
            _cnx_fwd[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
                cc, yb, xhb, rsb, p["dw"], p["db"], p["lnw"], p["lnb"], p["w1"], p["b1"], p["w2"], p["b2"], H, W, eps,
                C=C, CP=CP, HID=HID, HC=rt.hc, K=K, TH=th, TW=tw, SAVE=True, BF=rt.bf_fwd, XB=xb, SX=rt.bf_dw,
                num_warps=nw, num_stages=ns)
            inner += [xb if rt.bf_dw else cc, xhb, rsb]
            cc = yb
        d, xh2 = _cl(B, C2, H, W, dev=dev), xhb_(C2)
        rs2, xb2 = _cl(B, H, W, dev=dev), xb_(C2)
        out = torch.empty(B, ZC // (k * k), H * k, W * k, device=dev, dtype=torch.float32)
        th, tw, nw, ns = tiles.fwd2
        k_fwd2 = _up_fwd[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
            cc, d, xh2, rs2, p2["dw"], p2["db"], p2["lnw"], p2["lnb"], p2["w1"], p2["b1"], p2["w2"], p2["b2"],
            H, W, eps2, wk["ro"], wk["bro"], wk["ro"], wk["bro"], z, out, K2,
            C=C2, CP=C2P, HID=HID2, HC=rt.hc, K=K2, TH=th, TW=tw, ZC=ZC, ZP=ZP, C2=C2, C2P=C2P, KS=k, EPI=2,
            PREC=PREC, BF=rt.bf_fwd, XB=xb2, SX=rt.bf_dw, num_warps=nw, num_stages=ns)
        _rec("fwd2", k_fwd2)
        ctx.save_for_backward(uc, a, xh1, rs1, y1, z, d, *inner, xb2 if rt.bf_dw else cc, xh2, rs2)
        ctx.p = (p1, (C1, C1P, K1, HID1, eps1), [q[0] for q in packs], [q[1:] for q in packs], wk, ZC, ZP, CI, CIP, k)
        ctx.tiles = tiles
        return out

    @staticmethod
    def backward(ctx, gout):
        uc, a, xh1, rs1, y1, z, d, *ref_saved = ctx.saved_tensors          # ref_saved: (x, xhat, rstd) per block
        p1, m1, ps, ms, wk, ZC, ZP, CI, CIP, k = ctx.p
        C1, C1P, K1 = m1[:3]
        p2, m2 = ps[0], ms[0]                               # first refiner block (its b3 is fused with Ri in b3r)
        C2, C2P, K2 = m2[:3]
        tiles = ctx.tiles
        go = gout.contiguous()
        B, _, H, W = a.shape
        dev = a.device
        f = dict(device=dev, dtype=torch.float32)
        nsm = _nsm(dev)
        nps = tiles.nprog_per_sm

        th, tw, nw, ns = tiles.g
        npg = _np(B * triton.cdiv(H, th) * triton.cdiv(W, tw), nps, nsm)
        gd = _cl(B, C2, H, W, dev=dev)
        pro, pbro = torch.empty(npg, C2P, ZP, **f), torch.empty(npg, ZP, **f)
        k_g = _up_g[(npg,)](go, d, gd, wk["ro"], pro, pbro, B, H, W, npg, C2=C2, C2P=C2P, ZC=ZC, ZP=ZP, KS=k, TH=th,
                      TW=tw, PREC=PREC, num_warps=nw, num_stages=ns)
        _rec("g", k_g)

        g2 = ()
        for j in range(len(ps) - 1, 0, -1):                 # blocks n-1 .. 1: full backward, gd <- grad of block input
            xj, xhj, rsj = ref_saved[3 * j:3 * j + 3]
            gaj, gj = _cnx_bw_ga(xj, xhj, rsj, gd, ps[j], ms[j], tiles.ref)
            C, CP, K = ms[j][:3]
            th, tw, nw, ns = _t(tiles.ref, "b3", CP)
            gxj = _cl(*xj.shape, dev=dev)
            _cnx_b3[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](gaj, gd, gxj, ps[j]["dw"], H, W, C=C, CP=CP, K=K,
                                                                TH=th, TW=tw, num_warps=nw, num_stages=ns)
            gd, g2 = gxj, gj + g2
        ga2, g0 = _cnx_bw_ga(*ref_saved[:3], gd, p2, m2, tiles.ref)
        g2 = g0 + g2
        th, tw, nw, ns = tiles.b3r
        npg = _np(B * triton.cdiv(H, th) * triton.cdiv(W, tw), nps, nsm)
        gy1 = _cl(B, C1, H, W, dev=dev)
        pri, pbri = torch.empty(npg, ZP, C2P, **f), torch.empty(npg, C2P, **f)
        ppo, pbpo = torch.empty(npg, C1P, ZP, **f), torch.empty(npg, ZP, **f)
        k_b3r = _up_b3r[(npg,)](ga2, gd, p2["dw"], go, z, wk["ri"], y1, wk["po"], gy1, pri, pbri, ppo, pbpo, B, H, W, npg,
                        K2, C2=C2, C2P=C2P, K=K2, ZC=ZC, ZP=ZP, C1=C1, C1P=C1P, KS=k, TH=th, TW=tw, PREC=PREC,
                        num_warps=nw, num_stages=ns)
        _rec("b3r", k_b3r)

        ga1, g1 = _cnx_bw_ga(a, xh1, rs1, gy1, p1, m1, tiles.cnx)
        th, tw, nw, ns = tiles.b3d
        npg = _np(B * triton.cdiv(H, th) * triton.cdiv(W, tw), nps, nsm)
        gu = _cl(B, CI, H, W, dev=dev)
        ppi, pbpi = torch.empty(npg, CIP, C1P, **f), torch.empty(npg, C1P, **f)
        k_b3d = _up_b3d[(npg,)](ga1, gy1, p1["dw"], uc, wk["pi"], gu, ppi, pbpi, B, H, W, npg, K1, C1=C1, C1P=C1P, K=K1,
                        CI=CI, CIP=CIP, TH=th, TW=tw, PREC=PREC, num_warps=nw, num_stages=ns)
        _rec("b3d", k_b3d)

        conv = lambda pw, o, i: pw.sum(0)[:i, :o].t().reshape(o, i, 1, 1)
        g_pin = (conv(ppi, C1, CI), pbpi.sum(0)[:C1])
        g_po = (conv(ppo, ZC, C1), pbpo.sum(0)[:ZC])
        g_ri = (conv(pri, C2, ZC), pbri.sum(0)[:C2])
        g_ro = (conv(pro, ZC, C2), pbro.sum(0)[:ZC])
        return (gu,) + g_pin + g1 + g_po + g_ri + g2 + g_ro + (None, None)


def _params(mod):
    up, ref = mod.upres, mod.ref
    b = lambda blk: (blk.dw_conv.weight, blk.dw_conv.bias, blk.norm.weight, blk.norm.bias, blk.pw_conv1.weight,
                     blk.pw_conv1.bias, blk.pw_conv2.weight, blk.pw_conv2.bias)
    return ((up.project_in.weight, up.project_in.bias) + b(up.convnext)
            + (up.project_out.weight, up.project_out.bias, ref.inp.weight, ref.inp.bias)
            + sum((b(blk) for blk in ref.blocks), ()) + (ref.out.weight, ref.out.bias))


def _fused_upres_forward(self, u):
    return _UpFn.apply(u, *_params(self), self, self._up_tiles)


def swap_upres(model, tiles=UPTiles):
    """§14: RefinedUpres(where="out", passes 1, plain refiner of n >= 1 blocks) -> the fused op (in place; parameters and
    state_dict unchanged). Returns the number swapped."""
    from refine import RefinedUpres
    n = 0
    for mod in model.modules():
        if isinstance(mod, RefinedUpres):
            assert mod.where == "out" and mod.passes == 1 and mod._cref_fn is None and not mod.temporal \
                and mod._sym_fn is None and mod._edge_fn is None and len(mod.ref.blocks) >= 1
            object.__setattr__(mod, "_up_tiles", tiles)
            mod.forward = types.MethodType(_fused_upres_forward, mod)
            n += 1
    return n
