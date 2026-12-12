"""§13 whole-ConvOperator training op (stock size: 24 -> 48 -> 12).

nika.ConvOperator:  g1 = gelu(W0 x + b0); g2 = gelu(dw1(g1) + db1); m = W2 g2 + b2; mod = m (1 + gam) + bet
                    out = W3 gelu(dw2(mod) + db2) + b3
forward : A  x -> g1           (1x1 + GELU)
          B  g1 -> mod         (dw1, GELU, 1x1, FiLM)
          C  mod -> out        (dw2, GELU, 1x1)
backward: D  mod, gy -> gd2    (recompute dw2; grads W3, b3, db2)
          E  g1, gd2 -> gd1    (gmod = dw2^T gd2 on the fly; recompute dw1 / W2; grads W2, b2, gam, bet, dw2, db1)
          F  x, gd1 -> gx      (gg1 = dw1^T gd1; recompute W0 x; grads W0, b0, dw1)
Saved for backward: x, g1, mod.  All kernels persistent (weights and weight-grad accumulators stay in registers,
per-program partials reduced by torch.sum).  fp32 storage, channels-last, tf32 dots (PREC).
"""
import types
import torch
import triton
import triton.language as tl
from fusedbw import _gelu_cdf, _nsm


@triton.jit
def _pdf(d):
    return tl.exp(-0.5 * d * d) * 0.3989422804014327


@triton.jit
def _fence(x):
    """opaque identity: stops Triton propagating the mma operand/result layout into the 9-tap loops (which made
    ptxas spill ~4 KB/thread)."""
    return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=False, pack=1)


@triton.jit
def _tile(t, ntile, ntw, r, H, W, TH: tl.constexpr, TW: tl.constexpr):
    bi = t // ntile
    tt = t % ntile
    yy = (tt // ntw) * TH + r // TW
    xx = (tt % ntw) * TW + r % TW
    return bi.to(tl.int64), yy, xx, (yy < H) & (xx < W)


@triton.jit
def _xoff(bi, pix, ci, XBS, S1, S2, CS, PS, XC: tl.constexpr):
    """operator-input addressing: channel ci < XC from slot offset S1, else from S2 (two halves of the input read from
    different time slots of one tensor, no cat); channel stride CS, pixel stride PS, batch stride XBS. pix: [BM, 1].
    Plain channels-last [B, H, W, CI]: XBS = H W CI, S1 = S2 = 0, CS = 1, PS = XC = CI."""
    return bi * XBS + tl.where(ci < XC, S1, S2)[None, :] + (ci % XC)[None, :] * CS + pix * PS


@triton.jit
def _dw(Z, zb, yy, xx, h, hin, H, W, DW, db, HD: tl.constexpr, HP: tl.constexpr, BM: tl.constexpr):
    """depthwise 3x3 (zero padding) of a [., H, W, HD] channels-last map at the tile pixels, + bias."""
    acc = tl.zeros([BM, HP], dtype=tl.float32) + db[None, :]
    for dy in tl.static_range(3):
        sy = yy + (dy - 1)
        my = (sy >= 0) & (sy < H)
        for dx in tl.static_range(3):
            sx = xx + (dx - 1)
            m = my & (sx >= 0) & (sx < W)
            t = tl.load(Z + zb + (sy * W + sx)[:, None] * HD + h[None, :], mask=m[:, None] & hin[None, :], other=0.0)
            acc += t * tl.load(DW + (dy * 3 + dx) * HP + h)[None, :]
    return acc


@triton.jit
def _op_a(X, G1, W0, B0, H, W, NT, NPROG, XBS, S1, S2, CS, PS, XC: tl.constexpr, CI: tl.constexpr, CIP: tl.constexpr, HD: tl.constexpr, HP: tl.constexpr,
          TH: tl.constexpr, TW: tl.constexpr, PREC: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    ci = tl.arange(0, CIP)
    h = tl.arange(0, HP)
    b0 = tl.load(B0 + h)
    for t in range(pid, NT, NPROG):
        bi, yy, xx, pin = _tile(t, ntile, ntw, r, H, W, TH, TW)
        pix = (yy * W + xx)[:, None]
        xs = tl.load(X + _xoff(bi, pix, ci, XBS, S1, S2, CS, PS, XC), mask=pin[:, None] & (ci < CI)[None, :],
                     other=0.0)
        h0 = tl.dot(xs, tl.load(W0 + ci[:, None] * HP + h[None, :]), input_precision=PREC) + b0[None, :]
        tl.store(G1 + bi * H * W * HD + pix * HD + h[None, :], h0 * _gelu_cdf(h0), mask=pin[:, None] & (h < HD)[None, :])


@triton.jit
def _op_b(G1, MOD, DW1, DB1, W2, B2, GB, H, W, NT, NPROG, HD: tl.constexpr, HP: tl.constexpr, TH: tl.constexpr,
          TW: tl.constexpr, PREC: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    h = tl.arange(0, HP)
    hin = h < HD
    db1 = tl.load(DB1 + h)
    b2 = tl.load(B2 + h)
    for t in range(pid, NT, NPROG):
        bi, yy, xx, pin = _tile(t, ntile, ntw, r, H, W, TH, TW)
        hb = bi * H * W * HD
        d1 = _dw(G1, hb, yy, xx, h, hin, H, W, DW1, db1, HD, HP, BM)
        mm = _fence(tl.dot(_fence(d1 * _gelu_cdf(d1)), tl.load(W2 + h[:, None] * HP + h[None, :]), input_precision=PREC)) + b2[None, :]
        gam = tl.load(GB + bi * 2 * HD + h, mask=hin, other=0.0)
        bet = tl.load(GB + bi * 2 * HD + HD + h, mask=hin, other=0.0)
        tl.store(MOD + hb + (yy * W + xx)[:, None] * HD + h[None, :], mm * (1.0 + gam[None, :]) + bet[None, :],
                 mask=pin[:, None] & hin[None, :])


@triton.jit
def _op_c(MOD, Y, DW2, DB2, W3, B3, H, W, NT, NPROG, R, RBS, RS, RCS, RPS, RES: tl.constexpr, HD: tl.constexpr, HP: tl.constexpr, CO: tl.constexpr,
          COP: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr, PREC: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    h = tl.arange(0, HP)
    o = tl.arange(0, COP)
    db2 = tl.load(DB2 + h)
    b3 = tl.load(B3 + o)
    for t in range(pid, NT, NPROG):
        bi, yy, xx, pin = _tile(t, ntile, ntw, r, H, W, TH, TW)
        d2 = _dw(MOD, bi * H * W * HD, yy, xx, h, h < HD, H, W, DW2, db2, HD, HP, BM)
        y = tl.dot(_fence(d2 * _gelu_cdf(d2)), tl.load(W3 + h[:, None] * COP + o[None, :]), input_precision=PREC) + b3[None, :]
        if RES:     # y += residual (e.g. the block's current input, or the other operator's output: in place)
            y += tl.load(R + bi * RBS + RS + o[None, :] * RCS + (yy * W + xx)[:, None] * RPS,
                         mask=pin[:, None] & (o < CO)[None, :], other=0.0)
        tl.store(Y + bi * H * W * CO + (yy * W + xx)[:, None] * CO + o[None, :], y,
                 mask=pin[:, None] & (o < CO)[None, :])


@triton.jit
def _op_d(MOD, GY, GD2, PW3, PB3, PDB2, DW2, DB2, W3, H, W, NT, NPROG, HD: tl.constexpr, HP: tl.constexpr,
          CO: tl.constexpr, COP: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr, PREC: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    h = tl.arange(0, HP)
    hin = h < HD
    o = tl.arange(0, COP)
    oin = o < CO
    db2 = tl.load(DB2 + h)
    gw3 = tl.zeros([HP, COP], dtype=tl.float32)
    gb3 = tl.zeros([COP], dtype=tl.float32)
    gdb2 = tl.zeros([HP], dtype=tl.float32)
    for t in range(pid, NT, NPROG):
        bi, yy, xx, pin = _tile(t, ntile, ntw, r, H, W, TH, TW)
        pix = (yy * W + xx)[:, None]
        d2 = _dw(MOD, bi * H * W * HD, yy, xx, h, hin, H, W, DW2, db2, HD, HP, BM)
        cdf = _gelu_cdf(d2)
        g3 = tl.where(pin[:, None], d2 * cdf, 0.0)
        gy = tl.load(GY + bi * H * W * CO + pix * CO + o[None, :], mask=pin[:, None] & oin[None, :], other=0.0)
        gy = _fence(gy)
        gw3 += tl.dot(tl.trans(_fence(g3)), gy, input_precision=PREC)
        gb3 += tl.sum(gy, 0)
        gd2 = _fence(tl.dot(gy, tl.load(W3 + o[:, None] + h[None, :] * COP), input_precision=PREC)) * (cdf + d2 * _pdf(d2))
        gd2 = tl.where(pin[:, None] & hin[None, :], gd2, 0.0)
        tl.store(GD2 + bi * H * W * HD + pix * HD + h[None, :], gd2, mask=pin[:, None] & hin[None, :])
        gdb2 += tl.sum(gd2, 0)
    tl.store(PW3 + pid * HP * COP + h[:, None] * COP + o[None, :], gw3)
    tl.store(PB3 + pid * COP + o, gb3)
    tl.store(PDB2 + pid * HP + h, gdb2)


@triton.jit
def _op_e(G1, GD2, GD1, PW2, PB2, PDW2, PDB1, PGB, DW1, DB1, W2, B2, DW2, GB, H, W, NPB, NK, GDW: tl.constexpr, HD: tl.constexpr,
          HP: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr, PREC: tl.constexpr):
    """grid (NPB, B): persistent over the tiles of one sample, so the FiLM grads stay in registers."""
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    bi = tl.program_id(1)
    slot = bi * NPB + pid
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    h = tl.arange(0, HP)
    hin = h < HD
    kr = tl.arange(0, 16)
    db1 = tl.load(DB1 + h)
    b2 = tl.load(B2 + h)
    gam = tl.load(GB + bi * 2 * HD + h, mask=hin, other=0.0)
    bet = tl.load(GB + bi * 2 * HD + HD + h, mask=hin, other=0.0)
    gw2 = tl.zeros([HP, HP], dtype=tl.float32)
    gb2 = tl.zeros([HP], dtype=tl.float32)
    gdb1 = tl.zeros([HP], dtype=tl.float32)
    ggam = tl.zeros([HP], dtype=tl.float32)
    gbet = tl.zeros([HP], dtype=tl.float32)
    gdw2 = tl.zeros([16, HP], dtype=tl.float32)
    hb = bi.to(tl.int64) * H * W * HD
    for tt in range(pid, ntile, NPB):
        yy = (tt // ntw) * TH + r // TW
        xx = (tt % ntw) * TW + r % TW
        pin = (yy < H) & (xx < W)
        msk = pin[:, None] & hin[None, :]
        d1 = _dw(G1, hb, yy, xx, h, hin, H, W, DW1, db1, HD, HP, BM)
        cdf1 = _gelu_cdf(d1)
        g2 = tl.where(pin[:, None], d1 * cdf1, 0.0)
        g2 = _fence(g2)
        mm = _fence(tl.dot(g2, tl.load(W2 + h[:, None] * HP + h[None, :]), input_precision=PREC)) + b2[None, :]
        mod = tl.where(msk, mm * (1.0 + gam[None, :]) + bet[None, :], 0.0)
        gmod = tl.zeros([BM, HP], dtype=tl.float32)
        for k in tl.range(0, NK, loop_unroll_factor=1):          # runtime trip count: taps not all hoisted
            sy = yy - (k // 3 - 1)
            sx = xx - (k % 3 - 1)
            m = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)
            gt = tl.load(GD2 + hb + (sy * W + sx)[:, None] * HD + h[None, :], mask=m[:, None] & hin[None, :], other=0.0)
            gmod += gt * tl.load(DW2 + k * HP + h)[None, :]
            if GDW:
                gdw2 += tl.where((kr == k)[:, None], tl.sum(gt * mod, 0)[None, :], 0.0)
        gmod = tl.where(msk, gmod, 0.0)
        ggam += tl.sum(gmod * mm, 0)
        gbet += tl.sum(gmod, 0)
        gm = _fence(gmod * (1.0 + gam[None, :]))
        gw2 += tl.dot(tl.trans(g2), gm, input_precision=PREC)
        gb2 += tl.sum(gm, 0)
        gd1 = _fence(tl.dot(gm, tl.load(W2 + h[:, None] + h[None, :] * HP), input_precision=PREC)) * (cdf1 + d1 * _pdf(d1))
        gd1 = tl.where(msk, gd1, 0.0)
        tl.store(GD1 + hb + (yy * W + xx)[:, None] * HD + h[None, :], gd1, mask=msk)
        gdb1 += tl.sum(gd1, 0)
    tl.store(PW2 + slot * HP * HP + h[:, None] * HP + h[None, :], gw2)
    tl.store(PB2 + slot * HP + h, gb2)
    tl.store(PDB1 + slot * HP + h, gdb1)
    tl.store(PDW2 + slot * 16 * HP + kr[:, None] * HP + h[None, :], gdw2)
    tl.store(PGB + slot * 2 * HP + h, ggam)
    tl.store(PGB + slot * 2 * HP + HP + h, gbet)


@triton.jit
def _op_f(X, G1, GD1, GX, PW0, PB0, PDW1, W0, B0, DW1, H, W, NT, NPROG, NK, XBS, S1, S2, CS, PS,
          XC: tl.constexpr, A1: tl.constexpr, A2: tl.constexpr, GDW: tl.constexpr, CI: tl.constexpr, CIP: tl.constexpr,
          HD: tl.constexpr, HP: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr, PREC: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    ci = tl.arange(0, CIP)
    ciin = ci < CI
    h = tl.arange(0, HP)
    hin = h < HD
    kr = tl.arange(0, 16)
    b0 = tl.load(B0 + h)
    gw0 = tl.zeros([CIP, HP], dtype=tl.float32)
    gb0 = tl.zeros([HP], dtype=tl.float32)
    gdw1 = tl.zeros([16, HP], dtype=tl.float32)
    for t in range(pid, NT, NPROG):
        bi, yy, xx, pin = _tile(t, ntile, ntw, r, H, W, TH, TW)
        pix = (yy * W + xx)[:, None]
        hb = bi * H * W * HD
        xo = _xoff(bi, pix, ci, XBS, S1, S2, CS, PS, XC)
        xs = tl.load(X + xo, mask=pin[:, None] & ciin[None, :], other=0.0)
        xs = _fence(xs)
        h0 = _fence(tl.dot(xs, tl.load(W0 + ci[:, None] * HP + h[None, :]), input_precision=PREC)) + b0[None, :]
        g1 = tl.load(G1 + hb + pix * HD + h[None, :], mask=pin[:, None] & hin[None, :], other=0.0)
        gg1 = tl.zeros([BM, HP], dtype=tl.float32)
        for k in tl.range(0, NK, loop_unroll_factor=1):
            sy = yy - (k // 3 - 1)
            sx = xx - (k % 3 - 1)
            m = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)
            gd = tl.load(GD1 + hb + (sy * W + sx)[:, None] * HD + h[None, :], mask=m[:, None] & hin[None, :], other=0.0)
            gg1 += gd * tl.load(DW1 + k * HP + h)[None, :]
            if GDW:
                gdw1 += tl.where((kr == k)[:, None], tl.sum(gd * g1, 0)[None, :], 0.0)
        gh0 = _fence(tl.where(pin[:, None] & hin[None, :], gg1 * (_gelu_cdf(h0) + h0 * _pdf(h0)), 0.0))
        gw0 += tl.dot(tl.trans(xs), gh0, input_precision=PREC)
        gb0 += tl.sum(gh0, 0)
        gx = _fence(tl.dot(gh0, tl.load(W0 + ci[None, :] * HP + h[:, None]), input_precision=PREC))
        if A1 or A2:    # accumulate into the half(s) whose grad buffer already holds other contributions
            if A1 and A2:
                am = ci >= 0
            elif A1:
                am = ci < XC
            else:
                am = ci >= XC
            gx += tl.load(GX + xo, mask=pin[:, None] & (ciin & am)[None, :], other=0.0)
        tl.store(GX + xo, gx, mask=pin[:, None] & ciin[None, :])
    tl.store(PW0 + pid * CIP * HP + ci[:, None] * HP + h[None, :], gw0)
    tl.store(PB0 + pid * HP + h, gb0)
    tl.store(PDW1 + pid * 16 * HP + kr[:, None] * HP + h[None, :], gdw1)


class OPTiles:              # §13 sweep (RTX PRO 6000, B=5 x 270x480): 2.63 ms fwd+bwd vs eager 6.31
    a = (4, 32, 8, 1)
    b = (2, 64, 8, 1)
    c = (2, 32, 8, 1)
    d = (1, 32, 4, 1)
    e = (2, 16, 4, 1)
    f = (2, 32, 4, 2)
    nprog_per_sm = 8
    prec = "tf32"         # or "tf32x3" / "ieee"
    gdw = True            # False: skip dw weight grads (timing experiments only)


def _p2(n):
    return max(16, triton.next_power_of_2(n))


def _pack_op(op):
    h, tl_ = op.operator_head, op.operator_tail
    c0, dw1, c2, dw2, c3 = h[0], h[2], h[4], tl_[0], tl_[2]
    CI, HD, CO = c0.in_channels, c0.out_channels, c3.out_channels
    CIP, HP, COP = _p2(CI), _p2(HD), _p2(CO)
    f = dict(device=c0.weight.device, dtype=torch.float32)
    z = lambda *s: torch.zeros(*s, **f)  # noqa
    p = {}
    with torch.no_grad():
        p["w0"] = z(CIP, HP); p["w0"][:CI, :HD] = c0.weight.reshape(HD, CI).t()
        p["b0"] = z(HP); p["b0"][:HD] = c0.bias
        p["dw1"] = z(9, HP); p["dw1"][:, :HD] = dw1.weight.reshape(HD, 9).t()
        p["db1"] = z(HP); p["db1"][:HD] = dw1.bias
        p["w2"] = z(HP, HP); p["w2"][:HD, :HD] = c2.weight.reshape(HD, HD).t()
        p["b2"] = z(HP); p["b2"][:HD] = c2.bias
        p["dw2"] = z(9, HP); p["dw2"][:, :HD] = dw2.weight.reshape(HD, 9).t()
        p["db2"] = z(HP); p["db2"][:HD] = dw2.bias
        p["w3"] = z(HP, COP); p["w3"][:HD, :CO] = c3.weight.reshape(CO, HD).t()
        p["b3"] = z(COP); p["b3"][:CO] = c3.bias
    return p, (CI, CIP, HD, HP, CO, COP)


def _grid(T, key, B, H, W, nsm):
    th, tw, nw, ns = getattr(T, key)
    nt = B * triton.cdiv(H, th) * triton.cdiv(W, tw)
    npg = min(nt, getattr(T, key + "_nps", T.nprog_per_sm) * nsm)
    return npg, nt, dict(TH=th, TW=tw, PREC=T.prec, num_warps=nw, num_stages=ns)


def _op_fwd(p, meta, T, x, xa, gbc, B, H, W, y, res=None):
    """A, B, C launches. x read with addressing xa = (XBS, S1, S2, CS, PS, XC); y [B, CO, H, W] channels-last;
    res = (R, RBS, RS, RCS, RPS): y += residual. Returns g1, mod (saved for backward)."""
    CI, CIP, HD, HP, CO, COP = meta
    dev = y.device
    f = dict(device=dev, dtype=torch.float32, memory_format=torch.channels_last)
    nsm = _nsm(dev)
    g1 = torch.empty(B, HD, H, W, **f)
    mod = torch.empty(B, HD, H, W, **f)
    XBS, S1, S2, CS, PS, XC = xa
    npg, nt, kw = _grid(T, "a", B, H, W, nsm)
    _op_a[(npg,)](x, g1, p["w0"], p["b0"], H, W, nt, npg, XBS, S1, S2, CS, PS, XC=XC, CI=CI, CIP=CIP, HD=HD, HP=HP,
                  **kw)
    npg, nt, kw = _grid(T, "b", B, H, W, nsm)
    _op_b[(npg,)](g1, mod, p["dw1"], p["db1"], p["w2"], p["b2"], gbc, H, W, nt, npg, HD=HD, HP=HP, **kw)
    npg, nt, kw = _grid(T, "c", B, H, W, nsm)
    R, RBS, RS, RCS, RPS = res if res is not None else (y, 0, 0, 0, 0)
    _op_c[(npg,)](mod, y, p["dw2"], p["db2"], p["w3"], p["b3"], H, W, nt, npg, R, RBS, RS, RCS, RPS,
                  RES=res is not None, HD=HD, HP=HP, CO=CO, COP=COP, **kw)
    return g1, mod


def _op_bwd(p, meta, T, x, xa, gx, acc, gbc, g1, mod, gy, B, H, W):
    """D, E, F launches; gx written with the input addressing xa (acc = (A1, A2): accumulate into that half).
    Returns (ggb [B, 2 HD], [param grads in _params order])."""
    CI, CIP, HD, HP, CO, COP = meta
    f = dict(device=gy.device, dtype=torch.float32)
    nsm = _nsm(gy.device)
    npg, nt, kw = _grid(T, "d", B, H, W, nsm)
    gd2 = torch.empty_like(mod)
    pw3, pb3, pdb2 = torch.empty(npg, HP, COP, **f), torch.empty(npg, COP, **f), torch.empty(npg, HP, **f)
    _op_d[(npg,)](mod, gy, gd2, pw3, pb3, pdb2, p["dw2"], p["db2"], p["w3"], H, W, nt, npg,
                  HD=HD, HP=HP, CO=CO, COP=COP, **kw)
    _, nt, kw = _grid(T, "e", 1, H, W, nsm)
    npb = min(nt, triton.cdiv(getattr(T, "e_nps", T.nprog_per_sm) * nsm, B))
    gd1 = torch.empty_like(mod)
    S = B * npb
    pw2, pb2, pdb1 = torch.empty(S, HP, HP, **f), torch.empty(S, HP, **f), torch.empty(S, HP, **f)
    pdw2, pgb = torch.empty(S, 16, HP, **f), torch.empty(B, npb, 2, HP, **f)
    _op_e[(npb, B)](g1, gd2, gd1, pw2, pb2, pdw2, pdb1, pgb, p["dw1"], p["db1"], p["w2"], p["b2"], p["dw2"], gbc,
                    H, W, npb, 9, GDW=T.gdw, HD=HD, HP=HP, **kw)
    npg, nt, kw = _grid(T, "f", B, H, W, nsm)
    pw0, pb0, pdw1 = torch.empty(npg, CIP, HP, **f), torch.empty(npg, HP, **f), torch.empty(npg, 16, HP, **f)
    XBS, S1, S2, CS, PS, XC = xa
    _op_f[(npg,)](x, g1, gd1, gx, pw0, pb0, pdw1, p["w0"], p["b0"], p["dw1"], H, W, nt, npg, 9, XBS, S1, S2, CS, PS,
                  XC=XC, A1=acc[0], A2=acc[1], GDW=T.gdw, CI=CI, CIP=CIP, HD=HD, HP=HP, **kw)
    ggb = pgb.sum(1)[:, :, :HD].reshape(B, 2 * HD)
    g = [pw0.sum(0)[:CI, :HD].t().reshape(HD, CI, 1, 1), pb0.sum(0)[:HD],
         pdw1.sum(0)[:9, :HD].t().reshape(HD, 1, 3, 3), pdb1.sum(0)[:HD],
         pw2.sum(0)[:HD, :HD].t().reshape(HD, HD, 1, 1), pb2.sum(0)[:HD],
         pdw2.sum(0)[:9, :HD].t().reshape(HD, 1, 3, 3), pdb2.sum(0)[:HD],
         pw3.sum(0)[:HD, :CO].t().reshape(CO, HD, 1, 1), pb3.sum(0)[:CO]]
    return ggb, g


class _OpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gb, op, T, *params):
        p, meta = _pack_op(op)
        CI, CO = meta[0], meta[4]
        B, _, H, W = x.shape
        xc = x.contiguous(memory_format=torch.channels_last)
        gbc = gb.contiguous()
        y = torch.empty(B, CO, H, W, device=x.device, dtype=torch.float32, memory_format=torch.channels_last)
        g1, mod = _op_fwd(p, meta, T, xc, (H * W * CI, 0, 0, 1, CI, CI), gbc, B, H, W, y)
        ctx.save_for_backward(xc, gbc, g1, mod)
        ctx.p, ctx.meta, ctx.T = p, meta, T
        return y

    @staticmethod
    def backward(ctx, gy):
        x, gbc, g1, mod = ctx.saved_tensors
        CI = ctx.meta[0]
        B, _, H, W = x.shape
        gy = gy.contiguous(memory_format=torch.channels_last)
        gx = torch.empty_like(x)
        ggb, g = _op_bwd(ctx.p, ctx.meta, ctx.T, x, (H * W * CI, 0, 0, 1, CI, CI), gx, (False, False), gbc, g1, mod,
                         gy, B, H, W)
        return (gx, ggb, None, None, *g)


class _StageFn(torch.autograd.Function):
    """§14 the NikaBlock operator stage (operator_steps 1): with gn = GroupNorm output viewed [B, 3, C, H, W] (NCHW,
    slots t-1, t, t+1),  agg = gn[:, 1] + Fop(cat(gn[:, 0], gn[:, 1]), tf) + Bop(cat(gn[:, 1], gn[:, 2]), tb).
    The operators read their two input halves straight from gn (no cat / layout copies); Fop's C kernel adds gn[:, 1],
    Bop's adds Fop's output in place. Backward writes one gn-shaped grad: slot 1 = g_agg, then F (slots 0, 1 += ) and
    B (slots 1 +=, 2)."""

    @staticmethod
    def forward(ctx, gn, gbf, gbb, opf, opb, T, *params):
        B, n, C, H, W = gn.shape
        assert n == 3
        gn = gn.contiguous()
        pf, mf = _pack_op(opf)
        pb, mb = _pack_op(opb)
        assert mf[0] == mb[0] == 2 * C and mf[4] == mb[4] == C
        xbs, sl = 3 * C * H * W, C * H * W
        y = torch.empty(B, C, H, W, device=gn.device, dtype=torch.float32, memory_format=torch.channels_last)
        gbf, gbb = gbf.contiguous(), gbb.contiguous()
        g1f, modf = _op_fwd(pf, mf, T, gn, (xbs, 0, sl, H * W, 1, C), gbf, B, H, W, y, (gn, xbs, sl, H * W, 1))
        g1b, modb = _op_fwd(pb, mb, T, gn, (xbs, sl, 2 * sl, H * W, 1, C), gbb, B, H, W, y, (y, H * W * C, 0, 1, C))
        ctx.save_for_backward(gn, gbf, gbb, g1f, modf, g1b, modb)
        ctx.p, ctx.T = (pf, mf, pb, mb), T
        return y

    @staticmethod
    def backward(ctx, gy):
        gn, gbf, gbb, g1f, modf, g1b, modb = ctx.saved_tensors
        pf, mf, pb, mb = ctx.p
        B, _, C, H, W = gn.shape
        xbs, sl = 3 * C * H * W, C * H * W
        gy = gy.contiguous(memory_format=torch.channels_last)
        ggn = torch.empty_like(gn)
        ggn[:, 1].copy_(gy)
        ggf, gf = _op_bwd(pf, mf, ctx.T, gn, (xbs, 0, sl, H * W, 1, C), ggn, (False, True), gbf, g1f, modf, gy,
                          B, H, W)
        ggb, gb = _op_bwd(pb, mb, ctx.T, gn, (xbs, sl, 2 * sl, H * W, 1, C), ggn, (True, False), gbb, g1b, modb, gy,
                          B, H, W)
        return (ggn, ggf, ggb, None, None, None, *gf, *gb)


def _params(op):
    h, t = op.operator_head, op.operator_tail
    return [h[0].weight, h[0].bias, h[2].weight, h[2].bias, h[4].weight, h[4].bias,
            t[0].weight, t[0].bias, t[2].weight, t[2].bias]


def _convop_forward(self, x, t):
    gb = self.t_modulator(self.encoding(t))                     # [B, 2*hd] = cat(gamma, beta)
    if gb.shape[0] != x.shape[0]:
        gb = gb.expand(x.shape[0], -1)
    return _OpFn.apply(x, gb.float(), self, self._op_tiles, *_params(self))


def swap_train_ops(model, tiles=OPTiles, max_hd=64):
    from nika import ConvOperator
    n = 0
    for mod in model.modules():
        if isinstance(mod, ConvOperator) and not getattr(mod, "_fused_op", False) \
                and mod.operator_head[0].out_channels <= max_hd:
            object.__setattr__(mod, "_fused_op", True)
            object.__setattr__(mod, "_op_tiles", tiles)
            mod.forward = types.MethodType(_convop_forward, mod)
            n += 1
    return n


def _block_forward(self, norm_t, noise_op=None, **kw):
    """§14 NikaBlock.forward for the default call (no zero_* / return_* flags, operator_steps 1, plain operators):
    identical math up to the GroupNorm, then the operator stage as one _StageFn (fused ops read gn directly).
    Anything else falls back to the original forward."""
    ops_ok = getattr(self.forward_operators[0], "_fused_op", False) and getattr(self.backward_operators[0], "_fused_op",
                                                                                 False)
    if noise_op is not None or any(kw.values()) or self.efficient_mode or int(self.operator_steps) != 1 or not ops_ok:
        return type(self).forward(self, norm_t, noise_op=noise_op, **kw)
    if type(norm_t) is not torch.Tensor:
        norm_t = torch.tensor([norm_t], device=self.grid_features.grid.device, dtype=torch.float32)
    norm_t = (norm_t * (self.orig_T - 1) + float(self.operator_steps)) * self.dT
    B, S = norm_t.shape[0], 1
    times = (norm_t.unsqueeze(1) + self._operator_offsets.to(dtype=norm_t.dtype)).clamp(0.0, 1.0)   # [B, 3]
    times_flat = times.reshape(-1)
    zero_base = self._zero_base.expand(B, -1, -1, -1)
    shp = (B, 2 * S + 1, self.C, self.H, self.W)
    comps = {}
    comps['real'] = self.real_tucker(times_flat).view(shp) if hasattr(self, 'real_tucker') \
        else zero_base.unsqueeze(1).expand(*shp)
    comps['grid'] = self.grid_features(times_flat).view(shp) if hasattr(self, 'grid_features') \
        else zero_base.unsqueeze(1).expand(*shp)
    comps['complex'] = self.complex_tucker(times_flat, zero_tucker=False, zero_grid=False).view(shp) \
        if hasattr(self, 'complex_tucker') else zero_base.unsqueeze(1).expand(*shp)
    for name in ('realprod', 'spec_tucker', 'spec_grid'):
        if hasattr(self, name):
            comps[name] = getattr(self, name)(times_flat).view(shp)
    parts = [comps[name] for name in getattr(self, '_head_order', ['grid', 'real', 'complex'])]
    total_c = sum(p.shape[2] for p in parts)
    base_all = torch.cat(parts, dim=2)
    gn = self.groupnorm(base_all.view(B * (2 * S + 1), total_c, self.H, self.W)).view(B, 2 * S + 1, total_c,
                                                                                         self.H, self.W)
    opf, opb = self.forward_operators[0], self.backward_operators[0]

    def film(op, t):
        gb = op.t_modulator(op.encoding(t))
        return (gb.expand(B, -1) if gb.shape[0] != B else gb).float()

    agg = _StageFn.apply(gn, film(opf, times[:, 0]), film(opb, times[:, 2]), opf, opb, opf._op_tiles,
                         *_params(opf), *_params(opb))
    return self.upres(agg)


def swap_blocks(model):
    """§14: NikaBlock forwards -> _block_forward (after swap_train_ops). Returns the number swapped."""
    from nika import NikaBlock
    n = 0
    for mod in model.modules():
        if isinstance(mod, NikaBlock) and "forward" not in mod.__dict__:
            mod.forward = types.MethodType(_block_forward, mod)
            n += 1
    return n
