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
def _op_a(X, G1, W0, B0, H, W, NT, NPROG, CI: tl.constexpr, CIP: tl.constexpr, HD: tl.constexpr, HP: tl.constexpr,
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
        xs = tl.load(X + bi * H * W * CI + pix * CI + ci[None, :], mask=pin[:, None] & (ci < CI)[None, :], other=0.0)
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
def _op_c(MOD, Y, DW2, DB2, W3, B3, H, W, NT, NPROG, HD: tl.constexpr, HP: tl.constexpr, CO: tl.constexpr,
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
def _op_f(X, G1, GD1, GX, PW0, PB0, PDW1, W0, B0, DW1, H, W, NT, NPROG, NK, GDW: tl.constexpr, CI: tl.constexpr, CIP: tl.constexpr,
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
        xb = bi * H * W * CI
        hb = bi * H * W * HD
        xs = tl.load(X + xb + pix * CI + ci[None, :], mask=pin[:, None] & ciin[None, :], other=0.0)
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
        tl.store(GX + xb + pix * CI + ci[None, :], gx, mask=pin[:, None] & ciin[None, :])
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


class _OpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gb, op, T, *params):
        p, (CI, CIP, HD, HP, CO, COP) = _pack_op(op)
        B, _, H, W = x.shape
        xc = x.contiguous(memory_format=torch.channels_last)
        gbc = gb.contiguous()
        f = dict(device=x.device, dtype=torch.float32, memory_format=torch.channels_last)
        nsm = _nsm(x.device)
        g1 = torch.empty(B, HD, H, W, **f)
        mod = torch.empty(B, HD, H, W, **f)
        y = torch.empty(B, CO, H, W, **f)
        npg, nt, kw = _grid(T, "a", B, H, W, nsm)
        _op_a[(npg,)](xc, g1, p["w0"], p["b0"], H, W, nt, npg, CI=CI, CIP=CIP, HD=HD, HP=HP, **kw)
        npg, nt, kw = _grid(T, "b", B, H, W, nsm)
        _op_b[(npg,)](g1, mod, p["dw1"], p["db1"], p["w2"], p["b2"], gbc, H, W, nt, npg, HD=HD, HP=HP, **kw)
        npg, nt, kw = _grid(T, "c", B, H, W, nsm)
        _op_c[(npg,)](mod, y, p["dw2"], p["db2"], p["w3"], p["b3"], H, W, nt, npg, HD=HD, HP=HP, CO=CO, COP=COP, **kw)
        ctx.save_for_backward(xc, gbc, g1, mod)
        ctx.p, ctx.meta, ctx.T = p, (CI, CIP, HD, HP, CO, COP), T
        return y

    @staticmethod
    def backward(ctx, gy):
        x, gbc, g1, mod = ctx.saved_tensors
        p, (CI, CIP, HD, HP, CO, COP), T = ctx.p, ctx.meta, ctx.T
        B, _, H, W = x.shape
        gy = gy.contiguous(memory_format=torch.channels_last)
        f = dict(device=x.device, dtype=torch.float32)
        nsm = _nsm(x.device)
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
        gx = torch.empty_like(x)
        pw0, pb0, pdw1 = torch.empty(npg, CIP, HP, **f), torch.empty(npg, HP, **f), torch.empty(npg, 16, HP, **f)
        _op_f[(npg,)](x, g1, gd1, gx, pw0, pb0, pdw1, p["w0"], p["b0"], p["dw1"], H, W, nt, npg, 9, GDW=T.gdw,
                      CI=CI, CIP=CIP, HD=HD, HP=HP, **kw)
        ggb = pgb.sum(1)[:, :, :HD].reshape(B, 2 * HD)
        g = [pw0.sum(0)[:CI, :HD].t().reshape(HD, CI, 1, 1), pb0.sum(0)[:HD],
             pdw1.sum(0)[:9, :HD].t().reshape(HD, 1, 3, 3), pdb1.sum(0)[:HD],
             pw2.sum(0)[:HD, :HD].t().reshape(HD, HD, 1, 1), pb2.sum(0)[:HD],
             pdw2.sum(0)[:9, :HD].t().reshape(HD, 1, 3, 3), pdb2.sum(0)[:HD],
             pw3.sum(0)[:HD, :CO].t().reshape(CO, HD, 1, 1), pb3.sum(0)[:CO]]
        return (gx, ggb, None, None, *g)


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
