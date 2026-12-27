"""§12 training kernels: fused ConvNeXt block forward + backward.

y = x + W2 gelu(W1 LN(dw7(x)) + b1) + b2   (nika.ConvNeXtBlock), NHWC fp32, MLP dots tf32 (= eager with
allow_tf32), everything else fp32.
  fwd  one kernel: dw7 + LN + MLP + residual; also stores xhat (normalized, pre-affine) [P, C] and rstd [P]
       (saved for backward: x, xhat, rstd; no hidden-width activations).
  b1   grid (NPROG, HID/HC), persistent over tiles: per hidden chunk j: xn = xhat*lnw+lnb; h = xn W1j + b1j;
       g = gelu(h); gW2j += g^T gy, gh = (gy W2j^T) gelu'(h), gb1j, gW1j += xn^T gh (registers);
       gxn_j = gh W1j^T stored (plain store) to GXN[j].
  b2   grid (NPROG,): gxn = sum_j GXN[j]; LN backward -> ga (stored), gLN w/b, gdb; gdw = sum ga * shifted x.
  b3   gx = gy + dw7^T(ga).
Per-program weight-grad partials are summed with torch afterwards. Deterministic.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _q(x, BF: tl.constexpr):
    """§18D dot operand: bf16 (the product still accumulates in fp32) or fp32 -> tf32"""
    if BF:
        x = x.to(tl.bfloat16)
    return x


@triton.jit
def _cnx_fwd(X, Y, XH, RS, DW, DB, LNW, LNB, W1, B1, W2, B2, H, W, eps,
             C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, K: tl.constexpr,
             TH: tl.constexpr, TW: tl.constexpr, SAVE: tl.constexpr,
             BF: tl.constexpr = False, XB=None, SX: tl.constexpr = False):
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
    base = bi.to(tl.int64) * H * W * C
    off = base + (yy * W + xx)[:, None] * C + c[None, :]
    msk = pin[:, None] & cin[None, :]
    acc = tl.zeros([BM, CP], dtype=tl.float32) + tl.load(DB + c)[None, :]
    xc = tl.zeros([BM, CP], dtype=tl.float32)
    for dy in tl.static_range(K):
        sy = yy + (dy - R)
        my = (sy >= 0) & (sy < H)
        for dx in tl.static_range(K):
            sx = xx + (dx - R)
            m = my & (sx >= 0) & (sx < W)
            t = tl.load(X + base + (sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :], other=0.0)
            acc += t * tl.load(DW + (dy * K + dx) * CP + c)[None, :]
            if dy == R and dx == R:
                xc = t
    mean = tl.sum(acc, 1) / C
    d = tl.where(cin[None, :], acc - mean[:, None], 0.0)
    rstd = tl.rsqrt(tl.sum(d * d, 1) / C + eps)
    xhat = d * rstd[:, None]
    if SAVE:
        tl.store(XH + off, xhat, mask=msk)
        tl.store(RS + bi.to(tl.int64) * H * W + yy * W + xx, rstd, mask=pin)
    xn = xhat * tl.load(LNW + c)[None, :] + tl.load(LNB + c)[None, :]
    out = tl.zeros([BM, CP], dtype=tl.float32)
    hc = tl.arange(0, HC)
    for j in tl.static_range(HID // HC):
        w1 = tl.load(W1 + c[:, None] * HID + (j * HC + hc)[None, :])
        h = tl.dot(_q(xn, BF), _q(w1, BF)) + tl.load(B1 + j * HC + hc)[None, :]
        h = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))
        w2 = tl.load(W2 + (j * HC + hc)[:, None] * CP + c[None, :])
        out += tl.dot(_q(h, BF), _q(w2, BF))
    out += tl.load(B2 + c)[None, :] + xc
    tl.store(Y + off, out, mask=msk)
    if SX:
        tl.store(XB + off, xc, mask=msk)


@triton.jit
def _cnx_b1(XH, GY, GXN, PW1, PB1, PW2, PB2, LNW, LNB, W1, B1, W2, P, NPROG,
            C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, BM: tl.constexpr,
            STORE: tl.constexpr = True, BF: tl.constexpr = False):
    pid = tl.program_id(0)
    j = tl.program_id(1)
    ntile = tl.cdiv(P, BM)
    r = tl.arange(0, BM)
    c = tl.arange(0, CP)
    cin = c < C
    hc = tl.arange(0, HC)
    w1 = tl.load(W1 + c[:, None] * HID + (j * HC + hc)[None, :])          # [CP, HC]
    w2 = tl.load(W2 + (j * HC + hc)[:, None] * CP + c[None, :])          # [HC, CP]
    b1 = tl.load(B1 + j * HC + hc)
    lnw = tl.load(LNW + c)
    lnb = tl.load(LNB + c)
    gw1 = tl.zeros([CP, HC], dtype=tl.float32)
    gw2 = tl.zeros([HC, CP], dtype=tl.float32)
    gb1 = tl.zeros([HC], dtype=tl.float32)
    gb2 = tl.zeros([CP], dtype=tl.float32)
    for t in range(pid, ntile, NPROG):
        p = t.to(tl.int64) * BM + r
        pin = p < P
        off = p[:, None] * C + c[None, :]
        msk = pin[:, None] & cin[None, :]
        xh = tl.load(XH + off, mask=msk, other=0.0)
        xn = tl.where(msk, xh * lnw[None, :] + lnb[None, :], 0.0)
        gy = tl.load(GY + off, mask=msk, other=0.0)
        h = tl.dot(_q(xn, BF), _q(w1, BF)) + b1[None, :]
        cdf = 0.5 * (1.0 + tl.math.erf(h * 0.7071067811865476))
        gw2 += tl.dot(_q(tl.trans(h * cdf), BF), _q(gy, BF))
        gh = tl.dot(_q(gy, BF), _q(tl.trans(w2), BF)) * (cdf + h * tl.exp(-0.5 * h * h) * 0.3989422804014327)
        gb1 += tl.sum(gh, 0)
        gw1 += tl.dot(_q(tl.trans(xn), BF), _q(gh, BF))
        if STORE:
            tl.store(GXN + j.to(tl.int64) * P * C + off, tl.dot(_q(gh, BF), _q(tl.trans(w1), BF)), mask=msk)
        gb2 += tl.sum(gy, 0)
    pb = pid.to(tl.int64)
    tl.store(PW1 + pb * CP * HID + c[:, None] * HID + (j * HC + hc)[None, :], gw1)
    tl.store(PW2 + pb * HID * CP + (j * HC + hc)[:, None] * CP + c[None, :], gw2)
    tl.store(PB1 + pb * HID + j * HC + hc, gb1)
    if j == 0:
        tl.store(PB2 + pb * CP + c, gb2)


@triton.jit
def _cnx_b2(X, XH, RS, GXN, GA, PLW, PLB, PDW, PDB, LNW, Bn, H, W, PC, NPROG,
            C: tl.constexpr, CP: tl.constexpr, K: tl.constexpr, NCH: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr,
            GDW: tl.constexpr = True):
    BM: tl.constexpr = TH * TW
    R: tl.constexpr = K // 2
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    c = tl.arange(0, CP)
    cin = c < C
    lnw = tl.load(LNW + c)
    glw = tl.zeros([CP], dtype=tl.float32)
    glb = tl.zeros([CP], dtype=tl.float32)
    gdb = tl.zeros([CP], dtype=tl.float32)
    pb = pid.to(tl.int64)
    for t in range(pid, Bn * ntile, NPROG):
        bi = t // ntile
        tt = t % ntile
        yy = (tt // ntw) * TH + r // TW
        xx = (tt % ntw) * TW + r % TW
        pin = (yy < H) & (xx < W)
        base = bi.to(tl.int64) * H * W * C
        off = base + (yy * W + xx)[:, None] * C + c[None, :]
        msk = pin[:, None] & cin[None, :]
        xhat = tl.load(XH + off, mask=msk, other=0.0)
        rstd = tl.load(RS + bi.to(tl.int64) * H * W + yy * W + xx, mask=pin, other=0.0)
        gxn = tl.zeros([BM, CP], dtype=tl.float32)
        for jj in tl.static_range(NCH):
            gxn += tl.load(GXN + PC.to(tl.int64) * jj + off, mask=msk, other=0.0)
        glw += tl.sum(gxn * xhat, 0)
        glb += tl.sum(gxn, 0)
        gxh = gxn * lnw[None, :]
        m1 = tl.sum(gxh, 1) / C
        m2 = tl.sum(gxh * xhat, 1) / C
        ga = tl.where(msk, (gxh - m1[:, None] - xhat * m2[:, None]) * rstd[:, None], 0.0)
        tl.store(GA + off, ga, mask=msk)
        gdb += tl.sum(ga, 0)
        for dy in tl.static_range(K if GDW else 0):
            sy = yy + (dy - R)
            my = (sy >= 0) & (sy < H)
            for dx in tl.static_range(K):
                sx = xx + (dx - R)
                m = my & (sx >= 0) & (sx < W)
                xs = tl.load(X + base + (sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :],
                             other=0.0)
                tl.atomic_add(PDW + pb * K * K * CP + (dy * K + dx) * CP + c, tl.sum(ga * xs, 0))
    tl.store(PLW + pb * CP + c, glw)
    tl.store(PLB + pb * CP + c, glb)
    tl.store(PDB + pb * CP + c, gdb)


@triton.jit
def _xs(X, base, sy, my, xx, dx: tl.constexpr, c, cin, W, C: tl.constexpr, R: tl.constexpr):
    sx = xx + (dx - R)
    m = my & (sx >= 0) & (sx < W)
    return tl.load(X + base + (sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :], other=0.0)


@triton.jit
def _cnx_dwg(X, GA, PDW, Bn, H, W, NPROG, NK, C: tl.constexpr, CP: tl.constexpr, K: tl.constexpr,
             TH: tl.constexpr, TW: tl.constexpr):
    """dw7 weight grad gdw[dy, dx, c] = sum_p ga[p, c] x[p + (dy, dx) - R, c].  dy is the outer (runtime) loop; each
    program sweeps its tiles once per dy holding the 7 dx products in registers, so the cross-warp reductions
    happen 49x per program instead of 49x per tile.  K == 7."""
    BM: tl.constexpr = TH * TW
    R: tl.constexpr = K // 2
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    c = tl.arange(0, CP)
    cin = c < C
    pb = pid.to(tl.int64)
    for dy in tl.range(0, NK, loop_unroll_factor=1):
        a0 = tl.zeros([BM, CP], dtype=tl.float32)
        a1 = tl.zeros([BM, CP], dtype=tl.float32)
        a2 = tl.zeros([BM, CP], dtype=tl.float32)
        a3 = tl.zeros([BM, CP], dtype=tl.float32)
        a4 = tl.zeros([BM, CP], dtype=tl.float32)
        a5 = tl.zeros([BM, CP], dtype=tl.float32)
        a6 = tl.zeros([BM, CP], dtype=tl.float32)
        for t in range(pid, Bn * ntile, NPROG):
            bi = t // ntile
            tt = t % ntile
            yy = (tt // ntw) * TH + r // TW
            xx = (tt % ntw) * TW + r % TW
            pin = (yy < H) & (xx < W)
            base = bi.to(tl.int64) * H * W * C
            ga = tl.load(GA + base + (yy * W + xx)[:, None] * C + c[None, :], mask=pin[:, None] & cin[None, :],
                         other=0.0)
            sy = yy + (dy - R)
            my = (sy >= 0) & (sy < H)
            a0 += ga * _xs(X, base, sy, my, xx, 0, c, cin, W, C, R)
            a1 += ga * _xs(X, base, sy, my, xx, 1, c, cin, W, C, R)
            a2 += ga * _xs(X, base, sy, my, xx, 2, c, cin, W, C, R)
            a3 += ga * _xs(X, base, sy, my, xx, 3, c, cin, W, C, R)
            a4 += ga * _xs(X, base, sy, my, xx, 4, c, cin, W, C, R)
            a5 += ga * _xs(X, base, sy, my, xx, 5, c, cin, W, C, R)
            a6 += ga * _xs(X, base, sy, my, xx, 6, c, cin, W, C, R)
        o = PDW + pb * K * K * CP + dy * K * CP + c
        tl.store(o, tl.sum(a0, 0))
        tl.store(o + CP, tl.sum(a1, 0))
        tl.store(o + 2 * CP, tl.sum(a2, 0))
        tl.store(o + 3 * CP, tl.sum(a3, 0))
        tl.store(o + 4 * CP, tl.sum(a4, 0))
        tl.store(o + 5 * CP, tl.sum(a5, 0))
        tl.store(o + 6 * CP, tl.sum(a6, 0))


@triton.jit
def _cnx_b3(GA, GY, GX, DW, H, W, C: tl.constexpr, CP: tl.constexpr, K: tl.constexpr,
            TH: tl.constexpr, TW: tl.constexpr):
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
    base = bi.to(tl.int64) * H * W * C
    off = base + (yy * W + xx)[:, None] * C + c[None, :]
    msk = pin[:, None] & cin[None, :]
    acc = tl.load(GY + off, mask=msk, other=0.0)
    for dy in tl.static_range(K):
        sy = yy - (dy - R)
        my = (sy >= 0) & (sy < H)
        for dx in tl.static_range(K):
            sx = xx - (dx - R)
            m = my & (sx >= 0) & (sx < W)
            t = tl.load(GA + base + (sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :], other=0.0)
            acc += t * tl.load(DW + (dy * K + dx) * CP + c)[None, :]
    tl.store(GX + off, acc, mask=msk)


def _pack(blk):
    """current weights of a nika.ConvNeXtBlock in the kernels' padded fp32 layout."""
    dw, ln, l1, l2 = blk.dw_conv, blk.norm, blk.pw_conv1, blk.pw_conv2
    C, K, HID = dw.weight.shape[0], dw.weight.shape[-1], l1.weight.shape[0]
    CP = triton.next_power_of_2(C)
    f = dict(device=dw.weight.device, dtype=torch.float32)
    p = {}
    with torch.no_grad():
        p["dw"] = torch.zeros(K * K, CP, **f); p["dw"][:, :C] = dw.weight.reshape(C, K * K).t()
        p["db"] = torch.zeros(CP, **f); p["db"][:C] = dw.bias
        p["lnw"] = torch.zeros(CP, **f); p["lnw"][:C] = ln.weight
        p["lnb"] = torch.zeros(CP, **f); p["lnb"][:C] = ln.bias
        p["w1"] = torch.zeros(CP, HID, **f); p["w1"][:C] = l1.weight.t()
        p["b1"] = l1.bias.detach().float().contiguous()
        p["w2"] = torch.zeros(HID, CP, **f); p["w2"][:, :C] = l2.weight.t()
        p["b2"] = torch.zeros(CP, **f); p["b2"][:C] = l2.bias
    return p, C, CP, K, HID, float(ln.eps)


class CNXTiles:
    # (th, tw, warps, stages); b1 is flat over pixels: (BM, hc, warps, stages)
    fwd = (8, 16, 8, 2)
    b1 = (32, 64, 4, 1)        # §12 sweep (RTX PRO 6000, 5 x 270 x 480): C=48 4.48 ms fwd+bwd vs 14.8 eager
    b2 = (2, 32, 4, 1)
    b3 = (4, 16, 4, 1)
    dwg = None                 # §13 separate dw7 weight-grad kernel (2, 32, 4, 1): slower (7 passes), off
    dwg_nps = 2
    hc = 64                    # forward MLP chunk
    nprog_per_sm = 2
    bf = False                 # §18D: backward MLP dots with bf16 operands; xhat and chunk gradients stored in bf16
    bf_fwd = False             # §18D: bf16 operands in the forward MLP dots too (slower than tf32 on RTX PRO 6000)
    bf_dw = False              # §18D: x (saved for the dw7 weight grad) and ga stored in bf16
    wide = {"fwd": (1, 32, 8, 1), "b1": (32, 16, 4, 1), "b2": (2, 16, 4, 1), "b3": (2, 16, 4, 1)}   # CP >= 128


class CNXTilesBF(CNXTiles):
    """§18D bf16 variant for C = 64 refiner blocks (tiles from bench18.py / bench18b.py, as timed by bench18c.py)"""
    bf = True
    bf_dw = True
    fwd = (2, 16, 4, 1)
    b1 = (32, 128, 8, 1)
    nprog_per_sm = 1
    b2 = (1, 32, 1, 1)
    b2_nps = 8
    b3 = (2, 32, 4, 1)


def _t(tiles, name, CP):
    return tiles.wide[name] if CP >= 128 else getattr(tiles, name)


def _nsm(dev):
    return torch.cuda.get_device_properties(dev).multi_processor_count


def _cnx_bw_ga(x, xh, rs, gy, p, meta, tl_):
    """ConvNeXt backward up to (not including) b3: returns ga (grad wrt the dw7 output, NHWC) and the parameter
    grads (dww, dwb, lnw, lnb, w1, b1, w2, b2). gx = gy + dw7^T(ga) is left to the caller (b3 or a fused epilogue)."""
    C, CP, K, HID, eps = meta
    B, _, H, W = x.shape
    dev = x.device
    f = dict(device=dev, dtype=torch.float32)
    nsm = _nsm(dev)
    bm, hc, nw, ns = _t(tl_, "b1", CP)
    assert HID % hc == 0
    nch = HID // hc
    npg = min(triton.cdiv(B * H * W, bm), tl_.nprog_per_sm * nsm)
    bf = getattr(tl_, "bf", False)
    gxn = torch.empty((nch, B, H, W, C), device=dev, dtype=torch.bfloat16 if bf else torch.float32)   # NHWC per chunk
    pw1 = torch.empty(npg, CP, HID, **f)
    pw2 = torch.empty(npg, HID, CP, **f)
    pb1 = torch.empty(npg, HID, **f)
    pb2 = torch.empty(npg, CP, **f)
    _cnx_b1[(npg, nch)](xh, gy, gxn, pw1, pb1, pw2, pb2, p["lnw"], p["lnb"], p["w1"], p["b1"], p["w2"],
                        B * H * W, npg, C=C, CP=CP, HID=HID, HC=hc, BM=bm, BF=bf, num_warps=nw, num_stages=ns)
    th, tw, nw, ns = _t(tl_, "b2", CP)
    npg2 = min(B * triton.cdiv(H, th) * triton.cdiv(W, tw), getattr(tl_, "b2_nps", tl_.nprog_per_sm) * nsm)
    ga = torch.empty(x.shape, device=dev, dtype=torch.bfloat16 if getattr(tl_, "bf_dw", False) else torch.float32,
                     memory_format=torch.channels_last)
    plw = torch.empty(npg2, CP, **f)
    plb = torch.empty(npg2, CP, **f)
    pdb = torch.empty(npg2, CP, **f)
    sep = getattr(tl_, "dwg", None) is not None and K == 7 and CP < 128
    pdw = torch.zeros(npg2, K * K, CP, **f)
    _cnx_b2[(npg2,)](x, xh, rs, gxn, ga, plw, plb, pdw, pdb, p["lnw"], B, H, W, B * H * W * C, npg2,
                     C=C, CP=CP, K=K, NCH=nch, TH=th, TW=tw, GDW=getattr(tl_, "gdw", True) and not sep,
                     num_warps=nw, num_stages=ns)
    if sep:
        th, tw, nw, ns = tl_.dwg
        npg3 = min(B * triton.cdiv(H, th) * triton.cdiv(W, tw), tl_.dwg_nps * nsm)
        pdw = torch.empty(npg3, K * K, CP, **f)
        _cnx_dwg[(npg3,)](x, ga, pdw, B, H, W, npg3, K, C=C, CP=CP, K=K, TH=th, TW=tw, num_warps=nw,
                          num_stages=ns)
    g_dww = pdw.sum(0)[:, :C].t().reshape(C, 1, K, K)
    g_dwb = pdb.sum(0)[:C]
    g_lnw = plw.sum(0)[:C]
    g_lnb = plb.sum(0)[:C]
    g_w1 = pw1.sum(0)[:C].t()                 # [HID, C]  (Linear weight layout)
    g_b1 = pb1.sum(0)
    g_w2 = pw2.sum(0)[:, :C].t()              # [C, HID]
    g_b2 = pb2.sum(0)[:C]
    return ga, (g_dww, g_dwb, g_lnw, g_lnb, g_w1, g_b1, g_w2, g_b2)


class _CNXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dww, dwb, lnw, lnb, w1, b1, w2, b2, blk, tiles):
        p, C, CP, K, HID, eps = _pack(blk)
        B, _, H, W = x.shape
        xc = x.contiguous(memory_format=torch.channels_last)
        y = torch.empty_like(xc)
        xh = torch.empty_like(xc)
        rs = torch.empty(B, H, W, device=x.device, dtype=torch.float32)
        th, tw, nw, ns = _t(tiles, "fwd", CP)
        _cnx_fwd[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
            xc, y, xh, rs, p["dw"], p["db"], p["lnw"], p["lnb"], p["w1"], p["b1"], p["w2"], p["b2"], H, W, eps,
            C=C, CP=CP, HID=HID, HC=tiles.hc, K=K, TH=th, TW=tw, SAVE=True, num_warps=nw, num_stages=ns)
        ctx.save_for_backward(xc, xh, rs)
        ctx.p, ctx.meta, ctx.tiles = p, (C, CP, K, HID, eps), tiles
        return y

    @staticmethod
    def backward(ctx, gy):
        x, xh, rs = ctx.saved_tensors
        p, (C, CP, K, HID, eps), tl_ = ctx.p, ctx.meta, ctx.tiles
        B, _, H, W = x.shape
        gy = gy.contiguous(memory_format=torch.channels_last)
        ga, g = _cnx_bw_ga(x, xh, rs, gy, p, ctx.meta, tl_)
        th, tw, nw, ns = _t(tl_, "b3", CP)
        gx = torch.empty_like(x)
        _cnx_b3[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](ga, gy, gx, p["dw"], H, W, C=C, CP=CP, K=K, TH=th,
                                                               TW=tw, num_warps=nw, num_stages=ns)
        return (gx,) + g + (None, None)


class TrainConvNeXt(torch.nn.Module):
    """Drop-in for nika.ConvNeXtBlock (same parameters, shared by reference) with fused fwd + bwd kernels."""

    def __init__(self, blk, tiles=CNXTiles):
        super().__init__()
        self.blk = blk
        self.tiles = tiles

    def forward(self, x):
        b = self.blk
        return _CNXFn.apply(x, b.dw_conv.weight, b.dw_conv.bias, b.norm.weight, b.norm.bias, b.pw_conv1.weight,
                            b.pw_conv1.bias, b.pw_conv2.weight, b.pw_conv2.bias, b, self.tiles)


# ---- training swap: patch forwards in place (parameters, optimizer groups and state_dict keys unchanged) ----
def _cnx_forward(self, x):
    return _CNXFn.apply(x, self.dw_conv.weight, self.dw_conv.bias, self.norm.weight, self.norm.bias,
                        self.pw_conv1.weight, self.pw_conv1.bias, self.pw_conv2.weight, self.pw_conv2.bias, self,
                        self._tiles)


def _refined_upres_forward(self, u):
    """RefinedUpres(where="out", passes 1, no coarse/temporal/sym/edge) as PS(z + R(z)), z = the pre-shuffle
    decoder output (PU(PS(z)) = z exactly). Refiner in fp32/tf32 (R0: bf16 autocast)."""
    up = self.upres
    z = up.project_out(up.convnext(up.project_in(u.contiguous(memory_format=torch.channels_last))))
    return F.pixel_shuffle(z + self.ref(z), self.k)


def swap_train(model, tiles=CNXTiles, upres=True):
    """fused-kernel training forwards for every ConvNeXtBlock (decoder + refiner) and the RefinedUpres rewrite."""
    import types
    from nika import ConvNeXtBlock
    n = 0
    for mod in model.modules():
        if isinstance(mod, ConvNeXtBlock) and not hasattr(mod, "_tiles") \
                and mod.dw_conv.weight.shape[0] <= 64:     # §12: CP 128 (C 96) tf32 tiles lose to cuBLAS; eager
            object.__setattr__(mod, "_tiles", tiles)
            mod.forward = types.MethodType(_cnx_forward, mod)
            n += 1
    nr = 0
    if upres:
        from refine import RefinedUpres
        for mod in model.modules():
            if isinstance(mod, RefinedUpres):
                assert mod.where == "out" and mod.passes == 1 and mod._cref_fn is None and not mod.temporal \
                    and mod._sym_fn is None and mod._edge_fn is None
                mod.forward = types.MethodType(_refined_upres_forward, mod)
                nr += 1
    for mod in model.modules():           # channels_last weights for the 1x1 convs around the fused blocks
        if isinstance(mod, torch.nn.Conv2d) and mod.kernel_size == (1, 1):
            mod.to(memory_format=torch.channels_last)
    return n, nr


# ---- DwMlp training op: y = [FiLM] (W gelu(dw3(x) + db) + pb), the two halves of nika.ConvOperator ----
@triton.jit
def _gelu_cdf(d):
    return 0.5 * (1.0 + tl.math.erf(d * 0.7071067811865476))


@triton.jit
def _dwm_dw(X, DW, DB, base, yy, xx, c, cin, H, W, CI: tl.constexpr, CIP: tl.constexpr, BM: tl.constexpr):
    d = tl.zeros([BM, CIP], dtype=tl.float32) + tl.load(DB + c)[None, :]
    for dy in tl.static_range(3):
        sy = yy + (dy - 1)
        my = (sy >= 0) & (sy < H)
        for dx in tl.static_range(3):
            sx = xx + (dx - 1)
            m = my & (sx >= 0) & (sx < W)
            t = tl.load(X + base + (sy * W + sx)[:, None] * CI + c[None, :], mask=m[:, None] & cin[None, :], other=0.0)
            d += t * tl.load(DW + (dy * 3 + dx) * CIP + c)[None, :]
    return d


@triton.jit
def _dwm_fwd(X, Y, DW, DB, PW, PB, GB, H, W, CI: tl.constexpr, CIP: tl.constexpr, CO: tl.constexpr,
             COP: tl.constexpr, FILM: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    bi = tl.program_id(1)
    ntw = tl.cdiv(W, TW)
    r = tl.arange(0, BM)
    yy = (pid // ntw) * TH + r // TW
    xx = (pid % ntw) * TW + r % TW
    pin = (yy < H) & (xx < W)
    c = tl.arange(0, CIP)
    cin = c < CI
    o = tl.arange(0, COP)
    oin = o < CO
    d = _dwm_dw(X, DW, DB, bi.to(tl.int64) * H * W * CI, yy, xx, c, cin, H, W, CI, CIP, BM)
    g = d * _gelu_cdf(d)
    y = tl.dot(g, tl.load(PW + c[:, None] * COP + o[None, :])) + tl.load(PB + o)[None, :]
    if FILM:
        gam = tl.load(GB + bi * 2 * CO + o, mask=oin, other=0.0)
        bet = tl.load(GB + bi * 2 * CO + CO + o, mask=oin, other=0.0)
        y = y * (1.0 + gam[None, :]) + bet[None, :]
    tl.store(Y + bi.to(tl.int64) * H * W * CO + (yy * W + xx)[:, None] * CO + o[None, :], y,
             mask=pin[:, None] & oin[None, :])


@triton.jit
def _dwm_b1(X, GY, GD, PPW, PPB, PDW, PDB, GGB, DW, DB, PW, PB, GB, Bn, H, W, NPROG,
            CI: tl.constexpr, CIP: tl.constexpr, CO: tl.constexpr, COP: tl.constexpr, FILM: tl.constexpr,
            TH: tl.constexpr, TW: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    c = tl.arange(0, CIP)
    cin = c < CI
    o = tl.arange(0, COP)
    oin = o < CO
    pw = tl.load(PW + c[:, None] * COP + o[None, :])                    # [CIP, COP]
    pb = tl.load(PB + o)
    gpw = tl.zeros([CIP, COP], dtype=tl.float32)
    gpb = tl.zeros([COP], dtype=tl.float32)
    gdb = tl.zeros([CIP], dtype=tl.float32)
    pid64 = pid.to(tl.int64)
    for t in range(pid, Bn * ntile, NPROG):
        bi = t // ntile
        tt = t % ntile
        yy = (tt // ntw) * TH + r // TW
        xx = (tt % ntw) * TW + r % TW
        pin = (yy < H) & (xx < W)
        base = bi.to(tl.int64) * H * W * CI
        d = _dwm_dw(X, DW, DB, base, yy, xx, c, cin, H, W, CI, CIP, BM)
        cdf = _gelu_cdf(d)
        g = tl.where(pin[:, None], d * cdf, 0.0)
        gy = tl.load(GY + bi.to(tl.int64) * H * W * CO + (yy * W + xx)[:, None] * CO + o[None, :],
                     mask=pin[:, None] & oin[None, :], other=0.0)
        if FILM:
            gam = tl.load(GB + bi * 2 * CO + o, mask=oin, other=0.0)
            m = tl.dot(g, pw) + pb[None, :]
            tl.atomic_add(GGB + bi * 2 * CO + o, tl.sum(gy * m, 0), mask=oin)
            tl.atomic_add(GGB + bi * 2 * CO + CO + o, tl.sum(gy, 0), mask=oin)
            gm = gy * (1.0 + gam[None, :])
        else:
            gm = gy
        gpw += tl.dot(tl.trans(g), gm)
        gpb += tl.sum(gm, 0)
        gd = tl.dot(gm, tl.trans(pw)) * (cdf + d * tl.exp(-0.5 * d * d) * 0.3989422804014327)
        gd = tl.where(pin[:, None] & cin[None, :], gd, 0.0)
        tl.store(GD + base + (yy * W + xx)[:, None] * CI + c[None, :], gd, mask=pin[:, None] & cin[None, :])
        gdb += tl.sum(gd, 0)
        for dy in tl.static_range(3):
            sy = yy + (dy - 1)
            my = (sy >= 0) & (sy < H)
            for dx in tl.static_range(3):
                sx = xx + (dx - 1)
                mm = my & (sx >= 0) & (sx < W)
                xs = tl.load(X + base + (sy * W + sx)[:, None] * CI + c[None, :], mask=mm[:, None] & cin[None, :],
                             other=0.0)
                tl.atomic_add(PDW + pid64 * 9 * CIP + (dy * 3 + dx) * CIP + c, tl.sum(gd * xs, 0))
    tl.store(PPW + pid64 * CIP * COP + c[:, None] * COP + o[None, :], gpw)
    tl.store(PPB + pid64 * COP + o, gpb)
    tl.store(PDB + pid64 * CIP + c, gdb)


@triton.jit
def _dwm_b2(GD, GX, DW, H, W, CI: tl.constexpr, CIP: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    bi = tl.program_id(1)
    ntw = tl.cdiv(W, TW)
    r = tl.arange(0, BM)
    yy = (pid // ntw) * TH + r // TW
    xx = (pid % ntw) * TW + r % TW
    pin = (yy < H) & (xx < W)
    c = tl.arange(0, CIP)
    cin = c < CI
    base = bi.to(tl.int64) * H * W * CI
    acc = tl.zeros([BM, CIP], dtype=tl.float32)
    for dy in tl.static_range(3):
        sy = yy - (dy - 1)
        my = (sy >= 0) & (sy < H)
        for dx in tl.static_range(3):
            sx = xx - (dx - 1)
            m = my & (sx >= 0) & (sx < W)
            t = tl.load(GD + base + (sy * W + sx)[:, None] * CI + c[None, :], mask=m[:, None] & cin[None, :], other=0.0)
            acc += t * tl.load(DW + (dy * 3 + dx) * CIP + c)[None, :]
    tl.store(GX + base + (yy * W + xx)[:, None] * CI + c[None, :], acc, mask=pin[:, None] & cin[None, :])


class DWMTiles:
    fwd = (4, 16, 4, 1)
    b1 = (4, 16, 4, 1)
    b2 = (4, 16, 4, 1)
    nprog_per_sm = 4
    wide = {"fwd": (2, 16, 4, 1), "b1": (2, 16, 4, 1), "b2": (4, 16, 4, 1)}      # CIP >= 128


def _pack_dwm(dw, pw):
    CI, CO = dw.weight.shape[0], pw.weight.shape[0]
    CIP, COP = max(16, triton.next_power_of_2(CI)), max(16, triton.next_power_of_2(CO))
    f = dict(device=dw.weight.device, dtype=torch.float32)
    p = {}
    with torch.no_grad():
        p["dw"] = torch.zeros(9, CIP, **f); p["dw"][:, :CI] = dw.weight.reshape(CI, 9).t()
        p["db"] = torch.zeros(CIP, **f); p["db"][:CI] = dw.bias
        p["pw"] = torch.zeros(CIP, COP, **f); p["pw"][:CI, :CO] = pw.weight.reshape(CO, CI).t()
        p["pb"] = torch.zeros(COP, **f); p["pb"][:CO] = pw.bias
    return p, CI, CIP, CO, COP


class _DWMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gb, dww, dwb, pww, pwb, dw, pw, tiles):
        p, CI, CIP, CO, COP = _pack_dwm(dw, pw)
        B, _, H, W = x.shape
        xc = x.contiguous(memory_format=torch.channels_last)
        y = torch.empty(B, CO, H, W, device=x.device, dtype=torch.float32, memory_format=torch.channels_last)
        film = gb is not None
        gbc = gb.contiguous() if film else p["pb"]
        th, tw, nw, ns = tiles.wide["fwd"] if CIP >= 128 else tiles.fwd
        _dwm_fwd[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](xc, y, p["dw"], p["db"], p["pw"], p["pb"], gbc, H, W,
                                                               CI=CI, CIP=CIP, CO=CO, COP=COP, FILM=film, TH=th, TW=tw,
                                                               num_warps=nw, num_stages=ns)
        ctx.save_for_backward(xc, gbc)
        ctx.p, ctx.meta, ctx.tiles, ctx.film = p, (CI, CIP, CO, COP), tiles, film
        return y

    @staticmethod
    def backward(ctx, gy):
        x, gbc = ctx.saved_tensors
        p, (CI, CIP, CO, COP), tl_, film = ctx.p, ctx.meta, ctx.tiles, ctx.film
        B, _, H, W = x.shape
        gy = gy.contiguous(memory_format=torch.channels_last)
        f = dict(device=x.device, dtype=torch.float32)
        th, tw, nw, ns = tl_.wide["b1"] if CIP >= 128 else tl_.b1
        npg = min(B * triton.cdiv(H, th) * triton.cdiv(W, tw), tl_.nprog_per_sm * _nsm(x.device))
        gd = torch.empty_like(x)
        ppw = torch.empty(npg, CIP, COP, **f)
        ppb = torch.empty(npg, COP, **f)
        pdb = torch.empty(npg, CIP, **f)
        pdw = torch.zeros(npg, 9, CIP, **f)
        ggb = torch.zeros(B, 2 * CO, **f) if film else pdb
        _dwm_b1[(npg,)](x, gy, gd, ppw, ppb, pdw, pdb, ggb, p["dw"], p["db"], p["pw"], p["pb"], gbc, B, H, W, npg,
                        CI=CI, CIP=CIP, CO=CO, COP=COP, FILM=film, TH=th, TW=tw, num_warps=nw, num_stages=ns)
        th, tw, nw, ns = tl_.wide["b2"] if CIP >= 128 else tl_.b2
        gx = torch.empty_like(x)
        _dwm_b2[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](gd, gx, p["dw"], H, W, CI=CI, CIP=CIP, TH=th, TW=tw,
                                                              num_warps=nw, num_stages=ns)
        g_dww = pdw.sum(0)[:, :CI].t().reshape(CI, 1, 3, 3)
        g_dwb = pdb.sum(0)[:CI]
        g_pww = ppw.sum(0)[:CI, :CO].t().reshape(CO, CI, 1, 1)
        g_pwb = ppb.sum(0)[:CO]
        return gx, (ggb if film else None), g_dww, g_dwb, g_pww, g_pwb, None, None, None


def dwmlp(x, dw, pw, gb=None, tiles=DWMTiles):
    """fused [FiLM](pw(gelu(dw(x)))) training op; gb = cat(gamma, beta) [B, 2*CO] or None."""
    return _DWMFn.apply(x, gb, dw.weight, dw.bias, pw.weight, pw.bias, dw, pw, tiles)


def _convop_forward(self, x, t):
    """nika.ConvOperator.forward with the two dw3 halves fused (first 1x1 + GELU stays cuDNN)."""
    h = self.operator_head
    g1 = F.gelu(h[0](x.contiguous(memory_format=torch.channels_last)))
    gb = self.t_modulator(self.encoding(t))                       # [B, 2*hd] = cat(gamma, beta)
    if gb.shape[0] != x.shape[0]:
        gb = gb.expand(x.shape[0], -1)
    mod = dwmlp(g1, h[2], h[4], gb.float())
    tl_ = self.operator_tail
    return dwmlp(mod, tl_[0], tl_[2])


def swap_train_ops(model):
    import types
    from nika import ConvOperator
    n = 0
    for mod in model.modules():
        if isinstance(mod, ConvOperator) and not getattr(mod, "_fused_train", False) \
                and mod.operator_head[0].out_channels <= 64:       # wide (CIP 128) b1 exceeds smem: stays eager
            object.__setattr__(mod, "_fused_train", True)
            mod.forward = types.MethodType(_convop_forward, mod)
            n += 1
    return n


# ---- §13 backward v4: bP (gxn in registers over all hidden chunks -> LN backward -> ga), b1 (weight grads only,
#      STORE=False), b3p (gx = gy + dw^T ga, and the dw weight grad from the same 49 tap loads) ----
@triton.jit
def _fence(x):
    """opaque identity: stops Triton propagating mma operand/result layouts into neighbouring elementwise / tap code
    (§13: that made ptxas spill heavily)."""
    return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=False, pack=1)


@triton.jit
def _cnx_bP(XH, RS, GY, GA, PLW, PLB, PDB, PB2, LNW, LNB, W1, B1, W2, P, NPROG,
            C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    ntile = tl.cdiv(P, BM)
    r = tl.arange(0, BM)
    c = tl.arange(0, CP)
    cin = c < C
    hc = tl.arange(0, HC)
    lnw = tl.load(LNW + c)
    lnb = tl.load(LNB + c)
    glw = tl.zeros([CP], dtype=tl.float32)
    glb = tl.zeros([CP], dtype=tl.float32)
    gdb = tl.zeros([CP], dtype=tl.float32)
    gb2 = tl.zeros([CP], dtype=tl.float32)
    for t in range(pid, ntile, NPROG):
        p = t.to(tl.int64) * BM + r
        pin = p < P
        off = p[:, None] * C + c[None, :]
        msk = pin[:, None] & cin[None, :]
        xh = tl.load(XH + off, mask=msk, other=0.0)
        rstd = tl.load(RS + p, mask=pin, other=0.0)
        gy = tl.load(GY + off, mask=msk, other=0.0)
        xn = _fence(tl.where(msk, xh * lnw[None, :] + lnb[None, :], 0.0))
        gyf = _fence(gy)
        gxn = tl.zeros([BM, CP], dtype=tl.float32)
        for j in tl.static_range(HID // HC):
            h = _fence(tl.dot(xn, tl.load(W1 + c[:, None] * HID + (j * HC + hc)[None, :]))) \
                + tl.load(B1 + j * HC + hc)[None, :]
            gh = _fence(tl.dot(gyf, tl.load(W2 + (j * HC + hc)[None, :] * CP + c[:, None])))
            gh = _fence(gh * (0.5 * (1.0 + tl.math.erf(h * 0.7071067811865476)) + h * tl.exp(-0.5 * h * h) * 0.3989422804014327))
            gxn += tl.dot(gh, tl.load(W1 + c[None, :] * HID + (j * HC + hc)[:, None]))
        gxn = _fence(gxn)
        glw += tl.sum(gxn * xh, 0)
        glb += tl.sum(gxn, 0)
        gb2 += tl.sum(gy, 0)
        gxh = gxn * lnw[None, :]
        m1 = tl.sum(gxh, 1) / C
        m2 = tl.sum(gxh * xh, 1) / C
        ga = tl.where(msk, (gxh - m1[:, None] - xh * m2[:, None]) * rstd[:, None], 0.0)
        tl.store(GA + off, ga, mask=msk)
        gdb += tl.sum(ga, 0)
    pb = pid.to(tl.int64)
    tl.store(PLW + pb * CP + c, glw)
    tl.store(PLB + pb * CP + c, glb)
    tl.store(PDB + pb * CP + c, gdb)
    tl.store(PB2 + pb * CP + c, gb2)


@triton.jit
def _cnx_b3p(GA, GY, X, GX, PDW, DW, Bn, H, W, NPROG, NK, C: tl.constexpr, CP: tl.constexpr, K: tl.constexpr,
             TH: tl.constexpr, TW: tl.constexpr, UNROLL: tl.constexpr):
    """persistent: gx = gy + dw^T(ga); gdw[k] += sum_p ga[p - s_k] x[p] (per-program slots)."""
    BM: tl.constexpr = TH * TW
    R: tl.constexpr = K // 2
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    c = tl.arange(0, CP)
    cin = c < C
    pb = pid.to(tl.int64)
    for t in range(pid, Bn * ntile, NPROG):
        bi = t // ntile
        tt = t % ntile
        yy = (tt // ntw) * TH + r // TW
        xx = (tt % ntw) * TW + r % TW
        pin = (yy < H) & (xx < W)
        base = bi.to(tl.int64) * H * W * C
        off = base + (yy * W + xx)[:, None] * C + c[None, :]
        msk = pin[:, None] & cin[None, :]
        acc = tl.load(GY + off, mask=msk, other=0.0)
        xc = tl.load(X + off, mask=msk, other=0.0)
        for k in tl.range(0, NK, loop_unroll_factor=UNROLL):
            sy = yy - (k // K - R)
            sx = xx - (k % K - R)
            m = (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)
            g = tl.load(GA + base + (sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :], other=0.0)
            acc += g * tl.load(DW + k * CP + c)[None, :]
            tl.atomic_add(PDW + pb * K * K * CP + k * CP + c, tl.sum(g * xc, 0))
        tl.store(GX + off, acc, mask=msk)


def _bw_v4(ctx, gy):
    x, xh, rs = ctx.saved_tensors
    p, (C, CP, K, HID, eps), tl_ = ctx.p, ctx.meta, ctx.tiles
    B, _, H, W = x.shape
    gy = gy.contiguous(memory_format=torch.channels_last)
    f = dict(device=x.device, dtype=torch.float32)
    nsm = _nsm(x.device)
    P = B * H * W
    # weight grads of the MLP (chunk grid, no gxn store)
    bm, hc, nw, ns = tl_.b1
    nch = HID // hc
    npg = min(triton.cdiv(P, bm), tl_.nprog_per_sm * nsm)
    pw1, pw2 = torch.empty(npg, CP, HID, **f), torch.empty(npg, HID, CP, **f)
    pb1, pb2_ = torch.empty(npg, HID, **f), torch.empty(npg, CP, **f)
    _cnx_b1[(npg, nch)](xh, gy, xh, pw1, pb1, pw2, pb2_, p["lnw"], p["lnb"], p["w1"], p["b1"], p["w2"], P, npg,
                        C=C, CP=CP, HID=HID, HC=hc, BM=bm, STORE=False, num_warps=nw, num_stages=ns)
    # bP: gxn -> ga
    bm, hc, nw, ns = tl_.bP
    npP = min(triton.cdiv(P, bm), tl_.bP_nps * nsm)
    ga = torch.empty_like(x)
    plw, plb, pdb, pb2 = (torch.empty(npP, CP, **f) for _ in range(4))
    _cnx_bP[(npP,)](xh, rs, gy, ga, plw, plb, pdb, pb2, p["lnw"], p["lnb"], p["w1"], p["b1"], p["w2"], P, npP,
                    C=C, CP=CP, HID=HID, HC=hc, BM=bm, num_warps=nw, num_stages=ns)
    # b3p: gx and gdw
    th, tw, nw, ns = tl_.b3p
    np3 = min(B * triton.cdiv(H, th) * triton.cdiv(W, tw), tl_.b3p_nps * nsm)
    gx = torch.empty_like(x)
    pdw = torch.zeros(np3, K * K, CP, **f)
    _cnx_b3p[(np3,)](ga, gy, x, gx, pdw, p["dw"], B, H, W, np3, K * K, C=C, CP=CP, K=K, TH=th, TW=tw,
                     UNROLL=tl_.b3p_unroll, num_warps=nw, num_stages=ns)
    return (gx, pdw.sum(0)[:, :C].t().reshape(C, 1, K, K), pdb.sum(0)[:C], plw.sum(0)[:C], plb.sum(0)[:C],
            pw1.sum(0)[:C].t(), pb1.sum(0), pw2.sum(0)[:, :C].t(), pb2.sum(0)[:C], None, None)


class CNXTiles4(CNXTiles):
    v4 = True
    bP = (32, 64, 4, 1)          # (BM, hc, warps, stages)
    bP_nps = 4
    b3p = (2, 32, 4, 1)
    b3p_nps = 4
    b3p_unroll = 1


# ---- v3 ConvNeXt backward: no hidden-chunk partial buffers (needed for wide blocks, CP 128) ----
@triton.jit
def _cnx_bA(XH, GY, PW1, PB1, PW2, PB2, LNW, LNB, W1, B1, W2, P, NPROG,
            C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, BM: tl.constexpr):
    """weight grads of the MLP only, grid (NPROG, HID/HC); all chunks of a tile run concurrently (L2 reuse)."""
    pid = tl.program_id(0)
    j = tl.program_id(1)
    ntile = tl.cdiv(P, BM)
    r = tl.arange(0, BM)
    c = tl.arange(0, CP)
    cin = c < C
    hc = tl.arange(0, HC)
    w1 = tl.load(W1 + c[:, None] * HID + (j * HC + hc)[None, :])          # [CP, HC]
    w2t = tl.load(W2 + (j * HC + hc)[None, :] * CP + c[:, None])         # [CP, HC] = W2_j^T
    b1 = tl.load(B1 + j * HC + hc)
    lnw = tl.load(LNW + c)
    lnb = tl.load(LNB + c)
    gw1 = tl.zeros([CP, HC], dtype=tl.float32)
    gw2 = tl.zeros([HC, CP], dtype=tl.float32)
    gb1 = tl.zeros([HC], dtype=tl.float32)
    gb2 = tl.zeros([CP], dtype=tl.float32)
    for t in range(pid, ntile, NPROG):
        p = t.to(tl.int64) * BM + r
        pin = p < P
        off = p[:, None] * C + c[None, :]
        msk = pin[:, None] & cin[None, :]
        xn = tl.where(msk, tl.load(XH + off, mask=msk, other=0.0) * lnw[None, :] + lnb[None, :], 0.0)
        gy = tl.load(GY + off, mask=msk, other=0.0)
        h = tl.dot(xn, w1) + b1[None, :]
        cdf = 0.5 * (1.0 + tl.math.erf(h * 0.7071067811865476))
        gw2 += tl.dot(tl.trans(h * cdf), gy)
        gh = tl.dot(gy, w2t) * (cdf + h * tl.exp(-0.5 * h * h) * 0.3989422804014327)
        gb1 += tl.sum(gh, 0)
        gw1 += tl.dot(tl.trans(xn), gh)
        gb2 += tl.sum(gy, 0)
    pb = pid.to(tl.int64)
    tl.store(PW1 + pb * CP * HID + c[:, None] * HID + (j * HC + hc)[None, :], gw1)
    tl.store(PW2 + pb * HID * CP + (j * HC + hc)[:, None] * CP + c[None, :], gw2)
    tl.store(PB1 + pb * HID + j * HC + hc, gb1)
    if j == 0:
        tl.store(PB2 + pb * CP + c, gb2)


@triton.jit
def _cnx_bB(X, XH, RS, GY, GA, PLW, PLB, PDW, PDB, LNW, LNB, W1, B1, W2, Bn, H, W, NPROG,
            C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, K: tl.constexpr,
            TH: tl.constexpr, TW: tl.constexpr):
    """gxn = sum_j (gy W2_j^T * gelu'(h_j)) W1_j^T in registers, then LN backward -> ga, gLN, gdb, gdw."""
    BM: tl.constexpr = TH * TW
    R: tl.constexpr = K // 2
    pid = tl.program_id(0)
    ntw = tl.cdiv(W, TW)
    ntile = tl.cdiv(H, TH) * ntw
    r = tl.arange(0, BM)
    c = tl.arange(0, CP)
    cin = c < C
    hc = tl.arange(0, HC)
    lnw = tl.load(LNW + c)
    lnb = tl.load(LNB + c)
    glw = tl.zeros([CP], dtype=tl.float32)
    glb = tl.zeros([CP], dtype=tl.float32)
    gdb = tl.zeros([CP], dtype=tl.float32)
    pb = pid.to(tl.int64)
    for t in range(pid, Bn * ntile, NPROG):
        bi = t // ntile
        tt = t % ntile
        yy = (tt // ntw) * TH + r // TW
        xx = (tt % ntw) * TW + r % TW
        pin = (yy < H) & (xx < W)
        base = bi.to(tl.int64) * H * W * C
        off = base + (yy * W + xx)[:, None] * C + c[None, :]
        msk = pin[:, None] & cin[None, :]
        xhat = tl.load(XH + off, mask=msk, other=0.0)
        rstd = tl.load(RS + bi.to(tl.int64) * H * W + yy * W + xx, mask=pin, other=0.0)
        xn = tl.where(msk, xhat * lnw[None, :] + lnb[None, :], 0.0)
        gy = tl.load(GY + off, mask=msk, other=0.0)
        gxn = tl.zeros([BM, CP], dtype=tl.float32)
        for j in tl.static_range(HID // HC):
            w1 = tl.load(W1 + c[:, None] * HID + (j * HC + hc)[None, :])      # [CP, HC]
            w2t = tl.load(W2 + (j * HC + hc)[None, :] * CP + c[:, None])     # [CP, HC]
            w1t = tl.load(W1 + c[None, :] * HID + (j * HC + hc)[:, None])     # [HC, CP]
            h = tl.dot(xn, w1) + tl.load(B1 + j * HC + hc)[None, :]
            cdf = 0.5 * (1.0 + tl.math.erf(h * 0.7071067811865476))
            gh = tl.dot(gy, w2t) * (cdf + h * tl.exp(-0.5 * h * h) * 0.3989422804014327)
            gxn += tl.dot(gh, w1t)
        glw += tl.sum(gxn * xhat, 0)
        glb += tl.sum(gxn, 0)
        gxh = gxn * lnw[None, :]
        m1 = tl.sum(gxh, 1) / C
        m2 = tl.sum(gxh * xhat, 1) / C
        ga = tl.where(msk, (gxh - m1[:, None] - xhat * m2[:, None]) * rstd[:, None], 0.0)
        tl.store(GA + off, ga, mask=msk)
        gdb += tl.sum(ga, 0)
        for dy in tl.static_range(K):
            sy = yy + (dy - R)
            my = (sy >= 0) & (sy < H)
            for dx in tl.static_range(K):
                sx = xx + (dx - R)
                m = my & (sx >= 0) & (sx < W)
                xs = tl.load(X + base + (sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :],
                             other=0.0)
                tl.atomic_add(PDW + pb * K * K * CP + (dy * K + dx) * CP + c, tl.sum(ga * xs, 0))
    tl.store(PLW + pb * CP + c, glw)
    tl.store(PLB + pb * CP + c, glb)
    tl.store(PDB + pb * CP + c, gdb)


class CNXTiles3(CNXTiles):
    v3 = True
    bA = (32, 64, 4, 1)          # (BM, hc, warps, stages)
    bB = (2, 32, 4, 1, 32)       # (th, tw, warps, stages, hc)
    resident = 2                 # programs per SM for bA (split over the HID/hc chunks)
    nprog_per_sm = 2
    wide = dict(CNXTiles.wide, bA=(32, 32, 4, 1), bB=(2, 16, 4, 1, 32))


def _cnx_backward_v3(ctx, gy):
    x, xh, rs = ctx.saved_tensors
    p, (C, CP, K, HID, eps), tl_ = ctx.p, ctx.meta, ctx.tiles
    B, _, H, W = x.shape
    gy = gy.contiguous(memory_format=torch.channels_last)
    dev = x.device
    f = dict(device=dev, dtype=torch.float32)
    nsm = _nsm(dev)
    wide = CP >= 128
    bm, hc, nw, ns = tl_.wide["bA"] if wide else tl_.bA
    nch = HID // hc
    npg = max(1, min(triton.cdiv(B * H * W, bm), tl_.resident * nsm // nch))
    pw1 = torch.empty(npg, CP, HID, **f)
    pw2 = torch.empty(npg, HID, CP, **f)
    pb1 = torch.empty(npg, HID, **f)
    pb2 = torch.empty(npg, CP, **f)
    _cnx_bA[(npg, nch)](xh, gy, pw1, pb1, pw2, pb2, p["lnw"], p["lnb"], p["w1"], p["b1"], p["w2"], B * H * W, npg,
                        C=C, CP=CP, HID=HID, HC=hc, BM=bm, num_warps=nw, num_stages=ns)
    th, tw, nw, ns, hcb = tl_.wide["bB"] if wide else tl_.bB
    npg2 = min(B * triton.cdiv(H, th) * triton.cdiv(W, tw), tl_.nprog_per_sm * nsm)
    ga = torch.empty_like(x)
    plw = torch.empty(npg2, CP, **f)
    plb = torch.empty(npg2, CP, **f)
    pdb = torch.empty(npg2, CP, **f)
    pdw = torch.zeros(npg2, K * K, CP, **f)
    _cnx_bB[(npg2,)](x, xh, rs, gy, ga, plw, plb, pdw, pdb, p["lnw"], p["lnb"], p["w1"], p["b1"], p["w2"], B, H, W,
                     npg2, C=C, CP=CP, HID=HID, HC=hcb, K=K, TH=th, TW=tw, num_warps=nw, num_stages=ns)
    th, tw, nw, ns = _t(tl_, "b3", CP)
    gx = torch.empty_like(x)
    _cnx_b3[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](ga, gy, gx, p["dw"], H, W, C=C, CP=CP, K=K, TH=th,
                                                           TW=tw, num_warps=nw, num_stages=ns)
    return (gx, pdw.sum(0)[:, :C].t().reshape(C, 1, K, K), pdb.sum(0)[:C], plw.sum(0)[:C], plb.sum(0)[:C],
            pw1.sum(0)[:C].t(), pb1.sum(0), pw2.sum(0)[:, :C].t(), pb2.sum(0)[:C], None, None)


_bw_v2 = _CNXFn.backward


def _cnx_backward(ctx, gy):
    if getattr(ctx.tiles, "v4", False) and ctx.meta[1] < 128:
        return _bw_v4(ctx, gy)
    return _cnx_backward_v3(ctx, gy) if getattr(ctx.tiles, "v3", False) else _bw_v2(ctx, gy)


_CNXFn.backward = staticmethod(_cnx_backward)
