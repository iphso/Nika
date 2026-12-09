"""Whole-block fusion of NIKA's ConvNeXtBlock (nika.py) in one Triton kernel, NHWC.

    y = x + W2 . gelu(W1 . LN(dw7(x)) + b1) + b2

One program = a TH x TW pixel tile x all C channels:
  dw7      49 shifted [BM, CP] loads (fp32 accumulate); the centre tap is kept for the residual
  LN       over channels, fp32
  MLP      hidden 4C processed in HC-wide chunks: h_j = gelu(xn @ W1[:, j] + b1[j]); out += h_j @ W2[j, :]
           (tensor-core dots; the 4C hidden never leaves registers)
  out      + b2 + x, stored in the I/O dtype
So the block reads x (plus halo, from L1/L2) and writes y once: the unfused graph writes and re-reads the dw output,
the LN output, the 4C hidden (and its GELU), and the MLP output.

Precision knobs (constexpr):
  io     dtype of x / y in memory (fp32 or bf16)
  dot    "bf16" (bf16 operands, fp32 accumulate) or "tf32" (fp32 operands, tf32 tensor cores)
dw, LN, GELU, bias and residual are always fp32 in registers.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _convnext_fused(X, Y, DW, DB, LNW, LNB, W1, B1, W2, B2, H, W, eps,
                    C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, K: tl.constexpr,
                    TH: tl.constexpr, TW: tl.constexpr, DOT_BF16: tl.constexpr, OUT_BF16: tl.constexpr):
    BM: tl.constexpr = TH * TW
    R: tl.constexpr = K // 2
    pid = tl.program_id(0)
    bi = tl.program_id(1)
    ntw = tl.cdiv(W, TW)
    ty0 = (pid // ntw) * TH
    tx0 = (pid % ntw) * TW
    r = tl.arange(0, BM)
    yy = ty0 + r // TW
    xx = tx0 + r % TW
    pin = (yy < H) & (xx < W)
    c = tl.arange(0, CP)
    cin = c < C
    base = bi.to(tl.int64) * H * W * C

    # depthwise KxK, zero padding
    acc = tl.zeros([BM, CP], dtype=tl.float32) + tl.load(DB + c)[None, :]
    xc = tl.zeros([BM, CP], dtype=tl.float32)
    for dy in tl.static_range(K):
        sy = yy + (dy - R)
        my = (sy >= 0) & (sy < H)
        for dx in tl.static_range(K):
            sx = xx + (dx - R)
            m = my & (sx >= 0) & (sx < W)
            t = tl.load(X + base + (sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :],
                        other=0.0).to(tl.float32)
            acc += t * tl.load(DW + (dy * K + dx) * CP + c)[None, :]
            if dy == R and dx == R:
                xc = t

    # LayerNorm over the C real channels (padded channels are exactly 0 in acc: DW/DB padded with 0)
    mean = tl.sum(acc, 1) / C
    d = tl.where(cin[None, :], acc - mean[:, None], 0.0)
    var = tl.sum(d * d, 1) / C
    xn = d * tl.rsqrt(var + eps)[:, None] * tl.load(LNW + c)[None, :] + tl.load(LNB + c)[None, :]
    if DOT_BF16:
        xd = xn.to(tl.bfloat16)
    else:
        xd = xn

    # MLP, hidden in HC chunks
    out = tl.zeros([BM, CP], dtype=tl.float32)
    hc = tl.arange(0, HC)
    for j in tl.static_range(HID // HC):
        w1 = tl.load(W1 + c[:, None] * HID + (j * HC + hc)[None, :])           # [CP, HC]
        h = tl.dot(xd, w1) + tl.load(B1 + j * HC + hc)[None, :]
        h = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))            # exact GELU (nn.GELU default)
        w2 = tl.load(W2 + (j * HC + hc)[:, None] * CP + c[None, :])           # [HC, CP]
        if DOT_BF16:
            out += tl.dot(h.to(tl.bfloat16), w2)
        else:
            out += tl.dot(h, w2)
    out += tl.load(B2 + c)[None, :] + xc
    if OUT_BF16:
        o = out.to(tl.bfloat16)
    else:
        o = out
    tl.store(Y + base + (yy * W + xx)[:, None] * C + c[None, :], o, mask=pin[:, None] & cin[None, :])


class FusedConvNeXt:
    """Packed weights of one nika.ConvNeXtBlock for the fused kernel. Call on an NCHW-shaped tensor whose memory is
    channels_last (x.permute(0, 2, 3, 1) contiguous); returns the same layout."""

    # best tiles of the §6 sweep (RTX PRO 6000, 270x480, bs8): (th, tw, num_warps, num_stages) per I/O dtype
    TILES = {torch.float32: (8, 16, 8, 2), torch.bfloat16: (4, 32, 8, 1)}

    def __init__(self, blk, dot="bf16", tiles=None, hc=64):
        dw = blk.dw_conv
        C = dw.weight.shape[0]
        K = dw.weight.shape[-1]
        HID = blk.pw_conv1.weight.shape[0]
        CP = triton.next_power_of_2(C)
        assert HID % hc == 0 and dw.padding == (K // 2, K // 2) and dw.groups == C
        dev = dw.weight.device
        f32 = dict(device=dev, dtype=torch.float32)
        wdt = torch.bfloat16 if dot == "bf16" else torch.float32
        with torch.no_grad():
            self.dw = torch.zeros(K * K, CP, **f32)
            self.dw[:, :C] = dw.weight.reshape(C, K * K).t().float()
            self.db = torch.zeros(CP, **f32)
            self.db[:C] = dw.bias.float()
            self.lnw = torch.zeros(CP, **f32)
            self.lnw[:C] = blk.norm.weight.float()
            self.lnb = torch.zeros(CP, **f32)
            self.lnb[:C] = blk.norm.bias.float()
            self.w1 = torch.zeros(CP, HID, **f32)
            self.w1[:C] = blk.pw_conv1.weight.t().float()
            self.w1 = self.w1.to(wdt).contiguous()
            self.b1 = blk.pw_conv1.bias.float().contiguous()
            self.w2 = torch.zeros(HID, CP, **f32)
            self.w2[:, :C] = blk.pw_conv2.weight.t().float()
            self.w2 = self.w2.to(wdt).contiguous()
            self.b2 = torch.zeros(CP, **f32)
            self.b2[:C] = blk.pw_conv2.bias.float()
        self.eps = float(blk.norm.eps)
        self.C, self.CP, self.HID, self.K, self.dot = C, CP, HID, K, dot
        self.tiles, self.hc = {**self.TILES, **(tiles or {})}, hc

    def __call__(self, x, out=None):
        B, C, H, W = x.shape
        assert C == self.C and x.permute(0, 2, 3, 1).is_contiguous(), "x must be channels_last"
        assert x.dtype in (torch.float32, torch.bfloat16)
        y = torch.empty_like(x) if out is None else out
        th, tw, nw, ns = self.tiles[x.dtype]
        grid = (triton.cdiv(H, th) * triton.cdiv(W, tw), B)
        _convnext_fused[grid](x, y, self.dw, self.db, self.lnw, self.lnb, self.w1, self.b1, self.w2, self.b2, H, W,
                              self.eps, C=C, CP=self.CP, HID=self.HID, HC=self.hc, K=self.K, TH=th, TW=tw,
                              DOT_BF16=self.dot == "bf16", OUT_BF16=y.dtype == torch.bfloat16,
                              num_warps=nw, num_stages=ns)
        return y


# ---- deployment: opaque custom ops (flexible layout: inductor passes its own NHWC tensors, no stride copies) ----
_REG = {}
_LIB = torch.library.Library("nikafuse", "DEF")
_LIB.define("convnext(Tensor x, str handle) -> Tensor", tags=(torch.Tag.flexible_layout,))
_LIB.define("convop(Tensor x, Tensor gb, str handle) -> Tensor", tags=(torch.Tag.flexible_layout,))
_LIB.define("dwmlp(Tensor x, Tensor gb, str handle) -> Tensor", tags=(torch.Tag.flexible_layout,))


def _cl(x):
    return x.contiguous(memory_format=torch.channels_last)


@torch.library.impl(_LIB, "convnext", "CUDA")
def _convnext_impl(x, handle):
    return _REG[handle](_cl(x))


@torch.library.register_fake("nikafuse::convnext")
def _(x, handle):
    return torch.empty_like(x, memory_format=torch.channels_last)


@torch.library.impl(_LIB, "convop", "CUDA")
def _convop_impl(x, gb, handle):
    return _REG[handle](_cl(x), gb)


@torch.library.register_fake("nikafuse::convop")
def _(x, gb, handle):
    f = _REG[handle]
    return torch.empty((x.shape[0], f.CO, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype,
                       memory_format=torch.channels_last)


@torch.library.impl(_LIB, "dwmlp", "CUDA")
def _dwmlp_impl(x, gb, handle):
    return _REG[handle](_cl(x), gb)


@torch.library.register_fake("nikafuse::dwmlp")
def _(x, gb, handle):
    f = _REG[handle]
    return torch.empty((x.shape[0], f.CO, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype,
                       memory_format=torch.channels_last)


class FusedBlock(torch.nn.Module):
    def __init__(self, blk, **kw):
        super().__init__()
        self.h = str(len(_REG))
        _REG[self.h] = FusedConvNeXt(blk, **kw)

    def forward(self, x):
        return torch.ops.nikafuse.convnext(_cl(x), self.h)   # in-graph: inductor can fold it into the producer


class FusedOperator(torch.nn.Module):
    """nika.ConvOperator with the conv stack in one kernel; the tiny time-modulation MLP stays in torch."""

    def __init__(self, op, **kw):
        super().__init__()
        self.encoding, self.t_modulator = op.encoding, op.t_modulator
        self.h = str(len(_REG))
        _REG[self.h] = FusedConvOperator(op, **kw)

    def forward(self, x, t):
        gb = self.t_modulator(self.encoding(t)).float().view(x.shape[0], 2, -1)
        return torch.ops.nikafuse.convop(x, gb, self.h)


class SplitOperator(torch.nn.Module):
    """nika.ConvOperator as 1x1+GELU (left to inductor) -> dwmlp(dw3, GELU, 1x1, FiLM) -> dwmlp(dw3, GELU, 1x1):
    each kernel starts with its depthwise conv reading global memory, so no in-kernel halo exchange is needed."""

    def __init__(self, op, dot="bf16"):
        super().__init__()
        hd, tl_ = op.operator_head, op.operator_tail
        self.inp = hd[0]
        self.encoding, self.t_modulator = op.encoding, op.t_modulator
        self.h1, self.h2 = str(len(_REG)), str(len(_REG) + 1)
        _REG[self.h1] = DwMlp(hd[2], hd[4], dot=dot)
        _REG[self.h2] = DwMlp(tl_[0], tl_[2], dot=dot)
        self.HD = hd[4].weight.shape[0]

    def forward(self, x, t):
        a = _cl(torch.nn.functional.gelu(self.inp(x)))
        gb = self.t_modulator(self.encoding(t)).float().view(x.shape[0], 2, -1)
        m = torch.ops.nikafuse.dwmlp(a, gb, self.h1)
        return torch.ops.nikafuse.dwmlp(m, gb[:, :0], self.h2)


def swap_split_operators(model, **kw):
    from nika import ConvOperator
    return _swap(model, ConvOperator, SplitOperator, **kw)


def _swap(model, cls, wrap, **kw):
    n = 0
    for _, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if type(ch) is cls:
                setattr(mod, cn, wrap(ch, **kw))
                n += 1
    return n


def swap_fused_convnext(model, **kw):
    """Replace every nika.ConvNeXtBlock by FusedBlock(**kw). Returns the number swapped."""
    from nika import ConvNeXtBlock
    return _swap(model, ConvNeXtBlock, FusedBlock, **kw)


def swap_fused_operators(model, **kw):
    """Replace every nika.ConvOperator by FusedOperator(**kw). Returns the number swapped."""
    from nika import ConvOperator
    return _swap(model, ConvOperator, FusedOperator, **kw)


# ---- nika.ConvOperator in one kernel ----------------------------------------------------------------------------
#   A = gelu(Wa x + ba)                       (1x1, CI -> HD)
#   M = (Wb gelu(dw3_1(A)) + bb) * (1 + g) + b   (FiLM, g/b per batch element)
#   y = Wc gelu(dw3_2(M)) + bc                (1x1, HD -> CO)
# Two chained 3x3 convs need a 2-px halo. Each program owns an RH x RW region (powers of 2) whose interior
# (RH-4) x (RW-4) is valid output. Stage results go to a per-program fp32 scratch tile in global memory (stays in
# L1/L2), and the next stage re-reads it at shifted offsets (Triton has no shifted register-tile access).
# The kernel is persistent (grid = a few programs per SM) so the scratch is small. Stage values outside the image are
# zeroed, which is the dw convs' zero padding.
@triton.jit
def _gelu(h):
    return 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))


@triton.jit
def _dw3_scratch(S, c, rh, rw, RH: tl.constexpr, RW: tl.constexpr, HP: tl.constexpr, DW, DB):
    acc = tl.zeros([RH * RW, HP], dtype=tl.float32) + tl.load(DB + c)[None, :]
    for dy in tl.static_range(3):
        for dx in tl.static_range(3):
            sh = rh + (dy - 1)
            sw = rw + (dx - 1)
            m = (sh >= 0) & (sh < RH) & (sw >= 0) & (sw < RW)
            t = tl.load(S + (sh * RW + sw)[:, None] * HP + c[None, :], mask=m[:, None], other=0.0)
            acc += t * tl.load(DW + (dy * 3 + dx) * HP + c)[None, :]
    return acc


@triton.jit
def _convop_fused(X, Y, SCR, WA, BA, DW1, DB1, WB, BB, GB, DW2, DB2, WC, BC, Bn, H, W, NPROG,
                  CI: tl.constexpr, CIP: tl.constexpr, HP: tl.constexpr, CO: tl.constexpr, COP: tl.constexpr,
                  RH: tl.constexpr, RW: tl.constexpr, DOT_BF16: tl.constexpr, OUT_BF16: tl.constexpr):
    BM: tl.constexpr = RH * RW
    VH: tl.constexpr = RH - 4
    VW: tl.constexpr = RW - 4
    pid = tl.program_id(0)
    r = tl.arange(0, BM)
    rh = r // RW
    rw = r % RW
    ci = tl.arange(0, CIP)
    c = tl.arange(0, HP)
    co = tl.arange(0, COP)
    S1 = SCR + pid.to(tl.int64) * (2 * BM * HP)
    S2 = S1 + BM * HP
    ntw = tl.cdiv(W, VW)
    nper = tl.cdiv(H, VH) * ntw
    ntiles = nper * Bn
    for t in range(pid, ntiles, NPROG):
        bi = t // nper
        wa = tl.load(WA + ci[:, None] * HP + c[None, :])
        wb = tl.load(WB + c[:, None] * HP + c[None, :])
        wc = tl.load(WC + c[:, None] * COP + co[None, :])
        ba = tl.load(BA + c)
        bb = tl.load(BB + c)
        bc = tl.load(BC + co)
        tt = t % nper
        y0 = (tt // ntw) * VH - 2
        x0 = (tt % ntw) * VW - 2
        gy = y0 + rh
        gx = x0 + rw
        inimg = (gy >= 0) & (gy < H) & (gx >= 0) & (gx < W)
        base = bi.to(tl.int64) * H * W
        # stage 1: 1x1 + gelu on the whole region
        x = tl.load(X + (base + gy * W + gx)[:, None] * CI + ci[None, :], mask=inimg[:, None] & (ci < CI)[None, :],
                    other=0.0)
        if DOT_BF16:
            a = tl.dot(x.to(tl.bfloat16), wa)
        else:
            a = tl.dot(x.to(tl.float32), wa)
        a = tl.where(inimg[:, None], _gelu(a + ba[None, :]), 0.0)
        tl.debug_barrier()                                    # previous iteration's readers of S1/S2 are done
        tl.store(S1 + r[:, None] * HP + c[None, :], a)
        tl.debug_barrier()
        # stage 2: dw3 + gelu + 1x1 + FiLM (valid on the region minus 1 px)
        h = _gelu(_dw3_scratch(S1, c, rh, rw, RH, RW, HP, DW1, DB1))
        if DOT_BF16:
            mm = tl.dot(h.to(tl.bfloat16), wb)
        else:
            mm = tl.dot(h, wb)
        g = tl.load(GB + bi * 2 * HP + c)
        be = tl.load(GB + bi * 2 * HP + HP + c)
        mm = (mm + bb[None, :]) * (1.0 + g[None, :]) + be[None, :]
        mm = tl.where(inimg[:, None], mm, 0.0)
        tl.store(S2 + r[:, None] * HP + c[None, :], mm)
        tl.debug_barrier()
        # stage 3: dw3 + gelu + 1x1 (valid on the region minus 2 px)
        h = _gelu(_dw3_scratch(S2, c, rh, rw, RH, RW, HP, DW2, DB2))
        if DOT_BF16:
            o = tl.dot(h.to(tl.bfloat16), wc)
        else:
            o = tl.dot(h, wc)
        o = o + bc[None, :]
        if OUT_BF16:
            o = o.to(tl.bfloat16)
        keep = inimg & (rh >= 2) & (rh < RH - 2) & (rw >= 2) & (rw < RW - 2)
        tl.store(Y + (base + gy * W + gx)[:, None] * CO + co[None, :], o, mask=keep[:, None] & (co < CO)[None, :])


def _pad(t, shape, dtype=torch.float32):
    out = torch.zeros(shape, device=t.device, dtype=torch.float32)
    out[tuple(slice(0, s) for s in t.shape)] = t.float()
    return out.to(dtype).contiguous()


class FusedConvOperator:
    """Packed weights of one nika.ConvOperator. __call__(x [B, CI, H, W] channels_last, gb [B, 2, HD] fp32 (FiLM
    gamma/beta)) -> [B, CO, H, W] channels_last."""
    TILES = {torch.float32: (16, 16, 8, 2), torch.bfloat16: (16, 16, 8, 2)}   # (RH, RW, num_warps, programs/SM)
    NUM_STAGES = 1

    def __init__(self, op, dot="bf16", tiles=None):
        hd = op.operator_head
        tl_ = op.operator_tail
        CI, HD, CO = hd[0].weight.shape[1], hd[0].weight.shape[0], tl_[-1].weight.shape[0]
        self.CI, self.HD, self.CO = CI, HD, CO
        self.CIP = max(16, triton.next_power_of_2(CI))
        self.HP = max(16, triton.next_power_of_2(HD))
        self.COP = max(16, triton.next_power_of_2(CO))
        wdt = torch.bfloat16 if dot == "bf16" else torch.float32
        with torch.no_grad():
            self.wa = _pad(hd[0].weight.reshape(HD, CI).t(), (self.CIP, self.HP), wdt)
            self.ba = _pad(hd[0].bias, (self.HP,))
            self.dw1 = _pad(hd[2].weight.reshape(HD, 9).t(), (9, self.HP))
            self.db1 = _pad(hd[2].bias, (self.HP,))
            self.wb = _pad(hd[4].weight.reshape(HD, HD).t(), (self.HP, self.HP), wdt)
            self.bb = _pad(hd[4].bias, (self.HP,))
            self.dw2 = _pad(tl_[0].weight.reshape(HD, 9).t(), (9, self.HP))
            self.db2 = _pad(tl_[0].bias, (self.HP,))
            self.wc = _pad(tl_[2].weight.reshape(CO, HD).t(), (self.HP, self.COP), wdt)
            self.bc = _pad(tl_[2].bias, (self.COP,))
        self.dot = dot
        self.tiles = {**self.TILES, **(tiles or {})}
        dev = self.wa.device
        self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
        self.scr = {}

    def __call__(self, x, gb, out=None):
        B, CI, H, W = x.shape
        assert CI == self.CI and x.permute(0, 2, 3, 1).is_contiguous()
        rh, rw, nw, per = self.tiles[x.dtype]
        nprog = self.nsm * per
        key = (rh, rw, nprog)
        if key not in self.scr:
            self.scr[key] = torch.empty(nprog * 2 * rh * rw * self.HP, device=x.device, dtype=torch.float32)
        gbp = torch.zeros(B, 2, self.HP, device=x.device, dtype=torch.float32)
        gbp[:, :, :self.HD] = gb.float()
        y = torch.empty((B, self.CO, H, W), device=x.device, dtype=x.dtype,
                        memory_format=torch.channels_last) if out is None else out
        self.last = _convop_fused[(nprog,)](x, y, self.scr[key], self.wa, self.ba, self.dw1, self.db1, self.wb, self.bb, gbp,
                                self.dw2, self.db2, self.wc, self.bc, B, H, W, nprog,
                                CI=CI, CIP=self.CIP, HP=self.HP, CO=self.CO, COP=self.COP, RH=rh, RW=rw,
                                DOT_BF16=self.dot == "bf16", OUT_BF16=x.dtype == torch.bfloat16, num_warps=nw,
                                num_stages=self.NUM_STAGES)
        return y


# ---- depthwise KxK -> GELU -> 1x1 [-> FiLM]: the building block of SplitOperator ---------------------------------
@triton.jit
def _dwmlp(X, Y, DW, DB, WP, BP, GB, H, W, C: tl.constexpr, CP: tl.constexpr, CO: tl.constexpr, COP: tl.constexpr,
           K: tl.constexpr, TH: tl.constexpr, TW: tl.constexpr, FILM: tl.constexpr, DOT_BF16: tl.constexpr,
           OUT_BF16: tl.constexpr):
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
    co = tl.arange(0, COP)
    base = bi.to(tl.int64) * H * W
    acc = tl.zeros([BM, CP], dtype=tl.float32) + tl.load(DB + c)[None, :]
    for dy in tl.static_range(K):
        sy = yy + (dy - R)
        my = (sy >= 0) & (sy < H)
        for dx in tl.static_range(K):
            sx = xx + (dx - R)
            m = my & (sx >= 0) & (sx < W)
            t = tl.load(X + (base + sy * W + sx)[:, None] * C + c[None, :], mask=m[:, None] & cin[None, :],
                        other=0.0).to(tl.float32)
            acc += t * tl.load(DW + (dy * K + dx) * CP + c)[None, :]
    # row reduction anchors acc in a blocked layout (else the dot-operand layout propagates back into the 9 tap loads
    # and the kernel spills heavily); the 0 * sum term is not folded for floats
    acc = acc + 0.0 * tl.sum(acc, 1)[:, None]
    h = 0.5 * acc * (1.0 + tl.math.erf(acc * 0.7071067811865476))
    wp = tl.load(WP + c[:, None] * COP + co[None, :])
    if DOT_BF16:
        o = tl.dot(h.to(tl.bfloat16), wp)
    else:
        o = tl.dot(h, wp)
    o = o + tl.load(BP + co)[None, :]
    if FILM:
        g = tl.load(GB + bi * 2 * COP + co)
        be = tl.load(GB + bi * 2 * COP + COP + co)
        o = o * (1.0 + g[None, :]) + be[None, :]
    if OUT_BF16:
        o = o.to(tl.bfloat16)
    tl.store(Y + (base + yy * W + xx)[:, None] * CO + co[None, :], o, mask=pin[:, None] & (co < CO)[None, :])


class DwMlp:
    """dw (Conv2d, groups=C, KxK, same padding) -> GELU -> pw (Conv2d 1x1 C->CO) [-> x(1+g)+b]."""
    TILES = {torch.float32: (4, 16, 8), torch.bfloat16: (4, 16, 8)}   # (TH, TW, num_warps): no spills on sm_89

    def __init__(self, dw, pw, dot="bf16", tiles=None):
        C, K = dw.weight.shape[0], dw.weight.shape[-1]
        CO = pw.weight.shape[0]
        assert dw.groups == C and dw.padding == (K // 2, K // 2) and pw.weight.shape[1] == C
        self.C, self.CO, self.K = C, CO, K
        self.CP, self.COP = max(16, triton.next_power_of_2(C)), max(16, triton.next_power_of_2(CO))
        wdt = torch.bfloat16 if dot == "bf16" else torch.float32
        with torch.no_grad():
            self.dw = _pad(dw.weight.reshape(C, K * K).t(), (K * K, self.CP))
            self.db = _pad(dw.bias, (self.CP,))
            self.wp = _pad(pw.weight.reshape(CO, C).t(), (self.CP, self.COP), wdt)
            self.bp = _pad(pw.bias, (self.COP,))
        self.dot = dot
        self.tiles = {**self.TILES, **(tiles or {})}

    def __call__(self, x, gb, out=None):
        B, C, H, W = x.shape
        assert C == self.C and x.permute(0, 2, 3, 1).is_contiguous()
        film = gb.numel() > 0
        if film:
            gbp = torch.zeros(B, 2, self.COP, device=x.device, dtype=torch.float32)
            gbp[:, :, :self.CO] = gb.float()
        else:
            gbp = self.bp
        th, tw, nw = self.tiles[x.dtype]
        y = torch.empty((B, self.CO, H, W), device=x.device, dtype=x.dtype,
                        memory_format=torch.channels_last) if out is None else out
        self.last = _dwmlp[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
            x, y, self.dw, self.db, self.wp, self.bp, gbp, H, W, C=C, CP=self.CP, CO=self.CO, COP=self.COP, K=self.K,
            TH=th, TW=tw, FILM=film, DOT_BF16=self.dot == "bf16", OUT_BF16=x.dtype == torch.bfloat16, num_warps=nw)
        return y
