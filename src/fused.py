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


# ---- deployment: swap every nika.ConvNeXtBlock for the fused kernel as an opaque custom op ----------------------
_REG = {}


@torch.library.custom_op("nikafuse::convnext", mutates_args=(), tags=(torch.Tag.flexible_layout,))
def _convnext_op(x: torch.Tensor, handle: str) -> torch.Tensor:
    return _REG[handle](x.contiguous(memory_format=torch.channels_last))


@_convnext_op.register_fake
def _(x, handle):
    return torch.empty_like(x, memory_format=torch.channels_last)


class FusedBlock(torch.nn.Module):
    def __init__(self, blk, **kw):
        super().__init__()
        self.h = str(len(_REG))
        _REG[self.h] = FusedConvNeXt(blk, **kw)

    def forward(self, x):
        return _convnext_op(x, self.h)


def swap_fused_convnext(model, **kw):
    """Replace every nika.ConvNeXtBlock in model by FusedBlock(**kw). Returns the number swapped. Call
    the Conv2d weights channels_last as well so the eager strides (which inductor keeps at custom-op
    boundaries) are already NHWC and no layout copies are inserted."""
    from nika import ConvNeXtBlock
    n = 0
    for name, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, ConvNeXtBlock):
                setattr(mod, cn, FusedBlock(ch, **kw))
                n += 1
    return n
