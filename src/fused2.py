"""§9 fusion of the whole upsampler + refiner (nika BasicUpres + refine.RefinedUpres, where="out") in 2 kernels.

Stock (per segment, per frame, at latent res h x w, k = 4):
    z = project_out(convnext_C(project_in(u)))            [B, 3k^2, h, w]
    y = PS_k(z) ; src = PU_k(y) ; r = R(src) ; out = y + PS_k(r)        R = out . blocks . inp  (bf16 autocast)
Exact rewrite: PU_k(PS_k(z)) = z and PS_k(z) + PS_k(r) = PS_k(z + r), so
    out = PS_k(z + R(z))
and no full-resolution tensor exists until the final store. Kernels (NHWC, one TH x TW pixel tile per program):
    dec   convnext_C(x) -> z = Wpo . + bpo  (store z, io dtype)  -> a = Win . bf16(z) + bin  (store a, bf16)
    [mid  plain fused ConvNeXt on a (fused.FusedConvNeXt), for refiners with > 1 block]
    fin   convnext_Cr(a) -> r = Wout . + bout ; out = z + r, stored straight into the pixel-shuffled fp32 frame
project_in (a 1x1 on the operator outputs) stays with inductor: folding it into `dec` would recompute it for every
one of the 49 dw taps.
"""
import torch
import triton
import triton.language as tl

from fused import FusedConvNeXt, FusedBlock, _REG, _LIB, _cl, _pad


@triton.jit
def _cnx_body(X, DW, DB, LNW, LNB, W1, B1, W2, B2, H, W, eps, base, yy, xx, c, cin,
              C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, K: tl.constexpr,
              BM: tl.constexpr, DOT_BF16: tl.constexpr):
    R: tl.constexpr = K // 2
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
    mean = tl.sum(acc, 1) / C
    d = tl.where(cin[None, :], acc - mean[:, None], 0.0)
    var = tl.sum(d * d, 1) / C
    xn = d * tl.rsqrt(var + eps)[:, None] * tl.load(LNW + c)[None, :] + tl.load(LNB + c)[None, :]
    if DOT_BF16:
        xd = xn.to(tl.bfloat16)
    else:
        xd = xn
    out = tl.zeros([BM, CP], dtype=tl.float32)
    hc = tl.arange(0, HC)
    for j in tl.static_range(HID // HC):
        w1 = tl.load(W1 + c[:, None] * HID + (j * HC + hc)[None, :])
        h = tl.dot(xd, w1) + tl.load(B1 + j * HC + hc)[None, :]
        h = 0.5 * h * (1.0 + tl.math.erf(h * 0.7071067811865476))
        w2 = tl.load(W2 + (j * HC + hc)[:, None] * CP + c[None, :])
        if DOT_BF16:
            out += tl.dot(h.to(tl.bfloat16), w2)
        else:
            out += tl.dot(h, w2)
    return out + tl.load(B2 + c)[None, :] + xc


@triton.jit
def _cnx_dec(X, Z, A, DW, DB, LNW, LNB, W1, B1, W2, B2, WP1, BP1, WP2, BP2, H, W, eps,
             C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, K: tl.constexpr,
             C1: tl.constexpr, C1P: tl.constexpr, C2: tl.constexpr, C2P: tl.constexpr,
             TH: tl.constexpr, TW: tl.constexpr, DOT_BF16: tl.constexpr, P1_BF16: tl.constexpr,
             Z_BF16: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    bi = tl.program_id(1)
    ntw = tl.cdiv(W, TW)
    r = tl.arange(0, BM)
    yy = (pid // ntw) * TH + r // TW
    xx = (pid % ntw) * TW + r % TW
    pin = (yy < H) & (xx < W)
    c = tl.arange(0, CP)
    cin = c < C
    pix = bi.to(tl.int64) * H * W + yy * W + xx
    y = _cnx_body(X, DW, DB, LNW, LNB, W1, B1, W2, B2, H, W, eps, bi.to(tl.int64) * H * W * C, yy, xx, c, cin,
                  C, CP, HID, HC, K, BM, DOT_BF16)
    c1 = tl.arange(0, C1P)
    wp1 = tl.load(WP1 + c[:, None] * C1P + c1[None, :])
    if P1_BF16:
        z = tl.dot(y.to(tl.bfloat16), wp1)
    else:
        z = tl.dot(y, wp1)
    z = z + tl.load(BP1 + c1)[None, :]
    if Z_BF16:
        z = z.to(tl.bfloat16)
    tl.store(Z + pix[:, None] * C1 + c1[None, :], z, mask=pin[:, None] & (c1 < C1)[None, :])
    c2 = tl.arange(0, C2P)
    a = tl.dot(z.to(tl.bfloat16), tl.load(WP2 + c1[:, None] * C2P + c2[None, :])) + tl.load(BP2 + c2)[None, :]
    tl.store(A + pix[:, None] * C2 + c2[None, :], a.to(tl.bfloat16), mask=pin[:, None] & (c2 < C2)[None, :])


@triton.jit
def _cnx_fin(X, Z, O, DW, DB, LNW, LNB, W1, B1, W2, B2, WP1, BP1, H, W, eps,
             C: tl.constexpr, CP: tl.constexpr, HID: tl.constexpr, HC: tl.constexpr, K: tl.constexpr,
             C1: tl.constexpr, C1P: tl.constexpr, KS: tl.constexpr,
             TH: tl.constexpr, TW: tl.constexpr, DOT_BF16: tl.constexpr):
    BM: tl.constexpr = TH * TW
    pid = tl.program_id(0)
    bi = tl.program_id(1)
    ntw = tl.cdiv(W, TW)
    r = tl.arange(0, BM)
    yy = (pid // ntw) * TH + r // TW
    xx = (pid % ntw) * TW + r % TW
    pin = (yy < H) & (xx < W)
    c = tl.arange(0, CP)
    cin = c < C
    y = _cnx_body(X, DW, DB, LNW, LNB, W1, B1, W2, B2, H, W, eps, bi.to(tl.int64) * H * W * C, yy, xx, c, cin,
                  C, CP, HID, HC, K, BM, DOT_BF16)
    c1 = tl.arange(0, C1P)
    m1 = pin[:, None] & (c1 < C1)[None, :]
    wp1 = tl.load(WP1 + c[:, None] * C1P + c1[None, :])
    if DOT_BF16:
        o = tl.dot(y.to(tl.bfloat16), wp1)
    else:
        o = tl.dot(y, wp1)
    pix = bi.to(tl.int64) * H * W + yy * W + xx
    o = o + tl.load(BP1 + c1)[None, :] + tl.load(Z + pix[:, None] * C1 + c1[None, :], mask=m1, other=0.0).to(
        tl.float32)
    # pixel shuffle: channel q = cc * KS^2 + i * KS + j -> out[b, cc, yy * KS + i, xx * KS + j]
    KK: tl.constexpr = KS * KS
    cc = c1 // KK
    i = (c1 % KK) // KS
    j = c1 % KS
    CO: tl.constexpr = C1 // KK
    oy = yy[:, None] * KS + i[None, :]
    ox = xx[:, None] * KS + j[None, :]
    addr = ((bi.to(tl.int64) * CO + cc[None, :]) * (H * KS) + oy) * (W * KS) + ox
    tl.store(O + addr, o, mask=m1)


def _pack_cnx(blk, dot):
    """Reuse FusedConvNeXt's packing (dw/LN/MLP weights)."""
    return FusedConvNeXt(blk, dot=dot)


class FusedUpresK:
    """Kernel launcher for one RefinedUpres(where='out', single-frame refiner)."""
    # (TH, TW, num_warps, num_stages); §9 sweep on sm_89: the §6 ConvNeXt tiles spill 500+ regs here (epilogue)
    TILES = {"dec": {torch.float32: (4, 16, 4, 1), torch.bfloat16: (4, 8, 4, 1)},
             "fin": {torch.bfloat16: (4, 8, 4, 1)}}

    def __init__(self, ru, dot="bf16", p1="tf32", tiles=None):
        up, ref = ru.upres, ru.ref
        assert ru.where == "out" and ru.bf16 and not ru.temporal and ru._cref_fn is None and ru._sym_fn is None
        assert ru._edge_fn is None
        self.k = ru.k
        self.dec = _pack_cnx(up.convnext, dot)
        self.mid = [_pack_cnx(b, "bf16") for b in list(ref.blocks)[:-1]]
        self.fin = _pack_cnx(ref.blocks[-1], "bf16")
        po, ri, ro = up.project_out, ref.inp, ref.out
        self.C1, self.C2 = po.weight.shape[0], ri.weight.shape[0]
        assert ro.weight.shape[0] == self.C1 and self.C1 % (self.k ** 2) == 0
        self.C1P, self.C2P = max(16, triton.next_power_of_2(self.C1)), max(16, triton.next_power_of_2(self.C2))
        C, Cr = self.dec.C, self.fin.C
        with torch.no_grad():
            self.wpo = _pad(po.weight.reshape(self.C1, C).t(), (self.dec.CP, self.C1P),
                            torch.bfloat16 if p1 == "bf16" else torch.float32)
            self.bpo = _pad(po.bias, (self.C1P,))
            self.win = _pad(ri.weight.reshape(self.C2, self.C1).t(), (self.C1P, self.C2P), torch.bfloat16)
            self.bin = _pad(ri.bias, (self.C2P,))
            self.wout = _pad(ro.weight.reshape(self.C1, Cr).t(), (self.fin.CP, self.C1P), torch.bfloat16)
            self.bout = _pad(ro.bias, (self.C1P,))
        self.p1 = p1
        base = {k: dict(v) for k, v in self.TILES.items()}
        if self.dec.CP >= 128:      # §9 sweep, width 96 (CP 128): smaller tiles or it spills
            base["dec"] = {torch.float32: (1, 32, 8, 1), torch.bfloat16: (2, 16, 8, 1)}
        self.tiles = {k: {**v, **((tiles or {}).get(k, {}))} for k, v in base.items()}

    def dec_call(self, x):
        B, C, H, W = x.shape
        d = self.dec
        z = torch.empty((B, self.C1, H, W), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
        a = torch.empty((B, self.C2, H, W), device=x.device, dtype=torch.bfloat16, memory_format=torch.channels_last)
        th, tw, nw, ns = self.tiles["dec"][x.dtype]
        _cnx_dec[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
            x, z, a, d.dw, d.db, d.lnw, d.lnb, d.w1, d.b1, d.w2, d.b2, self.wpo, self.bpo, self.win, self.bin, H, W,
            d.eps, C=C, CP=d.CP, HID=d.HID, HC=d.hc, K=d.K, C1=self.C1, C1P=self.C1P, C2=self.C2, C2P=self.C2P,
            TH=th, TW=tw, DOT_BF16=d.dot == "bf16", P1_BF16=self.p1 == "bf16", Z_BF16=x.dtype == torch.bfloat16,
            num_warps=nw, num_stages=ns)
        return z, a

    def fin_call(self, a, z):
        B, C, H, W = a.shape
        f, k = self.fin, self.k
        o = torch.empty((B, self.C1 // (k * k), H * k, W * k), device=a.device, dtype=torch.float32)
        th, tw, nw, ns = self.tiles["fin"][a.dtype]
        _cnx_fin[(triton.cdiv(H, th) * triton.cdiv(W, tw), B)](
            a, z, o, f.dw, f.db, f.lnw, f.lnb, f.w1, f.b1, f.w2, f.b2, self.wout, self.bout, H, W, f.eps,
            C=C, CP=f.CP, HID=f.HID, HC=f.hc, K=f.K, C1=self.C1, C1P=self.C1P, KS=k, TH=th, TW=tw, DOT_BF16=True,
            num_warps=nw, num_stages=ns)
        return o


_LIB.define("upres_dec(Tensor x, str handle) -> (Tensor, Tensor)", tags=(torch.Tag.flexible_layout,))
_LIB.define("upres_fin(Tensor a, Tensor z, str handle) -> Tensor", tags=(torch.Tag.flexible_layout,))


@torch.library.impl(_LIB, "upres_dec", "CUDA")
def _upres_dec_impl(x, handle):
    return _REG[handle].dec_call(_cl(x))


@torch.library.register_fake("nikafuse::upres_dec")
def _(x, handle):
    f = _REG[handle]
    B, _, H, W = x.shape
    return (torch.empty((B, f.C1, H, W), device=x.device, dtype=x.dtype, memory_format=torch.channels_last),
            torch.empty((B, f.C2, H, W), device=x.device, dtype=torch.bfloat16, memory_format=torch.channels_last))


@torch.library.impl(_LIB, "upres_fin", "CUDA")
def _upres_fin_impl(a, z, handle):
    return _REG[handle].fin_call(_cl(a), _cl(z))


@torch.library.register_fake("nikafuse::upres_fin")
def _(a, z, handle):
    f = _REG[handle]
    B, _, H, W = a.shape
    k = f.k
    return torch.empty((B, f.C1 // (k * k), H * k, W * k), device=a.device, dtype=torch.float32)


class FusedUpres(torch.nn.Module):
    """Drop-in for refine.RefinedUpres (where='out'): project_in (inductor) -> upres_dec -> [mid blocks] -> upres_fin."""

    def __init__(self, ru, **kw):
        super().__init__()
        self.project_in = ru.upres.project_in
        self.h = f"u{len(_REG)}"
        _REG[self.h] = f = FusedUpresK(ru, **kw)
        self.mid = torch.nn.ModuleList([FusedBlock(b, dot="bf16") for b in list(ru.ref.blocks)[:-1]])
        self.k = f.k

    def forward(self, u):
        z, a = torch.ops.nikafuse.upres_dec(_cl(self.project_in(u)), self.h)
        for m in self.mid:
            a = m(a)
        return torch.ops.nikafuse.upres_fin(a, z, self.h)


def swap_fused_upres(model, **kw):
    from refine import RefinedUpres
    n = 0
    for _, mod in list(model.named_modules()):
        for cn, ch in list(mod.named_children()):
            if type(ch) is RefinedUpres:
                setattr(mod, cn, FusedUpres(ch, **kw))
                n += 1
    return n


# ---- §10 mixed-precision deploy: bf16 everywhere except the operators' input 1x1 (fp32) --------------------------
from fused import SplitOperator  # noqa: E402


class SplitOperatorM(SplitOperator):
    """SplitOperator whose input 1x1 (18 -> 48 over the concatenated latents at t and t+-1) stays fp32 under an outer
    bf16 autocast: in bf16 it alone costs 0.76 (ready) / 1.82 dB (jockey) (prec10.py). Its GELU output is stored in
    the outer compute dtype (bf16 storage there is free)."""

    def forward(self, x, t):
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        with torch.autocast("cuda", enabled=False):
            a = torch.nn.functional.gelu(self.inp(x.float()))
        a = _cl(a.to(dt))
        gb = self.t_modulator(self.encoding(t)).float().view(x.shape[0], 2, -1)
        m = torch.ops.nikafuse.dwmlp(a, gb, self.h1)
        return torch.ops.nikafuse.dwmlp(m, gb[:, :0], self.h2)


def swap_deploy(model, dot="bf16", mixed=True):
    """Fused upres+refiner (2 kernels/segment) + fused operators. mixed: operators' input 1x1 kept fp32."""
    from nika import ConvOperator
    from fused import _swap
    n1 = swap_fused_upres(model, dot=dot)
    n2 = _swap(model, ConvOperator, SplitOperatorM if mixed else SplitOperator, dot=dot)
    for cm in model.modules():
        if isinstance(cm, torch.nn.Conv2d):
            cm.weight.data = cm.weight.data.contiguous(memory_format=torch.channels_last)
    return n1, n2
