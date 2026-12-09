"""Deployment: replace trained nodes with their compiled kernels inside a NIKA model, so the rest of the decoder
is compiled around them (torch.compile sees each kernel as one opaque custom op).

  swap_compiled(model)           every BitSpatial -> CompiledNode(compile_spatial_generic(node.export()))
                                 (table-driven kernel; specialised=True uses the fully specialised source, slow to
                                 compile)
  swap_triton_dw(model)          every ks x ks depthwise nn.Conv2d -> the generic Triton dw kernel (conventional op,
                                 same kernel structure as the BitSpatial generic kernel: the fair systems control)
Both keep the module's input/output dtype contract (bf16 in the refiner under autocast, fp32 in the decoder).
"""
import torch
import torch.nn as nn
import triton
import triton.language as tl

from .codegen import compile_spatial, compile_spatial_generic
from .nodes import BitSpatial

_REG = {}


@torch.library.custom_op("bitnodes::run", mutates_args=())
def _run(x: torch.Tensor, handle: str, out_dtype: int) -> torch.Tensor:
    return _REG[handle](x.contiguous())


@_run.register_fake
def _(x, handle, out_dtype):
    dt = {0: torch.float32, 1: torch.bfloat16, 2: torch.float16}[out_dtype]
    return torch.empty(x.shape[0], _REG[handle].C_out, x.shape[2], x.shape[3], device=x.device, dtype=dt)


_DT = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


class CompiledNode(nn.Module):
    """Wraps compiled kernels for both possible input dtypes (output dtype = input dtype, like the module it
    replaces)."""

    def __init__(self, make, C_out):
        super().__init__()
        self.handles = {}
        for dt in (torch.float32, torch.bfloat16):
            fn = make(dt)
            fn.C_out = C_out
            h = str(len(_REG))     # str, not int: dynamo specialises strings (an int handle can become a SymInt)
            _REG[h] = fn
            self.handles[dt] = h
        self.source = make(torch.float32).source

    def forward(self, x):
        dt = x.dtype if x.dtype in self.handles else torch.float32
        return _run(x if x.dtype == dt else x.to(dt), self.handles[dt], _DT[dt])


def _swap(model, pred, make):
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if pred(child):
                setattr(mod, cname, make(child))
                n += 1
    return n


def swap_compiled(model, block=512, specialised=False):
    comp = compile_spatial if specialised else compile_spatial_generic

    def make(node):
        prog = node.export()
        dev = next(node.parameters()).device
        kw = {} if specialised else {"device": dev}
        return CompiledNode(lambda dt: comp(prog, out_dtype=dt, block=block, **kw), node.C)
    return _swap(model, lambda m: isinstance(m, BitSpatial), make)


@triton.jit
def _dw_generic(X, Y, Wt, Bs, H, W, C, KS: tl.constexpr, BLOCK: tl.constexpr, OUT_BF16: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    bi = tl.program_id(2)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    HW = H * W
    inb = offs < HW
    yy = offs // W
    xx = offs - yy * W
    xb = X + (bi * C + c).to(tl.int64) * HW
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    R: tl.constexpr = KS // 2
    for i in tl.static_range(KS):
        for j in tl.static_range(KS):
            m = inb & (yy + (i - R) >= 0) & (yy + (i - R) < H) & (xx + (j - R) >= 0) & (xx + (j - R) < W)
            t = tl.load(xb + offs + (i - R) * W + (j - R), mask=m, other=0.0).to(tl.float32)
            acc += t * tl.load(Wt + c * KS * KS + i * KS + j)
    acc += tl.load(Bs + c)
    yp = Y + (bi * C + c).to(tl.int64) * HW + offs
    if OUT_BF16:
        tl.store(yp, acc.to(tl.bfloat16), mask=inb)
    else:
        tl.store(yp, acc, mask=inb)


def compile_dw_generic(w, b, out_dtype=torch.bfloat16, block=512):
    C, _, ks, _ = w.shape
    wf = w.detach().float().reshape(-1).contiguous()
    bf = (b.detach().float() if b is not None else torch.zeros(C, device=w.device)).contiguous()

    def run(x):
        B, _, H, W = x.shape
        y = torch.empty((B, C, H, W), device=x.device, dtype=out_dtype)
        _dw_generic[(triton.cdiv(H * W, block), C, B)](x, y, wf, bf, H, W, C, KS=ks, BLOCK=block,
                                                       OUT_BF16=out_dtype == torch.bfloat16)
        return y
    run.source = f"dw_generic ks={ks}"
    return run


def is_dw(m, ks=None):
    k = m.kernel_size if isinstance(m, nn.Conv2d) else None
    return (k is not None and m.groups == m.in_channels == m.out_channels and m.groups > 1 and k[0] == k[1] > 1
            and m.stride == (1, 1) and m.padding == (k[0] // 2, k[0] // 2) and m.dilation == (1, 1)
            and m.padding_mode == "zeros" and (ks is None or k[0] == ks))


def swap_triton_dw(model, ks=None, block=512):
    def pred(m):
        return is_dw(m, ks)

    def make(conv):
        return CompiledNode(lambda dt: compile_dw_generic(conv.weight, conv.bias, out_dtype=dt, block=block),
                            conv.out_channels)
    return _swap(model, pred, make)


@triton.jit
def _st_generic(X, Y, TI, TW, Bs, H, W, C, N: tl.constexpr, BLOCK: tl.constexpr, OUT_BF16: tl.constexpr):
    """Learned sparse taps: y[c] = bias[c] + sum_n w[c, n] * x[c](p + d[c, n]) (zero padding), fp32 accumulate."""
    pid = tl.program_id(0)
    c = tl.program_id(1)
    bi = tl.program_id(2)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    HW = H * W
    inb = offs < HW
    yy = offs // W
    xx = offs - yy * W
    xb = X + (bi * C + c).to(tl.int64) * HW
    acc = tl.zeros([BLOCK], dtype=tl.float32) + tl.load(Bs + c)
    for n in tl.static_range(N):
        dy = tl.load(TI + (c * N + n) * 2)
        dx = tl.load(TI + (c * N + n) * 2 + 1)
        m = inb & (yy + dy >= 0) & (yy + dy < H) & (xx + dx >= 0) & (xx + dx < W)
        t = tl.load(xb + offs + dy * W + dx, mask=m, other=0.0).to(tl.float32)
        acc += t * tl.load(TW + c * N + n)
    yp = Y + (bi * C + c).to(tl.int64) * HW + offs
    if OUT_BF16:
        tl.store(yp, acc.to(tl.bfloat16), mask=inb)
    else:
        tl.store(yp, acc, mask=inb)


def is_sparse_tap(m):
    return type(m).__name__ == "SparseTap"


def compile_sparse_tap(mod, out_dtype=torch.bfloat16, block=512):
    C, N, ks = mod.C, mod.N, mod.ks
    idx = mod.tlog.detach().argmax(-1).view(C, N)
    ti = torch.stack([idx // ks - ks // 2, idx % ks - ks // 2], -1).to(torch.int32).contiguous()
    tw = mod.w.detach().float().contiguous()
    bs = mod.bias.detach().float().contiguous()

    def run(x):
        B, _, H, W = x.shape
        y = torch.empty((B, C, H, W), device=x.device, dtype=out_dtype)
        _st_generic[(triton.cdiv(H * W, block), C, B)](x, y, ti, tw, bs, H, W, C, N=N, BLOCK=block,
                                                       OUT_BF16=out_dtype == torch.bfloat16)
        return y
    run.source = f"sparse_tap N={N}"
    return run


def swap_sparse_tap(model, block=512):
    def make(mod):
        return CompiledNode(lambda dt: compile_sparse_tap(mod, out_dtype=dt, block=block), mod.C)
    return _swap(model, is_sparse_tap, make)
