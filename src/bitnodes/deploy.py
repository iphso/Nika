"""Deployment: replace trained nodes with their compiled kernels inside a NIKA model, so the rest of the decoder
is compiled around them (torch.compile sees each kernel as one opaque custom op).

  swap_compiled(model)           every BitSpatial -> CompiledNode(compile_spatial(node.export()))
  swap_triton_dw(model)          every 7x7 depthwise nn.Conv2d -> the specialised Triton dw kernel (conventional op,
                                 same kernel structure: the fair systems control)
Both keep the module's input/output dtype contract (bf16 in the refiner under autocast, fp32 in the decoder).
"""
import torch
import torch.nn as nn

from .codegen import compile_spatial, compile_dwconv
from .nodes import BitSpatial

_REG = {}


@torch.library.custom_op("bitnodes::run", mutates_args=())
def _run(x: torch.Tensor, handle: int, out_dtype: int) -> torch.Tensor:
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
            h = len(_REG)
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


def swap_compiled(model, block=512):
    def make(node):
        prog = node.export()
        return CompiledNode(lambda dt: compile_spatial(prog, out_dtype=dt, block=block), node.C)
    return _swap(model, lambda m: isinstance(m, BitSpatial), make)


def swap_triton_dw(model, ks=7, block=512):
    def pred(m):
        return isinstance(m, nn.Conv2d) and m.groups == m.in_channels and m.groups > 1 and m.kernel_size == (ks, ks)

    def make(conv):
        w, b = conv.weight.detach(), conv.bias.detach()
        return CompiledNode(lambda dt: compile_dwconv(w, b, out_dtype=dt, block=block), conv.out_channels)
    return _swap(model, pred, make)
