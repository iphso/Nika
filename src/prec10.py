"""§10 where does NIKA's bf16 loss come from, and would 8-bit dots survive? (trained c0, eager, frame subset)

  python prec10.py <run_dir> <frame_dir> [--every 5] [--json out.json]
Variants (outer context = the trained precision: fp32/tf32 decoder, bf16 refiner):
  ref         as trained
  bf16_all    whole block under bf16 autocast (the §4 deploy_bf16)
  bf16_<site> only that site computes under bf16 autocast (its outputs cast back to fp32):
              heads (real/complex Tucker, grid, spectral), gn (GroupNorm), ops (ConvOperators), dec (BasicUpres)
  bf16_io_<site>  site computes in fp32 but its OUTPUT is rounded to bf16 (= bf16 storage between kernels)
  fp8_dots / int8_dots   every matmul in the decoder path (ConvNeXt MLPs, 1x1 convs of operators / upres /
              refiner) with fake-quantised operands: activations per pixel (dynamic amax), weights per output channel;
              e4m3 (amax -> 448) or int8 symmetric (amax -> 127). Everything else as trained.
  fp8_dots_<part>  the same restricted to dec / ref / ops
PSNR on the subset (every k-th frame), pixel range as fit.evaluate; delta vs ref is what matters.
"""
import argparse
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

import common  # noqa: F401
from bench04 import load_run, video
from prof01 import fp32_complex

HEADS = ("real_tucker", "grid_features", "complex_tucker", "realprod", "spec_tucker", "spec_grid")


def _scoped(mod, bf16_compute=True, round_out=False):
    orig = mod.forward

    def fwd(*a, **k):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_compute):
            o = orig(*a, **k)
        if isinstance(o, torch.Tensor):
            o = o.to(torch.bfloat16).float() if round_out else o.float()
        return o
    mod.forward = fwd


def _fp32(mod):
    orig = mod.forward

    def fwd(x):
        with torch.autocast("cuda", enabled=False):
            return orig(x.float())
    mod.forward = fwd


def op_in(block):
    return [o.operator_head[0] for o in list(block.forward_operators) + list(block.backward_operators)]


def sites(block, name):
    if name == "heads":
        return [getattr(block, h) for h in HEADS if hasattr(block, h)]
    if name == "gn":
        return [block.groupnorm]
    if name == "ops":
        return list(block.forward_operators) + list(block.backward_operators)
    if name == "opconv":       # the conv stacks only (time encoding / modulator stay fp32)
        return [s for o in list(block.forward_operators) + list(block.backward_operators)
                for s in (o.operator_head, o.operator_tail)]
    if name in ("op_in", "op_dw", "op_pw", "op_out"):   # single layer kinds of the conv stack
        ix = {"op_in": [("operator_head", 0)], "op_dw": [("operator_head", 2), ("operator_tail", 0)],
              "op_pw": [("operator_head", 4)], "op_out": [("operator_tail", 2)]}[name]
        return [getattr(o, sq)[i] for o in list(block.forward_operators) + list(block.backward_operators)
                for sq, i in ix]
    if name == "optime":       # only the time encoding + modulator
        return [s for o in list(block.forward_operators) + list(block.backward_operators)
                for s in (o.encoding, o.t_modulator)]
    if name == "dec":
        return [block.upres.upres]
    raise ValueError(name)


def fq(x, dim, kind):
    """fake-quantise x with one scale per slice along every dim except `dim` (amax over `dim`)."""
    amax = x.detach().abs().amax(dim=dim, keepdim=True).clamp_min(1e-12)
    if kind == "fp8":
        s = amax / 448.0
        return (x / s).to(torch.float8_e4m3fn).float() * s
    s = amax / 127.0
    return torch.clamp(torch.round(x / s), -127, 127) * s


class QLinear(nn.Module):
    def __getattr__(self, k):                            # weight / bias / shape attrs of the wrapped module
        try:
            return super().__getattr__(k)
        except AttributeError:
            return getattr(super().__getattr__("lin"), k)

    def __init__(self, lin, kind):
        super().__init__()
        self.lin, self.kind = lin, kind
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):                                  # x [..., Cin] (ConvNeXt is channels-last inside)
        xf = x.float()
        w = fq(self.lin.weight.float(), 1, self.kind)
        y = F.linear(fq(xf, -1, self.kind), w, self.lin.bias.float())
        return y.to(x.dtype)


class QConv1(nn.Module):
    def __getattr__(self, k):                            # weight / bias / shape attrs of the wrapped module
        try:
            return super().__getattr__(k)
        except AttributeError:
            return getattr(super().__getattr__("conv"), k)

    def __init__(self, conv, kind):
        super().__init__()
        self.conv, self.kind = conv, kind
        self.in_channels, self.out_channels = conv.in_channels, conv.out_channels

    def forward(self, x):                                  # x [B, Cin, H, W]
        xf = x.float()
        w = fq(self.conv.weight.float(), (1, 2, 3), self.kind)
        y = F.conv2d(fq(xf, 1, self.kind), w, self.conv.bias.float())
        return y.to(x.dtype)


def quantise_dots(root, kind, keep=()):
    n = 0
    for mod in list(root.modules()):
        for cn, ch in list(mod.named_children()):
            if id(ch) in keep:
                continue
            if type(ch) is nn.Linear:
                setattr(mod, cn, QLinear(ch, kind)); n += 1
            elif type(ch) is nn.Conv2d and ch.kernel_size == (1, 1) and ch.groups == 1:
                setattr(mod, cn, QConv1(ch, kind)); n += 1
    return n


def dot_roots(block, part):
    up = block.upres
    r = []
    if part in ("all", "dec"):
        r.append(up.upres)
    if part in ("all", "ref"):
        r.append(up.ref)
    if part in ("all", "ops"):
        r += list(block.forward_operators) + list(block.backward_operators)
    return r


@torch.no_grad()
def score(m, vz_cpu, idx, mean, std, px, outer_bf16=False):
    dev = mean.device
    from fit import make_decoder
    dec = make_decoder(m)
    sse, n = 0.0, 0
    for a in range(0, len(idx), 8):
        ii = idx[a:a + 8]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=outer_bf16):
            p = dec(torch.tensor(ii, device=dev)).float()
        g = vz_cpu[ii].to(dev)
        e = (p - g) * std[None, :, None, None]
        sse += (e.double() ** 2).sum().item()
        n += e.numel()
    mse = sse / n
    rng = px[1].item()
    import math
    return 10 * math.log10(rng * rng / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("frames")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--variants", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from well_data import load_trajectory
    vid, _, _ = load_trajectory(a.frames, 0)
    v = torch.from_numpy(vid)
    mean, std = v.mean(dim=(0, 2, 3)), v.std(dim=(0, 2, 3)).clamp_min(1e-12)
    px = (v.min(), (v.max() - v.min()).clamp_min(1e-12))
    vz = (v - mean[None, :, None, None]) / std[None, :, None, None]
    del v, vid
    mean, std = mean.to(dev), std.to(dev)
    idx = list(range(0, vz.shape[0], a.every))
    V = ["ref", "bf16_all"] + [f"bf16_{s}" for s in ("heads", "gn", "ops", "dec")] + \
        ["bf16_opconv", "bf16_optime"] + \
        ["fp8_dots", "int8_dots", "fp8_dots_dec", "fp8_dots_ref", "fp8_dots_ops", "int8_dots_dec", "int8_dots_ops"]
    if a.variants:
        V = a.variants.split(",")
    res = {}
    for var in V:
        m, _ = load_run(a.run, dev)
        fp32_complex(m)
        outer = False
        if var == "bf16_all":
            outer = True
        elif var == "bf16_all_opin32":     # everything bf16 except the operators' input 1x1
            outer = True
            for b in m.models:
                for s in op_in(b):
                    _fp32(s)
        elif var.startswith("bf16_io_"):
            for b in m.models:
                for s in sites(b, var[8:]):
                    _scoped(s, bf16_compute=False, round_out=True)
        elif var.startswith("bf16_"):
            for b in m.models:
                for s in sites(b, var[5:]):
                    _scoped(s, bf16_compute=True)
        elif "_dots" in var:
            kind, _, part = var.partition("_dots")
            part = part[1:] or "all"
            xin = part.endswith("_xin")          # keep the operators' input 1x1 unquantised
            part = part[:-4] if xin else part
            for b in m.models:
                keep = {id(s) for s in op_in(b)} if xin else set()
                for r in dot_roots(b, part):
                    quantise_dots(r, kind, keep)
        res[var] = score(m, vz, idx, mean, std, px, outer_bf16=outer)
        print(json.dumps({"variant": var, "psnr": round(res[var], 4), "d_ref": round(res[var] - res["ref"], 4)
                          if "ref" in res else None}), flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
