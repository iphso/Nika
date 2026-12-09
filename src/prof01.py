"""§1 Cost anatomy of R0 decode (no training): where does 1080p decode time go, under which execution mode?

  python prof01.py [--out f.json] [--quick]

A. Whole decode, one segment block, frames at batch 1 and 8, modes:
   cr     camera-ready protocol: eager fp32 (TF32 on), refiner bf16 + compiled as trained (nb_hook._decode_fps style)
   bf16   eager, everything under bf16 autocast
   cbf16  torch.compile(block) default mode, bf16 autocast (refiner's own compile off; the whole block compiled)
   cgraph torch.compile(block, mode="max-autotune") + CUDA graphs ("reduce-overhead" behaviour), bf16
B. Component isolation (compiled, bf16), same block, same shapes: heads (3 times/frame), groupnorm+operators,
   decoder (BasicUpres) and its parts, refiner and its parts. Reported ms/frame and the bf16 bytes each part must
   move if nothing were fused (inputs + outputs + materialised intermediates) -> effective GB/s.
C. Eager bf16 torch.profiler kernel table at batch 8 (top 25 by CUDA time).
Weights are random (timing does not depend on values; the refiner's zero-init output conv is re-randomised).
"""
import argparse
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import build_r0, cuda_time


def randomise(m):
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1 and float(p.abs().max()) == 0.0:
                p.normal_(0, 0.02)


def fp32_complex(m):
    """The spectral head builds complex tensors (no bf16 complex): run it in fp32 under any autocast."""
    for b in m.models:
        ct = b.complex_tucker
        f = ct.forward

        def fwd(*a, _f=f, **k):
            with torch.autocast("cuda", enabled=False):
                return _f(*[x.float() if torch.is_tensor(x) else x for x in a], **k)
        ct.forward = fwd
    return m


def block_and_parts(dev, refine_compile):
    m = build_r0(dev, refine={"compile": refine_compile})
    m.eval()
    randomise(m)
    fp32_complex(m)
    b = m.models[0]
    return m, b


def times_for(B, dev):
    return torch.linspace(0.1, 0.9, B, device=dev)


def part_a(dev, quick):
    out = {}
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for mode in ("cr", "bf16", "cbf16", "cgraph"):
        m, b = block_and_parts(dev, refine_compile=(mode == "cr"))
        if mode in ("cr",):
            fn = b
            ac = False
        elif mode == "bf16":
            fn, ac = b, True
        elif mode == "cbf16":
            fn, ac = torch.compile(b), True
        else:
            fn, ac = torch.compile(b, mode="max-autotune"), True
        for B in (1, 8):
            t = times_for(B, dev)

            def run():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
                    return fn(t)
            try:
                ms = cuda_time(run, iters=10 if quick else 30, warmup=3 if quick else 8)
                out[f"{mode}_bs{B}_ms_per_frame"] = ms / B
            except Exception as e:  # noqa: BLE001
                out[f"{mode}_bs{B}_err"] = repr(e)[:300]
            print(mode, B, out.get(f"{mode}_bs{B}_ms_per_frame"), flush=True)
        del m, b, fn
        torch.cuda.empty_cache()
        torch._dynamo.reset()
    return out


class Heads(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def forward(self, t):
        b, S = self.b, self.b.operator_steps
        tt = (t.unsqueeze(1) + b._operator_offsets).clamp(0, 1).reshape(-1)
        return torch.cat([b.real_tucker(tt), b.grid_features(tt), b.complex_tucker(tt)], 1)


class Ops(nn.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def forward(self, base, t):  # base [B*(2S+1), 12, h, w]
        b, S = self.b, self.b.operator_steps
        B = t.shape[0]
        g = b.groupnorm(base).view(B, 2 * S + 1, *base.shape[1:])
        cur = g[:, S]
        res = torch.zeros_like(cur)
        for i in range(S):
            res = res + b.forward_operators[i](torch.cat([g[:, S - 1 - i], cur], 1), t)
            res = res + b.backward_operators[i](torch.cat([cur, g[:, S + 1 + i]], 1), t)
        return cur + res


def part_b(dev, quick):
    torch.backends.cuda.matmul.allow_tf32 = True
    m, b = block_and_parts(dev, refine_compile=False)
    up = b.upres.upres          # BasicUpres
    R = b.upres.ref             # Refiner (shared)
    h, w = b.H, b.W
    k = b.upres.k
    C12 = b.n_heads * b.C
    cn = up.convnext
    parts = {}

    def add(name, mod, make_inputs, bytes_fn):
        parts[name] = (mod, make_inputs, bytes_fn)

    bf = 2  # bf16 bytes
    S = b.operator_steps
    add("heads", Heads(b), lambda B: (times_for(B, dev),), lambda B: B * (2 * S + 1) * C12 * h * w * bf)
    add("gn_ops", Ops(b), lambda B: (torch.randn(B * (2 * S + 1), C12, h, w, device=dev), times_for(B, dev)),
        lambda B: B * (2 * S + 1) * C12 * h * w * bf + B * C12 * h * w * bf)
    add("dec_total", up, lambda B: (torch.randn(B, C12, h, w, device=dev),),
        lambda B: B * h * w * bf * (C12 + 48 * 2 + 48 * 2 + 192 * 2 + 48 * 2 + 48))
    add("dec_proj_in", up.project_in, lambda B: (torch.randn(B, C12, h, w, device=dev),),
        lambda B: B * h * w * bf * (C12 + 48))
    add("dec_dw7", cn.dw_conv, lambda B: (torch.randn(B, 48, h, w, device=dev),), lambda B: B * h * w * bf * 96)

    class MLP(nn.Module):
        def __init__(s, c):
            super().__init__()
            s.c = c

        def forward(s, x):
            y = x.permute(0, 2, 3, 1)
            y = s.c.pw_conv2(s.c.act(s.c.pw_conv1(s.c.norm(y))))
            return y.permute(0, 3, 1, 2)
    add("dec_ln_mlp", MLP(cn), lambda B: (torch.randn(B, 48, h, w, device=dev),),
        lambda B: B * h * w * bf * (48 + 48 + 192 * 2 + 48))

    class ProjPS(nn.Module):
        def __init__(s, u):
            super().__init__()
            s.u = u

        def forward(s, x):
            return s.u.pixel_shuffle(s.u.project_out(x))
    add("dec_proj_out_ps", ProjPS(up), lambda B: (torch.randn(B, 48, h, w, device=dev),),
        lambda B: B * h * w * bf * (48 + 48))

    class Ref(nn.Module):
        def __init__(s, R, k):
            super().__init__()
            s.R, s.k = R, k

        def forward(s, y):
            return y + F.pixel_shuffle(s.R(F.pixel_unshuffle(y, s.k)), s.k)
    add("ref_total", Ref(R, k), lambda B: (torch.randn(B, 3, h * k, w * k, device=dev),),
        lambda B: B * h * w * bf * (48 + 64 * 2 + 64 * 2 + 256 * 2 + 64 * 2 + 48 * 2))
    rc = R.blocks[0]
    add("ref_dw7", rc.dw_conv, lambda B: (torch.randn(B, 64, h, w, device=dev),), lambda B: B * h * w * bf * 128)
    add("ref_ln_mlp", MLP(rc), lambda B: (torch.randn(B, 64, h, w, device=dev),),
        lambda B: B * h * w * bf * (64 + 64 + 256 * 2 + 64))
    act = nn.GELU()
    add("gelu192", act, lambda B: (torch.randn(B, h, w, 192, device=dev),), lambda B: B * h * w * bf * 384)

    out = {}
    for name, (mod, mk, byt) in parts.items():
        cm = torch.compile(mod)
        for B in (1, 8):
            xs = mk(B)

            def run():
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    return cm(*xs)
            try:
                ms = cuda_time(run, iters=10 if quick else 30, warmup=3 if quick else 6)
                out[f"{name}_bs{B}"] = {"ms_per_frame": ms / B, "unfused_MB_per_frame": byt(1) / 1e6,
                                        "eff_GBps": byt(B) / (ms * 1e-3) / 1e9}
            except Exception as e:  # noqa: BLE001
                out[f"{name}_bs{B}"] = {"err": repr(e)[:300]}
            print(name, B, out[f"{name}_bs{B}"], flush=True)
        torch._dynamo.reset()
    return out


def part_c(dev):
    from torch.profiler import profile, ProfilerActivity
    m, b = block_and_parts(dev, refine_compile=False)
    t = times_for(8, dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            b(t)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                b(t)
            torch.cuda.synchronize()
    rows = []
    for e in prof.key_averages():
        if e.device_time_total > 0:
            rows.append((e.key[:90], e.device_time_total / 5 / 8 / 1e3, e.count // 5))
    rows.sort(key=lambda r: -r[1])
    tot = sum(r[1] for r in rows)
    print(f"eager bf16 bs8 kernel time {tot:.3f} ms/frame")
    for r in rows[:25]:
        print(f"  {r[1]:.4f} ms  x{r[2]:3d}  {r[0]}")
    return {"total_ms_per_frame": tot, "top": rows[:40]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="prof01.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--parts", default="abc")
    a = ap.parse_args()
    dev = torch.device("cuda")
    res = {"gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__}
    if "a" in a.parts:
        res["A"] = part_a(dev, a.quick)
    if "b" in a.parts:
        res["B"] = part_b(dev, a.quick)
    if "c" in a.parts:
        res["C"] = part_c(dev)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
