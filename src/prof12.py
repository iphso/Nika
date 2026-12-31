"""§12 where does a training step go? (the PSNR / training-time frontier is set by train s/epoch)

Replays fit.py's step (16 random frames of 600 split by segment, eager forward_segment, logmse, backward,
SOAP step) with random targets, for the §8 param-matched arms. Then times each component in isolation,
forward and forward+backward, on the exact inputs it saw in the real step (captured by forward pre-hooks):
  heads (real_tucker, grid_features, complex_tucker), groupnorm, forward/backward operators, upres
  (incl. the shared refiner), and the optimizer step. Sum of parts vs the measured full step = coverage.

  python prof12.py [arm ...] [--fused]     (default c0 h96 r2 big; cluster: cluster/submit.sh cluster/job.sbatch prof12.py)
"""
import json
import math
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F

import common
from common import cuda_time

ARGS, sys.argv = sys.argv[1:], sys.argv[:1]     # explore08 parses argv at import
from explore08 import match, n_params, overrides
from soap import SOAP

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = "cuda"
T, H, W, C, FR = 600, 1080, 1920, 3, 16
BASIS = ("real_tucker", "complex_tucker", "grid_features", "realprod", "spec_tucker", "spec_grid")
PARTS = ("real_tucker", "grid_features", "complex_tucker", "groupnorm", "forward_operators.0",
         "backward_operators.0", "upres")


def build(arm):
    from fit import build_model
    o, _ = match(arm, n_params(overrides("c0")))
    m = build_model("xs2", H, W, T, C, dev, o)
    basis = [p for sm in m.models for nm in BASIS if hasattr(sm, nm) for p in getattr(sm, nm).parameters()]
    bid = set(map(id, basis))
    rest = [p for p in m.parameters() if id(p) not in bid]
    opt = SOAP([{"params": basis, "lr": 1e-3}, {"params": rest, "lr": 1e-3}], lr=1e-3)
    return m, opt


def step_fn(m, opt, gen):
    ranges = m.segment_ranges
    starts = torch.tensor([s for s, _ in ranges], device=dev)
    tgt = torch.randn(FR, C, H, W, device=dev)

    def step(do_opt=True):
        idx = torch.randperm(T, device=dev, generator=gen)[:FR]
        seg = torch.searchsorted(starts, idx, right=True) - 1
        opt.zero_grad(set_to_none=True)
        for sid in seg.unique().tolist():
            s, e = ranges[sid]
            fids = idx[seg == sid]
            share = fids.numel() / idx.numel()
            pred = m.forward_segment(sid, (fids.float() - s) / max(e - s - 1, 1))
            loss = 10.0 * torch.log10(F.mse_loss(pred, tgt[: fids.numel()]) + 1e-10) * share
            loss.backward()
        if do_opt:
            opt.step()
    return step


def capture(m, step):
    """inputs each PART of models[0] saw in one real step (first call)."""
    blk = m.models[0]
    got = {}
    hs = []
    for name in PARTS:
        mod = blk.get_submodule(name)

        def pre(mod_, args, kwargs, name=name):
            if name not in got:
                got[name] = ([a.detach().clone().requires_grad_(a.requires_grad) if torch.is_tensor(a) else a
                              for a in args], dict(kwargs))
        hs.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
    # force segment 0 to appear
    step(do_opt=False)
    tries = 0
    while len(got) < len(PARTS) and tries < 20:
        step(do_opt=False)
        tries += 1
    for h in hs:
        h.remove()
    return got


def part_times(m, got):
    blk = m.models[0]
    res = {}
    for name in PARTS:
        mod = blk.get_submodule(name)
        args, kw = got[name]
        with torch.no_grad():
            out = mod(*args, **kw)
        g = torch.randn_like(out)

        def fwd():
            with torch.no_grad():
                mod(*args, **kw)

        def fb():
            o = mod(*args, **kw)
            o.backward(g)
        res[name] = {"fwd": cuda_time(fwd), "fwd_bwd": cuda_time(fb),
                     "B": int(args[0].shape[0]) if torch.is_tensor(args[0]) else None,
                     "in": list(args[0].shape) if torch.is_tensor(args[0]) else None, "out": list(out.shape)}
    return res


def main():
    arms = [a for a in ARGS if a[0] != "-"] or ["c0", "h96", "r2", "big"]
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for arm in arms:
        torch.manual_seed(0)
        m, opt = build(arm)
        if "--fused" in ARGS:                       # §13: fused ConvNeXt / RefinedUpres / ConvOperator kernels
            import fusedbw, fusedop, fusedup
            print("   fused:", fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m), fusedop.swap_blocks(m), flush=True)
        gen = torch.Generator(device=dev).manual_seed(0)
        step = step_fn(m, opt, gen)
        for _ in range(4):           # warm up (refiner compile, SOAP preconditioner init)
            step()
        full = cuda_time(step, iters=20, warmup=3)
        no_opt = cuda_time(lambda: step(False), iters=20, warmup=2)
        step()
        opt_only = cuda_time(opt.step, iters=10, warmup=2)
        got = capture(m, step)
        parts = part_times(m, got)
        # each part runs once per segment call; a step is FR frames in calls of ~B frames -> scale FR / B
        B = parts["upres"]["B"]
        scale = FR / B
        print(f"\n== {arm}: full step {full:.1f} ms  (fwd+bwd {no_opt:.1f}, opt.step {opt_only:.1f})  "
              f"-> s/epoch {full * math.ceil(T / FR) / 1e3:.2f}   max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
              flush=True)
        print(f"   parts timed on segment 0's call (B={B} frames), scaled x{scale:.1f} to a {FR}-frame step")
        tot = 0.0
        rows = []
        for name in PARTS:
            p = parts[name]
            ms = p["fwd_bwd"] * scale
            tot += ms
            rows.append((name, p["fwd"], p["fwd_bwd"], ms))
            print(f"   {name:22} fwd {p['fwd']:7.2f}  fwd+bwd {p['fwd_bwd']:7.2f} ms/call  -> {ms:7.1f} ms/step "
                  f"({100 * ms / full:4.1f}%)  in {p['in']} out {p['out']}", flush=True)
        print(f"   {'optimizer':22} {'':30} -> {opt_only:7.1f} ms/step ({100 * opt_only / full:4.1f}%)")
        print(f"   sum of parts {tot + opt_only:.1f} ms vs full {full:.1f} ms (rest: cat/loss/overhead "
              f"{full - tot - opt_only:+.1f})", flush=True)
        print(json.dumps({"arm": arm, "full": full, "no_opt": no_opt, "opt": opt_only,
                          "parts": {r[0]: {"fwd": r[1], "fwd_bwd": r[2], "per_step": r[3]} for r in rows}}))
        del m, opt, step, got
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
