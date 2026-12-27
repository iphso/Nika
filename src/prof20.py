"""§20 runtime diagnostics: kernel-level hotspots of the training step and of the deployed decode, by refiner depth.

  python prof20.py [out.json]
Training: b1 (tf32 kernels = c0f), b4 / b8 (bf16 kernels), the replayed fit.py step of prof12 with every --fused swap.
  timing (step, fwd+bwd, SOAP step, spread over 40 steps), then a torch.profiler table of GPU kernels per step, the summed kernel
  time against wall clock (GPU idle time), and launches per step.
Decode: fused10_mixed deploy (bench17d) at batch 1 and 8: ms/frame and the kernel table."""
import json
import math
import sys
import time

ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
import torch
from torch.profiler import ProfilerActivity, profile
from prof12 import FR, T, build, dev, step_fn
import depth17  # noqa: F401  (registers b1 / b4 / b8)
import fusedbw
import fusedop
import fusedup
from bench04 import deployed
from bench17d import build as build_eval
from common import cuda_time
from explore08 import match, n_params, overrides
from fused2 import swap_deploy


def table(fn, n, per):
    """GPU activity per call of fn, divided by per: [(ms, launches, name)], summed ms, wall ms (profiled)"""
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as pr:
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        wall = 1e3 * (time.perf_counter() - t0) / n / per
    rows = [(e.device_time_total / 1e3 / n / per, e.count / n / per, e.key[:160]) for e in pr.key_averages() if e.device_time_total > 0]
    rows.sort(reverse=True)
    return rows, sum(r[0] for r in rows), wall


def show(tag, rows, tot, k=22):
    for ms, c, nm in rows[:k]:
        print(f"  {tag} {ms:8.4f} ms {100 * ms / tot:5.1f}%  x{c:<6.1f} {nm[:120]}", flush=True)


def train(arm, tl_):
    torch.manual_seed(0)
    m, opt = build(arm)
    print(arm, tl_.__name__, fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m, tl_), fusedop.swap_blocks(m), flush=True)
    step = step_fn(m, opt, torch.Generator(device=dev).manual_seed(0))
    for _ in range(5):
        step()
    torch.cuda.reset_peak_memory_stats()
    full = cuda_time(step, iters=20, warmup=3)
    mem = torch.cuda.max_memory_allocated() / 2**30
    nob = cuda_time(lambda: step(False), iters=20, warmup=2)
    step(False)
    ot = []
    for _ in range(40):                                              # spread: does SOAP spike on some steps?
        step(False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        ot.append(1e3 * (time.perf_counter() - t0))
    ot.sort()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        step()
    torch.cuda.synchronize()
    wall = 1e3 * (time.perf_counter() - t0) / 20
    rf, sf, _ = table(step, 4, 1)
    rn, sn, _ = table(lambda: step(False), 4, 1)
    r = {"step_ms": full, "fwd_bwd_ms": nob, "soap_ms": {"median": ot[20], "min": ot[0], "max": ot[-1], "mean": sum(ot) / 40},
         "wall_ms": wall, "kernel_ms": sf, "fwd_bwd_kernel_ms": sn, "s_epoch": wall * math.ceil(T / FR) / 1e3, "GiB": mem,
         "launches": sum(x[1] for x in rf), "kernels_step": rf[:80], "kernels_fwd_bwd": rn[:80]}
    print("TRAIN", arm, json.dumps({k: x for k, x in r.items() if not k.startswith("kernels")}), flush=True)
    show(arm + " fwd+bwd", rn, sn)
    show(arm + " step", rf, sf, 14)
    del m, opt, step
    torch.cuda.empty_cache()
    return r


@torch.no_grad()
def decode(arm):
    m = build_eval(match(arm, n_params(overrides("c0")))[0], None, torch.device("cuda"))
    for p in m.models[0].upres.parameters():
        p.add_(0.02 * torch.randn_like(p))
    swap_deploy(m, dot="bf16", mixed=True)
    fwd = deployed(m, "bf16")[0]
    out = {}
    for B in (1, 8):
        t = torch.linspace(0.1, 0.9, B, device=dev)
        ms = cuda_time(lambda: fwd(0, t), iters=60, warmup=20) / B
        rows, s, wall = table(lambda: fwd(0, t), 10, B)
        out[f"bs{B}"] = {"ms": ms, "kernel_ms": s, "profiled_wall_ms": wall, "launches_per_call": sum(x[1] for x in rows) * B, "kernels": rows[:60]}
        print("DECODE", arm, f"bs{B}", json.dumps({k: x for k, x in out[f"bs{B}"].items() if k != "kernels"}), flush=True)
        show(f"{arm} decode bs{B}", rows, s, 16)
    del m, fwd
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    return out


def main():
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    import torch._dynamo.config as dc
    dc.recompile_limit = 64
    res = {"train": {}, "decode": {}}
    for arm, tl_ in (("b1", fusedup.UPTiles), ("b4", fusedup.UPTilesBF), ("b8", fusedup.UPTilesBF)):
        res["train"][arm] = train(arm, tl_)
    for arm in ("b1", "b4", "b8"):
        res["decode"][arm] = decode(arm)
    if ARGS:
        json.dump(res, open(ARGS[0], "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
