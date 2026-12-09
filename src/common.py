"""Shared helpers: paths, the reference model (R0), timing.

R0 = the nika-well §54 reference: config xs2, 4 segments ("kf" scale type), shared post-readout refiner
(width 64, 1 block, bf16, compiled), UVG 1080p, 600 frames. Built through nika-well's fit.build_model so the
graph is exactly what nika-well trains.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ON_CLUSTER = os.path.isdir("/scratch/USER")
if ON_CLUSTER:
    NIKA_CORES = os.path.expanduser("~/Projects/Nika-cores/src")
    NIKA_WELL = os.path.expanduser("~/Projects/nika_well/src")
    UVG = "/scratch/USER/nerv_bench/data/uvg"
else:
    NIKA_CORES = "/home/USER/Projects/Nika-cores/src"
    NIKA_WELL = "/home/USER/Projects/nika-well/src"
    UVG = "/home/USER/Projects/Nika/static/benchmarks/uvg"
for p in (NIKA_WELL, NIKA_CORES, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

R0_OVERRIDES = {"real_tucker_ranks": [3, 50, 50, 50], "complex_tucker_ranks": [3, 40, 40, 40], "grid_ranks": 2,
                "complex_grid_ranks": 2, "num_segments": 1,
                "scale": {"type": "kf", "segments": 4,
                          "refine": {"width": 64, "blocks": 1, "bf16": True, "compile": True}}}


def build_r0(device, H=1080, W=1920, T=600, C=3, overrides=None, refine=None):
    import torch  # noqa: F401
    from fit import build_model
    ov = json.loads(json.dumps(R0_OVERRIDES))
    if refine is not None:
        ov["scale"]["refine"] = dict(ov["scale"]["refine"], **refine) if refine else False
        if refine is False:
            ov["scale"].pop("refine")
    if overrides:
        ov.update(overrides)
    return build_model("xs2", H, W, T, C, device, ov)


def cuda_time(fn, iters=20, warmup=5, sync=None):
    """Median ms per call of fn() measured with CUDA events, one event pair per call."""
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def wall_time(fn, seconds=2.0, warmup=3):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        fn()
        n += 1
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t0) / n
