"""§12c full training step with the fused ConvNeXt fwd+bwd kernels (fusedbw.swap_train) vs eager fit.py.
Checks every parameter's gradient on one fixed step against eager, then times the replayed step (as prof12).

  python prof12c.py [arm ...]
"""
import math
import sys

import torch
import torch.nn.functional as F

ARGS, sys.argv = sys.argv[1:], sys.argv[:1]     # explore08 parses argv at import

from common import cuda_time
from fusedbw import swap_train
import fusedop
import fusedup
from prof12 import FR, T, build, step_fn, dev
from prof12b import grads


VARS = ("eager", "fused_up", "fused_blk")
TOPN = 40


def main():
    arms = [a for a in ARGS if a[0] != "-"] or ["c0", "h96", "r2", "big"]
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for arm in arms:
        res = {}
        for var in VARS:
            torch.manual_seed(0)
            m, opt = build(arm)
            if var == "eager":
                sd = {k: v.clone() for k, v in m.state_dict().items()}
            else:
                m.load_state_dict(sd)
            torch.manual_seed(1)
            # non-trivial weights so every gradient path is live (zero-init pw_conv2 / refiner out otherwise)
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if "pw_conv2" in n or ".out." in n or "upres.ref" in n:
                        p.add_(0.02 * torch.randn_like(p))
            if var.startswith("fused"):
                n, nr = swap_train(m)
                no = fusedop.swap_train_ops(m) if var in ("fused_op", "fused_up", "fused_blk") else 0
                if var == "fused_blk":
                    print(f"  [{arm}] fused_blk: swapped {fusedup.swap_upres(m)} RefinedUpres, "
                          f"{fusedop.swap_blocks(m)} NikaBlock operator stages")
                if var == "fused_up":
                    print(f"  [{arm}] fused_up: swapped {fusedup.swap_upres(m)} RefinedUpres (§14 fused glue)")
                print(f"  [{arm}] {var}: swapped {n} ConvNeXt blocks, {nr} RefinedUpres, {no} ConvOperators", flush=True)
            t = torch.tensor([0.1, 0.4, 0.7, 0.9], device=dev)
            tgt = torch.randn(4, 3, 1080, 1920, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
            g, p = grads(m, 1, t, tgt)
            if var == "eager":
                g0, p0 = g, p
            else:
                errs = sorted((((g[k] - g0[k]).norm() / (g0[k].norm() + 1e-20)).item(), k) for k in g0)
                print(f"  [{arm}] fused vs eager: pred rel {((p - p0).norm() / p0.norm()).item():.2e}; grad rel err "
                      f"median {errs[len(errs) // 2][0]:.2e}, worst {errs[-1][0]:.2e} ({errs[-1][1]})", flush=True)
            gen = torch.Generator(device=dev).manual_seed(0)
            step = step_fn(m, opt, gen)
            for _ in range(6):
                step()
            full = cuda_time(step, iters=30, warmup=3)
            res[var] = full
            nob = cuda_time(lambda: step(False), iters=30, warmup=3)
            print(f"  [{arm}] {var:6} fwd+bwd only {nob:7.1f} ms, optimizer {full - nob:6.1f} ms", flush=True)
            print(f"  [{arm}] {var:6} step {full:7.1f} ms -> s/epoch {full * math.ceil(T / FR) / 1e3:5.2f}  "
                  f"(x{res['eager'] / full:.2f})  mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            if var == VARS[-1] and "--prof" in ARGS:
                from torch.profiler import profile, ProfilerActivity
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for _ in range(5):
                        step(False)
                    torch.cuda.synchronize()
                ev = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)
                tot = sum(e.device_time_total for e in ev) / 5 / 1e3
                print(f"  [{arm}] {var}: fwd+bwd kernel time {tot:.1f} ms/step (no optimizer); top kernels:")
                for e in ev[:TOPN]:
                    print(f"     {e.key[:80]:80} {e.device_time_total / 5 / 1e3:6.2f} ms  x{e.count // 5}")
            del m, opt, step
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
