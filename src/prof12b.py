"""§12b how much of the decoder's training cost does torch.compile (Inductor fwd+bwd fusion) remove?

Same replayed fit.py step as prof12 (16 random frames, per-segment eager calls, logmse, SOAP). Variants:
  eager        fit.py as is (only the refiner compiled)
  cblk         each NikaBlock torch.compile'd (dynamic batch), fp32/tf32: same math as eager
  cblk_bf16    + bf16 autocast over the block (timing only; quality untested)
Also checks cblk's gradients against eager on one fixed step.

  python prof12b.py [arm ...]
"""
import math
import sys

import torch
import torch.nn.functional as F

from common import cuda_time
from prof12 import FR, T, build, step_fn, dev


class Cast(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, *a, **k):
        with torch.autocast("cuda", torch.bfloat16):
            return self.m(*a, **k).float()


def compile_blocks(m, bf16=False):
    """compile the decoder parts of every NikaBlock (upres incl. refiner, operators); the latent heads stay eager
    (complex_tucker's complex view breaks Inductor, and the heads are <10% of the step)."""
    for blk in m.models:
        blk.upres = torch.compile(Cast(blk.upres) if bf16 else blk.upres, dynamic=True)
        for ops in (blk.forward_operators, blk.backward_operators):
            for i in range(len(ops)):
                ops[i] = torch.compile(Cast(ops[i]) if bf16 else ops[i], dynamic=True)


def grads(m, sid, t, tgt):
    m.zero_grad(set_to_none=True)
    pred = m.forward_segment(sid, t)
    loss = 10.0 * torch.log10(F.mse_loss(pred, tgt) + 1e-10)
    loss.backward()
    return {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}, pred.detach()


def main():
    arms = sys.argv[1:] or ["c0", "h96", "r2", "big"]
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for arm in arms:
        res = {}
        for var in ("eager", "cblk", "cblk_bf16"):
            torch.manual_seed(0)
            m, opt = build(arm)
            ref = None
            if var == "cblk":
                t = torch.tensor([0.1, 0.4, 0.7, 0.9], device=dev)
                tgt = torch.randn(4, 3, 1080, 1920, device=dev)
                ref = grads(m, 1, t, tgt)
            if var != "eager":
                compile_blocks(m, bf16=var.endswith("bf16"))
            if ref is not None:
                g, p = grads(m, 1, t, tgt)
                g0, p0 = ref
                # compiled params are reached through _orig_mod
                worst = 0.0
                for n, v in g0.items():
                    v2 = g.get(n) if n in g else next((g[k] for k in g if k.replace("_orig_mod.", "").replace("m.", "") == n.replace("m.", "")), None)
                    if v2 is None:
                        continue
                    worst = max(worst, ((v2 - v).norm() / (v.norm() + 1e-20)).item())
                print(f"  [{arm}] cblk vs eager: pred max|d| {(p - p0).abs().max().item():.2e}, "
                      f"worst grad rel err {worst:.2e} over {len(g0)} params", flush=True)
            gen = torch.Generator(device=dev).manual_seed(0)
            step = step_fn(m, opt, gen)
            for _ in range(12):          # warm up: compiles for the batch sizes seen
                step()
            full = cuda_time(step, iters=30, warmup=3)
            res[var] = full
            print(f"  [{arm}] {var:10} step {full:7.1f} ms -> s/epoch {full * math.ceil(T / FR) / 1e3:5.2f}  "
                  f"(x{res['eager'] / full:.2f})  mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            del m, opt, step
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


if __name__ == "__main__":
    main()
