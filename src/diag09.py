"""§9 check: FusedUpres (fused2.py) == RefinedUpres on R0-shaped modules, eager and compiled; time per frame.

  python diag09.py [B]
Arms: R0 (C48, refiner 64x1), h96 (C96), r2 (refiner 64x2). Random weights (zero-init layers perturbed).
"""
import json
import sys

import torch

import common
from common import cuda_time
from fused2 import swap_fused_upres, FusedUpres


def perturb(m):
    g = torch.Generator(device="cpu").manual_seed(0)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.abs().sum() == 0:
                p.copy_((torch.randn(p.shape, generator=g) * 0.05).to(p))


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for arm, ov, ref in (("r0", None, {"compile": False}), ("h96", {"conv_hidden": 96}, {"compile": False}),
                         ("r2", None, {"compile": False, "blocks": 2})):
        m = common.build_r0(dev, overrides=ov, refine=ref)
        ru = m.models[0].upres
        perturb(ru)
        ru.eval()
        cin = ru.upres.project_in.in_channels
        u = torch.randn(B, cin, 270, 480, device=dev)
        for prec in ("train", "bf16"):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=prec == "bf16"):
                ref_y = ru(u).float()
                fu = FusedUpres(ru, dot="bf16").eval()
                y = fu(u).float()
                err = ((y - ref_y).abs().max() / ref_y.std()).item()
                ce = torch.compile(ru, mode="max-autotune", dynamic=False)
                cf = torch.compile(fu, mode="max-autotune", dynamic=False)
                yc = cf(u).float().clone()
                errc = ((yc - ref_y).abs().max() / ref_y.std()).item()
                t_stock = cuda_time(lambda: ce(u), iters=20) / B
                t_fused = cuda_time(lambda: cf(u), iters=20) / B
            print(json.dumps({"arm": arm, "prec": prec, "err_eager": round(err, 5), "err_compiled": round(errc, 5),
                              "stock_us_f": round(1e3 * t_stock, 1), "fused_us_f": round(1e3 * t_fused, 1)}),
                  flush=True)
            torch._dynamo.reset()


if __name__ == "__main__":
    main()
