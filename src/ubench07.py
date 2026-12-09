"""§7 microbenchmark + check: fused nika.ConvOperator (fused.FusedOperator) vs torch.compile(ConvOperator), 270x480.
CI = 18, HD = 48, CO = 9 (xs2: 3 heads x 3 ch, cat of two slices). Error = max |y - y_ref| / std(y_ref), y_ref =
eager fp32 with tf32 off. Weights randomised (the zero-init tail/modulator would make the output trivially 0)."""
import itertools
import json
import sys

import torch

import common  # noqa: F401
from common import cuda_time
from nika import ConvOperator
from fused import FusedOperator, _REG


def main():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    H, W, CI, HD, CO = 270, 480, 18, 48, 9
    rows = []

    def emit(r):
        rows.append(r)
        print(json.dumps(r), flush=True)

    op = ConvOperator(CI, CO, HD, device=dev).eval()
    with torch.no_grad():
        for p in list(op.operator_tail.parameters()) + list(op.t_modulator.parameters()):
            p.normal_(0, 0.05)
    comp = torch.compile(op, mode="max-autotune", dynamic=False)
    fo = FusedOperator(op)
    f = _REG[fo.h]
    for B in (1, 8):
        x32 = torch.randn(B, CI, H, W, device=dev).contiguous(memory_format=torch.channels_last)
        x16 = x32.to(torch.bfloat16)
        t = torch.rand(B, device=dev)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.no_grad():
            ref = op(x32, t)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        err = lambda y: ((y.float() - ref).abs().max() / ref.std()).item()
        us = lambda ms: round(1e3 * ms / B, 2)
        base = {"B": B}
        with torch.no_grad():
            emit(dict(base, op="eager_fp32", us_per_frame=us(cuda_time(lambda: op(x32, t), iters=20))))
            y = comp(x32, t).clone()
            emit(dict(base, op="compiled_fp32", us_per_frame=us(cuda_time(lambda: comp(x32, t), iters=30)), err=err(y)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = comp(x32, t).clone()
                emit(dict(base, op="compiled_bf16", us_per_frame=us(cuda_time(lambda: comp(x32, t), iters=30)),
                          err=err(y)))
            emit(dict(base, op="fused_module_fp32", err=err(fo(x32, t))))
            gb = op.t_modulator(op.encoding(t)).float().view(B, 2, -1)
            for io in ("fp32", "bf16"):
                x = x32 if io == "fp32" else x16
                best = None
                for (rh, rw), nw, per in itertools.product(((16, 16), (16, 32), (32, 16), (8, 32), (32, 32)), (4, 8),
                                                           (1, 2, 4)):
                    f.tiles[x.dtype] = (rh, rw, nw, per)
                    try:
                        y = f(x, gb)
                        ms = cuda_time(lambda: f(x, gb), iters=20)
                    except Exception as e:  # noqa: BLE001
                        print("skip", io, rh, rw, nw, per, type(e).__name__, str(e)[:100], flush=True)
                        continue
                    if best is None or ms < best[0]:
                        best = (ms, dict(rh=rh, rw=rw, nw=nw, per=per), err(y))
                emit(dict(base, op=f"fused_{io}", us_per_frame=us(best[0]), cfg=best[1], err=best[2]))
    json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "ubench07.json", "w"), indent=1)


if __name__ == "__main__":
    main()
