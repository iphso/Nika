"""§6 microbenchmark: fused ConvNeXtBlock kernel (fused.py) vs the torch.compile(max-autotune) block, NHWC 270x480.

Rows per (C, B):
  copy_{bf16,fp32}     read x + write y once (the floor for any block)
  compiled_fp32        torch.compile(block) on fp32 channels_last x, tf32 allowed (decoder "train" precision)
  compiled_bf16        same under bf16 autocast, bf16 x (the §4 "bf16" deploy precision)
  fused_{io}_{dot}     fused kernel, best tile config of a small sweep
Error: max |y - y_ref| / std(y_ref - x), y_ref = eager fp32 block with tf32 off.
"""
import itertools
import json
import sys

import torch

import common  # noqa: F401  (paths)
from common import cuda_time
from nika import ConvNeXtBlock
from fused import FusedConvNeXt


def rel_err(y, ref, x):
    return ((y.float() - ref).abs().max() / (ref - x.float()).std()).item()


def main():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    H, W = 270, 480
    rows = []

    def emit(r):
        rows.append(r)
        print(json.dumps(r), flush=True)

    for C in (48, 64):
        blk = ConvNeXtBlock(C, device=dev).eval()
        with torch.no_grad():
            blk.pw_conv2.weight.normal_(0, 0.02)
            blk.pw_conv2.bias.normal_(0, 0.02)
            blk.norm.weight.normal_(1, 0.1)
            blk.norm.bias.normal_(0, 0.1)
        comp = torch.compile(blk, mode="max-autotune", dynamic=False)
        for B in (1, 8):
            x32 = torch.randn(B, C, H, W, device=dev).contiguous(memory_format=torch.channels_last)
            x16 = x32.to(torch.bfloat16)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            with torch.no_grad():
                ref = blk(x32)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            us = lambda ms: round(1e3 * ms / B, 2)
            base = {"C": C, "B": B}
            emit(dict(base, op="copy_bf16", us_per_frame=us(cuda_time(lambda: x16.clone(), iters=30))))
            emit(dict(base, op="copy_fp32", us_per_frame=us(cuda_time(lambda: x32.clone(), iters=30))))
            with torch.no_grad():
                y = comp(x32).clone()
                emit(dict(base, op="compiled_fp32", us_per_frame=us(cuda_time(lambda: comp(x32), iters=30)),
                          err=rel_err(y, ref, x32)))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = comp(x16).clone()
                    emit(dict(base, op="compiled_bf16", us_per_frame=us(cuda_time(lambda: comp(x16), iters=30)),
                              err=rel_err(y, ref, x32)))
            for io, dot in (("bf16", "bf16"), ("bf16", "tf32"), ("fp32", "tf32"), ("fp32", "bf16")):
                x = x16 if io == "bf16" else x32
                best = None
                for (th, tw), nw, ns in itertools.product(((8, 16), (16, 16), (4, 32), (8, 32), (16, 8), (4, 16)),
                                                          (4, 8), (1, 2)):
                    try:
                        f = FusedConvNeXt(blk, dot=dot, tiles={x.dtype: (th, tw, nw, ns)})
                        y = f(x)
                        ms = cuda_time(lambda: f(x), iters=20)
                    except Exception as e:  # noqa: BLE001  (out of resources etc.)
                        print("skip", io, dot, th, tw, nw, ns, type(e).__name__, str(e)[:120], flush=True)
                        continue
                    if best is None or ms < best[0]:
                        best = (ms, dict(th=th, tw=tw, nw=nw, ns=ns), rel_err(y, ref, x32))
                emit(dict(base, op=f"fused_{io}_{dot}", us_per_frame=us(best[0]), cfg=best[1], err=best[2]))
        torch._dynamo.reset()
    json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "ubench06.json", "w"), indent=1)


if __name__ == "__main__":
    main()
