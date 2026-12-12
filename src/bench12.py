"""§12 speed: one ConvNeXt block fwd+bwd at the training shape (B frames x 270x480), eager vs compiled vs fused."""
import sys
import torch
import common  # noqa
from common import cuda_time
from nika import ConvNeXtBlock
from fusedbw import TrainConvNeXt, CNXTiles

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
B, H, W = 5, 270, 480
for C in ([] if sys.argv[1:2] in (["sweep"], ["sweep3"]) else [int(a) for a in sys.argv[1:]] or [48, 64, 96]):
    blk = ConvNeXtBlock(C)
    x = torch.randn(B, C, H, W, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
    xn = torch.randn(B, C, H, W, device="cuda").requires_grad_(True)
    gy = torch.randn(B, C, H, W, device="cuda").contiguous(memory_format=torch.channels_last)
    res = {}
    for name, mod, inp in (("eager_nchw", blk, xn), ("eager_cl", blk, x), ("compiled", torch.compile(blk), x),
                           ("fused", TrainConvNeXt(blk), x)):
        def fb():
            mod(inp).backward(gy)
        def f():
            with torch.no_grad():
                mod(inp)
        res[name] = (cuda_time(f), cuda_time(fb))
    print(f"C={C} B={B} {H}x{W}: fwd / fwd+bwd ms   " + "   ".join(f"{k} {a:.2f}/{b:.2f}" for k, (a, b) in res.items()),
          flush=True)
    # per-kernel breakdown of the fused backward
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            TrainConvNeXt(blk)(x).backward(gy)
        torch.cuda.synchronize()
    for e in sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:8]:
        print(f"     {e.key[:60]:60} {e.device_time_total / 5 / 1e3:.3f} ms/iter")


def sweep(C):
    """tile sweep of the fused fwd+bwd (b1 and b2 independently, others at default)."""
    blk = ConvNeXtBlock(C)
    x = torch.randn(B, C, H, W, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
    gy = torch.randn(B, C, H, W, device="cuda").contiguous(memory_format=torch.channels_last)
    wide = C > 64
    b1s = [(32, 16, 4, 1), (32, 32, 4, 1), (64, 16, 4, 1), (64, 32, 4, 1), (64, 32, 8, 1), (128, 32, 8, 1),
           (128, 16, 8, 1), (32, 64, 4, 1), (64, 64, 8, 1)]
    b2s = [(2, 16, 4, 1), (4, 16, 4, 1), (4, 16, 8, 1), (8, 16, 8, 1), (2, 32, 4, 1), (4, 32, 8, 1), (4, 8, 4, 1)]
    best = {}
    for key, opts in (("b1", b1s), ("b2", b2s), ("nprog_per_sm", [1, 2, 4, 8])):
        for o in opts:
            class T(CNXTiles):
                pass
            T.wide = dict(CNXTiles.wide)
            for k, v in best.items():
                if wide and k != "nprog_per_sm":
                    T.wide[k] = v
                else:
                    setattr(T, k, v)
            if wide and key != "nprog_per_sm":
                T.wide[key] = o
            else:
                setattr(T, key, o)
            mod = TrainConvNeXt(blk, tiles=T)
            try:
                ms = cuda_time(lambda: mod(x).backward(gy), iters=10, warmup=2)
            except Exception as e:  # noqa
                print(f"   C={C} {key}={o}: {type(e).__name__}")
                continue
            print(f"   C={C} {key}={o}: fwd+bwd {ms:.2f} ms", flush=True)
            if key not in best or ms < best[key][1]:
                best[key] = (o, ms)
        best[key] = best[key][0]
        print(f"   C={C} best {key} = {best[key]}", flush=True)


if len(sys.argv) > 1 and sys.argv[1] == "sweep":
    for C in (48, 64, 96):
        sweep(C)


def sweep3(C):
    from fusedbw import CNXTiles3
    blk = ConvNeXtBlock(C)
    x = torch.randn(B, C, H, W, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
    gy = torch.randn(B, C, H, W, device="cuda").contiguous(memory_format=torch.channels_last)
    wide = C > 64
    bAs = [(32, 16, 4, 1), (32, 32, 4, 1), (32, 64, 4, 1), (64, 32, 4, 1), (64, 32, 8, 1), (64, 64, 8, 1),
           (128, 32, 8, 1), (16, 64, 4, 1), (16, 128, 4, 1)]
    bBs = [(2, 16, 4, 1, 16), (2, 16, 4, 1, 32), (2, 16, 4, 1, 64), (2, 32, 4, 1, 32), (2, 32, 8, 1, 32),
           (4, 16, 4, 1, 32), (4, 16, 8, 1, 32), (1, 16, 4, 1, 64), (1, 32, 4, 1, 32), (4, 32, 8, 1, 16)]
    best = {}
    for key, opts in (("bA", bAs), ("resident", [1, 2, 4, 8, 16]), ("bB", bBs), ("nprog_per_sm", [1, 2, 4])):
        for o in opts:
            class T(CNXTiles3):
                pass
            T.wide = dict(CNXTiles3.wide)
            for k, v in list(best.items()) + [(key, o)]:
                if wide and k in ("bA", "bB"):
                    T.wide[k] = v
                else:
                    setattr(T, k, v)
            mod = TrainConvNeXt(blk, tiles=T)
            try:
                ms = cuda_time(lambda: mod(x).backward(gy), iters=10, warmup=2)
            except Exception as e:  # noqa
                print(f"   v3 C={C} {key}={o}: {type(e).__name__}", flush=True)
                continue
            print(f"   v3 C={C} {key}={o}: fwd+bwd {ms:.2f} ms", flush=True)
            if key not in best or ms < best[key][1]:
                best[key] = (o, ms)
        if key in best:
            print(f"   v3 C={C} best {key} = {best[key]}", flush=True)
            best[key] = best[key][0]


if len(sys.argv) > 1 and sys.argv[1] == "sweep3":
    for C in (48, 64, 96):
        sweep3(C)
