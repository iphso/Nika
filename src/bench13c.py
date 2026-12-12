"""§13: ConvNeXt training fwd+bwd at the training shape (B=5 x 270x480): §12 v2 vs v4 backward, per-kernel split,
greedy sweep of the v4 knobs."""
import sys, torch
import common  # noqa
from common import cuda_time
from nika import ConvNeXtBlock
import fusedbw
from fusedbw import CNXTiles, CNXTiles4
from torch.profiler import profile, ProfilerActivity
torch.backends.cuda.matmul.allow_tf32 = True
B, H, W = 5, 270, 480
print(torch.cuda.get_device_name(), flush=True)


def split(m, x, gy):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            m(x).backward(gy)
        torch.cuda.synchronize()
    d = {e.key: e.device_time_total / 5e3 for e in prof.key_averages()}
    k = {a[5:]: b for a, b in d.items() if a.startswith("_cnx")}
    return " ".join(f"{a}:{b:.2f}" for a, b in sorted(k.items())) + f" other:{sum(d.values()) - sum(k.values()):.2f}"


for C in (48, 64):
    blk = ConvNeXtBlock(C)
    x = torch.randn(B, C, H, W, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
    gy = torch.randn_like(x)
    eager = cuda_time(lambda: blk(x).backward(gy), iters=10, warmup=2)
    print(f"C={C} eager {eager:.2f} ms", flush=True)
    for name, T in (("v2", CNXTiles), ("v4", CNXTiles4)):
        m = fusedbw.TrainConvNeXt(blk, T)
        ms = cuda_time(lambda: m(x).backward(gy), iters=20, warmup=3)
        print(f"C={C} {name} {ms:.2f} ms   {split(m, x, gy)}", flush=True)
    best = {}
    for key, cand in (("bP", [(32, 64, 4, 1), (64, 64, 4, 1), (64, 32, 4, 1), (32, 32, 4, 1), (64, 64, 8, 1), (128, 64, 8, 1)]),
                      ("bP_nps", [1, 2, 4, 8]),
                      ("b3p", [(2, 32, 4, 1), (1, 32, 4, 1), (2, 16, 4, 1), (4, 16, 4, 1), (1, 32, 1, 1), (2, 32, 2, 1), (2, 16, 1, 1)]),
                      ("b3p_nps", [2, 4, 8, 16]),
                      ("b3p_unroll", [1, 7])):
        res = {}
        for o in cand:
            T = type("T", (CNXTiles4,), {**best, key: o})
            m = fusedbw.TrainConvNeXt(blk, T)
            try:
                res[o] = cuda_time(lambda: m(x).backward(gy), iters=10, warmup=2)
            except Exception as e:  # noqa
                print(f"   {key}={o}: {type(e).__name__}", flush=True)
                continue
            print(f"   {key}={o}: {res[o]:.2f}", flush=True)
        best[key] = min(res, key=res.get)
        print(f"   best {key}={best[key]} {res[best[key]]:.2f}", flush=True)
    T = type("T", (CNXTiles4,), best)
    m = fusedbw.TrainConvNeXt(blk, T)
    print(f"C={C} v4 best {best}: {cuda_time(lambda: m(x).backward(gy), iters=20, warmup=3):.2f} ms   {split(m, x, gy)}",
          flush=True)
