"""§12 speed: one ConvOperator fwd+bwd at the training shape (B frames x 270x480): eager vs fused DwMlp, + sweep."""
import copy
import sys
import torch
import common  # noqa
from common import cuda_time
from nika import ConvOperator
import fusedbw
from fusedbw import swap_train_ops, DWMTiles

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
B, H, W = 5, 270, 480
op = ConvOperator(24, 12, 48)
x = torch.randn(B, 24, H, W, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
t = torch.rand(B, device="cuda")
gy = torch.randn(B, 12, H, W, device="cuda").contiguous(memory_format=torch.channels_last)
fop = copy.deepcopy(op)
swap_train_ops(fop)
for name, m in (("eager", op), ("fused", fop)):
    print(f"{name}: fwd {cuda_time(lambda: m(x, t)):.2f}  fwd+bwd {cuda_time(lambda: m(x, t).backward(gy)):.2f} ms",
          flush=True)
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(5):
        fop(x, t).backward(gy)
    torch.cuda.synchronize()
for e in sorted(prof.key_averages(), key=lambda e: -e.device_time_total)[:10]:
    print(f"     {e.key[:70]:70} {e.device_time_total / 5 / 1e3:.3f} ms/iter")
best = {}
for key, opts in (("fwd", [(4, 16, 4, 1), (8, 16, 4, 1), (4, 32, 4, 1), (8, 16, 8, 1), (2, 32, 4, 1), (8, 32, 8, 1)]),
                  ("b1", [(4, 16, 4, 1), (2, 16, 4, 1), (2, 32, 4, 1), (4, 32, 8, 1), (8, 16, 8, 1), (4, 16, 8, 1),
                          (8, 32, 8, 1)]),
                  ("b2", [(4, 16, 4, 1), (8, 16, 4, 1), (4, 32, 4, 1), (8, 32, 8, 1)]),
                  ("nprog_per_sm", [1, 2, 4, 8, 16])):
    for o in opts:
        class T(DWMTiles):
            pass
        for k, v in list(best.items()) + [(key, o)]:
            setattr(T, k, v)
        fusedbw._convop_forward.__defaults__ = None
        m = copy.deepcopy(op)
        import types
        def fwd(self, x, t, T=T):
            h = self.operator_head
            g1 = torch.nn.functional.gelu(h[0](x.contiguous(memory_format=torch.channels_last)))
            gb = self.t_modulator(self.encoding(t))
            mod = fusedbw.dwmlp(g1, h[2], h[4], gb.float(), tiles=T)
            return fusedbw.dwmlp(mod, self.operator_tail[0], self.operator_tail[2], tiles=T)
        m.forward = types.MethodType(fwd, m)
        try:
            ms = cuda_time(lambda: m(x, t).backward(gy), iters=10, warmup=2)
        except Exception as e:  # noqa
            print(f"   {key}={o}: {type(e).__name__}", flush=True)
            continue
        print(f"   {key}={o}: fwd+bwd {ms:.2f} ms", flush=True)
        if key not in best or ms < best[key][1]:
            best[key] = (o, ms)
    print(f"   best {key} = {best[key]}", flush=True)
    best[key] = best[key][0]
