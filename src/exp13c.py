"""§13: ConvNeXt training-kernel split at the training shape (B=5 x 270x480), with/without the dw7 weight grad."""
import sys, torch
import common  # noqa
from nika import ConvNeXtBlock
import fusedbw
from torch.profiler import profile, ProfilerActivity
torch.backends.cuda.matmul.allow_tf32 = True
B, H, W = 5, 270, 480
for C in (48, 64):
    blk = ConvNeXtBlock(C)
    x = torch.randn(B, C, H, W, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
    gy = torch.randn_like(x)
    for name, attrs in [("no-gdw", {"gdw": False})] + [('b2=(2, 32, 4, 1),2', {'b2': (2, 32, 4, 1), 'b2_nps': 2}), ('b2=(2, 32, 4, 1),8', {'b2': (2, 32, 4, 1), 'b2_nps': 8}), ('b2=(2, 32, 4, 1),16', {'b2': (2, 32, 4, 1), 'b2_nps': 16}), ('b2=(1, 32, 1, 1),2', {'b2': (1, 32, 1, 1), 'b2_nps': 2}), ('b2=(1, 32, 1, 1),8', {'b2': (1, 32, 1, 1), 'b2_nps': 8}), ('b2=(1, 32, 1, 1),16', {'b2': (1, 32, 1, 1), 'b2_nps': 16}), ('b2=(2, 16, 1, 1),2', {'b2': (2, 16, 1, 1), 'b2_nps': 2}), ('b2=(2, 16, 1, 1),8', {'b2': (2, 16, 1, 1), 'b2_nps': 8}), ('b2=(2, 16, 1, 1),16', {'b2': (2, 16, 1, 1), 'b2_nps': 16}), ('b2=(1, 16, 1, 1),2', {'b2': (1, 16, 1, 1), 'b2_nps': 2}), ('b2=(1, 16, 1, 1),8', {'b2': (1, 16, 1, 1), 'b2_nps': 8}), ('b2=(1, 16, 1, 1),16', {'b2': (1, 16, 1, 1), 'b2_nps': 16}), ('b2=(2, 32, 2, 1),2', {'b2': (2, 32, 2, 1), 'b2_nps': 2}), ('b2=(2, 32, 2, 1),8', {'b2': (2, 32, 2, 1), 'b2_nps': 8}), ('b2=(2, 32, 2, 1),16', {'b2': (2, 32, 2, 1), 'b2_nps': 16}), ('b2=(1, 32, 2, 1),2', {'b2': (1, 32, 2, 1), 'b2_nps': 2}), ('b2=(1, 32, 2, 1),8', {'b2': (1, 32, 2, 1), 'b2_nps': 8}), ('b2=(1, 32, 2, 1),16', {'b2': (1, 32, 2, 1), 'b2_nps': 16}), ('b2=(4, 32, 2, 1),2', {'b2': (4, 32, 2, 1), 'b2_nps': 2}), ('b2=(4, 32, 2, 1),8', {'b2': (4, 32, 2, 1), 'b2_nps': 8}), ('b2=(4, 32, 2, 1),16', {'b2': (4, 32, 2, 1), 'b2_nps': 16})]:
        T = type("T", (fusedbw.CNXTiles,), attrs)
        m = fusedbw.TrainConvNeXt(blk, T)
        for _ in range(3): m(x).backward(gy)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5): m(x).backward(gy)
            torch.cuda.synchronize()
        d = {e.key: e.device_time_total / 5e3 for e in prof.key_averages()}
        tot = sum(d.values())
        print(f"C={C} {name}: total {tot:.2f} ms  " + " ".join(f"{k[5:]}:{v:.2f}" for k, v in sorted(d.items()) if k.startswith("_cnx") and k[5:] in ("b1","b2","b3","fwd","dwg")) + f"  other {tot - sum(v for k, v in d.items() if k.startswith('_cnx')):.2f}", flush=True)
