import copy, sys, torch
import common  # noqa
from nika import ConvOperator
import fusedop
torch.backends.cuda.matmul.allow_tf32 = True
op = ConvOperator(24, 12, 48)
B, H, W = 5, 270, 480
x = torch.randn(B, 24, H, W, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
t = torch.rand(B, device="cuda"); gy = torch.randn(B, 12, H, W, device="cuda").contiguous(memory_format=torch.channels_last)
from torch.profiler import profile, ProfilerActivity
for name, attrs in [("base", {}), ("no-gdw", {"gdw": False})] + [('ef=(1, 16, 1, 1) nps=8', {'e': (1, 16, 1, 1), 'f': (1, 16, 1, 1), 'e_nps': 8, 'f_nps': 8}), ('ef=(1, 16, 1, 1) nps=16', {'e': (1, 16, 1, 1), 'f': (1, 16, 1, 1), 'e_nps': 16, 'f_nps': 16}), ('ef=(1, 32, 1, 1) nps=8', {'e': (1, 32, 1, 1), 'f': (1, 32, 1, 1), 'e_nps': 8, 'f_nps': 8}), ('ef=(1, 32, 1, 1) nps=16', {'e': (1, 32, 1, 1), 'f': (1, 32, 1, 1), 'e_nps': 16, 'f_nps': 16}), ('ef=(2, 16, 1, 1) nps=8', {'e': (2, 16, 1, 1), 'f': (2, 16, 1, 1), 'e_nps': 8, 'f_nps': 8}), ('ef=(2, 16, 1, 1) nps=16', {'e': (2, 16, 1, 1), 'f': (2, 16, 1, 1), 'e_nps': 16, 'f_nps': 16}), ('ef=(1, 16, 2, 1) nps=8', {'e': (1, 16, 2, 1), 'f': (1, 16, 2, 1), 'e_nps': 8, 'f_nps': 8}), ('ef=(1, 16, 2, 1) nps=16', {'e': (1, 16, 2, 1), 'f': (1, 16, 2, 1), 'e_nps': 16, 'f_nps': 16}), ('ef=(1, 32, 2, 1) nps=8', {'e': (1, 32, 2, 1), 'f': (1, 32, 2, 1), 'e_nps': 8, 'f_nps': 8}), ('ef=(1, 32, 2, 1) nps=16', {'e': (1, 32, 2, 1), 'f': (1, 32, 2, 1), 'e_nps': 16, 'f_nps': 16})]:
    try:
        T = type("T", (fusedop.OPTiles,), attrs)
        m = copy.deepcopy(op); fusedop.swap_train_ops(m, tiles=T)
        for _ in range(3): m(x, t).backward(gy)
    except Exception as ex:
        print(name, type(ex).__name__); continue
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5): m(x, t).backward(gy)
        torch.cuda.synchronize()
    d = {e.key: e.device_time_total / 5e3 for e in prof.key_averages() if e.key.startswith("_op_")}
    print(name, " ".join(f"{k[4:]}:{v:.3f}" for k, v in sorted(d.items()) if k[4] in "ef"), flush=True)
