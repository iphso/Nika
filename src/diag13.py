"""§13 diagnostics: registers / spills / smem of each fused-operator kernel per tile config."""
import copy, sys
import torch
import common  # noqa
from nika import ConvOperator
import fusedop
torch.backends.cuda.matmul.allow_tf32 = True
op = ConvOperator(24, 12, 48)
x = torch.randn(2, 24, 64, 96, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
t = torch.rand(2, device="cuda")
for cfg in [(2, 32, 4, 1), (2, 32, 8, 1), (1, 32, 4, 1), (2, 16, 4, 1), (4, 32, 8, 1), (1, 32, 2, 1)]:
    T = type("T", (fusedop.OPTiles,), {k: cfg for k in "abcdef"})
    m = copy.deepcopy(op); fusedop.swap_train_ops(m, tiles=T)
    try:
        m(x, t).sum().backward()
    except Exception as e:
        print(cfg, type(e).__name__); continue
    out = []
    for k in "abcdef":
        fn = getattr(fusedop, f"_op_{k}")
        ck = [v for kk, v in fn.device_caches[0][0].items() if str(cfg[0]) in str(kk)][-1]
        out.append(f"{k}:{ck.n_regs}/{ck.n_spills}")
    print(cfg, "  ".join(out), flush=True)
    for k in "abcdef":
        getattr(fusedop, f"_op_{k}").device_caches[0][0].clear()
