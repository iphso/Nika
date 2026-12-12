"""§14b: is the fused c0 fwd+bwd step CPU (launch) bound? CPU-side time per step by op (self CPU), python
function totals, and wall vs GPU kernel time."""
import sys, time
import torch
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
from torch.profiler import profile, ProfilerActivity  # noqa: E402
from prof12 import build, step_fn, dev  # noqa: E402
import fusedbw, fusedop, fusedup  # noqa: E402,E401
import cProfile, pstats  # noqa: E402

torch.manual_seed(0)
m, opt = build("c0")
print(fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m), fusedop.swap_blocks(m), flush=True)
step = step_fn(m, opt, torch.Generator(device=dev).manual_seed(0))
for _ in range(5):
    step(False)
torch.cuda.synchronize()
N = 10
t0 = time.perf_counter()
for _ in range(N):
    step(False)
torch.cuda.synchronize()
print(f"wall fwd+bwd {1e3 * (time.perf_counter() - t0) / N:.1f} ms/step", flush=True)
pr = cProfile.Profile()
pr.enable()
for _ in range(N):
    step(False)
torch.cuda.synchronize()
pr.disable()
st = pstats.Stats(pr)
st.sort_stats("tottime").print_stats(30)
st.sort_stats("cumtime").print_stats(40)
