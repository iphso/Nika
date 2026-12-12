"""§14: op-level (aten, with input shapes) profile of the fused c0 fwd+bwd step (no optimizer): who launches the
leftover reductions / fills / copies."""
import sys
import torch
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
from torch.profiler import profile, ProfilerActivity  # noqa: E402
from prof12 import build, step_fn, dev  # noqa: E402
import fusedbw, fusedop, fusedup  # noqa: E402,E401

torch.manual_seed(0)
m, opt = build("c0")
print(fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m), flush=True)
step = step_fn(m, opt, torch.Generator(device=dev).manual_seed(0))
for _ in range(4):
    step()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
    for _ in range(3):
        step(False)
    torch.cuda.synchronize()
ka = prof.key_averages(group_by_input_shape=True)
rows = [e for e in ka if e.key in ("aten::sum", "aten::zeros", "aten::zero_", "aten::fill_", "aten::copy_", "aten::add_",
                                   "aten::add", "aten::mul", "aten::cat", "aten::clone", "aten::contiguous",
                                   "aten::native_group_norm", "aten::native_group_norm_backward", "aten::mse_loss",
                                   "aten::mse_loss_backward", "aten::sub", "aten::div", "aten::pow")]
rows.sort(key=lambda e: -e.device_time_total)
for e in rows[:45]:
    print(f"{e.key:34} {e.device_time_total / 3e3:7.3f} ms  x{e.count // 3:4d}  {str(e.input_shapes)[:150]}")
