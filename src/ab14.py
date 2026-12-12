"""§14b A/B on one model in one process: NikaBlock operator-stage swap on vs off (everything else fused),
interleaved rounds of wall-clock fwd+bwd steps (and full steps with SOAP)."""
import sys, time
import torch
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
from prof12 import build, step_fn, dev  # noqa: E402
import fusedbw, fusedop, fusedup  # noqa: E402,E401
from nika import NikaBlock  # noqa: E402

torch.manual_seed(0)
m, opt = build("c0")
print(fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m), flush=True)
blocks = [b for b in m.modules() if isinstance(b, NikaBlock)]
step = step_fn(m, opt, torch.Generator(device=dev).manual_seed(0))


def setblk(on):
    for b in blocks:
        b.__dict__.pop("forward", None)
    if on:
        fusedop.swap_blocks(m)


def wall(n, full):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        step(full)
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t0) / n


for on in (False, True):
    setblk(on)
    for _ in range(4):
        step(True)
res = {(on, full): [] for on in (False, True) for full in (False, True)}
for rnd in range(5):
    for on in (False, True):
        setblk(on)
        for full in (False, True):
            res[(on, full)].append(wall(15, full))
for (on, full), v in res.items():
    v = sorted(v)
    print(f"blk={'on ' if on else 'off'} {'step   ' if full else 'fwd+bwd'}: median {v[2]:.1f} ms  (min {v[0]:.1f}, max {v[-1]:.1f})")
