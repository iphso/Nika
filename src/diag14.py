"""§14 diagnostics for fusedup: (1) grads of swap12 / fused14 vs an fp64 reference (refiner fp32, no autocast);
(2) which aten ops launch the leftover elementwise kernels; (3) _up_fwd epilogue cost by variant."""
import sys
import torch
import common  # noqa
from common import cuda_time
from torch.profiler import profile, ProfilerActivity

ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
from prof12 import build, dev  # noqa: E402
import fusedbw  # noqa: E402
import fusedup  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
B = 4


def main():
    import copy
    from refine import RefinedUpres
    torch.manual_seed(0)
    m, _ = build("c0")
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "pw_conv2" in n or ".out." in n or "upres.ref" in n:
                p.add_(0.02 * torch.randn_like(p))
    up = next(mod for mod in m.modules() if isinstance(mod, RefinedUpres))
    up.bf16 = False
    u = torch.randn(B, 12, 270, 480, device=dev).contiguous(memory_format=torch.channels_last)
    gout = torch.randn(B, 3, 1080, 1920, device=dev)

    up64 = copy.deepcopy(up).double()
    object.__setattr__(up64, "_ref_fn", up64.ref)
    u64 = u.double().requires_grad_(True)
    up64(u64).backward(gout.double())
    ref = [p.grad.float() for p in up64.parameters()] + [u64.grad.float()]
    names = [n for n, _ in up64.named_parameters()] + ["u"]
    del up64, u64
    torch.cuda.empty_cache()

    def grads(mod):
        uu = u.clone().requires_grad_(True)
        for p in mod.parameters():
            p.grad = None
        mod(uu).backward(gout)
        return [p.grad for p in mod.parameters()] + [uu.grad]

    def report(tag, g):
        e = [((a - b).norm() / (b.norm() + 1e-30)).item() for a, b in zip(g, ref)]
        worst = sorted(zip(e, names))[-4:]
        print(f"[{tag}] vs fp64: median {sorted(e)[len(e) // 2]:.2e}; worst " +
              ", ".join(f"{n} {v:.2e}" for v, n in worst), flush=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report("eager fp32", grads(up))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    report("eager tf32", grads(up))
    fusedbw.swap_train(m)
    report("swap12", grads(up))
    fusedup.swap_upres(m)
    fusedup.DEBUG = True
    report("fused14", grads(up))
    print("regs/spills", fusedup.SPILLS, flush=True)

    uu = u.clone().requires_grad_(True)
    f = lambda: up(uu).backward(gout)
    f()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        for _ in range(3):
            f()
        torch.cuda.synchronize()
    print(prof.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=25,
                                                             max_name_column_width=40, max_shapes_column_width=70))

    t0 = cuda_time(f, iters=20, warmup=3)
    print(f"fused14 fwd+bwd {t0:.2f} ms  spills {fusedup.SPILLS}", flush=True)
    best = {k: getattr(fusedup.UPTiles, k) for k in ("fwd1", "fwd2", "g", "b3r", "b3d", "nprog_per_sm")}
    cands = {"fwd1": [(4, 16, 8, 1), (8, 8, 8, 1), (4, 16, 4, 1), (2, 32, 8, 1), (4, 8, 4, 1), (4, 32, 8, 1)],
             "fwd2": [(4, 16, 8, 1), (8, 8, 8, 1), (4, 16, 4, 1), (2, 32, 8, 1), (4, 8, 4, 1), (4, 32, 8, 1)],
             "g": [(4, 16, 4, 1), (2, 32, 4, 1), (4, 32, 4, 1), (8, 16, 8, 1), (2, 16, 4, 1)],
             "b3r": [(4, 16, 8, 1), (4, 16, 4, 1), (2, 32, 8, 1), (2, 16, 4, 1), (8, 16, 8, 1), (2, 32, 4, 1)],
             "b3d": [(4, 16, 4, 1), (2, 32, 4, 1), (4, 32, 8, 1), (2, 16, 4, 1), (8, 16, 8, 1)],
             "nprog_per_sm": [2, 4, 8]}
    bt = t0
    for key, cl in cands.items():
        for v in cl:
            trial = dict(best, **{key: v})
            T = type("T", (fusedup.UPTiles,), trial)
            object.__setattr__(up, "_up_tiles", T)
            try:
                fusedup.SPILLS.clear()
                f()
                t = cuda_time(f, iters=15, warmup=2)
            except Exception as ex:  # noqa
                print(f"  {key}={v}: FAIL {str(ex)[:120]}", flush=True)
                continue
            print(f"  {key}={v}: {t:.2f} ms  spills {fusedup.SPILLS}", flush=True)
            if t < bt:
                bt, best = t, trial
        print(f" best so far {bt:.2f} ms {best}", flush=True)


if __name__ == "__main__":
    main()
