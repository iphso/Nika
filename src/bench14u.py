"""§14: one c0 RefinedUpres (BasicUpres C48 + shared C64 refiner, PS(z + R(z))) fwd+bwd at the training shape,
per-kernel split. Arms: the §12 swap (fused ConvNeXt blocks, eager 1x1 / add / shuffle) and, if present, the
§14 fused-glue upres (fusedup.py).  python bench14u.py [B]"""
import sys
import torch
import common  # noqa
from common import cuda_time
from torch.profiler import profile, ProfilerActivity

ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
from prof12 import build, dev  # noqa: E402
import fusedbw  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
B = int(ARGS[0]) if ARGS else 4


def split(f):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            f()
        torch.cuda.synchronize()
    ev = sorted(prof.key_averages(), key=lambda e: -e.device_time_total)
    tot = sum(e.device_time_total for e in ev) / 5e3
    print(f"    kernel total {tot:.2f} ms")
    for e in ev[:25]:
        print(f"     {e.key[:70]:70} {e.device_time_total / 5e3:6.3f} ms  x{e.count // 5}")


def main():
    from refine import RefinedUpres
    print(torch.cuda.get_device_name(), flush=True)
    torch.manual_seed(0)
    m, _ = build("c0")
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "pw_conv2" in n or ".out." in n or "upres.ref" in n:
                p.add_(0.02 * torch.randn_like(p))
    up = next(mod for mod in m.modules() if isinstance(mod, RefinedUpres))
    shp = {}
    h = up.register_forward_hook(lambda mod, i, o: shp.update(i=i[0].shape, o=o.shape))
    with torch.no_grad():
        m.forward_segment(0, torch.tensor([0.1], device=dev))
    h.remove()
    Cin, Hh, Ww = shp["i"][1:]
    print(f"upres in {tuple(shp['i'])} out {tuple(shp['o'])}; k={up.k}; B={B}", flush=True)
    u = torch.randn(B, Cin, Hh, Ww, device=dev).contiguous(memory_format=torch.channels_last).requires_grad_(True)
    gout = torch.randn(B, *shp["o"][1:], device=dev)
    ref = {}

    def run(name):
        u.grad = None
        for p in up.parameters():
            p.grad = None
        y = up(u)
        y.backward(gout)
        return y

    y0 = run("eager").detach().clone()
    for p in up.parameters():
        ref[p] = p.grad.clone()
    ref["u"] = u.grad.clone()
    eager = cuda_time(lambda: run("e"), iters=10, warmup=2)
    print(f"eager (unswapped) {eager:.2f} ms", flush=True)
    fusedbw.swap_train(m)
    arms = [("swap12", None)]
    try:
        import fusedup
        arms.append(("fused14", fusedup))
    except ImportError:
        pass
    for name, mod in arms:
        if mod is not None:
            mod.swap_upres(m)
        y = run(name)
        errs = sorted((((p.grad - ref[p]).norm() / (ref[p].norm() + 1e-20)).item(), i)
                      for i, p in enumerate(up.parameters()))
        print(f"[{name}] out rel {((y - y0).norm() / y0.norm()).item():.2e}  gu rel "
              f"{((u.grad - ref['u']).norm() / ref['u'].norm()).item():.2e}  param grad rel median "
              f"{errs[len(errs) // 2][0]:.2e} worst {errs[-1][0]:.2e} (#{errs[-1][1]})", flush=True)
        ms = cuda_time(lambda: run(name), iters=20, warmup=3)
        print(f"[{name}] fwd+bwd {ms:.2f} ms", flush=True)
        split(lambda: run(name))


if __name__ == "__main__":
    main()
