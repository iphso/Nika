"""§16 whole-model check: one segment fwd+bwd of the param-matched b2 / b4 / b8 arms, eager tf32 vs every --fused swap."""
import sys
sys.argv = sys.argv[:1]
import torch
import depth17  # noqa: F401  (registers the arms)
from explore08 import match, n_params, overrides
from fit import build_model
import fusedbw, fusedop, fusedup  # noqa: E401

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
for arm in ("b2", "b4", "b8"):
    o, _ = match(arm, n_params(overrides("c0")))
    o["scale"]["refine"]["compile"] = False
    torch.manual_seed(0)
    m = build_model("xs2", 1080, 1920, 600, 3, "cuda", o)
    with torch.no_grad():
        for p in m.models[0].upres.parameters():
            p.add_(0.02 * torch.randn_like(p))
    t = torch.tensor([0.31], device="cuda")
    g = torch.randn(1, 3, 1080, 1920, device="cuda")
    names = [n for n, p in m.named_parameters()]

    def run():
        m.zero_grad(set_to_none=True)
        y = m.forward_segment(0, t)
        y.backward(g.view_as(y))
        return y.detach().clone(), [None if p.grad is None else p.grad.clone() for p in m.parameters()]
    y0, g0 = run()
    print(arm, "swaps", fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m), fusedop.swap_blocks(m))
    y1, g1 = run()
    assert [a is None for a in g0] == [a is None for a in g1]
    e = sorted((((b - a).norm() / a.norm().clamp_min(1e-30)).item(), n) for a, b, n in zip(g0, g1, names) if a is not None)
    print(f"{arm} RESULT out {((y1 - y0).norm() / y0.norm()).item():.1e}  grads median {e[len(e) // 2][0]:.1e}  worst {e[-3:]}  "
          f"max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    del m
    torch.cuda.empty_cache()
