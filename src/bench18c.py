"""§18D full training step, interleaved in one process, for 1 / 4 / 8 refiner blocks:
  cur   the committed fused kernels (tf32, current tiles)
  tf32  the same kernels, refiner tiles re-tuned (no precision change)
  bf16  bf16 refiner backward + bf16 xhat / x / ga / chunk buffers, best tiles
Tiles come from bench18.json and bench18b.json.   python bench18c.py <dir with both> [arm ...]"""
import json
import math
import sys

ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
import torch
from common import cuda_time
from prof12 import FR, T, build, dev, step_fn
from prof12b import grads
import depth17  # noqa: F401  (registers b1 / b4 / b8)
import fusedbw
import fusedop
import fusedup


def best(rows, hc=None):
    return min((r for r in rows if hc is None or r[1][1] == hc), key=lambda r: r[0])


def tiles(d):
    s1, s2 = json.load(open(f"{d}/bench18.json"))["sweep"], json.load(open(f"{d}/bench18b.json"))

    def mk(fw, b1, b2, b3, flags):
        opts = []
        for nch in (4, 2):
            r1 = [r for r in b1 if r[1][1] == 256 // nch]
            if r1 and nch in b2:
                p, q = best(r1), best(b2[nch])
                opts.append((p[0] + q[0], p, q))
        _, p, q = min(opts, key=lambda o: o[0])
        f, g = best(fw), best(b3)
        at = dict(fwd=(*f[1][:3], 1), b1=(p[1][0], p[1][1], p[1][2], 1), nprog_per_sm=p[1][3],
                  b2=(*q[1][:3], 1), b2_nps=q[1][3], b3=(*g[1][:3], 1), **flags)
        print("TILES", at, "block sum ms", round(f[0] + p[0] + q[0] + g[0], 3), flush=True)
        return type("U", (fusedup.UPTiles,), {"ref": type("R", (fusedbw.CNXTiles,), at)})
    a = mk([r for r in s1["fwd/tf32"] if r[1][3] == 64], s1["b1/tf32"], {4: s1["b2_nch4/tf32"], 2: s1["b2_nch2/tf32"]},
           s1["b3/any"], {})
    b = mk(s2["fwd/xhbf_sx1"], s1["b1/bf16"], {4: s2["b2_nch4/bf_dw"], 2: s2["b2_nch2/bf_dw"]}, s2["b3/bf_dw"],
           dict(bf=True, bf_dw=True))
    return {"cur": fusedup.UPTiles, "tf32": a, "bf16": b}


def main():
    d, arms = ARGS[0], ARGS[1:] or ["b1", "b4", "b8"]
    print(torch.cuda.get_device_name(), flush=True)
    V = tiles(d)
    for arm in arms:
        torch.manual_seed(0)
        m, opt = build(arm)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "pw_conv2" in n or ".out." in n or "upres.ref" in n:
                    p.add_(0.02 * torch.randn_like(p))
        print(arm, "swapped", fusedbw.swap_train(m), fusedop.swap_train_ops(m), fusedup.swap_upres(m), fusedop.swap_blocks(m))
        ups = [x for x in m.modules() if hasattr(x, "_up_tiles")]

        def use(v):
            for x in ups:
                object.__setattr__(x, "_up_tiles", V[v])
        t = torch.tensor([0.1, 0.4, 0.7, 0.9], device=dev)
        tgt = torch.randn(4, 3, 1080, 1920, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
        g0 = None
        for v in V:
            use(v)
            g, _ = grads(m, 1, t, tgt)
            g = {k: x.clone() for k, x in g.items()}
            if g0 is None:
                g0 = g
            else:
                e = sorted(((g[k] - g0[k]).norm() / (g0[k].norm() + 1e-20)).item() for k in g0)
                print(f"{arm} {v} grads vs cur: median {e[len(e) // 2]:.1e} worst {e[-1]:.1e}", flush=True)
        del g, g0
        step = step_fn(m, opt, torch.Generator(device=dev).manual_seed(0))
        full, nob, mem = ({v: [] for v in V} for _ in range(3))
        for _ in range(5):
            for v in V:
                use(v)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                full[v].append(cuda_time(step, iters=12, warmup=2))
                nob[v].append(cuda_time(lambda: step(False), iters=12, warmup=1))
                mem[v].append(torch.cuda.max_memory_allocated() / 2**30)
        med = lambda x: sorted(x)[len(x) // 2]
        for v in V:
            print("RESULT", arm, v, json.dumps({"step_ms": round(med(full[v]), 2), "fwd_bwd_ms": round(med(nob[v]), 2),
                  "s_epoch": round(med(full[v]) * math.ceil(T / FR) / 1e3, 3), "GiB": round(max(mem[v]), 1),
                  "x_step": round(med(full["cur"]) / med(full[v]), 3)}), flush=True)
        del m, opt, step, ups
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
