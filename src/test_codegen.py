"""Compiled Triton kernel == reference int32 executor == training forward.   python test_codegen.py

For several random (scrambled) BitSpatial programs, including frame-boundary taps and every instruction:
  (1) integer root: compiled with s_out = 1, bias = 0, fp32 output == exec r, bit-exact
  (2) full node: compiled fp32 output vs exec y (max abs diff; fma contraction allowed: <= 1 ulp of |y|)
  (3) training forward (hard) == exec r (already covered by test_bitnodes, repeated on GPU here)
"""
import copy

import torch

from bitnodes.nodes import BitSpatial
from bitnodes.exec import execute
from bitnodes.codegen import compile_spatial, compile_spatial_generic
from test_bitnodes import scramble


def main():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    for trial, (C, ks, N, b, H, W) in enumerate([(16, 7, 8, 8, 37, 53), (48, 7, 8, 8, 64, 96), (8, 3, 4, 6, 9, 11),
                                                 (12, 5, 2, 8, 30, 31), (64, 7, 1, 8, 20, 20)]):
        m = BitSpatial(C, ks=ks, N=N, b=b).to(dev)
        x = torch.randn(3, C, H, W, device=dev) * 1.5
        m(x)
        scramble(m, trial)
        prog = m.export()
        y_ref, r_ref = execute(prog, x, return_int=True)
        # (1) integer root
        p1 = copy.deepcopy(prog)
        p1["s_out"] = [1.0] * C
        p1["bias"] = [0.0] * C
        f1 = compile_spatial(p1, out_dtype=torch.float32)
        r_c = f1(x.contiguous())
        ok1 = torch.equal(r_c, r_ref.float())
        # (2) full node
        f2 = compile_spatial(prog, out_dtype=torch.float32)
        y_c = f2(x.contiguous())
        d2 = (y_c - y_ref).abs().max().item()
        tol = 2 * torch.finfo(torch.float32).eps * max(1.0, y_ref.abs().max().item())
        # (2b) generic table-driven kernel
        fg = compile_spatial_generic(p1, out_dtype=torch.float32)
        okg = torch.equal(fg(x.contiguous()), r_ref.float())
        dg = (compile_spatial_generic(prog, out_dtype=torch.float32)(x.contiguous()) - y_ref).abs().max().item()
        # (3) training forward
        with torch.no_grad():
            r_tr = {}
            h = m.dq.register_forward_hook(lambda mod, i, o: r_tr.setdefault("r", i[0]))
            m(x)
            h.remove()
        ok3 = torch.equal(r_tr["r"].to(torch.int32), r_ref)
        print(f"C{C} ks{ks} N{N} b{b} {H}x{W}: compiled-int exact={ok1} compiled-y maxdiff={d2:.2e} (tol {tol:.1e}) "
              f"train==exec {ok3}; generic-int exact={okg} generic-y maxdiff={dg:.2e}; {f2.n_instr} program instructions")
        assert ok1 and ok3 and okg and d2 <= tol and dg <= tol
    print("ALL OK")


if __name__ == "__main__":
    main()
