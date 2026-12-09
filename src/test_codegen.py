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
    deploy_controls()
    print("ALL OK")


def deploy_controls():
    """Generic dw kernel vs nn.Conv2d and compiled SparseTap vs the training module (fp32 out, fp32 accumulate)."""
    import torch.nn as nn
    import bitrun
    from bitnodes.deploy import compile_dw_generic, compile_sparse_tap
    dev = torch.device("cuda")
    torch.manual_seed(3)
    for C, H, W in ((48, 37, 61), (64, 270, 480)):
        x = torch.randn(2, C, H, W, device=dev)
        for ks in (3, 7):
            conv = nn.Conv2d(C, C, ks, padding=ks // 2, groups=C).to(dev)
            with torch.no_grad():
                ref = torch.nn.functional.conv2d(x, conv.weight, conv.bias, padding=ks // 2, groups=C)
            d = (compile_dw_generic(conv.weight, conv.bias, out_dtype=torch.float32)(x) - ref).abs().max().item()
            print(f"dw_generic C{C} ks{ks} {H}x{W}: maxdiff {d:.2e}")
            assert d < 1e-4
        st = bitrun.SparseTap(C, ks=7, N=8).to(dev)
        with torch.no_grad():
            st.tlog.add_(torch.randn_like(st.tlog) * 3)
            ref = st(x)
        d = (compile_sparse_tap(st, out_dtype=torch.float32)(x) - ref).abs().max().item()
        print(f"sparse_tap C{C} {H}x{W}: maxdiff vs training module {d:.2e}")
        assert d < 1e-4


if __name__ == "__main__":
    main()
