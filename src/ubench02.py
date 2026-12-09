"""§2 Spatial-operator kernel benchmark on decoder shapes (no training).   python ubench02.py [--out f.json]

Input bf16 [B, C, 270, 480], output bf16, C in {48 (decoder), 64 (refiner)}, B in {1, 8}. Kernels:
  copy            read + write the tensor (memory floor)
  cudnn_dw7       F.conv2d depthwise 7x7, bf16 (what inductor calls in R0)
  cudnn_dw3       same, 3x3
  tri_dw7_load    Triton dw 7x7, fp32 accumulate, weights loaded (generic kernel)
  tri_dw7_spec    Triton dw 7x7, weights as literals (specialised / constant-folded)
  tri_dw3_spec    Triton dw 3x3, literals
  tri_dw7_shift   Triton dw 7x7 with power-of-two weights (shift-add control)
  bit_N{n}_{add|rand}   compiled BitSpatial, N taps; "add" = the init program (sum of N taps), "rand" = scrambled
                  programs using the whole instruction menu (bitwise ops, masks, constants)
Each kernel at BLOCK in {256, 512, 1024}, best reported (ms per frame and effective GB/s on in+out bytes).
"""
import argparse
import json

import torch
import torch.nn.functional as F

from bitnodes.nodes import BitSpatial
from bitnodes.codegen import compile_spatial, compile_dwconv
from common import cuda_time
from test_bitnodes import scramble


def best(fn_by_block, iters=30):
    res = {}
    for blk, fn in fn_by_block.items():
        try:
            res[blk] = cuda_time(fn, iters=iters, warmup=5)
        except Exception as e:  # noqa: BLE001
            res[blk] = float("inf")
            print("   err", blk, repr(e)[:200])
    k = min(res, key=res.get)
    return res[k], k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ubench02.json")
    ap.add_argument("--H", type=int, default=270)
    ap.add_argument("--W", type=int, default=480)
    a = ap.parse_args()
    dev = torch.device("cuda")
    out = {"gpu": torch.cuda.get_device_name(dev), "rows": []}
    torch.manual_seed(0)
    for C in (48, 64):
        wt = torch.randn(C, 1, 7, 7, device=dev) * 0.05
        bs = torch.randn(C, device=dev) * 0.01
        w3 = torch.randn(C, 1, 3, 3, device=dev) * 0.1
        xs = torch.randn(1, C, a.H, a.W, device=dev)
        # sanity: specialised Triton dw == conv2d (fp32)
        f = compile_dwconv(wt, bs, out_dtype=torch.float32)
        ref = F.conv2d(xs, wt, bs, padding=3, groups=C)
        err = (f(xs) - ref).abs().max().item()
        print(f"C{C}: tri_dw7_spec vs conv2d fp32 max err {err:.2e}")
        progs = {}
        for N in (1, 2, 4, 8, 16):
            m = BitSpatial(C, ks=7, N=N).to(dev)
            m(xs)
            progs[f"bit_N{N}_add"] = m.export()
            scramble(m, N)
            progs[f"bit_N{N}_rand"] = m.export()
        for B in (1, 8):
            x = torch.randn(B, C, a.H, a.W, device=dev).to(torch.bfloat16)
            nbytes = 2 * x.numel() * 2
            kern = {}
            kern["copy"] = {0: (lambda x=x: x.clone())}
            kern["cudnn_dw7"] = {0: (lambda x=x: F.conv2d(x, wt.to(x.dtype), bs.to(x.dtype), padding=3, groups=C))}
            kern["cudnn_dw3"] = {0: (lambda x=x: F.conv2d(x, w3.to(x.dtype), bs.to(x.dtype), padding=1, groups=C))}
            for blk in (256, 512, 1024):
                for name, fn in [("tri_dw7_load", compile_dwconv(wt, bs, specialize=False, block=blk)),
                                 ("tri_dw7_spec", compile_dwconv(wt, bs, block=blk)),
                                 ("tri_dw3_spec", compile_dwconv(w3, bs, block=blk)),
                                 ("tri_dw7_shift", compile_dwconv(wt, bs, shiftadd=True, block=blk))]:
                    kern.setdefault(name, {})[blk] = (lambda fn=fn, x=x: fn(x))
                for name, prog in progs.items():
                    fn = compile_spatial(prog, block=blk)
                    kern.setdefault(name, {})[blk] = (lambda fn=fn, x=x: fn(x))
            for name, fns in kern.items():
                ms, blk = best(fns)
                row = {"C": C, "B": B, "kernel": name, "ms_per_frame": ms / B, "block": blk,
                       "GBps": nbytes / (ms * 1e-3) / 1e9}
                out["rows"].append(row)
                print(f"C{C} B{B} {name:16s} {ms / B * 1e3:8.1f} us/frame  {row['GBps']:7.0f} GB/s  (block {blk})",
                      flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
