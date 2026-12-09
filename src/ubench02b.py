"""§2b generic (table-driven) BitSpatial kernel vs cuDNN depthwise and copy, decoder shapes. python ubench02b.py"""
import json
import sys

import torch
import torch.nn.functional as F

from bitnodes.nodes import BitSpatial
from bitnodes.codegen import compile_spatial_generic
from common import cuda_time
from test_bitnodes import scramble

dev = torch.device("cuda")
rows = []
for C in (48, 64):
    xs = torch.randn(1, C, 270, 480, device=dev)
    wt = torch.randn(C, 1, 7, 7, device=dev) * 0.05
    for B in (1, 8):
        x = torch.randn(B, C, 270, 480, device=dev).to(torch.bfloat16)
        cand = {"copy": lambda: x.clone(),
                "cudnn_dw7": lambda: F.conv2d(x, wt.to(x.dtype), padding=3, groups=C)}
        for N in (1, 2, 4, 8, 16):
            m = BitSpatial(C, ks=7, N=N).to(dev)
            m(xs)
            for kind in ("add", "rand"):
                if kind == "rand":
                    scramble(m, N)
                prog = m.export()
                for blk in (256, 512, 1024):
                    cand[f"gen_N{N}_{kind}_b{blk}"] = (lambda f=compile_spatial_generic(prog, block=blk): f(x))
        for name, fn in cand.items():
            ms = cuda_time(fn, iters=30, warmup=5)
            rows.append({"C": C, "B": B, "kernel": name, "us_per_frame": 1e3 * ms / B,
                         "GBps": 4 * x.numel() / (ms * 1e-3) / 1e9})
            print(f"C{C} B{B} {name:22s} {1e3 * ms / B:8.1f} us/frame {rows[-1]['GBps']:7.0f} GB/s", flush=True)
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "ubench02b.json", "w"), indent=1)
