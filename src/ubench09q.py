"""§9 quick: regs / spills / time of the upres dec kernel for a few tiles (R0 shapes, B=8)."""
import json

import torch

import ubench09 as u
import common
from diag09 import perturb

u.TILES, u.WARPS, u.STAGES = [(4, 16), (8, 16), (4, 32), (2, 32), (4, 8)], (4, 8), (1,)
dev = torch.device("cuda")
m = common.build_r0(dev, refine={"compile": False})
ru = m.models[0].upres
perturb(ru)
for io, p1 in ():
    x = torch.randn(8, 48, 270, 480, device=dev).to(io).contiguous(memory_format=torch.channels_last)
    best, rows = u.sweep_dec(ru, x, p1)
    for r in rows:
        print(json.dumps(dict(io=str(io)[6:], p1=p1, us_f=round(1e3 * r["ms"] / 8, 1), **r)), flush=True)

a = torch.randn(8, 64, 270, 480, device=dev).to(torch.bfloat16).contiguous(memory_format=torch.channels_last)
z = torch.randn(8, 48, 270, 480, device=dev).contiguous(memory_format=torch.channels_last)
best, rows = u.sweep_fin(ru, a, z)
for r in rows:
    print(json.dumps(dict(kernel="fin", us_f=round(1e3 * r["ms"] / 8, 1), **r)), flush=True)
