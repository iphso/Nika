"""§9 quick: dec kernel tiles at decoder width 96 (CP 128), B=8."""
import json
import torch
import ubench09 as u
import common
from diag09 import perturb

u.TILES, u.WARPS, u.STAGES = [(2, 16), (2, 8), (4, 8), (1, 32), (4, 16)], (4, 8), (1,)
dev = torch.device("cuda")
m = common.build_r0(dev, overrides={"conv_hidden": 96}, refine={"compile": False})
ru = m.models[0].upres
perturb(ru)
for io, p1 in ((torch.float32, "tf32"), (torch.float32, "bf16"), (torch.bfloat16, "bf16")):
    x = torch.randn(8, 96, 270, 480, device=dev).to(io).contiguous(memory_format=torch.channels_last)
    best, rows = u.sweep_dec(ru, x, p1)
    for r in rows:
        print(json.dumps(dict(io=str(io)[6:], p1=p1, us_f=round(1e3 * r["ms"] / 8, 1), **r)), flush=True)
