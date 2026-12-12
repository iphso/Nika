"""§12 correctness: TrainConvNeXt fwd/bwd vs eager nika.ConvNeXtBlock (fp32, tf32 off and on)."""
import sys
import torch
import common  # noqa
from nika import ConvNeXtBlock
from fusedbw import TrainConvNeXt, CNXTiles3, CNXTiles4


def rel(a, b):
    return ((a - b).norm() / (b.norm() + 1e-30)).item()


def check(C, B=2, H=37, W=70, seed=0):
    torch.manual_seed(seed)
    blk = ConvNeXtBlock(C)
    with torch.no_grad():
        for p in blk.parameters():
            p.add_(0.2 * torch.randn_like(p))
    x = torch.randn(B, C, H, W, device="cuda").contiguous(memory_format=torch.channels_last)
    gy = torch.randn(B, C, H, W, device="cuda")
    out = {}
    for name, mod, tf in (("ref64", None, False), ("eager_tf32", blk, True), ("fused", TrainConvNeXt(blk), True), ("fused_v3", TrainConvNeXt(blk, CNXTiles3), True),
                         ("fused_v4", TrainConvNeXt(blk, CNXTiles4), True)):
        torch.backends.cuda.matmul.allow_tf32 = tf
        torch.backends.cudnn.allow_tf32 = tf
        if name == "ref64":
            m = ConvNeXtBlock(C).double()
            m.load_state_dict(blk.state_dict())
            xx = x.double().clone().requires_grad_(True)
            y = m(xx); y.backward(gy.double())
            out[name] = [y] + [xx.grad] + [p.grad for p in m.parameters()]
        else:
            blk.zero_grad(set_to_none=True)
            xx = x.clone().requires_grad_(True)
            y = mod(xx); y.backward(gy)
            out[name] = [y] + [xx.grad] + [p.grad for p in blk.parameters()]
    names = ["y", "gx"] + [n for n, _ in blk.named_parameters()]
    print(f"C={C}: rel err vs fp64   (eager tf32 | fused v2 | v3 | v4)")
    for i, n in enumerate(names):
        r = out["ref64"][i].float()
        print(f"   {n:18} {rel(out['eager_tf32'][i].float(), r):.2e} | {rel(out['fused'][i].float(), r):.2e} | "
              f"{rel(out['fused_v3'][i].float(), r):.2e} | {rel(out['fused_v4'][i].float(), r):.2e}")


for C in [int(a) for a in sys.argv[1:]] or [48, 64, 96]:
    check(C)
