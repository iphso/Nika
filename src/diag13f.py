"""§13 diagnostics: regs/spills of the §12 ConvNeXt training kernels at their default tiles."""
import torch
import common  # noqa
from nika import ConvNeXtBlock
import fusedbw
torch.backends.cuda.matmul.allow_tf32 = True
for C in (48, 64):
    blk = ConvNeXtBlock(C)
    m = fusedbw.TrainConvNeXt(blk)
    x = torch.randn(2, C, 64, 96, device="cuda").contiguous(memory_format=torch.channels_last).requires_grad_(True)
    m(x).sum().backward()
    for k in ("_cnx_fwd", "_cnx_b1", "_cnx_b2", "_cnx_b3"):
        for key, ck in getattr(fusedbw, k).device_caches[0][0].items():
            print(f"C={C} {k}: regs {ck.n_regs} spills {ck.n_spills} smem {ck.metadata.shared}")
        getattr(fusedbw, k).device_caches[0][0].clear()
