"""quick local check + timing of SplitOperator vs eager/compiled ConvOperator (B=1 and 8, fp32 and bf16 io)."""
import itertools, torch, common  # noqa
from common import cuda_time
from nika import ConvOperator
import fused
dev = torch.device("cuda"); torch.manual_seed(0)
op = ConvOperator(18, 9, 48, device=dev).eval()
with torch.no_grad():
    for p in list(op.operator_tail.parameters()) + list(op.t_modulator.parameters()):
        p.normal_(0, 0.05)
so = fused.SplitOperator(op)
comp = torch.compile(op, mode="max-autotune-no-cudagraphs", dynamic=False)
cso = torch.compile(so, mode="max-autotune-no-cudagraphs", dynamic=False)
for B in (1, 8):
    x = torch.randn(B, 18, 270, 480, device=dev).contiguous(memory_format=torch.channels_last)
    t = torch.rand(B, device=dev)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        ref = op(x, t)
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        e = lambda y: round(((y.float() - ref).abs().max() / ref.std()).item(), 5)
        us = lambda f: round(1e3 * cuda_time(f, iters=20) / B, 1)
        print(B, "compiled_fp32", us(lambda: comp(x, t)), e(comp(x, t)))
        print(B, "split_fp32   ", us(lambda: cso(x, t)), e(cso(x, t)))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            print(B, "compiled_bf16", us(lambda: comp(x, t)), e(comp(x, t)))
            print(B, "split_bf16   ", us(lambda: cso(x, t)), e(cso(x, t)))
        a = torch.nn.functional.gelu(so.inp(x)); gb = so.t_modulator(so.encoding(t)).float().view(B, 2, -1)
        for dt in ():
            d = fused._REG[so.h1]; ac = a.to(dt)
            for th, tw, nw in itertools.product((4, 8), (16, 32), (4, 8)):
                d.tiles[dt] = (th, tw, nw)
                print("   dwmlp1", dt, (th, tw, nw), us(lambda: d(ac, gb)), d.last.n_regs, d.last.n_spills)
