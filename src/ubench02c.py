"""§2c conventional control with the generic-kernel structure: Triton depthwise ks x ks, one channel per program,
weights as uniform scalar loads (amortised over BLOCK pixels), fp32 accumulate, bf16 in/out. Also fp32 and int8x
-shift-add variants are not needed: this is the "good conventional kernel" the BitNode kernel must beat."""
import json, sys
import torch, triton, triton.language as tl
import torch.nn.functional as F
from common import cuda_time


@triton.jit
def dw_generic(X, Y, Wt, H, W, C, KS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0); c = tl.program_id(1); bi = tl.program_id(2)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    HW = H * W
    inb = offs < HW
    yy = offs // W
    xx = offs - yy * W
    xb = X + (bi * C + c) * HW
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    R: tl.constexpr = KS // 2
    for i in tl.static_range(KS):
        for j in tl.static_range(KS):
            m = inb & (yy + (i - R) >= 0) & (yy + (i - R) < H) & (xx + (j - R) >= 0) & (xx + (j - R) < W)
            t = tl.load(xb + offs + (i - R) * W + (j - R), mask=m, other=0.0).to(tl.float32)
            acc += t * tl.load(Wt + c * KS * KS + i * KS + j)
    tl.store(Y + (bi * C + c) * HW + offs, acc.to(tl.bfloat16), mask=inb)


def run(x, w, ks, block):
    B, C, H, W = x.shape
    y = torch.empty_like(x)
    dw_generic[(triton.cdiv(H * W, block), C, B)](x, y, w, H, W, C, KS=ks, BLOCK=block)
    return y


dev = torch.device("cuda")
rows = []
for C in (48, 64):
    for ks in (3, 7):
        w = (torch.randn(C, 1, ks, ks, device=dev) * 0.05)
        wf = w.reshape(-1).contiguous()
        xc = torch.randn(1, C, 270, 480, device=dev).to(torch.bfloat16)
        err = (run(xc, wf, ks, 512).float() - F.conv2d(xc.float(), w, padding=ks // 2, groups=C)).abs().max().item()
        print(f"C{C} ks{ks} check vs conv2d: max err {err:.3e}")
        for B in (1, 8):
            x = torch.randn(B, C, 270, 480, device=dev).to(torch.bfloat16)
            best = min((cuda_time(lambda: run(x, wf, ks, blk), iters=30, warmup=5), blk) for blk in (256, 512, 1024))
            rows.append({"C": C, "B": B, "ks": ks, "us_per_frame": 1e3 * best[0] / B, "block": best[1]})
            print(f"C{C} B{B} tri_dw{ks}_generic {1e3 * best[0] / B:8.1f} us/frame (block {best[1]})", flush=True)
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "ubench02c.json", "w"), indent=1)
