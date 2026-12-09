"""§5 kernel headroom in the layout the compiled decoder actually uses (channels_last / NHWC, bf16).

The §4 profile showed inductor running the 7x7 depthwise convs as cuDNN NHWC kernels (~25 us/frame per call at
C48 270x480 bf16), far faster than the NCHW cuDNN kernel §2 compared against. Here, per frame at bs8:
  copy             NHWC tensor copy (bandwidth floor of any operator reading x and writing y)
  cudnn dw7/dw3    F.conv2d on channels_last bf16 (what inductor dispatches)
  tri dw7/dw3      Triton NHWC depthwise, BLOCK_P pixels x all C per program
  tri st N         Triton NHWC learned sparse taps (per-channel offsets + float weights), N = 1, 4, 8
Each Triton kernel is checked against F.conv2d with the equivalent dense depthwise weight.
"""
import json
import sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from common import cuda_time


@triton.jit
def st_nhwc(X, Y, TI, TW, Bs, H, W, C: tl.constexpr, CP: tl.constexpr, N: tl.constexpr, BLOCK_P: tl.constexpr):
    """x, y [B, H, W, C] contiguous. TI [C, N, 2] int32 offsets, TW [C, N] fp32 weights, Bs [C]."""
    pid = tl.program_id(0)
    bi = tl.program_id(1)
    p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    c = tl.arange(0, CP)
    HW = H * W
    pin = p < HW
    cin = c < C
    yy = p // W
    xx = p - yy * W
    base = bi.to(tl.int64) * HW * C
    acc = tl.zeros([BLOCK_P, CP], dtype=tl.float32) + tl.load(Bs + c, mask=cin, other=0.0)[None, :]
    for n in tl.static_range(N):
        dy = tl.load(TI + (c * N + n) * 2, mask=cin, other=0)
        dx = tl.load(TI + (c * N + n) * 2 + 1, mask=cin, other=0)
        w = tl.load(TW + c * N + n, mask=cin, other=0.0)
        sy = yy[:, None] + dy[None, :]
        sx = xx[:, None] + dx[None, :]
        m = pin[:, None] & cin[None, :] & (sy >= 0) & (sy < H) & (sx >= 0) & (sx < W)
        t = tl.load(X + base + (sy * W + sx) * C + c[None, :], mask=m, other=0.0).to(tl.float32)
        acc += t * w[None, :]
    tl.store(Y + base + p[:, None] * C + c[None, :], acc.to(tl.bfloat16), mask=pin[:, None] & cin[None, :])


def st_run(x, ti, tw, bs, block_p):
    B, C, H, W = x.shape                      # x channels_last
    y = torch.empty_like(x)
    N = tw.shape[1]
    st_nhwc[(triton.cdiv(H * W, block_p), B)](x, y, ti, tw, bs, H, W, C=C, CP=triton.next_power_of_2(C), N=N,
                                              BLOCK_P=block_p)
    return y


def dense_tables(w):
    """dense depthwise weight [C,1,k,k] -> taps tables covering every position (the Triton dense dw)."""
    C, _, k, _ = w.shape
    ii, jj = torch.meshgrid(torch.arange(k), torch.arange(k), indexing="ij")
    off = torch.stack([ii.reshape(-1) - k // 2, jj.reshape(-1) - k // 2], -1)
    ti = off[None].expand(C, k * k, 2).to(torch.int32).contiguous().to(w.device)
    tw = w.reshape(C, k * k).float().contiguous()
    return ti, tw


def main():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    rows = []
    H, W = 270, 480
    for C in (48, 64):
        bs = torch.randn(C, device=dev)
        for B in (1, 8):
            x = torch.randn(B, C, H, W, device=dev).to(torch.bfloat16).contiguous(memory_format=torch.channels_last)

            def rec(name, fn, check=None):
                ms = cuda_time(fn, iters=30, warmup=5)
                r = {"C": C, "B": B, "op": name, "us_per_frame": round(1e3 * ms / B, 2)}
                if check is not None:
                    r["maxerr"] = check
                rows.append(r)
                print(json.dumps(r), flush=True)

            rec("copy", lambda: x.clone())
            for k in (7, 3):
                wd = torch.randn(C, 1, k, k, device=dev) * 0.1
                wb = wd.to(torch.bfloat16)
                rec(f"cudnn_dw{k}", lambda: F.conv2d(x, wb, bs.to(torch.bfloat16), padding=k // 2, groups=C))
                ti, tw = dense_tables(wb.float())
                ref = F.conv2d(x.float(), wb.float(), bs, padding=k // 2, groups=C)
                best = None
                for bp in (16, 32, 64, 128):
                    err = (st_run(x, ti, tw, bs, bp).float() - ref).abs().max().item()
                    ms = cuda_time(lambda: st_run(x, ti, tw, bs, bp), iters=30, warmup=5)
                    if best is None or ms < best[0]:
                        best = (ms, bp, err)
                rows.append({"C": C, "B": B, "op": f"tri_dw{k}", "us_per_frame": round(1e3 * best[0] / B, 2),
                             "block_p": best[1], "maxerr": best[2]})
                print(json.dumps(rows[-1]), flush=True)
            for N in (1, 4, 8):
                ti = torch.randint(-3, 4, (C, N, 2), device=dev, dtype=torch.int32)
                tw = torch.randn(C, N, device=dev)
                # dense equivalent for the check
                wd = torch.zeros(C, 1, 7, 7, device=dev)
                for c in range(C):
                    for n in range(N):
                        wd[c, 0, ti[c, n, 0] + 3, ti[c, n, 1] + 3] += tw[c, n]
                ref = F.conv2d(x.float(), wd, bs, padding=3, groups=C)
                best = None
                for bp in (16, 32, 64, 128):
                    err = (st_run(x, ti, tw, bs, bp).float() - ref).abs().max().item()
                    ms = cuda_time(lambda: st_run(x, ti, tw, bs, bp), iters=30, warmup=5)
                    if best is None or ms < best[0]:
                        best = (ms, bp, err)
                rows.append({"C": C, "B": B, "op": f"tri_st{N}", "us_per_frame": round(1e3 * best[0] / B, 2),
                             "block_p": best[1], "maxerr": best[2]})
                print(json.dumps(rows[-1]), flush=True)
    json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "ubench05.json", "w"), indent=1)


if __name__ == "__main__":
    main()
