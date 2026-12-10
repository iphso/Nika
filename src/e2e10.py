"""§10 end-to-end on a trained run: PSNR on a frame subset + compiled decode time, stock vs fused deploys.

  python e2e10.py <run_dir> <frame_dir> [--every 5] [--variants ...]
Variants:
  stock_train / stock_bf16   compiled R0 (decoder fp32 + refiner bf16 / whole block bf16 autocast)
  fused7_train               §7 deploy (fused ConvNeXt blocks + split operators), train precision
  fused9_train               §9: fused upres+refiner (2 kernels) + split operators, train precision
  fused9_bf16                same, whole block bf16 (operators' input 1x1 too)
  fused10_mixed              same, bf16 except the operators' input 1x1 (fp32)
"""
import argparse
import json

import torch

import common  # noqa: F401
from bench04 import load_run, deployed, Shim, time_block
from prec10 import score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("frames")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--variants", default="stock_train,stock_bf16,fused7_train,fused9_train,fused9_bf16,fused10_mixed")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from well_data import load_trajectory
    vid, _, _ = load_trajectory(a.frames, 0)
    v = torch.from_numpy(vid)
    mean, std = v.mean(dim=(0, 2, 3)), v.std(dim=(0, 2, 3)).clamp_min(1e-12)
    px = (v.min(), (v.max() - v.min()).clamp_min(1e-12))
    vz = (v - mean[None, :, None, None]) / std[None, :, None, None]
    del v, vid
    mean, std = mean.to(dev), std.to(dev)
    idx = list(range(0, vz.shape[0], a.every))
    for var in a.variants.split(","):
        m, _ = load_run(a.run, dev)
        kind, prec = var.split("_")
        if kind == "fused7":
            from fused import swap_fused_convnext, swap_split_operators
            swap_fused_convnext(m, dot="bf16")
            swap_split_operators(m, dot="bf16")
            for cm in m.modules():
                if isinstance(cm, torch.nn.Conv2d):
                    cm.weight.data = cm.weight.data.contiguous(memory_format=torch.channels_last)
        elif kind in ("fused9", "fused10"):
            from fused2 import swap_deploy
            swap_deploy(m, dot="bf16", mixed=kind == "fused10")
        fwd, comp = deployed(m, "bf16" if prec in ("bf16", "mixed") else "train")
        psnr = score(Shim(m, fwd), vz, idx, mean, std, px)
        t = time_block(lambda t: fwd(0, t), dev)
        print(json.dumps({"variant": var, "psnr": round(psnr, 4), **{k: round(v, 4) for k, v in t.items()}}),
              flush=True)
        del comp
        torch._dynamo.reset()


if __name__ == "__main__":
    main()
