"""§4 deployment benchmark of a trained run: quality and decode time of the COMPILED model.

  python bench04.py <run_dir> [<run_dir> ...] [--video <frame dir>] [--json out.json]

For each run (a bitrun.py output: bitnodes.json + bitmodel.pt):
  quality  fit.evaluate() summary (PSNR etc., same code as training) for
             train    the training-path module (hard-forward BitNodes), fp32 decoder / bf16 refiner as trained
             deploy   every BitSpatial swapped for its compiled (generic table-driven) Triton kernel, whole block under bf16 autocast and
                      torch.compile(mode="max-autotune"); SparseTap -> its compiled table kernel; otherwise stock
                      cuDNN depthwise
             deploy_tdw  (runs with remaining depthwise convs) those convs as the generic Triton dw kernel
  time     ms/frame at bs1 and bs8 (one segment block, median of CUDA-event timings) for every deploy variant.
"""
import argparse
import json
import os

import torch

import common
import fit
import bitrun
from bitnodes import nodes
from bitnodes.deploy import swap_compiled, swap_triton_dw, is_dw, swap_sparse_tap, is_sparse_tap
from prof01 import fp32_complex
from common import cuda_time


def load_run(rd, dev):
    meta = json.load(open(os.path.join(rd, "bitnodes.json")))
    bit = meta["cfg"]["bit"]
    m = common.build_r0(dev, refine={"compile": False})
    bitrun.apply_bits(m, bit, dev)
    sd = torch.load(os.path.join(rd, "bitmodel.pt"), map_location=dev)
    m.load_state_dict(sd)
    m.eval()
    return m, bit


def video(path, dev):
    from well_data import load_trajectory
    vid, names, _ = load_trajectory(path, 0)
    v = torch.from_numpy(vid).to(dev)
    mean, std = v.mean(dim=(0, 2, 3)), v.std(dim=(0, 2, 3)).clamp_min(1e-12)
    vz = (v - mean[None, :, None, None]) / std[None, :, None, None]
    px = (v.min(), (v.max() - v.min()).clamp_min(1e-12))
    return vz, mean, std, names, px


def deployed(m, prec="bf16"):
    """compiled decoder over the whole model (per segment block). prec: bf16 = whole block under bf16 autocast;
    train = no outer autocast (decoder fp32, refiner bf16 by its own autocast, as trained)."""
    fp32_complex(m)
    comp = [torch.compile(b, mode="max-autotune", dynamic=False) for b in m.models]

    def fwd(sid, t):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=prec == "bf16"):
            return comp[sid](t).float()
    return fwd, comp


def profile_block(fn, dev, B=8, top=18):
    t = torch.linspace(0.1, 0.9, B, device=dev)
    for _ in range(3):
        fn(t)
    torch.cuda.synchronize()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as pr:
        for _ in range(5):
            fn(t)
        torch.cuda.synchronize()
    rows = []
    for e in pr.key_averages():
        us = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0)
        if us > 0:
            rows.append((us / 5 / B, e.count // 5, e.key[:90]))
    rows.sort(reverse=True)
    return [{"us_per_frame": round(r[0], 2), "calls": r[1], "kernel": r[2]} for r in rows[:top]]


class Shim:
    """Looks like a MosaicNika to fit.make_decoder but routes segments through fwd(sid, t)."""

    def __init__(self, m, fwd):
        self.segment_ranges, self._device, self.f = m.segment_ranges, m._device, fwd

    def forward_segment(self, sid, t):
        return self.f(sid, t)


def time_block(fn, dev):
    res = {}
    for B in (1, 8):
        t = torch.linspace(0.1, 0.9, B, device=dev)
        res[f"bs{B}_ms_per_frame"] = cuda_time(lambda: fn(t), iters=30, warmup=10) / B
    return res


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--video", default=None, help="frame dir (default: from the run's eval.json)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--prec", default="train,bf16")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--no_tdw", action="store_true")
    ap.add_argument("--variants", default=None, help="comma list overriding the default deploy variants; also "
                    "deploy_cl (model channels_last), fused_bf16 / fused_tf32 (cl + fused ConvNeXt blocks, §6), fusedall_* (+ fused ConvOperators, §7)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    allres = {}
    for rd in a.runs:
        ev = json.load(open(os.path.join(rd, "eval.json")))
        vpath = a.video or ev["info"]["file"]
        vz, mean, std, names, px = video(vpath, dev)
        res = {"run": rd, "train_eval_json": ev["final"]["summary"], "epochs": ev["epochs_done"],
               "s_per_epoch": ev["s_per_epoch"]}
        m, bit = load_run(rd, dev)
        has_bits = any(isinstance(x, nodes.BitNodeBase) for x in m.modules())
        res["train"] = fit.evaluate(fit.make_decoder(m), vz, mean, std, names, px=px)[0]["summary"]
        has_dw = any(is_dw(x) for x in m.modules())
        has_st = any(is_sparse_tap(x) for x in m.modules())
        variants = ["deploy"] + (["deploy_tdw"] if has_dw and not a.no_tdw else [])
        if a.variants:
            variants = a.variants.split(",")
        for var in variants:
            for prec in a.prec.split(","):
                key = f"{var}_{prec}"
                m, _ = load_run(rd, dev)
                res["n_swapped"] = swap_compiled(m) if has_bits else 0
                res["n_swapped_st"] = swap_sparse_tap(m) if has_st else 0
                if var == "deploy_tdw":
                    res["n_swapped_tdw"] = swap_triton_dw(m)
                if var.startswith("fused"):
                    from fused import swap_fused_convnext, swap_split_operators
                    res["n_swapped_fused"] = swap_fused_convnext(m, dot=var.split("_")[1])
                    if var.startswith("fusedall_"):
                        res["n_swapped_fusedop"] = swap_split_operators(m, dot=var.split("_")[1])
                if var == "deploy_cl" or var.startswith("fused"):
                    for cm in m.modules():          # conv weights only (4-D Tucker cores must stay as they are)
                        if isinstance(cm, torch.nn.Conv2d):
                            cm.weight.data = cm.weight.data.contiguous(memory_format=torch.channels_last)
                fwd, comp = deployed(m, prec)
                res[key] = fit.evaluate(fit.make_decoder(Shim(m, fwd)), vz, mean, std, names, px=px)[0]["summary"]
                res[key + "_time"] = time_block(lambda t: fwd(0, t), dev)
                if a.profile:
                    res[key + "_prof"] = profile_block(lambda t: fwd(0, t), dev)
                print(rd, key, json.dumps(res[key + "_time"]), "psnr", res[key].get("psnr"), flush=True)
                if a.profile:
                    for r in res[key + "_prof"]:
                        print(f"    {r['us_per_frame']:8.2f} us/f  x{r['calls']:<3d} {r['kernel']}")
                del comp
                torch._dynamo.reset()
        allres[rd] = res
        print(json.dumps(res), flush=True)
    if a.json:
        json.dump(allres, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
