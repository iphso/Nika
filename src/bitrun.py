"""Train R0 (nika-well fit.py, unmodified) with some of its operators replaced.

  python bitrun.py --bit '<json>' [--bit_lr_mult 1] [--bit_tau 1] [--bit_opgrad hard] [--bit_surrogate brs]
                   [--fused] <every fit.py argument>
--fused: train with the §12-§14 fused Triton kernels (fusedbw.swap_train + fusedop.swap_train_ops +
         fusedup.swap_upres + fusedop.swap_blocks).
--fused_bf16: --fused, with the §18D bf16 refiner kernels (fusedup.UPTilesBF).

--bit json: {"<site>": {"type": <replacement>, ...kwargs}, ...}
  sites:  dec_dw  every segment decoder's ConvNeXt 7x7 depthwise conv (48 ch)
          ref_dw  the shared refiner's ConvNeXt 7x7 depthwise conv (64 ch)
          dec_act / ref_act   the ConvNeXt MLP GELU (192 / 256 ch, channels-last)
          op_dw   the 3x3 depthwise convs inside every temporal ConvOperator (48 ch)
  types:  bitspatial  BitSpatial(C, ks, N, b, menu)          menu: full | arith | shiftadd | tropical
          bitact      BitAct(C, N, b, menu)
          sparsetap   float control: N learned taps (same selection machinery), float weights, no quantisation
          qdw         conventional control: the same depthwise conv with b-bit fake-quantised input (LSQ-style)
          dw          plain float depthwise conv of another size (ks), e.g. 3
The refiner is built with compile=False whenever anything is replaced (nothing compiles through the ST functions);
use the same flag on the control arm ("--bit '{}' --nocompile_ref") for a like-for-like comparison.
Writes <out>/bitnodes.json (every exported discrete program) and <out>/bitmodel.pt (state_dict) after training,
and checks train-forward == int32 executor on the trained model's real decoder inputs (<out>/bit_equiv.json).
"""
import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import common  # noqa: F401  (sys.path)
import fit
from soap import SOAP
from bitnodes import nodes, select, intops
from bitnodes.select import tap_select, STRound

MENUS = {
    "full": (nodes.BIN_MENU, nodes.UN_MENU),
    "arith": (nodes.ARITH_BIN, nodes.ARITH_UN),
    "shiftadd": (nodes.SHIFTADD_BIN, nodes.SHIFTADD_UN),
    "tropical": (nodes.TROPICAL_BIN, ("id", "neg")),
}


class SparseTap(nn.Module):
    """Float control for BitSpatial: N taps per channel chosen by the same ST categorical, float weights, + bias."""

    def __init__(self, C, ks=7, N=8, seed=0):
        super().__init__()
        self.C, self.ks, self.N = C, ks, N
        ref = nodes.BitSpatial(C, ks=ks, N=N, seed=seed)
        self.tlog = nn.Parameter(ref.tlog.detach().clone())
        self.w = nn.Parameter(torch.randn(C, N) / math.sqrt(N))
        self.bias = nn.Parameter(torch.zeros(C))

    def forward(self, x):
        B, C, H, W = x.shape
        v = tap_select(x.float(), self.tlog, C, self.ks).view(B, C, self.N, H, W)
        return ((v * self.w[None, :, :, None, None]).sum(2) + self.bias[None, :, None, None]).to(x.dtype)


class QuantDW(nn.Module):
    """Conventional control: depthwise conv on a b-bit fake-quantised input (per-channel scale, STE)."""

    def __init__(self, conv, b=8):
        super().__init__()
        self.conv, self.q = conv, nodes._Quant(conv.in_channels, b)

    def forward(self, x):
        q = self.q(x)
        return self.conv((q / torch.exp(self.q.log_inv_s)[None, :, None, None]).to(x.dtype))


def make(spec, C, old, channels_last=False):
    t = spec["type"]
    kw = {k: v for k, v in spec.items() if k != "type"}
    if t == "bitspatial":
        bm, um = MENUS[kw.pop("menu", "full")]
        if "add" not in bm:
            kw.setdefault("init_bin", bm[0])
        return nodes.BitSpatial(C, ks=kw.pop("ks", 7), N=kw.pop("N", 8), b=kw.pop("b", 8), bin_menu=bm, un_menu=um,
                                **kw)
    if t == "bitact":
        bm, um = MENUS[kw.pop("menu", "full")]
        return nodes.BitAct(C, N=kw.pop("N", 4), b=kw.pop("b", 8), bin_menu=bm, un_menu=um,
                            channels_last=channels_last, **kw)
    if t == "sparsetap":
        return SparseTap(C, ks=kw.get("ks", 7), N=kw.get("N", 8))
    if t == "qdw":
        return QuantDW(old, b=kw.get("b", 8))
    if t == "dw":
        ks = kw["ks"]
        return nn.Conv2d(C, C, ks, padding=ks // 2, groups=C)
    raise ValueError(t)


def apply_bits(model, bit, device):
    """Replace the requested sites in place. Returns {site: [modules]} (shared refiner modules appear once)."""
    done = {}
    seen = set()
    for b in model.models:
        up = b.upres
        dec = up.upres if hasattr(up, "upres") else up
        ref = getattr(up, "ref", None)
        cands = {"dec_dw": (dec.convnext, "dw_conv", 48, False), "dec_act": (dec.convnext, "act", 192, True)}
        if ref is not None:
            rc, wd = ref.blocks[0], ref.inp.out_channels
            cands["ref_dw"] = (rc, "dw_conv", wd, False)
            cands["ref_act"] = (rc, "act", 4 * wd, True)
        if "op_dw" in bit:
            for ops in (b.forward_operators, b.backward_operators):
                for op in ops:
                    for seq in (op.operator_head, op.operator_tail):
                        for i, mod in enumerate(seq):
                            if isinstance(mod, nn.Conv2d) and mod.groups > 1:
                                new = make(bit["op_dw"], mod.in_channels, mod).to(device)
                                seq[i] = new
                                done.setdefault("op_dw", []).append(new)
        for site, (parent, attr, C, cl) in cands.items():
            if site not in bit or id(parent) in seen and site.startswith("ref"):
                continue
            old = getattr(parent, attr)
            new = make(bit[site], C, old, channels_last=cl).to(device)
            setattr(parent, attr, new)
            done.setdefault(site, []).append(new)
        if ref is not None:
            seen.add(id(ref.blocks[0]))
    return done


def bit_params(model):
    out = []
    for m in model.modules():
        if isinstance(m, (nodes.BitNodeBase, SparseTap, QuantDW)):
            for n, p in m.named_parameters():
                if isinstance(m, QuantDW) and n.startswith("conv."):
                    continue
                out.append(p)
    return out


class BitSOAP(SOAP):
    """SOAP whose groups may carry lr_mult (applied at step time, so fit.py's schedule writes stay valid)."""

    def step(self, closure=None):
        saved = []
        for g in self.param_groups:
            saved.append(g["lr"])
            g["lr"] = g["lr"] * g.get("lr_mult", 1.0)
        r = super().step(closure)
        for g, lr in zip(self.param_groups, saved):
            g["lr"] = lr
        return r


STATE = {}


def wrap_eval_paper_psnr():
    """§15: add the camera-ready benchmark's PSNR (nb_hook.frame_psnr: per frame, pred clamped to [0, 1], peak 1,
    mean over frames) to every fit.evaluate summary as 'psnr_frame', computed on the same decoded batches (no extra
    decode). Valid for frame-dir videos, which fit loads in [0, 1]."""
    orig = fit.evaluate

    def ev(decode, vid_z, mean, std, names, bs=8, px=None):
        if "train_peak" not in STATE:       # first eval: everything up to here is build + training
            STATE["train_peak"] = [torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30]
            print("bitrun: training peak GiB (allocated, reserved)", STATE["train_peak"], flush=True)
        fr = []
        sd, mu = std[None, :, None, None], mean[None, :, None, None]

        def dec(idx):
            p = decode(idx)
            pr = (p.float() * sd + mu).clamp(0, 1)
            g = vid_z[idx] * sd + mu
            fr.append((10 * torch.log10(1.0 / (pr - g).pow(2).flatten(1).mean(1).clamp_min(1e-10))).cpu())
            return p
        m, pred = orig(dec, vid_z, mean, std, names, bs=bs, px=px)
        f = torch.cat(fr)
        m["summary"]["psnr_frame"] = float(f.mean())
        m["summary"]["psnr_frame_min"] = float(f.min())
        return m, pred
    fit.evaluate = ev


class U8Video:
    """§21: the z-scored video kept as uint8 (3.5 instead of 13.9 GiB for 600 x 1080p) and z-scored per batch.
    Construction checks every frame against fit.py's own float tensor bit for bit, so targets do not change."""

    def __init__(self, v, mean, std):
        self.m, self.s = mean[None, :, None, None], std[None, :, None, None]
        self.k = torch.full((1,), 255.0, device=v.device)       # a tensor: division by a python scalar is x * (1 / 255)
        self.shape, self.device = v.shape, v.device
        self.u = torch.empty(v.shape, dtype=torch.uint8, device=v.device)
        for a in range(0, len(v), 8):
            self.u[a:a + 8] = (v[a:a + 8] * 255.0).round().to(torch.uint8)
            assert torch.equal(self[slice(a, a + 8)], (v[a:a + 8] - self.m) / self.s), f"uint8 video not exact at {a}"

    def __getitem__(self, i):
        return (self.u[i].float() / self.k - self.m) / self.s


FLOAT_VZ = "    vz = (v - mean[None, :, None, None]) / std[None, :, None, None]\n"


def patch_u8_video():
    """fit.main is one function and nika-well is read-only here: rebuild it with only the vz line replaced."""
    import inspect
    src = inspect.getsource(fit.main)
    assert src.count(FLOAT_VZ) == 1, "fit.main changed: vz line not found"
    fit._U8Video = U8Video
    exec(compile(src.replace(FLOAT_VZ, "    vz = _U8Video(v, mean, std)\n"), "fit_main_u8", "exec"), fit.__dict__)


def main():
    argv = sys.argv[1:]

    def pop(flag, default, cast=str):
        if flag in argv:
            i = argv.index(flag)
            v = argv[i + 1]
            del argv[i:i + 2]
            return cast(v)
        return default
    bit = json.loads(pop("--bit", "{}"))
    lr_mult = pop("--bit_lr_mult", 1.0, float)
    select.CFG["tau"] = pop("--bit_tau", 1.0, float)
    select.CFG["operand_grad"] = pop("--bit_opgrad", "hard")
    select.CFG["noise"] = pop("--bit_noise", 0.0, float)
    intops.set_surrogate(pop("--bit_surrogate", "brs"), pop("--bit_B", 10, int))
    nocomp = "--nocompile_ref" in argv
    if nocomp:
        argv.remove("--nocompile_ref")
    fused_bf = "--fused_bf16" in argv      # §18D: bf16 refiner kernels on top of --fused
    if fused_bf:
        argv.remove("--fused_bf16")
        argv += [] if "--fused" in argv else ["--fused"]
    fused = "--fused" in argv              # §13: fused ConvNeXt / RefinedUpres / ConvOperator training kernels
    if fused:
        argv.remove("--fused")
    mem_gib = pop("--mem_gib", 0.0, float)  # §21: the paper benchmark's NB_MEM_GIB cap, for training + eval
    out = argv[argv.index("--out") + 1]
    STATE["mem_gib"] = mem_gib
    STATE["cfg"] = {"bit": bit, "lr_mult": lr_mult, "select": dict(select.CFG), "surrogate": dict(intops.SURROGATE),
                    "nocompile_ref": bool(nocomp or bit), "fused": fused, "fused_bf16": fused_bf}

    orig_build = fit.build_model

    def build(cfg_name, H, W, T, C, device, overrides=None):
        if (bit or nocomp) and overrides and isinstance(overrides.get("scale"), dict) and overrides["scale"].get("refine"):
            r = overrides["scale"]["refine"]
            overrides = dict(overrides, scale=dict(overrides["scale"],
                                                   refine=dict(r if isinstance(r, dict) else {}, compile=False)))
        # §21: without --mem_gib, fit.main holds 3 float copies of the video while z-scoring (41.7 GiB for 600 x 1080p)
        # and drops 2 before this call. Loading's peak is kept apart from build + training + eval.
        STATE["load_peak"] = [torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        print(f"bitrun: mem cap {mem_gib or None} GiB, resident video {torch.cuda.memory_allocated(device) / 2**30:.2f} GiB",
              flush=True)
        m = orig_build(cfg_name, H, W, T, C, device, overrides)
        STATE["sites"] = apply_bits(m, bit, device)
        STATE["model"] = m
        if fused:
            import fusedbw
            import fusedop
            import fusedup
            tl_ = fusedup.UPTilesBF if fused_bf else fusedup.UPTiles
            print("bitrun: fused kernels", tl_.__name__, fusedbw.swap_train(m), fusedop.swap_train_ops(m),
                  fusedup.swap_upres(m, tl_), fusedop.swap_blocks(m), flush=True)
        n_bit = sum(p.numel() for p in bit_params(m))
        print("bitrun:", json.dumps({k: len(v) for k, v in STATE["sites"].items()}), f"bit params {n_bit}",
              f"total {sum(p.numel() for p in m.parameters())}", flush=True)
        return m
    fit.build_model = build

    def soap_factory(groups, lr):
        bp = {id(p) for p in bit_params(STATE["model"])}
        gs = []
        for g in groups:
            ps = [p for p in g["params"] if id(p) not in bp]
            gs.append(dict(g, params=ps))
        bl = [p for p in STATE["model"].parameters() if id(p) in bp]
        if bl:
            gs.append({"params": bl, "lr": lr, "max_precond_dim": 0, "lr_mult": lr_mult})
        return BitSOAP(gs, lr=lr)
    fit.SOAP = soap_factory
    wrap_eval_paper_psnr()

    sys.argv = [sys.argv[0]] + argv
    if mem_gib:                             # the cap covers the whole process, loading included
        torch.cuda.set_per_process_memory_fraction(mem_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory, 0)
        patch_u8_video()
    fit.main()
    mem = {"cap_gib": STATE["mem_gib"], "load_peak_alloc_reserved": STATE.get("load_peak"),
           "first_epoch_peak_alloc_reserved": STATE.get("train_peak"), "alloc_retries": torch.cuda.memory_stats().get("num_alloc_retries"),
           "peak_alloc": torch.cuda.max_memory_allocated() / 2**30,
           "peak_reserved": torch.cuda.max_memory_reserved() / 2**30}
    json.dump(mem, open(os.path.join(out, "mem.json"), "w"))
    print("bitrun: mem", json.dumps(mem), flush=True)
    finish(out)


@torch.no_grad()
def finish(out):
    from bitnodes.exec import execute
    m = STATE["model"]
    progs, eq = {}, {}
    for site, mods in STATE["sites"].items():
        for i, mod in enumerate(mods):
            if isinstance(mod, nodes.BitNodeBase):
                progs[f"{site}.{i}"] = mod.export()
                progs[f"{site}.{i}"]["channels_last"] = bool(getattr(mod, "cl", False))
                progs[f"{site}.{i}"]["usage"] = mod.tree.usage()
    json.dump({"cfg": STATE["cfg"], "programs": progs}, open(os.path.join(out, "bitnodes.json"), "w"))
    torch.save(m.state_dict(), os.path.join(out, "bitmodel.pt"))
    # equivalence on real inputs: hook each BitNode, decode a few frames, compare against the int32 executor
    m.eval()
    caught = {}
    hooks = []
    for site, mods in STATE["sites"].items():
        for i, mod in enumerate(mods):
            if isinstance(mod, nodes.BitNodeBase):
                def hk(mod_, inp, outp, key=f"{site}.{i}"):
                    caught.setdefault(key, (inp[0].detach().clone(), outp.detach().clone()))
                hooks.append(mod.register_forward_hook(hk))
    T = m.total_frames
    dev = m._device
    dec = fit.make_decoder(m)
    for f in (0, T // 3, (2 * T) // 3, T - 1):
        dec(torch.tensor([f], device=dev))
    for h in hooks:
        h.remove()
    for key, (x, y) in caught.items():
        ye = execute(progs[key], x)
        if progs[key].get("channels_last"):
            ye = ye.permute(0, 2, 3, 1)
        d = (ye.to(y.dtype).float() - y.float()).abs().max().item()
        eq[key] = {"max_abs_diff": d, "max_abs": y.float().abs().max().item()}
    json.dump(eq, open(os.path.join(out, "bit_equiv.json"), "w"), indent=1)
    print("bit_equiv:", json.dumps(eq), flush=True)


if __name__ == "__main__":
    main()
