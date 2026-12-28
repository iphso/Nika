"""§23 post-hoc: PSNR vs file size when only the Tucker cores change precision, big (150 / 120) vs ref (91 / 73).

  python quant23.py <vid> --json out.json      (cluster, checkpoints of §21c / §22)
  python quant23.py --selftest                 (CPU)

Everything but the cores follows §18C's recipe: factors, grids, decoder 8-bit (bpp.quant), operators + refiner + 1-D fp16.
Core quantizers:
  fix<n>  fixed length: n bits per entry, one MSE-optimal step per time slice (fp16)
  ec      one uniform step per core, entropy coded; entries are grouped into 16 classes by a separable
          magnitude model (one fp16 number per rank index), one static table per class
  ecr     ec after an exact change of basis: orthonormal factors, HOSVD rotation (same function, fewer bits)
The real : spectral step ratio follows the measured output sensitivity of each core. Bytes cover the whole model.
psnr_frame (camera-ready metric) on every 5th frame; fp32 is also scored on all frames against the training log."""
import argparse
import json
import math
import sys

import torch

import common  # noqa: F401
from bpp import coded_bytes, quant
from sparsecore import swap_heads

RUNS = common.os.path.join("/scratch/USER/nika_bitnodes/runs")


def is_core(k):
    return k.rsplit(".", 1)[-1] in ("G", "G_real", "G_imag")


def net16(k):
    return "upres.ref." in k or "operators." in k


# ---- core quantizers: G real or complex [t, c, h, w] -> (dequantized, bytes)

def planes(G):
    return torch.stack([G.real, G.imag]) if G.is_complex() else G[None]


def unplanes(P, cplx):
    return torch.complex(P[0], P[1]) if cplx else P[0]


def fix(G, n):
    P = planes(G)
    x = P.transpose(0, 1).flatten(1)                        # one step per time slice, shared by re / im
    L = 2 ** (n - 1)
    sd = x.std(1, keepdim=True).clamp_min(1e-12)
    best, bq = None, None
    for c in torch.linspace(0.3, 6.0, 58).tolist():
        s = (c * sd / L).half().float().clamp_min(6e-8)
        q = ((x / s).floor() + 0.5).clamp(-L + 0.5, L - 0.5) * s       # mid-rise: all 2^n levels used
        e = (q - x).pow(2).sum(1, keepdim=True)
        if best is None:
            best, bq = e, q
        else:
            m = e < best
            best, bq = torch.where(m, e, best), torch.where(m, q, bq)
    return unplanes(bq.view(P.transpose(0, 1).shape).transpose(0, 1), G.is_complex()), math.ceil(x.numel() * n / 8) + 2 * x.shape[0]


def sep_scale(P, it=4):
    """separable model of E[x^2] over [t, c, h, w]: product of per-axis factors (iterative proportional fitting)"""
    E = P.pow(2).mean(0) + 1e-30
    f = [torch.ones(d, device=E.device, dtype=E.dtype) for d in E.shape]
    M = torch.full_like(E, E.mean().item())
    for _ in range(it):
        for a in range(4):
            o = [i for i in range(4) if i != a]
            r = E.sum(o) / M.sum(o).clamp_min(1e-30)
            shp = [1] * 4
            shp[a] = -1
            M = M * r.view(shp)
            f[a] = f[a] * r
    return M.sqrt()


def ec(G, step, dz=0.4):
    """uniform step, rounding offset dz (0.5 = plain rounding), entropy coded"""
    P = planes(G)
    step = float(torch.tensor(step).half())
    q = P.sign() * (P.abs() / step + dz).floor()
    lv = torch.log2(sep_scale(P))
    lo, hi = lv.min(), lv.max()
    cl = ((lv - lo) / (hi - lo + 1e-9) * 16).long().clamp(0, 15)[None].expand_as(P)
    tot = 2 * sum(G.shape) + 2 + 4
    for c in range(16):
        s = q[cl == c]
        if s.numel():
            tot += coded_bytes(s.to(torch.int32).cpu())
    return unplanes(q * step, G.is_complex()), tot


# ---- exact change of basis

def fac(m):
    return m().detach()                                     # column-normalised factor, [D, r]


def set_fac(m, U):
    if m.is_complex:
        m.U_real.copy_(U.real)
        m.U_imag.copy_(U.imag)
    else:
        m.U.copy_(U)


@torch.no_grad()
def rotate(h):
    """h: a Tucker head (UT, UC, UH, UW, G). Orthonormal factors + all-orthogonal core. TuckerFactor renormalises
    columns, which is a no-op on orthonormal ones, and time interpolation is linear in U: the function is unchanged."""
    cplx = hasattr(h, "G_real")
    G = (torch.complex(h.G_real, h.G_imag) if cplx else h.G).detach().to(torch.complex128 if cplx else torch.float64)
    ax = [h.UT, h.UC, h.UH, h.UW]
    Q = []
    for a, m in enumerate(ax):
        U = fac(m).to(G.dtype)
        q, r = torch.linalg.qr(U)
        G = torch.tensordot(r, G, dims=([1], [a])).movedim(0, a)
        Q.append(q)
    for a, m in enumerate(ax):
        X = G.movedim(a, 0).flatten(1)
        _, V = torch.linalg.eigh(X @ X.conj().T)
        V = V.flip(1)
        G = torch.tensordot(V.conj().T, G, dims=([1], [a])).movedim(0, a)
        set_fac(m, (Q[a] @ V).to(torch.complex64 if cplx else torch.float32))
    if cplx:
        h.G_real.copy_(G.real)
        h.G_imag.copy_(G.imag)
    else:
        h.G.copy_(G)


def heads(m):
    b = m.models[0]
    f = lambda h: h.cores[0] if hasattr(h, "cores") else h
    return f(b.real_tucker), f(b.complex_tucker)


def get_G(h):
    return (torch.complex(h.G_real, h.G_imag) if hasattr(h, "G_real") else h.G).detach().clone()


def set_G(h, G):
    if G.is_complex():
        h.G_real.copy_(G.real)
        h.G_imag.copy_(G.imag)
    else:
        h.G.copy_(G)


@torch.no_grad()
def rest_bytes(m, write):
    """quantize everything but the cores in place; bytes"""
    tot = {"factors_grids": 0, "decoder": 0, "nets16": 0}
    for k, p in m.named_parameters():
        if is_core(k):
            continue
        x = p.detach().float()
        g = "nets16" if net16(k) else "decoder" if "upres." in k else "factors_grids"
        if x.ndim > 1 and not net16(k):
            q, dq, ns = quant(x.cpu(), 8)
            tot[g] += coded_bytes(q) + 2 * ns
        else:
            dq = x.half().float()
            tot[g] += 2 * x.numel()
        if write:
            p.copy_(dq.to(p))
    return tot


def load(rd, sparse, dev):
    from fit import build_model
    ev = json.load(open(f"{rd}/eval.json"))
    o = json.loads(json.dumps(ev["info"]["overrides"]))
    o["scale"]["refine"]["compile"] = False
    sh = ev["info"]["shape"]
    m = build_model("xs2", 1080, 1920, sh[0] if sh[0] > 3 else 600, 3, dev, o)
    if sparse:
        swap_heads(m, json.load(open(f"{rd}/sparse.json"))["spec"], dev)
    m.load_state_dict(torch.load(f"{rd}/bitmodel.pt", map_location=dev))
    return m.eval(), ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vid")
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    from fit import make_decoder
    from well_data import load_trajectory
    dev = torch.device("cuda")
    raw, _, _ = load_trajectory(f"{common.UVG}/{a.vid}", 0)
    v = torch.from_numpy(raw)
    T = v.shape[0]
    mean, std = v.mean(dim=(0, 2, 3)).to(dev)[None, :, None, None], v.std(dim=(0, 2, 3)).clamp_min(1e-12).to(dev)[None, :, None, None]
    sub = list(range(0, T, 5))

    @torch.no_grad()
    def score(m, idx=sub):
        """(psnr_frame, mean mse)"""
        dec, ps, ms = make_decoder(m), [], []
        for i in range(0, len(idx), 8):
            ii = idx[i:i + 8]
            p = (dec(torch.tensor(ii, device=dev)).float() * std + mean).clamp(0, 1)
            e = (p - v[ii].to(dev)).pow(2).flatten(1).mean(1).double()
            ps.append(10 * torch.log10(1 / e.clamp_min(1e-10)))
            ms.append(e)
        return float(torch.cat(ps).mean()), float(torch.cat(ms).mean())

    arms = {"ref": (f"{RUNS}/explore21/{a.vid}/seg1_b8bf_c23_t30_s1", False), "big": (f"{RUNS}/explore22/{a.vid}/big_t30_s1", True)}
    res = {}
    for arm, (rd, sp) in arms.items():
        m, ev = load(rd, sp, dev)
        r = {"logged": ev["final"]["summary"]["psnr_frame"], "fp32_all": score(m, list(range(T)))[0], "points": []}
        base, mse0 = score(m)
        r["fp32"] = base
        sd0 = {k: x.clone() for k, x in m.state_dict().items()}
        H = heads(m)

        def point(name, Gq, nb, rb):
            with torch.no_grad():
                for h, G in zip(H, Gq):
                    set_G(h, G)
            ps = score(m)[0]
            r["points"].append({"q": name, "psnr": ps, "core_bytes": sum(nb), "bytes": sum(nb) + sum(rb.values()),
                                "bits_per_entry": [8 * b / planes(G).numel() for b, G in zip(nb, Gq)]})
            print(arm, name, f"{ps:.3f}", f"{r['points'][-1]['bytes'] / 1e6:.3f} MB", [round(x, 2) for x in r["points"][-1]["bits_per_entry"]], flush=True)

        for basis in ("asis", "rot"):
            m.load_state_dict(sd0)
            if basis == "rot":
                for h in H:
                    rotate(h)
                r["fp32_rot"] = score(m)[0]
            G0 = [get_G(h) for h in H]
            # sensitivity: extra mse per unit of noise variance on every entry of one core
            sens = []
            for i, h in enumerate(H):
                eps = 0.05 * planes(G0[i]).std().item()
                g = torch.Generator(device=dev).manual_seed(0)
                N = [torch.randn(G0[i].shape, device=dev, generator=g) * eps for _ in range(2)]
                with torch.no_grad():
                    set_G(h, G0[i] + (torch.complex(*N) if G0[i].is_complex() else N[0]))
                sens.append(max(score(m)[1] - mse0, 1e-12) / eps ** 2)
                with torch.no_grad():
                    set_G(h, G0[i])
            n = [planes(G).numel() for G in G0]
            w = [math.sqrt(n[i] / sens[i]) for i in range(2)]          # Delta_i^2 proportional to n_i / S_i
            r[f"sens_{basis}"] = sens
            rb = rest_bytes(m, True)
            r[f"rest_{basis}"] = rb
            r[f"cores_fp32_{basis}"] = score(m)[0]
            print(arm, basis, "sens", sens, "rest", rb, "cores fp32", r[f"cores_fp32_{basis}"], flush=True)
            if basis == "asis":
                for b in (2, 3, 4, 5, 6, 8):
                    o = [fix(G, b) for G in G0]
                    point(f"fix{b}", [x[0] for x in o], [x[1] for x in o], rb)
            for k in range(-2, 13):                          # target quantization mse = mse0 * 2^(-k/1.5), split evenly by rate theory
                D = mse0 * 2.0 ** (2.5 - k / 1.5)
                lam = math.sqrt(12 * D / sum(sens[i] * w[i] ** 2 for i in range(2)))
                o = [ec(G0[i], lam * w[i]) for i in range(2)]
                point(("ec" if basis == "asis" else "ecr") + f"_{k}", [x[0] for x in o], [x[1] for x in o], rb)
        res[arm] = r
        json.dump(res, open(a.json, "w"), indent=1)
        del m
        torch.cuda.empty_cache()
    print("DONE", a.vid, flush=True)


def selftest():
    from sparsecore import make_head
    torch.manual_seed(0)
    dev, t = "cpu", torch.rand(5)
    for cplx in (False, True):
        g = (lambda t: torch.ones(5, 8, 30, 21)) if cplx else None
        h, _ = make_head({"r": 9}, [4, 30, 40, 22], 1, cplx, g, dev)
        y = h(t)
        c = h.cores[0]
        rotate(c)
        assert ((h(t) - y).norm() / y.norm()) < 1e-4, "rotation changed the function"
        G = torch.randn(3, 30, 60, 50) if not cplx else torch.complex(torch.randn(3, 30, 60, 50), torch.randn(3, 30, 60, 50))
        for n, want in ((2, 0.119), (3, 0.0375), (4, 0.0115)):          # uniform quantizer of a Gaussian, known MSE
            q, b = fix(G, n)
            d = float((planes(q) - planes(G)).pow(2).mean())
            assert abs(d / want - 1) < 0.05, (n, d)
            assert abs(8 * b / planes(G).numel() - n) < 0.01
        q, b = ec(G, 0.5, 0.5)
        d, rate = float((planes(q) - planes(G)).pow(2).mean()), 8 * b / planes(G).numel()
        rd = 0.5 * math.log2(1 / d)                          # entropy-coded uniform = R(D) + ~0.25 bit
        assert 0.2 < rate - rd < 0.35, (rate, rd)
        print("cplx" if cplx else "real", "ec rate", round(rate, 3), "R(D)", round(rd, 3))
    print("SELFTEST PASS")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
