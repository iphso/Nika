"""§8 spec generator: spend the decode time freed by fusion (§6-§7) on a bigger decoder, and train longer.

Every arm is parameter-matched to R0 (bitrate-neutral): decoder/refiner params come out of the Tucker ranks
(real:complex ratio kept, +-1%), the nika-well §45 convention. Arms:
   c0    R0 (conv_hidden 48, op_hdim 48, refiner w64 x1)
   h96   segment-decoder width 96 (project_in / ConvNeXt96 / project_out)
   o96   ConvOperator hidden 96
   r2    shared refiner with 2 ConvNeXt64 blocks
   big   h96 + o96 + r2
Epoch-matched at E1 (seeds 1, 2) and c0 / big also at E2 (seed 1) for the train-longer axis. logmse, lr 0.01,
16 frames/step, Ready + Jockey (same recipe as §3 so c0 at 80 epochs = explore03/c0).

  python explore08.py [E1 E2] > ../runs/specs08.jsonl      (prints the param match on stderr)
"""
import contextlib
import io
import json
import sys

from common import R0_OVERRIDES

E1 = int(sys.argv[1]) if len(sys.argv) > 1 else 240
E2 = int(sys.argv[2]) if len(sys.argv) > 2 else 480
B = "/scratch/USER/nika_bitnodes/runs/explore08"
DATA = "/scratch/USER/nerv_bench/data/uvg"
REF = R0_OVERRIDES["scale"]["refine"]
ARMS = {
    "c0": {},
    "h96": {"conv_hidden": 96},
    "o96": {"op_hdim": 96},
    "r2": {"refine": {"blocks": 2}},
    "big": {"conv_hidden": 96, "op_hdim": 96, "refine": {"blocks": 2}},
}
_PC = {}


def n_params(o):
    key = json.dumps(o, sort_keys=True)
    if key not in _PC:
        from fit import build_model
        oo = json.loads(key)
        oo["scale"]["refine"] = dict(oo["scale"]["refine"], compile=False)
        with contextlib.redirect_stdout(io.StringIO()):
            m = build_model("xs2", 1080, 1920, 600, 3, "cpu", oo)
        _PC[key] = sum(p.numel() for p in m.parameters())
    return _PC[key]


def overrides(arm):
    o = json.loads(json.dumps(R0_OVERRIDES))
    a = dict(ARMS[arm])
    if "refine" in a:
        o["scale"]["refine"] = dict(REF, **a.pop("refine"))
    o.update(a)
    return o


def match(arm, target):
    o0 = overrides(arm)
    if arm == "c0":
        return o0, n_params(o0)
    r0, c0 = o0["real_tucker_ranks"][1], o0["complex_tucker_ranks"][1]
    best = None
    for r in range(r0 - 12, r0 + 1):
        for c in range(c0 - 12, c0 + 1):
            if abs(r / c - r0 / c0) > 0.06:
                continue
            o = json.loads(json.dumps(o0))
            o["real_tucker_ranks"], o["complex_tucker_ranks"] = [3, r, r, r], [3, c, c, c]
            n = n_params(o)
            if abs(n / target - 1) <= 0.01 and (best is None or abs(n - target) < abs(best[1] - target)):
                best = (o, n)
    assert best, arm
    return best


def main():
    target = n_params(overrides("c0"))
    rows = []
    for arm in ARMS:
        o, n = match(arm, target)
        print(f"{arm:4} {n / 1e6:.4f}M ({100 * (n / target - 1):+.2f}%) real {o['real_tucker_ranks']} "
              f"complex {o['complex_tucker_ranks']}", file=sys.stderr)
        runs = [(E1, 1), (E1, 2)] + ([(E2, 1)] if arm in ("c0", "big") else [])
        for ep, seed in runs:
            for vid in ("ready", "jockey"):
                args = ["--bit", "{}", "--file", f"{DATA}/{vid}", "--config", "xs2", "--overrides", json.dumps(o),
                        "--lr", "0.01", "--frames", "16", "--epochs", str(ep), "--loss", "logmse", "--seed",
                        str(seed), "--out", f"{B}/{vid}/{arm}_e{ep}_s{seed}"]
                rows.append({"name": f"{vid}/{arm}_e{ep}_s{seed}", "args": args})
    # longest first so the array tail is short
    rows.sort(key=lambda r: -int(r["args"][r["args"].index("--epochs") + 1]) * (2 if "big" in r["name"] else 1))
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
