"""§17 spec generator: is 4 refiner blocks the limit, and does b4's gain hold on the other UVG videos?

A. b8: 8 ConvNeXt64 refiner blocks, parameter-matched to c0, 120 min, seeds 1, 2, ready + jockey (4 runs; vs §16's b4 / b1)
B. b1 and b4 on the other five UVG videos, 120 min, seed 1 (10 runs)
All --fused, same recipe as §16.

  python depth17.py > ../runs/specs17.jsonl"""
import json
import sys

import explore16  # noqa: F401  (registers b1 / b2 / b4)
from explore08 import ARMS, DATA, match, n_params, overrides

# as in explore15.py (not imported: nika-well has a module of the same name that shadows it)
VOL, RESTAGED = "/work/GROUP/nika_bitnodes/data/uvg", ("beauty", "honey", "shake")
B = "/scratch/USER/nika_bitnodes/runs/explore17"
ARMS.update(b8={"refine": {"blocks": 8}})
OTHERS = ("beauty", "bosphorus", "honey", "shake", "yacht")


def main():
    target = n_params(overrides("c0"))
    ov = {}
    for arm in ("b1", "b4", "b8"):
        ov[arm], n = match(arm, target)
        o = ov[arm]
        print(f"{arm} {n / 1e6:.4f}M ({100 * (n / target - 1):+.2f}%) real {o['real_tucker_ranks']} "
              f"complex {o['complex_tucker_ranks']}", file=sys.stderr)
    runs = [("b8", v, s) for s in (1, 2) for v in ("ready", "jockey")] + [(a, v, 1) for v in OTHERS for a in ("b4", "b1")]
    for arm, vid, s in runs:
        name = f"{vid}/{arm}_t120_s{s}"
        args = ["--bit", "{}", "--fused", "--time_budget", "120", "--seed", str(s),
                "--file", f"{VOL if vid in RESTAGED else DATA}/{vid}", "--config", "xs2", "--overrides", json.dumps(ov[arm]),
                "--lr", "0.01", "--frames", "16", "--loss", "logmse", "--out", f"{B}/{name}"]
        print(json.dumps({"name": name, "args": args}))


if __name__ == "__main__":
    main()
