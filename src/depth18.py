"""§18 spec generator: 8 refiner blocks on the other UVG videos, and how long a run must be before depth pays.

A. b8 on beauty, bosphorus, honey, shake, yacht, 120 min, seed 1 (5 runs; vs §17's b1 / b4)
B. ready + jockey, seeds 1, 2: b1 / b4 / b8 at 60 min (12 runs) and b8 at 30 min (4 runs; vs §16's 30-min b1 / b4)
All --fused, same recipe as §16-17.

  python depth18.py > ../runs/specs18.jsonl"""
import json

import depth17  # noqa: F401  (registers b8)
from depth17 import DATA, OTHERS, RESTAGED, VOL
from explore08 import match, n_params, overrides
import sitecfg

B = f"{sitecfg.RUNS}/explore18"


def main():
    target = n_params(overrides("c0"))
    ov = {a: match(a, target)[0] for a in ("b1", "b4", "b8")}
    runs = [("b8", v, 120, 1) for v in OTHERS]
    runs += [(a, v, 60, s) for s in (1, 2) for a in ("b8", "b4", "b1") for v in ("ready", "jockey")]
    runs += [("b8", v, 30, s) for s in (1, 2) for v in ("ready", "jockey")]
    for arm, vid, tb, s in runs:
        name = f"{vid}/{arm}_t{tb}_s{s}"
        args = ["--bit", "{}", "--fused", "--time_budget", str(tb), "--seed", str(s),
                "--file", f"{VOL if vid in RESTAGED else DATA}/{vid}", "--config", "xs2", "--overrides", json.dumps(ov[arm]),
                "--lr", "0.01", "--frames", "16", "--loss", "logmse", "--out", f"{B}/{name}"]
        print(sitecfg.dumps({"name": name, "args": args}))


if __name__ == "__main__":
    main()
