"""§11 spec generator: the PSNR / training-time Pareto frontier.

§8 compared arms at equal epochs, which favours the slower (bigger) arms. Here every run gets the same
wall-clock training budget via fit.py --time_budget (warmup + cosine on elapsed/budget, eval time excluded),
so a slower arm simply sees fewer epochs. All arms param-matched to R0 exactly as in §8 (explore08.match).
   arms     c0, h96, r2, big        (o96 dropped: no time-matched gain in §8)
   budgets  15, 30, 60 min, seeds 1, 2;  plus 120 min seed 1 for c0 and big
   videos   ready, jockey;  lr 0.01, logmse, 16 frames/step (as §8)

  python explore11.py > ../runs/specs11.jsonl
"""
import json
import sys

from explore08 import DATA, match, n_params, overrides
import sitecfg

B = f"{sitecfg.RUNS}/explore11"
ARMS = ["c0", "h96", "r2", "big"]


def main():
    target = n_params(overrides("c0"))
    rows = []
    for arm in ARMS:
        o, n = match(arm, target)
        print(f"{arm:4} {n / 1e6:.4f}M ({100 * (n / target - 1):+.2f}%)", file=sys.stderr)
        runs = [(tb, s) for tb in (15, 30, 60) for s in (1, 2)] + ([(120, 1)] if arm in ("c0", "big") else [])
        for tb, seed in runs:
            for vid in ("ready", "jockey"):
                args = ["--bit", "{}", "--file", f"{DATA}/{vid}", "--config", "xs2", "--overrides", json.dumps(o),
                        "--lr", "0.01", "--frames", "16", "--time_budget", str(tb), "--loss", "logmse",
                        "--seed", str(seed), "--out", f"{B}/{vid}/{arm}_t{tb}_s{seed}"]
                rows.append({"name": f"{vid}/{arm}_t{tb}_s{seed}", "tb": tb, "args": args})
    rows.sort(key=lambda r: -r["tb"])
    for r in rows:
        print(sitecfg.dumps(r))


if __name__ == "__main__":
    main()
