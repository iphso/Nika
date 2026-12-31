"""§13 spec generator: stock c0 trained with the fused training kernels (bitrun --fused) at the §11 wall-clock
budgets, seeds and videos, so the PSNR-at-equal-training-time comparison with §11's eager c0 is direct.

  python explore13.py > ../runs/specs13.jsonl
"""
import json

from explore08 import DATA, overrides
import sitecfg

B = f"{sitecfg.RUNS}/explore13"


def main():
    o = overrides("c0")
    rows = []
    for tb, seed in [(tb, s) for tb in (15, 30, 60) for s in (1, 2)] + [(120, 1)]:
        for vid in ("ready", "jockey"):
            args = ["--bit", "{}", "--fused", "--file", f"{DATA}/{vid}", "--config", "xs2", "--overrides", json.dumps(o),
                    "--lr", "0.01", "--frames", "16", "--time_budget", str(tb), "--loss", "logmse",
                    "--seed", str(seed), "--out", f"{B}/{vid}/c0f_t{tb}_s{seed}"]
            rows.append({"name": f"{vid}/c0f_t{tb}_s{seed}", "tb": tb, "args": args})
    rows.sort(key=lambda r: -r["tb"])
    for r in rows:
        print(sitecfg.dumps(r))


if __name__ == "__main__":
    main()
