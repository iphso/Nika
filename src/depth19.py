"""§19 spec generator: refiner depth with the bf16 kernels at the paper's 30-minute budget, all 7 UVG videos.

b4bf / b8bf = §16-18's b4 / b8 trained with --fused_bf16; seed 1, curve evals every 1.5 training minutes, so every argument
matches §15's c0f (= b1, 7 videos, already run) except the refiner depth, the matched Tucker ranks and the refiner kernels.

  python depth19.py > ../runs/specs19.jsonl"""
import json

import depth17
from depth17 import DATA, OTHERS, RESTAGED, VOL
from explore08 import match, n_params, overrides
import sitecfg

B = f"{sitecfg.RUNS}/explore19"


def main():
    target = n_params(overrides("c0"))
    for arm in ("b8", "b4"):
        o = match(arm, target)[0]
        for v in ("ready", "jockey") + OTHERS:
            name = f"{v}/{arm}bf_t30_s1"
            args = ["--bit", "{}", "--fused_bf16", "--file", f"{VOL if v in RESTAGED else DATA}/{v}", "--config", "xs2",
                    "--overrides", json.dumps(o), "--lr", "0.01", "--frames", "16", "--time_budget", "30", "--eval_frac", "0.05",
                    "--loss", "logmse", "--seed", "1", "--out", f"{B}/{name}"]
            print(sitecfg.dumps({"name": name, "args": args}))


if __name__ == "__main__":
    main()
