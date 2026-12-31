"""§16 spec generator: does refiner depth turn the fused kernels' extra epochs into quality? + a TF32 control.

A. depth: shared refiner with 1 / 2 / 4 ConvNeXt64 blocks (b1 = c0), parameter-matched to c0 (Tucker ranks, §8 rule),
   all trained with --fused at equal wall-clock: 30 and 120 min, seeds 1, 2, ready + jockey.   24 runs, 30 GPU-h train
B. TF32: eager c0 at 240 epochs with --no_tf32, seeds 1, 2, ready + jockey. Epoch-matched to §8's c0_e240 runs (same
   recipe, TF32 on), because fp32 changes the speed as well.                                    4 runs

  python explore16.py > ../runs/specs16.jsonl"""
import json
import sys

from explore08 import ARMS, DATA, match, n_params, overrides
import sitecfg

B = f"{sitecfg.RUNS}/explore16"
VIDS = ("ready", "jockey")
ARMS.update(b1={}, b2={"refine": {"blocks": 2}}, b4={"refine": {"blocks": 4}})


def main():
    target = n_params(overrides("c0"))
    rows = []

    def add(name, vid, o, extra):
        args = ["--bit", "{}", *extra, "--file", f"{DATA}/{vid}", "--config", "xs2", "--overrides", json.dumps(o),
                "--lr", "0.01", "--frames", "16", "--loss", "logmse", "--out", f"{B}/{vid}/{name}"]
        rows.append({"name": f"{vid}/{name}", "args": args})

    for arm in ("b1", "b2", "b4"):
        o, n = match(arm, target)
        print(f"{arm} {n / 1e6:.4f}M ({100 * (n / target - 1):+.2f}%) real {o['real_tucker_ranks']} "
              f"complex {o['complex_tucker_ranks']}", file=sys.stderr)
        for tb in (120, 30):
            for s in (1, 2):
                for vid in VIDS:
                    add(f"{arm}_t{tb}_s{s}", vid, o, ["--fused", "--time_budget", str(tb), "--seed", str(s)])
    for s in (1, 2):
        for vid in VIDS:
            add(f"c0_fp32_e240_s{s}", vid, overrides("c0"), ["--no_tf32", "--epochs", "240", "--seed", str(s)])
    rows.sort(key=lambda r: "_t120_" not in r["name"])
    for r in rows:
        print(sitecfg.dumps(r))


if __name__ == "__main__":
    main()
