"""§15 spec generator: old vs new training curves at the camera-ready 30-minute budget.

Old = the paper's Nika UVG size-6 runs (camera-ready t4_main; 4 segments, 5.73M, no refiner; 1 seed per video).
New = c0 (nika-well R0 with refiner, 5.77M) trained by bitrun with the fused kernels (c0f) and eagerly (c0e, same
recipe without the kernels), 30-minute time budget, all 7 UVG videos, seed 1. Curve evals every 1.5 training minutes
(eval time excluded); bitrun adds the paper's per-frame PSNR ('psnr_frame') to every eval.

  python explore15.py > ../runs/specs15.jsonl
"""
import json

from explore08 import DATA, overrides

B = "/scratch/USER/nika_bitnodes/runs/explore15"
VIDEOS = ("ready", "jockey", "beauty", "bosphorus", "honey", "shake", "yacht")


def main():
    o = overrides("c0")
    rows = []
    for arm, extra in (("c0f", ["--fused"]), ("c0e", [])):
        for vid in VIDEOS:
            args = ["--bit", "{}", *extra, "--file", f"{DATA}/{vid}", "--config", "xs2", "--overrides", json.dumps(o),
                    "--lr", "0.01", "--frames", "16", "--time_budget", "30", "--eval_frac", "0.05",
                    "--loss", "logmse", "--seed", "1", "--out", f"{B}/{vid}/{arm}_t30_s1"]
            rows.append({"name": f"{vid}/{arm}_t30_s1", "tb": 30, "args": args})
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
