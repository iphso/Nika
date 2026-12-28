"""§22 spec generator: sparse and multi-core Tucker heads at seg1's size (5.754M), 30 min, cap 23 GiB.
Every argument matches §21c's seg1 runs (the reference, s1 already run on all 7 videos) except --sparse.
  python explore22.py > ../runs/specs22.jsonl"""
import json

B = "/scratch/USER/nika_bitnodes/runs/explore22"
DATA = "/scratch/USER/nerv_bench/data/uvg"
OV = {"real_tucker_ranks": [3, 91, 91, 91], "complex_tucker_ranks": [3, 73, 73, 73], "grid_ranks": 2, "complex_grid_ranks": 2,
      "num_segments": 1, "scale": {"type": "kf", "segments": 1, "refine": {"width": 64, "blocks": 8, "bf16": True, "compile": True}}}
R, C = 150, 120
ARMS = {
    "big": {"real": {"r": R}, "spec": {"r": C}},
    "rand": {"real": {"r": R, "match": True}, "spec": {"r": C, "match": True}},
    "shell": {"real": {"r": R, "dense": 0.5, "match": True}, "spec": {"r": C, "dense": 0.5, "match": True}},
    "blk4": {"real": {"n": 4, "match": True}, "spec": {"n": 4, "match": True}},
}


def row(v, arm, sp, seed, minutes=30, root=B):
    name = f"{v}/{arm}_t{minutes}_s{seed}"
    return {"name": name, "args": ["--sparse", json.dumps(sp), "--bit", "{}", "--mem_gib", "23", "--fused_bf16", "--file", f"{DATA}/{v}",
            "--config", "xs2", "--overrides", json.dumps(OV), "--lr", "0.01", "--frames", "16", "--time_budget", str(minutes),
            "--eval_frac", "0.05", "--loss", "logmse", "--seed", str(seed), "--out", f"{root}/{name}"]}


if __name__ == "__main__":
    for v in ("ready", "jockey", "bosphorus"):
        for a, sp in ARMS.items():
            print(json.dumps(row(v, a, sp, 1)))
    for v in ("ready", "jockey"):                    # second reference seed (bosphorus has one from §21c)
        print(json.dumps(row(v, "ref", {}, 2)))
