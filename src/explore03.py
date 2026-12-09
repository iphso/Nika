"""§3 spec generator: isolated replacement of the 7x7 depthwise convs (every segment decoder + the shared refiner).

  python explore03.py > ../runs/specs03.jsonl ;  sbatch --array=0-<n-1> cluster/array.sbatch specs03.jsonl
Epoch-matched (EPOCHS for every arm), logmse loss, seed 1, Ready + Jockey, R0 otherwise (refiner compile off in
every arm, so the control is like-for-like).
"""
import json
import sys

from common import R0_OVERRIDES

EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 120
B = "/scratch/USER/nika_bitnodes/runs/explore03"
DATA = "/scratch/USER/nerv_bench/data/uvg"


def both(spec):
    return {"dec_dw": spec, "ref_dw": spec}


ARMS = {
    "c0": {},
    "b8f": both({"type": "bitspatial", "N": 8, "menu": "full"}),
    "b8a": both({"type": "bitspatial", "N": 8, "menu": "arith"}),
    "b8s": both({"type": "bitspatial", "N": 8, "menu": "shiftadd"}),
    "b8t": both({"type": "bitspatial", "N": 8, "menu": "tropical"}),
    "b4f": both({"type": "bitspatial", "N": 4, "menu": "full"}),
    "st8": both({"type": "sparsetap", "N": 8}),
    "q8": both({"type": "qdw", "b": 8}),
    "dw3": both({"type": "dw", "ks": 3}),
}

for vid in ("ready", "jockey"):
    for arm, bit in ARMS.items():
        args = ["--bit", json.dumps(bit), "--nocompile_ref", "--file", f"{DATA}/{vid}", "--config", "xs2",
                "--overrides", json.dumps(R0_OVERRIDES), "--lr", "0.01", "--frames", "16", "--epochs", str(EPOCHS),
                "--loss", "logmse", "--seed", "1", "--out", f"{B}/{vid}/{arm}"]
        print(json.dumps({"name": f"{vid}/{arm}", "args": args}))
