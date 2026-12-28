"""§23B spec generator: how to spend ~6.05 MB (= the seg1 reference with 8-bit cores). Same training as §22.
  python explore23.py > ../runs/specs23.jsonl;  python explore23.py smoke > ../runs/smoke23.jsonl"""
import json
import sys

from explore22 import row

R = "/scratch/USER/nika_bitnodes/runs/"
sp = lambda r, c, **k: {"real": dict(k, r=r), "spec": dict(k, r=c)}
ARMS = {
    "f5": sp(105, 85),                                # float training, cores quantized afterwards at ~5 bits
    "q4": sp(114, 91, qbits=4),
    "q2": sp(143, 114, qbits=2),
    "q2h": sp(143, 114, qbits=2, qon=0.5),            # float first half, quantizer on for the second
    "q1": sp(180, 143, qbits=1),
}
if len(sys.argv) > 1:
    for a, s in ARMS.items():
        print(json.dumps(row("bosphorus", a, s, 1, 3, R + "smoke23")))
else:
    for v in ("ready", "jockey", "bosphorus"):
        for a, s in ARMS.items():
            print(json.dumps(row(v, a, s, 1, 30, R + "explore23")))
