"""§23C spec generator: the training quantizer at the REFERENCE size (ranks 91 / 73, 5.754M parameters). Only core precision changes.
  python explore23c.py > ../runs/specs23c.jsonl"""
import json

from explore22 import row

R = "/scratch/USER/nika_bitnodes/runs/explore23c"
sp = lambda **k: {"real": dict(k, r=91), "spec": dict(k, r=73)}
ARMS = {"c8": sp(qbits=8), "c4": sp(qbits=4), "c3": sp(qbits=3), "c4l": sp(qbits=4, qon=0.85)}
for v in ("ready", "jockey", "bosphorus"):
    for a, s in ARMS.items():
        print(json.dumps(row(v, a, s, 1, 30, R)))
