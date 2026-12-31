"""§18D paired runs: b8 with the bf16 refiner kernels (--fused_bf16) vs §18B's b8 60-min runs (tf32 kernels), same seeds.
  t60  equal time: what the faster step buys
  t49  equal epochs: 60 min x 6.697 / 8.221 s per epoch (bench18c) = 48.9 min, the pure precision cost
Reads the §18 specs so the arguments are identical.   python depth18d.py ../runs/specs18.jsonl > ../runs/specs18d.jsonl"""
import json
import sys
import sitecfg

OUT = f"{sitecfg.RUNS}/explore18d"
base = {r["name"]: r["args"] for r in map(json.loads, open(sys.argv[1]))}
for s in (1, 2):
    for tag, tb in (("t60", "60"), ("t49", "48.9")):
        for v in ("ready", "jockey"):
            a = list(base[f"{v}/b8_t60_s{s}"])
            a[a.index("--fused")] = "--fused_bf16"
            a[a.index("--time_budget") + 1] = tb
            a[a.index("--out") + 1] = f"{OUT}/{v}/b8bf_{tag}_s{s}"
            print(sitecfg.dumps({"name": f"{v}/b8bf_{tag}_s{s}", "args": a}))
