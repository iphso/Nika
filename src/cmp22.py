"""§22 scorer: final and curve psnr_frame of every explore22 run vs the §21c seg1 reference.  python cmp22.py (on cluster)"""
import json, os, re
B = "/scratch/USER/nika_bitnodes/runs"
VIDS, ARMS = ("ready", "jockey", "bosphorus"), ("big", "rand", "shell", "blk4")


def load(d):
    try:
        L = open(os.path.join(d, "train.log"), errors="replace").read()
    except OSError:
        return None
    c = [json.loads(l) for l in L.splitlines() if l.startswith('{"epoch"')]
    fin = re.findall(r"^.*FINAL.*$", L, re.M)
    return {"c": c, "final": fin[-1][:300] if fin else None, "tb": "Traceback" in L, "ok": os.path.exists(os.path.join(d, "bitnodes.json"))}


def at(r, m):
    p = [x for x in r["c"] if x["train_min"] <= m + 0.1]
    return p[-1]["psnr_frame"] if p else float("nan")


ref = {(v, 1): load(f"{B}/explore21/{v}/seg1_b8bf_c23_t30_s1") for v in VIDS}
ref["bosphorus", 2] = load(f"{B}/explore21/bosphorus/seg1_b8bf_c23_t30_s2")
for v in ("ready", "jockey"):
    ref[v, 2] = load(f"{B}/explore22/{v}/ref_t30_s2")
runs = {(v, a): load(f"{B}/explore22/{v}/{a}_t30_s1") for v in VIDS for a in ARMS}
for k, r in {**ref, **runs}.items():
    print(k, None if r is None else dict(ok=r["ok"], tb=r["tb"], n=len(r["c"]), epochs=r["c"][-1]["epoch"], min=round(r["c"][-1]["train_min"], 2),
          psnr=round(r["c"][-1]["psnr_frame"], 3), final=r["final"]))
for m in (5, 10, 15, 20, 25, 30):
    for a in ARMS:
        d = [at(runs[v, a], m) - at(ref[v, 1], m) for v in VIDS if runs[v, a]]
        print(m, a, [round(x, 3) for x in d], "mean", round(sum(d) / len(d), 3))
