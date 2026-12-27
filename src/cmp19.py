"""§19 scorer: paper Nika vs c0f (1 block, §15) vs b4bf / b8bf (bf16 kernels), 30 min, 7 UVG videos, psnr_frame.

  python cmp19.py <runs dir holding explore15 and explore19> [out.json]"""
import json
import os
import sys

# self-contained (not cmp15.main: its arms are fixed); interp / reach / load_new are §15's, so both tables use one rule
from cmp15 import HERE, MARKS, interp, load_new, reach

ARMS = {"c0f": "explore15", "b4bf": "explore19", "b8bf": "explore19"}


def main():
    root = sys.argv[1]
    paper = json.load(open(os.path.join(HERE, "..", "results", "paper_uvg6_curves.json")))
    pm, res = paper["marks_min"], {}
    print(f"{'video':10} {'arm':6} " + " ".join(f"{m:>6}" for m in MARKS) + "   ep  s/ep  t(paper30)")
    for v, pc in paper["curves"].items():
        res[v] = {"paper": {"marks": [interp(pm, pc, m) for m in MARKS], "final": pc[-1]}}
        for arm, d in ARMS.items():
            f = os.path.join(root, d, v, f"{arm}_t30_s1", "eval.json")
            if not os.path.exists(f):
                continue
            xs, ys, e = load_new(f)
            res[v][arm] = {"marks": [interp(xs, ys, m) for m in MARKS], "final": e["final"]["summary"]["psnr_frame"],
                           "epochs": e["epochs_done"], "s_per_epoch": e["s_per_epoch"], "train_min": e["train_min"],
                           "reach_paper30_min": reach(xs, ys, pc[-1])}
        for arm, r in res[v].items():
            t = r.get("reach_paper30_min")
            print(f"{v:10} {arm:6} " + " ".join(f"{x:6.2f}" if x is not None else "     -" for x in r["marks"])
                  + (f"  {r['epochs']:4d} {r['s_per_epoch']:5.2f}  {t if t is None else round(t, 1)}" if "epochs" in r else ""))
    full = [v for v in res if all(a in res[v] for a in ARMS)]
    print(f"\n{len(full)} of {len(res)} videos complete: {full}")
    if full:
        for arm in ("paper", *ARMS):
            ms = [[res[v][arm]["marks"][i] for v in full] for i in range(len(MARKS))]
            print(f"{'mean':10} {arm:6} " + " ".join(f"{sum(x) / len(x):6.2f}" if None not in x else "     -" for x in ms))
        for a, b in (("b8bf", "c0f"), ("b4bf", "c0f"), ("b8bf", "b4bf"), ("b8bf", "paper"), ("b4bf", "paper"), ("c0f", "paper")):
            d = {v: res[v][a]["final"] - res[v][b]["final"] for v in full}
            print(f"{a} - {b}: mean {sum(d.values()) / len(d):+.3f}  >0 {sum(x > 0 for x in d.values())}/{len(d)}  "
                  + " ".join(f"{v} {x:+.2f}" for v, x in d.items()))
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
