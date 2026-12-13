"""§15 old vs new training curves at the 30-minute budget (paper's per-frame PSNR on both sides).

  python cmp15.py <explore15 runs dir> [out.json]
Old: results/paper_uvg6_curves.json (camera-ready Nika size 6, snapshots during one 30-min run).
New: <dir>/<video>/{c0f,c0e}_t30_s1/eval.json (curve 'psnr_frame' vs 'train_min' + final eval at 30 min).
Prints PSNR at common marks (new arms interpolated linearly in minutes) and the minutes each new arm needs to reach
the paper's 30-minute PSNR.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MARKS = (5, 10, 15, 20, 25, 30)
ARMS = ("c0e", "c0f")


def interp(xs, ys, x):
    if x <= xs[0]:
        return ys[0] if x == xs[0] else None
    for i in range(1, len(xs)):
        if x <= xs[i]:
            a = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + a * (ys[i] - ys[i - 1])
    return ys[-1] if x - xs[-1] < 0.5 else None


def reach(xs, ys, target):
    for i in range(1, len(xs)):
        if ys[i] >= target:
            a = (target - ys[i - 1]) / (ys[i] - ys[i - 1]) if ys[i] != ys[i - 1] else 1.0
            return xs[i - 1] + max(0.0, min(1.0, a)) * (xs[i] - xs[i - 1])
    return None


def load_new(d):
    e = json.load(open(d))
    pts = [(p["train_min"], p["psnr_frame"]) for p in e["curve"] if "psnr_frame" in p]
    if not pts or pts[-1][0] < e["train_min"] - 1e-6:
        pts.append((e["train_min"], e["final"]["summary"]["psnr_frame"]))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts], e


def main():
    root = sys.argv[1]
    paper = json.load(open(os.path.join(HERE, "..", "results", "paper_uvg6_curves.json")))
    pm = paper["marks_min"]
    out = {"marks": list(MARKS), "videos": {}}
    hdr = f"{'video':10} {'arm':6} " + " ".join(f"{m:>6}" for m in MARKS) + "  ep  s/ep  t(paper30)"
    print(hdr)
    for vid, pc in paper["curves"].items():
        rec = {"paper": {"min": pm, "psnr": pc}}
        print(f"{vid:10} {'paper':6} " + " ".join(f"{interp(pm, pc, m):6.2f}" for m in MARKS))
        for arm in ARMS:
            f = os.path.join(root, vid, f"{arm}_t30_s1", "eval.json")
            if not os.path.exists(f):
                continue
            xs, ys, e = load_new(f)
            t = reach(xs, ys, pc[-1])
            rec[arm] = {"min": xs, "psnr": ys, "epochs": e["epochs_done"], "s_per_epoch": e["s_per_epoch"],
                        "reach_paper30_min": t}
            vals = [interp(xs, ys, m) for m in MARKS]
            print(f"{'':10} {arm:6} " + " ".join(f"{v:6.2f}" if v is not None else "     -" for v in vals)
                  + f" {e['epochs_done']:4d} {e['s_per_epoch']:5.2f}  " + (f"{t:5.1f}" if t else "  >30"))
        out["videos"][vid] = rec
    # means over videos present for every arm
    vids = [v for v, r in out["videos"].items() if all(a in r for a in ARMS)]
    if vids:
        print(f"\nmean over {len(vids)} videos")
        for arm in ("paper",) + ARMS:
            vals = []
            for m in MARKS:
                xs = [interp(out["videos"][v][arm]["min"], out["videos"][v][arm]["psnr"], m) for v in vids]
                vals.append(sum(xs) / len(xs) if None not in xs else None)
            print(f"{'':10} {arm:6} " + " ".join(f"{v:6.2f}" if v is not None else "     -" for v in vals))
    if len(sys.argv) > 2:
        json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
