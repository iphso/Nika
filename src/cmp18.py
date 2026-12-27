"""§18 scorer (A / B / D).  python cmp18.py <dir holding explore16/ explore17/ explore18/ explore18d/>"""
import json
import os
import sys
R = sys.argv[1]


def L(d, v, n):
    f = f"{R}/{d}/{v}/{n}/eval.json"
    if not os.path.exists(f):
        return None
    e = json.load(open(f))
    m = e["final"]["summary"]
    return m["psnr"], m["psnr_frame"], m["msssim"], e["epochs_done"], e["s_per_epoch"], e["train_min"]


def cmp(t, ps):
    d = []
    print(t)
    for k, a, b in ps:
        if not a or not b:
            print("  ", k, "MISSING", bool(a), bool(b))
            continue
        d.append([a[i] - b[i] for i in range(3)])
        print(f"   {k:12} {a[0]:.3f} vs {b[0]:.3f} D {d[-1][0]:+.3f} frame {d[-1][1]:+.3f} msssim {d[-1][2]:+.4f} ep {a[3]}/{b[3]} s/ep {a[4]:.2f}/{b[4]:.2f} min {a[5]:.1f}/{b[5]:.1f}")
    if d:
        n = len(d)
        print(f"   MEAN {sum(x[0] for x in d) / n:+.3f} frame {sum(x[1] for x in d) / n:+.3f} msssim {sum(x[2] for x in d) / n:+.4f} min {min(x[0] for x in d):+.3f} {sum(x[0] > 0 for x in d)}/{n} > 0")


P = [(v, s) for v in ("ready", "jockey") for s in (1, 2)]


def W(a, t, v, s):
    if t == 120:
        return L("explore17" if a == "b8" else "explore16", v, f"{a}_t120_s{s}")
    if t == 30 and a != "b8":
        return L("explore16", v, f"{a}_t30_s{s}")
    return L("explore18", v, f"{a}_t{t}_s{s}")


for t in (30, 60, 120):
    for a, b in (("b4", "b1"), ("b8", "b1"), ("b8", "b4")):
        cmp(f"{a} - {b} @ {t} min", [(f"{v} s{s}", W(a, t, v, s), W(b, t, v, s)) for v, s in P])
print("means", {(v, a, t): round(sum(W(a, t, v, s)[0] for s in (1, 2)) / 2, 2) for v in ("ready", "jockey") for t in (30, 60, 120) for a in ("b1", "b4", "b8") if W(a, t, v, 1) and W(a, t, v, 2)})
cmp("b8 @ 60 - b1 @ 120", [(f"{v} s{s}", W("b8", 60, v, s), W("b1", 120, v, s)) for v, s in P])
for t in ("t49", "t60"):
    cmp(f"D bf16 {t} - tf32 t60", [(f"{v} s{s}", L("explore18d", v, f"b8bf_{t}_s{s}"), L("explore18", v, f"b8_t60_s{s}")) for v, s in P])
