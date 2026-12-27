"""§16 scorer: refiner depth (b2, b4 vs b1 at equal wall-clock) and the TF32 control (vs §8 c0_e240), against the
pre-registered bars.   python cmp16.py <explore16 dir> <explore08 dir>"""
import json
import os
import sys

VIDS, SEEDS = ("ready", "jockey"), (1, 2)
PAIRS = [(v, s) for v in VIDS for s in SEEDS]


def load(root, vid, name):
    f = os.path.join(root, vid, name, "eval.json")
    if not os.path.exists(f):
        return None
    e = json.load(open(f))
    m = e["final"]["summary"]
    return {"psnr": m["psnr"], "msssim": m["msssim"], "ep": e["epochs_done"], "s_ep": e["s_per_epoch"], "min": e["train_min"]}


def compare(title, a, b):
    """a, b: {pair: run}; prints a - b per pair, returns (mean D_psnr, #positive, n)"""
    print(f"\n{title}")
    ds, dm = [], []
    for p in PAIRS:
        x, y = a[p], b[p]
        if x is None or y is None:
            print(f"  {p[0]:7} s{p[1]}  MISSING {'arm' if x is None else 'reference'}")
            continue
        ds.append(x["psnr"] - y["psnr"])
        dm.append(x["msssim"] - y["msssim"])
        print(f"  {p[0]:7} s{p[1]}  {x['psnr']:6.2f} vs {y['psnr']:6.2f}  D_psnr {ds[-1]:+.3f}  D_msssim {dm[-1]:+.4f}  "
              f"ep {x['ep']}/{y['ep']}  s/ep {x['s_ep']:.2f}/{y['s_ep']:.2f}  min {x['min']:.1f}/{y['min']:.1f}")
    if not ds:
        return None, 0, 0
    print(f"  mean D_psnr {sum(ds) / len(ds):+.3f}  D_msssim {sum(dm) / len(dm):+.4f}  {sum(d > 0 for d in ds)}/{len(ds)} > 0")
    return sum(ds) / len(ds), sum(d > 0 for d in ds), len(ds)


def main():
    r16, r08 = sys.argv[1:3]
    grab = lambda root, name: {(v, s): load(root, v, f"{name}_s{s}") for v, s in PAIRS}
    for tb in (30, 120):
        base = grab(r16, f"b1_t{tb}")
        for arm in ("b2", "b4"):
            d, pos, n = compare(f"{arm} vs b1, {tb} min", grab(r16, f"{arm}_t{tb}"), base)
            if tb == 120:
                v = "INCOMPLETE" if n < 4 else "PASS" if d >= 0.30 and pos == 4 else "FAIL"
                print(f"  => {arm} {v} (bar: mean >= +0.30 and 4/4 > 0)")
                if arm == "b4" and n == 4 and d < 0.15:
                    print("  => b4 < +0.15: refiner depth CLOSED")
    d, _, n = compare("TF32 off vs on (eager c0, 240 epochs, epoch-matched)", grab(r16, "c0_fp32_e240"), grab(r08, "c0_e240"))
    print("  => " + ("INCOMPLETE" if n < 4 else "REWORK PRECISION" if d >= 0.2 else "precision is not the bottleneck") + " (bar: mean >= +0.2)")


if __name__ == "__main__":
    main()
