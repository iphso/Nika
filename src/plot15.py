"""§15 figure: PSNR vs training minutes, paper Nika (size 6) vs c0 eager vs c0 fused, 7 UVG videos + mean.

  python plot15.py <cmp15 out.json> <out.png>
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID = "#191919", "#666666", "#e6e5e0"
ARMS = [("paper", "paper Nika (old)", "#8a8a8a", (0, (4, 3))),
        ("c0e", "c0, eager", "#f47230", "-"),
        ("c0f", "c0, fused kernels", "#257de0", "-")]
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 2, "legend.frameon": False,
})


def interp(xs, ys, x):
    for i in range(1, len(xs)):
        if xs[i - 1] <= x <= xs[i]:
            a = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + a * (ys[i] - ys[i - 1])
    return ys[-1] if abs(x - xs[-1]) < 0.5 else None


def main():
    d = json.load(open(sys.argv[1]))["videos"]
    vids = list(d)
    fig, axs = plt.subplots(2, 4, figsize=(13, 6.2), constrained_layout=True)
    for ax, v in zip(axs.flat, vids):
        for k, name, col, ls in ARMS:
            if k in d[v]:
                ax.plot(d[v][k]["min"], d[v][k]["psnr"], color=col, ls=ls, lw=2 if k != "paper" else 1.6)
        ax.set_title(v, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 30.5)
        lo = min(min(p for p in d[v][k]["psnr"] if True) for k, *_ in ARMS if k in d[v])
        ax.set_ylim(max(lo, d[v]["paper"]["psnr"][-1] - 6), None)
    # mean panel on a common grid, only videos that have every arm
    ax = axs.flat[len(vids)]
    full = [v for v in vids if all(k in d[v] for k, *_ in ARMS)]
    grid = [1 + 0.5 * i for i in range(59)]
    ends = []
    for k, name, col, ls in ARMS:
        ys = [[interp(d[v][k]["min"], d[v][k]["psnr"], m) for v in full] for m in grid]
        pts = [(m, sum(y) / len(y)) for m, y in zip(grid, ys) if None not in y]
        ax.plot(*zip(*pts), color=col, ls=ls, lw=2 if k != "paper" else 1.6, label=name)
        ends.append(pts[-1])
    ends.sort(key=lambda p: p[1])
    yl = []
    for x, y in ends:                      # spread end labels so they never overlap
        yl.append(max(y, yl[-1] + 0.22) if yl else y)
    for (x, y), y2 in zip(ends, yl):
        ax.annotate(f"{y:.2f}", (x, y2), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color=INK, annotation_clip=False)
    ax.set_title(f"mean of {len(full)} videos", fontsize=10, color=INK, loc="left")
    ax.set_xlim(0, 33)
    ax.set_ylim(31, None)
    for a in axs[1]:
        a.set_xlabel("training minutes")
    for a in axs[:, 0]:
        a.set_ylabel("PSNR (dB, per-frame, paper metric)")
    fig.legend(*axs.flat[len(vids)].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.06))
    fig.savefig(sys.argv[2], dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
