"""§20 tables from results/s20.   python cmp20.py <dir>"""
import glob
import json
import sys

import numpy as np

d = sys.argv[1]
V = ["ready", "jockey", "yacht", "bosphorus", "shake", "honey", "beauty"]
R = {v: json.load(open(f"{d}/{v}/{v}.json")) for v in V}
db = lambda a, b: 10 * np.log10(np.asarray(a) / np.asarray(b))
P = {}
for f in glob.glob(f"{d}/*/p20_*.json"):
    j = json.load(open(f))
    if j["dB_tr"] > 0.01:  # else the fit collapsed
        P.setdefault((j["video"], j["arm"]), []).append(j["dB_te"])
A = ["c0f_t30", "b4bf_t30", "b8bf_t30", "b1_t120", "b8_t120"]
print("== probe held-out dB (inits that trained) c0f | b8bf | ratio")
for v in V:
    a, b = P.get((v, "c0f_t30")), P.get((v, "b8bf_t30"))
    print(f"{v:10}", *(f"{np.mean(x):.3f} ({len(x)})" if x else "-" for x in (a, b)), f"{np.mean(b) / np.mean(a):.2f}" if a and b else "")
print("== localisation: lag1 | cell shares 2,4,8,16 | phase | seam | border | worst 1% / 10% xyt | map 10%")
for v in V:
    for k in A:
        a = R[v]["arms"][k]
        w = a["worst_blocks"]
        print(f"{v:10} {k:9} psnr {a['psnr_frame']:.2f} lag1 {a['lag1']:.2f} cell", *(f"{x:.2f}" for x in a["cell_share"].values()),
              f"phase {a['phase_edge_over_interior']:.3f} seam {a['seam_mse_ratio']:.2f} border {a['border8_mse_ratio']:.2f} worst {w['xyt_1pct']:.2f} {w['xyt_10pct']:.2f} map {w['map_10pct']:.2f}")
fs = ["<1/128", "-1/64", "-1/32", "-1/16", "-1/8", "-1/4", ">1/4"]
for title, fn in (("error share by space band, b8bf_t30", lambda r: np.array(r["arms"]["b8bf_t30"]["bands"]).sum(1) / r["arms"]["b8bf_t30"]["mse"]),
                  ("fraction of GT band energy NOT reproduced, b8bf_t30", lambda r: np.array(r["arms"]["b8bf_t30"]["bands"]).sum(1) / np.array(r["gt_bands"]).sum(1)),
                  ("depth: dB per band, c0f_t30 -> b8bf_t30", lambda r: db(np.array(r["arms"]["c0f_t30"]["bands"]).sum(1), np.array(r["arms"]["b8bf_t30"]["bands"]).sum(1))),
                  ("training: dB per band, b8bf_t30 -> b8_t120", lambda r: db(np.array(r["arms"]["b8bf_t30"]["bands"]).sum(1), np.array(r["arms"]["b8_t120"]["bands"]).sum(1))),
                  ("training at 1 block, c0f_t30 -> b1_t120", lambda r: db(np.array(r["arms"]["c0f_t30"]["bands"]).sum(1), np.array(r["arms"]["b1_t120"]["bands"]).sum(1)))):
    print("==", title, fs)
    for v in V:
        print(f"{v:10}", *(f"{x:7.3f}" for x in fn(R[v])))
print("== time bands (static, >128 f, 32-128 f, 8-32 f, <8 f): share b8bf | dB depth | dB training 30->120 (b8)")
for v in V:
    b = {k: np.array(R[v]["arms"][k]["bands"]).sum(0) for k in A}
    print(f"{v:10}", *(f"{x:5.2f}" for x in b["b8bf_t30"] / b["b8bf_t30"].sum()), "|", *(f"{x:5.2f}" for x in db(b["c0f_t30"], b["b8bf_t30"])),
          "|", *(f"{x:5.2f}" for x in db(b["b8bf_t30"], b["b8_t120"])))
for ax, nm in ((1, "structure"), (0, "motion")):
    print(f"== {nm} quintiles: error share b8bf | dB depth | dB training 30->120 (b8)   edges/255")
    for v in V:
        s = {k: (np.array(R[v]["arms"][k]["strata_share"]) * R[v]["arms"][k]["mse"]).sum(ax) for k in A}
        print(f"{v:10}", *(f"{x:5.2f}" for x in s["b8bf_t30"] / s["b8bf_t30"].sum()), "|", *(f"{x:5.2f}" for x in db(s["c0f_t30"], s["b8bf_t30"])),
              "|", *(f"{x:5.2f}" for x in db(s["b8bf_t30"], s["b8_t120"])), "|", *(f"{x:.1f}" for x in R[v]["structure_edges_255" if ax else "motion_edges_255"]))
print("== global MSE dB: depth@30, depth@120, train b1, train b8, wiener headroom b8bf; corr c0f-b8bf, b8bf-b8_120, seeds b8_120")
for v in V:
    m = {k: R[v]["arms"][k]["mse"] for k in A}
    n = R[v]["names"]
    c = np.array(R[v]["corr"])
    ix = n.index
    print(f"{v:10} {db(m['c0f_t30'], m['b8bf_t30']):.2f} {db(m['b1_t120'], m['b8_t120']):.2f} {db(m['c0f_t30'], m['b1_t120']):.2f} {db(m['b8bf_t30'], m['b8_t120']):.2f}"
          f" {db(m['b8bf_t30'], R[v]['arms']['b8bf_t30']['wiener_mse']):.3f}  {c[ix('c0f_t30'), ix('b8bf_t30')]:.3f} {c[ix('b8bf_t30'), ix('b8_t120')]:.3f}"
          + (f" {c[ix('b8_t120'), ix('b8_t120_s2')]:.3f}" if "b8_t120_s2" in n else ""))
    if "b8_t120_s2" in n:
        print("   band corr of seeds", np.round(np.array(R[v]["band_corr"])[:, ix("b8_t120"), ix("b8_t120_s2")], 2).tolist())
print("== frame mse b8bf: max/median, worst frames")
for v in V:
    f = np.array(R[v]["arms"]["b8bf_t30"]["frame_mse"])
    print(f"{v:10} {f.max() / np.median(f):.2f}", np.argsort(-f)[:6].tolist(), "by eighth", np.round([x.mean() / f.mean() for x in np.array_split(f, 8)], 2).tolist(), R[v]["arms"]["b8bf_t30"]["segments"])
