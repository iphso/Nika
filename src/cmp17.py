"""§17 scorer: b8 vs b4 / b2 / b1 (ready, jockey) and b4 vs b1 on the other UVG videos.
  python cmp17.py <dir holding explore16/ and explore17/>"""
import json,os,sys
R=sys.argv[1]
def L(d,v,n):
    f=f"{R}/{d}/{v}/{n}/eval.json"
    if not os.path.exists(f): return None
    e=json.load(open(f)); m=e["final"]["summary"]; return m["psnr"],m["msssim"],e["epochs_done"],e["s_per_epoch"],m["psnr_frame"],e["train_min"],e["info"]["overrides"]["scale"]["refine"]["blocks"],e["info"]["shape"][0],max(p["psnr"] for p in e["curve"])
def cmp(t,ps):
    print(t); d=[];dm=[]
    for k,a,b in ps:
        if not a or not b: print(" ",k,"MISSING",bool(a),bool(b)); continue
        d.append(a[0]-b[0]); dm.append(a[1]-b[1])
        print(f"  {k:14} {a[0]:.3f} vs {b[0]:.3f} D {d[-1]:+.3f} msssim {a[1]:.4f}/{b[1]:.4f} D {dm[-1]:+.4f} frame D {a[4]-b[4]:+.3f} ep {a[2]}/{b[2]} s/ep {a[3]:.2f}/{b[3]:.2f} min {a[5]:.0f}/{b[5]:.0f} blk {a[6]}/{b[6]} T {a[7]} curvemax {a[8]:.2f}/{b[8]:.2f}")
    if d: print(f"  MEAN {sum(d)/len(d):+.3f} msssim {sum(dm)/len(dm):+.4f}  {sum(x>0 for x in d)}/{len(d)} > 0")
P=[(v,s) for v in ("ready","jockey") for s in (1,2)]
for r in ("b4","b2","b1"): cmp(f"b8 vs {r}",[(f"{v} s{s}",L("explore17",v,f"b8_t120_s{s}"),L("explore16",v,f"{r}_t120_s{s}")) for v,s in P])
cmp("b4 vs b1 others",[(v,L("explore17",v,"b4_t120_s1"),L("explore17",v,"b1_t120_s1")) for v in ("beauty","bosphorus","honey","shake","yacht")])
