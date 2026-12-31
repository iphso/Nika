"""§25 HiNeRV reruns (the paper's weights were purged): the paper's own launch recipe (bench/methods.py, nb_run.py, nb_hook clock and
eval), with a python env that lacks deepspeed / torchac, which HiNeRV only imports for profiling / bitstreams (stubbed here).
  hin25.py run '{"name", "data" (dir holding bunny/), "size", "epochs", "frames", "mem_gib", "budget", "marks"}'
  hin25.py main ...   -> hinerv_main.py with the stubs; at eval also saves the last snapshot's per-frame 8x8 block MSE"""
import json
import os
import runpy
import shutil
import subprocess
import sys
import types

HERE = os.path.abspath(__file__)
RUNS = "/scratch/USER/nika_bitnodes/runs/scale25"
BENCH = os.path.expanduser("~/Projects/nerv_bench/bench")


def stub():
    for n in ("deepspeed", "deepspeed.profiling", "deepspeed.profiling.flops_profiler", "torchac"):
        sys.modules[n] = types.ModuleType(n)

    sys.modules["deepspeed.profiling.flops_profiler"].get_model_profile = lambda *a, **k: (0, 0, 0)     # only logged (MACs)


def entry():
    import accelerate.utils.imports as ai            # accelerate must still see deepspeed as absent
    ipa = ai._is_package_available
    ai._is_package_available = lambda n, *a, **k: False if n == "deepspeed" else ipa(n, *a, **k)
    stub()
    sys.path.insert(0, os.getcwd())
    import torch
    import nb_hook
    if os.environ.get("NB_EVAL_DIR"):
        orig, keep = nb_hook.frame_psnr, []

        def fp(pred, gt):
            e = (pred.float().clamp(0, 1) - gt.float()).pow(2).mean(1, keepdim=True)
            keep.append(torch.nn.functional.avg_pool2d(e, 8)[:, 0].cpu())
            if sum(len(k) for k in keep) >= 132 + len(keep[-1]):
                del keep[0]
            return orig(pred, gt)
        nb_hook.frame_psnr = fp
        od = nb_hook._decode_fps

        def df(*a, **k):
            torch.save(torch.cat(keep)[-132:].clone(), os.path.join(os.environ["NB_EVAL_DIR"], "blockmse.pt"))
            return od(*a, **k)
        nb_hook._decode_fps = df
        nb_hook.profile = lambda *a, **k: {}
    sys.argv = ["hinerv_main.py"] + sys.argv[2:]
    runpy.run_path("hinerv_main.py", run_name="__main__")


def launch(s):
    sys.path.insert(0, BENCH)
    from methods import build
    out = f"{RUNS}/hinerv/{s['name']}"
    os.makedirs(out, exist_ok=True)
    root = f"/tmp/nb25_{os.environ.get('SLURM_JOB_ID', '0')}"
    if not os.path.isdir(root + "/bunny"):
        shutil.copytree(s["data"] + "/bunny", root + "/bunny")
    spec = dict(method="hinerv", dataset="bunny", size=s["size"], seed=s.get("seed", 1), epochs=s["epochs"], frames=s["frames"], lr_mult=2.0)
    _, cwd, argv, extra = build(spec, root, out)
    argv = [sys.executable, "-u", HERE, "main"] + argv[3:]
    env = dict(os.environ, **extra)
    if s.get("mem_gib"):
        env["NB_MEM_GIB"] = str(s["mem_gib"])
    rc = subprocess.run([sys.executable, f"{BENCH}/nb_run.py", "--out", out, "--cwd", cwd, "--budget_min", str(s["budget"]), "--marks", s["marks"],
                         "--meta", json.dumps(s), "--", *argv], env=env).returncode
    with open(f"{out}/eval.log", "w") as f:
        erc = subprocess.run(argv, cwd=cwd, env=dict(env, NB_EVAL_DIR=out), stdout=f, stderr=subprocess.STDOUT).returncode
    shutil.rmtree(root, ignore_errors=True)
    ep = json.load(open(f"{out}/eval.json")) if os.path.exists(f"{out}/eval.json") else {"marks": [{}]}
    print("HINFINAL", s["name"], "train_rc", rc, "eval_rc", erc, "n", ep.get("n_params"), "epoch", ep["marks"][-1].get("epoch"), "psnr", ep["marks"][-1].get("psnr"), flush=True)


def specs(short=False):
    P = "/scratch/USER/nerv_bench/data"
    C = "/scratch/USER/nika_bitnodes/data25"
    mk = "1,2,3" if short else "1,2,3,4,5,7.5,10,12.5,15,17.5,20,22.5,25,27.5,30"
    rows = []
    # the paper's best cell settings: 0.75M 2 frames capped at 6.2 GiB, 3M 1 frame uncapped (it reserved 6.67 GiB)
    for v in ("bunny", "jockey", "bosphorus", "shake"):
        for size, fr, ep, cap in (("0.75", 2.0, 773, 6.2), ("3", 1, 352, None)):
            rows.append(dict(name=f"{'smoke_' if short else ''}{v}_{size}_s1", data=P if v == "bunny" else f"{C}/{v}", size=size, frames=fr,
                             epochs=round(ep / 10) if short else ep, mem_gib=cap, budget=3 if short else 30, marks=mk))
    return rows


if __name__ == "__main__":
    {"main": entry, "run": lambda: launch(json.loads(sys.argv[2])),
     "specs": lambda: [print(json.dumps(r)) for r in specs(len(sys.argv) > 2)]}[sys.argv[1]]()
