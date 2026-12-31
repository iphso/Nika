# Nika BitNodes: refiner, kernel and core-precision experiments

Research code and lab notes for experiments on Nika video models (UVG 1080p). `EXPERIMENT_LOG.md` has the plans,
results and negative results for §1-§25, in order. This branch has its own history and shares no commits with `main`.

* `src/`: experiments, fused Triton kernels, quantisation and scoring scripts
* `cluster/`: Slurm job scripts
* `runs/`: run specs, one JSON object per line
* `results/`: saved numbers and figures

## Before running anything

This is not standalone:

* `src/common.py` imports from two sibling checkouts, `Nika-cores` and `nika-well`, which are not included here.
* Everything machine-specific (cluster host, Slurm partition, storage and checkout paths) is in `site.env`, which is
  gitignored. Run `cp site.env.example site.env` and fill it in; the shell scripts and `src/sitecfg.py` read it.

Then `./sync.sh` copies the code and `site.env` to the cluster, `cluster/submit.sh` submits jobs from there (it adds the
partition, node excludes and log path to `sbatch`), and `./dk.sh <script.py>` runs a script locally in Docker.

Specs in `runs/` name storage as `${NIKA_SCRATCH}`, `${NIKA_WORK}` and `${NIKA_BENCH}`; the jobs fill those in. In the log,
paths and names such as `/scratch/USER` or `node09` are stand-ins.
