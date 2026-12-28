# Nika BitNodes: refiner, kernel and core-precision experiments

Research code and lab notes for experiments on Nika video models (UVG 1080p). `EXPERIMENT_LOG.md` has the plans,
results and negative results for §1-§23, in order. This branch has its own history and shares no commits with `main`.

* `src/`: experiments, fused Triton kernels, quantisation and scoring scripts
* `cluster/`: Slurm job scripts
* `runs/`: run specs, one JSON object per line
* `results/`: saved numbers and figures

## Before running anything

This is not standalone:

* `src/common.py` imports from two sibling checkouts, `Nika-cores` and `nika-well`, which are not included here.
* Site-specific values were replaced by placeholders. Set these for your machine in `src/`, `cluster/`, `runs/`,
  `dk.sh` and `sync.sh`: `/scratch/USER`, `/work/GROUP`, `/home/USER`, `CLUSTER_LOGIN`, `PARTITION`, and the
  `nodeNN` names in `--exclude`.
