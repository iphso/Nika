#!/bin/bash
# generic one-GPU job: cluster/submit.sh cluster/job.sbatch <script.py> [args...]   (cwd = src, outputs under $B/runs)
#SBATCH --job-name=bn
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -e
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
mkdir -p $B/runs
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv,noheader
$PY "$@"
