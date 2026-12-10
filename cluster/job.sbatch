#!/bin/bash
# generic one-GPU job: sbatch cluster/job.sbatch <script.py> [args...]   (cwd = src, outputs under $B/runs)
#SBATCH --job-name=bn
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/USER/nika_bitnodes/logs/%x_%j.log
set -e
B=/scratch/USER/nika_bitnodes; PY=/work/GROUP/nika_bitnodes/env/bin/python
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/inductor_cache
mkdir -p $B/runs
cd $HOME/Projects/nika_bitnodes/src
nvidia-smi --query-gpu=name,clocks.max.sm --format=csv,noheader
$PY "$@"
