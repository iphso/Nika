#!/bin/bash
#SBATCH --job-name=bn_h25
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:20:00
#SBATCH --output=/scratch/USER/nika_bitnodes/logs/%x_%A_%a.log
B=/scratch/USER/nika_bitnodes; PY=/work/GROUP/nika_bitnodes/env/bin/python
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/inductor_cache PATH=/work/GROUP/nika_bitnodes/env/bin:$PATH
cd $HOME/Projects/nika_bitnodes/src
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $B/specs/$1); echo "$LINE"
$PY hin25.py run "$LINE"
mkdir -p /work/GROUP/nika_bitnodes/results/runs/scale25/hinerv && rsync -a $B/runs/scale25/hinerv/ /work/GROUP/nika_bitnodes/results/runs/scale25/hinerv/
