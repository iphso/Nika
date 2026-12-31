#!/bin/bash
#SBATCH --job-name=bn_h25
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:20:00
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
export PATH=$(dirname $PY):$PATH
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $B/specs/$1); echo "$LINE"
$PY hin25.py run "$LINE"
mkdir -p $W/results/runs/scale25/hinerv && rsync -a $B/runs/scale25/hinerv/ $W/results/runs/scale25/hinerv/
