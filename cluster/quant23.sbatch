#!/bin/bash
# §23 post-hoc core precision:  cluster/submit.sh --array=0-2 cluster/quant23.sbatch   (own code copy, like sparse.sbatch)
#SBATCH --job-name=bn_q23
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
set -eo pipefail
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
V=(ready jockey bosphorus); v=${V[$SLURM_ARRAY_TASK_ID]}
O=$B/runs/quant23; K=$W/results/runs/quant23; mkdir -p $O $K
$PY quant23.py $v --json $O/$v.json 2>&1 | tee $O/$v.log
cp $O/$v.json $O/$v.log $K/
