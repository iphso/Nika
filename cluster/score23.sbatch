#!/bin/bash
# §23B scorer:  cluster/submit.sh --array=0-2 cluster/score23.sbatch [root] [minutes] [arms]   (own code copy, like sparse.sbatch)
#SBATCH --job-name=bn_s23
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
set -eo pipefail
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
V=(ready jockey bosphorus); v=${V[$SLURM_ARRAY_TASK_ID]}
R=${1:-explore23}; M=${2:-30}; O=$B/runs/score23_$R; K=$W/results/runs/score23_$R; mkdir -p $O $K
$PY score23.py $v --root $R --minutes $M --arms ${3:-f5,q4,q2,q2h,q1} --json $O/$v.json 2>&1 | tee $O/$v.log
cp $O/$v.json $O/$v.log $K/
