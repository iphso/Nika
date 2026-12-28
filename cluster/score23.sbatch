#!/bin/bash
# §23B scorer:  sbatch --array=0-2 cluster/score23.sbatch [root] [minutes] [arms]   (own code copy, like sparse.sbatch)
#SBATCH --job-name=bn_s23
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --exclude=node01,node07,node09,node10
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/USER/nika_bitnodes/logs/%x_%A_%a.log
set -eo pipefail
B=/scratch/USER/nika_bitnodes; PY=/work/GROUP/nika_bitnodes/env/bin/python
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/inductor_cache
V=(ready jockey bosphorus); v=${V[$SLURM_ARRAY_TASK_ID]}
R=${1:-explore23}; M=${2:-30}; O=$B/runs/score23_$R; K=/work/GROUP/nika_bitnodes/results/runs/score23_$R; mkdir -p $O $K
cd $HOME/Projects/nika_bitnodes_sparse/src
$PY score23.py $v --root $R --minutes $M --arms ${3:-f5,q4,q2,q2h,q1} --json $O/$v.json 2>&1 | tee $O/$v.log
cp $O/$v.json $O/$v.log $K/
