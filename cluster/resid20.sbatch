#!/bin/bash
# §20: residual anatomy + the §36 CNN probe (3 frames, receptive field 21 px, 15 min, held out) per UVG video.
#   cluster/submit.sh --array=0-6 cluster/resid20.sbatch        (runs from the nika_bitnodes_dev copy)
#SBATCH --job-name=bn_r20
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
set -eo pipefail
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
V=(ready jockey beauty bosphorus honey shake yacht); v=${V[$SLURM_ARRAY_TASK_ID]}
case $v in beauty|honey|shake) D=$W/data/uvg ;; *) D=$NIKA_BENCH/uvg ;; esac
O=$B/runs/resid20/$v; K=$W/results/s20/$v; mkdir -p $O $K
nvidia-smi --query-gpu=name --format=csv,noheader
$PY resid20.py $v $D/$v $B/runs $O
cp $O/$v.json $O/${v}_maps.npz $O/$v.png $K/
export UVG=$D R28=$O OUT35=$O/probe OUT36=$O/probe DS=1 PYTHONPATH=$CLUSTER_NIKA_CORES/src
cd $CLUSTER_NIKA_WELL/src
for a in c0f_t30 b8bf_t30; do $PY probe36.py cnn $v $a 3 10 15; done
cp $O/probe/*.json $K/
echo ALLDONE $v
