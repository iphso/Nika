#!/bin/bash
# §20: residual anatomy + the §36 CNN probe (3 frames, receptive field 21 px, 15 min, held out) per UVG video.
#   sbatch --array=0-6 cluster/resid20.sbatch        (runs from the nika_bitnodes_dev copy)
#SBATCH --job-name=bn_r20
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/USER/nika_bitnodes/logs/%x_%A_%a.log
set -eo pipefail
B=/scratch/USER/nika_bitnodes; PY=/work/GROUP/nika_bitnodes/env/bin/python
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/inductor_cache
V=(ready jockey beauty bosphorus honey shake yacht); v=${V[$SLURM_ARRAY_TASK_ID]}
case $v in beauty|honey|shake) D=/work/GROUP/nika_bitnodes/data/uvg ;; *) D=/scratch/USER/nerv_bench/data/uvg ;; esac
O=$B/runs/resid20/$v; K=/work/GROUP/nika_bitnodes/results/s20/$v; mkdir -p $O $K
cd $HOME/Projects/nika_bitnodes_dev/src
nvidia-smi --query-gpu=name --format=csv,noheader
$PY resid20.py $v $D/$v $B/runs $O
cp $O/$v.json $O/${v}_maps.npz $O/$v.png $K/
export UVG=$D R28=$O OUT35=$O/probe OUT36=$O/probe DS=1 PYTHONPATH=$HOME/Projects/Nika-cores/src
cd $HOME/Projects/nika_well/src
for a in c0f_t30 b8bf_t30; do $PY probe36.py cnn $v $a 3 10 15; done
cp $O/probe/*.json $K/
echo ALLDONE $v
