#!/bin/bash
# §20 rerun of the CNN probe with a training recipe that does not collapse: 2 arms x 2 inits per video.  sbatch --array=0-6
#SBATCH --job-name=bn_pr20
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/USER/nika_bitnodes/logs/%x_%A_%a.log
set -eo pipefail
B=/scratch/USER/nika_bitnodes; PY=/work/GROUP/nika_bitnodes/env/bin/python
export PYTHONUNBUFFERED=1
V=(ready jockey beauty bosphorus honey shake yacht); v=${V[$SLURM_ARRAY_TASK_ID]}
case $v in beauty|honey|shake) D=/work/GROUP/nika_bitnodes/data/uvg ;; *) D=/scratch/USER/nerv_bench/data/uvg ;; esac
O=$B/runs/resid20/$v; K=/work/GROUP/nika_bitnodes/results/s20/$v; mkdir -p $O/probe20
export UVG=$D R28=$O DS=1
cd $HOME/Projects/nika_bitnodes_dev/src
[ $v = ready ] && $PY probe20.py gate ready $D/ready $B/runs/explore17/ready/b8_t120_s1 $B/runs/explore19/ready/b8bf_t30_s1
for s in 0 1; do for a in b8bf_t30 c0f_t30; do
  $PY probe20.py $v $a 24000 $s $O/probe20/p20_${a}_i$s.json; cp $O/probe20/p20_${a}_i$s.json $K/
done; done
echo ALLDONE $v
