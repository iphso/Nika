#!/bin/bash
# §20 rerun of the CNN probe with a training recipe that does not collapse: 2 arms x 2 inits per video.  cluster/submit.sh --array=0-6
#SBATCH --job-name=bn_pr20
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:30:00
set -eo pipefail
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
V=(ready jockey beauty bosphorus honey shake yacht); v=${V[$SLURM_ARRAY_TASK_ID]}
case $v in beauty|honey|shake) D=$W/data/uvg ;; *) D=$NIKA_BENCH/uvg ;; esac
O=$B/runs/resid20/$v; K=$W/results/s20/$v; mkdir -p $O/probe20
export UVG=$D R28=$O DS=1
[ $v = ready ] && $PY probe20.py gate ready $D/ready $B/runs/explore17/ready/b8_t120_s1 $B/runs/explore19/ready/b8bf_t30_s1
for s in 0 1; do for a in b8bf_t30 c0f_t30; do
  $PY probe20.py $v $a 24000 $s $O/probe20/p20_${a}_i$s.json; cp $O/probe20/p20_${a}_i$s.json $K/
done; done
echo ALLDONE $v
