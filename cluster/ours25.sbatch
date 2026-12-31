#!/bin/bash
#SBATCH --job-name=bn_25
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:20:00
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
export PATH=$(dirname $PY):$PATH
set -eo pipefail
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $B/specs/$1); echo "$LINE"
mapfile -t ARGS < <(echo "$LINE" | $PY -c "import sitecfg,sys; [print(a) for a in sitecfg.spec_args(sys.stdin.read())]")
OUT="${ARGS[-1]}"; mkdir -p $OUT
[ -f $OUT/bitnodes.json ] && { echo "done already"; exit 0; }
$PY probe25.py run "${ARGS[@]}" 2>&1 | tee $OUT/train.log | grep -v "^  "
V=$W/results/runs/scale25; D=$V/${OUT#$B/runs/scale25/}; mkdir -p $D && rsync -a $OUT/ $D/
