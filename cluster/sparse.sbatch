#!/bin/bash
# cluster/submit.sh --array=0-<n-1> cluster/array.sbatch <specs.jsonl in runs/ (cluster: $B/specs)>   one sparsecore run per task (§22, own code copy)
#SBATCH --job-name=bn_sparse
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
set -e
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
nvidia-smi --query-gpu=name --format=csv,noheader
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $B/specs/$1)
echo "$LINE"
mapfile -t ARGS < <(echo "$LINE" | $PY -c "import sitecfg,sys; [print(a) for a in sitecfg.spec_args(sys.stdin.read())]")
OUT=$(echo "$LINE" | $PY -c "import sitecfg,sys; a=sitecfg.spec_args(sys.stdin.read()); print(a[a.index('--out')+1])")
mkdir -p $OUT
[ -f $OUT/bitnodes.json ] && { echo "done already"; exit 0; }
$PY sparsecore.py "${ARGS[@]}" 2>&1 | tee $OUT/train.log | grep -v "^  "
# scratch is not fully durable (maintenance): mirror the finished run onto the group volume
V=$W/results/runs; mkdir -p $V/$(dirname ${OUT#$B/runs/}) && rsync -a $OUT/ $V/${OUT#$B/runs/}/
