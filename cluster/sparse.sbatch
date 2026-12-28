#!/bin/bash
# sbatch --array=0-<n-1> cluster/array.sbatch <specs.jsonl in runs/ (cluster: $B/specs)>   one sparsecore run per task (§22, own code copy)
#SBATCH --job-name=bn_sparse
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/USER/nika_bitnodes/logs/%x_%A_%a.log
set -e
B=/scratch/USER/nika_bitnodes; PY=/work/GROUP/nika_bitnodes/env/bin/python
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/inductor_cache
cd $HOME/Projects/nika_bitnodes_sparse/src
nvidia-smi --query-gpu=name --format=csv,noheader
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $B/specs/$1)
echo "$LINE"
mapfile -t ARGS < <(echo "$LINE" | $PY -c "import json,sys; [print(a) for a in json.loads(sys.stdin.read())['args']]")
OUT=$(echo "$LINE" | $PY -c "import json,sys; a=json.loads(sys.stdin.read())['args']; print(a[a.index('--out')+1])")
mkdir -p $OUT
[ -f $OUT/bitnodes.json ] && { echo "done already"; exit 0; }
$PY sparsecore.py "${ARGS[@]}" 2>&1 | tee $OUT/train.log | grep -v "^  "
# scratch is not fully durable (maintenance): mirror the finished run onto the group volume
V=/work/GROUP/nika_bitnodes/results/runs; mkdir -p $V/$(dirname ${OUT#$B/runs/}) && rsync -a $OUT/ $V/${OUT#$B/runs/}/
