#!/bin/bash
#SBATCH --job-name=bn_25
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:20:00
#SBATCH --output=/scratch/USER/nika_bitnodes/logs/%x_%A_%a.log
B=/scratch/USER/nika_bitnodes; PY=/work/GROUP/nika_bitnodes/env/bin/python
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/inductor_cache PATH=/work/GROUP/nika_bitnodes/env/bin:$PATH
cd $HOME/Projects/nika_bitnodes/src
set -eo pipefail
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $B/specs/$1); echo "$LINE"
mapfile -t ARGS < <(echo "$LINE" | $PY -c "import json,sys; [print(a) for a in json.loads(sys.stdin.read())['args']]")
OUT="${ARGS[-1]}"; mkdir -p $OUT
[ -f $OUT/bitnodes.json ] && { echo "done already"; exit 0; }
$PY probe25.py run "${ARGS[@]}" 2>&1 | tee $OUT/train.log | grep -v "^  "
V=/work/GROUP/nika_bitnodes/results/runs/scale25; D=$V/${OUT#$B/runs/scale25/}; mkdir -p $D && rsync -a $OUT/ $D/
