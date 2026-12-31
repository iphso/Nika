#!/bin/bash
# §24 smoke: rank match, fused == stock at 720p, 3-min capped runs (Bunny frames per step under 6.2 GiB; UVG 12M under 23 GiB)
#SBATCH --job-name=bn_smoke24
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:15:00
#SBATCH --output=/scratch/USER/nika_bitnodes/logs/%x_%j.log
B=/scratch/USER/nika_bitnodes; PY=/work/GROUP/nika_bitnodes/env/bin/python
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/inductor_cache
cd $HOME/Projects/nika_bitnodes/src && mkdir -p ../runs
[ -f ../runs/match24.json ] || $PY grid24.py match || exit 1
$PY grid24.py check || exit 1
$PY - <<'E' > /tmp/s24_$SLURM_JOB_ID.jsonl
import json, grid24 as g
M = json.load(open(g.MATCH)); R = g.B.replace("grid24", "smoke24")
for f in (16, 12, 8):
    for s in ("0.75", "3"):
        r = g.row("bunny", s, "bunny", f"{g.SCR}/bunny", 1, M[f"bunny|{s}"], f, 3, f"{R}/f{f}"); print(json.dumps(r))
print(json.dumps(g.row("uvg", "12", "ready", g.VIDS["ready"], 1, M["uvg|12"], 16, 3, R)))
E
while read -r LINE; do
  mapfile -t ARGS < <(echo "$LINE" | $PY -c "import json,sys; [print(a) for a in json.loads(sys.stdin.read())['args']]")
  OUT=$(echo "$LINE" | $PY -c "import json,sys; a=json.loads(sys.stdin.read())['args']; print(a[a.index('--out')+1])")
  mkdir -p $OUT; echo "=== $OUT"
  $PY bitrun.py "${ARGS[@]}" > $OUT/train.log 2>&1 < /dev/null; echo "exit $?"
  grep -E '^(FINAL|bitrun: (mem|training))|OutOfMemory|Error' $OUT/train.log | cut -c1-400
  $PY -c "import json,sys; e=json.load(open('$OUT/eval.json')); print('n', e['info']['n_params'], 'ep', e['epochs_done'], 's/ep', round(e['s_per_epoch'],3))" 2>/dev/null
done < /tmp/s24_$SLURM_JOB_ID.jsonl
echo SMOKE24 DONE
