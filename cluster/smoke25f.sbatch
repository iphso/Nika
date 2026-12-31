#!/bin/bash
# site: devel
#SBATCH --job-name=bn_25fsm
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:25:00
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
export PATH=$(dirname $PY):$PATH
$PY probe25.py table 2>&1 | grep -E "TABLE|Error"
for F in 16 12 8; do
  O=$B/runs/scale25/smoke_uvg_f$F; rm -rf $O; mkdir -p $O
  $PY probe25.py specs3 $F 3 jockey > $O/spec.jsonl
  mapfile -t ARGS < <(head -1 $O/spec.jsonl | $PY -c "import sitecfg,sys; a=sitecfg.spec_args(sys.stdin.read()); a[a.index('--out')+1]='$O'; [print(x) for x in a]")
  echo "== frames $F"
  $PY probe25.py run "${ARGS[@]}" 2>&1 | grep -E "FINAL|bitrun: (mem|fused|training)|Error|OutOf|total params" | cut -c1-500
done
echo SMOKE25F DONE
