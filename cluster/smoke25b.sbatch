#!/bin/bash
# site: devel
#SBATCH --job-name=bn_25bsm
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:25:00
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
export PATH=$(dirname $PY):$PATH
set -o pipefail
$PY probe25.py specs2 > $B/specs/specs25b.jsonl || exit 1
wc -l $B/specs/specs25b.jsonl
$PY probe25.py check both 2>&1 | grep -E "CHECK|Error|error"
$PY probe25.py speed 2>&1 | grep -E "SPEED|Error|error"
O=$B/runs/scale25/smoke_both; rm -rf $O; mkdir -p $O
mapfile -t ARGS < <(sed -n 5p $B/specs/specs25b.jsonl | $PY -c "import sitecfg,sys; a=sitecfg.spec_args(sys.stdin.read()); a[a.index('--time_budget')+1]='3'; a[a.index('--out')+1]='$O'; [print(x) for x in a]")
$PY probe25.py run "${ARGS[@]}" 2>&1 | grep -E "FINAL|bitrun: (mem|fused|training)|Error|OutOf|total params" | cut -c1-600
echo SMOKE25B DONE
