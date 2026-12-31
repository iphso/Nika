#!/bin/bash
# site: devel
#SBATCH --job-name=bn_smoke25
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
export PATH=$(dirname $PY):$PATH
# §25 smoke: crops, fused check on the probes, 3-min probe runs under the cap, 3-min HiNeRV runs
$PY probe25.py crops; $PY probe25.py check
S=$B/specs/smoke25_$SLURM_JOB_ID.jsonl
$PY probe25.py specs | grep -E '"name": "(lat8|deep16|seg4)' > $S
while read -r LINE; do
  mapfile -t ARGS < <(echo "$LINE" | $PY -c "
import sitecfg,sys
a=sitecfg.spec_args(sys.stdin.read()); a[a.index('--time_budget')+1]='3'; i=a.index('--out')+1; a[i]=a[i].replace('scale25','smoke25')
print('\n'.join(a))")
  O="${ARGS[-1]}"; mkdir -p $O; echo "=== $O"
  $PY probe25.py run "${ARGS[@]}" > $O/train.log 2>&1 < /dev/null; echo "exit $?"
  grep -E '^(FINAL|bitrun: (mem|training|fused))|OutOfMemory|Error' $O/train.log | cut -c1-400
done < $S
$PY hin25.py specs short | grep -E 'bunny_|jockey_3' | while read -r L; do $PY hin25.py run "$L" < /dev/null 2>&1 | tail -4; done
echo SMOKE25 DONE
