#!/bin/bash
# site: devel
#SBATCH --job-name=bn_hsm25
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:25:00
. "${NIKA_ROOT:?submit with cluster/submit.sh}/cluster/env.sh"
export PATH=$(dirname $PY):$PATH
$PY hin25.py specs short | grep -E 'bunny_|jockey_3' | while read -r L; do $PY hin25.py run "$L" < /dev/null 2>&1 | tail -4; done
echo HSMOKE25 DONE
