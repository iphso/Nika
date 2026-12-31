#!/bin/bash
#SBATCH --job-name=bn_hsm25
#SBATCH --partition=PARTITION
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:25:00
#SBATCH --output=/scratch/USER/nika_bitnodes/logs/%x_%j.log
B=/scratch/USER/nika_bitnodes; PY=/work/GROUP/nika_bitnodes/env/bin/python
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/inductor_cache PATH=/work/GROUP/nika_bitnodes/env/bin:$PATH
cd $HOME/Projects/nika_bitnodes/src
$PY hin25.py specs short | grep -E 'bunny_|jockey_3' | while read -r L; do $PY hin25.py run "$L" < /dev/null 2>&1 | tail -4; done
echo HSMOKE25 DONE
