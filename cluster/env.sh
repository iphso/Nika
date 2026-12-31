# sourced by every job script: site settings, B / W / PY, cwd = src of the copy that submitted the job
. "${NIKA_ROOT:?submit jobs with cluster/submit.sh}/site.env"
B=$NIKA_SCRATCH; W=$NIKA_WORK; PY=$CLUSTER_PY
export PYTHONUNBUFFERED=1 TORCHINDUCTOR_CACHE_DIR=$B/inductor_cache
cd "$NIKA_ROOT/src"
