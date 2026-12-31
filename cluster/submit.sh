#!/bin/bash
# sbatch with this site's partition, node excludes and log directory (site.env):
#   cluster/submit.sh [sbatch options] cluster/<job>.sbatch [job args]
# Your own sbatch options come last, so they win. A job script with a "# site: devel" line goes to the devel partition.
set -e
export NIKA_ROOT=$(cd "$(dirname "$0")/.." && pwd)
. "$NIKA_ROOT/site.env"
job= log=%x_%j
for a in "$@"; do
  case $a in
    *.sbatch) job=$a; break ;;
    --array*|-a*) log=%x_%A_%a ;;
  esac
done
[ -f "$job" ] || { sed -n '2,4s/^# *//p' "$0" >&2; exit 2; }
part=$CLUSTER_PARTITION
if grep -q '^# site: devel' "$job"; then part=$CLUSTER_DEVEL_PARTITION; fi
mkdir -p "$NIKA_SCRATCH/logs"
exec sbatch --partition="$part" --output="$NIKA_SCRATCH/logs/$log.log" ${CLUSTER_EXCLUDE:+--exclude="$CLUSTER_EXCLUDE"} "$@"
