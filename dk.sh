#!/bin/bash
# run a python command in the nika-well image on local GPU1 (torch 2.7.1 / triton 3.3.1, same as cluster); paths from site.env
R=$(cd "$(dirname "$0")" && pwd)
. "$R/site.env" || exit 1
exec docker run --rm --gpus '"device=1"' --shm-size 8g -e PYTHONUNBUFFERED=1 -e TRITON_CACHE_DIR=/w/runs/.triton \
  -v "$R:/w" -v "$LOCAL_NIKA_CORES:$LOCAL_NIKA_CORES:ro" -v "$LOCAL_NIKA_WELL:$LOCAL_NIKA_WELL:ro" -v "$LOCAL_UVG:$LOCAL_UVG:ro" \
  -w /w/src nika-well python3 "$@"
