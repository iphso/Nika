#!/bin/bash
# run a python command in the nika-well image on local GPU1 (torch 2.7.1 / triton 3.3.1, same as cluster)
exec docker run --rm --gpus '"device=1"' --shm-size 8g -e PYTHONUNBUFFERED=1 -e TRITON_CACHE_DIR=/w/runs/.triton \
  -v /home/USER/Projects/nika-bitnodes:/w -v /home/USER/Projects/Nika-cores:/home/USER/Projects/Nika-cores:ro \
  -v /home/USER/Projects/nika-well:/home/USER/Projects/nika-well:ro \
  -v /home/USER/Projects/Nika/static:/home/USER/Projects/Nika/static:ro \
  -w /w/src nika-well python3 "$@"
