#!/bin/bash
# push this repo to the cluster (code and site.env only); host, directory and ssh agent come from site.env
set -e
cd "$(dirname "$0")"
. ./site.env
if [ -n "$CLUSTER_SSH_SOCK" ]; then export SSH_AUTH_SOCK=$CLUSTER_SSH_SOCK; fi
rsync -rlp --delete --exclude runs --exclude .git --exclude __pycache__ ./ "$CLUSTER_HOST:$CLUSTER_DIR/"
