#!/bin/bash
# push this repo to cluster (code only)
export SSH_AUTH_SOCK=${SSH_AUTH_SOCK_CLUSTER:-$SSH_AUTH_SOCK}
rsync -rlp --delete --exclude runs --exclude .git --exclude __pycache__ "$(dirname "$0")/" CLUSTER_LOGIN:Projects/nika_bitnodes/
