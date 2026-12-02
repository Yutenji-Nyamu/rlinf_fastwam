#!/usr/bin/env bash
set -euo pipefail
STAGE=${1:-smoke}
DEPLOY=/data/chenyiteng/deployment-20261202/visual-steering56
DATA=/data/chenyiteng/datasets/visual-steering-20261202
PY=/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=''
DATA_PROXY=${DATA_PROXY:-http://127.0.0.1:7890}
export HTTP_PROXY="$DATA_PROXY"
export HTTPS_PROXY="$DATA_PROXY"
export http_proxy="$DATA_PROXY"
export https_proxy="$DATA_PROXY"
export HF_HUB_DISABLE_XET=1
export HF_HUB_CACHE="$DATA/hf-cache"
export HF_HOME="$DATA/hf-home"
cd "$DEPLOY/data"
if [[ "$STAGE" == smoke ]]; then
    "$PY" -u recover_sources.py
    "$PY" -u build_visual_pair.py --manifest "$DATA/source_manifest.json" \
        --output "$DATA/a2b-smoke2-tcp" --limit-per-source 1
elif [[ "$STAGE" == full ]]; then
    test -f "$DATA/a2b-smoke2-tcp/BUILD_COMPLETE.json"
    "$PY" -u build_visual_pair.py --manifest "$DATA/source_manifest.json" \
        --output "$DATA/a2b-clean100"
else
    echo "stage must be smoke or full" >&2
    exit 2
fi
