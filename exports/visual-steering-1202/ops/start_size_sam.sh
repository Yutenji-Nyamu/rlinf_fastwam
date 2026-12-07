#!/usr/bin/env bash
set -euo pipefail
gpu="${1:?physical GPU 5 or 6}"
port="${2:?local port}"
case "$gpu" in 5|6) ;; *) echo "Expected physical GPU 5 or 6" >&2; exit 2 ;; esac
model_dir=${SIZE_SAM_DIR:-/data2/chenyiteng/models/size-sam}
runtime=${SIZE_SAM_PYTHON:-/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python}
export PYTHONPATH="$model_dir/upstream${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=2
exec "$runtime" -u "$(dirname "$0")/size_sam_service.py" --checkpoint "$model_dir/sam2.1_hiera_tiny.pt" --port "$port"
