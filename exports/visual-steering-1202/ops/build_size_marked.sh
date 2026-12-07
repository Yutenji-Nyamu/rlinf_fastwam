#!/bin/bash
set -eu
cd /data/chenyiteng/deployment-20261202/visual-steering56
D=/data2/chenyiteng/visual-steering-20261203/robotwin50
O=/data2/chenyiteng/results/size-ranking-1207
mkdir -p "$O"
exec env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 /home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python -uB data/robotwin50_pipeline.py build --manifest "$D/source_manifest.json" --annotations "$D/annotations" --tasks blocks_ranking_size --limit-per-task 50 --output "$O/marked" --resume
