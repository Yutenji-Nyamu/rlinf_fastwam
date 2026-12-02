#!/usr/bin/env bash
# The outer task/queue resumes GRPO immediately when this bounded command exits.
# CPU checkpoint inspection is intentionally separate from this GPU slot.
set -uo pipefail
training=${SFT_TRAINING:-/data/chenyiteng/deployment-20261202/visual-steering56/training}
exec bash "$training/launch_sft.sh" sidney_visual_acceptance VisualSteeringSftAcceptance
