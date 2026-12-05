#!/usr/bin/env bash
# One standard entry. The outer queue decides when GRPO/next work resumes.
set -uo pipefail
config_name=${1:-sidney_visual_acceptance}
case "$config_name" in
  sidney_visual_acceptance) default_namespace=VisualSteeringSftAcceptance; default_timeout=1800 ;;
  sidney_language) default_namespace=VisualSteeringSftLanguage; default_timeout=0 ;;
  sidney_visual) default_namespace=VisualSteeringSftVisual; default_timeout=0 ;;
  sidney_visual_benchmark) default_namespace=VisualSteeringSftBenchmark; default_timeout=1200 ;;
  *) echo "Unknown SFT config: $config_name" >&2; exit 2 ;;
esac
namespace=${2:-$default_namespace}
runtime=${SFT_RUNTIME:-/data/chenyiteng/deployment-20261202/visual-steering56/rlinf}
training=${SFT_TRAINING:-/data/chenyiteng/deployment-20261202/visual-steering56/training}
python=${SFT_PYTHON:-/home/chenyiteng/venvs/rlinf-7d07-openpi-robotwin/bin/python}
timeout_seconds=${SFT_TIMEOUT_SECONDS:-$default_timeout}
if [[ "$config_name" == sidney_visual && -f "$training/../collection-first-order.json" ]]; then
  "$python" -uB "$training/../ops/collection_first_queue.py" wait-sft || exit $?
fi
if ! [[ "$timeout_seconds" =~ ^[0-9]+$ ]]; then
  echo "Invalid SFT_TIMEOUT_SECONDS" >&2; exit 2
fi
if [[ "$config_name" == sidney_visual_acceptance ]] && ((timeout_seconds < 1 || timeout_seconds > 1800)); then
  echo "Acceptance timeout must be 1..1800 seconds" >&2; exit 2
fi
if [[ "$config_name" == sidney_visual_benchmark ]] && ((timeout_seconds < 1 || timeout_seconds > 1800)); then
  echo "Benchmark timeout must be 1..1800 seconds" >&2; exit 2
fi
run_dir=${SFT_RECEIPT_DIR:-"$training/runs/$config_name-$(date -u +%Y%m%dT%H%M%SZ)-$$"}
mkdir -p "$run_dir"
export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export RLINF_PATH_ENV_MERGE_MODE=override
export RAY_ADDRESS=172.17.0.1:6389
command=("$python" -u -B "$training/acceptance_driver.py" --runtime "$runtime"
  --config-dir "$training/config" --receipt-dir "$run_dir"
  --config-name "$config_name" --namespace "$namespace")
if [[ "$config_name" == sidney_visual_benchmark ]]; then
  command+=(--microbatch "${SFT_MICROBATCH:-1}" --global-batch "${SFT_GLOBAL_BATCH:-16}")
fi
if ((timeout_seconds > 0)); then
  command=(timeout --signal=TERM --kill-after=90s "${timeout_seconds}s" "${command[@]}")
fi
printf '%s\n' "$run_dir"
"${command[@]}" > "$run_dir/driver.log" 2>&1
code=$?
printf '%s\n' "$code" > "$run_dir/exit_code.txt"
printf 'SFT exit=%s receipt=%s\n' "$code" "$run_dir"
if [[ "$config_name" == sidney_visual ]] && ((code == 0)); then
  SFT_RECEIPT_DIR="$run_dir" "$python" -uB "$training/../ops/after_visual_sft_1204.py"
  code=$?
fi
exit "$code"
