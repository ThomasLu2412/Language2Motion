#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

gpu=0
port=18787
policy=Interactive
prewarm=()
usage() {
  printf '%s\n' 'Usage: launch.sh [--gpu INDEX] [--port PORT] [--profile Interactive|E-final-numeric|E-final] [--prewarm]'
}
while (($#)); do
  case "$1" in
    --gpu|--port|--profile)
      (($# >= 2)) || { usage >&2; exit 2; }
      case "$1" in
        --gpu) gpu=$2 ;;
        --port) port=$2 ;;
        --profile) policy=$2 ;;
      esac
      shift 2 ;;
    --prewarm) prewarm=(--prewarm); shift ;;
    --help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
[[ "$gpu" =~ ^[0-9]+$ && "$port" =~ ^[0-9]{1,5}$ ]] && ((10#$port >= 1 && 10#$port <= 65535)) ||
  { usage >&2; exit 2; }
case "$policy" in Interactive|E-final-numeric|E-final) ;; *) usage >&2; exit 2;; esac

export L2M_WORKSPACE="${L2M_WORKSPACE:-"$project_root/data/runtime"}"
export SONIC_ROOT="${SONIC_ROOT:-"$L2M_WORKSPACE/Projects/HMG_plus"}"
export KIMODO_ROOT="${KIMODO_ROOT:-"$L2M_WORKSPACE/Projects/Kimodo"}"
export L2M_ENCODER_DIR="${L2M_ENCODER_DIR:-"$project_root/checkpoints/distilbert-base-uncased"}"
export L2M_T0_PATH="${L2M_T0_PATH:-"$project_root/checkpoints/structured.pt"}"
export L2M_LIBRARY_INDEX="${L2M_LIBRARY_INDEX:-"$project_root/data/runtime/library/index.json"}"
export L2M_CHAIR_DATA="${L2M_CHAIR_DATA:-"$project_root/data/runtime/chair/web.json"}"
export L2M_KIMODO_RUNNER="${L2M_KIMODO_RUNNER:-"$KIMODO_ROOT/local_setup/run.sh"}"
python_bin="${L2M_PYTHON:-"$KIMODO_ROOT/.venv/bin/python"}"
for resource in "$python_bin" "$SONIC_ROOT/gear_sonic_deploy/g1/scene_29dof.xml" \
  "$SONIC_ROOT/gear_sonic_deploy/g1/g1_29dof_old.xml" "$L2M_KIMODO_RUNNER" \
  "$L2M_ENCODER_DIR/config.json" "$L2M_T0_PATH" "$L2M_LIBRARY_INDEX"; do
  [[ -f "$resource" ]] || { printf 'Missing %s\nSee docs/08-reproduction.md\n' "$resource" >&2; exit 1; }
done
[[ -r "$L2M_CHAIR_DATA" ]] ||
  printf 'Chair pages require L2M_CHAIR_DATA. The main editor is available.\n' >&2
export CUDA_VISIBLE_DEVICES="$gpu" TEXT_ENCODER_DEVICE="${TEXT_ENCODER_DEVICE:-cpu}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" TOKENIZERS_PARALLELISM=false
exec "$python_bin" -B -u "$project_root/src/webapp.py" \
  --decision-profile "$policy" --library "$L2M_LIBRARY_INDEX" \
  --structured-nlp "$L2M_T0_PATH" --port "$((10#$port))" "${prewarm[@]}"
