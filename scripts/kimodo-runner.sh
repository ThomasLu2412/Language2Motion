#!/usr/bin/env bash
set -euo pipefail
: "${KIMODO_ROOT:?Set KIMODO_ROOT to the prepared upstream installation}"
export PATH="$KIMODO_ROOT/.venv/bin:$PATH"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-"$KIMODO_ROOT/models/checkpoints"}"
export HF_HOME="${HF_HOME:-"$KIMODO_ROOT/.cache/huggingface"}"
cd "$KIMODO_ROOT"
exec "$@"
