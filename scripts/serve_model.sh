#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# serve_model.sh — Start vLLM server for the finetuned ICD-10 model
#
# Prerequisites (EC2 g4dn.xlarge, Deep Learning AMI):
#   pip install vllm
#   export MODEL_PATH=/home/ubuntu/finetuned-model  # or adjust below
#
# Usage:
#   bash scripts/serve_model.sh              # foreground
#   screen -S vllm bash scripts/serve_model.sh   # detached screen session
#   tmux new -s vllm "bash scripts/serve_model.sh"  # or tmux
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-./finetuned-model}"
PORT="${VLLM_PORT:-8000}"
HOST="${VLLM_BIND_HOST:-0.0.0.0}"
MAX_LEN="${VLLM_MAX_MODEL_LEN:-2048}"
DTYPE="${VLLM_DTYPE:-float16}"
GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.90}"

# ── Checks ────────────────────────────────────────────────────────────────────
if [ ! -d "$MODEL_PATH" ]; then
  echo "ERROR: Model directory '$MODEL_PATH' not found."
  echo "  1. Run scripts/finetune.py to train, OR"
  echo "  2. Set MODEL_PATH env var to your merged model directory."
  exit 1
fi

PY=$(command -v python3 || command -v python || true)
if [ -z "$PY" ]; then
  echo "ERROR: python not found in PATH."; exit 1
fi
"$PY" -c "import vllm" 2>/dev/null || {
  echo "ERROR: vllm not installed. Run: bash scripts/setup_ec2.sh"
  exit 1
}

# ── Ensure Redis Stack is up (for the FastAPI cache) ─────────────────────────
DOCKER=$(command -v docker || true)
if [ -n "$DOCKER" ]; then
  if ! $DOCKER ps --format '{{.Names}}' 2>/dev/null | grep -q "^icd10-redis$"; then
    echo "WARN: Redis Stack container not running. Run scripts/setup_ec2.sh to start it."
  fi
fi

# ── Launch ────────────────────────────────────────────────────────────────────
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Starting vLLM server"
echo "  Model   : $MODEL_PATH"
echo "  Endpoint: http://$HOST:$PORT/v1"
echo "  dtype   : $DTYPE"
echo "  max-len : $MAX_LEN"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

exec python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "finetuned-icd10" \
    --host "$HOST" \
    --port "$PORT" \
    --dtype "$DTYPE" \
    --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --trust-remote-code \
    --disable-log-requests
