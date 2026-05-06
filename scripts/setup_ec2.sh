#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# setup_ec2.sh — One-shot bootstrap for the AWS EC2 g4dn.xlarge (Deep Learning AMI)
#
# Run ONCE after first SSH into the instance:
#   ssh -i key.pem ubuntu@<EC2_PUBLIC_IP>
#   bash setup_ec2.sh
#
# What it does:
#   1. Installs Docker if missing
#   2. Starts Redis Stack in Docker (vector search enabled, password-protected)
#   3. Installs vLLM in the system Python
#   4. Verifies GPU is visible
#   5. Prints the Redis password — copy it into your local .env
#
# Idempotent: safe to re-run.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# ── Colors ────────────────────────────────────────────────────────────────────
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; BLUE='\033[0;34m'; NC='\033[0m'
log() { echo -e "${BLUE}[setup]${NC} $*"; }
ok()  { echo -e "${GREEN}[ok]${NC} $*"; }
warn(){ echo -e "${YELLOW}[warn]${NC} $*"; }
err() { echo -e "${RED}[err]${NC} $*" >&2; }

# ── 1. GPU check ──────────────────────────────────────────────────────────────
log "Checking GPU…"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  err "nvidia-smi not found. Are you on a GPU instance with drivers installed?"
  err "Use the 'Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu 22.04)'."
  exit 1
fi
nvidia-smi -L
ok "GPU detected."

# ── 2. Install Docker if missing ──────────────────────────────────────────────
if ! command -v docker >/dev/null 2>&1; then
  log "Docker not found — installing…"
  sudo apt-get update -qq
  sudo apt-get install -y -qq docker.io
  sudo systemctl enable --now docker
  sudo usermod -aG docker "$USER"
  warn "You were added to the 'docker' group. Log out and back in for it to apply,"
  warn "or run subsequent docker commands with 'sudo'."
else
  ok "Docker already installed: $(docker --version)"
fi

DOCKER="docker"
if ! docker ps >/dev/null 2>&1; then
  DOCKER="sudo docker"
fi

# ── 3. Start Redis Stack (vector search + password-protected) ────────────────
REDIS_CONTAINER="icd10-redis"
REDIS_PASS_FILE="$HOME/.icd10-redis-password"

if $DOCKER ps --format '{{.Names}}' | grep -q "^${REDIS_CONTAINER}$"; then
  ok "Redis Stack container '${REDIS_CONTAINER}' is already running."
  REDIS_PASS=$(cat "$REDIS_PASS_FILE" 2>/dev/null || echo "<unknown — see $REDIS_PASS_FILE>")
else
  if $DOCKER ps -a --format '{{.Names}}' | grep -q "^${REDIS_CONTAINER}$"; then
    log "Removing stopped Redis container…"
    $DOCKER rm -f "$REDIS_CONTAINER" >/dev/null
  fi

  if [ -f "$REDIS_PASS_FILE" ]; then
    REDIS_PASS=$(cat "$REDIS_PASS_FILE")
    log "Reusing existing Redis password from $REDIS_PASS_FILE"
  else
    REDIS_PASS=$(openssl rand -hex 16)
    umask 077
    echo "$REDIS_PASS" > "$REDIS_PASS_FILE"
    ok "Generated new Redis password → $REDIS_PASS_FILE"
  fi

  log "Starting Redis Stack…"
  $DOCKER run -d \
    --name "$REDIS_CONTAINER" \
    --restart unless-stopped \
    -p 6379:6379 \
    -e REDIS_ARGS="--requirepass $REDIS_PASS --maxmemory 1gb --maxmemory-policy allkeys-lru" \
    redis/redis-stack-server:latest >/dev/null

  # Wait for it to be ready
  for i in {1..15}; do
    if $DOCKER exec "$REDIS_CONTAINER" redis-cli -a "$REDIS_PASS" ping 2>/dev/null | grep -q PONG; then
      ok "Redis Stack is up and responding."
      break
    fi
    sleep 1
  done
fi

# Verify RediSearch module loaded (this is the vector search module)
if $DOCKER exec "$REDIS_CONTAINER" redis-cli -a "$REDIS_PASS" MODULE LIST 2>/dev/null | grep -qi search; then
  ok "RediSearch module loaded — vector search ready."
else
  warn "RediSearch module not detected. Cache may not work. Re-creating container…"
  $DOCKER rm -f "$REDIS_CONTAINER" >/dev/null
  err "Re-run this script."
  exit 1
fi

# ── 4. Install vLLM ───────────────────────────────────────────────────────────
log "Checking vLLM…"
if python3 -c "import vllm" 2>/dev/null; then
  VLLM_VER=$(python3 -c "import vllm; print(vllm.__version__)")
  ok "vLLM already installed: $VLLM_VER"
else
  log "Installing vLLM (this takes ~5-10 min)…"
  pip install --upgrade pip --quiet
  pip install vllm --quiet
  ok "vLLM installed."
fi

# ── 5. Print summary ──────────────────────────────────────────────────────────
PUBLIC_IP=$(curl -s --max-time 3 http://169.254.169.254/latest/meta-data/public-ipv4 || echo "<unknown>")

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo -e "  ${GREEN}EC2 bootstrap complete${NC}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "  Public IP        : $PUBLIC_IP"
echo "  Redis endpoint   : $PUBLIC_IP:6379"
echo "  Redis password   : $REDIS_PASS"
echo "  vLLM endpoint    : http://$PUBLIC_IP:8000   (after starting serve_model.sh)"
echo
echo "  Paste these into your local .env:"
echo "    REDIS_HOST=$PUBLIC_IP"
echo "    REDIS_PORT=6379"
echo "    REDIS_PASSWORD=$REDIS_PASS"
echo "    REDIS_TLS=false"
echo "    VLLM_HOST=$PUBLIC_IP"
echo "    VLLM_PORT=8000"
echo
echo "  Next:"
echo "    1. Upload your finetuned model to ~/finetuned-model/"
echo "    2. screen -S vllm"
echo "    3. bash scripts/serve_model.sh"
echo "    4. Detach with: Ctrl+A then D"
echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
