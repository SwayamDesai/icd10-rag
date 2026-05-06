#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ec2_start.sh — Start the vLLM EC2 instance and print the new public IP
#
# A stopped instance gets a NEW public IP each time it starts (unless you
# attached an Elastic IP, which costs $0.005/hr while unassociated — skip it).
# This script prints the new IP so you can update VLLM_HOST and REDIS_HOST
# in .env.
#
# Usage:
#   bash scripts/ec2_start.sh                    # uses $EC2_INSTANCE_ID from .env
#   bash scripts/ec2_start.sh i-0xxxxxxxxxxxx    # explicit ID
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

if [ -f .env ]; then
  set -a; source .env; set +a
fi

ID="${1:-${EC2_INSTANCE_ID:-}}"
if [ -z "$ID" ]; then
  echo "ERROR: instance ID not provided."
  exit 1
fi

echo "Starting EC2 instance $ID …"
aws ec2 start-instances --instance-ids "$ID" >/dev/null

echo "Waiting for instance to enter 'running' state…"
aws ec2 wait instance-running --instance-ids "$ID"

PUBLIC_IP=$(aws ec2 describe-instances \
  --instance-ids "$ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' \
  --output text)

echo
echo "✓ Instance running."
echo
echo "  Public IP: $PUBLIC_IP"
echo
echo "  Update .env:"
echo "    VLLM_HOST=$PUBLIC_IP"
echo "    REDIS_HOST=$PUBLIC_IP"
echo
echo "  SSH:"
echo "    ssh -i your-key.pem ubuntu@$PUBLIC_IP"
echo
echo "  vLLM starts ~30 seconds after SSH login if you have it in screen/tmux."
