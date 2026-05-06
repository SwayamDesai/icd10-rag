#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ec2_stop.sh — Stop the vLLM EC2 instance (saves $0.526/hr of compute)
#
# Prereq:
#   - AWS CLI installed: brew install awscli
#   - Configured: aws configure  (paste your access key + secret + region)
#   - Set EC2_INSTANCE_ID in .env or pass as argument
#
# Usage:
#   bash scripts/ec2_stop.sh                    # uses $EC2_INSTANCE_ID from .env
#   bash scripts/ec2_stop.sh i-0xxxxxxxxxxxx    # explicit ID
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

# Load .env if present
if [ -f .env ]; then
  set -a; source .env; set +a
fi

ID="${1:-${EC2_INSTANCE_ID:-}}"
if [ -z "$ID" ]; then
  echo "ERROR: instance ID not provided."
  echo "  Pass it as argument or set EC2_INSTANCE_ID in .env"
  exit 1
fi

echo "Stopping EC2 instance $ID …"
aws ec2 stop-instances --instance-ids "$ID" --output table
echo
echo "✓ Instance is stopping. Compute charges paused."
echo "  EBS storage still costs ~\$0.13/day until terminated."
echo "  Restart with: bash scripts/ec2_start.sh"
