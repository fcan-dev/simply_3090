#!/usr/bin/env bash
# Stop the Qwen3.8-Flash-Next Strata server ON THIS MACHINE and report GPU + RAM state.
#
# Usage:
#   ./scripts/stop.sh                  # compose down + state report
#   ./scripts/stop.sh --free-desktop   # also stop gdm to reclaim ~530 MiB of VRAM
#   ./scripts/stop.sh --restore-power  # reset the power limit to the card default
#
# `down` without -v: the prepared pack (strata-data) and the engine package
# (strata-components) stay on disk, so the next start is the fast one. If you
# really want the ~1.4 GB pack gone, add `-v` yourself.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

COMPOSE_FILE="$PROJECT_DIR/compose/docker-compose.yml"
CONTAINER="strata-qwen38-flash-next"

echo "==> Stopping the server (unloading ~50 GB of weights; this takes a moment) ..."
docker compose -f "$COMPOSE_FILE" down --remove-orphans

echo "==> Container state:"
docker ps -a --filter name="$CONTAINER" --format '{{.Names}} | {{.Status}}' || true

echo "==> GPU state:"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
echo "==> GPU processes still resident:"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || echo "    (none)"
echo "==> RAM state:"
free -g | awk '/^Mem:/ {print "    used " $3 " GB of " $2 " GB (" $7 " GB available)"}'

if [[ "${1:-}" == "--free-desktop" ]]; then
  echo "==> Stopping gdm to free desktop VRAM (also sets the default boot target to multi-user) ..."
  sudo systemctl set-default multi-user.target >/dev/null 2>&1
  sudo systemctl stop gdm 2>/dev/null || true
  sleep 6
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
fi

if [[ "${1:-}" == "--restore-power" ]]; then
  DEF=$(nvidia-smi --query-gpu=power.default_limit --format=csv,noheader,nounits)
  echo "==> Restoring GPU power limit to card default (${DEF} W) ..."
  sudo nvidia-smi -pl "$DEF" >/dev/null
  nvidia-smi --query-gpu=power.limit,power.draw --format=csv,noheader
fi
