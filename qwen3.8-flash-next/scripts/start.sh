#!/usr/bin/env bash
# Start the Qwen3.8-Flash-Next Strata server ON THIS MACHINE (single 24 GB card).
#
# What it does, in order:
#   0. No GPU power cap. This recipe runs at the card default (450 W on the
#      3090 Ti, 350 W on the 3090). The 350 W energy knee in ../qwen3.8-27b/
#      was measured for the 27B workload; this model streams its experts from
#      RAM and was never swept. Override with POWER_LIMIT=<watts> if you want.
#   1. Preflight — API key set, model files present, enough free VRAM and RAM.
#      A desktop session (gdm) holds ~530 MiB of VRAM and a browser eats RAM;
#      both are offered up as the fix when the numbers are short.
#   2. docker compose up (compose/docker-compose.yml)
#   3. wait for http://localhost:$PORT/v1/models (TIMEOUT seconds), bail out
#      early on a crash-looping container, then report ctx + VRAM + RAM.
#
# Usage:
#   ./scripts/start.sh
#   API_KEY=... ./scripts/start.sh
#   MODEL_DIR=/path/to/models ./scripts/start.sh
#   FREE_DESKTOP=1 ./scripts/start.sh      # stop gdm without asking
#   FORCE=1 ./scripts/start.sh             # skip the RAM abort
#   TIMEOUT=7200 ./scripts/start.sh        # first start builds the pack
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

COMPOSE_FILE="$PROJECT_DIR/compose/docker-compose.yml"
CONTAINER="strata-qwen38-flash-next"
PORT=${PORT:-8091}
TIMEOUT=${TIMEOUT:-1800}             # seconds to wait for load + pack build
NEED_MIB=23400                       # resident VRAM with the model loaded (measured ~23,556)
NEED_RAM_GB=50                       # experts + KV in system RAM (measured ~52 GB in use)
FREE_DESKTOP=${FREE_DESKTOP:-ask}    # ask | 1 (auto-free) | 0 (never touch it)
POWER_LIMIT=${POWER_LIMIT:-0}        # 0 = leave the card default alone
FORCE=${FORCE:-0}

# Load .env next to the README (simple KEY=value lines), so the same file the
# docs describe is what the container and this script both see.
if [[ -f "$PROJECT_DIR/.env" ]]; then
  set -a; . "$PROJECT_DIR/.env"; set +a
fi

MODEL_DIR=${MODEL_DIR:-$PROJECT_DIR/models}
export MODEL_DIR
API_KEY=${API_KEY:-}
export API_KEY

# ---- 0. optional power limit ------------------------------------------------
if [[ "$POWER_LIMIT" != "0" ]]; then
  echo "==> Capping GPU power limit at ${POWER_LIMIT} W ..."
  sudo nvidia-smi -pl "$POWER_LIMIT" >/dev/null
  nvidia-smi --query-gpu=power.limit,power.draw --format=csv,noheader | sed 's/^/    /'
else
  echo "==> Power: leaving the card default in place (no underclock — see the header note)."
fi

# ---- 1. preflight -----------------------------------------------------------
if [[ -z "$API_KEY" ]]; then
  echo "!! API_KEY is not set. The compose file refuses to start without it." >&2
  echo "   export API_KEY=\$(openssl rand -hex 24)   # or put it in .env" >&2
  exit 1
fi

missing=0
for f in Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
         Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf \
         mmproj-Qwen3.8-Flash-Next-BF16.gguf; do
  if [[ ! -f "$MODEL_DIR/$f" ]]; then
    echo "!! missing model file: $MODEL_DIR/$f" >&2
    missing=1
  fi
done
if (( missing )); then
  echo "   Fetch the 84.5 GB set first: ./scripts/fetch.sh" >&2
  exit 1
fi

STATE=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
USED=${STATE%%,*}; TOTAL=${STATE##*, }
FREE=$(( TOTAL - USED ))
echo "==> GPU: ${USED} MiB used / ${TOTAL} MiB total  ->  ${FREE} MiB free (need ~${NEED_MIB})"

DESKTOP=$(pgrep -a -f 'gnome-shell|Xorg|gnome-remote-desktop' 2>/dev/null | head -5 || true)
if [[ "$FREE" -lt "$NEED_MIB" && -n "$DESKTOP" ]]; then
  echo "==> WARNING: not enough free VRAM and a desktop session is holding the card:"
  echo "$DESKTOP" | sed 's/^/      /'
  echo "    The desktop is worth ~530 MiB; the model needs ~${NEED_MIB} MiB."
  DO_FREE=0
  if [[ "$FREE_DESKTOP" == "1" ]]; then
    DO_FREE=1
  elif [[ "$FREE_DESKTOP" == "ask" ]]; then
    read -r -p "    Free it now (stop gdm)? [y/N] " ans || true
    [[ "${ans:-}" =~ ^[Yy]$ ]] && DO_FREE=1
  fi
  if [[ "$DO_FREE" == "1" ]]; then
    sudo systemctl set-default multi-user.target >/dev/null 2>&1
    sudo systemctl stop gdm 2>/dev/null || true
    sleep 8
    STATE=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
    USED=${STATE%%,*}; FREE=$(( TOTAL - USED ))
    echo "    freed -> ${FREE} MiB free now (default target set to multi-user so it stays off after reboot)"
  else
    echo "    !! continuing anyway — the load will likely OOM (that is the known failure)"
  fi
fi

RAM_AVAIL=$(free -g 2>/dev/null | awk '/^Mem:/ {print $7}' || true)
RAM_AVAIL=${RAM_AVAIL:-0}
echo "==> RAM: ${RAM_AVAIL} GB available (need ~${NEED_RAM_GB} GB for the experts + KV)"
if [[ "$RAM_AVAIL" -lt "$NEED_RAM_GB" && "$FORCE" != "1" ]]; then
  echo "!! Not enough available RAM. Close browsers / the desktop session, or run" >&2
  echo "   FORCE=1 ./scripts/start.sh to try anyway (it will swap and crawl)." >&2
  exit 1
fi

# ---- 2. already running? ----------------------------------------------------
if docker ps --filter name="$CONTAINER" --format '{{.Status}}' | grep -q healthy; then
  echo "Already running and healthy (port $PORT). Nothing to do."
  docker ps --filter name="$CONTAINER" --format '{{.Names}} | {{.Image}} | {{.Status}}'
  exit 0
fi

# ---- 3. bring it up ---------------------------------------------------------
echo "==> Starting Strata ($CONTAINER on port $PORT) ..."
docker compose -f "$COMPOSE_FILE" up -d >/dev/null
echo "==> compose up issued; waiting up to ${TIMEOUT}s for http://localhost:$PORT/v1/models ..."
echo "    (first start also builds the prepared pack — that is the long one)"

START=$(date +%s)
for _ in $(seq 1 $((TIMEOUT / 5))); do
  if curl -sf -o /dev/null -H "Authorization: Bearer $API_KEY" "http://localhost:$PORT/v1/models" 2>/dev/null; then
    CTX=$(curl -s -H "Authorization: Bearer $API_KEY" "http://localhost:$PORT/v1/models" \
          | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"][0]; print(d.get("context_length") or d.get("max_model_len"))' 2>/dev/null || echo "?")
    echo "==> UP after $(( $(date +%s) - START ))s: http://localhost:$PORT  (ctx: $CTX)"
    docker ps --filter name="$CONTAINER" --format '{{.Names}} | {{.Image}} | {{.Status}}'
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
    free -g | awk '/^Mem:/ {print "    RAM used: " $3 " GB of " $2 " GB (" $7 " GB available)"}'
    exit 0
  fi
  # bail out early if the container is crash-looping or already exited
  STATUS=$(docker ps -a --filter name="$CONTAINER" --format '{{.Status}}' || true)
  case "$STATUS" in
    *estarting*|*Exited*)
      echo "==> Container is not staying up ($STATUS). Last 40 log lines:" >&2
      docker logs --tail 40 "$CONTAINER" >&2 || true
      exit 1 ;;
  esac
  sleep 5
done

echo "==> Timed out waiting for /v1/models. Last 40 log lines:" >&2
docker logs --tail 40 "$CONTAINER" >&2 || true
exit 1
