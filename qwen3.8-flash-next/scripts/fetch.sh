#!/usr/bin/env bash
# Fetch the Qwen3.8-Flash-Next GSQ-RCO IQ3_S GGUF set (84.5 GB) — resumable.
#
# Re-run any time: curl -C - continues where it stopped. Files land flat in
# ./models so the compose file can mount the folder as /models as-is (the HF
# repo keeps the shards in an IQ3_S/ subfolder; we flatten them).
#
# Why the loop looks like this: a plain `curl -C -` with a long --max-time
# dies on CDN stalls and can never resume past the cap. So: short rounds
# (MAXTIME, default 30 min), a stall watchdog (abort after 60 s below 256 KiB/s),
# and an unbounded round loop that only gives up after MAX_STALL consecutive
# attempts with zero byte growth.
#
# Usage:
#   ./scripts/fetch.sh
#   RATE=2M ./scripts/fetch.sh          # throttle to 2 MiB/s
#   DIR=/mnt/fast/models ./scripts/fetch.sh
#
# Env: RATE (0 = unlimited), MAXTIME (1800), MAX_STALL (6), MIN_FREE_GB (90)
set -u
BASE="https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DIR="${DIR:-$SCRIPT_DIR/../models}"
RATE="${RATE:-0}"             # curl --limit-rate; 0 = no throttle
MAXTIME="${MAXTIME:-1800}"    # per-attempt cap (s) — short, so a stall costs 30 min max
MAX_STALL="${MAX_STALL:-6}"   # consecutive zero-progress attempts before giving up
MIN_FREE_GB="${MIN_FREE_GB:-90}"

# --- preflight: disk ---------------------------------------------------------
mkdir -p "$DIR"
free_gb=$(df -BG --output=avail "$DIR" 2>/dev/null | tail -1 | tr -dc '0-9')
if [ -n "$free_gb" ] && [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
  echo "ABORT: only ${free_gb}G free on $DIR, need >= ${MIN_FREE_GB}G"; exit 1
fi

RATE_ARGS=()
[ "$RATE" != "0" ] && RATE_ARGS=(--limit-rate "$RATE")

get() {  # get <remote-path> <local-file> <expected-bytes>
  local url="$BASE/$1" out="$DIR/$2" want="$3"
  local round=0 stalls=0 have now
  while :; do
    round=$((round + 1))
    have=$(stat -c%s "$out" 2>/dev/null || echo 0)
    if [ "$have" -ge "$want" ]; then
      echo "OK   $2  $have B  (${round} attempts)"; return 0
    fi
    echo "== $(date -Is) attempt $round: $2 have=$have want=$want ($((have * 100 / want))%)"
    curl -L -C - "${RATE_ARGS[@]}" --max-time "$MAXTIME" \
         --speed-limit 262144 --speed-time 60 \
         --connect-timeout 30 --retry 3 --retry-delay 15 \
         -sS -o "$out" "$url" || true
    now=$(stat -c%s "$out" 2>/dev/null || echo 0)
    if [ "$now" -le "$have" ]; then
      stalls=$((stalls + 1))
      echo "!! $2: no progress ($stalls/$MAX_STALL)"
      if [ "$stalls" -ge "$MAX_STALL" ]; then
        echo "FAIL $2 $now/$want"; return 1
      fi
      sleep 30
    else
      stalls=0
    fi
  done
}

get "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" 54817524224 || exit 1
get "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf" 28800138432 || exit 1
get "mmproj-Qwen3.8-Flash-Next-BF16.gguf"                         "mmproj-Qwen3.8-Flash-Next-BF16.gguf"                         907543008  || exit 1
echo "== $(date -Is) done — 84.5 GB in $DIR"
