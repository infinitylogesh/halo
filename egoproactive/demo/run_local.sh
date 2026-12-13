#!/bin/bash
# Start the live demo's local server and keep it running. Needs `modal` installed and logged in for this Python.
#   bash egoproactive/demo/run_local.sh
# Override with: EP_ADAPTER (checkpoint folder on the Modal volume), EP_VIDEOS (folder of held-out .mp4 files),
# EP_CHUNKS (ep_chunks.jsonl), EP_PORT, EP_PYTHON, EP_MAX_HISTORY (4 for the round-1 adapter, which trained with 4),
# EP_SEE=1 for an adapter that writes what it sees before deciding (round 3), EP_CHECK=1 for one that also
# checks its most recent line (round 6), EP_BASE_MODEL for an adapter trained on another base (google/gemma-4-26B-A4B-it).
cd "$(dirname "$0")/../.." || exit 1
ADAPTER="${EP_ADAPTER:-/mnt/halo/checkpoints/sft-e4b-raw-v1/checkpoint-545}"
VIDEOS="${EP_VIDEOS:-$HOME/garage/self/proactive-rl-env/outputs/api/player/videos}"
CHUNKS="${EP_CHUNKS:-$HOME/garage/self/proactive-rl-env/data/ep/ep_chunks.jsonl}"
PY="${EP_PYTHON:-python3}"
"$PY" -c "import modal" 2>/dev/null || { echo "This Python has no 'modal' package. Set EP_PYTHON to one that does."; exit 1; }
exec "$PY" egoproactive/demo/server.py --adapter "$ADAPTER" --videos "$VIDEOS" --chunks "$CHUNKS" --port "${EP_PORT:-8770}" --max_history "${EP_MAX_HISTORY:-50}" ${EP_SEE:+--see} ${EP_CHECK:+--check} ${EP_FOLLOW:+--follow} ${EP_FOLLOW2:+--follow2} ${EP_DONE:+--done} ${EP_REMARK:+--remark} ${EP_HOST:+--host "$EP_HOST"} ${EP_CERT:+--cert "$EP_CERT" --key "$EP_KEY"} ${EP_BASE_MODEL:+--base_model "$EP_BASE_MODEL"}
