#!/usr/bin/env bash
# Start the flight server on a rented GPU machine, after cloud/setup.sh. Arguments go to 80_flight_server.py,
# exactly as with docker/run_server.sh on wolfgang:
#   bash cloud/run_server.sh --dry-run
#   bash cloud/run_server.sh --model qwen2.5-vl-7b --config configs/flight_low_schedule.yaml --save-frames --save-activations --session 1212_oval_low01
#   FLIGHT_TOKEN=<secret> bash cloud/run_server.sh ...     # the app must then send the same token
#
# The server listens on 127.0.0.1 only, so nothing on the internet can reach it. The laptop reaches it through
# an SSH tunnel, and the phone goes through the laptop as before (docs/cloud_deploy.md):
#   ssh -o ServerAliveInterval=15 -N -g -L 8765:127.0.0.1:8765 -p <port> root@<address>
# The model is read from the copy cloud/setup.sh downloaded; nothing is fetched at start.
# Stop with Ctrl+C. The session is in flights/<session>/; copy it off with cloud/pack_sessions.sh before the
# machine is destroyed.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${DLP_HOME:-}" ]; then
  if [ -f /workspace/dlp-env.sh ]; then DLP_HOME=/workspace; else DLP_HOME="$HOME"; fi
fi
[ -f "$DLP_HOME/dlp-env.sh" ] || { echo "No $DLP_HOME/dlp-env.sh: run  bash cloud/setup.sh  first." >&2; exit 1; }
# shellcheck disable=SC1091
. "$DLP_HOME/dlp-env.sh"
[ -x "$DLP_PY" ] || { echo "The Python environment at $DLP_PY is gone: run  bash cloud/setup.sh  again." >&2; exit 1; }

if [ -z "${TMUX:-}" ] && [ -z "${STY:-}" ]; then
  echo "NOTE: this shell is not inside tmux. If the SSH window closes, the server stops."
  echo "      Start tmux first (tmux new -A -s flight), then run this again. Carrying on in 5 seconds."
  sleep 5
fi

# shellcheck disable=SC1091
. cloud/clean_env.sh             # the pinned environment only, whatever the rented image brought with it
export HF_HUB_OFFLINE=1          # use the downloaded weights; never wait on the network at start
export PYTHONUNBUFFERED=1
PORT="${PORT:-8765}"
exec "$DLP_PY" scripts/80_flight_server.py --host 127.0.0.1 --port "$PORT" "$@"
