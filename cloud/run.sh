#!/usr/bin/env bash
# Run any repo script on a rented GPU machine in the environment cloud/setup.sh built (the cloud twin of
# docker/run.sh on wolfgang). It uses the model copy that setup downloaded and never fetches anything.
#   bash cloud/run.sh scripts/24_machine_match.py --ref /workspace/ref/flights/1206_oval_model01 --model qwen2.5-vl-7b
#   bash cloud/run.sh scripts/61_sessions_to_manifest.py --sessions 1212_oval_low01 --site oval --out data/manifest_low.csv
#   bash cloud/run.sh scripts/63_score_commands.py --sessions 1212_oval_low01
#   bash cloud/run.sh tests/smoke_low.py
# Stop the flight server first if the script loads the model: two copies do not fit on a 24 GB card.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${DLP_HOME:-}" ]; then
  if [ -f /workspace/dlp-env.sh ]; then DLP_HOME=/workspace; else DLP_HOME="$HOME"; fi
fi
[ -f "$DLP_HOME/dlp-env.sh" ] || { echo "No $DLP_HOME/dlp-env.sh: run  bash cloud/setup.sh  first." >&2; exit 1; }
# shellcheck disable=SC1091
. "$DLP_HOME/dlp-env.sh"
[ -x "$DLP_PY" ] || { echo "The Python environment at $DLP_PY is gone: run  bash cloud/setup.sh  again." >&2; exit 1; }
[ "$#" -gt 0 ] || { echo "Usage: bash cloud/run.sh <script> [arguments]" >&2; exit 1; }

# shellcheck disable=SC1091
. cloud/clean_env.sh             # the pinned environment only, whatever the rented image brought with it
export HF_HUB_OFFLINE=1          # use the downloaded weights; never wait on the network
export PYTHONUNBUFFERED=1
exec "$DLP_PY" "$@"
