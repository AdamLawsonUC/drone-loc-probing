#!/usr/bin/env bash
# Pack flight sessions on a rented machine into one file, to copy to the laptop BEFORE the machine is destroyed.
# A destroyed machine's disk is gone for good.
#   bash cloud/pack_sessions.sh                         every session in flights/
#   bash cloud/pack_sessions.sh 1212_oval_low01 ...     only these sessions
# results/ goes in as well: it holds this machine's check_env and machine_match records, which the paper needs.
# So does data/ if a script has written a manifest there.
# Prints the file, its size and its SHA-256, and the two commands to run on the laptop.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${DLP_HOME:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ]; then DLP_HOME=/workspace; else DLP_HOME="$HOME"; fi
fi
[ -d flights ] || { echo "No flights/ folder here: nothing has been recorded on this machine." >&2; exit 1; }

items=()
if [ "$#" -eq 0 ]; then
  for d in flights/*/; do [ -d "$d" ] && items+=("${d%/}"); done
else
  for s in "$@"; do
    [ -d "flights/$s" ] || { echo "No session flights/$s. Sessions here: $(ls flights | tr '\n' ' ')" >&2; exit 1; }
    items+=("flights/$s")
  done
fi
[ "${#items[@]}" -gt 0 ] || { echo "flights/ is empty." >&2; exit 1; }
[ -d results ] && items+=("results")
if [ -d data ] && [ -n "$(find data -type f ! -name .gitkeep | head -n 1)" ]; then items+=("data"); fi

count() { if [ -d "$1" ]; then find "$1" -name "$2" | wc -l; else echo 0; fi; }

OUT="$DLP_HOME/dlp-cloud-$(date -u +%Y%m%d-%H%M%S).tgz"
tar -czf "$OUT" "${items[@]}"

echo
for s in "${items[@]}"; do
  case "$s" in
    flights/*)
      rows=0
      if [ -f "$s/commands.csv" ]; then rows=$(( $(wc -l < "$s/commands.csv") - 1 )); fi
      echo "  $s: $rows log rows, $(count "$s/frames" '*.jpg') frames, $(count "$s/activations" '*.npz') activation files" ;;
  esac
done
echo
echo "file     $OUT"
echo "size     $(du -h "$OUT" | cut -f1) ($(tar -tzf "$OUT" | wc -l) entries)"
echo "sha256   $(sha256sum "$OUT" | cut -d' ' -f1)"
echo
echo "On the laptop (PowerShell), one line at a time, with this machine's port and address:"
echo "  scp -P <port> root@<address>:$OUT C:\\Dev\\"
echo "  Get-FileHash C:\\Dev\\$(basename "$OUT") -Algorithm SHA256"
echo "The hash must equal the sha256 above. Only then destroy the machine."
