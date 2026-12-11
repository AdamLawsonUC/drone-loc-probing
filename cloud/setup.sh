#!/usr/bin/env bash
# One-time setup of a rented GPU machine for the flight server. No Docker. About 10 minutes.
#   bash cloud/setup.sh                 on the rented machine, from the repo root
#   DLP_NO_GPU=1 bash cloud/setup.sh    dry run on any Linux machine: no torch, no model, tests the rest
#
# Any Ubuntu machine with one NVIDIA GPU of 24 GB works: RTX 3090, RTX 4090, A5000, A6000, L4, A10.
# Not the RTX 50 series: torch 2.5.1+cu121, which wolfgang used and this installs, does not run on it.
#
# Steps (safe to run again; what is already there is kept):
#   1. checks the GPU and the free disk space
#   2. builds a Python 3.11 environment with exactly the package versions of wolfgang's Docker image
#      (cloud/requirements.txt), and checks the versions that affect the activations
#   3. downloads Qwen2.5-VL-7B, about 17 GB
#   4. loads the model and times a forward pass with scripts/00_check_env.py, which writes
#      results/<run_id>/check_env.json and env.lock: the record of this machine for the paper
#
# Everything goes under $DLP_HOME (default /workspace if it exists, else $HOME):
#   dlp-venv/    the Python environment          hf/    the model weights
#   dlp-env.sh   where cloud/run_server.sh finds the two
set -euo pipefail
cd "$(dirname "$0")/.."

NO_GPU="${DLP_NO_GPU:-0}"
MODEL_KEY="${MODEL_KEY:-qwen2.5-vl-7b}"
if [ -z "${DLP_HOME:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ]; then DLP_HOME=/workspace; else DLP_HOME="$HOME"; fi
fi
VENV="$DLP_HOME/dlp-venv"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$DLP_HOME/hf}"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nSETUP STOPPED: %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------------------------------------ 1. GPU and disk
say "1/4 GPU and disk"
if [ "$NO_GPU" = "1" ]; then
  echo "DLP_NO_GPU=1: dry run. torch and the model are skipped, so this machine cannot fly the drone."
else
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: this machine has no NVIDIA driver."
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits | head -n 1)"
  GPU_NAME="$(echo "$GPU_LINE" | cut -d, -f1 | xargs)"
  GPU_MB="$(echo "$GPU_LINE" | cut -d, -f2 | xargs)"
  echo "GPU: $GPU_NAME, $GPU_MB MiB, driver $(echo "$GPU_LINE" | cut -d, -f3 | xargs)"
  [ "$GPU_MB" -ge 20000 ] || die "the GPU has $GPU_MB MiB. The model needs about 17 GB: rent a 24 GB card."
  if echo "$GPU_NAME" | grep -q -E 'RTX 50[6-9]0|Blackwell'; then
    die "$GPU_NAME is too new for torch 2.5.1+cu121. Rent an RTX 4090, RTX 3090, A5000 or A6000 instead."
  fi
fi
mkdir -p "$DLP_HOME" "$HF_HOME"
FREE_GB="$(df -BG --output=avail "$DLP_HOME" | tail -n 1 | tr -dc '0-9')"
NEED_GB=40; [ "$NO_GPU" = "1" ] && NEED_GB=3
echo "Free disk in $DLP_HOME: $FREE_GB GB"
if [ "$FREE_GB" -lt "$NEED_GB" ] && [ ! -d "$HF_HOME/hub" ]; then
  die "only $FREE_GB GB free in $DLP_HOME; about $NEED_GB GB is needed. Rent the machine with a 60 GB disk."
fi

# ------------------------------------------------------------------------------------------ 2. environment
say "2/4 Python environment (wolfgang's package versions)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "installing uv (it fetches Python 3.11 and the packages)"
  python3 -m pip install -q uv 2>/dev/null \
    || python3 -m pip install -q --break-system-packages uv 2>/dev/null \
    || { command -v curl >/dev/null 2>&1 && curl -LsSf https://astral.sh/uv/install.sh | sh; } \
    || die "could not install uv. Try by hand:  pip install uv   then run this script again."
fi
command -v uv >/dev/null 2>&1 || die "uv was installed but is not on the PATH. Open a new shell and run this again."
# --seed puts pip in the environment: common.new_run() uses pip freeze to write env.lock
[ -x "$PY" ] || uv venv --seed --python 3.11 "$VENV"

if [ "$NO_GPU" = "1" ]; then
  # everything except torch and the two packages that would pull it in
  grep -v -E '^(accelerate|nnsight)([=<>! ]|$)' cloud/requirements.txt > "$DLP_HOME/dlp-requirements-nogpu.txt"
  uv pip install --python "$PY" -r "$DLP_HOME/dlp-requirements-nogpu.txt"
else
  uv pip install --python "$PY" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
  uv pip install --python "$PY" -r cloud/requirements.txt
fi

DLP_NO_GPU="$NO_GPU" "$PY" - <<'PYEOF' || die "the environment does not match wolfgang's. Delete $VENV and run this script again."
import os
import sys
from importlib import metadata

no_gpu = os.environ.get("DLP_NO_GPU") == "1"
want = {"transformers": "4.57.6", "tokenizers": "0.22.2", "safetensors": "0.8.0", "numpy": "2.1.2",
        "pillow": "10.2.0", "fastapi": "0.162.4", "uvicorn": "0.54.0"}
if not no_gpu:
    want.update({"torch": "2.5.1+cu121", "torchvision": "0.20.1+cu121", "accelerate": "1.15.0"})
bad = []
for name, version in want.items():
    try:
        have = metadata.version(name)
    except metadata.PackageNotFoundError:
        have = "missing"
    if have != version:
        bad.append(f"{name}: have {have}, wolfgang had {version}")
if sys.version_info[:2] != (3, 11):
    bad.append(f"python: have {sys.version.split()[0]}, wolfgang had 3.11")
if bad:
    print("WRONG VERSIONS:\n  " + "\n  ".join(bad))
    sys.exit(1)
print("package versions match wolfgang's: " + ", ".join(f"{k} {v}" for k, v in want.items()))

if not no_gpu:
    import torch
    if not torch.cuda.is_available():
        print("torch cannot see the GPU (torch.cuda.is_available() is False)")
        sys.exit(1)
    major, minor = torch.cuda.get_device_capability(0)
    built_for = [a for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
    if not any(int(a[3:]) // 10 == major for a in built_for):
        print(f"{torch.cuda.get_device_name(0)} (sm_{major}{minor}) is too new for torch 2.5.1+cu121, which is "
              f"built for {' '.join(built_for)}. Rent an RTX 4090, RTX 3090, A5000 or A6000 instead.")
        sys.exit(1)
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    total = float((x @ x).float().abs().sum())
    if not total > 0:
        print("a bfloat16 matrix product on the GPU gave nothing")
        sys.exit(1)
    print(f"GPU works: {torch.cuda.get_device_name(0)}, bfloat16 ok, CUDA build {torch.version.cuda}")
PYEOF

cat > "$DLP_HOME/dlp-env.sh" <<ENVEOF
# written by cloud/setup.sh; read by cloud/run_server.sh
export DLP_PY="$PY"
export HF_HOME="$HF_HOME"
ENVEOF

if [ "$NO_GPU" = "1" ]; then
  say "Dry run finished (steps 3 and 4 need a GPU)"
  echo "Try the server without a model:   bash cloud/run_server.sh --policy pattern --config configs/flight_low_schedule.yaml"
  exit 0
fi

# ------------------------------------------------------------------------------------------ 3. weights
say "3/4 Model weights (about 17 GB the first time)"
HF_ID="$("$PY" -c "import sys, yaml; print(yaml.safe_load(open('configs/models.yaml'))[sys.argv[1]]['hf_id'])" "$MODEL_KEY")"
"$PY" -c "import sys; from huggingface_hub import snapshot_download; print('weights at', snapshot_download(sys.argv[1]))" "$HF_ID"

# ------------------------------------------------------------------------------------------ 4. load and time
say "4/4 Load the model and time a forward pass"
"$PY" scripts/00_check_env.py --models "$MODEL_KEY" | tee "$DLP_HOME/dlp-check.txt"
grep -q -F "ok  $MODEL_KEY" "$DLP_HOME/dlp-check.txt" || die "the model did not load and run. Read the lines above."

say "Setup finished"
echo "Path test, no model:   bash cloud/run_server.sh --dry-run"
echo "The real thing:        bash cloud/run_server.sh --model $MODEL_KEY --config configs/flight_low_schedule.yaml --save-frames --save-activations --session <name>"
echo "Then, on the laptop:   ssh -o ServerAliveInterval=15 -N -g -L 8765:127.0.0.1:8765 -p <port> root@<address>"
