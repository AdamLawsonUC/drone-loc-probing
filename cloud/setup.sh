#!/usr/bin/env bash
# One-time setup of a rented GPU machine for the flight server. No Docker. About 10 minutes.
#   bash cloud/setup.sh                    on the rented machine, from the repo root
#   DLP_TORCH=cu128 bash cloud/setup.sh    force the newer torch (below) on a card that could run wolfgang's
#   DLP_NO_GPU=1 bash cloud/setup.sh       dry run on any Linux machine: no torch, no model, tests the rest
#
# Any Ubuntu machine with one NVIDIA GPU of 24 GB or more works, rented with any template: the template's own
# PyTorch and CUDA libraries are ignored (cloud/clean_env.sh). A plain Ubuntu or CUDA template starts fastest.
#
# Which torch gets installed (everything else is the same on every card):
#   cu121  torch 2.5.1+cu121, what wolfgang had. Chosen on every card it runs on: RTX 3090, RTX 4090, A5000,
#          A6000, RTX 6000 Ada, L4, A10, A40, L40S.
#   cu128  torch 2.7.1+cu128, the nearest later release that runs on the RTX 50 series and the other Blackwell
#          cards (RTX 5090, RTX PRO 6000 Blackwell), where wolfgang's torch does not run. Chosen on those cards.
#          It also runs on the older cards, so DLP_TORCH=cu128 gives one environment for every card.
# A session records which one it ran under (session.json, machine block). Sessions made under different torch
# versions or on different GPU models are compared with scripts/24_machine_match.py before they share a probe.
#
# Steps (safe to run again; what is already there is kept):
#   1. checks the GPU and the free disk space, and picks the torch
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
TORCH_FLAVOUR="${DLP_TORCH:-auto}"
if [ -z "${DLP_HOME:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ]; then DLP_HOME=/workspace; else DLP_HOME="$HOME"; fi
fi
VENV="$DLP_HOME/dlp-venv"
PY="$VENV/bin/python"
export HF_HOME="${HF_HOME:-$DLP_HOME/hf}"

say() { printf '\n== %s\n' "$*"; }
die() { printf '\nSETUP STOPPED: %s\n' "$*" >&2; exit 1; }

# keep the rented image's own Python packages and CUDA libraries out of everything below
# shellcheck disable=SC1091
. cloud/clean_env.sh

case "$TORCH_FLAVOUR" in
  auto|cu121|cu128) ;;
  *) die "DLP_TORCH is '$TORCH_FLAVOUR'. It can be cu121 or cu128, or left unset." ;;
esac

# ------------------------------------------------------------------------------------------ 1. GPU and disk
say "1/4 GPU and disk"
if [ "$NO_GPU" = "1" ]; then
  echo "DLP_NO_GPU=1: dry run. torch and the model are skipped, so this machine cannot fly the drone."
  TORCH_FLAVOUR=none
else
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: this machine has no NVIDIA driver."
  GPU_LINE="$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits | head -n 1)"
  GPU_NAME="$(echo "$GPU_LINE" | cut -d, -f1 | xargs)"
  GPU_MB="$(echo "$GPU_LINE" | cut -d, -f2 | xargs)"
  echo "GPU: $GPU_NAME, $GPU_MB MiB, driver $(echo "$GPU_LINE" | cut -d, -f3 | xargs)"
  [ "$GPU_MB" -ge 20000 ] || die "the GPU has $GPU_MB MiB. The model needs about 17 GB: rent a card with 24 GB or more."
  # the RTX 50 series and the Blackwell workstation cards: wolfgang's torch has no code for them
  NEW_CARD=0
  if echo "$GPU_NAME" | grep -q -E 'RTX 50[6-9]0|Blackwell'; then NEW_CARD=1; fi
  if [ "$TORCH_FLAVOUR" = "auto" ]; then
    if [ "$NEW_CARD" = "1" ]; then TORCH_FLAVOUR=cu128; else TORCH_FLAVOUR=cu121; fi
  elif [ "$TORCH_FLAVOUR" = "cu121" ] && [ "$NEW_CARD" = "1" ]; then
    die "DLP_TORCH=cu121 was asked for, but torch 2.5.1+cu121 does not run on $GPU_NAME. Leave DLP_TORCH unset."
  fi
fi
case "$TORCH_FLAVOUR" in
  cu121) TORCH_VERSION=2.5.1; VISION_VERSION=0.20.1 ;;
  cu128) TORCH_VERSION=2.7.1; VISION_VERSION=0.22.1 ;;
  none)  TORCH_VERSION=""; VISION_VERSION="" ;;
esac
if [ "$TORCH_FLAVOUR" = "cu121" ]; then
  echo "torch: 2.5.1+cu121, the same as wolfgang."
elif [ "$TORCH_FLAVOUR" = "cu128" ]; then
  echo "torch: 2.7.1+cu128. NOT the same as wolfgang (2.5.1+cu121)."
  echo "       Every other package is pinned as on wolfgang. Each session records the torch it ran under."
  echo "       Fly all the data flights under one torch, and run the machine check (docs/cloud_deploy.md, Test 4)"
  echo "       before sessions from here share a probe with sessions from another torch or GPU model."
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
  uv pip install --python "$PY" -r "$DLP_HOME/dlp-requirements-nogpu.txt" \
    || die "the packages in cloud/requirements.txt did not install. Read the lines above; check the internet connection."
else
  uv pip install --python "$PY" "torch==$TORCH_VERSION" "torchvision==$VISION_VERSION" \
    --index-url "https://download.pytorch.org/whl/$TORCH_FLAVOUR" \
    || die "torch $TORCH_VERSION+$TORCH_FLAVOUR did not install from download.pytorch.org. Read the lines above; check the internet connection and run this again."
  uv pip install --python "$PY" -r cloud/requirements.txt \
    || die "the packages in cloud/requirements.txt did not install. Read the lines above; check the internet connection."
fi

DLP_NO_GPU="$NO_GPU" DLP_TORCH_WANT="$TORCH_VERSION+$TORCH_FLAVOUR" DLP_VISION_WANT="$VISION_VERSION+$TORCH_FLAVOUR" \
  "$PY" - <<'PYEOF' || die "the environment is not the one this setup pins. Delete $VENV and run this script again."
import os
import sys
from importlib import metadata

no_gpu = os.environ.get("DLP_NO_GPU") == "1"
want = {"transformers": "4.57.6", "tokenizers": "0.22.2", "safetensors": "0.8.0", "numpy": "2.1.2",
        "pillow": "10.2.0", "fastapi": "0.162.4", "uvicorn": "0.54.0"}
if not no_gpu:
    want.update({"torch": os.environ["DLP_TORCH_WANT"], "torchvision": os.environ["DLP_VISION_WANT"],
                 "accelerate": "1.15.0"})
bad = []
for name, version in want.items():
    try:
        have = metadata.version(name)
    except metadata.PackageNotFoundError:
        have = "missing"
    if have != version:
        bad.append(f"{name}: have {have}, this setup pins {version}")
if sys.version_info[:2] != (3, 11):
    bad.append(f"python: have {sys.version.split()[0]}, this setup pins 3.11")
if bad:
    print("WRONG VERSIONS:\n  " + "\n  ".join(bad))
    sys.exit(1)
print("package versions are the pinned ones: " + ", ".join(f"{k} {v}" for k, v in want.items()))

if not no_gpu:
    import torch
    if not torch.cuda.is_available():
        print("torch cannot see the GPU (torch.cuda.is_available() is False)")
        sys.exit(1)
    major, minor = torch.cuda.get_device_capability(0)
    built_for = [a for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
    if not any(int(a[3:]) // 10 == major for a in built_for):
        print(f"{torch.cuda.get_device_name(0)} (sm_{major}{minor}) is too new for torch {torch.__version__}, which "
              f"is built for {' '.join(built_for)}.")
        if torch.__version__.startswith("2.5.1"):
            print("Run the setup again with the newer torch:\n  DLP_TORCH=cu128 bash cloud/setup.sh")
        else:
            print("Rent an RTX 4090 or RTX 3090 instead.")
        sys.exit(1)
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    total = float((x @ x).float().abs().sum())
    if not total > 0:
        print("a bfloat16 matrix product on the GPU gave nothing")
        sys.exit(1)
    print(f"GPU works: {torch.cuda.get_device_name(0)}, bfloat16 ok, torch {torch.__version__}")
PYEOF

cat > "$DLP_HOME/dlp-env.sh" <<ENVEOF
# written by cloud/setup.sh; read by cloud/run_server.sh and cloud/run.sh
export DLP_PY="$PY"
export HF_HOME="$HF_HOME"
export DLP_TORCH="$TORCH_FLAVOUR"
ENVEOF

if [ "$NO_GPU" = "1" ]; then
  say "Dry run finished (steps 3 and 4 need a GPU)"
  echo "Try the server without a model:   bash cloud/run_server.sh --policy pattern --config configs/flight_low_schedule.yaml"
  exit 0
fi

# ------------------------------------------------------------------------------------------ 3. weights
say "3/4 Model weights (about 17 GB the first time)"
HF_ID="$("$PY" -c "import sys, yaml; print(yaml.safe_load(open('configs/models.yaml'))[sys.argv[1]]['hf_id'])" "$MODEL_KEY")"
"$PY" -c "import sys; from huggingface_hub import snapshot_download; print('weights at', snapshot_download(sys.argv[1]))" "$HF_ID" \
  || die "the model did not download from Hugging Face. Run this script again: it carries on from what it has."

# ------------------------------------------------------------------------------------------ 4. load and time
say "4/4 Load the model and time a forward pass"
"$PY" scripts/00_check_env.py --models "$MODEL_KEY" | tee "$DLP_HOME/dlp-check.txt"
grep -q -F "ok  $MODEL_KEY" "$DLP_HOME/dlp-check.txt" || die "the model did not load and run. Read the lines above."

say "Setup finished (torch $TORCH_VERSION+$TORCH_FLAVOUR)"
echo "Path test, no model:   bash cloud/run_server.sh --dry-run"
echo "The real thing:        bash cloud/run_server.sh --model $MODEL_KEY --config configs/flight_low_schedule.yaml --save-frames --save-activations --session <name>"
echo "Then, on the laptop:   ssh -o ServerAliveInterval=15 -N -g -L 8765:127.0.0.1:8765 -p <port> root@<address>"
