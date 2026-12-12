# Sourced by cloud/setup.sh, cloud/run_server.sh and cloud/run.sh. Not run by itself.
#
# A rented machine starts from somebody's image, and a framework image (PyTorch NGC, for one) brings its own
# Python packages and CUDA libraries and points environment variables at them. The environment cloud/setup.sh
# builds carries everything it needs except the NVIDIA driver, which the machine provides. So the image's
# pointers are dropped here, and what runs is the pinned environment whatever template the machine was rented with.
if [ -n "${PYTHONPATH:-}" ] || [ -n "${LD_LIBRARY_PATH:-}" ] || [ -n "${PIP_CONSTRAINT:-}" ]; then
  echo "note: ignoring this image's own PYTHONPATH, LD_LIBRARY_PATH and pip constraints"
fi
unset PYTHONPATH PYTHONHOME PIP_CONSTRAINT
# the two folders older NVIDIA container set-ups keep the driver in; harmless where they do not exist
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
