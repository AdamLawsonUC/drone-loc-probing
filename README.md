# drone-loc-probing

Does the VLM flying a drone also know where the drone is? Probing Qwen2.5-VL, AeroVLA and an aerial-finetuned
variant for altitude, map-relative position and localisation uncertainty, with causal tests on real DJI Mini 3
flights. Plan: the "Drone Localisation Probing: Experiment Plan" doc.

## Layout

```
configs/        models.yaml, sites.yaml, probes.yaml, flight.yaml
scripts/        numbered scripts; common.py holds run-folder and provenance helpers
data/           manifest_real.csv, manifest.csv (sim slice), tiles/, dem/, frames/   (frames out of git)
flights/        <id>/*.SRT *.txt *.MP4 notes.yaml commands.csv                        (MP4s out of git)
activations/    <model>/<split>/layer_XX_<position>.npy                               (out of git)
results/        <run_id>/ ... every script writes here, never elsewhere
figures/        one file per paper figure
docker/         Dockerfile and run scripts for the A100
cloud/          the same server on a rented GPU, no Docker: setup.sh, run_server.sh, run.sh, pack_sessions.sh
android/        the "Probe flight" screen for the DJI MSDK app, as source files and one patch
docs/           hardware_bringup.md: the test order from server check to outdoor flight;
                data_collection_protocol.md: how a data flight is flown; cloud_deploy.md: deploy and test on a rented GPU
```

## Phase 0 quick start (laptop or A100, no Docker)

```
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision   # pick the CUDA tag for your driver
pip install -r requirements.txt
python scripts/00_check_env.py                      # environment only
python scripts/00_check_env.py --models qwen2.5-vl-7b aerovla   # loads each model, hooks it, times a forward pass
```

`00_check_env.py` prints one line per model (loaded, decoder layer count, forward-pass seconds) and writes
`results/<run_id>/env.lock` so the first working environment is pinned.

## Flight server (A100)

Two steps, so the network path is measured before the model is involved:

```
# 1. latency of the path only (no model)
python scripts/80_flight_server.py --dry-run --port 8765
python scripts/client_latency_test.py --server http://<a100-host>:8765 --image tests/sample.jpg --n 30   # from the laptop in the field

# 2. with the model
python scripts/80_flight_server.py --model qwen2.5-vl-7b --port 8765
```

Hardware bring-up, stage by stage, is in `docs/hardware_bringup.md`; the app side is in `android/README.md`.
Indoor flights with a Ryze Tello (no phone app: `scripts/81_tello_client.py` on the laptop, with
`configs/flight_tello_indoor.yaml` on the server) are in `docs/tello_indoor.md`.
Other policies for testing without the model: `--policy pattern` (climb, hold, descend, hold in turn) and
`--policy baro` (holds the target altitude from telemetry). `--config configs/flight_indoor.yaml` selects the
indoor envelope and `--save-frames` keeps every frame received.

Endpoints: `GET /health`, `POST /act` (multipart `image`, optional `instruction`, optional `telemetry` JSON),
`POST /steer` (`{"delta": 30.0}` shifts the probe readout by that much in its own units; `0` disables).
Every `/act` call is appended to `flights/<session>/commands.csv`.

Outdoor model flights use `configs/flight_explore.yaml`: 15 to 45 m, a 40 m fence, and a bank of tasks that the
pilot gives the model from buttons in the app (or by typing). Every task given is listed in
`flights/<session>/prompts.csv`. `--floor-m <m>` raises the band at a site with buildings or trees. The procedure is
`docs/data_collection_protocol.md`; `python tests/smoke_prompts.py` checks the server, the bank and scripts 61 and
63 without a GPU or a drone.

Docker on the A100:

```
docker build -t drone-loc-probing -f docker/Dockerfile .
docker/run_server.sh --dry-run                      # path test
docker/run_server.sh --model qwen2.5-vl-7b          # real
```

The container mounts the repo at `/work` and the Hugging Face cache at `/hf`, so code edits and downloaded
weights never require a rebuild.

Low flights (11 Dec 2026) use `configs/flight_low_schedule.yaml`: 2 to 20 m, an area 20 m across, and the standard
pass on a timer with no buttons (`policy.pilot_prompts: false`); `python tests/smoke_low.py` checks it.

Without wolfgang, the server runs on a rented 24 GB GPU with the same package versions and no Docker:
`bash cloud/setup.sh` once, then `bash cloud/run_server.sh` with the same arguments as `docker/run_server.sh`.
Deploy and test steps are in `docs/cloud_deploy.md`. On an RTX 50 series card, which wolfgang's torch does not
run on, the setup installs torch 2.7.1+cu128 instead and says so; every other package stays the same. `scripts/24_machine_match.py` replays recorded frames on the
new machine and compares the activations with the stored ones; `python tests/smoke_machine_match.py` checks the
script itself. Every session's `session.json` now records the machine, GPU, library versions and model snapshot.

## Probes (after flights)

```
docker/run.sh scripts/20_extract_activations.py --model qwen2.5-vl-7b --manifest data/manifest_real.csv --positions img_mean last --prompts neutral targeted --out activations/
python scripts/30_train_probes.py --acts activations/qwen2.5-vl-7b --targets altitude heading pitch --split site_heldout --out results/
python scripts/31_baselines.py --manifest data/manifest_real.csv --acts activations/ --probes_run results/<run_id> --out results/
python tests/smoke_phase1.py      # checks 30 and 31 on synthetic data, no GPU needed
```

## Manifest columns

frame_id, site_or_scene, source (real|sim), split, flight_id, timestamp, x, y, altitude_agl, altitude_baro,
yaw, pitch, lat, lon, tile_id, tile_rotation, u, v, yaw_rel_tile, localisability, sun_azimuth, ground_class

## Rules every script follows

- Seeds on the command line, written to `results/<run_id>/seeds.txt`.
- Nothing written outside a run folder; figures read CSVs only.
- `common.new_run()` creates the run folder with config copy, git hash, seeds and env.lock.
