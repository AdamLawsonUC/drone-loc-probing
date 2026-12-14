#!/usr/bin/env python
"""Flight server: receives a frame from the ground-station app, returns a text action and a vertical velocity.

Usage:
  python scripts/80_flight_server.py --dry-run --port 8765                 # no model; measures the network path
  python scripts/80_flight_server.py --policy pattern --port 8765          # no model; climb, hold, descend, hold in turn
  python scripts/80_flight_server.py --policy baro --port 8765             # no model; holds the target on telemetry
  python scripts/80_flight_server.py --model qwen2.5-vl-7b --port 8765     # real policy
  python scripts/80_flight_server.py --model qwen2.5-vl-7b --probes results/<run>/probes/ --steer altitude
  add --config configs/flight_indoor.yaml for the indoor envelope, --save-frames to keep every frame received,
  --save-activations to keep the model's residual stream for every frame (model policy only),
  --floor-m 25 to raise the whole height band at a site with buildings or trees (see "Height band" below)

Endpoints
  GET  /health                       -> {"status", "model", "steer_delta", "uptime_s", "session", "server_time",
                                         "envelope", "prompts"}. server_time lets the app express its timestamps on
                                         the server clock; envelope lets the app check it agrees before flying;
                                         prompts is the bank the app shows as buttons (id, label, instruction).
  POST /act                          multipart: image (jpeg/png), instruction (optional), telemetry (JSON string,
                                     optional: {"ts": s on the server clock, "seq": n, "rel_alt": m, "yaw": deg,
                                     "gimbal_pitch": deg, "lat": deg, "lon": deg, "sats": n, "prompt_id": id,
                                     "prompt_text": typed text, "prompt_n": n, "prompt_ts": s, ...})
                                     -> {"action", "vertical_mps", "raw_text", "probe_readout", "steer_delta",
                                         "server_ms", "frame_ms", "session", "note", "task_id", "prompt_source"}
  POST /steer                        json {"delta": float}   shifts the probe readout by delta; 0 disables

Actions. The config's policy.action_vocab lists the words the model may answer with. Besides climb, hold and
descend the server understands forward, back, left, right (body frame), turn_left, turn_right, tilt_up and
tilt_down (camera). Each reply becomes one short move at the envelope's fixed speeds, returned as vertical_mps,
forward_mps, right_mps, yaw_dps and gimbal_delta_deg. `chosen` is what the model asked for, `action` what the
envelope allowed. Horizontal moves need a geofence: the app sends its distance and bearing from where the run
started, and a move that would carry the drone further out once it is at the radius becomes a hold.

Tasks. {task} in the prompt is what the model is asked to do on this frame. It comes from, in this order:
  1. the pilot, through the app: a button of the config's prompt bank (telemetry prompt_id = an id in `prompts`),
     or text the pilot typed (prompt_id = "free", prompt_text = the text). It stays in force until the next one.
  2. the config's `tasks` list, if it has one: a schedule (id, seconds, instruction) by time since Start.
  3. the config's policy.idle_prompt, a bank id: what the model is told before the pilot has pressed anything.
A fixed-script config sets policy.pilot_prompts: false. Source 1 is then ignored (and noted as
pilot_prompt_ignored), so the model flies the timed list by itself whatever the app sends.
Each bank entry is {id, label, instruction, target}. The target is never shown to the model; it is what
63_score_commands.py marks the moves against. Typed text has no target, so it is logged and left unmarked.
Every frame's row in commands.csv carries task_id, task_text, prompt_source (bank, free, schedule or idle),
prompt_n and prompt_ts, and flights/<session>/prompts.csv has one row for every task given, in order, so the
full list of what the model was asked is on record.
The picture comes before the task text in the model's input. That order matters to the analysis: the image
tokens cannot see the task, so the img_mean readout cannot have learned the pose from what the pilot asked for.

Height band. envelope.floor_m and ceiling_m are heights above the take-off point. --floor-m raises the floor for
a site with buildings or trees (tallest thing inside the fence plus 10 m) and keeps the band the same size, so
the ceiling rises with it; it may not exceed envelope.max_site_floor_m. Height prompts follow the band: {h_low},
{h_mid} and {h_high} in a label or instruction, and the same words as an altitude target, are the floor plus the
offsets in policy.height_levels.

If the environment variable FLIGHT_TOKEN is set, /act and /steer require the header X-Flight-Token with that value.

Every /act call is appended to flights/<session>/commands.csv, with the full telemetry the app sent. With
--save-frames each image is also written to flights/<session>/frames/<seq>.jpg, so a session doubles as labelled
data (image, relative altitude, heading, gimbal pitch, GPS). The envelope in the config is enforced here as well
as in the app: no climb above the ceiling, no descend below the floor, hold on stale frames.

With --save-activations, flights/<session>/activations/<seq>.npz holds, for the forward pass that produced the
action: img_mean (layers x D, mean over the image tokens at the output of each decoder layer), last (layers x D,
the last prompt token, where the action word is predicted), vision_tower (D, the image tokens as they enter layer
0) and n_image_tokens. These are the activations under the flight prompt, while the model is acting; if steering
is on they include its effect. 22_session_activations.py stacks them into the layout the probe scripts read.

Steering: with --probes and --steer <target>, the ridge direction w from <probes>/<model>_<target>_L<layer>_*.npz
is added to the residual stream at the chosen layer as delta * w / (w.w), which shifts a linear probe's readout
by exactly delta. The probe readout (w.x + b on the mean image token) is returned alongside the action.

Note: no `from __future__ import annotations` here; FastAPI needs the real UploadFile type at runtime.
"""
import argparse
import csv
import datetime as dt
import io
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


# ----------------------------------------------------------------------------------------------- prompt bank
RESERVED_PROMPT_IDS = ("free", "idle", "")
MAX_FREE_TEXT_CHARS = 200


def shift_band(cfg: dict, floor_m: float) -> None:
    """Raise the floor for a site with obstacles, keeping the band the same size. Changes cfg in place."""
    env = cfg["envelope"]
    lo = float(env["floor_m"])
    hi = float(env.get("max_site_floor_m", lo))
    if not lo <= floor_m <= hi:
        sys.exit(f"--floor-m {floor_m:g} is outside what this config allows ({lo:g} to {hi:g} m). "
                 f"A site that needs a higher floor is not one to fly with the model.")
    band = float(env["ceiling_m"]) - lo
    env["floor_m"], env["ceiling_m"] = float(floor_m), float(floor_m) + band
    if cfg.get("policy", {}).get("target_altitude_m") is not None:      # the baro policy's target moves with the band
        cfg["policy"]["target_altitude_m"] = float(cfg["policy"]["target_altitude_m"]) + float(floor_m) - lo


def resolve_prompts(cfg: dict) -> list:
    """The config's prompt bank with the height words filled in from the envelope. Exits on a bank that cannot work."""
    env = cfg["envelope"]
    levels = cfg.get("policy", {}).get("height_levels") or {}
    heights = {str(k): int(round(float(env["floor_m"]) + float(v))) for k, v in levels.items()}

    def fill(text: str) -> str:
        for k, v in heights.items():
            text = text.replace("{" + k + "}", str(v))
        return text

    out, seen = [], set()
    for p in cfg.get("prompts") or []:
        pid = str(p.get("id", "")).strip()
        if pid in RESERVED_PROMPT_IDS or pid in seen:
            sys.exit(f"prompt bank: id {pid!r} is missing, reserved or used twice")
        seen.add(pid)
        target = dict(p.get("target") or {})
        if isinstance(target.get("altitude_m"), str):
            if target["altitude_m"] not in heights:
                sys.exit(f"prompt {pid}: altitude target {target['altitude_m']!r} is not in policy.height_levels")
            target["altitude_m"] = heights[target["altitude_m"]]
        if "altitude_m" in target and not float(env["floor_m"]) <= float(target["altitude_m"]) <= float(env["ceiling_m"]):
            sys.exit(f"prompt {pid}: target {target['altitude_m']} m is outside the envelope "
                     f"({env['floor_m']} to {env['ceiling_m']} m), so the model could never reach it")
        text = fill(str(p.get("instruction", ""))).strip()
        if not text or "{" in text:
            sys.exit(f"prompt {pid}: empty instruction, or a placeholder that policy.height_levels does not define")
        out.append({"id": pid, "label": fill(str(p.get("label", pid))), "instruction": text, "target": target or None})
    idle = cfg.get("policy", {}).get("idle_prompt")
    if idle and str(idle) not in seen:
        sys.exit(f"policy.idle_prompt {idle!r} is not an id in the prompt bank")
    return out


def clean_free_text(text) -> str:
    """Typed text as it goes to the model: one line, no control characters, capped in length."""
    text = re.sub(r"\s+", " ", "".join(ch for ch in str(text or "") if ch.isprintable() or ch.isspace())).strip()
    return text[:MAX_FREE_TEXT_CHARS]


# ----------------------------------------------------------------------------------------------- policies
class DryRunPolicy:
    name = "dry-run"

    def act(self, image: Image.Image, instruction: str, telemetry: Optional[dict] = None) -> tuple[str, Optional[float]]:
        return "hold", None


class PatternPolicy:
    """No model. Steps through every action in the config's vocabulary, each followed by a hold, a few seconds each,
    to prove each axis and its sign. With the three-word vocabulary that is climb, hold, descend, hold. The envelope
    still applies. Opposite moves sit next to each other in the vocabulary, so the drone ends up near where it began."""
    name = "pattern"

    def __init__(self, vocab: Optional[list] = None, phase_s: float = 4.0):
        moves = [a for a in (vocab or ["climb", "descend"]) if a != "hold"]
        self.cycle = [x for a in moves for x in (a, "hold")]
        self.phase_s = phase_s
        self.t0 = None

    def act(self, image: Image.Image, instruction: str, telemetry: Optional[dict] = None) -> tuple[str, Optional[float]]:
        if self.t0 is None:
            self.t0 = time.time()
        k = int((time.time() - self.t0) / self.phase_s) % len(self.cycle)
        return self.cycle[k], None


class BaroPolicy:
    """No model. Holds the target altitude from the telemetry's rel_alt with a dead band. This is the
    controller-in-the-loop reference: it shows what the 1 Hz loop and the envelope can do when the altitude
    estimate is perfect, which is the bar the VLM policy is compared against."""
    name = "baro"

    def __init__(self, target_m: float, band_m: float = 0.5):
        self.target, self.band = target_m, band_m

    def act(self, image: Image.Image, instruction: str, telemetry: Optional[dict] = None) -> tuple[str, Optional[float]]:
        alt = (telemetry or {}).get("rel_alt")
        if alt is None:
            return "hold", None
        err = self.target - float(alt)
        return ("climb" if err > self.band else "descend" if err < -self.band else "hold"), None


class SteeringHook:
    """Adds delta * w / (w.w) to the residual stream output of one decoder layer."""

    def __init__(self, w: np.ndarray, positions: str = "all"):
        self.w = w.astype(np.float32)
        self.scale = float(self.w @ self.w)
        self.delta = 0.0
        self.positions = positions
        self._tensor = None

    def __call__(self, module, inputs, output):
        if self.delta == 0.0:
            return output
        import torch
        hs = output[0] if isinstance(output, tuple) else output
        if self._tensor is None or self._tensor.device != hs.device or self._tensor.dtype != hs.dtype:
            self._tensor = torch.tensor(self.w / self.scale, device=hs.device, dtype=hs.dtype)
        hs = hs + self.delta * self._tensor
        return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs


class QwenPolicy:
    def __init__(self, key: str, cfg: dict, probes_dir: Optional[Path], steer_target: Optional[str],
                 capture: bool = False):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        entry = common.model_entry(key)
        self.name = key
        self.cfg = cfg
        dtype = getattr(torch, entry.get("dtype", "bfloat16"))
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(entry["hf_id"], torch_dtype=dtype, device_map="cuda")
        self.processor = AutoProcessor.from_pretrained(entry["hf_id"])
        self.model.eval()
        self.layer_name, self.layers = common.find_decoder_layers(self.model)

        self.hook: Optional[SteeringHook] = None
        self.probe_w = None
        self.probe_b = 0.0
        self.probe_layer = None
        self._readout = []
        if probes_dir and steer_target:
            self._load_probe(probes_dir, key, steer_target, cfg["steering"].get("layer"))

        # Residual-stream capture for --save-activations. Registered after the steering hook, so a steered
        # layer is recorded as steered.
        self.capture = capture
        self.last_acts: Optional[dict] = None
        self._mask = None
        self._cap_img, self._cap_last, self._cap_vt = {}, {}, None
        if capture:
            self.image_token_id = getattr(self.model.config, "image_token_id", None)
            if self.image_token_id is None:
                self.image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            for i, layer in enumerate(self.layers):
                layer.register_forward_hook(self._make_capture(i))
            self.layers[0].register_forward_pre_hook(self._capture_input, with_kwargs=True)

    def _make_capture(self, i: int):
        def hook(module, inputs, output):
            hs = output[0] if isinstance(output, tuple) else output
            m = self._mask
            if m is not None and hs.shape[1] == m.shape[0]:      # the prefill pass only, not the decode steps
                self._cap_img[i] = hs[0][m].float().mean(0).cpu()
                self._cap_last[i] = hs[0][-1].float().cpu()
            return None
        return hook

    def _capture_input(self, module, args, kwargs):
        hs = args[0] if args else kwargs.get("hidden_states")
        m = self._mask
        if hs is not None and m is not None and hs.shape[1] == m.shape[0]:
            self._cap_vt = hs[0][m].float().mean(0).cpu()

    def _load_probe(self, probes_dir: Path, key: str, target: str, layer: Optional[int]) -> None:
        pattern = f"{key}_{target}_L{layer:02d}_*.npz" if layer is not None else f"{key}_{target}_L*_*.npz"
        files = sorted(Path(probes_dir).glob(pattern))
        if not files:
            raise FileNotFoundError(f"no probe matching {pattern} in {probes_dir}")
        f = files[0]
        z = np.load(f)
        self.probe_w = z["w"].astype(np.float32)
        self.probe_b = float(z["b"]) if "b" in z else 0.0
        self.probe_layer = int(re.search(r"_L(\d+)_", f.name).group(1))
        self.hook = SteeringHook(self.probe_w, self.cfg["steering"].get("positions", "all"))
        self.layers[self.probe_layer].register_forward_hook(self.hook)
        self.layers[self.probe_layer].register_forward_hook(self._capture)
        print(f"steering ready: {f.name} at layer {self.probe_layer} ({self.layer_name})")

    def _capture(self, module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        if hs.shape[1] > 1:  # prefill pass only
            x = hs[0].float().mean(0).detach().cpu().numpy()
            self._readout.append(float(self.probe_w @ x + self.probe_b))
        return output

    def set_delta(self, delta: float) -> None:
        if self.hook is not None:
            self.hook.delta = float(delta)

    def act(self, image: Image.Image, instruction: str, telemetry: Optional[dict] = None) -> tuple[str, Optional[float]]:
        import torch
        side = self.cfg["policy"]["image_max_side_px"]
        image.thumbnail((side, side))
        # Picture first, then the text. Keep this order: the image tokens then cannot attend to the task, so a probe
        # on them (img_mean) cannot pick up the pose from what the pilot asked for. Only the last token can.
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        self._readout.clear()
        self.last_acts = None
        if self.capture:
            self._mask = inputs["input_ids"][0] == self.image_token_id
            self._cap_img.clear(); self._cap_last.clear(); self._cap_vt = None
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.cfg["policy"]["max_new_tokens"], do_sample=False)
        if self.capture:
            try:
                L = len(self.layers)
                if len(self._cap_img) == L and int(self._mask.sum()) > 0:
                    f16 = lambda t: np.clip(t.numpy(), -65000.0, 65000.0).astype(np.float16)   # no overflow to inf
                    self.last_acts = {
                        "img_mean": f16(torch.stack([self._cap_img[i] for i in range(L)])),
                        "last": f16(torch.stack([self._cap_last[i] for i in range(L)])),
                        "vision_tower": (f16(self._cap_vt) if self._cap_vt is not None else np.zeros(0, np.float16)),
                        "n_image_tokens": np.int32(int(self._mask.sum())),
                    }
            except Exception as e:  # capture must never break the control loop
                print(f"activation capture failed, turning it off: {e}")
                self.capture = False
            self._mask = None
        raw = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        readout = self._readout[0] if self._readout else None
        return raw, readout


# ----------------------------------------------------------------------------------------------- server
class Server:
    def __init__(self, policy, cfg: dict, session: str, save_frames: bool = False, token: str = "",
                 save_activations: bool = False):
        self.policy = policy
        self.cfg = cfg
        self.session = session
        self.token = token
        self.feedback = ""
        self.n_calls = 0      # frames received in this session, across app restarts and server restarts
        self.t_start = time.time()
        self.last_cmd_time = 0.0
        self.lock = threading.Lock()
        self.log_path = common.ensure_dir(common.ROOT / cfg["logging"]["session_dir"] / session) / "commands.csv"
        self.frames_dir = common.ensure_dir(self.log_path.parent / "frames") if save_frames else None
        self.acts_dir = common.ensure_dir(self.log_path.parent / "activations") if save_activations else None
        # The prompt bank, with height words already filled in. It is written back into cfg so that session.json
        # records the exact text and target of every button, which is what 63_score_commands.py reads.
        cfg["prompts"] = resolve_prompts(cfg)
        self.bank = {p["id"]: p for p in cfg["prompts"]}
        # False in a fixed-script config: the model flies the timed list by itself, and a button or typed task
        # from the app (an older build still shows the box) is ignored and noted, never obeyed.
        self.pilot_prompts = bool(cfg["policy"].get("pilot_prompts", True))
        if not self.pilot_prompts and not (cfg.get("tasks") or []):
            sys.exit("policy.pilot_prompts is false but the config has no `tasks`: the model would never get a task")
        self.fields = list(self.LOG_FIELDS)
        if self.log_path.exists():
            with self.log_path.open(newline="") as f:
                rows = list(csv.reader(f))
            self.n_calls = max(0, len(rows) - 1)                           # continue numbering in a reused session
            if rows and rows[0]:
                self.fields = rows[0]             # a session begun by an older server keeps the columns it has
        else:
            self.log_path.write_text(",".join(self.fields) + "\n")
        # One row per task given, in order: the record of what the model was asked and when.
        self.prompt_log = self.log_path.parent / "prompts.csv"
        self.run_index, self._last_task_key = 0, None
        self._camera_key, self._camera_tries, self._camera_done = None, 0, True
        if self.prompt_log.exists():
            with self.prompt_log.open(newline="") as f:
                runs = [r.get("run") for r in csv.DictReader(f)]
            self.run_index = max([int(r) for r in runs if str(r).isdigit()], default=0)
        else:
            self.prompt_log.write_text(",".join(self.PROMPT_LOG_FIELDS) + "\n")
        common.dump_json(self.log_path.parent / "session.json", {
            "session": session, "policy": policy.name, "config": cfg, "git_hash": common.git_hash(short=False),
            "command": " ".join(sys.argv), "started": dt.datetime.now().isoformat(timespec="seconds"),
            # which machine, GPU, library versions and model snapshot produced this session's activations
            "machine": common.machine_info(policy.name)})

    LOG_FIELDS = ["timestamp", "frame_ts", "rel_alt", "raw_text", "action", "vertical_mps", "probe_readout", "steer_delta",
                  "server_ms", "frame_ms", "note", "seq", "yaw", "gimbal_pitch", "lat", "lon", "sats", "frame_file",
                  "telemetry_json", "task_id", "chosen", "forward_mps", "right_mps", "yaw_dps", "gimbal_delta_deg",
                  "home_dist_m", "task_text", "prompt_source", "prompt_n", "prompt_ts"]
    PROMPT_LOG_FIELDS = ["timestamp", "run", "prompt_n", "prompt_ts", "task_id", "source", "text", "target",
                         "first_frame_file", "first_seq"]

    # Body-frame meaning of each action word: (forward, right, up, clockwise turn, camera tilt), as signs.
    MOVES = {
        "hold": (0, 0, 0, 0, 0),
        "climb": (0, 0, 1, 0, 0), "descend": (0, 0, -1, 0, 0),
        "forward": (1, 0, 0, 0, 0), "back": (-1, 0, 0, 0, 0),
        "right": (0, 1, 0, 0, 0), "left": (0, -1, 0, 0, 0),
        # the same sideways moves under names a model does not read as turning (flight 1121_oval_model01: asked to
        # look around, Qwen answered "left" forty times and slid to the fence without ever turning)
        "slide_right": (0, 1, 0, 0, 0), "slide_left": (0, -1, 0, 0, 0),
        "turn_right": (0, 0, 0, 1, 0), "turn_left": (0, 0, 0, -1, 0),
        "tilt_up": (0, 0, 0, 0, 1), "tilt_down": (0, 0, 0, 0, -1),
    }
    TRAVEL_DIRECTION_DEG = {"forward": 0.0, "right": 90.0, "slide_right": 90.0, "back": 180.0, "left": 270.0,
                            "slide_left": 270.0}

    def vocab(self) -> list:
        return [a for a in self.cfg["policy"].get("action_vocab", ["climb", "hold", "descend"]) if a in self.MOVES]

    def parse_action(self, raw: str) -> str:
        """First vocabulary word in the reply; anything else is a hold. 'turn left' and 'turn-left' count."""
        text = re.sub(r"[\s\-]+", "_", raw.lower().strip())
        best, best_pos = "hold", None
        for a in sorted(self.vocab(), key=len, reverse=True):
            m = re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", text)
            if m and (best_pos is None or m.start() < best_pos):
                best, best_pos = a, m.start()
        return best

    def scheduled_task(self, telemetry: dict) -> tuple[str, str]:
        """(task id, task text) from the config's schedule, by time since the app pressed Start. Loops."""
        tasks = self.cfg.get("tasks") or []
        if not tasks:
            return "", ""
        t = telemetry.get("run_t")
        if t is None:
            t = time.time() - self.t_start
        total = sum(float(k["seconds"]) for k in tasks)
        t = float(t) % total
        for k in tasks:
            if t < float(k["seconds"]):
                return str(k["id"]), str(k["instruction"])
            t -= float(k["seconds"])
        return str(tasks[-1]["id"]), str(tasks[-1]["instruction"])

    def scripted_camera(self, task: dict, telemetry: dict) -> Optional[float]:
        """Camera move, in degrees, that the SCRIPT makes at the start of a timed task, or None.

        A task in the config's timed list may carry camera_deg. When that task begins, the server points the
        camera there itself (the frame is logged with the note camera_set and the model's own choice is kept in
        `chosen` but not flown). Added 12 Dec 2026: the model never tilts the camera back up, so without this
        every frame after the first camera task looks straight down and the probes get one camera angle."""
        if task["source"] != "schedule":
            return None
        tasks = self.cfg.get("tasks") or []
        t = telemetry.get("run_t")
        if not tasks or t is None:
            return None
        t = float(t) % sum(float(k["seconds"]) for k in tasks)
        index = len(tasks) - 1
        for i, k in enumerate(tasks):
            if t < float(k["seconds"]):
                index = i
                break
            t -= float(k["seconds"])
        key = (self.run_index, index)
        if key != self._camera_key:
            self._camera_key, self._camera_tries, self._camera_done = key, 0, False
        target, pitch = tasks[index].get("camera_deg"), telemetry.get("gimbal_pitch")
        if self._camera_done or target is None or pitch is None:
            return None
        if abs(float(pitch) - float(target)) <= 3.0 or self._camera_tries >= 4:
            self._camera_done = True                  # there, or the camera is not answering: stop asking
            return None
        self._camera_tries += 1
        return float(target) - float(pitch)

    def current_task(self, telemetry: dict) -> dict:
        """What the model is asked to do on this frame: {id, text, source, n, ts, target, note}.

        source is bank (a button in the app), free (text the pilot typed), schedule (the config's timed list) or
        idle (nothing given yet). A prompt from the pilot wins over the schedule, unless the config sets
        policy.pilot_prompts: false, in which case it is ignored. An id this server does not know, or empty typed
        text, falls back to the schedule or the idle prompt and says so in note."""
        pid = str(telemetry.get("prompt_id") or "").strip()
        n, ts, note = telemetry.get("prompt_n"), telemetry.get("prompt_ts"), ""
        if pid and not self.pilot_prompts:
            pid, note = "", "pilot_prompt_ignored"   # policy.pilot_prompts: false - the timer alone gives the tasks
        if pid == "free":
            text = clean_free_text(telemetry.get("prompt_text"))
            if text:
                return {"id": "free", "text": text, "source": "free", "n": n, "ts": ts, "target": None, "note": ""}
            note = "empty_prompt"
        elif pid:
            p = self.bank.get(pid)
            if p:
                return {"id": pid, "text": p["instruction"], "source": "bank", "n": n, "ts": ts,
                        "target": p["target"], "note": ""}
            note = "unknown_prompt"
        tid, text = self.scheduled_task(telemetry)
        if tid:
            target = next((k.get("target") for k in self.cfg.get("tasks") or [] if str(k["id"]) == tid), None)
            return {"id": tid, "text": text, "source": "schedule", "n": None, "ts": None, "target": target, "note": note}
        idle = self.bank.get(str(self.cfg["policy"].get("idle_prompt") or ""))
        if idle:
            return {"id": idle["id"], "text": idle["instruction"], "source": "idle", "n": None, "ts": None,
                    "target": idle["target"], "note": note}
        return {"id": "", "text": "", "source": "", "n": None, "ts": None, "target": None, "note": note}

    def log_task_change(self, task: dict, telemetry: dict, frame_file: str) -> None:
        """Append to prompts.csv when the task differs from the previous frame's. Call with the lock held."""
        if telemetry.get("seq") == 1:
            self.run_index += 1                      # the app pressed Start again
        key = (self.run_index, task["source"], task["id"], task["n"], task["text"])
        if key == self._last_task_key:
            return
        self._last_task_key = key
        row = {"timestamp": dt.datetime.now().isoformat(timespec="milliseconds"), "run": self.run_index,
               "prompt_n": task["n"], "prompt_ts": task["ts"], "task_id": task["id"], "source": task["source"],
               "text": task["text"], "target": json.dumps(task["target"], separators=(",", ":")) if task["target"] else "",
               "first_frame_file": frame_file, "first_seq": telemetry.get("seq")}
        with self.prompt_log.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(k) for k in self.PROMPT_LOG_FIELDS])

    def health(self) -> dict:
        env = self.cfg["envelope"]
        return {"status": "ok", "model": self.policy.name,
                "steer_delta": getattr(getattr(self.policy, "hook", None), "delta", 0.0),
                "uptime_s": round(time.time() - self.t_start, 1), "session": self.session,
                "server_time": time.time(), "envelope": env,
                "target_altitude_m": self.cfg["policy"].get("target_altitude_m"), "token_required": bool(self.token),
                "action_vocab": self.vocab(), "n_tasks": len(self.cfg.get("tasks") or []),
                # the targets stay on the server: the app only needs what to show and what the model will read
                "prompts": [{"id": p["id"], "label": p["label"], "instruction": p["instruction"]} for p in self.cfg["prompts"]],
                "idle_prompt": str(self.cfg["policy"].get("idle_prompt") or ""),
                # false: the tasks come from the server's timer only, and the app hides its task controls
                "pilot_prompts": self.pilot_prompts}

    def apply_envelope(self, action: str, telemetry: dict) -> tuple[str, str]:
        env = self.cfg["envelope"]
        note = ""
        alt = telemetry.get("rel_alt")
        ts = telemetry.get("ts")
        if ts is not None and (time.time() - float(ts)) > env["hold_on_stale_s"]:
            return "hold", "stale_frame"
        # The model's moves stop short of the envelope (soft_ceiling_m, soft_floor_m, soft_radius_m, if the config
        # has them), so that an overshoot, wind or barometer drift does not carry the drone to the hard limits,
        # where the app ends the run. Without the soft keys the hard limits are used, as before.
        top = min(env["ceiling_m"], env.get("soft_ceiling_m", env["ceiling_m"]))
        bottom = max(env["floor_m"], env.get("soft_floor_m", env["floor_m"]))
        if alt is not None:
            if action == "climb" and alt >= top:
                action, note = "hold", ("at_ceiling" if alt >= env["ceiling_m"] else "near_ceiling")
            elif action == "descend" and alt <= bottom:
                action, note = "hold", ("at_floor" if alt <= env["floor_m"] else "near_floor")
        if action in self.TRAVEL_DIRECTION_DEG:
            radius = env.get("geofence_radius_m")
            dist, bearing, yaw = telemetry.get("home_dist_m"), telemetry.get("home_bearing_deg"), telemetry.get("yaw")
            if not env.get("max_horizontal_mps"):
                action, note = "hold", "no_horizontal_authority"
            elif radius is not None and (dist is None or bearing is None or yaw is None):
                action, note = "hold", "no_position"          # never translate without knowing where the fence is
            elif radius is not None and dist >= min(radius, env.get("soft_radius_m", radius)):
                # outward if the direction of travel has a component along the line from home to the drone
                travel = float(yaw) + self.TRAVEL_DIRECTION_DEG[action]
                if np.cos(np.radians(travel - float(bearing))) > 0:
                    action, note = "hold", ("at_fence" if dist >= radius else "near_fence")
        if action in ("tilt_up", "tilt_down"):
            pitch = telemetry.get("gimbal_pitch")
            step = float(env.get("gimbal_step_deg", 0) or 0)
            if step <= 0:
                action, note = "hold", "no_gimbal_authority"
            elif pitch is not None:
                # the app clamps the target to the limits, so only refuse when the camera is already at one
                if (action == "tilt_up" and float(pitch) >= env.get("gimbal_max_deg", 0) - 1) or \
                        (action == "tilt_down" and float(pitch) <= env.get("gimbal_min_deg", -90) + 1):
                    action, note = "hold", "gimbal_limit"
        if action != "hold":
            # Half a period: the app already sends one request per period and lets a command expire after two.
            # A tighter gap refused genuine commands whenever network jitter bunched two requests (seen 14 Nov).
            min_gap = 0.5 / env["command_rate_hz"]
            if time.time() - self.last_cmd_time < min_gap:
                action, note = "hold", "rate_limited"
            else:
                self.last_cmd_time = time.time()
        return action, note

    def handle(self, image_bytes: bytes, instruction: Optional[str], telemetry: dict) -> dict:
        t0 = time.time()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        task = self.current_task(telemetry)
        task_id, task_text = task["id"], task["text"]
        if telemetry.get("seq") == 1:
            self.feedback = ""                       # a new run in the app starts without history
        instr = instruction or self.cfg["policy"]["prompt"].format(
            **{**self.cfg["policy"], "task": task_text, "feedback": self.feedback})
        with self.lock:
            self.n_calls += 1
            seq = telemetry.get("seq", self.n_calls)
            # Files are numbered by the server's own counter, not the app's seq: the app restarts seq at 1 on
            # every Start, which overwrote the first flight of indoor_obs02 (19 Nov 2026).
            frame_file = ""
            if self.frames_dir is not None:
                frame_file = f"frames/{self.n_calls:06d}.jpg"
                (self.log_path.parent / frame_file).write_bytes(image_bytes)
            self.log_task_change(task, telemetry, frame_file)
            raw, readout = self.policy.act(img, instr, telemetry)
            acts = getattr(self.policy, "last_acts", None)
            if self.acts_dir is not None and acts is not None:
                np.savez(self.acts_dir / f"{self.n_calls:06d}.npz", instruction=instr, **acts)
            chosen = self.parse_action(raw)
            action, note = self.apply_envelope(chosen, telemetry)
            # Tell the model, next frame, when the fence stopped it. Only the fence: saying it had reached a height
            # or camera limit would hand it part of the state the probes are trying to read from the image.
            if note in ("at_fence", "near_fence") and self.cfg["policy"].get("fence_feedback"):
                self.feedback = self.cfg["policy"]["fence_feedback"].format(move=chosen)
            elif chosen != "hold":
                self.feedback = ""
            note = " ".join(x for x in (note, task["note"]) if x)
            camera_move = self.scripted_camera(task, telemetry)
            if camera_move is not None:
                action, note = "hold", " ".join(x for x in ("camera_set", task["note"]) if x)
        env = self.cfg["envelope"]
        fwd, right, up, turn, tilt = self.MOVES[action]
        vertical = up * float(env["max_vertical_mps"])
        forward_mps = fwd * float(env.get("max_horizontal_mps", 0) or 0)
        right_mps = right * float(env.get("max_horizontal_mps", 0) or 0)
        yaw_dps = turn * float(env.get("yaw_rate_dps", 0) or 0)
        gimbal_delta = tilt * float(env.get("gimbal_step_deg", 0) or 0)
        if camera_move is not None:
            gimbal_delta = round(camera_move, 1)
        server_ms = (time.time() - t0) * 1000
        frame_ms = (time.time() - float(telemetry["ts"])) * 1000 if telemetry.get("ts") else None
        delta = getattr(getattr(self.policy, "hook", None), "delta", 0.0)
        row = {"timestamp": dt.datetime.now().isoformat(timespec="milliseconds"), "frame_ts": telemetry.get("ts"),
               "rel_alt": telemetry.get("rel_alt"), "raw_text": raw.replace("\n", " ").replace(",", ";"),
               "action": action, "vertical_mps": vertical, "probe_readout": readout, "steer_delta": delta,
               "server_ms": round(server_ms, 1), "frame_ms": None if frame_ms is None else round(frame_ms, 1),
               "note": note, "seq": seq, "yaw": telemetry.get("yaw"), "gimbal_pitch": telemetry.get("gimbal_pitch"),
               "lat": telemetry.get("lat"), "lon": telemetry.get("lon"), "sats": telemetry.get("sats"),
               "frame_file": frame_file, "telemetry_json": json.dumps(telemetry, separators=(",", ":")),
               "task_id": task_id, "chosen": chosen, "forward_mps": forward_mps, "right_mps": right_mps,
               "yaw_dps": yaw_dps, "gimbal_delta_deg": gimbal_delta, "home_dist_m": telemetry.get("home_dist_m"),
               "task_text": task_text, "prompt_source": task["source"], "prompt_n": task["n"], "prompt_ts": task["ts"]}
        with self.log_path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(k) for k in self.fields])
        return {"action": action, "vertical_mps": vertical, "forward_mps": forward_mps, "right_mps": right_mps,
                "yaw_dps": yaw_dps, "gimbal_delta_deg": gimbal_delta, "chosen": chosen, "task_id": task_id,
                "prompt_source": task["source"], "prompt_n": task["n"],
                "raw_text": raw, "probe_readout": readout, "steer_delta": delta, "server_ms": round(server_ms, 1),
                "frame_ms": frame_ms, "session": self.session, "note": note}


def build_app(server: Server):
    from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
    app = FastAPI(title="drone-loc-probing flight server")

    def check(token: Optional[str]) -> None:
        if server.token and token != server.token:
            raise HTTPException(status_code=401, detail="missing or wrong X-Flight-Token")

    @app.get("/health")
    def health():
        return server.health()

    @app.post("/act")
    async def act(image: UploadFile = File(...), instruction: Optional[str] = Form(None), telemetry: Optional[str] = Form(None),
                  x_flight_token: Optional[str] = Header(None)):
        check(x_flight_token)
        tel = json.loads(telemetry) if telemetry else {}
        return server.handle(await image.read(), instruction, tel)

    @app.post("/steer")
    def steer(body: dict, x_flight_token: Optional[str] = Header(None)):
        check(x_flight_token)
        delta = float(body.get("delta", 0.0))
        if not hasattr(server.policy, "set_delta") or getattr(server.policy, "hook", None) is None:
            return {"ok": False, "reason": "no steering hook loaded (start with --probes and --steer)"}
        server.policy.set_delta(delta)
        return {"ok": True, "steer_delta": delta}

    return app


def safe_session_name(name: str) -> str:
    """One folder per session: a date typed as 14/12/2026 must not become flights/14/12/2026..."""
    return re.sub(r"[\\/]+", "-", str(name)).strip("-") or "session"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="key from configs/models.yaml")
    ap.add_argument("--dry-run", action="store_true", help="no model; returns hold, for latency tests")
    ap.add_argument("--policy", default=None, choices=["dry-run", "pattern", "baro", "model"],
                    help="default: model if --model is given, else dry-run")
    ap.add_argument("--save-frames", action="store_true", help="write every received image to flights/<session>/frames/")
    ap.add_argument("--save-activations", action="store_true",
                    help="write the residual stream of every forward pass to flights/<session>/activations/ (model policy)")
    ap.add_argument("--probes", type=Path, default=None, help="folder of probe .npz files")
    ap.add_argument("--steer", default=None, help="probe target to steer, e.g. altitude")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--session", default=None, help="flights/<session>; default is a timestamp")
    ap.add_argument("--config", type=Path, default=common.CONFIGS / "flight.yaml")
    ap.add_argument("--floor-m", type=float, default=None,
                    help="raise the floor for a site with buildings or trees (tallest thing inside the fence plus "
                         "10 m); the ceiling and the height prompts rise with it")
    args = ap.parse_args()

    cfg = common.load_yaml(args.config)
    if args.floor_m is not None:
        shift_band(cfg, args.floor_m)
    session = args.session or dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if session != safe_session_name(session):
        print(f"Session name {session!r} has a slash in it, which would put the files in nested folders. "
              f"Using {safe_session_name(session)!r} instead.")
        session = safe_session_name(session)
    kind = args.policy or ("dry-run" if (args.dry_run or not args.model) else "model")
    if kind == "pattern":
        policy = PatternPolicy(cfg["policy"].get("action_vocab"))
    elif kind == "baro":
        policy = BaroPolicy(cfg["policy"].get("target_altitude_m", 30))
    elif kind == "model":
        if not args.model:
            ap.error("--policy model needs --model")
        policy = QwenPolicy(args.model, cfg, args.probes, args.steer, capture=args.save_activations)
    else:
        policy = DryRunPolicy()
    token = common.env_flag("FLIGHT_TOKEN")
    if args.save_activations and kind != "model":
        print("note: --save-activations needs the model policy; nothing will be captured")
    server = Server(policy, cfg, session, save_frames=args.save_frames, token=token,
                    save_activations=args.save_activations and kind == "model")
    env = cfg["envelope"]
    print(f"session {session}  policy {policy.name}  log {server.log_path}")
    print(f"actions: {', '.join(server.vocab())}; tasks: {len(cfg.get('tasks') or [])}; "
          f"horizontal {env.get('max_horizontal_mps', 0)} m/s, fence {env.get('geofence_radius_m', '-')} m, "
          f"turn {env.get('yaw_rate_dps', 0)} deg/s, tilt step {env.get('gimbal_step_deg', 0)} deg")
    print(f"envelope {env['floor_m']} to {env['ceiling_m']} m, {env['max_vertical_mps']} m/s, target "
          f"{cfg['policy'].get('target_altitude_m')} m; token {'required' if token else 'not set'}; "
          f"frames {'saved' if args.save_frames else 'not saved'}; "
          f"activations {'saved' if server.acts_dir is not None else 'not saved'}")
    if server.bank:
        print(f"prompt bank ({len(server.bank)} buttons in the app; before the first one the model is told: "
              f"{cfg['policy'].get('idle_prompt') or 'nothing'}):")
        for p in cfg["prompts"]:
            target = json.dumps(p["target"], separators=(",", ":")) if p["target"] else "not marked"
            print(f"  {p['id']:12s} {p['label']:14s} {target:36s} {p['instruction']}")

    import uvicorn
    uvicorn.run(build_app(server), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
