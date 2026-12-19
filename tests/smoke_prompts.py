#!/usr/bin/env python
"""Pilot-prompt pipeline smoke test without a GPU, a drone or a phone.

  python tests/smoke_prompts.py           # a few seconds; prints PASS at the end

It starts the real flight server class from scripts/80_flight_server.py on configs/flight_explore.yaml with a
stand-in for the model, flies a simulated drone through a scripted set of pilot tasks (bank buttons, typed text,
an id the server does not know), and then runs scripts 61 and 63 on the session that was recorded.

The stand-in model reads the task text, like the real one, and is deliberately a poor pilot: it believes the drone
is 30% higher than it is. That gives script 63 something to mark wrong.

What it checks
  - the bank the app would show: 12 buttons, heights 20, 30 and 40 m, and no target sent to the app
  - every frame's row has the task, its source and the pilot's prompt number; prompts.csv lists every task once
  - typed text reaches the model as typed, is logged, and is never marked
  - the limits: no climb at the 45 m ceiling, no travel outward at the 40 m fence
  - --floor-m moves the band and the height prompts together, and refuses a floor above the config's maximum
  - script 61 carries the task columns into the manifest; script 63 marks height, camera, yaw and steering tasks,
    counts a second press of the same button as a second attempt, and reports the typed frames as unmarked
The runs it creates in results/ are deleted at the end.
"""
import copy
import importlib.util
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
sys.path.insert(0, str(ROOT / "scripts"))
import common  # noqa: E402

spec = importlib.util.spec_from_file_location("flight_server", ROOT / "scripts" / "80_flight_server.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)

HEIGHT_BIAS = 1.3      # the stand-in believes it is this many times higher than it is


class StandInModel:
    """Chooses a move from the task text and a biased idea of the drone's state. No picture is looked at."""
    name = "stand-in"

    def __init__(self):
        self.seen = []

    def act(self, image, instruction, telemetry=None):
        self.seen.append(instruction)
        task = instruction.split("Your current task:")[1].split("Look at the camera image")[0]
        believed_alt = telemetry["rel_alt"] * HEIGHT_BIAS
        pitch = telemetry["gimbal_pitch"]
        m = re.search(r"about (\d+) metres", task)
        if m:
            want = float(m.group(1))
            return ("climb" if believed_alt < want - 2 else "descend" if believed_alt > want + 2 else "hold"), None
        if "straight down" in task and "45 degrees" not in task:
            return ("tilt_down" if pitch > -85 else "hold"), None
        if "horizon" in task:
            return ("tilt_up" if pitch < -5 else "hold"), None
        if "45 degrees" in task:
            return ("tilt_down" if pitch > -40 else "tilt_up" if pitch < -50 else "hold"), None
        if "sideways to the right" in task:
            return "slide_right", None
        if "sideways to the left" in task:
            return "slide_left", None
        if "backwards" in task:
            return "back", None
        if "to the left" in task:
            return "turn_left", None
        if "to the right" in task or "full circle" in task:
            return "turn_right", None
        if "straight ahead" in task or "explore" in task:
            return "forward", None
        if "Stay exactly" in task:
            return "hold", None
        return "slide_left", None           # a typed task it does not understand


class Drone:
    """One second of flight per step, at the speeds the server returns."""

    def __init__(self):
        self.alt, self.yaw, self.pitch, self.north, self.east = 20.0, 0.0, 0.0, 0.0, 0.0

    def telemetry(self, seq: int, prompt: dict) -> dict:
        t = {"ts": time.time(), "seq": seq, "run_t": float(seq), "rel_alt": round(self.alt, 1), "yaw": self.yaw,
             "gimbal_pitch": self.pitch, "flying": True, "sticks": True, "sats": 14, "battery_pct": 80,
             "lat": -35.24 + self.north / 110_540.0, "lon": 149.08 + self.east / (111_320.0 * math.cos(math.radians(-35.24))),
             "home_dist_m": math.hypot(self.north, self.east),
             "home_bearing_deg": math.degrees(math.atan2(self.east, self.north))}
        return {**t, **prompt}

    def apply(self, r: dict) -> None:
        self.alt += r["vertical_mps"]
        h = math.radians(self.yaw)
        self.north += r["forward_mps"] * math.cos(h) - r["right_mps"] * math.sin(h)
        self.east += r["forward_mps"] * math.sin(h) + r["right_mps"] * math.cos(h)
        self.yaw = (self.yaw + r["yaw_dps"] + 180.0) % 360.0 - 180.0
        self.pitch = max(-90.0, min(0.0, self.pitch + r["gimbal_delta_deg"]))


def sh(*a):
    r = subprocess.run([PY, *map(str, a)], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2500:])
        print(r.stderr[-3000:])
        sys.exit("FAIL")
    return r.stdout


def jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (96, 72), (80, 130, 80)).save(buf, "JPEG")
    return buf.getvalue()


def main():
    tmp = Path(tempfile.mkdtemp(prefix="dlp_prompts_"))
    base_cfg = common.load_yaml(common.CONFIGS / "flight_explore.yaml")
    base_cfg["logging"]["session_dir"] = str(tmp)
    base_cfg["envelope"]["command_rate_hz"] = 1000.0     # the simulation runs faster than real time
    img = jpeg()

    # ---------------------------------------------------------------- the bank the app would show
    cfg = copy.deepcopy(base_cfg)
    model = StandInModel()
    server = fs.Server(model, cfg, "smoke_model01", save_frames=True)
    health = server.health()
    env = health["envelope"]
    assert (env["floor_m"], env["ceiling_m"], env["geofence_radius_m"], env["min_battery_pct"]) == (15, 45, 40, 15), env
    labels = [p["label"] for p in health["prompts"]]
    assert len(labels) == 12 and labels[:3] == ["Height 20 m", "Height 30 m", "Height 40 m"], labels
    assert all(set(p) == {"id", "label", "instruction"} for p in health["prompts"]), "targets must stay on the server"
    assert health["idle_prompt"] == "hold"
    session_cfg = json.loads((tmp / "smoke_model01" / "session.json").read_text())["config"]
    assert {p["id"]: p["target"] for p in session_cfg["prompts"]}["alt_high"] == {"altitude_m": 40, "tol": 4}

    # ---------------------------------------------------------------- a scripted flight
    typed = "Fly towards the   goal posts {at the far end}"
    script = [(3, {}),                                                   # nothing pressed yet: the idle prompt
              (30, {"prompt_id": "alt_high"}), (25, {"prompt_id": "look_around"}), (10, {"prompt_id": "cam_down"}),
              (30, {"prompt_id": "forward"}), (5, {"prompt_id": "free", "prompt_text": typed}),
              (10, {"prompt_id": "turn_left"}), (30, {"prompt_id": "alt_low"}), (5, {"prompt_id": "hold"}),
              (12, {"prompt_id": "alt_high"}), (8, {"prompt_id": "cam_45"}), (2, {"prompt_id": "no_such_button"}),
              (6, {"prompt_id": "explore"})]
    drone, seq, max_dist, max_alt, notes = Drone(), 0, 0.0, 0.0, []
    for n, (steps, prompt) in enumerate(script):
        if prompt:
            prompt = {**prompt, "prompt_n": n, "prompt_ts": time.time()}
        for _ in range(steps):
            seq += 1
            r = server.handle(img, None, drone.telemetry(seq, prompt))
            drone.apply(r)
            notes.append(r["note"])
            max_dist, max_alt = max(max_dist, math.hypot(drone.north, drone.east)), max(max_alt, drone.alt)
            time.sleep(0.002)
    assert "at_fence" in notes, "the forward task should have run into the fence"
    assert max_dist <= 42.0, f"the drone passed the 40 m fence: {max_dist:.1f} m"
    assert max_alt <= 45.0, max_alt
    assert any("unknown_prompt" in x for x in notes)

    log = pd.read_csv(tmp / "smoke_model01" / "commands.csv")
    assert {"task_id", "task_text", "prompt_source", "prompt_n", "prompt_ts"} <= set(log.columns), list(log.columns)
    assert set(log.prompt_source) == {"bank", "free", "idle"}, set(log.prompt_source)
    free = log[log.prompt_source == "free"]
    assert len(free) == 5 and set(free.task_text) == {"Fly towards the goal posts {at the far end}"}, set(free.task_text)
    assert any("Your current task: Fly towards the goal posts {at the far end}" in s for s in model.seen)
    assert (log[log.task_id == "alt_high"].task_text.str.contains("about 40 metres")).all()
    height_text = log[log.task_id.str.startswith("alt_")].task_text
    assert not height_text.str.contains("climb|descend", case=False).any(), "height tasks name the height, not the direction"

    tasks = pd.read_csv(tmp / "smoke_model01" / "prompts.csv")
    assert len(tasks) == len(script), tasks              # one row per task given; the unknown id shows as idle
    assert list(tasks.task_id[:3]) == ["hold", "alt_high", "look_around"] and tasks.source[0] == "idle"
    assert json.loads(tasks[tasks.task_id == "cam_down"].target.iloc[0]) == {"gimbal_pitch_deg": -90, "tol": 10}
    assert tasks[tasks.source == "free"].target.isna().all()

    # ---------------------------------------------------------------- the limits, with a model that only climbs
    class Climber:
        name = "climber"

        def act(self, image, instruction, telemetry=None):
            return "climb", None
    limit = fs.Server(Climber(), copy.deepcopy(base_cfg), "smoke_limits")
    r = limit.handle(img, None, {"ts": time.time(), "seq": 1, "rel_alt": 45.0})
    assert (r["chosen"], r["action"], r["note"]) == ("climb", "hold", "at_ceiling"), r
    time.sleep(0.01)
    r = limit.handle(img, None, {"ts": time.time(), "seq": 2, "rel_alt": 44.0})
    assert r["action"] == "climb", r

    # ---------------------------------------------------------------- a site with obstacles: --floor-m
    raised = copy.deepcopy(base_cfg)
    fs.shift_band(raised, 25)
    bank = fs.resolve_prompts(raised)
    assert (raised["envelope"]["floor_m"], raised["envelope"]["ceiling_m"]) == (25, 55), raised["envelope"]
    assert [p["label"] for p in bank[:3]] == ["Height 30 m", "Height 40 m", "Height 50 m"], bank[:3]
    assert bank[2]["target"] == {"altitude_m": 50, "tol": 4} and "about 50 metres" in bank[2]["instruction"]
    for bad in (10, 40):
        try:
            fs.shift_band(copy.deepcopy(base_cfg), bad)
        except SystemExit:
            pass
        else:
            sys.exit(f"FAIL: --floor-m {bad} should have been refused")

    # ---------------------------------------------------------------- scripts 61 and 63 on the recorded session
    runs = []
    o = sh("scripts/61_sessions_to_manifest.py", "--sessions", "smoke_model01", "--site", "smoke", "--flights", tmp,
           "--out", tmp / "manifest.csv")
    runs.append(Path(o.strip().splitlines()[-1].split("written ")[-1]))
    man = pd.read_csv(tmp / "manifest.csv")
    assert len(man) == seq and {"task_text", "prompt_source", "prompt_n", "battery_pct"} <= set(man.columns)
    assert (man.prompt_source == "free").sum() == 5 and man.battery_pct.eq(80).all()

    o = sh("scripts/63_score_commands.py", "--sessions", "smoke_model01", "--flights", tmp)
    run63 = Path(o.strip().splitlines()[-1].split("written ")[-1])
    runs.append(run63)
    marks, attempts = pd.read_csv(run63 / "command_scores.csv"), pd.read_csv(run63 / "task_scores.csv")
    unmarked = pd.read_csv(run63 / "unmarked.csv").iloc[0]
    assert set(marks.kind) == {"altitude", "gimbal", "yaw", "move"}, set(marks.kind)
    assert "free" not in set(marks.task_id) and unmarked.frames_typed_task == 5 and unmarked.typed_tasks == 1
    assert unmarked.frames_no_target == 6, unmarked                      # the explore task
    high = attempts[attempts.task_id == "alt_high"]
    assert len(high) == 2, "pressing Height 40 m twice is two attempts"
    # the stand-in stops climbing where it believes it is at 40 m, which is near 40 / 1.3 = 31 m: too low, not a success
    assert not high.success.any() and (high.end_state < 36).all(), high[["end_state", "success"]]
    assert attempts[attempts.task_id == "cam_down"].success.all()
    assert attempts[attempts.task_id == "look_around"].success.all()
    assert attempts[attempts.task_id == "turn_left"].decision_accuracy.iloc[0] == 1.0
    idle = attempts[attempts.prompt_source == "idle"]
    assert len(idle) == 2 and (idle.task_id == "hold").all()            # before the first press, and the unknown id

    for run in runs:
        shutil.rmtree(run, ignore_errors=True)
    shutil.rmtree(tmp)
    print("PASS")


if __name__ == "__main__":
    main()
