#!/usr/bin/env python
"""Low fixed-script flights (configs/flight_low_schedule.yaml) without a GPU, a drone or a phone.

  python tests/smoke_low.py           # a few seconds; prints PASS at the end

It starts the real flight server class on the low config with a stand-in for the model, flies a simulated drone
through two Starts of the timed script, and runs scripts 61 and 63 on what was recorded.

What it checks
  - what the app is told: 2 to 20 m, a 10 m fence, 0.5 m/s moves, 16 timed tasks, no buttons, pilot tasks off
  - the model flies by itself: every frame's task comes from the timer, in the script's order, and a button or a
    typed task sent by the app is ignored and noted
  - the limits: no descend at the 2 m floor, no climb at the 20 m ceiling, no travel outward at the 10 m fence
  - a second Start begins the script again from the top
  - the four direction tasks of version 5 (sideways right and left, backwards, turn right) reach the model, are
    marked by script 63, and bring the drone back: with no envelope a pass ends 10 m from its start, not 30 m
  - --floor-m is refused for this config (its heights are fixed)
  - session.json records the machine; scripts 61 and 63 read the session and mark the 5, 10 and 15 m tasks
The runs it creates in results/ are deleted at the end.
"""
import copy
import importlib.util
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import common  # noqa: E402
import smoke_prompts as sp  # noqa: E402  (the stand-in model, the simulated drone, the helpers)

fs = sp.fs
CONFIG = common.CONFIGS / "flight_low_schedule.yaml"


def main():
    tmp = Path(tempfile.mkdtemp(prefix="dlp_low_"))
    base_cfg = common.load_yaml(CONFIG)
    base_cfg["logging"]["session_dir"] = str(tmp)
    base_cfg["envelope"]["command_rate_hz"] = 1000.0     # the simulation runs faster than real time
    script = base_cfg["tasks"]
    total = int(sum(k["seconds"] for k in script))
    img = sp.jpeg()

    # ---------------------------------------------------------------- what the app is told
    model = sp.StandInModel()
    server = fs.Server(model, copy.deepcopy(base_cfg), "smoke_low01", save_frames=True)
    health = server.health()
    env = health["envelope"]
    assert (env["floor_m"], env["ceiling_m"], env["geofence_radius_m"], env["min_battery_pct"]) == (2, 20, 10, 15), env
    assert (env["max_vertical_mps"], env["max_horizontal_mps"]) == (0.5, 0.5), env
    assert env["max_failed_requests"] == 10, env          # the app (v4.2) ends a run after this many failed requests
    assert env["aircraft_battery_warning_pct"] == 15, env  # the app (v4.3) sets the drone's own warning to this
    # a date typed with slashes must not become nested folders (14 Dec 2026: flights/14/12/2026_oval_free01)
    assert fs.safe_session_name("14/12/2026_oval_free01") == "14-12-2026_oval_free01"
    assert fs.safe_session_name("1214_oval_free01") == "1214_oval_free01"
    assert fs.safe_session_name("a\\b") == "a-b" and fs.safe_session_name("/") == "session"
    assert health["prompts"] == [] and health["n_tasks"] == 16 and health["idle_prompt"] == "", health
    assert health["pilot_prompts"] is False
    assert total == 395, total                           # 6 min 35 s (version 5)
    assert base_cfg["policy"]["prompt_version"] == 5
    session = json.loads((tmp / "smoke_low01" / "session.json").read_text())
    assert {"host", "python", "packages", "gpu"} <= set(session["machine"]), session.get("machine")

    # ---------------------------------------------------------------- two Starts of the script
    def fly(seconds: int, start_alt: float, meddle_at=()):
        drone = sp.Drone()
        drone.alt = start_alt
        rows = []
        for seq in range(1, seconds + 1):
            # run_t is the time since Start: frame seq is captured seq - 1 seconds into the run
            tel = drone.telemetry(seq, {})
            tel["run_t"] = float(seq - 1)
            if seq in meddle_at:                    # an old app build's button, then its typed-task box
                tel.update({"prompt_id": "alt_high" if seq % 2 else "free", "prompt_text": "land on the roof",
                            "prompt_n": 1, "prompt_ts": time.time()})
            r = server.handle(img, None, tel)
            rows.append({"seq": seq, "task": r["task_id"], "source": r["prompt_source"], "note": r["note"],
                         "action": r["action"]})
            drone.apply(r)
            assert 2.0 - 1e-6 <= drone.alt <= 20.0 + 1e-6, f"left the 2 to 20 m band: {drone.alt}"
            assert math.hypot(drone.north, drone.east) <= 10.5 + 1e-6, "passed the 10 m fence by more than one move"
            time.sleep(0.002)
        return pd.DataFrame(rows)

    first = fly(total + 20, start_alt=5.0, meddle_at=(50, 51))
    second = fly(60, start_alt=18.0)

    # the timer's order: the task on each frame is the script entry that covers that second
    expected = []
    for k in script:
        expected += [k["id"]] * int(k["seconds"])
    for df in (first, second):
        want = [expected[(s - 1) % total] for s in df.seq]
        assert list(df.task) == want, "tasks are not in the script's order"
        assert set(df.source) == {"schedule"}, set(df.source)
    assert first.task.iloc[total] == "alt_mid", "after one pass the script repeats"
    assert second.task.iloc[0] == "alt_mid", "a second Start begins the script from the top"
    meddled = first[first.seq.isin([50, 51])]
    assert (meddled.note.str.contains("pilot_prompt_ignored")).all() and set(meddled.source) == {"schedule"}, meddled
    assert not any("land on the roof" in s for s in model.seen), "a typed task reached the model"

    # the stand-in believes it is 30% higher than it is, so it stops short of each height
    notes = " ".join(first.note)
    assert "at_fence" in notes, "forward and explore should have run into the 10 m fence"
    texts = pd.read_csv(tmp / "smoke_low01" / "commands.csv")
    assert set(texts.prompt_source) == {"schedule"}
    for tid, metres in (("alt_low", 5), ("alt_mid", 10), ("alt_high", 15)):
        assert texts[texts.task_id == tid].task_text.str.contains(f"about {metres} metres").all(), tid
    # version 5: each direction task reaches the model in its own words, and the stand-in answers with that move
    for tid in ("slide_right", "slide_left", "back", "turn_right"):
        rows = texts[texts.task_id == tid]
        assert len(rows) >= 15 and set(rows.chosen) == {tid}, (tid, rows.chosen.value_counts().to_dict())
    tasks = pd.read_csv(tmp / "smoke_low01" / "prompts.csv")
    assert set(tasks.source) == {"schedule"} and list(tasks.task_id[:3]) == ["alt_mid", "look_around", "cam_down"]
    assert tasks.run.max() == 2, "two Starts are two runs"

    # ---------------------------------------------------------------- the limits
    class Diver:
        name = "diver"

        def __init__(self, move):
            self.move = move

        def act(self, image, instruction, telemetry=None):
            return self.move, None
    low = fs.Server(Diver("descend"), copy.deepcopy(base_cfg), "smoke_low_floor")
    r = low.handle(img, None, {"ts": time.time(), "seq": 1, "run_t": 0.0, "rel_alt": 2.0})
    assert (r["chosen"], r["action"], r["note"]) == ("descend", "hold", "at_floor"), r
    time.sleep(0.01)
    r = low.handle(img, None, {"ts": time.time(), "seq": 2, "run_t": 1.0, "rel_alt": 2.6})
    assert r["action"] == "descend" and r["vertical_mps"] == -0.5, r
    high = fs.Server(Diver("climb"), copy.deepcopy(base_cfg), "smoke_low_ceiling")
    r = high.handle(img, None, {"ts": time.time(), "seq": 1, "run_t": 0.0, "rel_alt": 20.0})
    assert (r["action"], r["note"]) == ("hold", "at_ceiling"), r

    # optional inner limits (soft_ceiling_m and friends): off in this config, honoured when a config sets them
    soft = copy.deepcopy(base_cfg)
    soft["envelope"].update({"soft_ceiling_m": 18, "soft_floor_m": 3})
    srv = fs.Server(Diver("climb"), soft, "smoke_low_soft")
    r = srv.handle(img, None, {"ts": time.time(), "seq": 1, "run_t": 0.0, "rel_alt": 18.0})
    assert (r["action"], r["note"]) == ("hold", "near_ceiling"), r
    time.sleep(0.01)
    r = high.handle(img, None, {"ts": time.time(), "seq": 2, "run_t": 1.0, "rel_alt": 18.0})
    assert r["action"] == "climb", r                      # without the keys, 18 m is not a limit

    # ---------------------------------------------------------------- the config with no envelope
    free_cfg = common.load_yaml(common.CONFIGS / "flight_free_schedule.yaml")
    free_cfg["logging"]["session_dir"] = str(tmp)
    free_cfg["envelope"]["command_rate_hz"] = 1000.0
    assert free_cfg["tasks"] == base_cfg["tasks"] and free_cfg["policy"]["prompt"] == base_cfg["policy"]["prompt"]

    # the script points the camera when a task with camera_deg begins; the model's choice is logged, not flown
    cam = fs.Server(Diver("climb"), copy.deepcopy(free_cfg), "smoke_free_camera")
    tel = lambda seq, t, pitch: {"ts": time.time(), "seq": seq, "run_t": t, "rel_alt": 8.0, "gimbal_pitch": pitch}
    r = cam.handle(img, None, tel(1, 0.0, -90.0))                     # alt_mid begins, camera straight down
    assert (r["chosen"], r["action"], r["note"], r["gimbal_delta_deg"]) == ("climb", "hold", "camera_set", 90.0), r
    r = cam.handle(img, None, tel(2, 1.0, -40.0))                     # still on its way up
    assert (r["action"], r["note"], r["gimbal_delta_deg"]) == ("hold", "camera_set", 40.0), r
    time.sleep(0.01)
    r = cam.handle(img, None, tel(3, 2.0, -1.0))                      # there: the model flies again
    assert (r["action"], r["note"], r["gimbal_delta_deg"]) == ("climb", "", 0.0), r
    time.sleep(0.01)
    r = cam.handle(img, None, tel(4, 3.0, -60.0))                     # later in the same task it is left alone
    assert r["action"] == "climb" and r["gimbal_delta_deg"] == 0.0, r
    r = cam.handle(img, None, tel(41, 40.0, 0.0))                     # look_around begins: to -45
    assert (r["action"], r["note"], r["gimbal_delta_deg"]) == ("hold", "camera_set", -45.0), r
    time.sleep(0.01)
    r = cam.handle(img, None, tel(71, 70.0, -45.0))                   # cam_down: no camera_deg, the model's
    assert r["note"] == "" and r["action"] == "climb", r
    stuck = fs.Server(Diver("climb"), copy.deepcopy(free_cfg), "smoke_free_camera_stuck")
    moves = [stuck.handle(img, None, tel(i, float(i - 1), -90.0))["note"] for i in range(1, 8)]
    assert moves[:4] == ["camera_set"] * 4 and "camera_set" not in moves[4:], moves   # a camera that does not answer is given up on
    # one pass with no envelope: the travel is sideways right and back left, 30 m out (forward, explore), 20 m back
    walk = fs.Server(sp.StandInModel(), copy.deepcopy(free_cfg), "smoke_free_pass")
    drone, furthest, flown = sp.Drone(), 0.0, {}
    drone.alt = 10.0
    for seq in range(1, total + 1):
        t = drone.telemetry(seq, {})
        t["run_t"] = float(seq - 1)
        r = walk.handle(img, None, t)
        drone.apply(r)
        furthest = max(furthest, math.hypot(drone.north, drone.east))
        flown.setdefault(r["task_id"], set()).add(r["action"])
        time.sleep(0.002)
    end = math.hypot(drone.north, drone.east)
    assert furthest >= 29.0 and abs(end - 10.0) <= 1.0, (furthest, end)
    for tid in ("slide_right", "slide_left", "back", "turn_right"):
        assert flown[tid] == {tid}, (tid, flown[tid])                # flown, not refused and not replaced
    far = {"lat": -35.0, "lon": 149.0, "sats": 14, "yaw": 0.0, "home_dist_m": 150.0, "home_bearing_deg": 0.0}
    for move, alt in (("climb", 60.0), ("descend", 0.6), ("forward", 30.0)):
        srv = fs.Server(Diver(move), copy.deepcopy(free_cfg), f"smoke_free_{move}")
        r = srv.handle(img, None, {"ts": time.time(), "seq": 1, "run_t": 0.0, "rel_alt": alt, **far})
        assert (r["action"], r["note"]) == (move, ""), (move, r)      # nothing is refused, 150 m out or 60 m up
    env = fs.Server(Diver("hold"), copy.deepcopy(free_cfg), "smoke_free_health").health()["envelope"]
    assert (env["floor_m"], env["ceiling_m"], env["geofence_radius_m"]) == (0, 120, 500), env
    assert env["max_failed_requests"] == 10, env
    assert (env["min_battery_pct"], env["aircraft_battery_warning_pct"]) == (15, 15), env

    # ---------------------------------------------------------------- --floor-m does not apply
    try:
        fs.shift_band(copy.deepcopy(base_cfg), 5)
    except SystemExit:
        pass
    else:
        sys.exit("FAIL: --floor-m 5 should have been refused for the low config")

    # a fixed-script config without a script must not start
    broken = copy.deepcopy(base_cfg)
    broken["tasks"] = []
    try:
        fs.Server(sp.StandInModel(), broken, "smoke_low_broken")
    except SystemExit:
        pass
    else:
        sys.exit("FAIL: pilot_prompts false with no tasks should have been refused")

    # ---------------------------------------------------------------- scripts 61 and 63 on the recorded session
    runs = []
    o = sp.sh("scripts/61_sessions_to_manifest.py", "--sessions", "smoke_low01", "--site", "smoke", "--flights", tmp,
              "--out", tmp / "manifest.csv")
    runs.append(Path(o.strip().splitlines()[-1].split("written ")[-1]))
    man = pd.read_csv(tmp / "manifest.csv")
    assert len(man) == len(first) + len(second) and set(man.prompt_source) == {"schedule"}
    assert man.rel_alt.between(2.0, 20.0).all() if "rel_alt" in man.columns else True

    o = sp.sh("scripts/63_score_commands.py", "--sessions", "smoke_low01", "--flights", tmp)
    run63 = Path(o.strip().splitlines()[-1].split("written ")[-1])
    runs.append(run63)
    marks, attempts = pd.read_csv(run63 / "command_scores.csv"), pd.read_csv(run63 / "task_scores.csv")
    assert set(marks.kind) == {"altitude", "gimbal", "yaw", "move"}, set(marks.kind)
    assert set(attempts.prompt_source) == {"schedule"}, set(attempts.prompt_source)
    alt = attempts[attempts.task_id.isin(["alt_low", "alt_mid", "alt_high"])]
    assert set(alt.task_id) == {"alt_low", "alt_mid", "alt_high"}, set(alt.task_id)
    # believing it is 30% higher than it is, the stand-in stops below each height: 15 m ends near 11.5 m, a miss
    high_tries = attempts[attempts.task_id == "alt_high"]
    assert not high_tries.success.any() and (high_tries.end_state < 13).all(), high_tries[["end_state", "success"]]
    assert attempts[attempts.task_id == "cam_down"].success.all()
    for tid in ("slide_right", "slide_left", "back", "turn_right"):         # the direction tasks are marked too
        got = marks[marks.task_id == tid]
        assert len(got) >= 10 and set(got.kind) == {"move"} and got.decision_correct.all(), (tid, len(got))

    for run in runs:
        shutil.rmtree(run, ignore_errors=True)
    shutil.rmtree(tmp)
    print("PASS")


if __name__ == "__main__":
    main()
