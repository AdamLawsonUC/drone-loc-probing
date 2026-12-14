#!/usr/bin/env python
"""The Tello client (scripts/81_tello_client.py) without a drone, a GPU or a second network.

  python tests/smoke_tello.py           # about half a minute; prints PASS at the end

It needs what the laptop needs to fly (djitellopy, requests, pillow, numpy) plus the server's own packages
(fastapi, uvicorn, python-multipart, pandas). It starts the real flight server class on
configs/flight_tello_indoor.yaml behind a real HTTP server, with a stand-in for the model, and flies a simulated
Tello through it with the real client and the real djitellopy library; only the network between the library and
the drone is replaced. The stand-in model reads the task text, like the real one, and believes the drone is 30%
higher than it is. Then it runs scripts 61 and 63 on what was recorded.

What it checks
  - the config: 12 timed tasks, 5 min 35 s, the prompt word for word that of the no-limits Mini 3 config, and
    one move is 20 cm up or down, 20 cm over the floor, or 20 degrees
  - the picture: 960 x 720 from the drone goes out as 640 x 360 (16:9) or 640 x 480 (native), colours in order
  - nothing happens before take-off; t takes off; g starts the model; every frame's task comes from the timer in
    the script's order; what the drone is sent is what the server answered
  - the room: the simulated drone never goes more than one move above the ceiling or beyond the fence, even with
    a model that only climbs or only flies forward, and whichever way the drone's heading counts
  - takeover: any key stops the model within one move and nothing more is sent; nudge keys move the drone; a
    second g begins the script from the top as a new run; l lands; E cuts the motors
  - a move whose answer is lost is not sent again; a run of holds keeps the drone awake; a server that goes
    away ends the run with the drone hovering
  - the model check before take-off passes a model that answers with a move, fails one that answers with nonsense,
    and its ground frame is left out by scripts 61 and 63
  - the model's reply, whatever it is: a reply in another script (Chinese) is logged and the run goes on, also
    on a machine whose default text encoding cannot write it (the crash of 13 Dec 2026); a model that answers
    with nonsense is shown on the screen and the pilot is told after five such answers
  - a picture is kept on the laptop at the first step of each run and every 30th after it
  - the client refuses a server started with an outdoor config
  - scripts 61 and 63 read the session: height is marked as coming from the range sensor, there is no camera
    pitch and no GPS position, and the height, turning and steering tasks are marked
  - the video reader decodes a real H.264 stream sent over UDP the way the Tello sends it (skipped, with a
    note, if this machine's PyAV cannot encode one to test with)
The runs it creates in results/ are deleted at the end.
"""
import copy
import importlib.util
import io
import json
import math
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import common  # noqa: E402
import smoke_prompts as sp  # noqa: E402  (the flight server module and the helper that runs a script)

try:
    import djitellopy.tello as tm
except ImportError:
    sys.exit("djitellopy is not installed:  pip install djitellopy==2.5.0")

fs = sp.fs
spec = importlib.util.spec_from_file_location("tello_client", ROOT / "scripts" / "81_tello_client.py")
tc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tc)

CONFIG = common.CONFIGS / "flight_tello_indoor.yaml"
HEIGHT_BIAS = 1.3          # the stand-in believes it is this many times higher than it is
REAL_CEILING_M = 2.9       # the simulated room: the drone must never get here
STEP_S = 1.5               # simulated seconds per step: what a Tello move takes
SAID = []                  # everything the client printed, shown if the test stalls
NOT_LATIN = "\u4fdd\u6301"   # a reply that Windows' default text encoding cannot write (the crash of 13 Dec 2026)
GARBAGE = " cooper cooper cooper cooper cooper cooper"     # what a model that did not load properly said that day


# ----------------------------------------------------------------------------------------------- stand-ins
class StandInModel:
    """Chooses a move from the task text and a biased idea of the height. No picture is looked at."""
    name = "stand-in"

    def __init__(self):
        self.seen = []

    def act(self, image, instruction, telemetry=None):
        self.seen.append(instruction)
        self.size = image.size
        task = instruction.split("Your current task:")[1].split("Look at the camera image")[0]
        if "was blocked" in task:
            return "turn_left", None
        m = re.search(r"about ([\d.]+) metres?", task)
        if m:
            want, believed = float(m.group(1)), telemetry["rel_alt"] * HEIGHT_BIAS
            return ("climb" if believed < want - 0.2 else "descend" if believed > want + 0.2 else "hold"), None
        if "sideways to the right" in task:
            return "slide_right", None
        if "sideways to the left" in task:
            return "slide_left", None
        if "to the right on the spot" in task:
            return "turn_right", None
        if "full circle" in task:
            return "turn_left", None
        if "straight backwards" in task:
            return "back", None
        if "straight ahead" in task or "explore" in task:
            return "forward", None
        return NOT_LATIN, None                           # "hold", in Chinese: the server counts it as a hold


class OneMove:
    name = "one-move"

    def __init__(self, move):
        self.move = move

    def act(self, image, instruction, telemetry=None):
        return self.move, None


class Scripted:
    """Plays a list of moves, then repeats the last one."""
    name = "scripted"

    def __init__(self, moves):
        self.moves, self.i = moves, -1

    def act(self, image, instruction, telemetry=None):
        self.i += 1
        return self.moves[min(self.i, len(self.moves) - 1)], None


class SimTello:
    """A Tello in a room, standing in for the network between djitellopy and the drone: the library's own
    socket.sendto() lands here, and answers and state go back into the library's own tables."""

    def __init__(self, host="sim", move_s=0.004):
        self.host, self.move_s = host, move_s
        self.yaw_reported_sign = 1                      # -1: a drone whose heading counts anticlockwise
        self.alt, self.yaw, self.north, self.east = 0.0, 0.0, 0.0, 0.0
        self.flying, self.battery = False, 90
        self.received, self.lose_reply_to = [], None
        self.max_alt, self.max_dist = 0.0, 0.0
        self.crashed = ""                               # set if the drone ever touches the room
        self.lock = threading.Lock()

    def sendto(self, data, address):
        cmd = data.decode()
        self.received.append(cmd)
        threading.Thread(target=self._handle, args=(cmd,), daemon=True).start()

    def _handle(self, cmd):
        time.sleep(self.move_s)
        with self.lock:
            reply = self._execute(cmd)
            self.max_alt = max(self.max_alt, self.alt)
            self.max_dist = max(self.max_dist, math.hypot(self.north, self.east))
        self.push_state()
        if reply is not None and cmd != self.lose_reply_to:
            tm.drones[self.host]["responses"].append(reply.encode())

    def _execute(self, cmd):
        word, _, arg = cmd.partition(" ")
        if word in ("command", "streamon", "streamoff", "speed"):
            return "ok"
        if word == "battery?":
            return str(self.battery)
        if word == "takeoff":
            self.flying, self.alt = True, 0.9
            return "ok"
        if word == "land":
            self.flying, self.alt = False, 0.0
            return "ok"
        if word == "emergency":
            self.flying, self.alt = False, 0.0
            return None
        if not self.flying:
            return "error Motor stop"
        n = int(arg)
        if word in ("up", "down"):
            assert 20 <= n <= 500, cmd
            self.alt += (n if word == "up" else -n) / 100.0
            if not 0.2 < self.alt < REAL_CEILING_M:
                self.crashed = f"the drone hit the room at {self.alt:.2f} m"
        elif word in ("forward", "back", "left", "right"):
            assert 20 <= n <= 500, cmd
            a = math.radians(self.yaw + {"forward": 0, "right": 90, "back": 180, "left": 270}[word])
            self.north += n / 100.0 * math.cos(a)
            self.east += n / 100.0 * math.sin(a)
        elif word in ("cw", "ccw"):
            self.yaw = (self.yaw + (n if word == "cw" else -n) + 180.0) % 360.0 - 180.0
        else:
            return "unknown command: " + cmd
        return "ok"

    def push_state(self):
        tof = int(round(self.alt * 100)) if self.flying else 10
        tm.drones[self.host]["state"] = {"pitch": 0, "roll": 0, "yaw": int(round(self.yaw)) * self.yaw_reported_sign,
                                         "vgx": 0, "vgy": 0,
                                         "vgz": 0, "templ": 60, "temph": 62, "tof": tof,
                                         "h": int(round(self.alt * 10)) * 10, "bat": self.battery, "baro": 600.0,
                                         "time": 10, "agx": 0.0, "agy": 0.0, "agz": -999.0}

    def moves(self):
        return [c for c in self.received if c.split()[0] in ("up", "down", "forward", "back", "left", "right", "cw", "ccw")]


class FakeVideo:
    """A camera that always has a fresh 960 x 720 picture."""

    def __init__(self):
        self.count = 0
        self.frame = np.zeros((720, 960, 3), np.uint8)
        self.frame[:, :, 1] = 120

    def latest(self):
        self.count += 1
        return self.frame, self.count, time.time()


def serve(server):
    """The flight server's real HTTP application on a free local port: (base url, the thing to stop)."""
    import uvicorn
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    web = uvicorn.Server(uvicorn.Config(fs.build_app(server), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=web.run, daemon=True).start()
    t0 = time.time()
    while not web.started and time.time() - t0 < 10:
        time.sleep(0.02)
    assert web.started, "the test HTTP server did not start"
    return f"http://127.0.0.1:{port}", web


def wait(test, what, seconds=20.0):
    t0 = time.time()
    while not test():
        if time.time() - t0 > seconds:
            for line in SAID[-12:]:
                print("   ", line)
            sys.exit(f"FAIL: timed out waiting for {what}")
        time.sleep(0.005)


class Clock:
    """Simulated seconds since Start: every picture sent is STEP_S later than the one before."""

    def __init__(self):
        self.n = -1

    def __call__(self):
        self.n += 1
        return self.n * STEP_S


def steps_of(log_path, run):
    df = pd.read_csv(log_path)
    return df[(df.run == run) & df.seq.notna()]


def plain_text_check():
    """The laptop log and the screen must survive a reply that the machine's default text encoding cannot write.
    Run in a separate Python set to plain ASCII, which is stricter than Windows; on Windows itself the main test
    already runs with the default that failed."""
    import os
    import subprocess
    code = f'''
import importlib.util, sys, tempfile, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("tello_client", r"{ROOT / "scripts" / "81_tello_client.py"}")
tc = importlib.util.module_from_spec(spec); spec.loader.exec_module(tc)
class Link:
    flying, busy, last_send = False, False, time.time()
    def state(self): return {{"tof": 75, "h": 40, "yaw": 0, "bat": 90}}
class Video:
    def latest(self): return None, 0, 0.0
class Server:
    base = "http://test"
health = {{"session": "x", "model": "m", "action_vocab": ["hold", "climb"],
          "envelope": {{"floor_m": 0.5, "ceiling_m": 2.2, "max_vertical_mps": 0.2, "command_rate_hz": 1.0}}}}
d = Path(tempfile.mkdtemp())
pit = tc.Cockpit(Link(), Video(), Server(), health, d)
text = "\\u4fdd\\u6301 \\u2014 cooper"
pit._log({{"run": 1, "seq": 1, "action": "hold", "raw_text": text}})
pit._log({{"run": 1, "seq": 2, "action": "hold", "raw_text": "hold"}})
pit.say("the model said " + text)
rows = pit.log_path.read_text(encoding="utf-8").splitlines()
assert len(rows) == 3 and text in rows[1] and rows[2].count("hold") == 2, rows
print("PLAIN_TEXT_OK")
'''
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0", "LC_ALL": "C", "LANG": "C"}
    env.pop("PYTHONIOENCODING", None)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert "PLAIN_TEXT_OK" in out.stdout, f"a reply in another script broke the laptop log or the screen:\n{out.stderr[-1500:]}"


def udp_video_check():
    """Send a real H.264 stream over UDP, the way the Tello does, and read it with the client's Video class."""
    try:
        import av
        av.codec.Codec("libx264", "w")
    except Exception as e:
        print(f"note: the video reader was not tested against a real stream (no H.264 encoder here: {e})")
        return
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    video = tc.Video(f"udp://@127.0.0.1:{port}").start()
    time.sleep(0.5)                                     # the reader is listening before the "drone" sends
    picture = np.zeros((720, 960, 3), np.uint8)
    picture[:, :480, 0] = 220                           # left half red, right half blue
    picture[:, 480:, 2] = 220
    out = av.open(f"udp://127.0.0.1:{port}?pkt_size=1316", mode="w", format="h264")
    stream = out.add_stream("libx264", rate=30)
    cc = stream.codec_context
    cc.width, cc.height, cc.pix_fmt = 960, 720, "yuv420p"
    cc.options = {"preset": "ultrafast", "tune": "zerolatency", "g": "10"}
    for i in range(120):
        frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
        frame.pts = i
        for packet in stream.encode(frame):
            out.mux(packet)
        time.sleep(1 / 60)
        if video.latest()[1] >= 10:
            break
    for packet in stream.encode():
        out.mux(packet)
    out.close()
    wait(lambda: video.latest()[1] >= 3, "pictures from the UDP video stream", 10)
    got, count, when = video.latest()
    video.stop()
    assert got.shape == (720, 960, 3), got.shape
    left, right = got[:, :400].reshape(-1, 3).mean(0), got[:, 560:].reshape(-1, 3).mean(0)
    assert left[0] > 150 > left[2] and right[2] > 150 > right[0], f"colours out of order: {left} {right}"
    assert time.time() - when < 5
    print(f"video reader: {count} pictures decoded from a UDP H.264 stream, 960 x 720, colours in order")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="dlp_tello_"))
    real_cfg = common.load_yaml(CONFIG)

    # ---------------------------------------------------------------- the config
    free = common.load_yaml(common.CONFIGS / "flight_free_schedule.yaml")
    assert real_cfg["policy"]["prompt"] == free["policy"]["prompt"], "the prompt differs from the Mini 3 config"
    assert real_cfg["policy"]["action_vocab"] == free["policy"]["action_vocab"]
    assert real_cfg["policy"]["pilot_prompts"] is False
    script = real_cfg["tasks"]
    total = sum(k["seconds"] for k in script)
    assert (len(script), total) == (12, 335), (len(script), total)
    assert not any("camera_deg" in k or k["id"].startswith("cam_") for k in script), "a camera task in a Tello script"
    wording = {k["id"]: k["instruction"] for k in free["tasks"]}
    absent = sorted({k["id"] for k in script} - set(wording))
    if absent:                                           # a clone that has the Mini 3 script before version 5
        print(f"note: this clone's Mini 3 script has no {', '.join(absent)} task; their wording was not compared")
    for k in script:
        if k["id"] not in wording:
            continue
        if not k["id"].startswith("alt_"):
            assert k["instruction"] == wording[k["id"]], f"{k['id']}: wording differs from the Mini 3 script"
        else:
            same = re.sub(r"about [\d.]+ metres?", "about N", k["instruction"])
            assert same == re.sub(r"about [\d.]+ metres?", "about N", wording[k["id"]]), k["id"]
            assert real_cfg["envelope"]["floor_m"] < k["target"]["altitude_m"] < real_cfg["envelope"]["ceiling_m"]
    assert tc.step_sizes(real_cfg["envelope"]) == {"vertical_cm": 20, "horizontal_cm": 20, "turn_deg": 20}
    assert tc.envelope_problem(real_cfg["envelope"], 3.5, 5.0) == ""
    assert "ceiling" in tc.envelope_problem(free["envelope"], 3.5, 5.0), "an outdoor config was accepted"
    low = common.load_yaml(common.CONFIGS / "flight_low_schedule.yaml")
    assert tc.envelope_problem(low["envelope"], 3.5, 5.0), "the 2 to 20 m config was accepted"

    # ---------------------------------------------------------------- the picture
    rgb = np.zeros((720, 960, 3), np.uint8)
    rgb[:, :, 0] = 200                                   # red
    for aspect, size in (("16:9", (640, 360)), ("native", (640, 480))):
        jpeg, w, h = tc.encode_frame(rgb, aspect)
        back = Image.open(io.BytesIO(jpeg))
        assert (w, h) == size == back.size, (aspect, w, h, back.size)
        r, g, b = back.convert("RGB").getpixel((320, 100))
        assert r > 150 and g < 60 and b < 60, f"colours out of order: {(r, g, b)}"

    # ---------------------------------------------------------------- server, drone and client
    # The simulation runs faster than real time, so the server's one-move-a-second limit is lifted. The step
    # sizes follow the command period, so the turn rate is raised with it to keep one turn at 20 degrees.
    cfg = copy.deepcopy(real_cfg)
    cfg["logging"]["session_dir"] = str(tmp)
    cfg["envelope"]["command_rate_hz"] = 1000.0
    cfg["envelope"]["yaw_rate_dps"] = 20000
    model = StandInModel()
    server = fs.Server(model, copy.deepcopy(cfg), "smoke_tello01", save_frames=True)
    base, web = serve(server)

    sim = SimTello()
    tm.threads_initialized = True                        # djitellopy opens no sockets: the simulation is its network
    tm.client_socket = sim
    _tello, link = tc.connect_tello("sim")
    assert link.state()["tof"] == 10 and sim.received[0] == "command"

    said = SAID
    flight = tc.FlightServer(base)
    health = flight.health()
    assert tc.step_sizes(health["envelope"]) == {"vertical_cm": 20, "horizontal_cm": 20, "turn_deg": 20}
    clock = Clock()
    cockpit = tc.Cockpit(link, FakeVideo(), flight, health, tmp / "laptop" / "smoke_tello01", settle_s=0.0,
                         min_period_s=0.0, move_timeout_s=1, run_clock=clock, say=said.append)
    rows = lambda: len(pd.read_csv(tmp / "smoke_tello01" / "commands.csv"))

    # nothing before take-off
    cockpit.key("g")
    wait(lambda: any("Not flying" in s for s in said), "the refusal to start on the ground")
    cockpit.key("w")
    wait(lambda: sum("Not flying" in s for s in said) >= 2, "the refusal to nudge on the ground")
    assert rows() == 0 and not sim.moves(), "something was sent before take-off"

    cockpit.key("t")
    wait(lambda: link.flying and any("In the air" in s for s in said), "take-off")
    assert abs(sim.alt - 0.9) < 1e-6

    # ---------------------------------------------------------------- run 1: one full pass and a little more
    n_pass = int(total / STEP_S) + 12
    cockpit.key("g")
    wait(lambda: len(steps_of(cockpit.log_path, 1)) >= n_pass, "one pass of the script", 120)
    cockpit.key(" ")                                     # takeover
    wait(lambda: not cockpit.model_flying, "the model to stop")
    time.sleep(0.2)
    sent, logged = len(sim.moves()), rows()
    time.sleep(0.4)
    assert (len(sim.moves()), rows()) == (sent, logged), "something was sent after the takeover"
    assert any("is yours" in s for s in said)

    first = steps_of(cockpit.log_path, 1)
    cmds = pd.read_csv(tmp / "smoke_tello01" / "commands.csv")
    assert len(cmds) == len(first), (len(cmds), len(first))
    expected = []
    for k in script:
        expected += [k["id"]]
    order = [t for i, t in enumerate(cmds.task_id) if i == 0 or t != cmds.task_id.iloc[i - 1]]
    assert order[:len(expected)] == expected and order[len(expected)] == "alt_mid", order
    for _i, r in cmds.iterrows():                        # the timer, frame by frame
        t, want = float(json.loads(r.telemetry_json)["run_t"]) % total, None
        for k in script:
            if t < k["seconds"]:
                want = k["id"]
                break
            t -= k["seconds"]
        assert r.task_id == want, (r.seq, r.task_id, want)
    assert set(cmds.prompt_source) == {"schedule"} and list(cmds.seq) == list(range(1, len(cmds) + 1))

    # what the drone was sent is what the server answered, one for one
    word = {"climb": "up 20", "descend": "down 20", "forward": "forward 20", "back": "back 20",
            "slide_left": "left 20", "slide_right": "right 20", "turn_left": "ccw 20", "turn_right": "cw 20"}
    flown = first[~first.note.fillna("").str.contains("not_flown|late_reply")]     # a key can arrive between answer and move
    want_moves = [word[a] for a in flown.action if a != "hold"]
    assert sim.moves() == want_moves, "the moves sent to the drone are not the server's answers"
    assert list(first.command.dropna()) == want_moves and set(first.reply.dropna()) == {"ok"}
    assert list(cmds.action) == list(first.action) and list(cmds.chosen) == list(first.chosen)
    assert set(cmds.action) >= {"climb", "descend", "forward", "back", "slide_left", "slide_right", "turn_left",
                                "turn_right", "hold"}, set(cmds.action)

    # the telemetry the server logged
    tel = [json.loads(s) for s in cmds.telemetry_json]
    assert all(t["platform"] == "tello" and t["alt_method"] == "tof" and t["flying"] and t["sticks"] for t in tel)
    assert not any(k in t for t in tel for k in ("gimbal_pitch", "lat", "lon", "sats"))
    assert all((t["frame_w"], t["frame_h"], t["frame_crop"]) == (640, 360, "16:9") for t in tel)
    # the model's own resize (the longer side to 448) then gives 448 x 252, which is 16 x 9 image tokens: the
    # same as a Mini 3 frame. A whole 4:3 Tello picture would give 448 x 336 and 16 x 12 tokens
    assert model.size == (640, 360), f"the server handed the model {model.size}"
    small = Image.new("RGB", model.size)
    small.thumbnail((cfg["policy"]["image_max_side_px"],) * 2)
    assert small.size == (448, 252), small.size
    assert cmds.gimbal_pitch.isna().all() and cmds.lat.isna().all()
    assert (cmds.rel_alt.round(2) == [round(t["rel_alt"], 2) for t in tel]).all()
    assert abs(tel[1]["ts"] - time.time()) < 120 and tel[1]["last_cmd"] == sim.moves()[0]
    saved = Image.open(tmp / "smoke_tello01" / cmds.frame_file.iloc[0])
    assert saved.size == (640, 360)

    # the room: heights, the fence, and the laptop's idea of where the drone is
    env = real_cfg["envelope"]
    assert sim.max_alt <= env["ceiling_m"] + 0.2 + 1e-6, sim.max_alt
    assert cmds.rel_alt.min() >= env["floor_m"] - 0.2 - 1e-6
    assert sim.max_dist <= env["geofence_radius_m"] + 0.2 + 1e-6, f"{sim.max_dist:.2f} m from the take-off mark"
    assert cmds.note.fillna("").str.contains("at_fence").any(), "forward and explore should have met the fence"
    assert abs(cockpit.odo.north - sim.north) < 1e-6 and abs(cockpit.odo.east - sim.east) < 1e-6
    assert any("was blocked" in s for s in model.seen), "the model was never told the fence had stopped it"
    held = pd.read_csv(cockpit.log_path, encoding="utf-8")
    held = held[(held.run == 1) & (held.task_id == "hold")]
    assert len(held) >= 3 and set(held.raw_text) == {NOT_LATIN} and set(held.action) == {"hold"}, held.raw_text.tolist()
    assert first.seq.max() > held.seq.max(), "the run stopped at a reply it could not write down"

    # ---------------------------------------------------------------- the pilot's keys
    before = (sim.north, sim.east, sim.alt, sim.yaw)
    for key in "wdrx":
        n = len(sim.moves())
        cockpit.key(key)
        wait(lambda: len(sim.moves()) == n + 1, f"the nudge {key}")
    time.sleep(0.1)
    assert sim.moves()[-4:] == ["forward 20", "right 20", "up 20", "cw 20"]
    assert abs(sim.alt - before[2] - 0.2) < 1e-6 and abs(((sim.yaw - before[3] + 180) % 360) - 180 - 20) < 1e-6
    assert abs(cockpit.odo.north - sim.north) < 1e-6 and abs(cockpit.odo.east - sim.east) < 1e-6
    assert rows() == logged, "a nudge was sent to the server as a frame"
    cockpit.key("0")
    assert cockpit.odo.dist == 0.0
    cockpit.odo.north, cockpit.odo.east = sim.north, sim.east      # put the estimate back for the next run

    # ---------------------------------------------------------------- run 2: from the top; a lost answer; l lands
    sim.lose_reply_to = "up 20"                          # the drone moves but its answer never arrives
    n0 = len(sim.moves())
    cockpit.key("g")
    wait(lambda: (steps_of(cockpit.log_path, 2).reply == "timeout").any(), "a move with a lost answer", 30)
    sim.lose_reply_to = None
    wait(lambda: len(steps_of(cockpit.log_path, 2)) >= 6, "run 2 to go on after the lost answer", 30)
    cockpit.key("l")
    wait(lambda: not link.flying and not sim.flying, "the landing")
    second = steps_of(cockpit.log_path, 2)
    sent2 = list(second.command.dropna())
    assert sim.moves()[n0:] == sent2, "a move with a lost answer was sent twice, or not at all"
    flown = second[~second.note.fillna("").str.contains("not_flown|late_reply")]
    assert [word[a] for a in flown.action if a != "hold"] == sent2
    assert (second.reply == "timeout").any() and (second.reply == "ok").any()
    cmds = pd.read_csv(tmp / "smoke_tello01" / "commands.csv")
    run2 = cmds.iloc[logged:]
    assert run2.seq.iloc[0] == 1 and run2.task_id.iloc[0] == "alt_mid", "a second g must begin the script again"
    tasks = pd.read_csv(tmp / "smoke_tello01" / "prompts.csv")
    assert tasks.run.max() == 2 and set(tasks.source) == {"schedule"}
    assert "land" in sim.received and sim.alt == 0.0

    # ---------------------------------------------------------------- the model check before take-off
    # One picture on the ground. A model that answers with a move passes; scripts 61 and 63 must leave the frame out
    # (checked further down: the manifest has exactly the frames flown).
    jpeg, _w, _h = tc.encode_frame(FakeVideo().frame)
    ok, raw, _rtt = tc.model_check(flight, jpeg, link.state(), health["action_vocab"])
    assert ok and raw in health["action_vocab"], (ok, raw)
    after = pd.read_csv(tmp / "smoke_tello01" / "commands.csv")
    last = json.loads(after.telemetry_json.iloc[-1])
    assert len(after) == len(cmds) + 1 and last["preflight"] and not last["flying"] and not last["sticks"] and last["seq"] == 0

    # ---------------------------------------------------------------- a model that only climbs, then only goes forward
    web.should_exit = True
    for move, check in (("climb", lambda: sim.max_alt), ("forward", lambda: sim.max_dist)):
        srv = fs.Server(OneMove(move), copy.deepcopy(cfg), f"smoke_tello_{move}", save_frames=True)
        url, w2 = serve(srv)
        sim.north = sim.east = sim.max_alt = sim.max_dist = 0.0
        pit = tc.Cockpit(link, FakeVideo(), tc.FlightServer(url), srv.health(), tmp / "laptop" / move, settle_s=0.0,
                         min_period_s=0.0, move_timeout_s=1, run_clock=Clock(), say=said.append)
        pit.key("t")
        wait(lambda: link.flying, "take-off")
        pit.key("g")
        wait(lambda: len(steps_of(pit.log_path, 1)) >= 40, f"forty steps of {move}", 60)
        pit.key("E")
        wait(lambda: not sim.flying and not link.flying and not pit.model_flying, "the motors to stop")
        limit = env["ceiling_m"] if move == "climb" else env["geofence_radius_m"]
        assert limit - 0.2 <= check() <= limit + 0.2 + 1e-6, (move, check())
        notes = " ".join(pd.read_csv(tmp / f"smoke_tello_{move}" / "commands.csv").note.fillna(""))
        assert ("at_ceiling" if move == "climb" else "at_fence") in notes
        assert "emergency" in sim.received
        w2.should_exit = True

    # ---------------------------------------------------------------- the fence, whichever way the heading counts
    # Forward 1 m, a quarter turn to the right, then sideways to the left for ever: the drone keeps going the way
    # it first went. A position estimate that mirrors the heading would send it 3 m and more past the fence.
    for reported in (1, -1):
        sim.yaw_reported_sign = reported
        sim.yaw = sim.north = sim.east = sim.max_dist = 0.0
        sim.push_state()
        name = f"smoke_tello_yaw{'cw' if reported > 0 else 'ccw'}"
        srv = fs.Server(Scripted(["forward"] * 5 + ["turn_right"] * 4 + ["slide_left"]), copy.deepcopy(cfg), name)
        url, w4 = serve(srv)
        pit = tc.Cockpit(link, FakeVideo(), tc.FlightServer(url), srv.health(), tmp / "laptop" / name, settle_s=0.0,
                         min_period_s=0.0, move_timeout_s=1, run_clock=Clock(), say=said.append)
        pit.key("t")
        wait(lambda: link.flying, "take-off")
        pit.key("g")
        wait(lambda: len(steps_of(pit.log_path, 1)) >= 40, "forty scripted steps", 60)
        pit.key("l")
        wait(lambda: not sim.flying and not link.flying and not pit.model_flying, "the landing")
        assert env["geofence_radius_m"] - 0.2 <= sim.max_dist <= env["geofence_radius_m"] + 0.2 + 1e-6, \
            f"heading counted {'clockwise' if reported > 0 else 'anticlockwise'}: {sim.max_dist:.2f} m from the mark"
        assert abs(pit.odo.dist - math.hypot(sim.north, sim.east)) < 1e-6
        noted = pd.read_csv(pit.log_path).note.fillna("").str.contains("yaw_sign_mismatch").any()
        assert noted == (reported < 0) and pit.yaw_sign == reported
        logged_sign = {json.loads(s)["yaw_sign"] for s in pd.read_csv(tmp / name / "commands.csv").telemetry_json.iloc[12:]}
        assert logged_sign == {float(reported)}, logged_sign
        w4.should_exit = True
    sim.yaw_reported_sign = 1
    sim.yaw = 0.0
    sim.push_state()

    # ---------------------------------------------------------------- a model that answers with nonsense
    # On 13 Dec 2026 the model on the server answered " cooper cooper cooper ..." to every frame. The server counts
    # that as a hold, so the drone just hovered. The pilot has to be shown what the model said, and told.
    srv = fs.Server(OneMove(GARBAGE), copy.deepcopy(cfg), "smoke_tello_garbage")
    url, w5 = serve(srv)
    ok, raw, _rtt = tc.model_check(tc.FlightServer(url), jpeg, link.state(), health["action_vocab"])
    assert not ok and raw == GARBAGE, (ok, raw)          # caught on the ground, before any take-off
    pit = tc.Cockpit(link, FakeVideo(), tc.FlightServer(url), srv.health(), tmp / "laptop" / "garbage", settle_s=0.0,
                     min_period_s=0.0, move_timeout_s=1, run_clock=Clock(), say=said.append)
    pit.key("t")
    wait(lambda: link.flying, "take-off")
    n_moves, n_said = len(sim.moves()), len(SAID)
    pit.key("g")
    wait(lambda: len(steps_of(pit.log_path, 1)) >= 12, "twelve steps of nonsense", 60)
    assert pit.model_flying, "nonsense from the model is the pilot's call, not a reason to end the run"
    pit.key("l")
    wait(lambda: not sim.flying and not link.flying and not pit.model_flying, "the landing")
    new = SAID[n_said:]
    notes = [s for s in new if "no move word" in s]
    assert len(notes) == 1 and "cooper" in notes[0] and "points at the server" in notes[0], notes
    assert sum("said: ' cooper cooper" in s or "said: 'cooper cooper" in s for s in new) >= 12, new[:6]
    assert len(sim.moves()) == n_moves, "the drone was sent a move on a nonsense answer"
    garbage = pd.read_csv(pit.log_path, encoding="utf-8")
    assert garbage.note.fillna("").str.contains("no_move_word_in_5_replies").sum() == 1
    assert set(garbage[garbage.seq.notna()].raw_text) == {GARBAGE.strip()} or set(garbage[garbage.seq.notna()].raw_text) == {GARBAGE}
    w5.should_exit = True

    # ---------------------------------------------------------------- holds keep the drone awake; a lost server ends the run
    tc.KEEPALIVE_S = 0.15
    srv = fs.Server(OneMove("hold"), copy.deepcopy(cfg), "smoke_tello_hold", save_frames=True)
    url, w3 = serve(srv)
    pit = tc.Cockpit(link, FakeVideo(), tc.FlightServer(url), srv.health(), tmp / "laptop" / "hold", settle_s=0.0,
                     min_period_s=0.05, move_timeout_s=1, run_clock=Clock(), say=said.append)
    pit.key("t")
    wait(lambda: link.flying, "take-off")
    for _ in range(10):                                  # the pilot's own nudges stop at the room's limits too
        n = len(SAID)
        pit.key("r")
        wait(lambda: len(SAID) > n, "the answer to a nudge up")
    assert env["ceiling_m"] <= sim.alt <= env["ceiling_m"] + 0.2 + 1e-6 and any("not climbing" in s for s in SAID), sim.alt
    for _ in range(12):
        n = len(SAID)
        pit.key("f")
        wait(lambda: len(SAID) > n, "the answer to a nudge down")
    assert 0.3 - 1e-6 <= sim.alt <= 0.5 and any("too close to the floor" in s for s in SAID), sim.alt
    for _ in range(2):
        n = len(sim.moves())
        pit.key("r")
        wait(lambda: len(sim.moves()) == n + 1, "the climb back into the band")
    time.sleep(0.1)
    asked = sim.received.count("battery?")
    pit.key("g")
    wait(lambda: sim.received.count("battery?") >= asked + 3, "the keep-alive during a run of holds", 20)
    assert not [c for c in sim.received[-20:] if c.startswith("rc ")], "rc commands must not be mixed with moves"
    w3.should_exit = True                                # the server goes away in mid-run
    wait(lambda: any("three failures in a row" in s for s in said), "the run to end without a server", 60)
    assert not pit.model_flying and link.flying and sim.flying, "the drone should be hovering, in the pilot's hands"
    pit.key("g")                                         # and a new run cannot start without a server
    wait(lambda: any("not reachable" in s for s in said), "the refusal to start without a server", 30)
    pit.key("l")
    wait(lambda: not sim.flying and not link.flying, "the landing")

    # ---------------------------------------------------------------- scripts 61 and 63 on the recorded session
    runs = []
    o = sp.sh("scripts/61_sessions_to_manifest.py", "--sessions", "smoke_tello01", "--site", "smoke_room",
              "--flights", tmp, "--out", tmp / "manifest_tello.csv")
    runs.append(Path(o.strip().splitlines()[-1].split("written ")[-1]))
    assert "pitch probe will be skipped" in o
    man = pd.read_csv(tmp / "manifest_tello.csv")
    assert len(man) == len(cmds) and set(man.altitude_method) == {"tof"} and man.model_in_control.all()
    assert man.pitch.isna().all() and man.x.isna().all() and man.lat.isna().all()
    assert man.altitude_agl.between(0.3, 2.4).all() and man.yaw.between(0, 360).all() and man.yaw.nunique() > 10

    o = sp.sh("scripts/63_score_commands.py", "--sessions", "smoke_tello01", "--flights", tmp)
    run63 = Path(o.strip().splitlines()[-1].split("written ")[-1])
    runs.append(run63)
    marks, attempts = pd.read_csv(run63 / "command_scores.csv"), pd.read_csv(run63 / "task_scores.csv")
    assert set(marks.kind) == {"altitude", "yaw", "move"}, set(marks.kind)
    one = attempts[attempts.attempt <= attempts[attempts.task_id == "hold"].attempt.min()]       # the first pass
    assert list(one.task_id) == [k["id"] for k in script if k.get("target")], list(one.task_id)
    for tid in ("slide_right", "slide_left", "turn_right", "hold"):
        assert one[one.task_id == tid].success.all(), tid
    # believing it is 30% higher than it is, the stand-in stops below 2 m: a miss that script 63 has to see
    high = one[one.task_id == "alt_high"].iloc[0]
    assert not high.success and high.end_state < 1.75, high[["end_state", "success"]].to_dict()

    # an old-style session (no alt_method in its telemetry) still reads as height above take-off
    old = tmp / "smoke_old"
    (old / "frames").mkdir(parents=True)
    (old / "frames" / "000001.jpg").write_bytes(sp.jpeg())
    pd.DataFrame([{"frame_ts": time.time(), "rel_alt": 5.0, "action": "hold", "steer_delta": 0.0, "seq": 1, "yaw": 10,
                   "gimbal_pitch": -45, "lat": -35.2, "lon": 149.1, "sats": 20, "frame_file": "frames/000001.jpg",
                   "telemetry_json": json.dumps({"flying": True, "sticks": True}), "task_id": "hold",
                   "chosen": "hold"}]).to_csv(old / "commands.csv", index=False)
    o = sp.sh("scripts/61_sessions_to_manifest.py", "--sessions", "smoke_old", "--site", "x", "--flights", tmp,
              "--out", tmp / "old.csv")
    runs.append(Path(o.strip().splitlines()[-1].split("written ")[-1]))
    assert set(pd.read_csv(tmp / "old.csv").altitude_method) == {"rel_takeoff"}

    # ---------------------------------------------------------------- the laptop's own files
    settings = json.loads(next((tmp / "laptop" / "smoke_tello01").glob("tello_client_*.json")).read_text())
    assert settings["steps"] == {"vertical_cm": 20, "horizontal_cm": 20, "turn_deg": 20}
    assert settings["picture"] == {"aspect": "16:9", "width": 640, "jpeg_quality": 80}
    kept = sorted((tmp / "laptop" / "smoke_tello01").glob("tello_client_*_run1_*.jpg"))
    assert [k.stem.split("_")[-1] for k in kept[:3]] == ["0001", "0031", "0061"], [k.name for k in kept]
    assert Image.open(kept[0]).size == (640, 360) and len(list((tmp / "laptop" / "smoke_tello01").glob("*_run2_0001.jpg"))) == 1
    events = pd.read_csv(cockpit.log_path).note.fillna("")
    for needed in ("takeoff:ok", "pilot:takeover", "pilot:forward 20:ok", "pilot:zero_position", "run_end:", "land:"):
        assert events.str.contains(needed, regex=False).any(), f"the laptop log has no {needed}"

    assert not sim.crashed, sim.crashed
    assert env["ceiling_m"] + 0.2 + 0.5 <= REAL_CEILING_M + 1e-9, "the simulated room is too low for this config"

    plain_text_check()
    udp_video_check()

    for run in runs:
        shutil.rmtree(run, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
