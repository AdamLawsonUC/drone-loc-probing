#!/usr/bin/env python
"""Tello client: the laptop side of an indoor flight with a standard Ryze Tello.

It does for a Tello what the "Probe flight" screen of the phone app does for the DJI Mini 3: it sends the camera
picture and the drone's state to the flight server (scripts/80_flight_server.py), gets one move back, and has the
drone carry it out. The server, the model, the prompt and what is recorded are the same as for the Mini 3.
A Tello has no remote controller, so this script is also the pilot's controls: it takes off and lands, and any key
takes the drone away from the model.

Usage (laptop on the Tello's Wi-Fi, flight server reachable through the tunnel; see docs/tello_indoor.md):
  python scripts/81_tello_client.py --server http://localhost:8765

Needs, on the laptop:  pip install djitellopy==2.5.0 requests pillow numpy

Keys (no Enter needed)
  t        take off
  g        go: the model flies the server's timed script from the top
  SPACE    stop the model; the drone hovers and is yours. ANY key does this while the model is flying
  w s a d  nudge forward, back, left, right by one step        (when the model is not flying)
  r f      nudge up, down by one step
  z x      turn left, right by one step
  0        the drone is over the take-off mark: set the position estimate back to zero
  l        land
  E        (capital) EMERGENCY: motors off at once, the drone drops
  i        print the drone's state
  q        quit (only on the ground)

One move is one step. The server answers with a speed for each axis, as it does for the Mini 3; the Tello gets a
distance instead, the speed times one command period (0.2 m/s at 1 Hz is "up 20", 20 deg/s is "cw 20"), because a
Tello measures its own travel and a distance command is exact where a speed is not. 20 cm is the smallest move a
Tello accepts. The drone answers when the move is done, a short pause lets it settle, and the next picture is
taken. So the loop runs at one move every one to two seconds, not exactly one a second.

What is sent with every frame (the telemetry the server logs)
  rel_alt        height in metres from the downward range sensor (alt_method "tof"): height above whatever is
                 under the drone. If the sensor gives no reading, the Tello's own height above take-off, in 10 cm
                 steps (alt_method "h")
  yaw            the Tello's gyro heading in degrees, -180 to 180, clockwise positive, counted from where the
                 drone pointed when it was switched on. Not a compass heading. The first turn of a flight
                 checks which way the drone counts: yaw_sign is 1 for clockwise, and -1 (with a note on the
                 screen) if this drone counts the other way
  home_dist_m, home_bearing_deg   from the laptop's own sum of the moves the drone reported as done since
                 take-off (est_north_m, est_east_m). An estimate for the fence, not a label
  flying, sticks, battery_pct, run_t, seq, ts (on the server's clock)   as from the phone app
  body_pitch, body_roll, tof_cm, h_cm, baro_m, vgx, vgy, vgz, last_cmd, last_reply   the Tello's own state
  no gimbal_pitch, lat, lon or sats: the camera is fixed and there is no GPS

The picture: the Tello sends 960 x 720. By default the middle 16:9 of it is kept and scaled to 640 x 360, which
is the shape the phone app sends for the Mini 3, so the model sees the same number of image tokens on both drones.
--aspect native keeps the whole 4:3 picture (640 x 480).

Produces, on the laptop, in flights/<session>/ (the server writes its own files in its flights/<session>/):
  tello_client_<time>.csv    one row per step and per pilot key: height, heading, task, what the model chose,
                             the command sent to the drone, its answer and how long it took, round trip, battery
  tello_client_<time>.json   the settings of this run of the client: picture shape, step sizes, library versions,
                             the server's envelope
  tello_client_<time>_run<k>_<seq>.jpg   the picture sent at the first step of each run and every 30th after it
                             (--keep-every), exactly as the model got it, so it can be looked at without the server

The model's answer. The server takes the first move word in the model's reply and counts a reply with none as a
hold. When the reply is not simply a move word, the line on the screen shows what the model said. After five
replies in a row with no move word at all, a NOTE says so: a healthy model answers with one word, so that points
at the server (the model did not load properly), not at the drone.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import logging
import math
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
CLIENT_VERSION = "tello-client 2 (13 Dec 2026)"

TELLO_MIN_STEP_CM = 20          # the smallest distance a Tello accepts
TELLO_MAX_STEP_CM = 100         # nothing in a room needs more in one move
MAX_FAILURES = 3                # failed pictures or requests in a row before the run ends
FRAME_MAX_AGE_S = 1.0           # a picture older than this is not sent
KEEPALIVE_S = 5.0               # a Tello lands by itself after 15 s without a command
NO_MOVE_WARN = 5                # answers in a row with no move word in them before the pilot is told
LOG_FIELDS = ["time", "run", "seq", "run_t", "rel_alt", "alt_method", "yaw", "battery_pct", "task_id", "chosen",
              "action", "command", "reply", "move_s", "rtt_ms", "server_ms", "frame_age_ms", "est_north_m",
              "est_east_m", "home_dist_m", "note", "raw_text", "tof_cm", "h_cm", "body_pitch", "body_roll"]

HELP = """Keys:  t take off   g go (model flies)   SPACE stop the model   l land   E EMERGENCY motors off
       w/s forward/back   a/d left/right   r/f up/down   z/x turn left/right   0 zero position   i state   q quit
       While the model is flying, ANY key stops it and gives you the drone."""


# ----------------------------------------------------------------------------------------------- small pieces
def height_m(state: dict) -> tuple[Optional[float], str]:
    """Height in metres and where it came from. The range sensor reads 10 on the ground and a very large number
    when it sees nothing, so only readings between those count."""
    tof, h = state.get("tof"), state.get("h")
    if isinstance(tof, (int, float)) and 10 < tof < 1000:
        return tof / 100.0, "tof"
    if isinstance(h, (int, float)):
        return h / 100.0, "h"
    return None, ""


def step_sizes(env: dict) -> dict:
    """The server's speeds as Tello steps: centimetres up or down, centimetres over the floor, degrees of turn."""
    period = 1.0 / max(0.1, float(env.get("command_rate_hz", 1.0)))

    def cm(speed) -> int:
        speed = float(speed or 0)
        if speed <= 0:
            return 0
        return int(min(TELLO_MAX_STEP_CM, max(TELLO_MIN_STEP_CM, round(speed * period * 100))))

    turn = float(env.get("yaw_rate_dps", 0) or 0) * period
    return {"vertical_cm": cm(env.get("max_vertical_mps")), "horizontal_cm": cm(env.get("max_horizontal_mps")),
            "turn_deg": int(min(90, max(1, round(turn)))) if turn > 0 else 0}


def command_for(reply: dict, steps: dict) -> tuple[str, float, float]:
    """The Tello command for the server's answer: (command or "", direction of travel relative to the nose in
    degrees or nan, metres travelled over the floor). The server gives one move at a time."""
    up, fwd = float(reply.get("vertical_mps") or 0), float(reply.get("forward_mps") or 0)
    right, turn = float(reply.get("right_mps") or 0), float(reply.get("yaw_dps") or 0)
    v, h, a = steps["vertical_cm"], steps["horizontal_cm"], steps["turn_deg"]
    if up and v:
        return f"{'up' if up > 0 else 'down'} {v}", math.nan, 0.0
    if fwd and h:
        return f"{'forward' if fwd > 0 else 'back'} {h}", 0.0 if fwd > 0 else 180.0, h / 100.0
    if right and h:
        return f"{'right' if right > 0 else 'left'} {h}", 90.0 if right > 0 else 270.0, h / 100.0
    if turn and a:
        return f"{'cw' if turn > 0 else 'ccw'} {a}", math.nan, 0.0
    return "", math.nan, 0.0


def encode_frame(rgb, aspect: str = "16:9", width: int = 640, quality: int = 80) -> tuple[bytes, int, int]:
    """The picture as the JPEG that goes to the server: (bytes, width, height). rgb is height x width x 3, RGB."""
    from PIL import Image
    img = Image.fromarray(rgb)
    w, h = img.size
    if aspect == "16:9":
        keep = int(round(w * 9 / 16))
        if keep < h:                                   # 4:3 from the Tello: keep the middle rows
            top = (h - keep) // 2
            img = img.crop((0, top, w, top + keep))
    w, h = img.size
    if w > width:
        img = img.resize((width, int(round(h * width / w))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), img.size[0], img.size[1]


def reply_kind(raw: str, vocab: list) -> str:
    """"word" if the model's reply is one move word and nothing else, "has_word" if a move word is in it somewhere
    (the server takes the first), "none" if there is no move word in it (the server then holds)."""
    text = re.sub(r"[\s\-]+", "_", str(raw).lower().strip()).strip("._!?\"'")
    if text in vocab:
        return "word"
    return "has_word" if any(re.search(rf"(?<![a-z]){re.escape(a)}(?![a-z])", text) for a in vocab) else "none"


class Odometer:
    """The laptop's own idea of where the drone is: the sum of the moves the drone reported as done since
    take-off, turned by the heading it reported at the time. North is where the nose pointed at heading 0."""

    def __init__(self):
        self.north = self.east = 0.0

    def reset(self) -> None:
        self.north = self.east = 0.0

    def add(self, yaw_deg: float, direction_deg: float, metres: float) -> None:
        a = math.radians(float(yaw_deg) + direction_deg)
        self.north += metres * math.cos(a)
        self.east += metres * math.sin(a)

    @property
    def dist(self) -> float:
        return math.hypot(self.north, self.east)

    @property
    def bearing(self) -> float:
        return math.degrees(math.atan2(self.east, self.north)) if self.dist > 1e-6 else 0.0


# ----------------------------------------------------------------------------------------------- flight server
class FlightServer:
    """The three calls the phone app makes: /health, the clock offset from it, and /act."""

    def __init__(self, base: str, token: str = ""):
        import requests
        self.base = base.rstrip("/")
        self.http = requests.Session()
        if any(h in self.base for h in ("://localhost", "://127.0.0.1")):
            self.http.trust_env = False                # a proxy set on the laptop must not catch the tunnel
        self.headers = {"X-Flight-Token": token} if token else {}

    def health(self) -> dict:
        r = self.http.get(f"{self.base}/health", timeout=5)
        r.raise_for_status()
        return r.json()

    def clock_offset(self, samples: int = 5) -> tuple[float, float]:
        """(seconds to add to the laptop clock to get the server clock, best round trip in ms)."""
        best = None
        for _ in range(samples):
            t0 = time.time()
            server_time = float(self.health()["server_time"])
            t1 = time.time()
            if best is None or (t1 - t0) < best[1]:
                best = (server_time - (t0 + t1) / 2.0, t1 - t0)
        return best[0], best[1] * 1000.0

    def act(self, jpeg: bytes, telemetry: dict, timeout: float = 10.0) -> tuple[dict, float]:
        t0 = time.time()
        r = self.http.post(f"{self.base}/act", files={"image": ("frame.jpg", jpeg, "image/jpeg")},
                           data={"telemetry": json.dumps(telemetry, separators=(",", ":"))},
                           headers=self.headers, timeout=timeout)
        rtt = (time.time() - t0) * 1000.0
        r.raise_for_status()
        return r.json(), rtt


# ----------------------------------------------------------------------------------------------- the drone
class Video:
    """Reads the Tello's video (H.264 over UDP) in the background and keeps the newest picture, with a count and
    the time it arrived, so a stream that has stopped is noticed. A damaged packet is skipped, not fatal."""

    def __init__(self, address: str):
        self.address = address
        self.lock = threading.Lock()
        self._frame, self.count, self.last_time, self.error = None, 0, 0.0, ""
        self.stopped = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "Video":
        self.thread.start()
        return self

    def _run(self) -> None:
        import av
        try:
            av.logging.set_level(av.logging.PANIC)     # the decoder's own chatter about damaged packets
        except Exception:
            pass
        while not self.stopped:
            try:
                container = av.open(self.address, timeout=(5, None))
                try:
                    for packet in container.demux(video=0):
                        if self.stopped:
                            break
                        try:
                            frames = packet.decode()
                        except Exception as e:           # a damaged packet: wait for the next good picture
                            self.error = str(e)
                            continue
                        for frame in frames:
                            rgb = frame.to_ndarray(format="rgb24")
                            with self.lock:
                                self._frame, self.count, self.last_time = rgb, self.count + 1, time.time()
                finally:
                    container.close()
            except Exception as e:
                self.error = str(e)
                time.sleep(0.5)

    def latest(self):
        """(picture or None, how many have arrived, when the newest arrived)."""
        with self.lock:
            return self._frame, self.count, self.last_time

    def stop(self) -> None:
        self.stopped = True


class Link:
    """One command at a time to the Tello, each with its answer. Wraps djitellopy's Tello object.

    Moves are sent once and never repeated: if the answer is lost, sending "up 20" again could move the drone
    twice. An answer left over from an earlier command is thrown away before the next one is sent."""

    def __init__(self, tello):
        self.t = tello
        self.lock = threading.Lock()
        self.busy = False
        self.last_send = 0.0
        self.flying = False

    def state(self) -> dict:
        return dict(self.t.get_current_state() or {})

    def command(self, cmd: str, timeout: int = 7) -> tuple[str, float]:
        """Send and wait: ("ok" | "timeout" | the drone's own error text, seconds it took)."""
        with self.lock:
            self.busy = True
            try:
                self.t.get_own_udp_object()["responses"].clear()
                t0 = time.time()
                reply = str(self.t.send_command_with_return(cmd, timeout=int(timeout)))
                took = time.time() - t0
            finally:
                self.busy = False
                self.last_send = time.time()
        low = reply.lower().strip()
        if low.startswith("aborting command"):
            return "timeout", took
        if low == "ok" or (low.startswith("ok") and "error" not in low):
            return "ok", took
        return reply.strip() or "empty", took

    def keepalive(self) -> None:
        self.command("battery?", timeout=3)

    def emergency(self) -> None:
        self.t.send_command_without_return("emergency")       # no lock: this must go out whatever else is waiting
        self.flying = False

    def land_now(self) -> None:
        self.t.send_command_without_return("land")            # at once; the worker confirms it afterwards


def connect_tello(host: str):
    """A djitellopy Tello in SDK mode, or an exit with what to check."""
    try:
        from djitellopy import Tello
    except ImportError:
        sys.exit("djitellopy is not installed on this machine:  pip install djitellopy==2.5.0")
    Tello.LOGGER.setLevel(logging.ERROR)
    try:
        tello = Tello(host=host, retry_count=1)
    except OSError as e:
        sys.exit(f"Could not open the Tello's network ports ({e}). Is another copy of this script still running?")
    link = Link(tello)
    for _ in range(3):
        reply, _took = link.command("command", timeout=3)
        if reply == "ok":
            break
    else:
        sys.exit(f"The Tello did not answer at {host}. Is the laptop's Wi-Fi on the TELLO-xxxxxx network, and is "
                 f"the drone switched on?")
    t0 = time.time()
    while not link.state() and time.time() - t0 < 3:
        time.sleep(0.05)
    if not link.state():
        sys.exit("The Tello answers but sends no state. Windows Firewall may be blocking Python on a public network "
                 "(UDP ports 8890 and 11111): allow python.exe on public networks, then start again.")
    return tello, link


# ----------------------------------------------------------------------------------------------- the cockpit
class Cockpit:
    """Everything between the pilot's keys, the drone and the flight server.

    key() is called for every key and never waits on the drone. A single worker thread does the things that take
    time (take-off, landing, nudges, and the model's run), one after another."""

    def __init__(self, link: Link, video, server: FlightServer, health: dict, log_dir: Path, *,
                 aspect: str = "16:9", width: int = 640, quality: int = 80, settle_s: float = 0.4,
                 min_period_s: float = 0.5, move_timeout_s: int = 7,
                 run_clock: Optional[Callable[[], float]] = None, keep_every: int = 30,
                 say: Callable[[str], None] = print, extra: Optional[dict] = None):
        self.link, self.video, self.server, self.health = link, video, server, health
        self.env = health["envelope"]
        self.steps = step_sizes(self.env)
        self.aspect, self.width, self.quality, self.settle_s = aspect, width, quality, settle_s
        self.move_timeout_s = int(move_timeout_s)      # how long to wait for the drone's answer to one move
        self.period = max(min_period_s, 1.0 / max(0.1, float(self.env.get("command_rate_hz", 1.0))))
        self.stale_s = float(self.env.get("hold_on_stale_s", 3.0))
        self.floor, self.ceiling = float(self.env["floor_m"]), float(self.env["ceiling_m"])
        self.margin = 2.0 * self.steps["vertical_cm"] / 100.0 + 0.1      # two steps past a limit ends the run
        self.min_battery = int(math.ceil(float(self.env.get("min_battery_pct", 20) or 20)))
        self.run_clock = run_clock
        self._say = say
        self.keep_every = int(keep_every)              # a picture is kept on the laptop every so many steps
        self.vocab = [str(a) for a in (health.get("action_vocab") or [])]
        self.log_failed = False
        self.odo = Odometer()
        self.jobs: "queue.Queue[tuple]" = queue.Queue()
        self.stop_run = threading.Event()
        self.model_flying = False
        self.run_pending = False                   # g was pressed and the run has not begun yet
        self.land_wanted = False
        self.quit = False
        self.run_index = 0
        self.clock_offset = 0.0
        self.last_cmd, self.last_reply, self.last_move_s = "", "", 0.0
        # The position estimate takes the Tello's heading to grow clockwise. The first turn checks that; if this
        # drone counts the other way, yaw_sign becomes -1 and the estimate follows, so the fence stays right.
        self.yaw_sign, self.yaw_ref, self.yaw_sign_checked = 1.0, None, False
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"tello_client_{stamp}.csv"
        # utf-8, said outright: the model's reply is logged as it came, and Windows' own default encoding cannot
        # write every character a model can produce (that ended the first Tello run, 13 Dec 2026)
        with self.log_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(LOG_FIELDS)
        settings = {"client": CLIENT_VERSION, "started": dt.datetime.now().isoformat(timespec="seconds"),
                    "server": server.base, "session": health.get("session"), "model": health.get("model"),
                    "envelope": self.env, "steps": self.steps, "picture": {"aspect": aspect, "width": width,
                                                                          "jpeg_quality": quality},
                    "settle_s": settle_s, "period_s": self.period, **(extra or {})}
        (log_dir / f"tello_client_{stamp}.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()
        self.keeper = threading.Thread(target=self._keep_alive, daemon=True)
        self.keeper.start()

    def say(self, text: str) -> None:
        """Print a line. A character the console cannot show must never stop anything."""
        try:
            self._say(text)
        except UnicodeEncodeError:
            try:
                self._say(text.encode("ascii", "backslashreplace").decode("ascii"))
            except Exception:
                pass
        except Exception:
            pass

    # ------------------------------------------------------------------ the pilot
    def key(self, ch: str) -> None:
        if not ch:
            return
        if ch == "E":
            self.link.emergency()
            self.stop_run.set()
            self._drain()
            self._log_event("pilot:EMERGENCY")
            self.say("\aEMERGENCY: motors off.")
            return
        if self.model_flying or self.run_pending:  # any key is a takeover, as a stick is on the Mini 3
            self.stop_run.set()
            self._drain()                          # nothing queued earlier may start after a takeover
            self.say("Model stopped. The drone is hovering and is yours.")
            self._log_event(f"pilot:takeover:{ch!r}")
            if ch.lower() != "l":
                return
        ch = ch.lower()
        if ch == "l":
            self.land_wanted = True
            if self.link.flying:
                self.link.land_now()
            self.jobs.put(("land",))
        elif ch == "t":
            self.jobs.put(("takeoff",))
        elif ch == "g":
            self.run_pending = True
            self.jobs.put(("run",))
        elif ch in NUDGES:
            if self.jobs.qsize() >= 2:             # a held-down key must not queue moves for later
                return
            self.jobs.put(("nudge", ch))
        elif ch == "0":
            self.odo.reset()
            self._log_event("pilot:zero_position")
            self.say("Position estimate set to zero: the drone is taken to be over the take-off mark.")
        elif ch == "i":
            self.say(self.status_line())
        elif ch == "q":
            if self.link.flying:
                self.say("The drone is flying. Land first (l), then q.")
            else:
                self.quit = True
        elif ch == " ":
            self.say("The model is not flying.")
        else:
            self.say(HELP)

    def status_line(self) -> str:
        s = self.link.state()
        alt, src = height_m(s)
        _frame, count, when = self.video.latest()
        age = (time.time() - when) if when else float("nan")
        return (f"battery {s.get('bat', '?')}%  height {alt if alt is not None else '?'} m ({src or 'no reading'})  "
                f"heading {s.get('yaw', '?')}  est. {self.odo.dist:.1f} m from take-off  "
                f"{'flying' if self.link.flying else 'on the ground'}  pictures {count} (newest {age:.1f} s ago)")

    def heading(self, yaw) -> float:
        """The heading the position estimate uses: the reported one, mirrored about the take-off heading if this
        drone turned out to count anticlockwise."""
        if self.yaw_ref is None:
            self.yaw_ref = float(yaw)
        return self.yaw_ref + self.yaw_sign * ((float(yaw) - self.yaw_ref + 180.0) % 360.0 - 180.0)

    def fence_bearing(self, yaw) -> float:
        """Bearing from the take-off mark to the drone, in the frame of the reported heading, which is what the
        server compares it with: the angle between nose and bearing is the estimate's own."""
        return (float(yaw) - (self.heading(yaw) - self.odo.bearing) + 180.0) % 360.0 - 180.0

    # ------------------------------------------------------------------ the worker
    def _drain(self) -> None:
        self.run_pending = False
        while True:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                return

    def _work(self) -> None:
        while True:
            job = self.jobs.get()
            try:
                if job[0] == "takeoff":
                    self._takeoff()
                elif job[0] == "land":
                    self._land()
                elif job[0] == "nudge":
                    self._nudge(job[1])
                elif job[0] == "run":
                    self._run()
            except Exception as e:                       # the worker must outlive any one job
                self.model_flying = False
                self.say(f"\aProblem: {e}")
                if job[0] == "run":
                    self.say("The model's run has stopped because of it. If the drone is in the air it is hovering "
                             "and is yours: g starts the script again, l lands.")
                self._log_event(f"error:{e}")

    def _keep_alive(self) -> None:
        while True:
            time.sleep(1.0)
            try:
                if self.link.flying and not self.link.busy and time.time() - self.link.last_send > KEEPALIVE_S:
                    self.link.keepalive()
            except Exception:
                pass

    def _takeoff(self) -> None:
        if self.link.flying:
            self.say("Already flying.")
            return
        bat = self.link.state().get("bat")
        if isinstance(bat, (int, float)) and bat <= self.min_battery:
            self.say(f"Battery {bat}% is at or below the {self.min_battery}% limit. Change the battery.")
            return
        self.land_wanted = False
        self.say("Taking off ...")
        reply, took = self.link.command("takeoff", timeout=20)
        self._log_event(f"takeoff:{reply}")
        if reply != "ok":
            self.say(f"Take-off was not confirmed ({reply}). If the drone is in the air, it is yours: l lands it.")
            alt, _src = height_m(self.link.state())
            self.link.flying = bool(alt and alt > 0.25)
            return
        self.link.flying = True
        self.odo.reset()
        yaw = self.link.state().get("yaw")
        self.yaw_ref = float(yaw) if isinstance(yaw, (int, float)) else None
        self.say(f"In the air after {took:.0f} s. {self.status_line()}")
        self.say("g = the model flies.  Nudge with w s a d r f z x.  l = land.")

    def _land(self) -> None:
        self.stop_run.set()
        reply, _took = self.link.command("land", timeout=10)
        alt, _src = height_m(self.link.state())
        if reply == "ok" or not alt or alt < 0.25:
            self.link.flying = False
            self.say("Landed.")
        else:
            self.say(f"Landing was not confirmed ({reply}); height reads {alt:.2f} m. Press l again, or E to cut the motors.")
        self._log_event(f"land:{reply}")
        self.land_wanted = False

    def _move(self, cmd: str, direction: float, metres: float) -> tuple[str, float]:
        """Send one move and keep the position estimate. Returns (reply, seconds)."""
        before = self.link.state().get("yaw")
        reply, took = self.link.command(cmd, timeout=self.move_timeout_s)
        self.last_cmd, self.last_reply, self.last_move_s = cmd, reply, round(took, 2)
        if "motor stop" in reply.lower():
            self.link.flying = False
        if metres and reply in ("ok", "timeout") and isinstance(before, (int, float)):
            self.odo.add(self.heading(before), direction, metres)     # a move with no answer is counted as done
        if reply == "ok" and cmd.split()[0] in ("cw", "ccw") and not self.yaw_sign_checked:
            after = self.link.state().get("yaw")
            asked = float(cmd.split()[1]) * (1 if cmd.startswith("cw") else -1)
            if isinstance(before, (int, float)) and isinstance(after, (int, float)) and abs(asked) >= 10:
                got = (after - before + 180.0) % 360.0 - 180.0
                if abs(got) >= 5:
                    self.heading(before)                          # fixes the reference, if take-off did not
                    self.yaw_sign_checked = True
                    if got * asked < 0:
                        self.yaw_sign = -1.0
                        self.say("NOTE: this Tello's heading counts anticlockwise. The position estimate and the "
                                 "fence have been corrected. Tell Claude, so the heading labels of this session "
                                 "are flipped before the data is used.")
                        self._log_event("yaw_sign_mismatch")
        return reply, took

    def _nudge(self, ch: str) -> None:
        if not self.link.flying:
            self.say("Not flying. t takes off.")
            return
        word, direction, kind = NUDGES[ch]
        size = self.steps["turn_deg"] if kind == "turn" else self.steps["vertical_cm" if kind == "vertical" else "horizontal_cm"]
        size = size or 20
        alt, _src = height_m(self.link.state())
        if kind == "vertical" and alt is not None:           # the pilot's nudges keep to the room's limits too
            if word == "up" and alt >= self.ceiling:
                self.say(f"  At {alt:.2f} m. The ceiling limit is {self.ceiling:g} m: not climbing.")
                return
            if word == "down" and alt - size / 100.0 < 0.3:
                self.say(f"  At {alt:.2f} m: too close to the floor for another step down. l lands.")
                return
        reply, took = self._move(f"{word} {size}", direction, size / 100.0 if kind == "horizontal" else 0.0)
        self._log_event(f"pilot:{word} {size}:{reply}")
        alt, _src = height_m(self.link.state())
        self.say(f"  {word} {size}: {reply} ({took:.1f} s)   height {alt if alt is not None else '?'} m, "
                 f"est. {self.odo.dist:.1f} m from take-off")

    # ------------------------------------------------------------------ the model's run
    def _why_not_start(self) -> str:
        if not self.link.flying:
            return "Not flying. t takes off first."
        s = self.link.state()
        alt, _src = height_m(s)
        if alt is None:
            return "No height reading from the drone."
        if not self.floor <= alt <= self.ceiling:
            return (f"Height {alt:.2f} m is outside {self.floor:g} to {self.ceiling:g} m. "
                    f"Use r and f to get inside, then g.")
        bat = s.get("bat")
        if isinstance(bat, (int, float)) and bat <= self.min_battery:
            return f"Battery {bat}% is at or below the {self.min_battery}% limit. Land and change the battery."
        _frame, count, when = self.video.latest()
        if not count or time.time() - when > FRAME_MAX_AGE_S:
            return "No fresh picture from the drone's camera."
        return ""

    def _run(self) -> None:
        self.stop_run.clear()
        problem = self._why_not_start()
        if problem:
            self.run_pending = False
            self.say(problem)
            return
        try:
            self.clock_offset, rtt = self.server.clock_offset()
        except Exception as e:
            self.run_pending = False
            self.say(f"Flight server not reachable at {self.server.base}: {e}")
            return
        if self.stop_run.is_set():                 # a key was pressed while the run was being set up
            self.run_pending = False
            return
        self.run_index += 1
        self.model_flying = True
        self.run_pending = False
        self.say(f"Run {self.run_index}: the model is flying (server round trip {rtt:.0f} ms). ANY key stops it.")
        start = time.time()
        clock = self.run_clock or (lambda: time.time() - start)
        seq, failures, low, last_task, ended = 0, 0, 0, "", "stopped by the pilot"
        no_word, warned = 0, False                     # replies in a row with no move word in them
        try:
            while not self.stop_run.is_set():
                loop_start = time.time()
                seq += 1
                state = self.link.state()
                alt, src = height_m(state)
                bat = state.get("bat")
                if not self.link.flying:
                    ended = "the drone is no longer flying"
                    break
                if isinstance(bat, (int, float)) and bat <= self.min_battery:
                    ended = f"BATTERY {bat}%: at the {self.min_battery}% limit. Land now (l)"
                    self.say("\a")
                    break
                if alt is not None and (alt > self.ceiling + self.margin or alt < self.floor - self.margin):
                    ended = f"height {alt:.2f} m left the band ({self.floor:g} to {self.ceiling:g} m)"
                    break
                low = low + 1 if (alt is not None and alt < 0.15) else 0
                if low >= 3:
                    self.link.flying = False
                    ended = "the drone seems to be on the ground"
                    break

                row = {"run": self.run_index, "seq": seq, "rel_alt": alt, "alt_method": src, "yaw": state.get("yaw"),
                       "battery_pct": bat, "tof_cm": state.get("tof"), "h_cm": state.get("h"),
                       "body_pitch": state.get("pitch"), "body_roll": state.get("roll"),
                       "est_north_m": round(self.odo.north, 2), "est_east_m": round(self.odo.east, 2),
                       "home_dist_m": round(self.odo.dist, 2), "action": "hold"}
                frame, _count, when = self.video.latest()
                capture = time.time()
                if frame is None or capture - when > FRAME_MAX_AGE_S or alt is None:
                    failures += 1
                    row["note"] = "no_frame" if alt is not None else "no_height"
                else:
                    jpeg, w, h = encode_frame(frame, self.aspect, self.width, self.quality)
                    if self.keep_every > 0 and (seq - 1) % self.keep_every == 0:
                        try:
                            name = f"{self.log_path.stem}_run{self.run_index}_{seq:04d}.jpg"
                            (self.log_path.parent / name).write_bytes(jpeg)
                        except OSError:
                            pass
                    run_t = clock()
                    row.update({"run_t": round(run_t, 2), "frame_age_ms": round((capture - when) * 1000)})
                    tel = {"ts": capture + self.clock_offset, "t_client_ms": int(capture * 1000), "run_t": run_t,
                           "seq": seq, "rel_alt": round(alt, 2), "alt_method": src, "yaw": state.get("yaw"),
                           "flying": True, "sticks": True, "platform": "tello", "envelope": "tello_indoor",
                           "battery_pct": bat, "home_dist_m": round(self.odo.dist, 2),
                           "home_bearing_deg": round(self.fence_bearing(state.get("yaw") or 0), 1),
                           "yaw_sign": self.yaw_sign,
                           "est_north_m": round(self.odo.north, 2), "est_east_m": round(self.odo.east, 2),
                           "body_pitch": state.get("pitch"), "body_roll": state.get("roll"),
                           "tof_cm": state.get("tof"), "h_cm": state.get("h"), "baro_m": state.get("baro"),
                           "vgx": state.get("vgx"), "vgy": state.get("vgy"), "vgz": state.get("vgz"),
                           "flight_time_s": state.get("time"), "last_cmd": self.last_cmd,
                           "last_reply": self.last_reply, "last_move_s": self.last_move_s,
                           "frame_w": w, "frame_h": h, "frame_crop": self.aspect,
                           "frame_age_ms": round((capture - when) * 1000)}
                    try:
                        reply, rtt = self.server.act(jpeg, tel)
                        failures = 0
                        row.update({"task_id": reply.get("task_id", ""), "chosen": reply.get("chosen", ""),
                                    "action": reply.get("action", "hold"), "rtt_ms": round(rtt),
                                    "server_ms": reply.get("server_ms"), "note": reply.get("note", ""),
                                    "raw_text": str(reply.get("raw_text", "")).replace("\n", " ")})
                        kind = reply_kind(row["raw_text"], self.vocab) if self.vocab and "raw_text" in reply else "word"
                        if kind != "word":
                            row["said"] = row["raw_text"].strip()[:40]
                        no_word = no_word + 1 if kind == "none" else 0
                        cmd, direction, metres = command_for(reply, self.steps)
                        if reply.get("gimbal_delta_deg"):
                            row["note"] = (row["note"] + " no_gimbal").strip()
                        if not cmd:
                            pass                                                       # a hold: nothing to send
                        elif time.time() - capture > self.stale_s:
                            row["note"] = (row["note"] + " late_reply").strip()        # too old to act on: hover
                        elif self.stop_run.is_set():
                            row["note"] = (row["note"] + " not_flown_pilot_took_over").strip()
                        else:
                            answer, took = self._move(cmd, direction, metres)
                            row.update({"command": cmd, "reply": answer, "move_s": round(took, 2)})
                            if self.settle_s > 0:
                                time.sleep(self.settle_s)
                    except Exception as e:
                        failures += 1
                        row["note"] = f"request_failed: {e}"[:160]
                self._log(row)
                task = row.get("task_id") or ""
                if task and task != last_task:
                    last_task = task
                    self.say(f"--- task: {task}")
                shown = row.get("chosen") or row["action"]
                if row.get("chosen") and row["chosen"] != row["action"]:
                    shown = f"{row['chosen']}>{row['action']}"
                self.say(f"#{seq:<4d} {alt if alt is not None else float('nan'):5.2f} m  hdg {state.get('yaw', '?')!s:>4}  "
                         f"{shown:<18s} {row.get('command', ''):<11s} {row.get('reply', ''):<8s} "
                         f"rtt {row.get('rtt_ms', '-')} ms  bat {bat}%"
                         + (f"  [{row['note']}]" if row.get("note") else "")
                         + (f"  said: {row['said']!r}" if row.get("said") else ""))
                if no_word >= NO_MOVE_WARN and not warned:
                    warned = True
                    self._log_event(f"no_move_word_in_{no_word}_replies")
                    self.say(f"\aNOTE: the model's last {no_word} answers had no move word in them (latest: "
                             f"{row.get('said', '')!r}). The server counts each as a hold. A healthy model answers "
                             f"with one word, so this points at the server, not the drone. Any key stops the run.")
                if failures >= MAX_FAILURES:
                    ended = f"three failures in a row ({row.get('note', '')})"
                    break
                if time.time() - self.link.last_send > KEEPALIVE_S and not self.stop_run.is_set():
                    self.link.keepalive()                      # a run of holds must not let the Tello time out
                rest = self.period - (time.time() - loop_start)
                if rest > 0:
                    self.stop_run.wait(rest)
        finally:
            self.model_flying = False
        self._log_event(f"run_end:{ended}")
        self.say(f"Run {self.run_index} ended: {ended}. {seq} step(s). The drone is hovering and is yours "
                 f"(g = start the script again from the top, l = land).")

    # ------------------------------------------------------------------ the log
    def _log(self, row: dict) -> None:
        """One row to the laptop log. Whatever goes wrong here, the flight goes on: it is said once on the screen."""
        row = {"time": dt.datetime.now().isoformat(timespec="milliseconds"), **row}
        try:
            with self.log_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([row.get(k, "") if row.get(k) is not None else "" for k in LOG_FIELDS])
        except Exception as e:
            if not self.log_failed:
                self.log_failed = True
                self.say(f"NOTE: the laptop log could not be written ({e}). The flight goes on; the server's log is complete.")

    def _log_event(self, note: str) -> None:
        s = self.link.state()
        alt, src = height_m(s)
        self._log({"run": self.run_index, "rel_alt": alt, "alt_method": src, "yaw": s.get("yaw"),
                   "battery_pct": s.get("bat"), "est_north_m": round(self.odo.north, 2),
                   "est_east_m": round(self.odo.east, 2), "home_dist_m": round(self.odo.dist, 2), "note": note,
                   "tof_cm": s.get("tof"), "h_cm": s.get("h")})


# key -> (Tello command word, direction of travel relative to the nose, kind of step)
NUDGES = {"w": ("forward", 0.0, "horizontal"), "s": ("back", 180.0, "horizontal"),
          "d": ("right", 90.0, "horizontal"), "a": ("left", 270.0, "horizontal"),
          "r": ("up", math.nan, "vertical"), "f": ("down", math.nan, "vertical"),
          "x": ("cw", math.nan, "turn"), "z": ("ccw", math.nan, "turn")}


# ----------------------------------------------------------------------------------------------- keyboard
class Keys:
    """Single key presses without Enter. Windows: msvcrt. Elsewhere: the terminal in cbreak mode."""

    def __init__(self):
        self.windows = os.name == "nt"
        if self.windows:
            import msvcrt
            self.msvcrt = msvcrt
        else:
            import termios
            import tty
            self.termios, self.fd = termios, sys.stdin.fileno()
            self.saved = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)

    def get(self) -> str:
        if self.windows:
            if not self.msvcrt.kbhit():
                return ""
            ch = self.msvcrt.getwch()
            if ch in ("\x00", "\xe0"):                 # an arrow or function key sends two codes
                self.msvcrt.getwch()
                return "?"
            return ch
        import select
        if select.select([sys.stdin], [], [], 0)[0]:
            data = os.read(self.fd, 8).decode(errors="ignore")
            return data if len(data) == 1 else "?"
        return ""

    def close(self) -> None:
        if not self.windows:
            self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.saved)


# ----------------------------------------------------------------------------------------------- start-up
def model_check(server: FlightServer, jpeg: bytes, state: dict, vocab: list, extra: Optional[dict] = None):
    """One picture to the model before take-off: (the model answered with a move word, what it said, round trip
    in ms). It warms the model up, and it catches a model that did not load properly on the server, which answers
    with nonsense that the server would count as hold after hold. The frame is logged by the server as a ground
    frame (flying and sticks false, preflight true, seq 0), which scripts 61 and 63 leave out."""
    alt, src = height_m(state)
    tel = {"seq": 0, "run_t": 0.0, "rel_alt": round(alt, 2) if alt is not None else 0.0, "alt_method": src,
           "yaw": state.get("yaw"), "flying": False, "sticks": False, "preflight": True, "platform": "tello",
           "envelope": "tello_indoor", "battery_pct": state.get("bat"), **(extra or {})}
    reply, rtt = server.act(jpeg, tel, timeout=60.0)
    raw = str(reply.get("raw_text", ""))
    return reply_kind(raw, vocab) != "none", raw, rtt


def envelope_problem(env: dict, max_ceiling_m: float, max_radius_m: float) -> str:
    """Why the server's envelope is not one to fly a Tello in a room with, or ""."""
    try:
        ceiling, floor = float(env["ceiling_m"]), float(env["floor_m"])
    except (KeyError, TypeError, ValueError):
        return "the server reports no floor and ceiling"
    if ceiling > max_ceiling_m:
        return (f"the server's ceiling is {ceiling:g} m, above this client's indoor limit of {max_ceiling_m:g} m. "
                f"Was the server started with configs/flight_tello_indoor.yaml? (--max-ceiling-m raises the limit)")
    if floor < 0.3:
        return f"the server's floor is {floor:g} m; a Tello needs 0.3 m or more under it"
    travel = float(env.get("max_horizontal_mps", 0) or 0)
    radius = env.get("geofence_radius_m")
    if travel > 0 and (radius is None or float(radius) > max_radius_m):
        return (f"the server allows travel with a fence of {radius} m; indoors it must have one of at most "
                f"{max_radius_m:g} m (--max-radius-m raises the limit)")
    for key in ("max_vertical_mps", "max_horizontal_mps"):
        if float(env.get(key, 0) or 0) > 0.5:
            return f"the server's {key} is {env[key]} m/s; that is too large a step for a room"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser(description="Laptop side of an indoor Tello flight (see docs/tello_indoor.md).")
    ap.add_argument("--server", default="http://localhost:8765", help="the flight server, through the SSH tunnel")
    ap.add_argument("--tello-ip", default="192.168.10.1")
    ap.add_argument("--aspect", default="16:9", choices=["16:9", "native"],
                    help="16:9 keeps the middle of the Tello's 4:3 picture, the shape the Mini 3 app sends")
    ap.add_argument("--width", type=int, default=640, help="picture width sent to the server, as the phone app")
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality, as the phone app")
    ap.add_argument("--settle-s", type=float, default=0.4, help="pause after a move before the next picture")
    ap.add_argument("--keep-every", type=int, default=30,
                    help="keep the picture sent at the first step of a run and every this many steps after (0: none)")
    ap.add_argument("--max-ceiling-m", type=float, default=3.5, help="refuse a server whose ceiling is above this")
    ap.add_argument("--max-radius-m", type=float, default=5.0, help="refuse a server whose fence is wider than this")
    ap.add_argument("--token", default=os.environ.get("FLIGHT_TOKEN", ""), help="if the server was started with one")
    ap.add_argument("--flights", type=Path, default=ROOT / "flights", help="where the laptop-side log goes")
    args = ap.parse_args()

    # 1. the flight server
    server = FlightServer(args.server, args.token)
    try:
        health = server.health()
    except Exception as e:
        sys.exit(f"Flight server not reachable at {args.server}: {e}\n"
                 f"Is the server running, and is the tunnel window open?  curl.exe -s {args.server}/health")
    env = health["envelope"]
    problem = envelope_problem(env, args.max_ceiling_m, args.max_radius_m)
    if problem:
        sys.exit(f"Not flying with this server: {problem}.")
    steps = step_sizes(env)
    print(f"Server ok: policy {health.get('model')}, session {health.get('session')}, "
          f"{health.get('n_tasks')} timed task(s).")
    if any(c in str(health.get("session")) for c in "/\\ "):
        print("NOTE: the session name has a slash or a space in it, so its files sit in nested folders. "
              "Next time name it like 1213_office_tello01.")
    print(f"Room limits from the server: height {env['floor_m']} to {env['ceiling_m']} m, "
          f"travel within {env.get('geofence_radius_m', '-')} m of the take-off mark.")
    print(f"One move: {steps['vertical_cm']} cm up or down, {steps['horizontal_cm']} cm over the floor, "
          f"{steps['turn_deg']} degrees of turn.")
    reach = float(env["ceiling_m"]) + steps["vertical_cm"] / 100.0
    print(f"The drone can reach {reach:.1f} m. The real ceiling must be at least {reach + 0.5:.1f} m. "
          f"If it is not, stop now and lower ceiling_m in the config.")

    # 2. the drone
    tello, link = connect_tello(args.tello_ip)
    speed = steps["horizontal_cm"] or steps["vertical_cm"] or 20
    link.command(f"speed {max(10, min(100, speed))}", timeout=3)
    reply, _took = link.command("streamon", timeout=5)
    if reply != "ok":
        sys.exit(f"The Tello would not start its video ({reply}). Update its firmware with the Tello phone app.")
    video = Video(tello.get_udp_video_address()).start()
    print("Waiting for the camera ...")
    t0 = time.time()
    while video.latest()[1] < 5 and time.time() - t0 < 15:
        time.sleep(0.1)
    if video.latest()[1] < 5:
        sys.exit(f"No video from the Tello ({video.error or 'nothing arrived'}). Windows Firewall may be blocking "
                 f"Python on a public network (UDP port 11111): allow python.exe on public networks, then start again.")
    frame = video.latest()[0]
    _jpeg, w, h = encode_frame(frame, args.aspect, args.width, args.quality)
    versions = {}
    for name in ("djitellopy", "av", "pillow", "numpy", "requests"):
        try:
            from importlib.metadata import version
            versions[name] = version(name)
        except Exception:
            versions[name] = "?"
    print(f"Camera ok: {frame.shape[1]} x {frame.shape[0]} from the drone, {w} x {h} to the server ({args.aspect}).")

    # 3. the model, on one picture from the drone, before anything flies
    vocab = [str(a) for a in (health.get("action_vocab") or [])]
    if vocab and str(health.get("model")) not in ("dry-run",):
        try:
            ok, raw, rtt = model_check(server, _jpeg, link.state(), vocab,
                                       {"frame_w": w, "frame_h": h, "frame_crop": args.aspect})
            shown = raw.strip().encode("ascii", "backslashreplace").decode("ascii")[:60]
            if ok:
                print(f"Model ok: it answered {shown!r} to a picture from the drone ({rtt:.0f} ms).")
            else:
                print(f"\a*** MODEL NOT OK: it answered {shown!r} to a picture from the drone. That is not a move.\n"
                      f"*** The server counts such answers as hold, so the drone would only hover. The model on the\n"
                      f"*** server is not working properly. Fix the server, then start this client again.")
        except Exception as e:
            print(f"Model check failed: {e}")

    cockpit = Cockpit(link, video, server, health, args.flights / str(health.get("session") or "tello"),
                      aspect=args.aspect, width=args.width, quality=args.quality, settle_s=args.settle_s,
                      keep_every=args.keep_every,
                      extra={"versions": versions, "tello_ip": args.tello_ip,
                             "frame_from_drone": [int(frame.shape[1]), int(frame.shape[0])], "frame_sent": [w, h],
                             "python": sys.version.split()[0], "command": " ".join(sys.argv)})
    print(f"Laptop log: {cockpit.log_path}")
    print(cockpit.status_line())
    print(HELP)

    keys = Keys()
    try:
        while not cockpit.quit:
            ch = keys.get()
            if ch == "\x03":                           # Ctrl+C arriving as a key (Windows)
                raise KeyboardInterrupt
            if ch:
                cockpit.key(ch)
            else:
                time.sleep(0.03)
    except KeyboardInterrupt:
        if link.flying:
            print("\nCtrl+C while flying: landing.")
            link.land_now()
            time.sleep(4)
    finally:
        keys.close()
        video.stop()
        try:
            link.command("streamoff", timeout=3)
        except Exception:
            pass
    print(f"Done. Laptop log: {cockpit.log_path}")


if __name__ == "__main__":
    main()
