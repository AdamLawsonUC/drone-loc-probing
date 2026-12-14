# Indoor flights with a Ryze Tello

13 Dec 2026. A second, smaller dataset beside the DJI Mini 3 flights: the same model, the same prompt and the
same kind of timed script, on a different drone, indoors. Nothing on the Mini 3 side changes. The Tello is for
days when the weather stops the Mini 3, and for trying the steered flight indoors before it is flown outdoors.

Files: `configs/flight_tello_indoor.yaml` (the room limits and the script), `scripts/81_tello_client.py` (the
laptop program that replaces the phone app), `scripts/tello_check.py` (a 30 second check flight, section 2),
`tests/smoke_tello.py` (the software test).

Status: one real flight, 13 Dec 2026 (section 8). The drone, the camera, the link and the server connection
worked. The model on the server did not: it answered nonsense, so the drone only hovered. No move has been flown
by the model yet.

## 1. How it fits together

```
Tello  <-- its own Wi-Fi -->  laptop: 81_tello_client.py  <-- SSH tunnel over a second connection -->  flight server (GPU)
```

- The flight server is the one the Mini 3 uses, started with the Tello config. It records the same files.
- There is no phone and no controller. The laptop takes off, lands, sends the pictures and carries out the
  moves. Any key takes the drone away from the model.
- A standard Tello cannot join another network, so the laptop's Wi-Fi is taken by the drone. The tunnel to the
  server needs a second connection: a network cable, or the phone plugged in by USB with tethering on.

## 2. Once, on the laptop

```
cd C:\Dev\drone-loc-probing
pip install djitellopy==2.5.0
```

The first time the client runs, Windows asks whether Python may use the network. Allow it for public networks
too: Windows treats the Tello's Wi-Fi as a public network and otherwise blocks the drone's state and video
(UDP ports 8890 and 11111). If the laptop is managed and you cannot allow it, the client says which of the two
is missing.

Tello firmware: if the client says the drone would not start its video, update the firmware with the Tello
phone app, once.

A check flight, to see that the laptop and the drone talk to each other. No server and no tunnel: only the
laptop's Wi-Fi on `TELLO-xxxxxx`. The drone takes off, climbs 1 m, turns a full circle in four quarter turns and
lands, in about 30 seconds. Ctrl+C lands it early, and it lands by itself if a step fails.

```
python scripts\tello_check.py
python scripts\tello_check.py 50      # a 50 cm climb, under a low ceiling
```

It prints the battery, and the height and heading after each step. The top of the climb is the height it hovers
at after take-off plus the climb, so have about 2.7 m of ceiling for the full metre. It shows that the Wi-Fi
link, the library, the drone's state messages and its moves work, that the height reading follows the climb, and
which way the heading counts (it should go up by 90 with each quarter turn to the right). It does not test the
camera or the server; the client checks the camera on the ground each time it starts.

## 3. The room

Set the three numbers marked ROOM in `configs/flight_tello_indoor.yaml` before the first flight.

| Number | Now | Rule |
| --- | --- | --- |
| `ceiling_m` | 2.2 | the lowest thing above the drone (lights, ducts), minus 0.7 m or more |
| `floor_m` | 0.5 | leave it |
| `geofence_radius_m` | 1.5 | half the shortest side of the clear floor, minus 0.5 m |

As written the config needs a ceiling of 2.9 m or more and 4 m by 4 m of clear floor. If you lower
`ceiling_m` below 2.2, lower the 2 metre task with it (its instruction and its target) and call the script
`5-tello2`.

- Clear floor means nothing under the drone: the height comes from a range sensor that measures to whatever is
  below, so over a table the drone reads low and the model can climb further than the config says.
- A bright room and a floor with some pattern. The Tello holds position and measures its moves with a camera
  that looks down; on a dark or plain shiny floor it drifts and refuses moves.
- Mark the take-off spot in the middle of the clear floor with tape, with an arrow for the nose. Put the drone
  on the mark, nose along the arrow, BEFORE switching it on, every flight. Heading is counted from where the
  nose pointed at switch-on, so this is what makes heading mean the same thing in every session.
- The fence is the laptop's own sum of the moves, from the take-off mark. It is an estimate. You are the limit:
  any key stops the model, and the drone has propeller guards.

## 4. Before each flight

1. Laptop on its second connection (cable or phone USB). Rent the machine and set it up as for a Mini 3 flight
   (`docs/cloud_deploy.md`): the same card type and the same torch as the Mini 3 data flights (RTX 4090, torch
   2.5.1+cu121), so the two datasets can be compared. The config must be on the machine: `git pull` there after
   you have pushed it.
2. On the machine, inside tmux:

```
bash cloud/run_server.sh --model qwen2.5-vl-7b --config configs/flight_tello_indoor.yaml --save-frames --save-activations --session <date>_<room>_tello01
```

3. Laptop, window 1 (the tunnel; it prints nothing and stays open). No `-g` this time: only the laptop uses it.

```
ssh -o ServerAliveInterval=15 -N -L 8765:127.0.0.1:8765 -p <port> root@<address>
```

4. Drone on the mark, nose along the arrow, switch it on. Join the laptop's Wi-Fi to `TELLO-xxxxxx`. The tunnel
   stays up on the other connection.
5. Laptop, window 2:

```
cd C:\Dev\drone-loc-probing
python scripts\81_tello_client.py
```

It prints the server's session, the room limits it was given, the size of one move, the height the drone can
reach, and the battery. Read the reach line against your ceiling. If the tunnel dropped when the Wi-Fi changed,
it says the server is not reachable: see section 7.

Then it sends the model one picture from the drone, on the ground, and prints `Model ok` with the move the model
answered, or `*** MODEL NOT OK` with what it said. Do not take off on MODEL NOT OK: the server counts an answer
that is not a move as a hold, so the drone would only hover (section 7). The check also warms the model up.

Session names: `<date>_<room>_tello<nn>`, for example `1213_office_tello01`. One name per server start. No
slashes and no spaces: `13/12/2026_office_tello01` becomes three nested folders.

## 5. The flight

Keys, no Enter needed. Click on the window first.

| Key | What it does |
| --- | --- |
| `t` | take off |
| `g` | go: the model flies the timed script from the top |
| SPACE, or any key | while the model flies: stop it. The drone finishes the move it is in (20 cm) and hovers |
| `w` `s` `a` `d` | nudge forward, back, left, right, one move each |
| `r` `f` | nudge up, down |
| `z` `x` | turn left, right |
| `0` | the drone is over the take-off mark again: set the position estimate back to zero |
| `l` | land |
| `E` (capital) | EMERGENCY: motors off at once. The drone drops |
| `i` | print battery, height, heading and the position estimate |
| `q` | quit, on the ground |

1. `t`. The drone lifts off and hovers.
2. `g`. One line per move: number, height, heading, what the model chose (and what was allowed, if different),
   the command sent to the drone and its answer. When the model's reply is not simply a move word the line ends
   with `said: '...'`, and after five replies in a row with no move word in them a NOTE says so. One pass of the
   script is 5 minutes 35 seconds and then it repeats.
3. If it gets stuck or drifts: any key, nudge it back over the mark, `0`, then `g`. The script begins again from
   the top and the server logs it as a new run of the same session.
4. The run ends by itself at 20% battery; the drone hovers and you land it with `l`. The battery level is on
   every line. How many passes one battery gives is not known yet: note it on the first flight.
5. `l`, then `q`. Stop the server with Ctrl+C.

The model is the pilot whenever the drone is in the air and nothing is wrong, as with the Mini 3. Odd but safe
behaviour (sitting at the fence, climbing to the ceiling limit, ignoring the task) is a result: leave it running
and write it down.

## 6. After the flight

On the machine (the same three lines as for a Mini 3 flight, with their own manifest):

```
bash cloud/run.sh scripts/61_sessions_to_manifest.py --sessions <session> --site <room> --out data/manifest_tello.csv --append
bash cloud/run.sh scripts/63_score_commands.py --sessions <session>
bash cloud/pack_sessions.sh
```

Script 61 prints the height and heading ranges the flight covered and says the pitch probe will be skipped (no
camera pitch). Script 63 prints, per task, how often the model chose the right move. Copy the archive to the
laptop as usual.

On the laptop, in `C:\Dev\drone-loc-probing\flights\<session>\`, the client has written `tello_client_<time>.csv`
and `.json`. Add `notes.yaml` beside them:

```
session: 1213_lab_tello01
date: 2026-12-13
local_time_start: "15:40"
drone: "Ryze Tello (standard)"
room: lab
ceiling_height_m: 3.0          # the real one, measured
clear_floor_m: "4 x 5"
floor_surface: "grey carpet tiles"
lighting: "ceiling lights on, blinds open"
take_off_mark: "tape cross in the middle of the clear floor, nose towards the window"
pilot: Adam Lawson
network: "phone USB tether for the tunnel"
battery_start_pct: 96
battery_end_pct: 22
run_ended_by: "battery rule"   # or: a key, three failures, height left the band
takeovers: 0                   # how many times you took over, and why
passes: "one full pass"
what_the_model_did: ""
height_on_floor_after_landing_m: 0.0
anything_odd: ""
```

## 7. If something goes wrong

| What you see | What to do |
| --- | --- |
| "Flight server not reachable" after joining the Tello Wi-Fi | Windows is sending the tunnel down the Tello's Wi-Fi. Check the cable or USB tether is still connected, close and reopen the tunnel window, start the client again |
| "The Tello did not answer" | the laptop's Wi-Fi is not on `TELLO-xxxxxx`, or the drone is off |
| "sends no state" or "No video" | Windows Firewall: allow Python on public networks (section 2) |
| a move answers `error ...` on most lines | the drone cannot see the floor well enough: more light, or a floor with more pattern |
| the drone lands by itself | low battery. (A Tello left switched on without flying can also overheat and switch itself off: let it cool) |
| `*** MODEL NOT OK` at start-up, or lines ending `said: '...'` with words that are not moves, or the model only ever holds | the model on the server is not working, not the drone. Seen 13 Dec: every answer was `cooper cooper cooper ...`. A healthy model answers one move word. Look at what the server printed while loading the model (a warning that weights were not initialised means the model and the library versions do not match), and at the library versions in the server's `flights/<session>/session.json`. On a rented machine `cloud/setup.sh` installs the exact versions the working flights used |
| a NOTE that the heading counts anticlockwise | the fence has corrected itself; tell Claude before the heading labels of that session are used |

## 8. What has been tested and what has not

Tested in software (`python tests/smoke_tello.py`, about a minute, 13 Dec 2026): the real client and the real
djitellopy library against a simulated Tello, through the real flight server class behind a real HTTP server.
It checks the script and the step sizes, the picture's shape and colours, that nothing moves before take-off,
that the drone is sent exactly what the server answered, that the ceiling and the fence hold with a model that
only climbs or only flies forward and whichever way the heading counts, takeover by any key, landing, the
emergency key, a lost answer (the move is not repeated), the keep-alive, a server that goes away, and that
scripts 61 and 63 read the session. The video reader was also run against a real H.264 stream over UDP, and the
whole program was run from the keyboard against a simulated Tello on real UDP ports at the real pace.

First real flight, 13 Dec 2026, 19:03, session `13/12/2026_office_tello01` (an office; 42 steps in 41 s, then
the client stopped). What it showed:

- Worked on a real Tello, on Windows: the connection, the drone's state, the video (960 x 720, pictures a few tens
  of milliseconds old when sent), take-off, the height from the range sensor (0.66 to 0.79 m in the hover), the link to the
  server (about 230 ms a frame), the timer handing over from the first task to the second, 42 seconds of holds
  without the drone timing out, and Ctrl+C landing it.
- The model answered ` cooper cooper cooper cooper cooper cooper` to 36 of 42 frames and other nonsense to the
  rest. The server counted each as a hold. This is a fault of the model on that server, not of the drone or the
  picture. Which machine it was and why is not known yet.
- The client then stopped: it could not write one of those answers to the laptop log, because Windows' default
  text encoding cannot hold every character. The drone kept hovering. Fixed the same evening (the log is utf-8
  and can no longer stop a run), with the model check before take-off and the `said:` text added so that a
  broken model is seen on the ground.
- The Tello's own height figure (`h`) read 0.3 to 0.4 m while the range sensor read 0.7 to 0.8 m: the range
  sensor is the one to use, as the client does.
- Battery 92% to 87% in 41 s of hovering, about 7% a minute: roughly ten minutes from full to the 20% rule, if
  it keeps falling at that rate.

Still NOT tested on a real Tello: any move sent by the model or by a nudge key (how long one takes, how well
the drone holds position in between), the fence, which way the heading counts, and the second network
connection over a long flight.

## 9. What a Tello session holds, and what it does not

| | Mini 3 | Tello |
| --- | --- | --- |
| Height label | barometer, above the take-off point, 0.1 m steps | range sensor, above whatever is under the drone, 1 cm steps (`altitude_method` = `tof`) |
| Heading label | compass | gyro, from the nose direction at switch-on |
| Camera pitch | gimbal, level to straight down | none: the camera is fixed |
| Position | GPS | none usable as a label; the laptop's estimate is in the telemetry (`est_north_m`, `est_east_m`) |
| One move | a speed held for a second | a fixed step: 20 cm or 20 degrees |
| Pace | one move a second | one move every one to two seconds |
| Picture | 640 x 360 | the middle 16:9 of the Tello's 960 x 720, as 640 x 360, so the model gets the same 16 x 9 image tokens. `--aspect native` sends the whole 4:3 picture |
| Height band | 2 to 20 m asked for, no limits | 0.5 to 2.2 m, a hard limit |

Tello sessions go in their own manifest, `data/manifest_tello.csv`. They are compared with the Mini 3 sessions,
not pooled with them.

## 10. What to keep, for the paper

| What | Where |
| --- | --- |
| Per-frame log, tasks, config as flown, git hash, machine | the server's `flights/<session>/` (`commands.csv`, `prompts.csv`, `session.json`) |
| Frames and activations | the server's `flights/<session>/frames/`, `activations/` (in the archive) |
| The laptop's log of every move, its answer and its duration, and every key you pressed | laptop `flights/<session>/tello_client_<time>.csv` |
| The client's settings: picture shape, step sizes, library versions | laptop `flights/<session>/tello_client_<time>.json` |
| The picture the model got at the first step of each run and every 30th after it | laptop `flights/<session>/tello_client_<time>_run<k>_<seq>.jpg` |
| Pilot notes | laptop `flights/<session>/notes.yaml` |
| Command scores | `results/<run>-command_scores/` |

## 11. Next, once there are flights

1. Height and heading probes on the Tello sessions (scripts 22 and 30 with `--split within_scene`, as for the
   indoor Mini 3 sessions in `docs/hardware_bringup.md`).
2. The steered flight. It needs a height probe trained on Tello data, and the server's steering hook lined up
   with the probe's readout position, which is still an open item on the checklist.
