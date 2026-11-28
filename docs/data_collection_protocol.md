# Data collection protocol: the model flies, the pilot gives the tasks

Version 3, 28 Nov 2026. For the DJI Mini 3 with the "Probe flight" screen and the flight server on wolfgang.
Version 2 (19 Nov) had the server hand the model a timed list of tasks. Version 1 had the pilot flying while the
model watched; that is now only a fallback (section 10).

What changed in version 3:

- The pilot gives the model its tasks during the flight, with buttons in the app (one per prompt in the config's
  bank) or by typing. The timed schedule is gone from the outdoor config.
- Height band 15 to 45 m (was 15 to 90 m). Fence 40 m (was 60 m).
- The run ends by itself at 30% battery.
- The drone's own height limit is set by hand in DJI Fly before the outing.

Principle: the model is in control whenever the drone is in the air and nothing is wrong. Qwen sees the camera
picture and a task, and chooses every move: travel, turn, climb, descend, camera tilt. The pilot takes off, hands
over, gives the tasks, watches, takes over if needed, and lands. Every frame is stored with the image, the model's
activations, the move it chose, the task it had and where that task came from, and the drone's own height, heading,
camera pitch and GPS position. Every task given is also listed, in order, in `flights/<session>/prompts.csv`.

Status: the server side and the analysis scripts are tested in software (`python tests/smoke_prompts.py`). The app
changes are type-checked only: the task buttons, the 30% battery rule and the new presets have not run on a phone.
Section 3 is the bench test that has to pass before a flight with them counts.

## 1. How the pilot stays in charge

| To do this | Do this |
| --- | --- |
| Take over at once | Move either stick on the controller. The run ends and the sticks are yours |
| Stop and hover | Stop button in the app |
| Land now | EMERGENCY LAND in the app |

Limits the app enforces whatever the model says (outdoor config, open ground):

- height between 15 and 45 m above the take-off point; the run ends if the drone gets 5 m outside that
- travel at most 2 m/s, and never further out once it is 40 m from where Start was pressed; the run ends at 50 m
- no travel at all without a GPS position
- a lost link means hover; three failed requests end the run
- at 30% battery the run ends: the drone hovers, the sticks are yours, the phone sounds an alarm and the screen
  says to land. A run does not start at or below 30%

One limit sits outside the app and the server, on the drone itself: Max Altitude in DJI Fly (section 2). It is the
one that still holds if the app and the server both fail.

The model does not take off and does not land.

Until the battery rule has ended a real flight once, treat it as untested: watch the battery yourself and take
over at 30% if the app has not.

## 2. Before leaving (once per outing)

- [ ] Network path tested where you will stand (uni Wi-Fi, or hotspot with the laptop on VPN)
- [ ] Laptop set not to sleep; phone, laptop and three drone batteries charged
- [ ] The app on the phone is built from the current `android/MSDKRemote`
- [ ] DJI Fly, Safety settings: Max Altitude set to 50 m (5 m above the ceiling; at a site flown with `--floor-m`,
      the raised ceiling plus 5 m). Optional: Max Distance 100 m; it is measured from the take-off point, so take
      off near the middle of the area. Then close DJI Fly. "Test connection" in the app prints the drone's own
      height limit, if the SDK lets it read it, so you can see that the setting took. Put both back afterwards if
      the drone is used for other flying
- [ ] On wolfgang: `cd ~/drone-ego/drone-loc-probing && git pull && df -h . && docker ps`
      (stop any old server with `docker stop drone-loc-server`; a 10 minute flight stores about 0.5 GB)
- [ ] Session names written down (section 5)

Setting up at the site: two PowerShell windows on the laptop.

```
ssh -N -g -L 8765:localhost:8765 adaml@wolfgang.ise.canberra.edu.au      # window 1: the tunnel, leave it open
ssh adaml@wolfgang.ise.canberra.edu.au                                     # window 2: where you run the server
```

In window 2: `cd ~/drone-ego/drone-loc-probing`, then `tmux new -s flight` so the server survives a dropped
connection (`tmux attach -t flight` gets it back). Then `ipconfig` on the laptop and put
`http://<Wi-Fi IPv4 address>:8765` in the app. DJI Fly closed. Drone on flat ground at the take-off point, GPS
locked (10 or more satellites). Take off from the ground: logged height is height above that point.

Wind: the drone weighs 249 g. If it is being pushed around at 20 m, do not hand over.

## 3. Bench test of the task buttons (once, before the first flight with them)

Drone on the table, switched on, propellers off. Nothing is sent to the aircraft in this test.

```
docker/run_server.sh --model qwen2.5-vl-7b --config configs/flight_explore.yaml --save-frames --session <date>_bench_tasks01
```

The server prints the bank when it starts: 12 lines, each with the button's words, its hidden target and the
exact sentence the model gets.

App: Outdoor (open ground) preset, "Model flies" OFF.

| Step | Pass |
| --- | --- |
| Test connection | the report lists 12 tasks, shows the battery level, and prints the drone's own height limit (or says it cannot read it) |
| Start | the setup fields make way for 12 buttons, three to a row, and a box for typing. The line above them says no task yet |
| Wait for five lines | each line shows `[hold]`: the model is told to hold until you press something |
| Press Height 30 m | the button turns blue, the line above says "Task 1: Height 30 m", the next lines show `[alt_mid]` |
| Hold a button down | the log prints the exact sentence the model gets for it |
| Press each other button once | the lines follow: `[cam_down]`, `[turn_left]` and so on |
| Type "fly towards the trees", Send | the next lines show `[free]` |
| Stop | the buttons go, the setup fields come back |

Then in window 2, after `Ctrl+C`:

```
cat flights/<date>_bench_tasks01/prompts.csv
```

Pass: one row per task you gave, in order, with its text. Bank rows have a target; the typed row has none.

If the app refuses to start with "Envelope mismatch", the app on the phone is older than the server config:
rebuild it.

## 4. First outing with version 3: tests, in this order

App preset: Outdoor (open ground). `Ctrl+C` stops the server between sessions. Tests 1 and 2 were done on 21 Nov
and need repeating only at a new place or on a new network.

| # | Server command (after `docker/run_server.sh`) | Model flies | What to do | Pass |
| --- | --- | --- | --- | --- |
| 1 | `--policy pattern --config configs/flight_explore.yaml --save-frames --session <check name>` | off | Test connection, Start, 10 lines, Stop | lines appear; note the round trip |
| 2 | same server, new Start | off | drone on the ground, motors off, 10 minutes, Stop | about 600 lines: the noise-floor log |
| 3 | `--policy pattern --config configs/flight_fence_test.yaml --save-frames --session <fence name>` | on | Take off, climb to 20 m, point at open ground, Start | it flies forward in steps and stops about 10 m out with `at_fence` or `app_fence` in the lines |
| 4 | `--policy pattern --config configs/flight_explore.yaml --save-frames --session <axes name>` | on | Take off, climb to 20 m, Start, one full cycle (about 80 s) | forward, back, slide left, slide right, turn left, turn right, climb, descend, tilt down, tilt up, each followed by a hold; it ends near where it began |
| 5 | model flight, section 6 | on | | section 7 |

In sessions 3 and 4, test the stick takeover once each.

## 5. Session names

One name per server start, never reused: `<date>_<site>_<kind><nn>`, for example `1128_oval_model01`.
Kinds: `check`, `fence`, `axes`, `bench`, `model`. Sites so far: `oval`, `field`, `campus`, `carpark`. A site is a
place that looks different from the others; two ovals side by side are one site.

## 6. The model flight (the data)

```
docker/run_server.sh --model qwen2.5-vl-7b --config configs/flight_explore.yaml --save-frames --save-activations --session <model name>
```

1. App: Outdoor (open ground), "Model flies" OFF, press Start and wait for lines. Stop. (This warms the model up;
   the first reply takes two seconds.)
2. Take off. Climb to about 20 m by hand, over the middle of the area you want it to stay in. The fence is a
   40 m circle around this point, so stand where you can see all of it.
3. Tick "Model flies", Start, confirm. The model is told to hold until you press a button.
4. Fly the standard pass below, about five minutes. A task stays in force until the next press.
5. With the battery that is left, give whatever tasks widen the coverage: heights it has not held, headings it
   has not faced, parts of the circle it has not been over.
6. Take over with a stick before 30% if you can, press Land, and after it is on the ground wait 10 seconds. (The
   height it reports on the ground is the barometer drift for the flight.) If the app ends the run at 30%, land.

### The standard pass

The same at every site, so that flights can be compared. Times are a guide; press the next one early if the model
has clearly finished or clearly given up.

| # | Button | About |
| --- | --- | --- |
| 1 | Height 30 m | 40 s |
| 2 | Look around | 30 s |
| 3 | Camera down | 15 s |
| 4 | Height 40 m | 40 s |
| 5 | Camera 45 | 15 s |
| 6 | Forward | 20 s |
| 7 | Explore | 40 s |
| 8 | Camera level | 15 s |
| 9 | Height 20 m | 40 s |
| 10 | Look around | 30 s |
| 11 | Camera down | 15 s |
| 12 | Hold | 10 s |

### Rules for giving tasks

- Use the buttons unless you need something they cannot say. Only button tasks are scored.
- A typed task is recorded with its text and time, and never scored. Use it to try an idea, not for data you
  will count.
- Never type the drone's state. "You are too high", "you are at 30 m", "the camera is pointing down": each hands
  the model part of what the probes are trying to find in the picture. Say where to end up, not where it is.
- One picture at a time: the model has no memory. "Fly towards the trees" can work; "do a lap and come back"
  cannot.
- If it sits at the fence: Turn left or Turn right until the camera faces the middle, then Forward.
- Hold a button down to read the exact sentence the model gets.

Take over early only if something is wrong. Odd but safe behaviour, such as sitting at the fence, circling, or
ignoring the task, is a result: leave it running, give the next task, and write it down.

If the run ends by itself (link lost, fence margin, height margin): the drone hovers and you have control. Fly
back to the middle, press Start again. The server keeps numbering; the tasks start again from none.

## 7. Check before leaving the site (window 2, after `Ctrl+C`)

```
ls flights/<model name>/frames | wc -l
ls flights/<model name>/activations | wc -l
cat flights/<model name>/prompts.csv
docker/run.sh scripts/61_sessions_to_manifest.py --sessions <model name> --site <site> --out data/check.csv
docker/run.sh scripts/63_score_commands.py --sessions <model name>
```

Good looks like: the two counts equal; `prompts.csv` lists what you pressed; in the line script 61 prints,
`model flying` and `gps` near 100% and most frames under `buttons`. Script 63 prints, per task, how often the
model chose the right move and whether it ended on target: that is the pilot-quality table for the flight.
The height, pitch and heading ranges show how much of the pose range the flight covered. If a range is narrow
there is still battery to fix it: that is what step 5 of the flight is for.

## 8. Height band at each site

| Site | Server | App preset | Band | DJI Fly Max Altitude |
| --- | --- | --- | --- | --- |
| Open ground: ovals, fields | no extra option | Outdoor, open ground | 15 to 45 m | 50 m |
| Buildings or trees inside the fence | `--floor-m <tallest thing + 10>` | Outdoor, obstacles | floor to floor + 30 m | floor + 35 m |

The floor matters as much as the ceiling: the Mini 3 does not see obstacles to its sides, and the model travels at
2 m/s without knowing what is beside it. Measure or look up the tallest thing inside the 40 m circle (and a little
beyond it), add 10 m, round up to the next 5 m. The highest floor the server accepts is 35 m. A site with anything
taller than 25 m inside the fence is not flown by the model.

With a raised floor the three height buttons move with it: floor 25 m gives Height 30, 40 and 50 m. Take off, climb
by hand to a little above the floor, then Start.

## 9. The collection plan

Per site: two visits at different times of day, at least three hours apart, one model flight each.

| Site | Type for the paper | Floor | Visit 1 | Visit 2 |
| --- | --- | --- | --- | --- |
| oval | repetitive, hard to localise | 15 m | | |
| campus (buildings) | distinctive built-up | to measure | | |
| carpark | repetitive built-up | to measure | | |
| field (different surroundings from the oval) | natural or repetitive | 15 m | | |

The experiment needs eight to ten sites in the end, with at least one natural, one beside water and one on a
slope. The campus gives three or four.

After each outing, once per model session:

```
docker/run.sh scripts/61_sessions_to_manifest.py --sessions <model name> --site <site> --out data/manifest_real.csv --append
```

## 10. Fallback: observe flight

If the model cannot produce usable coverage at a site, the same session can be flown by hand with "Model flies"
OFF: the model still sees every frame, chooses a move and has its activations stored, but nothing it chooses
reaches the drone. The task buttons work the same way. The manifest marks those frames as
`model_in_control = False`, so they are never mixed up with frames where the model was flying.

## 11. Notes to write down for every session

```
session: 1128_oval_model01
date: 2026-11-28
local_time_start: "09:40"
site: oval
take_off_point: "centre circle of the oval, on the grass"
floor_m: 15           # 15 on open ground, or what you gave --floor-m
dji_max_altitude_m: 50
weather: "clear"
wind: "light, from the west"
pilot: Adam Lawson
network: "uni Wi-Fi"
round_trip_ms: 180
battery_start_pct: 96
battery_end_pct: 31
run_ended_by: "stick takeover"   # or: battery rule, Stop, fence margin, link
takeovers: 0          # how many times you took over, and why
standard_pass: "complete"        # or which steps were skipped or cut short, and why
tasks_after_the_pass: "turn left then forward to get off the fence; height 40 twice more"
what_the_model_did: "held 30 m at about 24 m, turned for look around, drifted north to the fence during explore"
height_on_ground_after_landing_m: 0.3
anything_odd: ""
```

Save it as `flights/<session>/notes.yaml` on wolfgang. The tasks themselves do not need writing down: they are in
`prompts.csv`.

## 12. What to keep from each session, for the paper

| What | Where | Used for |
| --- | --- | --- |
| Every frame's row: telemetry, task, model's reply, move | `flights/<session>/commands.csv` | manifest, command scores |
| Every task given, in order, with text, source and hidden target | `flights/<session>/prompts.csv` | the record that the tasks were the same bank at every site |
| Config as flown, including the bank's wording and targets, and the git hash | `flights/<session>/session.json` | reproducibility; script 63 reads the targets from here |
| Frames and activations | `flights/<session>/frames/`, `activations/` (not in git; copy to uni storage) | probes |
| Pilot notes | `flights/<session>/notes.yaml` | dataset section |
| Phone-side log | phone `Android/data/com.msdkremote/files/probe_flights/` | applied speeds, battery, round trip |
| Command scores for the session | `results/<run>-command_scores/` | pilot-quality table; joined to probe readings by script 64 |

## Limits to know about

- The model is never told its height, heading or camera angle. It gets the picture and the task.
- The picture comes before the task in the model's input. The image-token readout therefore cannot see the task;
  the last-token readout can. See `docs/analysis_command_success.md` for what that means for the probes.
- One move a second, at fixed speeds. It is coarse control by design.
- The model has no memory of earlier frames.
- Images are stored at 640 pixels wide and the model sees them at 448.
- Height is relative to the take-off point. On a slope that is not height above ground.
- Heading is the compass heading. Do a compass calibration if the drone asks for one.
- The altitude results will hold for the band flown, 15 to 45 m on open ground, and the paper says so.
