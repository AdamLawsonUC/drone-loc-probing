# Android side: link the DJI MSDK app to the flight server

These files add one screen, "Probe flight (server link)", to the MSDKRemote app in
[AdamLawsonUC/DroneAI](https://github.com/AdamLawsonUC/DroneAI) (or a fork of it, such as SentinelSAR).
The screen sends a camera frame and telemetry to `scripts/80_flight_server.py` once a second and applies the
vertical velocity that comes back. It reuses the app's existing `FrameSnapshotter` and the same DJI SDK calls as
the Gemini screen, and adds no new dependencies or resources.

| File | What it is |
| --- | --- |
| `probe/FlightServerClient.java` | HTTP client for `/health` and `/act`, plus the clock-offset estimate |
| `probe/ProbeFlightRunner.java` | the 1 Hz loop, the envelope checks, the 10 Hz virtual-stick thread, the phone-side CSV log |
| `probe/ProbeFlightActivity.java` | the screen (layout built in code) |
| `msdkremote_probe.patch` | everything above plus the three small edits to existing files, as one patch |

## Install (Windows, PowerShell, in the app repo root)

```
git checkout -b probe-flight
git apply --check C:\path\to\drone-loc-probing\android\msdkremote_probe.patch
git apply C:\path\to\drone-loc-probing\android\msdkremote_probe.patch
```

Then build and run from Android Studio as usual. The patch was made against DroneAI commit `f45baf8`.

If the patch does not apply (a fork that has moved on), do it by hand:

1. Copy the three files in `probe/` to `MSDKRemote/app/src/main/java/com/msdkremote/probe/`.
2. `AndroidManifest.xml`: add `android:usesCleartextTraffic="true"` and
   `tools:replace="android:usesCleartextTraffic"` to `<application>` (the server speaks plain HTTP, and the DJI
   SDK's own manifest sets the attribute to false, so the merge fails without the replace), and declare the activity:
   `<activity android:name=".probe.ProbeFlightActivity" android:exported="false" android:screenOrientation="portrait" />`
3. `MainActivity.java`: add
   `public void StartProbeFlightActivity(View view) { startActivity(new Intent(this, com.msdkremote.probe.ProbeFlightActivity.class)); }`
4. `activity_main.xml`: add a button with `android:onClick="StartProbeFlightActivity"`.

## What the screen does and does not do

- The run itself never takes off or lands (the screen has separate Take off and Land buttons for the pilot). You
  take off and fly into the envelope by hand, then press Start. Since 19 Nov 2026 the model may travel, turn, climb,
  descend and tilt the camera, as far as the server's config allows. Stop zeroes the command and hands control back
  to the remote controller; so does moving a stick.
- "Model flies" is off by default. Off is a bench test or an observe flight: the loop runs, the server logs,
  nothing reaches the aircraft.
- Presets: Indoor (0.5 to 2.5 m), Outdoor low (2 to 20 m, fence up to 10 m, moves of at most 0.5 m/s up or down
  and 1 m/s over the ground; added 11 Dec 2026), Outdoor on open ground (15 to 45 m, fence up to 40 m) and Outdoor
  at a site with obstacles (15 to 65 m, for a server started with `--floor-m`). The server's envelope must sit
  inside the chosen preset or the run refuses to start; the server's tighter numbers are then the ones used.
- Fixed-script servers (11 Dec 2026): when `/health` says `pilot_prompts: false` the screen shows no task buttons
  and no typed-task box. The task line shows the task the server's timer has given the model, from the `task_id`
  in each reply. The server ignores any task an older build of the app might send.
- Tasks (28 Nov 2026): while a run is on, the setup fields make way for one button per prompt in the server's bank
  (`prompts` in the config, sent in `/health`) and a box for typed tasks. A press gives the model that task until
  the next press; the task's id, number and time go out with every frame. Holding a button shows its wording.
- Battery: the run ends at 15% (30% until 19 Dec 2026), or higher if the server's `envelope.min_battery_pct` asks
  for more. The drone hovers, control is back with the pilot, the phone sounds a 3-second alarm tone. A run does
  not start at or below the limit.
- The drone's own low-battery warning (19 Dec 2026, build "v4.3 battery 15"): from that level down the remote
  controller beeps without stopping, whatever this app does. "Test connection" prints the level. If the server
  config gives `envelope.aircraft_battery_warning_pct`, the app sets the drone's level to it when they differ (DJI
  accepts 15 to 50, so the beep cannot be moved below 15% or turned off) and reads it back. The setting stays on
  the drone, also under DJI Fly. Without that config line the app only reads it. Not yet tried on a real Mini 3.
- "Test connection" also prints the drone's own height limit (Max Altitude in DJI Fly), read by key name at run
  time. It only reads it. If the SDK has no such key, the line says so.
- A command is held for two loop periods and then decays to hover, so a dropped link means hover.
- The run ends by itself if the aircraft leaves the envelope by more than the margin, the link to the aircraft
  drops, the aircraft lands, or three requests fail in a row.
- Every round trip is logged on the phone in `Android/data/com.msdkremote/files/probe_flights/probe_<session>_<time>.csv`
  (Android Studio: Device Explorer). The server keeps its own log in `flights/<session>/`.

Status: type-checked against stub versions of the Android and DJI APIs and exercised against the real server
with the same request format; first Android Studio build on 14 Nov 2026 found the manifest merge conflict fixed above. See
`docs/hardware_bringup.md` for the test order. The 28 Nov changes (task buttons, battery rule, presets, height-limit
line) are type-checked the same way; the task buttons were first seen working on a phone on 8 Dec 2026. The
11 Dec changes (the Outdoor low preset, the screen for fixed-script servers, build label "v4 low + timer") are
type-checked only and have not been built or run on a phone.
