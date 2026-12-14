# Cloud option: the flight server on a rented GPU

11 Dec 2026. For when wolfgang is not available. The same flight server runs on a rented machine with one 24 GB
GPU, without Docker. The app, the laptop tunnel, the configs and the session folders are the same as with wolfgang.

A hosted model API (OpenRouter and the like) is not an option for the data: it returns the model's words and
nothing else, so there are no activations to save.

```
Mini 3 --video--> RC-N1 + phone ("Probe flight" screen)
                      |  http://<laptop Wi-Fi address>:8765
                      v
                  laptop: ssh tunnel (-L 8765)
                      |  encrypted
                      v
                  rented machine: cloud/run_server.sh, listening on 127.0.0.1:8765 only
```

## What is in `cloud/`

| File | What it does | What it produces |
| --- | --- | --- |
| `cloud/setup.sh` | once per rented machine: builds wolfgang's Python environment, downloads the model, loads it | `results/<run_id>-check_env/` (`check_env.json`, `env.lock`): the record of the machine |
| `cloud/run_server.sh` | starts the flight server; same arguments as `docker/run_server.sh` | `flights/<session>/` as on wolfgang, plus a `machine` block in `session.json` |
| `cloud/run.sh` | runs any other repo script in that environment | whatever the script produces |
| `cloud/pack_sessions.sh` | packs the sessions and `results/` into one file to copy off | `/workspace/dlp-cloud-<time>.tgz` and its SHA-256 |
| `cloud/requirements.txt` | the package versions wolfgang's Docker image had for every flight so far | |
| `scripts/24_machine_match.py` | replays recorded frames and compares the activations with the stored ones | `results/<run_id>-machine_match/` (`machine_match.csv`, `machine_match.json`) |

## What to rent

Vast.ai is assumed below; any provider that gives a root SSH login on Ubuntu works the same way.

| Setting | Choose |
| --- | --- |
| GPU | first choice: one RTX 4090 or RTX 3090 (24 GB); an A5000, A6000, RTX 6000 Ada, L4, A10, A40 or L40S also works. These run wolfgang's own torch. An RTX 5090 or another Blackwell card works too, but under a newer torch: read "RTX 50 series cards" below before flying data on one |
| Disk | 60 GB with a plain template, 80 GB with a large framework template (PyTorch NGC and the like), because the template takes part of the disk. Set it with the disk slider on the search page, or in the template's settings, BEFORE pressing Rent: it cannot be changed afterwards, and the default is far too small. Check that the instance card reads `0.0/60.0 GB` or more |
| Image | a plain Ubuntu or NVIDIA CUDA template starts fastest. Any Ubuntu image with SSH works: the setup builds its own environment and the scripts ignore the image's own PyTorch and CUDA libraries |
| Launch mode | "Interactive shell server, SSH", with the direct connection option ticked. Without it the instance only gets a proxy line (`sshN.vast.ai`), which runs through Vast's own server and adds delay to every frame |
| Where | as close as you can get: Australia or New Zealand, then Asia, then the US west coast. Distance is delay on every frame |
| Price | on 1 Dec 2026 a 24 GB RTX 4090 on Vast.ai was roughly US$0.24 to $0.53 an hour |

## RTX 50 series cards (added 12 Dec 2026)

wolfgang's torch (2.5.1+cu121) has no code for the RTX 50 series or the Blackwell workstation cards (RTX 5090,
RTX PRO 6000 Blackwell). On 12 Dec the Australian machines Adam found on Vast.ai were an RTX PRO 6000 Blackwell,
an RTX 5090 and one RTX 4090 that was gone within minutes. So `cloud/setup.sh` now picks the torch by the card:

| Card | torch | Same as wolfgang |
| --- | --- | --- |
| RTX 3090, RTX 4090, A5000, A6000 and the other older cards | 2.5.1+cu121 | yes |
| RTX 5090 and other Blackwell cards | 2.7.1+cu128, the nearest later release that runs on them | no |

Every other package is the same on both. `setup.sh` says which torch it chose in its first step, and each
session's `session.json` records it.

What this means for the data:

- Fly all the data flights under one torch and, if you can, on one GPU model. Desk tests can be on anything.
- Sessions made under different torch versions or on different GPU models are compared with Test 4 before they
  share a probe. If they are too far apart, the older sessions' stored frames are replayed on the machine the
  new flights use, so that every activation comes from one setup.
- To have one environment on every card, old or new, set the newer torch by hand on the older ones:
  `DLP_TORCH=cu128 bash cloud/setup.sh`. It runs on the RTX 3090 and 4090 as well. That is the choice to make if
  the flights will be on whichever Australian card is free on the day.

## Deploy (once per rented machine, about 15 minutes)

Before renting: the `cloud/` folder has to be on GitHub, because the machine clones the repo from there. Commit
and push first.

1. **A key on the laptop** (once). PowerShell, one line at a time:
   ```
   ssh-keygen -t ed25519
   type $env:USERPROFILE\.ssh\id_ed25519.pub
   ```
   Press Enter at each question of the first command. If it says the file already exists, answer `n`: you have a
   key. Copy the one line the second command prints into your Vast account's SSH keys page, before renting.
2. **Rent** the machine with the settings above and wait until its card says Running (a first start can take
   from a few minutes to an hour with a large template; `ssh` answers "Connection refused" until then). Its key
   button then shows the SSH lines. Use the Direct one, which looks like `ssh -p 20544 root@142.214.185.187`. The
   two things to note are the port (`20544`) and the address (`142.214.185.187`). They are written `<port>` and
   `<address>` below. Leave off the `-L 8080:localhost:8080` that Vast adds to the line.
3. **Log in** from the laptop (window 1):
   ```
   ssh -p <port> root@<address>
   ```
   Vast puts you inside tmux, so what you start keeps running if this window closes. On another provider type
   `tmux new -A -s flight` first.
4. **Set up**, on the rented machine, one line at a time:
   ```
   apt-get update && apt-get install -y git curl python3-pip tmux
   mkdir -p /workspace && cd /workspace
   git clone https://github.com/AdamLawsonUC/drone-loc-probing.git
   cd drone-loc-probing
   bash cloud/setup.sh
   ```
   It prints four steps and ends with `== Setup finished`. The model download (about 17 GB) is most of the time.
   Its first step prints the card and the torch it will install.
   If it stops, it says why in one line starting `SETUP STOPPED`. It is safe to run again.

What step 4 leaves behind: `/workspace/dlp-venv` (the environment), `/workspace/hf` (the model),
`results/<run_id>-check_env/`.

## Test (about 20 minutes; all of it at a desk, none of it flying)

Do tests 1 to 3 again from the place you will fly, on the network you will use there. A network that blocks the
tunnel is the most likely thing to go wrong, and it is better found before the drone is in the air.

**Test 1. The path, no model.** On the rented machine:
```
bash cloud/run_server.sh --dry-run
```
Laptop, window 2 (the tunnel; it prints nothing and stays open):
```
ssh -o ServerAliveInterval=15 -N -g -L 8765:127.0.0.1:8765 -p <port> root@<address>
```
Laptop, window 3:
```
curl.exe -s http://localhost:8765/health
```
Pass: a line of JSON containing `"status":"ok"`.

For a flight, run the tunnel in a loop instead, so that it comes back by itself when the connection drops
(PowerShell, one line; `Ctrl+C` twice stops it). The two `ServerAlive` settings make it notice a dead connection
within about 10 seconds:
```
while ($true) { ssh -o ServerAliveInterval=5 -o ServerAliveCountMax=2 -o ExitOnForwardFailure=yes -N -g -L 8765:127.0.0.1:8765 -p <port> root@<address>; Start-Sleep -Seconds 1 }
```
The app (build v4.2 or later) keeps the run going through ten failed requests in a row, with the drone hovering,
which is enough for the tunnel to come back. Not yet tried in a flight.

**Test 2. The phone reaches it.** App address `http://<laptop Wi-Fi IPv4>:8765` (`ipconfig` on the laptop shows the
IPv4 address), Test connection. Pass: `OK. Policy dry-run`, and a round trip time. Write the round trip down.

**Test 3. The model, on the bench.** Rented machine: `Ctrl+C`, then
```
bash cloud/run_server.sh --model qwen2.5-vl-7b --config configs/flight_low_schedule.yaml --save-frames --save-activations --session <date>_bench_cloud01
```
Wait for the line `envelope 2 to 20 m` (the model takes a minute or two to load). Then, with the drone switched on
and sitting on the table:
- app preset **Outdoor, low**, Test connection. Pass: `Connected. The server gives the tasks itself, on a timer
  (12 in its script).`
- "Model flies" **OFF**, Start, leave it 60 seconds, Stop. Pass: one line a second like
  `#12 [alt_mid] alt 0.0 m  climb  rtt 640 ms`, and `>> timer task: ...` lines when the task changes.
- The `rtt` numbers should be under 1000 ms on nearly every line, because the model is asked for one move a
  second. If they are not, rent a closer machine. Write down the typical value.

**Test 4. Does this GPU give the same activations as wolfgang?** Stop the server first (`Ctrl+C`): two copies of
the model do not fit on the card. Laptop, window 3:
```
scp -P <port> C:\Dev\machine_ref_1206.tgz root@<address>:/workspace/
```
(`machine_ref_1206.tgz` is 32 frames of `1206_oval_model01` with the activations wolfgang recorded for them, 13 MB,
cut from the backup archive.) Rented machine:
```
mkdir -p /workspace/ref && tar -xzf /workspace/machine_ref_1206.tgz -C /workspace/ref
bash cloud/run.sh scripts/24_machine_match.py --ref /workspace/ref/flights/1206_oval_model01 --model qwen2.5-vl-7b
```
It prints one line per readout and ends with `within the limit ... YES` or `NO`, and writes
`results/<run_id>-machine_match/`. Two different GPU models never agree to the last digit, so the test is how
large the difference is next to the differences between frames (the `ratio`; the script's header explains it).
`NO` does not mean the machine is unusable. It means the old and new sessions should not go into one probe as
they are; the fix is to replay the old sessions' stored frames on the new machine, so every activation comes from
one GPU. Send the `machine_match.json` either way.

**Test 5. Getting the data off.** Rented machine:
```
bash cloud/pack_sessions.sh
```
It prints the file name, its SHA-256 and the two laptop commands (`scp`, then `Get-FileHash`). Pass: the hash on
the laptop equals the one printed on the machine (capital letters or small does not matter).

## A flight day

1. Rent, log in, set up (15 minutes), or restart a machine you kept stopped (below).
2. Rented machine: `bash cloud/run_server.sh --model qwen2.5-vl-7b --config configs/flight_low_schedule.yaml --save-frames --save-activations --session <date>_<site>_low01`
3. Laptop: the tunnel line from Test 1. Phone: Test connection.
4. Fly (`docs/data_collection_protocol.md`, section 13).
5. Rented machine: `Ctrl+C`, then `bash cloud/pack_sessions.sh`. Laptop: `scp`, `Get-FileHash`, compare.
6. Only after the hashes match: destroy the machine.

## What is different from wolfgang

| | wolfgang | rented machine |
| --- | --- | --- |
| Start the server | `docker/run_server.sh ...` | `bash cloud/run_server.sh ...` (same arguments) |
| Run another script | `docker/run.sh scripts/...` | `bash cloud/run.sh scripts/...` |
| Tunnel | `ssh ... adaml@wolfgang.ise.canberra.edu.au` | `ssh ... -p <port> root@<address>` |
| The model | already on disk | downloaded on every new machine, about 10 minutes |
| Flight data | stays on the server | **gone when the machine is destroyed**: copy it off the same day |
| Who can reach the server | anyone on the university network | nobody: it listens on the machine's own loopback address, and the tunnel is the only way in |
| GPU | A100 | whatever was rented; recorded in `session.json` |
| Cost | none | by the hour while it exists, a little even when stopped |

Keeping a machine between flight days: stopping it (not destroying it) keeps the disk, so the environment, the
model and the data survive, for a small storage charge. The catch is that someone else may be renting that GPU
when you want it back. So copy the data off before stopping as well.

If the university Wi-Fi blocks the tunnel: put the laptop on the phone's hotspot instead. The phone then reaches
the laptop at the laptop's address on the hotspot (`ipconfig` again), and Windows may ask once whether to allow
`ssh` through its firewall on the new network: allow it.

## What has and has not been tested (11 Dec 2026)

Tested, in software, on a machine without a GPU:
- `cloud/setup.sh` in its dry-run mode (`DLP_NO_GPU=1`): it builds the environment, and every pinned version
  installs and matches wolfgang's
- the server started by `cloud/run_server.sh` in that environment, answering `/health` and `/act` on 127.0.0.1
  and refusing a connection on the machine's other address
- `cloud/pack_sessions.sh`; `cloud/run.sh`
- the smoke tests (`tests/smoke_low.py`, `smoke_prompts.py`, `smoke_phase1.py`, `smoke_machine_match.py`) inside
  that environment
- `scripts/24_machine_match.py` reading the real `machine_ref_1206.tgz`, with a stand-in for the model
- the choice of torch in `cloud/setup.sh` (12 Dec), with stand-ins for the GPU query and the installer: the
  RTX 5090 and RTX PRO 6000 Blackwell get 2.7.1+cu128, the RTX 4090, A5000 and RTX 5000 Ada get 2.5.1+cu121, and
  `DLP_TORCH=cu128` forces the newer one. The pinned packages resolve together with either torch

Not tested, because it needs a GPU, the PyTorch download site or Hugging Face, none of which could be reached
from where this was written:
- the torch install, the model download and the model load in `cloud/setup.sh` (steps 2 to 4 on a real machine),
  for either torch. The script checks the torch version and the GPU itself and stops with a reason if either
  is wrong. The flight server has never been run under torch 2.7.1
- how close a rented GPU's activations are to the A100's (Test 4 answers that)
- the delay from the flying site to a rented machine (Tests 2 and 3 answer that)
- Vast.ai itself: the steps above follow its documentation, not a run

## For the paper

Keep, from every rented machine: `results/<run_id>-check_env/`, `results/<run_id>-machine_match/`, and the
sessions' `session.json` (its `machine` block names the GPU, the driver, the library versions and the model
snapshot). `cloud/pack_sessions.sh` packs all three.
