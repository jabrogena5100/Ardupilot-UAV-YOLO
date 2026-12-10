# Demo commands (live flights and replays)

Run from `~/src/Ardupilot-UAV-YOLO`. Never run a live flight while an experiment queue is running (ports clash), and never put
another server on port 8765 (the camera service uses it). A live flight boots in about 2 minutes, then flies 10 min (V3.1) or
15 min (V3). Ctrl+C stops everything. From Windows use the VM's address (e.g. http://192.168.12.156:8080/live.html) and add
`--host 0.0.0.0`.

## Live flights (`demo_live.py`)

| Command | What flies |
|---|---|
| `python3 demo_live.py --v31 --scenario 4018 --host 0.0.0.0` | **Recommended.** V3.1, Model A, centre fire, both drones share it (recorded A flights here: balance 0.85-0.97) |
| `python3 demo_live.py --v31 --scenario 4001 --host 0.0.0.0` | V3.1, Model A, another map where both drones share the fire |
| `python3 demo_live.py --v31 --model B --scenario 4018 --host 0.0.0.0` | V3.1, Model B (real-trained): watch for false alarms |
| `python3 demo_live.py --v31 --model C --scenario 4018 --host 0.0.0.0` | V3.1, Model C100 (synthetic + real) |
| `python3 demo_live.py --v31 --model patrol --scenario 4018 --host 0.0.0.0` | V3.1, patrol (no detector) for comparison |
| `python3 demo_live.py --v31 --scenario 3001 --host 0.0.0.0` | V3.1 on practice map 3001 (the approval flight's map; no recorded averages) |
| `python3 demo_live.py --v3 --scenario 4023 --host 0.0.0.0` | V3 (old TRACK, random start, 15 min) |
| `python3 demo_live.py --model A --scenario 2001 --host 0.0.0.0` | V2 two-drone flight (10 min) |

Options: `--model A|B|C|patrol` (C10 and R10 are not offered live), `--scenario` (V3/V3.1 test maps 4001 4002 4003 4009 4015 4018
4020 4023; V3.1 practice maps 3001-3004), `--port` (default 8080), `--no-browser`, `--dry-run` (checks, starts nothing).
Page: `http://localhost:8080/live.html`.

## Replays (recorded flights, no simulator)

| Command | What it does |
|---|---|
| Double-click a file in `~/transfer/replays/` (copied to Windows) | Opens a replay; no server needed |
| `python3 dashboard/replay_v3_build.py --run local_data/level3_v31/final/results/v31-A0-4018 --outdir ~/transfer/replays` | Builds a replay of any V3 or V3.1 flight (change the run folder) |
| `cd ~/transfer/replays && python3 -m http.server 8090 --bind 0.0.0.0` | Serves the replay files at http://192.168.12.156:8090/ (not port 8765) |
| `python3 dashboard/replay_server.py` | V1 replay dashboard on port 8081 |
| open `docs/demo/v2_replay.html` | V2 replay (standalone file) |

Ready-made replays in `~/transfer/replays/`: `replay_v31-A0-4018.html` (both drones, 76% fire covered), `replay_v31-A0-4001.html`,
`replay_v31-B2s0-4018.html` (Model B), `replay_v31-A0-3001.html` (approval flight), `replay_v3-A0-4009.html`,
`replay_v3-C100s0-4002.html` (V3). Copy to Windows: `scp -r joshua@192.168.12.156:~/transfer/replays .`
Run names: `v31-<arm>-<map>` with arms patrol2, A0-A2, B2s0-B2s2, C100s0-C100s2, C10s0-C10s2, R10s0-R10s1.
