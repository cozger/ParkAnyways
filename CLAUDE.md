# Parking enforcement detection — project notes

## Environment

**Use the `CVAT` conda environment for all Python work in this project.**
This includes scripts, tests, and ad-hoc commands. The env lives at
`C:\Users\optilab\miniconda3\envs\CVAT` and has CUDA-enabled PyTorch
that uses the workstation's RTX 5080.

Invoke commands with the full Python path so this works regardless of
which env is currently activated in the parent shell:

```
C:/Users/optilab/miniconda3/envs/CVAT/python.exe scripts/<script>.py
```

Or activate first if running an interactive sequence:

```
conda activate CVAT
python scripts/<script>.py
```

The base env (`miniconda3` root) has CPU-only torch and should not be
used for this project; if a script imports torch from base it will not
see the GPU.

## What the env contains

Python 3.11 plus the project's full `requirements.txt` (opencv-python,
ultralytics, imagehash, Pillow, torch + torchvision with CUDA 12.8,
fastapi/uvicorn for the web UI, scientific stack, pytest). New deps
added during development should be installed into CVAT, not base.

## Conventions

- **Originals are sacred.** Never move or delete files under
  `data/review/crops/` or `data/recordings/`. Sidecar JSONs in those
  dirs may be augmented (new fields cached) but never destructively
  rewritten.
- **Output directories under `data/review/`** are scratch. The queue
  builder and ranker write to `queue_<color>/`, `queue_blue_inclusive/`,
  `queue_ref/`, etc. — these can be deleted and regenerated.
- **Sidecar feature cache**: `whiteness_score`, `blueness_score`, and
  `phash_hex` are computed lazily and persisted into the per-crop JSON.
  Bump `FEATURE_VERSION` in `scripts/build_review_queue.py` when pHash
  semantics change so old hashes are recomputed.

## Incidents log (`data/incidents/incidents.csv`)

The canonical record of real-world parking-enforcement events that this
system has investigated. Each row is one ticket / boot / tow / disputed
event the user encountered, with summarised evidence and pointers to the
relevant `data/review/` outputs.

Schema (in order):

| Column | Description |
| --- | --- |
| `incident_id` | Stable identifier `<YYYY-MM-DD>_<HHMM>` (the printed ticket time) |
| `date` | ISO date of the event |
| `ticket_time` | `HH:MM` printed on the citation (or best estimate) |
| `discovered_at` | When the user noticed it (e.g. `~19:00 same day`) |
| `issuing_authority` | What the citation says (e.g. `UCSD Parking Services`) — record verbatim |
| `vehicle_in_camera_view` | `yes` / `no` / `partial` — was the user's car directly visible to the camera |
| `top_suspect_track` | Path-relative to project root, e.g. `tracks_<date>_<HHMM>-<HHMM>/tracks/track_<id>` |
| `suspect_description` | Free-form physical description |
| `associated_vehicle_description` | Free-form, includes YOLO conf + bbox if known |
| `evidence_paths` | Semicolon-separated relative paths (review dirs, plots, find_person outputs) |
| `confidence` | One of `visual_confirmed` / `strong_circumstantial` / `moderate` / `weak` / `inconclusive` |
| `status` | `open` / `closed_resolved` / `closed_inconclusive` |
| `notes` | Free-form, multi-line OK (CSV-quote it) — timeline, caveats, follow-ups |

Conventions:
- New rows append; never edit/delete historical rows except to update the
  same incident's `issuing_authority`, `confidence`, `status`, or to add
  to its `notes`.
- CSV is UTF-8, double-quoted fields where commas/newlines occur.
- Multi-line `notes` are fine — pandas/csv reader handles them.

## Recorder host (`bullpen`)

- SSH alias `bullpen` → `137.110.155.118`, user `can`. Key:
  `~/.ssh/id_bullpen`. Workstation IP + Tailscale IP are whitelisted in
  bullpen's `/etc/fail2ban/jail.local` to survive brief LAN drops.
- **Data root on bullpen is `/home/can/parking/data/`, NOT `/opt/parking/data/`.**
  The original DEPLOY.md described an `/opt/parking` system-user install;
  the live deployment runs as user `can` from a home-directory checkout.
- Recorder runs as `User=can` with extra v4l2 args
  `--brightness 10 --gain 50 --backlight-compensation 2` (camera+lighting
  tuning). Service unit and pull workflow documented in DEPLOY.md §13.
