# Session 2026-05-10 — UCSD parking-enforcement investigation summary

End-to-end work on the 2026-05-08 16:40 ticket plus follow-on infrastructure
for a deeper corpus scan and live-alarm system. Captured here for fast
ramp-up in future sessions.

## 1. The 2026-05-08 16:40 ticket — fully investigated

- **First incident with the user's vehicle directly in camera FOV.** Pulled
  all 5/8 recordings (44 segments, 26 GB) from `bullpen`.
- **Citation event timeline (16:40:11 → 16:43:00, ~3 minutes total)**: officer
  arrived at user's blue crossover SUV (likely 2024+ Nissan Rogue) on foot
  from a parked LPR scanner car; placed citation; returned to scanner car
  driver's door.
- **Officer ID**: bald or short-haired, light skin, beard/stubble, lime-yellow
  ANSI Class 2 high-vis vest with reflective stripes — main-campus UCSD
  Parking & Transportation Services uniform per PPM 545-2. Distinct from
  both prior MD-namespace officers (brpizanoMD on 5/5, j1VenturaMD on 5/7),
  confirmed by re-ID max sim 0.533 and 0.662 respectively (both below the
  0.85+ same-person band).
- **Scanner car**: white SUV with multi-camera roof rack (Genetec AutoVu /
  Vigilant Solutions config). Per CPRA fleet inventory (item 4 below), this
  is most likely the second 2022 Hyundai Kona EV in the fleet.
- **Incidents log row** appended to `data/incidents/incidents.csv` as
  `2026-05-08_1640`. Three fields still TBD pending the paper citation:
  `discovered_at`, `issuing_authority`, `officer_badge_id`.
- **Evidence artifacts**:
  - `data/review/ticket_2026-05-08_quicklook/` — sample frames + officer crops
  - `data/review/tracks_2026-05-08_1530-1730/` — full DeepSORT tracker output
    (track_0764 = canonical officer track, 35 crops)
  - `data/review/xref_2026-05-08_vs_brpizanoMD/` and `_vs_j1VenturaMD/` —
    re-ID negative controls

## 2. Morning → afternoon hypothesis — disproved on available data

Tested whether morning enforcement visits predict afternoon returns.

- **5/7**: confirmed morning enforcement (j1Ventura at 07:53 + 09:23). Ran
  ticket_review on full 5/7 afternoon (12:00-19:00, 3,996 person crops); ran
  find_person against j1Ventura ref. Max sim 0.7963 at 16:46:15. **Visual
  verification: top hits are civilians** (woman loading trunk for 43 sec,
  man in green t-shirt). No j1Ventura return detected.
- **5/8**: confirmed afternoon citation event at 16:40. Ran ticket_review on
  full 5/8 morning (08:00-15:30, 7,221 person crops); ran find_person
  against 5/8 16:40 officer ref (track_0764) and against j1Ventura. Max sim
  0.7571 and 0.8040 respectively — both below same-person threshold; top
  hits visually disconfirmed.
- **Conclusion**: morning visits do not predict afternoon returns in this
  dataset. The alarm should be **real-time detection**, not prediction —
  the 5/8 citation took ~3 min and a Pushover alert on scanner-car arrival
  (16:20) would have given ~20 min of lead time.

## 3. Cross-day morning enforcement screen

`scripts/morning_screen.py` extracted 1 frame per 30 min from 06:00-13:00
on each of 17 morning-coverage dates (226 4K frames). YOLO + per-bbox
HSV vest/dark/navy classification + LPR-rack pattern detection.

- 5/7 morning showed the strongest signal (21 dark-classified person
  detections, 1 vest, 3 team-pairs) — consistent with the known j1Ventura
  passes.
- 5/8 morning showed 9 dark + 2 team-pairs but visual verification revealed
  these are mostly civilians in dark clothing.
- **Key learning**: single-frame color classification is far too noisy.
  Civilians in denim jackets trigger the "plain dark" T2-MD signature
  exactly like real hospital-side officers. The discriminator is
  **behaviour** (dwell + multi-car interaction), not single-frame
  appearance.
- 1080p dates (4/15-5/5) need re-sampling at original resolution; the
  current scan misses small persons at the downscaled 1280px thumbnail.

## 4. CPRA-obtained fleet inventory (game-changer for vehicle detection)

User filed CPRA R011465-042726 to UC San Diego. Received 2026-05-08 from
Paula Johnson, Office of Information Governance and Policy.

- 25 vehicles in UCSD Transportation Services parking-enforcement fleet
- **5 ALPR-equipped types** (8 vehicles total):
  - 2018 Toyota Prius (1)
  - **2022 Hyundai Kona EV (2)** — only crossover SUV in the ALPR set;
    the 5/8 scanner car is one of these
  - 2023 Toyota Corolla (1)
  - 2023 Coaster Cycles Venture (3) — 3-wheeled enforcement trikes
- **17 non-ALPR vehicles**: Tacoma (5), Frontier (3), Ranger (2), F-250 (2,
  one a sweeper), Smart eCAR fortwo (3), Polaris GEM e4 (2), GEM eLXD (3)
- **Scope caveat**: covers Transportation Services only. The 5/5 brpizanoMD
  and 5/7 j1VenturaMD officers wear the hospital-side T2-MD namespace,
  which belongs to UCSD Medical Center Security — a separate fleet that
  needs its own CPRA.
- **Hospital-side CPRA draft** at `data/reference/cpra_health_side_draft.md`.
  Research agent confirmed same UCSD GovQA portal, no separate filing
  channel; HIPAA carve-out applies only to patient PHI not operational
  fleet records. Ready for user to file when convenient.

## 5. Deep scan infrastructure (built this session)

Built and tested:

- `scripts/morning_screen.py` — cross-date enforcement-signal screener
- `scripts/fleet_scan.py` — DINOv2 ranking of vehicle-crop corpus against
  per-model reference banks; uses cached embeddings for sub-second runs
- `scripts/audit_fleet_refs.py` — 1-NN intra-set purity check for reference
  banks; flags only true outliers (engine bay photo, warehouse scene), not
  valid cross-angle photos
- `scripts/precompute_corpus_embeddings.py` — DataLoader-based embedding
  precompute (12 CPU workers + batch 512, saturates GPU; currently running)
- `src/parking/lpr_detector.py` — rule-based LPR-rack detector (skeleton;
  CNN training is the upgrade path)

## 6. Reference image banks (154 clean images across 11 vehicle types)

Gathered via two parallel research agents from Wikimedia Commons +
manufacturer sites + journalism. Stored under
`data/reference/fleet_refs/`.

| Model | Count | Notes |
|---|---|---|
| Kona EV | 15 | Mix of pre/post-facelift; includes the canonical UCSD reference (IMG_1614.JPG, fleet #22600035, blue) and Dutch Inspectorate liveried fleet vehicles |
| Prius | 14 | 4th-gen XW50, both pre-facelift and post-facelift |
| Corolla | 15 | E210 sedan only (hatchback/estate filtered) |
| Venture trike | 14 | Manufacturer + ebikes-international reviews |
| Tacoma | 32 | Split across gen2 (2005-2015), gen3 (2016-2023), gen4 (2024+) subdirs |
| F-250 | 14 | Super Duty 4th gen 2017-2022 |
| Frontier | 7 | D40 gen 2005-2019 |
| GEM e4 | 13 | Polaris GEM neighborhood vehicles |
| GEM eLXD | 12 | Long-bed utility variant |
| Smart fortwo | 8 | Mostly C453, some W451 |
| Ranger | 10 | Third-gen NA pickup 2001-2011 |

Audit pass removed 4 confirmed contaminations: engine-bay photo (Kona),
warehouse scene (Venture), bird's-eye view (GEM e4), multi-vehicle parking
lot scene (Smart). The 1-NN metric (`mean_1NN ≥ 0.6-0.9` for clean sets)
reliably distinguishes valid different-angle photos from real mismatches.

## 7. Memory entries created/updated this session

- `reference_enforcement_fleet.md` (new) — CPRA fleet inventory + scope caveat
- `project_enforcement_signatures.md` (updated) — main-campus high-vis +
  LPR scanner SUV vs hospital-side plain dark + handheld PDA
- `project_recorder_schedule.md` (new) — weekend-off recorder + current
  camera settings (`--brightness -20 --gain 20 --bc 1`) that disagree with
  DEPLOY.md §4
- `project_kona_search.md` (updated) — CPRA confirms 2 Konas in fleet
- `project_early_alarm_design.md` (new) — tiered architecture (LPR-car
  detector → vest+dwell → schedule learning) and hypothesis test results

## 8. What's queued for next steps

1. **Embedding precompute** finishes — DataLoader-pipelined run currently
   in progress, ETA ~5-10 min on the RTX 5080.
2. **Run `fleet_scan.py`** against all 11 vehicle-model reference banks
   using the cached embeddings. Per-model `ranked.csv` + summary CSV.
3. **Review fleet_scan results** — manually inspect top-N matches per
   model to validate and identify any reference-set issues that the audit
   missed.
4. **Temporal-vicinity officer correlation** (Task #14) — for each
   high-confidence vehicle match, look for person detections in the
   ±5-minute window from existing ticket_review/track_persons outputs.
   For dates without person data, run ticket_review.py.
5. **(Optional, when ready)** file the hospital-side CPRA from the draft.
6. **(Optional, when ready)** train a small CNN classifier for LPR
   scanner-car detection (replace the brittle rule-based detector in
   `src/parking/lpr_detector.py`).

## 9. Open items / TBD

- 5/8 incident row in `incidents.csv` still has 3 placeholder fields
  pending the paper citation: `discovered_at`, `issuing_authority`,
  `officer_badge_id`.
- Confirm user vehicle make/model — visual ID suggests 2024+ Nissan Rogue
  but user has not confirmed.
- Bump recorder fps to 5+ (recommended in both the 5/5 and 5/8 incidents,
  not yet done) — would significantly improve DeepSORT identity stability.
