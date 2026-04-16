# White-color filter for enforcement-vehicle annotation pool

**Date:** 2026-04-15
**Status:** Approved design, ready for implementation plan
**Scope:** Stage-2 (enforcement vehicle classifier) training data preparation

## Problem

Annotating every motion-detected vehicle crop for the stage-2 enforcement
classifier is slow because UCSD parking enforcement vehicles are a small
fraction of all vehicles seen. Enforcement vehicles are predominantly white
trucks/SUVs, so a color signal can concentrate annotator attention on likely
positives — but a naive hard filter would (a) miss tinted or shadowed positives
and (b) bias the negative set, producing a classifier that only learned to
discriminate between white vehicles.

## Goal

Make annotation of enforcement-positive examples faster *without* shrinking or
biasing the candidate pool in ways that hurt classifier accuracy. Respect the
project's "liberal detection" principle: filtering is an annotation-workflow
concern, not a detection concern.

## Solution — dual-pool filter with continuous whiteness scoring

Split crop triage into two stages:

1. **Unconditional scoring at preprocess time.** Every crop that survives the
   existing motion → YOLO → blur → dedup pipeline also gets a continuous
   `whiteness_score ∈ [0, 1]` written to its JSON sidecar. No filtering,
   relocation, or pool assignment happens in preprocess.
2. **Idempotent pool split as a separate tool.** A new `parking.sort_crops`
   module reads the sidecars and moves each crop into one of three
   subdirectories based on a tunable threshold and a reproducible random
   sample of non-white crops retained as hard negatives.

This separation means tuning the whiteness threshold costs zero video
re-decoding — just a rerun of `sort_crops`.

## Architecture

```
video → motion → YOLO → crop → blur → dedup → save to crops/ + sidecar with whiteness_score
                                                          ↓
                                                 (separate, re-runnable)
                                                 parking.sort_crops
                                                          ↓
           ┌──────────────────────────┬─────────────────────────┬─────────────────────┐
           ↓                          ↓                         ↓                     ↓
 crops/likely-enforcement/    crops/other/             crops/_rejected/              (sidecars
 (annotate first)             (sampled negatives)      (audit, not trained)           stay next
                                                                                      to jpgs)
```

### Pool semantics

- **`likely-enforcement/`** — whiteness score ≥ threshold. All such crops are
  retained. Annotated first by the human labeler.
- **`other/`** — whiteness score < threshold, retained with probability
  `non_white_sample_rate`. Provides hard negatives for classifier training.
- **`_rejected/`** — whiteness score < threshold, not sampled. Preserved on
  disk (not deleted) so misthresholding can be recovered from.

## Components

### 1. `src/parking/color.py` — whiteness scoring

Pure function. Computes the fraction of pixels in the center-trimmed crop that
are simultaneously low-saturation and high-value in HSV space.

```python
def compute_whiteness(
    crop: np.ndarray,
    sat_max: int = 40,
    val_min: int = 180,
    center_margin: float = 0.15,
) -> float:
    """Fraction of pixels in the center of the crop that are bright and
    desaturated (white-ish). Returns a score in [0, 1]."""
    h, w = crop.shape[:2]
    my, mx = int(h * center_margin), int(w * center_margin)
    center = crop[my:h-my, mx:w-mx]
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 1] <= sat_max) & (hsv[..., 2] >= val_min)
    return float(white.mean()) if white.size else 0.0
```

**Rationale:**
- HSV (not BGR) so warm-lit whites don't fail as "yellowish."
- Center trim (15% off each edge) removes the fringe of road/sky/adjacent
  vehicles that YOLO's padded bbox includes.
- Permissive value floor (180, not 220) so shadowed or dusty whites pass.
- Strict saturation ceiling (40) so colored vehicles with bright highlights
  don't register as white.

### 2. `src/parking/preprocess.py` — scoring integration

Minimal change inside `Preprocessor.process_video`. After the existing blur
and dedup checks pass, before writing the sidecar:

```python
from parking.color import compute_whiteness
...
meta["whiteness_score"] = compute_whiteness(
    crop,
    sat_max=self.config.whiteness_sat_max,
    val_min=self.config.whiteness_val_min,
    center_margin=self.config.whiteness_center_margin,
)
```

No pool assignment, no file relocation. Crops continue to land directly in
`data/review/crops/` as before.

### 3. `src/parking/sort_crops.py` — pool splitter

New CLI module. Walks `data/review/crops/` recursively, including any crops
currently inside `likely-enforcement/`, `other/`, or `_rejected/` subdirs, and
redistributes them based on current sidecar data and config.

**Pool assignment rules (per crop):**

```
if whiteness_score >= threshold_high:
    target = "likely-enforcement"
elif keep_as_negative(filename, non_white_sample_rate, seed_salt):
    target = "other"
else:
    target = "_rejected"
```

**Reproducible sampling:**

```python
import hashlib
def keep_as_negative(filename: str, rate: float, salt: str) -> bool:
    h = hashlib.sha1(f"{salt}:{filename}".encode()).digest()
    val = int.from_bytes(h[:4], "big") / 2**32
    return val < rate
```

The filename-derived RNG means identical args produce identical pool
assignments on every run. Changing `seed_salt` reshuffles the non-white
negative sample without touching preprocess output.

**File movements:**
- Use `pathlib.Path.replace` (atomic rename on Windows, same-volume).
- Move both `.jpg` and `.json` sidecar together.
- Update `pool` field in sidecar after a successful move.
- Skip crops already in the correct pool (no-op).

**Graceful upgrade:** crops from before this change have no `whiteness_score`
in their sidecar. On encountering such a crop, `sort_crops` re-reads the jpg,
computes the score, and writes it back before pool assignment.

**CLI:**

```
python -m parking.sort_crops [--input data/review/crops/]
                             [--threshold 0.15]
                             [--sample-rate 0.3]
                             [--seed-salt parking]
                             [--dry-run]
```

Dry-run prints pool counts without touching files. Used for threshold
calibration against the actual crop distribution.

### 4. `src/parking/config.py` — new fields

| Field | Default | Purpose |
|---|---|---|
| `whiteness_sat_max` | `40` | HSV saturation ceiling for "white-ish" pixels |
| `whiteness_val_min` | `180` | HSV value floor for "white-ish" pixels |
| `whiteness_center_margin` | `0.15` | Fractional trim off each edge before scoring |
| `whiteness_threshold_high` | `0.15` | Score at/above which a crop is likely-enforcement |
| `non_white_sample_rate` | `0.3` | Fraction of non-white crops kept as hard negatives |
| `sort_crops_seed_salt` | `"parking"` | Salt for filename-derived RNG |

### 5. Sidecar schema additions (back-compatible)

```json
{
  "whiteness_score": 0.42,
  "pool": "likely-enforcement",
  ...existing keys unchanged
}
```

- `whiteness_score` — written by `preprocess.py`; recomputed on demand by
  `sort_crops.py` if missing.
- `pool` — written/updated by `sort_crops.py`; absent from fresh preprocess
  output.

## What is explicitly NOT changed

- **`data/review/frames/`** — annotated full frames stay chronological and
  untouched. Frames are reviewer context, not annotation units.
- **Preprocess filtering logic** — motion/blur/dedup gates are unchanged. No
  color-based dropping at preprocess time, matching liberal-detection
  feedback.
- **YOLO confidence or class filtering** — unchanged.
- **Crop naming scheme** — unchanged; `sort_crops` relocates files, doesn't
  rename them.

## Edge cases

| Case | Behavior |
|---|---|
| Crop with no sidecar | Log warning, leave in place. |
| Sidecar missing `whiteness_score` | Recompute from jpg, write back, continue. |
| Zero-area center region (tiny crop) | Score = 0.0 → flows to `other` or `_rejected` naturally. |
| Crop already in target pool | No file movement, no sidecar write. |
| Re-run with identical args | Full no-op. |
| Re-run with tighter threshold | Crops migrate out of `likely-enforcement/`; nothing deleted. |
| Re-run with new seed-salt | Non-white sample reshuffles; likely-enforcement pool is unaffected. |

## Testing plan

### `tests/test_color.py` — unit tests for `compute_whiteness`

- Pure-white 100×100 BGR → score ≈ 1.0
- Pure-black → score = 0.0
- Half-white / half-black vertical split → score ≈ 0.5
- Warm-tinted white (H=20, S=30, V=230) → scores high (validates HSV choice)
- Shadowed white (V=190) → still passes the permissive threshold
- Saturated red → score = 0.0
- Very small crop where center trim leaves zero pixels → score = 0.0

### `tests/test_sort_crops.py` — integration

- Fixture directory with crops of known whiteness scores.
- Run sort → assert each crop in expected pool.
- Re-run with identical args → assert zero file movements (idempotent).
- Tighten threshold → assert expected crops migrate `likely-enforcement` →
  `other` or `_rejected`.
- Delete `whiteness_score` from a sidecar → assert it's recomputed and
  written back.
- Same crops + same `seed_salt` across runs → assert identical negative
  sample.
- Change `seed_salt` → assert different negative sample; `likely-enforcement`
  pool unchanged.
- Dry-run mode → assert correct counts printed, zero file movements.

### Preprocess sidecar test

Extend preprocess tests (add if absent) to assert `whiteness_score` key
exists on every emitted sidecar and is a float in `[0, 1]`.

## Calibration workflow

1. Run preprocess against a representative recording batch.
2. `python -m parking.sort_crops --dry-run --threshold 0.10` — note pool
   counts.
3. Eyeball `likely-enforcement/` and `_rejected/` samples in a file viewer.
4. Adjust threshold; repeat dry-run until the `likely-enforcement/` pool
   looks saturated with plausible positives.
5. Run without `--dry-run` to commit the split.
6. Annotate `likely-enforcement/` first, then `other/`.

## Out of scope (future work)

- Automatic threshold selection from labeled data (e.g., ROC optimization
  once a labeled set exists).
- Weighting classifier training samples by whiteness score.
- Color-space filters beyond white (e.g., the UCSD blue decal as a secondary
  positive signal).
- Integration with any future labeling UI — today the subdirectory structure
  is the UI.
