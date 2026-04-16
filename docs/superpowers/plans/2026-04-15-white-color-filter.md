# White-color Annotation Filter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a dual-pool annotation filter that scores every vehicle crop on "whiteness" and splits crops into `likely-enforcement/`, `other/`, and `_rejected/` subdirectories to accelerate labeling of enforcement-vehicle positives without biasing the stage-2 classifier's training pool.

**Architecture:** Scoring is unconditional at preprocess time (writes `whiteness_score` into the existing JSON sidecar). Pool splitting is a separate, idempotent CLI tool (`parking.sort_crops`) that reads sidecars, applies a tunable threshold plus reproducible random sampling of non-white crops, and moves files between subdirectories. Re-tuning never re-runs YOLO.

**Tech Stack:** Python 3.11+, OpenCV (HSV conversion), NumPy, hashlib (SHA1 for deterministic sampling), pytest, existing `parking.config.Config` dataclass.

**Spec reference:** `docs/superpowers/specs/2026-04-15-white-color-filter-design.md`

**Repo note:** This project is not currently a git repository. Commit steps below assume `git init` has been run. If you prefer to defer that, skip the commit steps but keep the TDD discipline — write the failing test, implement, pass, then move on.

---

## File Structure

- **Create:** `src/parking/color.py` — pure-function whiteness scorer
- **Create:** `src/parking/sort_crops.py` — CLI pool splitter
- **Create:** `tests/test_color.py` — unit tests for scorer
- **Create:** `tests/test_sort_crops.py` — unit + integration tests for pool splitter
- **Modify:** `src/parking/config.py` — add six new config fields
- **Modify:** `src/parking/preprocess.py` — call scorer, add `whiteness_score` to sidecar
- **Modify:** `tests/test_preprocess.py` — verify sidecar contains `whiteness_score`

Each file has one responsibility: `color.py` only scores, `sort_crops.py` only moves files, `preprocess.py` continues to do extraction.

---

## Task 1: Whiteness scoring function

**Files:**
- Create: `src/parking/color.py`
- Test: `tests/test_color.py`

- [ ] **Step 1: Write the failing test file**

Create `tests/test_color.py`:

```python
"""Tests for parking.color — whiteness scoring for vehicle crops."""

import cv2
import numpy as np
import pytest

from parking.color import compute_whiteness


class TestComputeWhiteness:
    def test_pure_white_scores_one(self):
        """A pure white crop should score ~1.0."""
        crop = np.full((100, 100, 3), 255, dtype=np.uint8)
        assert compute_whiteness(crop) == pytest.approx(1.0, abs=0.01)

    def test_pure_black_scores_zero(self):
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        assert compute_whiteness(crop) == 0.0

    def test_saturated_red_scores_zero(self):
        """A fully saturated color (S=255) fails the saturation ceiling."""
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        crop[:] = (0, 0, 255)  # BGR red
        assert compute_whiteness(crop) == 0.0

    def test_half_white_half_black_scores_around_half(self):
        """Half-white / half-black vertical split ~0.5 after center trim."""
        crop = np.zeros((100, 100, 3), dtype=np.uint8)
        crop[:, 50:] = 255  # right half white
        score = compute_whiteness(crop)
        assert 0.4 <= score <= 0.6

    def test_warm_tinted_white_scores_high(self):
        """A white with warm tint (H~20, S~25, V=255) must still score high.

        This is the key reason we use HSV instead of BGR — warm afternoon
        light pushes R and G up relative to B, but the pixels remain low
        saturation.
        """
        # HSV (H=10, S=25, V=255) → BGR approx (230, 240, 255)
        hsv = np.full((100, 100, 3), 0, dtype=np.uint8)
        hsv[..., 0] = 10
        hsv[..., 1] = 25
        hsv[..., 2] = 255
        crop = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        assert compute_whiteness(crop) > 0.9

    def test_shadowed_white_still_passes(self):
        """A dusty/shadowed white at V=190 should still score high."""
        crop = np.full((100, 100, 3), 190, dtype=np.uint8)  # neutral grey
        assert compute_whiteness(crop) > 0.9

    def test_dim_grey_below_value_floor_scores_zero(self):
        """Grey at V=120 is below the brightness floor."""
        crop = np.full((100, 100, 3), 120, dtype=np.uint8)
        assert compute_whiteness(crop) == 0.0

    def test_center_trim_ignores_edges(self):
        """White border + black center → low score due to center trim."""
        crop = np.full((100, 100, 3), 255, dtype=np.uint8)
        crop[20:80, 20:80] = 0  # black square in the middle
        score = compute_whiteness(crop, center_margin=0.15)
        # Center region is now inside the black square
        assert score < 0.1

    def test_tiny_crop_with_empty_center_returns_zero(self):
        """If center trim removes all pixels, return 0.0 without crashing."""
        crop = np.full((2, 2, 3), 255, dtype=np.uint8)
        score = compute_whiteness(crop, center_margin=0.5)
        # h=2, margin=0.5 → my=1, center slice is crop[1:1] → empty
        assert score == 0.0

    def test_custom_thresholds_respected(self):
        """Caller can override sat_max and val_min."""
        crop = np.full((100, 100, 3), 150, dtype=np.uint8)  # V=150
        # Default val_min=180 → score=0
        assert compute_whiteness(crop) == 0.0
        # Lowered val_min=100 → score=1.0
        assert compute_whiteness(crop, val_min=100) == pytest.approx(1.0, abs=0.01)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_color.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'parking.color'`

- [ ] **Step 3: Create the color module**

Create `src/parking/color.py`:

```python
"""Whiteness scoring for vehicle crops.

Pure functions — given a crop image, return a continuous score in [0, 1]
that approximates how "white" the vehicle body is. Used by preprocess.py
to tag every crop and by sort_crops.py to assign crops to annotation pools.
"""

import cv2
import numpy as np


def compute_whiteness(
    crop: np.ndarray,
    sat_max: int = 40,
    val_min: int = 180,
    center_margin: float = 0.15,
) -> float:
    """Fraction of pixels in the center of the crop that are bright and
    desaturated (white-ish).

    Uses HSV so warm-lit whites don't fail as "yellowish." The center trim
    discards the padded bbox fringe that YOLO includes (road, sky, adjacent
    vehicles), focusing the score on the vehicle body.

    Args:
        crop: BGR image as a NumPy array of shape (H, W, 3).
        sat_max: HSV saturation ceiling; pixels above this are not "white-ish".
        val_min: HSV value floor; pixels below this are too dark.
        center_margin: Fractional trim off each edge before scoring.
            Example: 0.15 discards the outer 15% on each side.

    Returns:
        Score in [0, 1]. Returns 0.0 if the center region has no pixels
        (e.g., crop too small for the given margin).
    """
    h, w = crop.shape[:2]
    my = int(h * center_margin)
    mx = int(w * center_margin)
    center = crop[my:h - my, mx:w - mx]
    if center.size == 0:
        return 0.0
    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 1] <= sat_max) & (hsv[..., 2] >= val_min)
    return float(white.mean())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_color.py -v`
Expected: All 10 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/parking/color.py tests/test_color.py
git commit -m "feat(color): add whiteness scorer for vehicle crops"
```

---

## Task 2: Config fields for whiteness filter

**Files:**
- Modify: `src/parking/config.py:48-78` (the existing field block)
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_config.py`:

```python
class TestWhitenessConfig:
    def test_whiteness_defaults_present(self):
        """New whiteness fields have sensible defaults."""
        from parking.config import Config
        cfg = Config()
        assert cfg.whiteness_sat_max == 40
        assert cfg.whiteness_val_min == 180
        assert cfg.whiteness_center_margin == 0.15
        assert cfg.whiteness_threshold_high == 0.15
        assert cfg.non_white_sample_rate == 0.3
        assert cfg.sort_crops_seed_salt == "parking"

    def test_whiteness_fields_overridable(self):
        from parking.config import Config
        cfg = Config(whiteness_threshold_high=0.25, non_white_sample_rate=0.5)
        assert cfg.whiteness_threshold_high == 0.25
        assert cfg.non_white_sample_rate == 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py::TestWhitenessConfig -v`
Expected: FAIL with `AttributeError: 'Config' object has no attribute 'whiteness_sat_max'`

- [ ] **Step 3: Add config fields**

Edit `src/parking/config.py`. After the "Deduplication" block (ending with `blur_threshold: float = 50.0`), add:

```python
    # Whiteness filter (stage-2 training data annotation)
    whiteness_sat_max: int = 40
    whiteness_val_min: int = 180
    whiteness_center_margin: float = 0.15
    whiteness_threshold_high: float = 0.15
    non_white_sample_rate: float = 0.3
    sort_crops_seed_salt: str = "parking"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py::TestWhitenessConfig -v`
Expected: Both tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/parking/config.py tests/test_config.py
git commit -m "feat(config): add whiteness-filter fields"
```

---

## Task 3: Preprocess writes whiteness_score into sidecar

**Files:**
- Modify: `src/parking/preprocess.py:11-24` (imports) and `src/parking/preprocess.py:188-199` (sidecar dict)
- Test: `tests/test_preprocess.py:119-145` (the metadata sidecar test)

- [ ] **Step 1: Write the failing test**

Append a new test method to `TestPreprocessorPipeline` in `tests/test_preprocess.py`:

```python
    def test_whiteness_score_in_sidecar(self, test_config, sample_video):
        """Every saved crop's sidecar must contain a whiteness_score in [0, 1]."""
        test_config.ensure_dirs()
        test_config.min_contour_area = 100
        test_config.blur_threshold = 0
        test_config.min_crop_size = 10

        preprocessor = Preprocessor(test_config)

        def mock_detect(frame):
            from parking.vehicle_detector import Detection
            return [Detection((200, 180, 150, 120), 0.9, 2, "car")]

        preprocessor.detector.detect = mock_detect

        stats = preprocessor.process_video(sample_video)

        if stats["crops_saved"] > 0:
            crops = list(test_config.review_crops_dir.glob("*.jpg"))
            assert len(crops) > 0
            meta_path = crops[0].with_suffix(".json")
            meta = json.loads(meta_path.read_text())
            assert "whiteness_score" in meta
            score = meta["whiteness_score"]
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_preprocess.py::TestPreprocessorPipeline::test_whiteness_score_in_sidecar -v`
Expected: FAIL with `AssertionError: assert 'whiteness_score' in {...}`

- [ ] **Step 3: Update preprocess.py imports**

Edit `src/parking/preprocess.py`. Under the existing import block (around line 20), add:

```python
from parking.color import compute_whiteness
```

So the imports read:

```python
from parking.config import Config, add_common_args, config_from_args
from parking.motion import MotionDetector
from parking.vehicle_detector import VehicleDetector
from parking.color import compute_whiteness
```

- [ ] **Step 4: Add whiteness_score to sidecar dict**

Edit the sidecar dict in `src/parking/preprocess.py` (lines 188-199). Replace:

```python
                # Save metadata sidecar
                meta = {
                    "source_video": str(video_path),
                    "frame_idx": frame_idx,
                    "timestamp": video_ts.isoformat(),
                    "bbox": list(det.bbox),
                    "yolo_confidence": det.confidence,
                    "class_name": det.class_name,
                    "blur_score": compute_blur_score(crop),
                }
```

With:

```python
                # Save metadata sidecar
                meta = {
                    "source_video": str(video_path),
                    "frame_idx": frame_idx,
                    "timestamp": video_ts.isoformat(),
                    "bbox": list(det.bbox),
                    "yolo_confidence": det.confidence,
                    "class_name": det.class_name,
                    "blur_score": compute_blur_score(crop),
                    "whiteness_score": compute_whiteness(
                        crop,
                        sat_max=self.config.whiteness_sat_max,
                        val_min=self.config.whiteness_val_min,
                        center_margin=self.config.whiteness_center_margin,
                    ),
                }
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_preprocess.py -v`
Expected: All preprocess tests PASS, including the new `test_whiteness_score_in_sidecar`.

- [ ] **Step 6: Commit**

```bash
git add src/parking/preprocess.py tests/test_preprocess.py
git commit -m "feat(preprocess): write whiteness_score into crop sidecar"
```

---

## Task 4: Deterministic negative sampling helper

**Files:**
- Create: `src/parking/sort_crops.py` (minimal stub with helpers only)
- Test: `tests/test_sort_crops.py`

- [ ] **Step 1: Write the failing test file**

Create `tests/test_sort_crops.py`:

```python
"""Tests for parking.sort_crops — pool splitting and deterministic sampling."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from parking.sort_crops import (
    POOL_LIKELY,
    POOL_OTHER,
    POOL_REJECTED,
    assign_pool,
    keep_as_negative,
)


class TestKeepAsNegative:
    def test_rate_zero_never_keeps(self):
        for name in ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]:
            assert keep_as_negative(name, rate=0.0, salt="s") is False

    def test_rate_one_always_keeps(self):
        for name in ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]:
            assert keep_as_negative(name, rate=1.0, salt="s") is True

    def test_deterministic_same_inputs_same_output(self):
        r1 = keep_as_negative("crop_001.jpg", rate=0.3, salt="parking")
        r2 = keep_as_negative("crop_001.jpg", rate=0.3, salt="parking")
        assert r1 == r2

    def test_changing_salt_changes_at_least_one_outcome(self):
        """Over 100 filenames, different salts should produce different samples."""
        names = [f"crop_{i:03d}.jpg" for i in range(100)]
        a = [keep_as_negative(n, rate=0.3, salt="salt-A") for n in names]
        b = [keep_as_negative(n, rate=0.3, salt="salt-B") for n in names]
        assert a != b

    def test_sample_rate_approximately_honored(self):
        """Over 2000 filenames at rate=0.3, ~30% should be kept (±5%)."""
        names = [f"crop_{i:04d}.jpg" for i in range(2000)]
        keeps = sum(keep_as_negative(n, rate=0.3, salt="parking") for n in names)
        assert 0.25 <= keeps / 2000 <= 0.35


class TestAssignPool:
    def test_high_score_goes_to_likely(self):
        assert assign_pool(0.5, "x.jpg", threshold=0.15,
                           sample_rate=0.0, salt="s") == POOL_LIKELY

    def test_score_at_threshold_goes_to_likely(self):
        """Score exactly at threshold is inclusive (>=)."""
        assert assign_pool(0.15, "x.jpg", threshold=0.15,
                           sample_rate=0.0, salt="s") == POOL_LIKELY

    def test_low_score_with_zero_sample_goes_to_rejected(self):
        assert assign_pool(0.05, "x.jpg", threshold=0.15,
                           sample_rate=0.0, salt="s") == POOL_REJECTED

    def test_low_score_with_full_sample_goes_to_other(self):
        assert assign_pool(0.05, "x.jpg", threshold=0.15,
                           sample_rate=1.0, salt="s") == POOL_OTHER
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sort_crops.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'parking.sort_crops'`

- [ ] **Step 3: Create sort_crops.py with constants and helpers**

Create `src/parking/sort_crops.py`:

```python
"""Sort vehicle crops into annotation pools based on whiteness score.

Reads crops from data/review/crops/, reads (or computes) the whiteness
score from each JSON sidecar, and moves each crop into one of three
subdirectories:

  likely-enforcement/  — whiteness_score >= threshold (annotate first)
  other/               — below threshold, retained for hard negatives
  _rejected/           — below threshold, not sampled (kept for audit)

The tool is idempotent: re-running with the same arguments is a no-op.
Re-running with a tighter threshold migrates crops without deletion.

Usage:
    python -m parking.sort_crops
    python -m parking.sort_crops --threshold 0.20 --sample-rate 0.5
    python -m parking.sort_crops --dry-run
"""

import hashlib

POOL_LIKELY = "likely-enforcement"
POOL_OTHER = "other"
POOL_REJECTED = "_rejected"
POOL_DIRS = (POOL_LIKELY, POOL_OTHER, POOL_REJECTED)


def keep_as_negative(filename: str, rate: float, salt: str) -> bool:
    """Deterministic sampling decision based on filename + salt hash.

    Returns True with approximate probability `rate`. Same inputs always
    produce the same result; changing `salt` reshuffles the sample.
    """
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    h = hashlib.sha1(f"{salt}:{filename}".encode()).digest()
    val = int.from_bytes(h[:4], "big") / 2**32
    return val < rate


def assign_pool(
    score: float,
    filename: str,
    threshold: float,
    sample_rate: float,
    salt: str,
) -> str:
    """Decide which pool subdirectory a crop belongs in."""
    if score >= threshold:
        return POOL_LIKELY
    if keep_as_negative(filename, sample_rate, salt):
        return POOL_OTHER
    return POOL_REJECTED
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_sort_crops.py -v`
Expected: All 9 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/parking/sort_crops.py tests/test_sort_crops.py
git commit -m "feat(sort_crops): add deterministic sampling and pool assignment"
```

---

## Task 5: Pool splitting with file movement

**Files:**
- Modify: `src/parking/sort_crops.py`
- Test: `tests/test_sort_crops.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_sort_crops.py`:

```python
class TestSortCrops:
    @pytest.fixture
    def crops_dir(self, tmp_path):
        """Create a flat crops dir with three synthetic crops and sidecars.

        - 'white_crop.jpg' at whiteness_score=0.8 → likely-enforcement
        - 'black_crop.jpg' at whiteness_score=0.02, salt makes it kept → other
        - 'dark_crop.jpg' at whiteness_score=0.01, salt makes it rejected
        """
        crops_dir = tmp_path / "crops"
        crops_dir.mkdir()

        def write(name: str, color, score: float):
            crop = np.full((100, 100, 3), color, dtype=np.uint8)
            cv2.imwrite(str(crops_dir / name), crop)
            meta = {
                "source_video": "fake.avi",
                "bbox": [0, 0, 100, 100],
                "whiteness_score": score,
            }
            (crops_dir / name).with_suffix(".json").write_text(json.dumps(meta))

        write("white_crop.jpg", 255, 0.8)
        write("dark_crop.jpg", 10, 0.01)
        write("shadow_crop.jpg", 30, 0.03)
        return crops_dir

    def test_sort_creates_expected_pools(self, crops_dir, test_config):
        from parking.sort_crops import sort_crops
        # Use sample_rate=1.0 to force every non-likely crop into 'other'
        stats = sort_crops(
            crops_dir, threshold=0.15, sample_rate=1.0,
            salt="parking", config=test_config, dry_run=False,
        )
        assert (crops_dir / POOL_LIKELY / "white_crop.jpg").exists()
        assert (crops_dir / POOL_OTHER / "dark_crop.jpg").exists()
        assert (crops_dir / POOL_OTHER / "shadow_crop.jpg").exists()
        # Sidecars moved alongside
        assert (crops_dir / POOL_LIKELY / "white_crop.json").exists()
        assert (crops_dir / POOL_OTHER / "dark_crop.json").exists()
        # Stats reflect outcome
        assert stats[POOL_LIKELY] == 1
        assert stats[POOL_OTHER] == 2
        assert stats["moved"] == 3

    def test_sort_updates_pool_field_in_sidecar(self, crops_dir, test_config):
        from parking.sort_crops import sort_crops
        sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                   salt="parking", config=test_config, dry_run=False)
        meta = json.loads((crops_dir / POOL_LIKELY / "white_crop.json").read_text())
        assert meta["pool"] == POOL_LIKELY

    def test_sort_is_idempotent(self, crops_dir, test_config):
        from parking.sort_crops import sort_crops
        sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                   salt="parking", config=test_config, dry_run=False)
        # Second run should move nothing
        stats = sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                           salt="parking", config=test_config, dry_run=False)
        assert stats["moved"] == 0
        assert stats["already_sorted"] == 3

    def test_sort_dry_run_moves_nothing(self, crops_dir, test_config):
        from parking.sort_crops import sort_crops
        stats = sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                           salt="parking", config=test_config, dry_run=True)
        # Counts are still reported
        assert stats[POOL_LIKELY] == 1
        assert stats[POOL_OTHER] == 2
        # But no files moved
        assert (crops_dir / "white_crop.jpg").exists()
        assert not (crops_dir / POOL_LIKELY).exists()

    def test_sort_migrates_on_threshold_tighten(self, crops_dir, test_config):
        """With a higher threshold, the 'white_crop' at 0.8 stays likely,
        but if we tighten past it, it should migrate out."""
        from parking.sort_crops import sort_crops
        sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                   salt="parking", config=test_config, dry_run=False)
        assert (crops_dir / POOL_LIKELY / "white_crop.jpg").exists()
        # Tighten threshold to 0.9 — white_crop at 0.8 must migrate to 'other'
        sort_crops(crops_dir, threshold=0.9, sample_rate=1.0,
                   salt="parking", config=test_config, dry_run=False)
        assert not (crops_dir / POOL_LIKELY / "white_crop.jpg").exists()
        assert (crops_dir / POOL_OTHER / "white_crop.jpg").exists()

    def test_sort_handles_missing_sidecar(self, crops_dir, test_config, caplog):
        """Crop without sidecar is left in place with a warning."""
        from parking.sort_crops import sort_crops
        orphan = crops_dir / "orphan.jpg"
        cv2.imwrite(str(orphan), np.full((100, 100, 3), 255, dtype=np.uint8))
        # no sidecar written
        stats = sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                           salt="parking", config=test_config, dry_run=False)
        assert orphan.exists()  # still in place
        assert stats["missing_sidecar"] == 1

    def test_sort_recomputes_missing_whiteness_score(self, tmp_path, test_config):
        """A sidecar without whiteness_score triggers recompute + writeback."""
        from parking.sort_crops import sort_crops
        crops_dir = tmp_path / "crops"
        crops_dir.mkdir()
        crop_path = crops_dir / "legacy.jpg"
        cv2.imwrite(str(crop_path), np.full((100, 100, 3), 255, dtype=np.uint8))
        # Sidecar exists but has no whiteness_score (simulates pre-change data)
        meta = {"source_video": "fake.avi", "bbox": [0, 0, 100, 100]}
        crop_path.with_suffix(".json").write_text(json.dumps(meta))
        stats = sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                           salt="parking", config=test_config, dry_run=False)
        assert stats["recomputed"] == 1
        # Crop should have been classified (white crop → likely-enforcement)
        new_meta = json.loads(
            (crops_dir / POOL_LIKELY / "legacy.json").read_text()
        )
        assert "whiteness_score" in new_meta
        assert new_meta["whiteness_score"] == pytest.approx(1.0, abs=0.01)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_sort_crops.py::TestSortCrops -v`
Expected: FAIL with `ImportError: cannot import name 'sort_crops' from 'parking.sort_crops'`

- [ ] **Step 3: Implement sort_crops function**

Append to `src/parking/sort_crops.py`:

```python
import json
import logging
from pathlib import Path

import cv2

from parking.color import compute_whiteness
from parking.config import Config

logger = logging.getLogger(__name__)


def _collect_crops(base_dir: Path) -> list[Path]:
    """Return all .jpg crops in base_dir (flat) plus its pool subdirs.

    Collects upfront rather than yielding, so file movements during
    processing do not re-enter the iteration (which would double-count
    crops that were moved from flat → a pool subdir in the same run).
    """
    crops = list(base_dir.glob("*.jpg"))
    for pool in POOL_DIRS:
        pool_dir = base_dir / pool
        if pool_dir.exists():
            crops.extend(pool_dir.glob("*.jpg"))
    return sorted(crops)


def _current_pool(crop_path: Path, base_dir: Path) -> str | None:
    """Return the pool name a crop is currently in, or None if flat in base_dir."""
    if crop_path.parent == base_dir:
        return None
    if crop_path.parent.name in POOL_DIRS:
        return crop_path.parent.name
    return None


def _load_or_compute_score(
    crop_path: Path, sidecar_path: Path, config: Config
) -> tuple[float, dict, bool]:
    """Return (score, meta_dict, recomputed_flag).

    If the sidecar has `whiteness_score`, use it. Otherwise read the jpg,
    compute, and mutate meta so the caller can write it back.
    """
    meta = json.loads(sidecar_path.read_text())
    if "whiteness_score" in meta:
        return float(meta["whiteness_score"]), meta, False
    crop = cv2.imread(str(crop_path))
    if crop is None:
        logger.warning("Could not read %s for whiteness recompute", crop_path)
        score = 0.0
    else:
        score = compute_whiteness(
            crop,
            sat_max=config.whiteness_sat_max,
            val_min=config.whiteness_val_min,
            center_margin=config.whiteness_center_margin,
        )
    meta["whiteness_score"] = score
    return score, meta, True


def sort_crops(
    base_dir: Path,
    threshold: float,
    sample_rate: float,
    salt: str,
    config: Config,
    dry_run: bool = False,
) -> dict:
    """Sort crops in base_dir into pool subdirectories. Idempotent.

    Returns a stats dict with counts per pool plus operational counters.
    """
    stats = {
        "total": 0,
        POOL_LIKELY: 0,
        POOL_OTHER: 0,
        POOL_REJECTED: 0,
        "moved": 0,
        "already_sorted": 0,
        "missing_sidecar": 0,
        "recomputed": 0,
    }

    for crop_path in _collect_crops(base_dir):
        stats["total"] += 1
        sidecar_path = crop_path.with_suffix(".json")
        if not sidecar_path.exists():
            logger.warning("No sidecar for %s; leaving in place", crop_path)
            stats["missing_sidecar"] += 1
            continue

        score, meta, recomputed = _load_or_compute_score(
            crop_path, sidecar_path, config
        )
        if recomputed:
            stats["recomputed"] += 1

        target = assign_pool(score, crop_path.name, threshold, sample_rate, salt)
        stats[target] += 1

        current = _current_pool(crop_path, base_dir)
        if current == target:
            stats["already_sorted"] += 1
            # If we recomputed score or pool field is stale, persist sidecar update
            if recomputed or meta.get("pool") != target:
                meta["pool"] = target
                if not dry_run:
                    sidecar_path.write_text(json.dumps(meta, indent=2))
            continue

        # Move crop + sidecar to target pool
        if not dry_run:
            target_dir = base_dir / target
            target_dir.mkdir(parents=True, exist_ok=True)
            new_crop = target_dir / crop_path.name
            new_sidecar = target_dir / sidecar_path.name
            crop_path.replace(new_crop)
            sidecar_path.replace(new_sidecar)
            meta["pool"] = target
            new_sidecar.write_text(json.dumps(meta, indent=2))
        stats["moved"] += 1

    return stats
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_sort_crops.py -v`
Expected: All tests PASS (original helper tests plus 7 new sort tests).

- [ ] **Step 5: Commit**

```bash
git add src/parking/sort_crops.py tests/test_sort_crops.py
git commit -m "feat(sort_crops): pool splitting with idempotent file moves"
```

---

## Task 6: Sort_crops CLI entry point

**Files:**
- Modify: `src/parking/sort_crops.py` (append `main()` and `__main__` guard)
- Test: `tests/test_sort_crops.py`

- [ ] **Step 1: Write a failing CLI smoke test**

Append to `tests/test_sort_crops.py`:

```python
class TestSortCropsCLI:
    def test_cli_runs_with_defaults(self, tmp_path, monkeypatch, capsys):
        """Invoking main() with only --data-dir works end-to-end."""
        import sys
        from parking.sort_crops import main

        # Build an empty crops dir at the expected path
        (tmp_path / "review" / "crops").mkdir(parents=True)

        monkeypatch.setattr(sys, "argv", [
            "sort_crops",
            "--data-dir", str(tmp_path),
            "--dry-run",
        ])
        main()
        out = capsys.readouterr().out
        # Stats line should include total
        assert "total" in out

    def test_cli_threshold_flag(self, tmp_path, monkeypatch, capsys):
        """--threshold overrides the config default."""
        import json
        import sys
        from parking.sort_crops import main

        crops_dir = tmp_path / "review" / "crops"
        crops_dir.mkdir(parents=True)
        # A crop with whiteness_score=0.5
        cv2.imwrite(
            str(crops_dir / "test.jpg"),
            np.full((100, 100, 3), 255, dtype=np.uint8),
        )
        (crops_dir / "test.json").write_text(json.dumps({
            "whiteness_score": 0.5,
            "bbox": [0, 0, 100, 100],
        }))

        # Default threshold 0.15 → likely-enforcement
        monkeypatch.setattr(sys, "argv", [
            "sort_crops",
            "--data-dir", str(tmp_path),
            "--sample-rate", "0.0",
        ])
        main()
        assert (crops_dir / POOL_LIKELY / "test.jpg").exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_sort_crops.py::TestSortCropsCLI -v`
Expected: FAIL with `ImportError: cannot import name 'main' from 'parking.sort_crops'`

- [ ] **Step 3: Add CLI to sort_crops.py**

Append to `src/parking/sort_crops.py`:

```python
import argparse

from parking.config import add_common_args, config_from_args


def main():
    parser = argparse.ArgumentParser(
        description="Sort vehicle crops into annotation pools by whiteness score"
    )
    add_common_args(parser)
    parser.add_argument(
        "--input", type=Path,
        help="Crops directory (default: <data_dir>/review/crops)",
    )
    parser.add_argument(
        "--threshold", type=float,
        help="Whiteness score threshold for likely-enforcement pool",
    )
    parser.add_argument(
        "--sample-rate", type=float,
        help="Fraction of non-white crops to keep as hard negatives (0.0-1.0)",
    )
    parser.add_argument(
        "--seed-salt", type=str,
        help="Salt for filename-derived RNG; change to reshuffle negative sample",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Report pool counts without moving files",
    )

    args = parser.parse_args()
    config = config_from_args(args)

    input_dir = args.input or config.review_crops_dir
    threshold = (
        args.threshold if args.threshold is not None
        else config.whiteness_threshold_high
    )
    sample_rate = (
        args.sample_rate if args.sample_rate is not None
        else config.non_white_sample_rate
    )
    salt = args.seed_salt or config.sort_crops_seed_salt

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    stats = sort_crops(
        input_dir, threshold, sample_rate, salt, config, dry_run=args.dry_run
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_sort_crops.py -v`
Expected: All tests PASS.

- [ ] **Step 5: Manual smoke test**

Run: `python -m parking.sort_crops --help`
Expected: Help text shows `--input`, `--threshold`, `--sample-rate`, `--seed-salt`, `--dry-run` flags.

- [ ] **Step 6: Commit**

```bash
git add src/parking/sort_crops.py tests/test_sort_crops.py
git commit -m "feat(sort_crops): add CLI entry point"
```

---

## Task 7: End-to-end preprocess → sort integration test

**Files:**
- Test: `tests/test_sort_crops.py`

This task adds one integration test that exercises the full pipeline: preprocess produces a sidecar with whiteness_score, then sort_crops places the crop into the correct pool based on that score. Catches integration bugs between the two modules.

- [ ] **Step 1: Write the integration test**

Append to `tests/test_sort_crops.py`:

```python
class TestPreprocessToSortIntegration:
    def test_preprocess_output_feeds_sort_crops(
        self, test_config, sample_video, monkeypatch
    ):
        """A crop produced by Preprocessor is scored, then sort_crops
        places it in the expected pool."""
        from parking.preprocess import Preprocessor
        from parking.sort_crops import sort_crops
        from parking.vehicle_detector import Detection

        test_config.ensure_dirs()
        test_config.min_contour_area = 100
        test_config.blur_threshold = 0
        test_config.min_crop_size = 10

        # Mock YOLO to return a detection covering the white rectangle
        # the sample_video fixture draws at approx x=50+i*50, y=200, 120x80.
        def mock_detect(frame):
            return [Detection((50, 200, 120, 80), 0.9, 2, "car")]

        preprocessor = Preprocessor(test_config)
        preprocessor.detector.detect = mock_detect
        stats = preprocessor.process_video(sample_video)
        assert stats["crops_saved"] > 0

        sort_stats = sort_crops(
            test_config.review_crops_dir,
            threshold=test_config.whiteness_threshold_high,
            sample_rate=1.0,
            salt=test_config.sort_crops_seed_salt,
            config=test_config,
            dry_run=False,
        )

        # sample_video draws a pure white rectangle → crops score ~1.0
        # → all must land in likely-enforcement
        assert sort_stats[POOL_LIKELY] == stats["crops_saved"]
        likely_dir = test_config.review_crops_dir / POOL_LIKELY
        assert len(list(likely_dir.glob("*.jpg"))) == stats["crops_saved"]
        # Every landed sidecar has pool field + score
        for sidecar in likely_dir.glob("*.json"):
            meta = json.loads(sidecar.read_text())
            assert meta["pool"] == POOL_LIKELY
            assert meta["whiteness_score"] > 0.5
```

- [ ] **Step 2: Run test to verify it passes (or fails meaningfully)**

Run: `pytest tests/test_sort_crops.py::TestPreprocessToSortIntegration -v`
Expected: PASS. (If a real bug in integration surfaces, debug and fix before proceeding.)

- [ ] **Step 3: Run the full test suite**

Run: `pytest -v`
Expected: All tests in the suite still pass — nothing regressed in `test_preprocess.py`, `test_config.py`, `test_color.py`, or `test_sort_crops.py`.

- [ ] **Step 4: Commit**

```bash
git add tests/test_sort_crops.py
git commit -m "test(sort_crops): add preprocess→sort integration test"
```

---

## Task 8: Documentation & calibration notes

**Files:**
- Modify: `DEPLOY.md` (append a section; do not restructure existing content)

- [ ] **Step 1: Read the existing DEPLOY.md**

Run: Open `DEPLOY.md` and read its current contents to match heading style and tone.

- [ ] **Step 2: Append annotation-workflow section**

Append the following section to the end of `DEPLOY.md` (adapt heading level to match the file's existing pattern — likely `##`):

```markdown
## Annotating stage-2 training data

After preprocessing a batch of recordings, crops land in `data/review/crops/`
with JSON sidecars that include a `whiteness_score`. Sort them into
annotation pools before labeling:

```bash
# Preview the split without moving files
python -m parking.sort_crops --dry-run

# Commit the split with defaults (threshold=0.15, sample-rate=0.3)
python -m parking.sort_crops
```

This produces three subdirectories:

- `data/review/crops/likely-enforcement/` — annotate first (likely white
  enforcement vehicles)
- `data/review/crops/other/` — sampled hard negatives; annotate next
- `data/review/crops/_rejected/` — not in the training pool (kept for audit)

**Calibration:** if too many non-enforcement white vehicles end up in
`likely-enforcement/`, raise the threshold:

```bash
python -m parking.sort_crops --dry-run --threshold 0.25
```

The tool is idempotent — re-running with a new threshold migrates crops
between pools without re-decoding video. Nothing is deleted.

**Reshuffling the negative sample:** change `--seed-salt` to draw a
different random subset of `other/` without touching `likely-enforcement/`.
```

- [ ] **Step 3: Commit**

```bash
git add DEPLOY.md
git commit -m "docs: document whiteness-based crop sort workflow"
```

---

## Self-review checklist (run after completing all tasks)

- [ ] `pytest -v` — all tests pass end-to-end.
- [ ] `python -m parking.sort_crops --help` — CLI works, shows all flags.
- [ ] Spot-check: after a real preprocess run, open a sample crop from
  `likely-enforcement/` and verify it is a plausibly white vehicle.
- [ ] Spot-check: open a sample crop from `_rejected/` and verify it is a
  plausibly non-white vehicle.
- [ ] `git log --oneline | head -10` — one commit per task, clean history.
