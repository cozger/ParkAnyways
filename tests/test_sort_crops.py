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
        """Over 2000 filenames at rate=0.3, ~30% should be kept (+/-5%)."""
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


class TestSortCrops:
    @pytest.fixture
    def crops_dir(self, tmp_path):
        """Create a flat crops dir with three synthetic crops and sidecars."""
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
        stats = sort_crops(
            crops_dir, threshold=0.15, sample_rate=1.0,
            salt="parking", config=test_config, dry_run=False,
        )
        assert (crops_dir / POOL_LIKELY / "white_crop.jpg").exists()
        assert (crops_dir / POOL_OTHER / "dark_crop.jpg").exists()
        assert (crops_dir / POOL_OTHER / "shadow_crop.jpg").exists()
        assert (crops_dir / POOL_LIKELY / "white_crop.json").exists()
        assert (crops_dir / POOL_OTHER / "dark_crop.json").exists()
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
        stats = sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                           salt="parking", config=test_config, dry_run=False)
        assert stats["moved"] == 0
        assert stats["already_sorted"] == 3

    def test_sort_dry_run_moves_nothing(self, crops_dir, test_config):
        from parking.sort_crops import sort_crops
        stats = sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                           salt="parking", config=test_config, dry_run=True)
        assert stats[POOL_LIKELY] == 1
        assert stats[POOL_OTHER] == 2
        assert (crops_dir / "white_crop.jpg").exists()
        assert not (crops_dir / POOL_LIKELY).exists()

    def test_sort_migrates_on_threshold_tighten(self, crops_dir, test_config):
        from parking.sort_crops import sort_crops
        sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                   salt="parking", config=test_config, dry_run=False)
        assert (crops_dir / POOL_LIKELY / "white_crop.jpg").exists()
        sort_crops(crops_dir, threshold=0.9, sample_rate=1.0,
                   salt="parking", config=test_config, dry_run=False)
        assert not (crops_dir / POOL_LIKELY / "white_crop.jpg").exists()
        assert (crops_dir / POOL_OTHER / "white_crop.jpg").exists()

    def test_sort_handles_missing_sidecar(self, crops_dir, test_config):
        from parking.sort_crops import sort_crops
        orphan = crops_dir / "orphan.jpg"
        cv2.imwrite(str(orphan), np.full((100, 100, 3), 255, dtype=np.uint8))
        stats = sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                           salt="parking", config=test_config, dry_run=False)
        assert orphan.exists()
        assert stats["missing_sidecar"] == 1

    def test_sort_recomputes_missing_whiteness_score(self, tmp_path, test_config):
        from parking.sort_crops import sort_crops
        crops_dir = tmp_path / "crops"
        crops_dir.mkdir()
        crop_path = crops_dir / "legacy.jpg"
        cv2.imwrite(str(crop_path), np.full((100, 100, 3), 255, dtype=np.uint8))
        meta = {"source_video": "fake.avi", "bbox": [0, 0, 100, 100]}
        crop_path.with_suffix(".json").write_text(json.dumps(meta))
        stats = sort_crops(crops_dir, threshold=0.15, sample_rate=1.0,
                           salt="parking", config=test_config, dry_run=False)
        assert stats["recomputed"] == 1
        new_meta = json.loads(
            (crops_dir / POOL_LIKELY / "legacy.json").read_text()
        )
        assert "whiteness_score" in new_meta
        assert new_meta["whiteness_score"] == pytest.approx(1.0, abs=0.01)


class TestSortCropsCLI:
    def test_cli_runs_with_defaults(self, tmp_path, monkeypatch, capsys):
        """Invoking main() with only --data-dir works end-to-end."""
        import sys
        from parking.sort_crops import main

        (tmp_path / "review" / "crops").mkdir(parents=True)

        monkeypatch.setattr(sys, "argv", [
            "sort_crops",
            "--data-dir", str(tmp_path),
            "--dry-run",
        ])
        main()
        out = capsys.readouterr().out
        assert "total" in out

    def test_cli_threshold_flag(self, tmp_path, monkeypatch, capsys):
        """--threshold overrides the config default."""
        import sys
        from parking.sort_crops import main

        crops_dir = tmp_path / "review" / "crops"
        crops_dir.mkdir(parents=True)
        cv2.imwrite(
            str(crops_dir / "test.jpg"),
            np.full((100, 100, 3), 255, dtype=np.uint8),
        )
        (crops_dir / "test.json").write_text(json.dumps({
            "whiteness_score": 0.5,
            "bbox": [0, 0, 100, 100],
        }))

        monkeypatch.setattr(sys, "argv", [
            "sort_crops",
            "--data-dir", str(tmp_path),
            "--sample-rate", "0.0",
        ])
        main()
        assert (crops_dir / POOL_LIKELY / "test.jpg").exists()


class TestPreprocessToSortIntegration:
    def test_preprocess_output_feeds_sort_crops(
        self, test_config, tmp_path,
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

        # Build a video with a stationary white rectangle plus a moving
        # element to trigger motion.  The detection bbox matches the
        # stationary rectangle so the crop is guaranteed white.
        video_path = tmp_path / "white_vehicle.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(video_path), fourcc, 1.0, (640, 480))
        for i in range(10):
            frame = np.full((480, 640, 3), 80, dtype=np.uint8)
            # Stationary "white vehicle" at (200, 180, 150, 120)
            cv2.rectangle(frame, (200, 180), (350, 300), (255, 255, 255), -1)
            # Moving element to trigger motion
            cv2.circle(frame, (50 + i * 50, 400), 30, (0, 0, 200), -1)
            writer.write(frame)
        writer.release()

        def mock_detect(frame):
            return [Detection((200, 180, 150, 120), 0.9, 2, "car")]

        preprocessor = Preprocessor(test_config)
        preprocessor.detector.detect = mock_detect
        stats = preprocessor.process_video(video_path)
        assert stats["crops_saved"] > 0

        sort_stats = sort_crops(
            test_config.review_crops_dir,
            threshold=test_config.whiteness_threshold_high,
            sample_rate=1.0,
            salt=test_config.sort_crops_seed_salt,
            config=test_config,
            dry_run=False,
        )

        # The stationary white rectangle -> crops should score high
        assert sort_stats[POOL_LIKELY] == stats["crops_saved"]
        likely_dir = test_config.review_crops_dir / POOL_LIKELY
        assert len(list(likely_dir.glob("*.jpg"))) == stats["crops_saved"]
        for sidecar in likely_dir.glob("*.json"):
            meta = json.loads(sidecar.read_text())
            assert meta["pool"] == POOL_LIKELY
            assert meta["whiteness_score"] > 0.5
