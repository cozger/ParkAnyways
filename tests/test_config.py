"""Tests for parking.config."""

import argparse
from pathlib import Path

from parking.config import Config, add_common_args, config_from_args


class TestConfigDefaults:
    def test_default_paths_are_absolute(self):
        cfg = Config()
        assert cfg.data_dir.is_absolute()
        assert cfg.recordings_dir.is_absolute()
        assert cfg.db_path.is_absolute()

    def test_derived_paths_under_data_dir(self, tmp_path):
        cfg = Config(data_dir=tmp_path / "test_parking")
        base = (tmp_path / "test_parking").resolve()
        assert cfg.recordings_dir == base / "recordings"
        assert cfg.review_frames_dir == base / "review" / "frames"
        assert cfg.review_crops_dir == base / "review" / "crops"
        assert cfg.detections_dir == base / "detections"
        assert cfg.analysis_dir == base / "analysis"
        assert cfg.status_dir == base / "status"
        assert cfg.db_path == base / "parking.db"

    def test_default_numeric_values(self):
        cfg = Config()
        assert cfg.fps == 5.0
        assert cfg.camera_index == 1
        assert cfg.segment_minutes == 15
        assert cfg.mog2_history == 30
        assert cfg.min_crop_size == 120
        assert cfg.classifier_input_size == 300

    def test_custom_data_dir(self, tmp_path):
        cfg = Config(data_dir=tmp_path)
        assert cfg.data_dir == tmp_path.resolve()
        assert cfg.recordings_dir == tmp_path.resolve() / "recordings"

    def test_explicit_path_overrides_derived(self, tmp_path):
        custom_db = tmp_path / "custom.db"
        cfg = Config(data_dir=tmp_path, db_path=custom_db)
        assert cfg.db_path == custom_db

    def test_ensure_dirs_creates_directories(self, tmp_path):
        cfg = Config(data_dir=tmp_path / "fresh")
        cfg.ensure_dirs()
        assert cfg.recordings_dir.exists()
        assert cfg.review_frames_dir.exists()
        assert cfg.review_crops_dir.exists()
        assert cfg.detections_dir.exists()
        assert cfg.analysis_dir.exists()
        assert cfg.status_dir.exists()

    def test_ensure_dirs_idempotent(self, tmp_path):
        cfg = Config(data_dir=tmp_path / "fresh")
        cfg.ensure_dirs()
        cfg.ensure_dirs()  # Should not raise
        assert cfg.recordings_dir.exists()


class TestConfigFromArgs:
    def test_no_overrides(self):
        parser = argparse.ArgumentParser()
        add_common_args(parser)
        args = parser.parse_args([])
        cfg = config_from_args(args)
        assert cfg.fps == 5.0
        assert cfg.camera_index == 1

    def test_with_overrides(self, tmp_path):
        parser = argparse.ArgumentParser()
        add_common_args(parser)
        args = parser.parse_args([
            "--camera", "2",
            "--fps", "0.5",
            "--data-dir", str(tmp_path),
        ])
        cfg = config_from_args(args)
        assert cfg.camera_index == 2
        assert cfg.fps == 0.5
        assert cfg.data_dir == tmp_path.resolve()


class TestWhitenessConfig:
    def test_whiteness_defaults_present(self):
        """New whiteness fields have sensible defaults."""
        cfg = Config()
        assert cfg.whiteness_sat_max == 40
        assert cfg.whiteness_val_min == 180
        assert cfg.whiteness_center_margin == 0.15
        assert cfg.whiteness_threshold_high == 0.15
        assert cfg.non_white_sample_rate == 0.3
        assert cfg.sort_crops_seed_salt == "parking"

    def test_whiteness_fields_overridable(self):
        cfg = Config(whiteness_threshold_high=0.25, non_white_sample_rate=0.5)
        assert cfg.whiteness_threshold_high == 0.25
        assert cfg.non_white_sample_rate == 0.5


class TestOverflowConfig:
    def test_overflow_defaults_safe(self):
        """No overflow path by default — feature opt-in."""
        cfg = Config()
        assert cfg.overflow_recordings_dir is None
        assert cfg.overflow_min_free_gb == 20.0
        assert cfg.overflow_hysteresis_gb == 10.0

    def test_overflow_dir_explicit(self, tmp_path):
        cfg = Config(overflow_recordings_dir=tmp_path / "hdd" / "rec")
        assert cfg.overflow_recordings_dir == (tmp_path / "hdd" / "rec").resolve()

    def test_overflow_dir_from_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PARKING_OVERFLOW_DIR", str(tmp_path / "hdd"))
        cfg = Config()
        assert cfg.overflow_recordings_dir == (tmp_path / "hdd").resolve()

    def test_overflow_dir_explicit_overrides_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PARKING_OVERFLOW_DIR", str(tmp_path / "env_hdd"))
        cfg = Config(overflow_recordings_dir=tmp_path / "explicit_hdd")
        assert cfg.overflow_recordings_dir == (tmp_path / "explicit_hdd").resolve()

    def test_overflow_dir_from_cli(self, tmp_path):
        parser = argparse.ArgumentParser()
        add_common_args(parser)
        args = parser.parse_args(["--overflow-dir", str(tmp_path / "cli_hdd")])
        cfg = config_from_args(args)
        assert cfg.overflow_recordings_dir == (tmp_path / "cli_hdd").resolve()


class TestConfigEnvVars:
    def test_pushover_from_env(self, monkeypatch):
        monkeypatch.setenv("PUSHOVER_TOKEN", "test_token")
        monkeypatch.setenv("PUSHOVER_USER", "test_user")
        cfg = Config()
        assert cfg.pushover_token == "test_token"
        assert cfg.pushover_user == "test_user"

    def test_pushover_explicit_overrides_env(self, monkeypatch):
        monkeypatch.setenv("PUSHOVER_TOKEN", "env_token")
        cfg = Config(pushover_token="explicit_token")
        assert cfg.pushover_token == "explicit_token"

    def test_data_dir_from_env(self, monkeypatch, tmp_path):
        monkeypatch.setenv("PARKING_DATA_DIR", str(tmp_path))
        cfg = Config()
        assert cfg.data_dir == tmp_path.resolve()
