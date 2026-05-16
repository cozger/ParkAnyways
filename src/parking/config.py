"""Shared configuration for the parking enforcement detection system."""

import argparse
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


def _resolve_data_dir() -> Path:
    """Resolve the data directory, defaulting to ./data relative to project root."""
    env = os.environ.get("PARKING_DATA_DIR")
    if env:
        return Path(env).resolve()
    # Walk up from this file to find project root (where pyproject.toml lives)
    here = Path(__file__).resolve().parent
    for ancestor in [here, here.parent, here.parent.parent]:
        if (ancestor / "pyproject.toml").exists():
            return ancestor / "data"
    return Path.cwd() / "data"


@dataclass
class Config:
    """Central configuration. All paths are absolute after init."""

    # Paths
    data_dir: Path = field(default_factory=_resolve_data_dir)
    recordings_dir: Path | None = None
    review_frames_dir: Path | None = None
    review_crops_dir: Path | None = None
    detections_dir: Path | None = None
    analysis_dir: Path | None = None
    status_dir: Path | None = None
    db_path: Path | None = None
    model_path: Path | None = None

    # Overflow recording target (HDD). When primary disk free space drops below
    # ``overflow_min_free_gb``, new segments are written here instead.
    # None disables the feature entirely (existing single-disk behaviour).
    overflow_recordings_dir: Path | None = None
    overflow_min_free_gb: float = 20.0
    overflow_hysteresis_gb: float = 10.0

    # Camera
    camera_index: int = 1
    camera_width: int = 3840
    camera_height: int = 2160
    fps: float = 5.0
    segment_minutes: int = 15
    night_mode: bool = False
    camera_brightness: int | None = None
    camera_gain: int | None = None
    camera_backlight_compensation: int | None = None
    detect_in_recorder: bool = False

    # Encoder (libx264 intra-only, piped via ffmpeg subprocess)
    # crf=23 medium ≈ 26% smaller than MJPG at visually-transparent quality;
    # crf=20 slow squeezes ~14% more but uses ~3x the CPU.
    encoder_preset: str = "medium"
    encoder_crf: int = 23

    # Motion detection
    mog2_history: int = 30
    mog2_var_threshold: float = 16.0
    mog2_detect_shadows: bool = True
    min_contour_area: int = 20000
    mog2_warmup_frames: int = 120

    # Vehicle detection
    yolo_model: str = "yolov8s.pt"
    min_crop_size: int = 120
    max_crop_aspect_ratio: float = 3.0

    # Classifier
    classifier_input_size: int = 300
    classifier_confidence_threshold: float = 0.5

    # Tracker
    tracker_iou_weight: float = 0.6
    tracker_max_cost: float = 0.7
    tracker_max_missed: int = 5
    ema_decay: float = 0.3
    ema_confidence_gate: float = 0.4
    enforcement_score_threshold: float = 0.65
    enforcement_margin_threshold: float = 0.20
    min_observations: int = 3
    alert_cooldown_seconds: float = 60.0

    # Deduplication
    dedup_window_seconds: float = 30.0
    phash_hash_size: int = 16
    phash_threshold: int = 8
    blur_threshold: float = 50.0

    # Whiteness filter (stage-2 training data annotation)
    whiteness_sat_max: int = 40
    whiteness_val_min: int = 180
    whiteness_center_margin: float = 0.15
    whiteness_threshold_high: float = 0.15
    non_white_sample_rate: float = 0.3
    sort_crops_seed_salt: str = "parking"

    # Change-point detection
    changepoint_threshold: float = 0.7
    changepoint_min_baseline_days: int = 28
    changepoint_consecutive_days: int = 2

    # Notifications
    pushover_token: str = ""
    pushover_user: str = ""
    ntfy_topic: str = ""
    ntfy_server: str = "https://ntfy.sh"
    notify_min_interval: float = 300.0

    # Camera wedge recovery
    wedge_wait_seconds: float = 15.0

    # Web
    web_host: str = "0.0.0.0"
    web_port: int = 8080
    status_poll_interval: int = 5

    # Operating hours (processes sleep outside this window, weekdays only)
    operating_start_hour: int = 8   # 8 AM
    operating_end_hour: int = 19    # 7 PM
    operating_days: tuple = (0, 1, 2, 3, 4)  # Mon-Fri (Monday=0, Sunday=6)

    # Heartbeat
    heartbeat_interval: float = 10.0
    heartbeat_stale_threshold: float = 30.0

    def __post_init__(self):
        """Resolve derived paths from data_dir."""
        self.data_dir = Path(self.data_dir).resolve()
        self.recordings_dir = self.recordings_dir or self.data_dir / "recordings"
        self.review_frames_dir = self.review_frames_dir or self.data_dir / "review" / "frames"
        self.review_crops_dir = self.review_crops_dir or self.data_dir / "review" / "crops"
        self.detections_dir = self.detections_dir or self.data_dir / "detections"
        self.analysis_dir = self.analysis_dir or self.data_dir / "analysis"
        self.status_dir = self.status_dir or self.data_dir / "status"
        self.db_path = self.db_path or self.data_dir / "parking.db"

        # Overflow target: explicit constructor arg wins; otherwise env var; else None.
        if self.overflow_recordings_dir is None:
            env_overflow = os.environ.get("PARKING_OVERFLOW_DIR", "").strip()
            if env_overflow:
                self.overflow_recordings_dir = Path(env_overflow)
        if self.overflow_recordings_dir is not None:
            self.overflow_recordings_dir = Path(self.overflow_recordings_dir).resolve()

        # Load notification creds from env if not set
        if not self.pushover_token:
            self.pushover_token = os.environ.get("PUSHOVER_TOKEN", "")
        if not self.pushover_user:
            self.pushover_user = os.environ.get("PUSHOVER_USER", "")
        if not self.ntfy_topic:
            self.ntfy_topic = os.environ.get("PARKING_NTFY_TOPIC", "")

    def is_operating_hours(self) -> bool:
        """Return True if current time is within the configured operating window on a weekday."""
        now = datetime.now()
        if now.weekday() not in self.operating_days:
            return False
        return self.operating_start_hour <= now.hour < self.operating_end_hour

    def sleep_reason(self) -> str:
        """Return a human-readable reason why the system is sleeping."""
        now = datetime.now()
        if now.weekday() not in self.operating_days:
            return "sleeping (weekend)"
        return "sleeping (outside operating hours)"

    def ensure_dirs(self):
        """Create all data directories if they don't exist."""
        for d in [
            self.recordings_dir,
            self.review_frames_dir,
            self.review_crops_dir,
            self.detections_dir,
            self.analysis_dir,
            self.status_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add common CLI arguments shared across modules."""
    parser.add_argument("--data-dir", type=Path, help="Base data directory")
    parser.add_argument("--camera", type=int, help="Camera index")
    parser.add_argument("--fps", type=float, help="Frames per second")
    parser.add_argument("--db", type=Path, help="SQLite database path")
    parser.add_argument(
        "--overflow-dir",
        type=Path,
        help="Secondary recordings directory (HDD) for use when primary disk fills up",
    )


def config_from_args(args: argparse.Namespace) -> Config:
    """Build Config from parsed CLI arguments, applying only non-None overrides."""
    overrides = {}
    if getattr(args, "data_dir", None) is not None:
        overrides["data_dir"] = args.data_dir
    if getattr(args, "camera", None) is not None:
        overrides["camera_index"] = args.camera
    if getattr(args, "fps", None) is not None:
        overrides["fps"] = args.fps
    if getattr(args, "db", None) is not None:
        overrides["db_path"] = args.db
    if getattr(args, "overflow_dir", None) is not None:
        overrides["overflow_recordings_dir"] = args.overflow_dir
    return Config(**overrides)
