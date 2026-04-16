"""Pydantic schemas for API request/response validation."""

from datetime import datetime

from pydantic import BaseModel


class DetectionOut(BaseModel):
    id: int
    timestamp: str
    frame_path: str
    crop_path: str
    bbox_x: int | None = None
    bbox_y: int | None = None
    bbox_w: int | None = None
    bbox_h: int | None = None
    yolo_confidence: float | None = None
    classifier_class: str | None = None
    classifier_confidence: float | None = None
    num_confirming_frames: int | None = None
    label: str | None = None
    labeled_at: str | None = None
    day_of_week: str | None = None
    hour: int | None = None
    minute: int | None = None


class DetectionList(BaseModel):
    detections: list[DetectionOut]
    total: int
    page: int
    page_size: int


class LabelUpdate(BaseModel):
    label: str  # "tp", "fp", "uncertain"


class BulkLabelUpdate(BaseModel):
    ids: list[int]
    label: str


class ProcessStatus(BaseModel):
    name: str
    status: str
    pid: int | None = None
    last_heartbeat: str | None = None
    stale: bool = True
    details: dict = {}


class SystemStatus(BaseModel):
    processes: dict[str, ProcessStatus]
    database: dict
    disk: dict


class TrainingStats(BaseModel):
    total_crops: int
    class_distribution: dict[str, int]
    labeled_count: int
    unlabeled_count: int


class AnalysisData(BaseModel):
    heatmap: list[list[float]]  # 24x7
    histogram: dict[int, int]  # hour -> count
    timeline: list[dict]  # [{date, hour}, ...]
    stats: dict


class SettingsOut(BaseModel):
    classifier_confidence_threshold: float
    alert_cooldown_seconds: float
    pushover_configured: bool
    web_port: int


class SettingsUpdate(BaseModel):
    classifier_confidence_threshold: float | None = None
    alert_cooldown_seconds: float | None = None
