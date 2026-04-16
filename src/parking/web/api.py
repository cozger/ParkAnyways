"""JSON API endpoints — detections CRUD, health, training data, analysis, settings."""

import io
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse

from parking.analyze import compute_stats, generate_heatmap_data
from parking.config import Config
from parking.db import Database
from parking.heartbeat import Heartbeat

from .models import (
    AnalysisData,
    BulkLabelUpdate,
    DetectionList,
    DetectionOut,
    LabelUpdate,
    ProcessStatus,
    SettingsOut,
    SettingsUpdate,
    SystemStatus,
    TrainingStats,
)

router = APIRouter()


def get_db(config: Config = Depends()) -> Database:
    """Dependency: get the shared Database instance."""
    return Database(config.db_path)


# ─── Status ─────────────────────────────────────────────────────────


@router.get("/api/status")
def get_status(config: Config = Depends()) -> SystemStatus:
    processes = {}
    for name in ["recorder", "detector", "analyzer"]:
        hb_path = config.status_dir / f"{name}.json"
        hb_data = Heartbeat.read(hb_path)
        if hb_data:
            processes[name] = ProcessStatus(
                name=name,
                status=hb_data.get("status", "unknown"),
                pid=hb_data.get("pid"),
                last_heartbeat=hb_data.get("last_heartbeat"),
                stale=Heartbeat.is_stale(hb_data, config.heartbeat_stale_threshold),
                details={
                    k: v for k, v in hb_data.items()
                    if k not in ("name", "pid", "status", "last_heartbeat")
                },
            )
        else:
            processes[name] = ProcessStatus(name=name, status="not running", stale=True)

    db = Database(config.db_path)
    total = db.count_detections()
    unlabeled = db.count_detections(label="unlabeled")

    # Disk info
    try:
        disk = psutil.disk_usage(str(config.data_dir))
        disk_info = {"free_gb": round(disk.free / (1024**3), 1), "percent_used": disk.percent}
    except Exception:
        disk_info = {}

    return SystemStatus(
        processes=processes,
        database={"total_detections": total, "unlabeled": unlabeled},
        disk=disk_info,
    )


# ─── Detections ─────────────────────────────────────────────────────


@router.get("/api/detections")
def list_detections(
    label: str | None = None,
    classifier_class: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    min_confidence: float | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    config: Config = Depends(),
) -> DetectionList:
    db = Database(config.db_path)
    offset = (page - 1) * page_size
    detections = db.query_detections(
        label=label,
        classifier_class=classifier_class,
        date_from=date_from,
        date_to=date_to,
        min_confidence=min_confidence,
        limit=page_size,
        offset=offset,
    )
    total = db.count_detections(
        label=label,
        classifier_class=classifier_class,
        date_from=date_from,
        date_to=date_to,
    )
    return DetectionList(
        detections=[DetectionOut(**d) for d in detections],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/api/detections/{detection_id}")
def get_detection(detection_id: int, config: Config = Depends()) -> DetectionOut:
    db = Database(config.db_path)
    det = db.get_detection(detection_id)
    if det is None:
        raise HTTPException(404, "Detection not found")
    return DetectionOut(**det)


@router.patch("/api/detections/{detection_id}")
def update_label(detection_id: int, body: LabelUpdate, config: Config = Depends()) -> dict:
    db = Database(config.db_path)
    if body.label not in ("tp", "fp", "uncertain"):
        raise HTTPException(400, "Label must be 'tp', 'fp', or 'uncertain'")
    if not db.update_label(detection_id, body.label):
        raise HTTPException(404, "Detection not found")
    return {"status": "ok", "id": detection_id, "label": body.label}


@router.post("/api/detections/bulk-label")
def bulk_label(body: BulkLabelUpdate, config: Config = Depends()) -> dict:
    if body.label not in ("tp", "fp", "uncertain"):
        raise HTTPException(400, "Label must be 'tp', 'fp', or 'uncertain'")
    db = Database(config.db_path)
    count = db.bulk_update_labels(body.ids, body.label)
    return {"status": "ok", "updated": count}


@router.get("/api/detections/{detection_id}/frame")
def get_frame(detection_id: int, config: Config = Depends()) -> FileResponse:
    db = Database(config.db_path)
    det = db.get_detection(detection_id)
    if det is None:
        raise HTTPException(404, "Detection not found")
    frame_path = config.data_dir / det["frame_path"]
    if not frame_path.exists():
        raise HTTPException(404, "Frame file not found")
    return FileResponse(str(frame_path), media_type="image/jpeg")


@router.get("/api/detections/{detection_id}/crop")
def get_crop(detection_id: int, config: Config = Depends()) -> FileResponse:
    db = Database(config.db_path)
    det = db.get_detection(detection_id)
    if det is None:
        raise HTTPException(404, "Detection not found")
    crop_path = config.data_dir / det["crop_path"]
    if not crop_path.exists():
        raise HTTPException(404, "Crop file not found")
    return FileResponse(str(crop_path), media_type="image/jpeg")


# ─── Training Data ──────────────────────────────────────────────────


@router.get("/api/training/stats")
def training_stats(config: Config = Depends()) -> TrainingStats:
    db = Database(config.db_path)
    total = db.count_detections()
    labeled = total - db.count_detections(label="unlabeled")
    # Class distribution from labeled detections
    dist = {}
    for cls in ["parking_enforcement", "car", "uncertain"]:
        dist[cls] = db.count_detections(classifier_class=cls)
    return TrainingStats(
        total_crops=total,
        class_distribution=dist,
        labeled_count=labeled,
        unlabeled_count=total - labeled,
    )


@router.get("/api/training/download")
def download_training_data(
    label: str | None = None,
    classifier_class: str | None = None,
    config: Config = Depends(),
) -> StreamingResponse:
    db = Database(config.db_path)
    detections = db.query_detections(label=label, classifier_class=classifier_class, limit=10000)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for det in detections:
            crop_path = config.data_dir / det["crop_path"]
            if crop_path.exists():
                cls = det.get("classifier_class") or "unknown"
                arcname = f"{cls}/{crop_path.name}"
                zf.write(crop_path, arcname)

    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=training_crops.zip"},
    )


# ─── Analysis ───────────────────────────────────────────────────────


@router.get("/api/analysis/data")
def analysis_data(config: Config = Depends()) -> AnalysisData:
    db = Database(config.db_path)
    detections = db.get_detections_for_analysis()
    stats = compute_stats(detections)
    heatmap = generate_heatmap_data(detections).tolist()

    # Histogram
    from collections import Counter
    hour_counts = Counter(d["hour"] for d in detections)
    histogram = {h: hour_counts.get(h, 0) for h in range(24)}

    # Timeline
    timeline = [
        {"date": d["timestamp"][:10], "hour": d["hour"] + (d.get("minute", 0) or 0) / 60.0}
        for d in detections
    ]

    return AnalysisData(
        heatmap=heatmap,
        histogram=histogram,
        timeline=timeline,
        stats=stats,
    )


# ─── Settings ───────────────────────────────────────────────────────


@router.get("/api/settings")
def get_settings(config: Config = Depends()) -> SettingsOut:
    return SettingsOut(
        classifier_confidence_threshold=config.classifier_confidence_threshold,
        alert_cooldown_seconds=config.alert_cooldown_seconds,
        pushover_configured=bool(config.pushover_token and config.pushover_user),
        web_port=config.web_port,
    )


@router.put("/api/settings")
def update_settings(body: SettingsUpdate, config: Config = Depends()) -> SettingsOut:
    if body.classifier_confidence_threshold is not None:
        if not 0 < body.classifier_confidence_threshold <= 1:
            raise HTTPException(400, "Confidence threshold must be between 0 and 1")
        config.classifier_confidence_threshold = body.classifier_confidence_threshold
    if body.alert_cooldown_seconds is not None:
        if body.alert_cooldown_seconds < 0:
            raise HTTPException(400, "Cooldown must be non-negative")
        config.alert_cooldown_seconds = body.alert_cooldown_seconds
    return get_settings(config)
