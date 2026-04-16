"""Tests for parking.web — API endpoints and page rendering."""

import json
from datetime import datetime

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from parking.config import Config
from parking.db import Database
from parking.web.app import create_app


@pytest.fixture
def web_config(tmp_data_dir):
    """Config for web testing with populated DB."""
    config = Config(data_dir=tmp_data_dir)
    config.ensure_dirs()
    return config


@pytest.fixture
def web_db(web_config):
    """Database with sample detections and real image files."""
    db = Database(web_config.db_path)

    # Create some actual image files for frame/crop serving
    for i in range(5):
        ts = datetime(2026, 4, 1, 9 + i, 30, 0)
        cls = "parking_enforcement" if i == 0 else "car"
        conf = 0.87 if i == 0 else 0.72

        # Create real crop file
        crop = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        crop_rel = f"detections/crop_{i:03d}.jpg"
        crop_path = web_config.data_dir / crop_rel
        cv2.imwrite(str(crop_path), crop)

        # Create real frame file
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        frame_rel = f"detections/frame_{i:03d}.jpg"
        frame_path = web_config.data_dir / frame_rel
        cv2.imwrite(str(frame_path), frame)

        db.insert_detection(
            timestamp=ts,
            frame_path=crop_rel,
            crop_path=crop_rel,
            bbox=(100, 200, 250, 150),
            yolo_confidence=0.90,
            classifier_class=cls,
            classifier_confidence=conf,
        )

    # Label first 2
    db.update_label(1, "tp")
    db.update_label(2, "fp")

    return db


@pytest.fixture
def client(web_config, web_db):
    """FastAPI test client with populated data."""
    app = create_app(config=web_config)
    return TestClient(app)


# ─── API: Status ────────────────────────────────────────────────────


class TestStatusAPI:
    def test_status_endpoint(self, client):
        resp = client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert "processes" in data
        assert "database" in data
        assert "disk" in data
        assert data["database"]["total_detections"] == 5

    def test_status_processes(self, client):
        data = client.get("/api/status").json()
        for name in ["recorder", "detector", "analyzer"]:
            assert name in data["processes"]
            assert data["processes"][name]["stale"] is True  # No heartbeats written


# ─── API: Detections ────────────────────────────────────────────────


class TestDetectionsAPI:
    def test_list_all(self, client):
        resp = client.get("/api/detections")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 5
        assert len(data["detections"]) == 5
        assert data["page"] == 1

    def test_list_with_pagination(self, client):
        resp = client.get("/api/detections?page=1&page_size=2")
        data = resp.json()
        assert len(data["detections"]) == 2
        assert data["total"] == 5
        assert data["page_size"] == 2

    def test_filter_unlabeled(self, client):
        resp = client.get("/api/detections?label=unlabeled")
        data = resp.json()
        assert data["total"] == 3  # 5 total - 2 labeled
        for det in data["detections"]:
            assert det["label"] is None

    def test_filter_by_label(self, client):
        resp = client.get("/api/detections?label=tp")
        data = resp.json()
        assert data["total"] == 1
        assert data["detections"][0]["label"] == "tp"

    def test_get_single(self, client):
        resp = client.get("/api/detections/1")
        assert resp.status_code == 200
        det = resp.json()
        assert det["id"] == 1

    def test_get_nonexistent(self, client):
        resp = client.get("/api/detections/999")
        assert resp.status_code == 404

    def test_update_label(self, client):
        resp = client.patch("/api/detections/3", json={"label": "tp"})
        assert resp.status_code == 200
        assert resp.json()["label"] == "tp"

        # Verify persisted
        det = client.get("/api/detections/3").json()
        assert det["label"] == "tp"
        assert det["labeled_at"] is not None

    def test_update_label_invalid(self, client):
        resp = client.patch("/api/detections/1", json={"label": "invalid"})
        assert resp.status_code == 400

    def test_bulk_label(self, client):
        resp = client.post("/api/detections/bulk-label", json={"ids": [3, 4, 5], "label": "fp"})
        assert resp.status_code == 200
        assert resp.json()["updated"] == 3

    def test_serve_crop(self, client):
        resp = client.get("/api/detections/1/crop")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/jpeg"
        assert len(resp.content) > 100

    def test_serve_frame(self, client):
        resp = client.get("/api/detections/1/frame")
        assert resp.status_code == 200

    def test_serve_missing_file(self, client, web_config):
        # Insert a detection with a non-existent file
        db = Database(web_config.db_path)
        db.insert_detection(
            timestamp=datetime(2026, 4, 1, 12, 0),
            frame_path="nonexistent.jpg",
            crop_path="nonexistent.jpg",
        )
        resp = client.get(f"/api/detections/6/crop")
        assert resp.status_code == 404


# ─── API: Training Data ────────────────────────────────────────────


class TestTrainingAPI:
    def test_stats(self, client):
        resp = client.get("/api/training/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_crops"] == 5
        assert "parking_enforcement" in data["class_distribution"]

    def test_download_zip(self, client):
        resp = client.get("/api/training/download")
        assert resp.status_code == 200
        assert "application/zip" in resp.headers["content-type"]
        assert len(resp.content) > 0


# ─── API: Analysis ──────────────────────────────────────────────────


class TestAnalysisAPI:
    def test_analysis_data(self, client):
        resp = client.get("/api/analysis/data")
        assert resp.status_code == 200
        data = resp.json()
        assert "heatmap" in data
        assert len(data["heatmap"]) == 24
        assert len(data["heatmap"][0]) == 7
        assert "histogram" in data
        assert "timeline" in data
        assert "stats" in data


# ─── API: Settings ──────────────────────────────────────────────────


class TestSettingsAPI:
    def test_get_settings(self, client):
        resp = client.get("/api/settings")
        assert resp.status_code == 200
        data = resp.json()
        assert "classifier_confidence_threshold" in data
        assert "alert_cooldown_seconds" in data

    def test_update_settings(self, client):
        resp = client.put("/api/settings", json={
            "classifier_confidence_threshold": 0.7,
            "alert_cooldown_seconds": 120,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["classifier_confidence_threshold"] == 0.7
        assert data["alert_cooldown_seconds"] == 120

    def test_update_invalid_threshold(self, client):
        resp = client.put("/api/settings", json={
            "classifier_confidence_threshold": 2.0,
        })
        assert resp.status_code == 400


# ─── Page Rendering ─────────────────────────────────────────────────


class TestPageRendering:
    def test_dashboard_renders(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "Dashboard" in resp.text

    def test_detections_list_renders(self, client):
        resp = client.get("/detections")
        assert resp.status_code == 200
        assert "Detections" in resp.text
        assert "5 total" in resp.text

    def test_detections_list_filters(self, client):
        resp = client.get("/detections?label=unlabeled")
        assert resp.status_code == 200

    def test_detection_detail_renders(self, client):
        resp = client.get("/detections/1")
        assert resp.status_code == 200
        assert "Detection #1" in resp.text
        assert "TP (t)" in resp.text  # Label button

    def test_detection_detail_404(self, client):
        resp = client.get("/detections/999")
        assert resp.status_code == 404

    def test_training_page_renders(self, client):
        resp = client.get("/training")
        assert resp.status_code == 200
        assert "Training Data" in resp.text

    def test_analysis_page_renders(self, client):
        resp = client.get("/analysis")
        assert resp.status_code == 200
        assert "Analysis" in resp.text

    def test_settings_page_renders(self, client):
        resp = client.get("/settings")
        assert resp.status_code == 200
        assert "Settings" in resp.text
