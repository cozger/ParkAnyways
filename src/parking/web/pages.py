"""HTML page routes — server-rendered Jinja2 templates."""

from pathlib import Path

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from parking.config import Config
from parking.db import Database

router = APIRouter()
_template_dir = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(_template_dir))


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse(request, "dashboard.html")


@router.get("/detections", response_class=HTMLResponse)
def detections_list(
    request: Request,
    label: str | None = None,
    classifier_class: str | None = None,
    page: int = Query(1, ge=1),
    config: Config = Depends(),
):
    db = Database(config.db_path)
    page_size = 20
    offset = (page - 1) * page_size
    detections = db.query_detections(
        label=label,
        classifier_class=classifier_class,
        limit=page_size,
        offset=offset,
    )
    total = db.count_detections(label=label, classifier_class=classifier_class)
    total_pages = max(1, (total + page_size - 1) // page_size)

    return templates.TemplateResponse(request, "detections_list.html", {
        "detections": detections,
        "total": total,
        "page": page,
        "total_pages": total_pages,
        "label_filter": label,
        "class_filter": classifier_class,
    })


@router.get("/detections/{detection_id}", response_class=HTMLResponse)
def detection_detail(request: Request, detection_id: int, config: Config = Depends()):
    db = Database(config.db_path)
    det = db.get_detection(detection_id)
    if det is None:
        return HTMLResponse("<h1>Detection not found</h1>", status_code=404)

    # Get prev/next IDs for navigation
    all_ids = [d["id"] for d in db.query_detections(limit=10000)]
    current_idx = all_ids.index(detection_id) if detection_id in all_ids else -1
    prev_id = all_ids[current_idx + 1] if current_idx + 1 < len(all_ids) else None
    next_id = all_ids[current_idx - 1] if current_idx > 0 else None

    return templates.TemplateResponse(request, "detection_detail.html", {
        "detection": det,
        "prev_id": prev_id,
        "next_id": next_id,
    })


@router.get("/training", response_class=HTMLResponse)
def training(request: Request, config: Config = Depends()):
    db = Database(config.db_path)
    total = db.count_detections()
    unlabeled = db.count_detections(label="unlabeled")
    dist = {}
    for cls in ["parking_enforcement", "car", "uncertain"]:
        dist[cls] = db.count_detections(classifier_class=cls)
    return templates.TemplateResponse(request, "training.html", {
        "total": total,
        "unlabeled": unlabeled,
        "distribution": dist,
    })


@router.get("/analysis", response_class=HTMLResponse)
def analysis(request: Request):
    return templates.TemplateResponse(request, "analysis.html")


@router.get("/settings", response_class=HTMLResponse)
def settings(request: Request):
    return templates.TemplateResponse(request, "settings.html")
