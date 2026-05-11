"""Classify queue representatives with a local VLM (Llama 3.2 11B Vision via Ollama).

Pipeline:

  1. Read representative rows from a queue.csv (any colour or queue).
  2. For each rep (up to ``--limit``), POST the crop to the local Ollama
     server with a structured prompt asking whether the image shows a
     UCSD parking-enforcement vehicle.
  3. Parse the JSON response: ``is_enforcement``, ``confidence``,
     ``features_seen``, ``evidence``.
  4. Sort by confidence (true positives first), bin into tiers, copy
     thumbnails into per-tier dirs and emit a CSV + HTML grid.

Why a VLM here: with only one reference image, similarity-based
ranking (DINOv2) collapses to "shape match" and surfaces non-blue
SUVs. A VLM can reason about *features* — rooftop sensor pod, "UC
San Diego" branding, "CA EXEMPT" plate, fleet ID — independent of
shape similarity to a single reference.

Requires:
  * Ollama running on http://localhost:11434
  * ``llama3.2-vision:11b`` model pulled (~7.9 GB)

Usage:
    python scripts/vlm_classify.py
    python scripts/vlm_classify.py --queue data/review/queue_blue/queue.csv --limit 1000
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import requests

_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger("vlm_classify")

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2-vision:11b"

# Description-only prompt: the VLM is NOT told what the target is. It is
# only asked to describe what is actually visible — body colour, vehicle
# type, what's on the roof, any readable text. Whether a crop matches the
# UCSD enforcement criteria is then derived in Python from those fields.
# This avoids the confirmation-bias failure mode where a target-named
# prompt makes the VLM hallucinate features that aren't there.
PROMPT = """You are examining a single image of a vehicle from a parking-lot camera. Your job is to describe ONLY what is actually visible in the image. Do not guess, do not infer, do not extrapolate. If you cannot see something clearly, say you cannot see it.

Answer in JSON. Schema:
{
  "body_color": "primary visible body colour (one of: white, off-white, silver, grey, dark-grey, black, red, blue, light-blue, green, yellow, beige, brown, other, unclear)",
  "vehicle_type": "best guess of body style (one of: sedan, hatchback, suv, crossover, pickup, van, minivan, motorcycle, other, unclear)",
  "roof_visible": true|false,
  "rooftop_equipment": "if the roof is in frame: describe what is on it. Examples: 'empty', 'roof rails', 'short antenna', 'small box mounted above windshield', 'large rack', 'lights'. If you cannot see the roof clearly, say 'roof_not_clear'. Do not invent equipment that is not visible.",
  "readable_text_on_body": "any text you can SHARPLY READ on the vehicle body. Quote the exact characters. If no text is readable, write 'none'. Do NOT guess what the text says based on shape; only report what you can actually read character-by-character.",
  "license_plate_visible": true|false,
  "license_plate_text": "exact characters readable on the licence plate, or 'unreadable' if not. Do not invent.",
  "image_quality": "one of: clear, slightly_blurry, blurry, very_blurry"
}

Rules:
- Report ONLY what is actually visible at the image resolution.
- 'rooftop_equipment' must describe what you SEE — not what you'd expect.
- 'readable_text_on_body' must be characters you can resolve, not guesses based on shape, colour, or context.
- If a field is uncertain, use 'unclear' / 'unreadable' / 'roof_not_clear'. False details are worse than honest uncertainty.
"""


@dataclass
class VlmResult:
    """Structured description from the VLM plus a Python-derived
    is_enforcement flag and confidence. The VLM only describes; we
    classify."""
    is_enforcement: bool
    confidence: float
    features_seen: list[str]
    evidence: str
    raw: str
    # Verbatim VLM-reported fields — useful for auditing why a crop
    # was or wasn't flagged.
    body_color: str = ""
    vehicle_type: str = ""
    rooftop_equipment: str = ""
    readable_text_on_body: str = ""
    license_plate_text: str = ""
    image_quality: str = ""
    error: str | None = None


# Phrases that, when the VLM reports them in ``rooftop_equipment``, count
# as a roof sensor pod / LPR hardware — i.e. an enforcement signature.
ROOFTOP_POD_KEYWORDS = (
    "small box", "box mounted", "sensor pod", "sensor", "lpr", "camera pod",
    "camera mounted", "lump", "mount above windshield", "mounted above",
    "small white box", "white box", "small grey box", "grey box",
    "equipment", "module", "pod",
)
# These mean "no pod" or "ambiguous" — must NOT match for a positive.
ROOFTOP_POD_NEGATIVES = (
    "empty", "roof rails", "rails", "antenna", "lights only", "rack",
    "roof_not_clear", "not visible",
)


def _derive_features(parsed: dict) -> tuple[bool, float, list[str], str]:
    """Given the VLM's structured description, derive (is_enforcement,
    confidence, features_seen, evidence). Pure post-processing, no
    suggestion to the model."""
    rooftop = (parsed.get("rooftop_equipment") or "").lower().strip()
    body_text = (parsed.get("readable_text_on_body") or "").lower().strip()
    plate = (parsed.get("license_plate_text") or "").lower().strip()
    body_color = (parsed.get("body_color") or "").lower().strip()
    image_quality = (parsed.get("image_quality") or "").lower().strip()

    # Classification: which signatures are actually present?
    features: list[str] = []
    pos_matches = any(kw in rooftop for kw in ROOFTOP_POD_KEYWORDS)
    neg_matches = any(kw in rooftop for kw in ROOFTOP_POD_NEGATIVES)
    has_pod = pos_matches and not neg_matches
    if has_pod:
        features.append("rooftop_sensor_pod")
    has_ucsd = ("uc san diego" in body_text or "ucsd" in body_text
                or "san diego" in body_text)
    if has_ucsd:
        features.append("ucsd_branding")
    has_exempt = "exempt" in plate or "ca exempt" in plate
    if has_exempt:
        features.append("ca_exempt_plate")
    # Fleet IDs — long digit sequences in body text
    import re
    digits = re.search(r"\d{4,}", body_text)
    if digits:
        features.append("fleet_id_number")
    # Supporting cues (don't drive classification but logged for context)
    if body_color in ("blue", "light-blue"):
        features.append("blue_body")
    if (parsed.get("vehicle_type") or "").lower() in ("suv", "crossover"):
        features.append("compact_suv_shape")

    # Enforcement = any of the four PRIMARY signatures
    primary = {"rooftop_sensor_pod", "ucsd_branding",
               "ca_exempt_plate", "fleet_id_number"}
    is_enforcement = any(f in primary for f in features)

    # Confidence: derived heuristically. More signatures → higher confidence;
    # quality penalty for blurry crops; cap at 0.95 since we never have
    # ground truth.
    primary_count = sum(1 for f in features if f in primary)
    if primary_count == 0:
        confidence = 0.0
    elif primary_count >= 2:
        confidence = 0.9
    else:
        confidence = 0.7
    if image_quality in ("blurry", "very_blurry"):
        confidence *= 0.6
    elif image_quality == "slightly_blurry":
        confidence *= 0.85

    # Build a short evidence string from VLM's own description
    bits: list[str] = []
    if rooftop and rooftop != "empty":
        bits.append(f"roof:{rooftop[:40]}")
    if body_text and body_text != "none":
        bits.append(f"text:{body_text[:30]}")
    if plate and plate not in ("unreadable", ""):
        bits.append(f"plate:{plate[:15]}")
    evidence = "; ".join(bits)[:200] or f"{body_color} {parsed.get('vehicle_type','')}"

    return is_enforcement, round(confidence, 3), features, evidence


def classify_one(
    jpg_path: Path,
    ollama_url: str,
    model: str,
    timeout: int = 120,
    max_retries: int = 3,
) -> VlmResult:
    """Send one image to Ollama and parse the JSON response.

    Retries transient HTTP and JSON-parse errors up to ``max_retries`` times
    with a brief backoff. Ollama occasionally returns a truncated response
    or 5xx during GPU-pressure moments; a fresh request usually succeeds.
    """
    try:
        with jpg_path.open("rb") as f:
            b64 = base64.b64encode(f.read()).decode()
    except OSError as e:
        return VlmResult(False, 0.0, [], "", "", f"read_error: {e}")

    payload = {
        "model": model,
        "prompt": PROMPT,
        "images": [b64],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.1,   # consistent classification
            "num_predict": 256,   # generous headroom for the JSON output
        },
    }

    last_error = ""
    last_text = ""
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.post(ollama_url, json=payload, timeout=timeout)
            r.raise_for_status()
        except requests.exceptions.RequestException as e:
            last_error = f"http_error(attempt {attempt}): {e}"
            time.sleep(min(attempt * 0.5, 2.0))
            continue

        try:
            data = r.json()
            last_text = data.get("response", "")
            parsed = json.loads(last_text)
        except (ValueError, KeyError) as e:
            last_error = f"parse_error(attempt {attempt}): {e}"
            time.sleep(min(attempt * 0.5, 2.0))
            continue

        is_enf, confidence, features, evidence = _derive_features(parsed)
        return VlmResult(
            is_enforcement=is_enf,
            confidence=confidence,
            features_seen=features,
            evidence=evidence,
            raw=last_text,
            body_color=str(parsed.get("body_color") or "")[:50],
            vehicle_type=str(parsed.get("vehicle_type") or "")[:50],
            rooftop_equipment=str(parsed.get("rooftop_equipment") or "")[:200],
            readable_text_on_body=str(parsed.get("readable_text_on_body") or "")[:200],
            license_plate_text=str(parsed.get("license_plate_text") or "")[:50],
            image_quality=str(parsed.get("image_quality") or "")[:30],
        )

    return VlmResult(False, 0.0, [], "", last_text, error=last_error)


def _read_top_reps(queue_csv: Path, limit: int | None) -> list[dict]:
    """Read top-N representative rows from the input queue.csv (already
    priority-ordered by build_review_queue.py)."""
    rows: list[dict] = []
    with queue_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("is_representative") == "True":
                rows.append(r)
                if limit and len(rows) >= limit:
                    break
    return rows


def _assign_tier(is_enf: bool, confidence: float) -> str:
    if not is_enf:
        return "tier_3_negative"
    if confidence >= 0.7:
        return "tier_1_high_conf"
    if confidence >= 0.4:
        return "tier_2_low_conf"
    return "tier_3_negative"


def _write_csv(rows: list[dict], out: Path) -> None:
    fields = [
        "rank", "vlm_confidence", "vlm_is_enforcement", "tier",
        "vlm_features", "vlm_evidence",
        # Verbatim VLM-reported description (auditable)
        "vlm_body_color", "vlm_vehicle_type", "vlm_rooftop_equipment",
        "vlm_readable_text", "vlm_plate_text", "vlm_image_quality",
        "vlm_error",
        "color_field_value", "yolo_confidence", "class_name",
        "cluster_id", "cluster_size",
        "timestamp", "bbox", "path", "sidecar",
    ]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def _copy_tiers(rows: list[dict], queue_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        tier = r["tier"]
        if tier == "tier_3_negative":
            continue  # don't copy negatives — too many
        tier_dir = queue_dir / tier
        tier_dir.mkdir(parents=True, exist_ok=True)
        src = Path(r["path"])
        if not src.exists():
            continue
        dst_name = f"{r['rank']:04d}__{src.name}"
        shutil.copy2(src, tier_dir / dst_name)
        side = Path(r["sidecar"])
        if side.exists():
            shutil.copy2(side, tier_dir / (dst_name[:-4] + ".json"))
        counts[tier] = counts.get(tier, 0) + 1
    return counts


def _write_html(rows: list[dict], queue_dir: Path, top: int = 200) -> None:
    """HTML grid showing positives first, with VLM evidence on hover."""
    queue_dir.mkdir(parents=True, exist_ok=True)
    html_path = queue_dir / "index.html"
    items = []
    seen = 0
    for r in rows:
        if seen >= top:
            break
        if r["tier"] == "tier_3_negative":
            continue
        seen += 1
        rel = Path(r["path"]).resolve()
        try:
            rel = rel.relative_to(html_path.parent.resolve())
        except ValueError:
            try:
                rel = Path("..") / rel.relative_to(html_path.parent.parent.resolve())
            except ValueError:
                pass
        href = rel.as_posix() if isinstance(rel, Path) else str(rel)
        rank = r["rank"]
        conf = float(r.get("vlm_confidence", 0.0) or 0.0)
        feats = r.get("vlm_features", "") or ""
        evidence = (r.get("vlm_evidence", "") or "").replace("'", "&#39;")
        cs = int(r.get("cluster_size", 1) or 1)
        cs_badge = f"<span class='cs'>x{cs}</span>" if cs > 1 else ""
        items.append(
            f"<a class='cell' href='{href}' target='_blank' "
            f"title='rank {rank} | conf {conf:.2f} | features: {feats} | {evidence}'>"
            f"<img loading='lazy' src='{href}'>"
            f"<div class='meta'>#{rank} v{conf:.2f}{cs_badge}</div>"
            f"<div class='ev'>{evidence[:80]}</div></a>"
        )
    html = f"""<!doctype html>
<html><head><meta charset='utf-8'><title>VLM enforcement classification</title>
<style>
  body {{ background:#111; color:#ddd; font-family:system-ui,sans-serif;
         margin:0; padding:8px; }}
  h1 {{ font-size:14px; margin:4px 8px; color:#aaa; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr));
           gap:6px; }}
  .cell {{ background:#1a1a1a; padding:4px; border-radius:4px;
          text-decoration:none; color:#bbb; }}
  .cell img {{ width:100%; height:140px; object-fit:cover; border-radius:3px; }}
  .meta {{ font-size:11px; padding:3px 0 0 0; }}
  .ev {{ font-size:10px; color:#888; padding:2px 0 0 0; height:30px;
        overflow:hidden; line-height:1.1; }}
  .cs {{ background:#553; padding:1px 5px; border-radius:3px;
        margin-left:4px; color:#fc6; }}
</style></head><body>
<h1>VLM-classified positives — top {seen} by confidence. Hover for evidence; click for full crop.</h1>
<div class='grid'>
{''.join(items)}
</div></body></html>"""
    html_path.write_text(html, encoding="utf-8")
    logger.info("Wrote %s (%d positive thumbs)", html_path, seen)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path,
                        default=_ROOT / "data" / "review" / "queue_blue" / "queue.csv")
    parser.add_argument("--out-dir", type=Path,
                        default=_ROOT / "data" / "review" / "queue_vlm")
    parser.add_argument("--limit", type=int, default=1000,
                        help="Max reps to classify (top-N from queue.csv)")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout", type=int, default=120,
                        help="Seconds to wait for each VLM response")
    parser.add_argument("--no-tiers", action="store_true")
    parser.add_argument("--top-html", type=int, default=200)
    parser.add_argument("--checkpoint-every", type=int, default=50,
                        help="Write CSV+log every N classifications")
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent in-flight classifier requests. "
                             "Ollama default OLLAMA_NUM_PARALLEL is 4; "
                             "raising this beyond that won't help. Lower to "
                             "1 if you see OOM or instability.")
    parser.add_argument("--resume", action="store_true",
                        help="Read existing queue.csv in --out-dir; skip rows "
                             "already classified without error and only "
                             "(re-)process missing or errored rows.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if not args.queue.exists():
        logger.error("Queue CSV not found: %s", args.queue)
        return 2

    # Probe Ollama
    try:
        r = requests.get(args.ollama_url.rsplit("/api/", 1)[0] + "/api/tags",
                         timeout=10)
        r.raise_for_status()
        models = [m.get("name") for m in r.json().get("models", [])]
        logger.info("Ollama reachable; models: %s", models)
        if args.model not in models and args.model.split(":")[0] not in [
            (m or "").split(":")[0] for m in models
        ]:
            logger.warning("Model %s not in pulled list — first request may "
                           "block while it pulls.", args.model)
    except Exception as e:
        logger.error("Ollama not reachable at %s: %s", args.ollama_url, e)
        return 3

    reps = _read_top_reps(args.queue, args.limit)
    logger.info("Loaded %d reps from %s", len(reps), args.queue)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "queue.csv"

    # Resume: load any existing classifications, keyed by crop path.
    cached: dict[str, dict] = {}
    if args.resume and csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("vlm_error"):
                    continue  # re-process errors
                if r.get("vlm_is_enforcement") in ("True", "False"):
                    cached[r["path"]] = r
        logger.info("Resume: %d existing classifications cached, %d to (re)process",
                    len(cached), len(reps) - len(cached))

    logger.info("Classifying with %s (timeout=%ds, retries=3)",
                args.model, args.timeout)

    # Pre-build the output list so threads can write results by index.
    # Cached rows go in directly; uncached slots are populated as workers
    # complete. This keeps the final order aligned with the input queue.
    out_rows: list[dict | None] = [None] * len(reps)
    todo_indices: list[int] = []
    for i, r in enumerate(reps):
        if r["path"] in cached:
            out_rows[i] = dict(cached[r["path"]])
        else:
            todo_indices.append(i)

    pos_count = sum(1 for v in cached.values()
                    if v.get("vlm_is_enforcement") == "True")
    err_count = 0
    t0 = time.time()
    completed = 0
    n_workers = max(1, args.workers)
    logger.info("Concurrency: %d worker thread(s); %d to process",
                n_workers, len(todo_indices))

    def _do(idx: int) -> tuple[int, dict]:
        r = reps[idx]
        res = classify_one(Path(r["path"]), args.ollama_url, args.model,
                           timeout=args.timeout)
        out = dict(r)
        out["vlm_is_enforcement"] = res.is_enforcement
        out["vlm_confidence"] = round(res.confidence, 3)
        out["vlm_features"] = ",".join(res.features_seen)
        out["vlm_evidence"] = res.evidence
        out["vlm_body_color"] = res.body_color
        out["vlm_vehicle_type"] = res.vehicle_type
        out["vlm_rooftop_equipment"] = res.rooftop_equipment
        out["vlm_readable_text"] = res.readable_text_on_body
        out["vlm_plate_text"] = res.license_plate_text
        out["vlm_image_quality"] = res.image_quality
        out["vlm_error"] = res.error or ""
        out["color_field_value"] = (
            r.get("blueness") or r.get("whiteness") or ""
        )
        return idx, out

    # ThreadPoolExecutor — classify_one is HTTP-bound, so threads release
    # the GIL during requests.post() and stagger nicely against Ollama's
    # internal concurrency.
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = [pool.submit(_do, idx) for idx in todo_indices]
        for fut in as_completed(futures):
            idx, out = fut.result()
            out_rows[idx] = out
            completed += 1
            if out["vlm_error"]:
                err_count += 1
            elif out["vlm_is_enforcement"]:
                pos_count += 1

            if completed > 0 and completed % args.checkpoint_every == 0:
                elapsed = time.time() - t0
                rate = completed / max(elapsed, 1e-6)
                remaining = len(todo_indices) - completed
                eta = remaining / max(rate, 1e-6)
                logger.info(
                    "  done %d/%d  pos=%d  err=%d  %.2fs/crop  ETA %.0fs  (%dw)",
                    completed, len(todo_indices),
                    pos_count, err_count,
                    elapsed / completed, eta, n_workers,
                )
                # Snapshot CSV — only the rows finished so far. The
                # remaining slots are skipped so partial results stay tidy.
                tmp_rows = [dict(o) for o in out_rows if o is not None]
                tmp_rows.sort(key=lambda x: (
                    not bool(x["vlm_is_enforcement"]),
                    -float(x.get("vlm_confidence") or 0.0),
                ))
                for j, tr in enumerate(tmp_rows, start=1):
                    tr["rank"] = j
                    tr["tier"] = _assign_tier(
                        bool(tr["vlm_is_enforcement"]),
                        float(tr.get("vlm_confidence") or 0.0),
                    )
                _write_csv(tmp_rows, csv_path)

    # Drop any leftover Nones (shouldn't happen — safety)
    out_rows = [o for o in out_rows if o is not None]

    # Final sort + tier assignment
    out_rows.sort(key=lambda x: (
        not bool(x["vlm_is_enforcement"]),
        -float(x.get("vlm_confidence") or 0.0),
    ))
    for j, r in enumerate(out_rows, start=1):
        r["rank"] = j
        r["tier"] = _assign_tier(
            bool(r["vlm_is_enforcement"]),
            float(r.get("vlm_confidence") or 0.0),
        )

    _write_csv(out_rows, csv_path)
    logger.info("Wrote %s", csv_path)

    tier_counts: dict[str, int] = {}
    for r in out_rows:
        tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1
    logger.info("Tier counts: %s", tier_counts)

    if not args.no_tiers:
        copied = _copy_tiers(out_rows, args.out_dir)
        logger.info("Copied per tier: %s", copied)

    _write_html(out_rows, args.out_dir, top=args.top_html)

    summary = {
        "queue_input": str(args.queue),
        "model": args.model,
        "limit": args.limit,
        "scored": len(out_rows),
        "errors": err_count,
        "positives": pos_count,
        "tier_counts": tier_counts,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Done in %.1fs. Summary: %s", time.time() - t0, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
