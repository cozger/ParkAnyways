"""Stage-2 appearance check for dwell-near-vehicle candidates.

Pipeline:

  1. Read per-window dwell CSVs produced by scan_dwell_near_vehicles.py.
  2. Filter to candidates with ``dwell >= --min-dwell`` AND
     ``position_std_px >= --min-position-std`` (the second gate kills
     YOLO false positives that detected a static building corner /
     railing / awning as a person).
  3. For each surviving chain, sample ``--n-crops`` person crops
     uniformly across its time range (across all member fragments).
  4. Send each crop to a local VLM (Llama 3.2 11B Vision via Ollama)
     with a *description-only* prompt that asks what the person is
     wearing and holding. The VLM is NOT asked "is this an officer?"
     to prevent prompt-induced confirmation bias.
  5. Derive a per-crop officer-likelihood verdict from the parsed
     description and aggregate across the chain's crops.

Output:
  data/review/dwell_scan/officer_check.csv     — per-chain summary
  data/review/dwell_scan/officer_check_raw.jsonl — per-crop VLM responses

Concurrency:
  Ollama vision endpoints corrupt output under concurrent requests
  (see reference_ollama_vision_concurrency memory). Default workers=1.
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("vlm_officer")

DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2-vision:11b"

PROMPT = """You are examining a single image cropped from a parking-lot security camera. The image shows a person who is typically 100-200 pixels tall. Your job is to describe ONLY what is actually visible. Do not guess based on context. If you cannot see something, say so honestly — false details are worse than honest uncertainty.

Answer in JSON. Schema:
{
  "person_visible": true|false,
  "upper_body_color": "primary visible colour of the torso/shirt/jacket (e.g. 'lime-yellow', 'orange', 'navy-blue', 'dark-blue', 'white', 'red', 'maroon', 'black', 'tan', 'grey', 'multiple', 'unclear')",
  "wearing_high_vis_vest": true|false,
  "vest_color": "if a high-vis vest is visible, its colour. Else 'n/a'.",
  "wearing_uniform": true|false,
  "uniform_description": "brief description of any uniform/work-attire features (e.g. 'dark blue uniform with badge', 'plain dark clothing', 'badge visible'). Else 'n/a'.",
  "holding_item": "what they appear to hold, if anything (one of: 'clipboard', 'paper', 'notebook', 'phone', 'handheld device', 'bag', 'nothing visible', 'unclear')",
  "image_quality": "one of: clear, slightly_blurry, blurry, very_blurry",
  "scene_note": "1 short sentence on what the person is doing if visible (e.g. 'standing next to a car', 'walking past', 'bending down at a car', 'loading items', 'unclear')."
}

Rules:
- Report ONLY what is visible. Never infer 'parking enforcement officer' or any role from context.
- High-vis vest = saturated lime-yellow OR orange reflective garment covering torso. Not just any bright shirt.
- 'wearing_uniform' applies only if you see uniform features (consistent dark clothing with badge, matching pants+shirt suggesting work attire). A plain T-shirt and jeans is not a uniform.
- Be honest about quality: blurry crops should have low-confidence fields.
"""

OFFICER_HOLDING = {"clipboard", "paper", "notebook", "handheld device"}
OFFICER_VEST_COLORS = {"yellow", "lime", "lime-yellow", "orange", "neon"}


@dataclass
class CropResult:
    crop_path: str
    person_visible: bool = False
    upper_body_color: str = ""
    wearing_high_vis_vest: bool = False
    vest_color: str = ""
    wearing_uniform: bool = False
    uniform_description: str = ""
    holding_item: str = ""
    image_quality: str = ""
    scene_note: str = ""
    raw: str = ""
    error: str | None = None

    def is_vest_hit(self) -> bool:
        return self.wearing_high_vis_vest and any(
            c in (self.vest_color or "").lower() for c in OFFICER_VEST_COLORS
        )

    def is_holding_hit(self) -> bool:
        h = (self.holding_item or "").lower()
        return any(k in h for k in OFFICER_HOLDING)

    def is_uniform_hit(self) -> bool:
        u = (self.uniform_description or "").lower()
        # Plain "n/a" / "none" => not a hit; require some description content.
        if not self.wearing_uniform:
            return False
        return not any(neg in u for neg in ("n/a", "none", "unclear"))


def _post_ollama(jpg_path: Path, url: str, model: str,
                 timeout: int = 120, max_retries: int = 3) -> CropResult:
    try:
        with jpg_path.open("rb") as f:
            b64 = base64.b64encode(f.read()).decode()
    except OSError as e:
        return CropResult(crop_path=str(jpg_path), error=f"read: {e}")

    body = {
        "model": model,
        "prompt": PROMPT,
        "images": [b64],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0},
    }
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.post(url, json=body, timeout=timeout)
            r.raise_for_status()
            raw = r.json().get("response", "")
            parsed = json.loads(raw)
            res = CropResult(
                crop_path=str(jpg_path),
                person_visible=bool(parsed.get("person_visible", False)),
                upper_body_color=str(parsed.get("upper_body_color", "")),
                wearing_high_vis_vest=bool(parsed.get("wearing_high_vis_vest", False)),
                vest_color=str(parsed.get("vest_color", "")),
                wearing_uniform=bool(parsed.get("wearing_uniform", False)),
                uniform_description=str(parsed.get("uniform_description", "")),
                holding_item=str(parsed.get("holding_item", "")),
                image_quality=str(parsed.get("image_quality", "")),
                scene_note=str(parsed.get("scene_note", "")),
                raw=raw,
            )
            return res
        except (requests.RequestException, json.JSONDecodeError, ValueError) as e:
            last_err = e
            time.sleep(1.0 + attempt)
    return CropResult(crop_path=str(jpg_path), error=f"vlm: {last_err}")


def sample_chain_crops(window_dir: Path, track_ids: list[int],
                       n_crops: int) -> list[Path]:
    """Across all member tracks, collect _p.jpg crops and uniformly sample."""
    tracks_root = window_dir / "tracks"
    all_crops: list[Path] = []
    for tid in track_ids:
        td = tracks_root / f"track_{tid:04d}"
        if not td.is_dir():
            continue
        all_crops.extend(sorted(td.glob("*_p.jpg")))
    if not all_crops:
        return []
    # Sort by filename (= timestamp ordering for this naming scheme)
    all_crops.sort()
    if len(all_crops) <= n_crops:
        return all_crops
    idxs = [int(round(i * (len(all_crops) - 1) / (n_crops - 1)))
            for i in range(n_crops)]
    return [all_crops[i] for i in sorted(set(idxs))]


def aggregate(crops: list[CropResult]) -> dict:
    n = len(crops)
    n_vest = sum(1 for c in crops if c.is_vest_hit())
    n_uniform = sum(1 for c in crops if c.is_uniform_hit())
    n_holding = sum(1 for c in crops if c.is_holding_hit())
    n_visible = sum(1 for c in crops if c.person_visible)

    colors = Counter(c.upper_body_color.lower() for c in crops
                     if c.upper_body_color)
    vests = Counter(c.vest_color.lower() for c in crops
                    if c.is_vest_hit())
    holding = Counter(c.holding_item.lower() for c in crops
                      if c.is_holding_hit())
    qualities = Counter(c.image_quality.lower() for c in crops
                        if c.image_quality)

    # Derive verdict:
    # OFFICER (high confidence) if: vest hits >= ceil(n/2)  OR
    #                               (holding hits >= 1 AND uniform hits >= ceil(n/2))
    # OFFICER (low confidence)  if: vest hits >= 1  OR
    #                               holding hits >= ceil(n/2)
    # CIVILIAN                  if: person_visible on most crops but
    #                               none of the above
    # NOT_PERSON                if: n_visible < ceil(n/2)
    need_half = (n + 1) // 2
    verdict = "civilian"
    confidence = 0.0
    if n_visible < need_half:
        verdict = "not_person"
        confidence = 0.0
    elif n_vest >= need_half or (n_holding >= 1 and n_uniform >= need_half):
        verdict = "officer_high"
        confidence = 0.85
    elif n_vest >= 1 or n_holding >= need_half:
        verdict = "officer_low"
        confidence = 0.55
    else:
        verdict = "civilian"
        confidence = 0.2 if n_visible == n else 0.4

    return {
        "n_crops": n,
        "n_person_visible": n_visible,
        "n_vest_hits": n_vest,
        "n_uniform_hits": n_uniform,
        "n_holding_hits": n_holding,
        "top_upper_body_color": colors.most_common(1)[0][0] if colors else "",
        "top_vest_color": vests.most_common(1)[0][0] if vests else "",
        "top_holding_item": holding.most_common(1)[0][0] if holding else "",
        "top_quality": qualities.most_common(1)[0][0] if qualities else "",
        "verdict": verdict,
        "confidence": confidence,
        "scene_notes": " | ".join(
            sorted({c.scene_note for c in crops if c.scene_note}))[:300],
    }


def load_candidates(dwell_dir: Path, min_dwell: int,
                    min_position_std: float) -> list[dict]:
    """Read all per-window dwell CSVs, return filtered candidates."""
    out: list[dict] = []
    for csv_path in sorted(dwell_dir.glob("tracks_*_dwell.csv")):
        with open(csv_path, newline="") as f:
            rdr = csv.DictReader(f)
            for r in rdr:
                dwell = int(r.get("dwell_seconds_near_vehicle") or 0)
                pos_std = float(r.get("position_std_px") or 0)
                if dwell < min_dwell:
                    continue
                if pos_std < min_position_std:
                    continue
                # Parse merged_from JSON
                mf = r.get("merged_from") or ""
                try:
                    track_ids = json.loads(mf) if mf else []
                except json.JSONDecodeError:
                    track_ids = []
                out.append({
                    "window": r["window"],
                    "merged_id": r["track_id"],
                    "first_seen": r["first_seen"],
                    "last_seen": r["last_seen"],
                    "dwell_seconds_near_vehicle": dwell,
                    "longest_contiguous_near_seconds":
                        int(r.get("longest_contiguous_near_seconds") or 0),
                    "n_distinct_vehicle_neighbors":
                        int(r.get("n_distinct_vehicle_neighbors") or 0),
                    "position_std_px": pos_std,
                    "position_range_px": float(r.get("position_range_px") or 0),
                    "n_fragments": int(r.get("n_fragments") or 1),
                    "track_ids": track_ids,
                })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dwell-dir", type=Path,
                    default=_ROOT / "data" / "review" / "dwell_scan")
    ap.add_argument("--tracks-root", type=Path,
                    default=_ROOT / "data" / "review")
    ap.add_argument("--min-dwell", type=int, default=20,
                    help="Skip chains with dwell_seconds_near_vehicle below this")
    ap.add_argument("--min-position-std", type=float, default=15.0,
                    help="Skip chains whose bbox-center std is below this (kills "
                         "YOLO false positives on static building structures).")
    ap.add_argument("--n-crops", type=int, default=4,
                    help="Person crops to sample per chain for VLM scoring")
    ap.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--workers", type=int, default=1,
                    help="Concurrent VLM calls. Ollama vision corrupts under "
                         ">1 (see reference_ollama_vision_concurrency); keep 1.")
    ap.add_argument("--out-csv", type=Path,
                    default=None)
    ap.add_argument("--out-jsonl", type=Path,
                    default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most N candidates (debug)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    if args.out_csv is None:
        args.out_csv = args.dwell_dir / "officer_check.csv"
    if args.out_jsonl is None:
        args.out_jsonl = args.dwell_dir / "officer_check_raw.jsonl"

    candidates = load_candidates(args.dwell_dir, args.min_dwell,
                                 args.min_position_std)
    if args.limit:
        candidates = candidates[:args.limit]
    # Sort by dwell desc so the most interesting come first.
    candidates.sort(key=lambda c: c["dwell_seconds_near_vehicle"], reverse=True)
    logger.info("loaded %d candidates "
                "(min_dwell=%ds, min_position_std=%.0fpx)",
                len(candidates), args.min_dwell, args.min_position_std)

    # Quick reachability ping
    try:
        r = requests.get(args.ollama_url.replace("/api/generate", "/api/tags"),
                         timeout=5)
        r.raise_for_status()
        tags = {t["name"] for t in r.json().get("models", [])}
        if args.model not in tags:
            logger.warning("model %s not pulled (have: %s)", args.model,
                           sorted(tags))
    except requests.RequestException as e:
        logger.error("Ollama unreachable at %s: %s", args.ollama_url, e)
        return 2

    raw_fh = args.out_jsonl.open("w", encoding="utf-8")
    out_rows: list[dict] = []
    t_total = time.time()

    for idx, cand in enumerate(candidates, 1):
        window_dir = args.tracks_root / cand["window"]
        crops = sample_chain_crops(window_dir, cand["track_ids"],
                                   args.n_crops)
        if not crops:
            logger.warning("[%d/%d] %s no crops found; skipping",
                           idx, len(candidates), cand["merged_id"])
            continue

        t0 = time.time()
        crop_results: list[CropResult] = []
        # Ollama vision concurrency is broken; serial is the only safe path.
        if args.workers <= 1:
            for cp in crops:
                res = _post_ollama(cp, args.ollama_url, args.model,
                                   timeout=args.timeout)
                crop_results.append(res)
                raw_fh.write(json.dumps({
                    "merged_id": cand["merged_id"],
                    "window": cand["window"],
                    **asdict(res),
                }) + "\n")
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_post_ollama, cp, args.ollama_url,
                                  args.model, args.timeout): cp for cp in crops}
                for f in as_completed(futs):
                    res = f.result()
                    crop_results.append(res)
                    raw_fh.write(json.dumps({
                        "merged_id": cand["merged_id"],
                        "window": cand["window"],
                        **asdict(res),
                    }) + "\n")

        agg = aggregate(crop_results)
        row = {**cand, **agg, "elapsed_seconds": round(time.time() - t0, 2)}
        out_rows.append(row)
        logger.info(
            "[%d/%d] %s dwell=%ds frag=%d → %s (vest:%d uniform:%d holding:%d, %s, %.1fs)",
            idx, len(candidates),
            cand["merged_id"],
            cand["dwell_seconds_near_vehicle"],
            cand["n_fragments"],
            agg["verdict"],
            agg["n_vest_hits"],
            agg["n_uniform_hits"],
            agg["n_holding_hits"],
            agg["top_upper_body_color"][:18],
            row["elapsed_seconds"],
        )
        raw_fh.flush()

    raw_fh.close()

    # Write summary CSV
    if out_rows:
        # union of keys
        all_keys = []
        seen = set()
        for r in out_rows:
            for k in r:
                if k not in seen:
                    seen.add(k); all_keys.append(k)
        # Move track_ids (a list) to JSON-encoded for CSV
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            for r in out_rows:
                rr = dict(r)
                if isinstance(rr.get("track_ids"), list):
                    rr["track_ids"] = json.dumps(rr["track_ids"])
                w.writerow(rr)
        logger.info("wrote %s (%d rows)", args.out_csv, len(out_rows))

    # Console ranking by verdict
    by_verdict: dict[str, list[dict]] = defaultdict(list)
    for r in out_rows:
        by_verdict[r["verdict"]].append(r)
    print()
    print(f"Total candidates scored: {len(out_rows)} "
          f"(in {time.time() - t_total:.1f}s)")
    for v in ("officer_high", "officer_low", "civilian", "not_person"):
        items = by_verdict.get(v, [])
        print(f"  {v:<14}: {len(items)}")
    print()
    print("Top officer_high / officer_low candidates:")
    print(f"  {'verdict':<14} {'merged_id':<10} {'window':<28} "
          f"{'start':<20} {'dwell':>6} {'frag':>4} "
          f"{'vest':>5} {'unif':>5} {'hold':>5} body_color")
    top = [r for r in out_rows if r["verdict"].startswith("officer")]
    top.sort(key=lambda r: (r["verdict"] != "officer_high",
                            -r["dwell_seconds_near_vehicle"]))
    for r in top[:25]:
        win_short = r["window"].replace("tracks_", "")[:28]
        print(f"  {r['verdict']:<14} {r['merged_id']:<10} {win_short:<28} "
              f"{r['first_seen'][:19]:<20} {r['dwell_seconds_near_vehicle']:>6} "
              f"{r['n_fragments']:>4} {r['n_vest_hits']:>5} "
              f"{r['n_uniform_hits']:>5} {r['n_holding_hits']:>5} "
              f"{r['top_upper_body_color'][:20]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
