"""Test Grounding DINO on the same officer + civilian ground truth.

Compares Grounding DINO 1.0 (IDEA-Research/grounding-dino-tiny) to
YOLO-World on lot-scale crops. Hypothesis: Grounding DINO is more
robust on rare/specialized classes (clipboard, PDA, handheld scanner)
that aren't well-represented in COCO/LVIS pretraining.
"""
from __future__ import annotations

import logging
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection, AutoProcessor,
)

_ROOT = Path(__file__).resolve().parent.parent

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("gdino_test")

WINDOW = _ROOT / "data" / "review" / "tracks_2026-05-08_1530-1730" / "tracks"

OFFICER_TIDS = [743, 744, 750, 762, 763, 764, 778, 779,
                790, 792, 803, 804, 817]
CIVILIAN_TIDS = [1430, 1445, 199, 204, 1280, 691]

# Grounding DINO expects a single text caption listing classes
# separated by '.' periods. Quotes/commas confuse the tokenizer.
CLASSES = [
    "clipboard",
    "ticket book",
    "handheld scanner",
    "handheld device",
    "phone",
    "safety vest",
    "high visibility vest",
    "fluorescent vest",
    "reflective vest",
    "person",
]
CAPTION = ". ".join(CLASSES) + "."


def sample_crops(tid: int, n: int = 5) -> list[Path]:
    td = WINDOW / f"track_{tid:04d}"
    crops = sorted(td.glob("*_p.jpg"))
    if not crops:
        return []
    if len(crops) <= n:
        return crops
    idxs = [int(round(i * (len(crops) - 1) / (n - 1))) for i in range(n)]
    return [crops[i] for i in sorted(set(idxs))]


def predict_one(processor, model, device, pil_img):
    inputs = processor(images=pil_img, text=CAPTION,
                       return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([pil_img.size[::-1]]).to(device)
    results = processor.post_process_grounded_object_detection(
        outputs,
        input_ids=inputs.input_ids,
        threshold=0.20,
        text_threshold=0.20,
        target_sizes=target_sizes,
    )
    return results[0]


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = "IDEA-Research/grounding-dino-tiny"
    logger.info("loading %s on %s...", ckpt, device)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(ckpt)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(ckpt).to(device)
    model.eval()
    logger.info("  ready (%.1fs)", time.time() - t0)

    def scan(tids: list[int], label: str) -> tuple[int, Counter, list[str]]:
        hits = Counter()
        total = 0
        rows: list[str] = []
        for tid in tids:
            for p in sample_crops(tid):
                img = cv2.imread(str(p))
                if img is None:
                    continue
                total += 1
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                res = predict_one(processor, model, device, pil)
                labels = res.get("labels", [])
                scores = res.get("scores", []).cpu().numpy().tolist() if hasattr(res.get("scores"), "cpu") else []
                # Grounding DINO labels are the matched phrases (strings)
                strs = []
                for lab, sc in zip(labels, scores):
                    strs.append(f"{lab}={sc:.2f}")
                    hits[str(lab).strip()] += 1
                rows.append(f"  {tid:>5}  {p.name:<30}  "
                            f"{img.shape[1]:>4}x{img.shape[0]:<4}  "
                            f"{', '.join(strs) if strs else '—'}")
        return total, hits, rows

    print()
    print("==== Officer ground-truth crops ====")
    o_total, o_hits, o_rows = scan(OFFICER_TIDS, "OFFICER")
    for r in o_rows:
        print(r)

    print()
    print("==== Civilian baseline crops ====")
    c_total, c_hits, c_rows = scan(CIVILIAN_TIDS, "CIV")
    for r in c_rows:
        print(r)

    print()
    print("==== Detection rates ====")
    print(f"  {'class':<26}  {'officer':>20}  {'civilian':>20}")
    print(f"  {'':<26}  n={o_total:<3}                "
          f"n={c_total:<3}")
    # Aggregate detection rates per class. Grounding DINO may report
    # phrases differently than CLASSES — match by substring.
    for cls in CLASSES:
        oh = sum(v for k, v in o_hits.items() if cls in k.lower())
        ch = sum(v for k, v in c_hits.items() if cls in k.lower())
        op = f"{oh:>3}/{o_total} ({oh/max(o_total,1):.0%})"
        cp = f"{ch:>3}/{c_total} ({ch/max(c_total,1):.0%})"
        print(f"  {cls:<26}  {op:>20}  {cp:>20}")

    # Also show ALL raw phrases Grounding DINO returned, so we can spot
    # whether it's matching different terms.
    print()
    print("Raw officer label phrases (Grounding DINO actual output):")
    for k, n in sorted(o_hits.items(), key=lambda x: -x[1])[:15]:
        print(f"  {n:>3}  {k!r}")
    print()
    print("Raw civilian label phrases:")
    for k, n in sorted(c_hits.items(), key=lambda x: -x[1])[:15]:
        print(f"  {n:>3}  {k!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
