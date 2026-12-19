"""Accuracy of every backend, scored by OUR pipeline on validation images.

Ultralytics' validator only covers its own backends and preprocessing, and (in 8.4.216) we
could not make it switch YOLO26 heads. Scoring everything through `Detector` measures what
the deployed code actually does. AP50 here uses 101-point interpolation like COCO, so it is
close to, but not identical with, Ultralytics' number; compare rows of this table to each other.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_models import collect, recall_at

from ppe_guard.dataset import TARGET_CLASSES


def ap50(preds: list[np.ndarray], counts: list[int]) -> float:
    """Area under the precision-recall curve at IoU 0.5, COCO-style (101 recall points)."""
    rows = np.concatenate(preds)
    total = sum(counts)
    if not total:
        return float("nan")
    rows = rows[np.argsort(-rows[:, 0], kind="stable")]
    tp = np.cumsum(rows[:, 1])
    recall = tp / total
    precision = tp / np.arange(1, len(rows) + 1)
    # Precision envelope: best precision at this recall or higher (removes the zigzag).
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, points, side="left")
    return float(np.mean([envelope[i] if i < len(envelope) else 0.0 for i in idx]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--targets", nargs="+", required=True,
        help="weights[@compute_units], e.g. weights/x.pt weights/x_fp16.mlpackage@cpu_and_ne",
    )
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--tag", default="export_accuracy_val")
    args = ap.parse_args()

    report = {"split": args.split, "imgsz": args.imgsz, "targets": {}}
    for target in args.targets:
        weights, _, units = target.partition("@")
        preds, counts = collect(weights, args.imgsz, args.split, units or "all", conf=0.001)
        everything = np.arange(len(counts["person"]))
        row = {}
        for c in TARGET_CLASSES:
            recall = recall_at(preds[c], counts[c], everything, 0.9)[0]
            row[c] = {
                "ap50": round(ap50(preds[c], counts[c]), 3),
                "recall_at_p90": round(float(recall), 3),
            }
        row["mean_ap50"] = round(float(np.mean([row[c]["ap50"] for c in TARGET_CLASSES])), 3)
        report["targets"][target] = row
        print(target, json.dumps(row))
    Path(f"benchmarks/{args.tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
