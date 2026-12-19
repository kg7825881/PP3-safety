"""Per-person compliance on still images: do detector + association reach the labels' verdict?

For every labeled person we derive a REFERENCE verdict by running the same association on the
ground-truth boxes (head: helmet / no_helmet / unknown; torso: vest / no_vest / unknown).
Then we run the detector, match predicted people to labeled people (IoU >= 0.5) and compare.
This is per frame, before the time rules smooth anything, so it is a pessimistic view.

Also reports how well the head/torso bands fit the labels: the share of labeled PPE boxes
that the association gives to some person (the bands were tuned on train only).
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ppe_guard.config import ModelConfig, RulesConfig
from ppe_guard.dataset import TARGET_CLASSES, parse_labels
from ppe_guard.detector import Detector
from ppe_guard.rules import HEAD_CLASSES, TORSO_CLASSES, band_overlap
from ppe_guard.rules import associate as assign
from ppe_guard.schema import Detection, Track
from ppe_guard.tracking import iou_matrix

STATES = {"head": ["helmet", "no_helmet", "unknown"], "torso": ["vest", "no_vest", "unknown"]}


def labels_as_detections(path: Path, w: int, h: int) -> list[Detection]:
    boxes, _ = parse_labels(path.read_text())
    return [
        Detection((b.cx - b.w / 2) * w, (b.cy - b.h / 2) * h, (b.cx + b.w / 2) * w,
                  (b.cy + b.h / 2) * h, 1.0, b.class_id, TARGET_CLASSES[b.class_id])
        for b in boxes
    ]


def as_tracks(people: list[Detection]) -> list[Track]:
    return [Track(i, d.x1, d.y1, d.x2, d.y2, d.confidence, 0) for i, d in enumerate(people)]


def band_fit(split: str, cfg: RulesConfig) -> dict:
    """Share of labeled PPE boxes that land in some labeled person's band."""
    root = Path("data/datasets/ppe5")
    hit, total = Counter(), Counter()
    for img in sorted((root / "images" / split).iterdir()):
        dets = labels_as_detections(root / "labels" / split / f"{img.stem}.txt", 1, 1)
        people = as_tracks([d for d in dets if d.label == "person"])
        for d in dets:
            if d.label in HEAD_CLASSES | TORSO_CLASSES:
                band = cfg.head_region if d.label in HEAD_CLASSES else cfg.torso_region
                total[d.label] += 1
                hit[d.label] += any(band_overlap(p, d, band) >= cfg.min_overlap for p in people)
    return {c: round(hit[c] / total[c], 3) for c in total}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="weights/ppe_yolo26n_960_nms_fp16.mlpackage")
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--person-conf", type=float, default=0.5, help="Tracker's high threshold")
    ap.add_argument("--ppe-conf", type=float, default=0.25)
    ap.add_argument("--tag", default="association_val")
    args = ap.parse_args()

    cfg = RulesConfig()
    root = Path("data/datasets/ppe5")
    det = Detector(ModelConfig(weights=args.weights, image_size=960, conf_threshold=0.1))
    confusion = {part: Counter() for part in STATES}  # (reference, predicted) -> count
    people_total = people_found = 0
    for img_path in sorted((root / "images" / args.split).iterdir()):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt = labels_as_detections(root / "labels" / args.split / f"{img_path.stem}.txt", w, h)
        gt_people = as_tracks([d for d in gt if d.label == "person"])
        reference = assign(gt_people, [d for d in gt if d.label != "person"], cfg)

        found = det.predict(img).detections
        pred_people = as_tracks(
            [d for d in found if d.label == "person" and d.confidence >= args.person_conf]
        )
        predicted = assign(
            pred_people,
            [d for d in found if d.label != "person" and d.confidence >= args.ppe_conf],
            cfg,
        )
        iou = iou_matrix(
            np.array([[t.x1, t.y1, t.x2, t.y2] for t in gt_people]).reshape(-1, 4),
            np.array([[t.x1, t.y1, t.x2, t.y2] for t in pred_people]).reshape(-1, 4),
        )
        pairs = {}
        if iou.size:
            rows, cols = linear_sum_assignment(-iou)
            pairs = {r: c for r, c in zip(rows, cols, strict=True) if iou[r, c] >= 0.5}
        people_total += len(gt_people)
        people_found += len(pairs)
        for gi, person in enumerate(gt_people):
            ref = reference[person.track_id]
            got = predicted[pred_people[pairs[gi]].track_id] if gi in pairs else ("missed",) * 2
            for k, part in enumerate(STATES):
                confusion[part][(ref[k], got[k])] += 1

    report = {
        "weights": args.weights, "split": args.split,
        "band_fit_train": band_fit("train", cfg),
        f"band_fit_{args.split}": band_fit(args.split, cfg),
        "people": people_total, "people_found": people_found, "per_item": {},
        "confusion": {p: {f"{a}->{b}": n for (a, b), n in sorted(c.items())}
                      for p, c in confusion.items()},
    }
    for part, (ok, bad, _) in STATES.items():
        c = confusion[part]
        ref_bad = sum(n for (a, _), n in c.items() if a == bad)
        pred_bad = sum(n for (_, b), n in c.items() if b == bad)
        report["per_item"][bad] = {
            "people_with_violation": ref_bad,
            "recall": round(c[(bad, bad)] / max(ref_bad, 1), 3),
            "precision": round(c[(bad, bad)] / max(pred_bad, 1), 3),
            "violation_seen_as_compliant": c[(bad, ok)],
            "compliant_seen_as_violation": c[(ok, bad)],
        }
    Path(f"benchmarks/{args.tag}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "confusion"}, indent=2))
    for part, c in report["confusion"].items():
        print(part, c)


if __name__ == "__main__":
    main()
