"""Tracking quality on SIMULATED camera motion over labeled validation images.

We have no labeled video, so we make some: a 16:9 window pans across each image while
zooming in slightly, resampled to 1280x720 over `--frames` frames. Every labeled person's box is
transformed with the window, so ground truth is exact in every frame. People are partly cut off
at the edges and shrink/grow, but they do not move relative to each other and nobody walks behind
anyone: this tests camera motion and detector flicker, NOT crowded scenes.

Metrics, matching tracks to ground truth by IoU >= 0.5 each frame:
  - ID switches: a person's matched track ID changes (the error that breaks time rules)
  - MOTA = 1 - (misses + false tracks + ID switches) / ground-truth boxes
  - single-ID share: people who kept exactly one ID for their whole visible time
Ablations rerun the tracker on the SAME cached detections, with and without dropping 30% of
person detections at random (simulated detector flicker).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from eval_association import labels_as_detections
from scipy.optimize import linear_sum_assignment

from ppe_guard.config import ModelConfig, TrackerConfig
from ppe_guard.detector import Detector
from ppe_guard.tracking import ByteTracker, iou_matrix

OUT_W, OUT_H = 1280, 720


def windows(w: int, h: int, n: int) -> list[tuple[float, float, float, float]]:
    """Crop windows (x, y, cw, ch): pan left to right while zooming in 15%."""
    out = []
    for i in range(n):
        s = i / max(n - 1, 1)
        cw = min(w * 0.7, h * 0.7 * 16 / 9) / (1 + 0.15 * s)
        ch = cw * 9 / 16
        out.append(((w - cw) * s, (h - ch) / 2, cw, ch))
    return out


def ground_truth(boxes: np.ndarray, win) -> tuple[np.ndarray, np.ndarray]:
    """Visible GT boxes in output pixels, plus a mask of those at least half visible."""
    x, y, cw, ch = win
    sx, sy = OUT_W / cw, OUT_H / ch
    moved = (boxes - [x, y, x, y]) * [sx, sy, sx, sy]
    clipped = np.clip(moved, 0, [OUT_W, OUT_H, OUT_W, OUT_H])
    area = lambda b: np.prod(np.clip(b[:, 2:] - b[:, :2], 0, None), axis=1)  # noqa: E731
    visible = area(clipped) / np.maximum(area(moved), 1e-9)
    return clipped, visible


def score(sequences, cfg: TrackerConfig, drop: float, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    gt_total = misses = false_tracks = switches = 0
    people = single_id = 0
    for seq in sequences:
        tracker = ByteTracker(cfg)
        last_id: dict[int, int] = {}
        ids_used: dict[int, set] = {}
        for f, (dets, gt, visible) in enumerate(seq):
            kept = [d for d in dets if rng.random() >= drop]
            tracks = tracker.update(kept, f)
            counted = visible >= 0.5   # half-visible people must be tracked
            ignore = (visible > 0) & ~counted  # mostly hidden: neither required nor penalized
            tb = np.array([[t.x1, t.y1, t.x2, t.y2] for t in tracks]).reshape(-1, 4)
            iou = iou_matrix(gt, tb)
            matched_t, matched_g = set(), set()
            if iou.size:
                rows, cols = linear_sum_assignment(-iou)
                for r, c in zip(rows, cols, strict=True):
                    if iou[r, c] >= 0.5:
                        matched_g.add(r)
                        matched_t.add(c)
                        if counted[r]:
                            tid = tracks[c].track_id
                            if r in last_id and last_id[r] != tid:
                                switches += 1
                            last_id[r] = tid
                            ids_used.setdefault(r, set()).add(tid)
            gt_total += int(counted.sum())
            misses += sum(1 for r in np.flatnonzero(counted) if r not in matched_g)
            for c in range(len(tracks)):
                if c not in matched_t and not any(
                    ignore[r] and iou[r, c] >= 0.3 for r in range(len(gt))
                ):
                    false_tracks += 1
        people += len(ids_used)
        single_id += sum(1 for v in ids_used.values() if len(v) == 1)
    return {
        "mota": round(1 - (misses + false_tracks + switches) / gt_total, 3),
        "id_switches": switches,
        "id_switches_per_1000_gt": round(1000 * switches / gt_total, 2),
        "misses": misses, "false_tracks": false_tracks, "gt_boxes": gt_total,
        "single_id_share": round(single_id / max(people, 1), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="weights/ppe_yolo26n_960_nms_fp16.mlpackage")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--min-people", type=int, default=2)
    ap.add_argument("--tag", default="tracking_sim_val")
    args = ap.parse_args()

    root = Path("data/datasets/ppe5")
    det = Detector(ModelConfig(weights=args.weights, image_size=960, conf_threshold=0.1))
    sequences = []
    for img_path in sorted((root / "images" / "val").iterdir()):
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        labels = labels_as_detections(root / "labels" / "val" / f"{img_path.stem}.txt", w, h)
        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in labels if d.label == "person"])
        if len(boxes) < args.min_people:
            continue
        seq = []
        for x, y, cw, ch in windows(w, h, args.frames):
            m = np.float32([[OUT_W / cw, 0, -x * OUT_W / cw], [0, OUT_H / ch, -y * OUT_H / ch]])
            frame = cv2.warpAffine(img, m, (OUT_W, OUT_H), flags=cv2.INTER_LINEAR)
            people = [d for d in det.predict(frame).detections if d.label == "person"]
            gt, visible = ground_truth(boxes, (x, y, cw, ch))
            seq.append((people, gt, visible))
        sequences.append(seq)

    base = TrackerConfig()
    variants = {
        "bytetrack (deployed)": base,
        "no low-score round": base.model_copy(update={"low_thresh": base.high_thresh}),
        "no lost-track memory": base.model_copy(update={"max_lost_frames": 0}),
    }
    report = {"sequences": len(sequences), "frames_each": args.frames, "results": {}}
    for drop in (0.0, 0.3):
        for name, cfg in variants.items():
            key = f"{name}, drop {int(drop * 100)}%"
            report["results"][key] = score(sequences, cfg, drop)
            print(key, report["results"][key], flush=True)
    Path(f"benchmarks/{args.tag}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
