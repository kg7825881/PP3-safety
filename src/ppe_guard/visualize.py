"""Drawing boxes and a performance overlay onto frames (in place)."""

from __future__ import annotations

import cv2
import numpy as np

from ppe_guard.schema import Detection


def _color_for(class_id: int) -> tuple[int, int, int]:
    """Deterministic, distinct-ish BGR color per class id."""
    rng = np.random.default_rng(class_id * 7919)
    return tuple(int(c) for c in rng.integers(64, 256, size=3))  # type: ignore[return-value]


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    for det in detections:
        color = _color_for(det.class_id)
        p1, p2 = (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2))
        cv2.rectangle(frame, p1, p2, color, 2)
        text = f"{det.label} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (p1[0], p1[1] - th - 6), (p1[0] + tw + 4, p1[1]), color, -1)
        cv2.putText(frame, text, (p1[0] + 2, p1[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_hud(
    frame: np.ndarray, stats: dict[str, float], device: str, alerts: int | None = None
) -> np.ndarray:
    """Top-left overlay: device, FPS, latency percentiles and active alerts."""
    lines = [
        f"device: {device}",
        f"fps: {stats.get('fps', 0):.1f}",
        f"latency p50/p95: {stats.get('p50_ms', 0):.1f} / {stats.get('p95_ms', 0):.1f} ms",
    ]
    if alerts is not None:
        lines.append(f"active alerts: {alerts}")
    cv2.rectangle(frame, (0, 0), (330, 22 * len(lines) + 8), (0, 0, 0), -1)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (8, 22 * (i + 1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


# BGR colors for a person's compliance state.
GREEN, YELLOW, ORANGE = (80, 200, 60), (0, 215, 255), (0, 140, 255)
RED, GRAY = (40, 40, 230), (160, 160, 160)
_MARK = {"helmet": "H", "vest": "V"}


def draw_zones(frame: np.ndarray, zones) -> np.ndarray:
    """Zone outlines with names (polygons are stored normalized 0-1)."""
    h, w = frame.shape[:2]
    for zone in zones:
        pts = (np.array(zone.polygon) * [w, h]).astype(np.int32)
        cv2.polylines(frame, [pts], True, (255, 200, 0), 2)
        cv2.putText(frame, zone.name, tuple(int(v) + 6 for v in pts[0]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2, cv2.LINE_AA)
    return frame


def draw_people(frame: np.ndarray, statuses, ppe: list[Detection]) -> np.ndarray:
    """PPE boxes thin, people thick and colored by state, with ID and H/V marks.

    red = alert active, orange = violation inside grace period, green = compliant,
    yellow = not every required item visible, gray = outside all zones.
    """
    for det in ppe:
        bad = det.label.startswith("no_")
        cv2.rectangle(frame, (int(det.x1), int(det.y1)), (int(det.x2), int(det.y2)),
                      RED if bad else GREEN, 1)
    for s in statuses:
        t = s.track
        if s.zone is None:
            color = GRAY
        elif s.alerting:
            color = RED
        elif s.pending:
            color = ORANGE
        elif s.head == "helmet" and s.torso == "vest":
            color = GREEN
        else:
            color = YELLOW
        p1, p2 = (int(t.x1), int(t.y1)), (int(t.x2), int(t.y2))
        cv2.rectangle(frame, p1, p2, color, 3 if s.alerting else 2)
        marks = " ".join(
            f"{_MARK[i]}:{'ok' if obs == i else 'NO' if obs == f'no_{i}' else '?'}"
            for i, obs in (("helmet", s.head), ("vest", s.torso))
        )
        text = f"#{t.track_id} {marks}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (p1[0], p1[1] - th - 6), (p1[0] + tw + 4, p1[1]), color, -1)
        cv2.putText(frame, text, (p1[0] + 2, p1[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame
