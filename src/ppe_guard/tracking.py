"""Multi-object tracking: give each person a stable ID across frames (ByteTrack-style).

Why track at all? Rules need *time*: "this person has had no helmet for 3 seconds". A detector
sees each frame independently, so without IDs we cannot tell one worker from another.

Per frame:
  1. Predict where every existing track should be now (Kalman filter, constant velocity).
  2. Split detections by confidence: high (>= high_thresh) and low (low_thresh .. high_thresh).
  3. Match HIGH detections to all tracks (active and recently lost) by box overlap (IoU),
     with the Hungarian algorithm (best global assignment, not greedy).
  4. Match LOW detections to the active tracks still unmatched. This is ByteTrack's idea:
     a partly hidden person often gets a low score; discarding it would break the track.
     Low detections never START a track, so they add little noise.
  5. New tracks start from unmatched high detections (>= new_track_thresh) as "tentative";
     they become confirmed when matched again in the next frame (filters one-frame noise).
  6. Unmatched tracks become "lost" and are kept for max_lost_frames, so a person walking
     behind a pillar gets the SAME id back.

Only people are tracked. PPE boxes are attached to people by the rules engine (rules.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.optimize import linear_sum_assignment

from ppe_guard.config import TrackerConfig
from ppe_guard.schema import Detection, Track


class KalmanBox:
    """Constant-velocity Kalman filter on (cx, cy, w, h) and their velocities.

    State x = [cx, cy, w, h, vx, vy, vw, vh]. Noise scales with box size, so a large
    (near) person may move more pixels per frame than a small (far) one.
    """

    _F = np.eye(8) + np.eye(8, k=4)  # position += velocity (one frame per step)
    _H = np.eye(4, 8)                # we measure position, not velocity
    POS, VEL = 1 / 20, 1 / 160       # noise as a fraction of box size (ByteTrack values)

    def __init__(self, box: np.ndarray) -> None:
        z = _to_cxcywh(box)
        self.x = np.r_[z, np.zeros(4)]
        s = np.r_[z[2:], z[2:]]  # w, h, w, h
        self.P = np.diag(np.r_[2 * self.POS * s, 10 * self.VEL * s] ** 2)

    def _size(self) -> np.ndarray:
        wh = np.maximum(self.x[2:4], 1.0)
        return np.r_[wh, wh]

    def predict(self) -> None:
        s = self._size()
        Q = np.diag(np.r_[self.POS * s, self.VEL * s] ** 2)
        self.x = self._F @ self.x
        self.P = self._F @ self.P @ self._F.T + Q

    def update(self, box: np.ndarray) -> None:
        R = np.diag((self.POS * self._size())[:4] ** 2)
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)  # Kalman gain: how much to trust the box
        self.x = self.x + K @ (_to_cxcywh(box) - self._H @ self.x)
        self.P = (np.eye(8) - K @ self._H) @ self.P

    def freeze_size(self) -> None:
        """While lost, keep moving but stop growing/shrinking (avoids runaway boxes)."""
        self.x[6:] = 0.0

    @property
    def box(self) -> np.ndarray:
        cx, cy, w, h = self.x[:4]
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class State(Enum):
    TENTATIVE = 0
    TRACKED = 1
    LOST = 2


@dataclass
class _Track:
    track_id: int
    kf: KalmanBox
    score: float
    state: State
    first_frame: int
    last_frame: int  # last frame with a matched detection

    def to_public(self, frame_index: int) -> Track:
        x1, y1, x2, y2 = (float(v) for v in self.kf.box)
        return Track(self.track_id, x1, y1, x2, y2, self.score, frame_index - self.first_frame)


class ByteTracker:
    def __init__(self, cfg: TrackerConfig | None = None) -> None:
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[_Track] = []
        self._next_id = 1

    def update(self, people: list[Detection], frame_index: int) -> list[Track]:
        """Feed this frame's person detections; returns the confirmed tracks seen this frame."""
        cfg = self.cfg
        boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in people]).reshape(-1, 4)
        scores = np.array([d.confidence for d in people])
        high = np.flatnonzero(scores >= cfg.high_thresh)
        low = np.flatnonzero((scores >= cfg.low_thresh) & (scores < cfg.high_thresh))

        for t in self.tracks:
            t.kf.predict()

        confirmed = [t for t in self.tracks if t.state is not State.TENTATIVE]
        tentative = [t for t in self.tracks if t.state is State.TENTATIVE]

        # Round 1: confident detections vs every confirmed track (active or lost).
        pairs, free_tracks, free_high = _match(confirmed, boxes, high, cfg.match_iou)
        self._apply(pairs, boxes, scores, frame_index)

        # Round 2: weak detections only rescue tracks that were active last frame.
        active = [t for t in free_tracks if t.state is State.TRACKED]
        pairs, _, _ = _match(active, boxes, low, cfg.low_match_iou)
        self._apply(pairs, boxes, scores, frame_index)

        # Round 3: tentative tracks need a confident match to be confirmed, else they die.
        pairs, dead, free_high = _match(tentative, boxes, free_high, cfg.tentative_match_iou)
        self._apply(pairs, boxes, scores, frame_index)
        removed = {id(t) for t in dead}

        for t in self.tracks:
            if t.last_frame != frame_index and t.state is State.TRACKED:
                t.state = State.LOST
                t.kf.freeze_size()
            if t.state is State.LOST and frame_index - t.last_frame > cfg.max_lost_frames:
                removed.add(id(t))
        self.tracks = [t for t in self.tracks if id(t) not in removed]

        for i in free_high:
            if scores[i] >= cfg.new_track_thresh:
                # On the very first frame there is no history to confirm against.
                state = State.TRACKED if frame_index == 0 else State.TENTATIVE
                self.tracks.append(_Track(
                    self._next_id, KalmanBox(boxes[i]), float(scores[i]), state,
                    frame_index, frame_index,
                ))
                self._next_id += 1

        return [
            t.to_public(frame_index) for t in self.tracks
            if t.state is State.TRACKED and t.last_frame == frame_index
        ]

    def _apply(self, pairs, boxes, scores, frame_index: int) -> None:
        for track, i in pairs:
            track.kf.update(boxes[i])
            track.score = float(scores[i])
            track.state = State.TRACKED
            track.last_frame = frame_index


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N, 4) and (M, 4) xyxy boxes."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def _match(tracks: list[_Track], boxes: np.ndarray, idx: np.ndarray, min_iou: float):
    """Hungarian assignment on IoU. Returns (pairs, unmatched tracks, unmatched det indices)."""
    if not tracks or not len(idx):
        return [], list(tracks), list(idx)
    iou = iou_matrix(np.array([t.kf.box for t in tracks]), boxes[idx])
    rows, cols = linear_sum_assignment(-iou)  # maximize total overlap
    pairs = [(tracks[r], int(idx[c])) for r, c in zip(rows, cols, strict=True)
             if iou[r, c] >= min_iou]
    used_t = {id(t) for t, _ in pairs}
    used_d = {i for _, i in pairs}
    return (pairs, [t for t in tracks if id(t) not in used_t],
            [int(i) for i in idx if int(i) not in used_d])


def _to_cxcywh(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)
