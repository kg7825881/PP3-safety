"""One frame in, decisions out: detect -> track -> rules -> annotate.

Both front ends use this class: the command line loop (pipeline.py) and the web service
(service.py). Keeping the per-frame logic in one place means the API can never drift from
what was benchmarked and tested.

Detection runs at the tracker's low threshold (0.1): ByteTrack uses weak person boxes to keep
IDs through partial occlusion. PPE boxes are filtered at the validated threshold (0.25)
before the rules see them.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ppe_guard.config import AppConfig
from ppe_guard.metrics import LatencyTracker
from ppe_guard.rules import RulesEngine
from ppe_guard.schema import ComplianceEvent, Detection, PersonStatus
from ppe_guard.tracking import ByteTracker
from ppe_guard.visualize import draw_detections, draw_hud, draw_people, draw_zones


@dataclass
class FrameOutput:
    frame_index: int
    timestamp_s: float
    detections: list[Detection]
    people: list[PersonStatus] = field(default_factory=list)
    events: list[ComplianceEvent] = field(default_factory=list)
    model_ms: float = 0.0
    logic_ms: float = 0.0


def make_detector(cfg: AppConfig):
    """The model, loaded and warmed up. With tracking on, it keeps weak detections too: the
    tracker's second matching round uses them to keep IDs alive (tracking.py)."""
    from ppe_guard.detector import Detector

    model_cfg = cfg.model
    if cfg.tracker.enabled:
        low = min(cfg.model.conf_threshold, cfg.tracker.low_thresh)
        model_cfg = cfg.model.model_copy(update={"conf_threshold": low})
    detector = Detector(model_cfg)
    detector.warmup()
    return detector


class SharedDetector:
    """One model used by several sources (each with its own Monitor: own tracker, own rules).

    Loading the model once saves memory and start-up time. Calls are serialized with a lock:
    the accelerator runs one inference at a time anyway, and not every backend documents
    concurrent calls as safe.
    """

    def __init__(self, detector) -> None:
        self._detector = detector
        self._lock = threading.Lock()
        self.device = detector.device

    def predict(self, frame, frame_index: int = 0):
        with self._lock:
            return self._detector.predict(frame, frame_index=frame_index)


class Monitor:
    def __init__(self, cfg: AppConfig, detector=None, history: int = 500) -> None:
        """`detector` is anything with predict(frame, frame_index) -> FrameResult and a
        `device` attribute; tests pass a fake so they need no model weights."""
        self.cfg = cfg
        self.tracking = cfg.tracker.enabled
        self.detector = detector if detector is not None else make_detector(cfg)
        self.device = detector.device
        self.tracker = ByteTracker(cfg.tracker) if self.tracking else None
        self.rules = RulesEngine(cfg.rules) if self.tracking else None
        self.model_latency = LatencyTracker()
        self.logic_latency = LatencyTracker()
        self.frames = 0
        self.alerts_raised = 0
        self.active: dict[tuple[int, str], ComplianceEvent] = {}  # open alerts
        self.recent_events: deque[ComplianceEvent] = deque(maxlen=history)

    def process(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_s: float,
        annotate: bool = True,
        hud_stats: dict | None = None,
    ) -> FrameOutput:
        """Run every stage on one BGR frame. Draws on `frame` in place if `annotate`."""
        result = self.detector.predict(frame, frame_index=frame_index)
        self.last_timings = result.timings  # per-stage times of the latest frame (profiling)
        self.model_latency.record(result.timings.total_ms)
        self.frames += 1
        out = FrameOutput(frame_index, timestamp_s, result.detections,
                          model_ms=result.timings.total_ms)
        if not self.tracking:
            if annotate:
                draw_detections(frame, result.detections)
                draw_hud(frame, hud_stats or {}, self.device)
            return out

        t0 = time.perf_counter()
        people = [d for d in result.detections if d.label == "person"]
        ppe = [d for d in result.detections
               if d.label != "person" and d.confidence >= self.cfg.model.conf_threshold]
        tracks = self.tracker.update(people, frame_index)
        out.people, out.events = self.rules.update(
            tracks, ppe, timestamp_s, frame_index, (frame.shape[1], frame.shape[0])
        )
        out.logic_ms = (time.perf_counter() - t0) * 1000
        self.logic_latency.record(out.logic_ms)
        for ev in out.events:
            key = (ev.track_id, ev.item)
            if ev.kind == "violation":
                self.active[key] = ev
                self.alerts_raised += 1
            else:
                self.active.pop(key, None)
            self.recent_events.append(ev)
        if annotate:
            draw_zones(frame, self.cfg.rules.zones)
            draw_people(frame, out.people, ppe)
            draw_hud(frame, hud_stats or {}, self.device, len(self.active))
        return out
