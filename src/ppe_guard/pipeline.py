"""The real-time loop: read -> detect -> track -> rules -> annotate -> show/save/log.

Still synchronous (one thread) on purpose: it gives an honest baseline. A later step can
decouple capture from inference with a bounded queue that drops stale frames.

Detection runs at the tracker's low threshold (0.1) because ByteTrack uses weak person
boxes to keep IDs through partial occlusion. PPE boxes are then filtered at the model's
validated threshold (0.25) before the rules see them.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from ppe_guard.config import AppConfig
from ppe_guard.detector import Detector
from ppe_guard.metrics import LatencyTracker
from ppe_guard.rules import RulesEngine
from ppe_guard.tracking import ByteTracker
from ppe_guard.video import VideoSink, VideoSource
from ppe_guard.visualize import draw_detections, draw_hud, draw_people, draw_zones

log = logging.getLogger(__name__)


def run(cfg: AppConfig) -> dict[str, float]:
    tracking = cfg.tracker.enabled
    model_cfg = cfg.model
    if tracking:
        low = min(cfg.model.conf_threshold, cfg.tracker.low_thresh)
        model_cfg = cfg.model.model_copy(update={"conf_threshold": low})
    detector = Detector(model_cfg)
    log.info("Loaded %s on %s", cfg.model.weights, detector.device)
    detector.warmup()
    tracker = ByteTracker(cfg.tracker) if tracking else None
    rules = RulesEngine(cfg.rules) if tracking else None
    events_file = None
    if tracking and cfg.output.events_path:
        Path(cfg.output.events_path).parent.mkdir(parents=True, exist_ok=True)
        events_file = open(cfg.output.events_path, "a")  # noqa: SIM115 (closed in finally)

    model_latency = LatencyTracker()  # detector only
    logic_latency = LatencyTracker()  # tracker + rules
    e2e_latency = LatencyTracker()    # read + detect + track + rules + draw + write
    frames_processed = alerts_raised = 0
    active: set[tuple[int, str]] = set()

    with VideoSource(cfg.source.uri, cfg.source.max_frames) as source:
        save_path = cfg.output.save_path
        sink = VideoSink(save_path, source.fps, source.size) if save_path else None
        started = time.monotonic()
        try:
            frame_start = time.perf_counter()
            for idx, frame in enumerate(source):
                result = detector.predict(frame, frame_index=idx)
                model_latency.record(result.timings.total_ms)
                frames_processed += 1

                if tracking:
                    t0 = time.perf_counter()
                    # Files use video time, so results don't depend on processing speed.
                    now_s = time.monotonic() - started if source.is_live else idx / source.fps
                    people = [d for d in result.detections if d.label == "person"]
                    ppe = [d for d in result.detections if d.label != "person"
                           and d.confidence >= cfg.model.conf_threshold]
                    tracks = tracker.update(people, idx)
                    statuses, events = rules.update(
                        tracks, ppe, now_s, idx, (frame.shape[1], frame.shape[0])
                    )
                    logic_latency.record((time.perf_counter() - t0) * 1000)
                    for ev in events:
                        key = (ev.track_id, ev.item)
                        if ev.kind == "violation":
                            active.add(key)
                            alerts_raised += 1
                            log.warning("ALERT %s", ev)
                        else:
                            active.discard(key)
                            log.info("resolved %s", ev)
                        if events_file:
                            events_file.write(json.dumps(asdict(ev)) + "\n")
                            events_file.flush()
                    draw_zones(frame, rules.zones if cfg.rules.zones else [])
                    draw_people(frame, statuses, ppe)
                    draw_hud(frame, e2e_latency.summary(), detector.device, len(active))
                else:
                    draw_detections(frame, result.detections)
                    draw_hud(frame, e2e_latency.summary(), detector.device)

                if sink:
                    sink.write(frame)
                if cfg.output.display:
                    cv2.imshow("PPE Guard", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                now = time.perf_counter()
                e2e_latency.record((now - frame_start) * 1000)
                frame_start = now
        finally:
            if sink:
                sink.close()
            if events_file:
                events_file.close()
            if cfg.output.display:
                cv2.destroyAllWindows()

    summary = {
        "frames": frames_processed,
        **{f"model_{k}": v for k, v in model_latency.summary().items() if k != "fps"},
        **{f"e2e_{k}": v for k, v in e2e_latency.summary().items()},
    }
    if tracking:
        summary["tracking_rules_mean_ms"] = round(logic_latency.mean_ms, 3)
        summary["alerts_raised"] = alerts_raised
    log.info("Run summary: %s", summary)
    return summary
