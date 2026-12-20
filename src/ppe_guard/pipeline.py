"""Command line loop: read -> Monitor (detect, track, rules, draw) -> show/save/log.

Synchronous on purpose: every frame of a file is processed, which is what benchmarks and
offline analysis want. The web service (service.py) instead captures on its own thread and
drops stale frames, which is what a live camera needs.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import cv2

from ppe_guard.config import AppConfig
from ppe_guard.metrics import LatencyTracker
from ppe_guard.monitor import Monitor
from ppe_guard.video import VideoSink, VideoSource

log = logging.getLogger(__name__)


def run(cfg: AppConfig) -> dict[str, float]:
    monitor = Monitor(cfg)
    log.info("Loaded %s on %s", cfg.model.weights, monitor.device)
    events_file = None
    if monitor.tracking and cfg.output.events_path:
        Path(cfg.output.events_path).parent.mkdir(parents=True, exist_ok=True)
        events_file = open(cfg.output.events_path, "a")  # noqa: SIM115 (closed in finally)

    e2e_latency = LatencyTracker()  # read + detect + track + rules + draw + write
    with VideoSource(cfg.source.uri, cfg.source.max_frames) as source:
        save_path = cfg.output.save_path
        sink = VideoSink(save_path, source.fps, source.size) if save_path else None
        started = time.monotonic()
        try:
            frame_start = time.perf_counter()
            for idx, frame in enumerate(source):
                # Files use video time, so results don't depend on processing speed.
                now_s = time.monotonic() - started if source.is_live else idx / source.fps
                out = monitor.process(frame, idx, now_s, hud_stats=e2e_latency.summary())
                for ev in out.events:
                    if ev.kind == "violation":
                        log.warning("ALERT %s", ev)
                    else:
                        log.info("resolved %s", ev)
                    if events_file:
                        events_file.write(json.dumps(asdict(ev)) + "\n")
                        events_file.flush()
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
        "frames": monitor.frames,
        **{f"model_{k}": v for k, v in monitor.model_latency.summary().items() if k != "fps"},
        **{f"e2e_{k}": v for k, v in e2e_latency.summary().items()},
    }
    if monitor.tracking:
        summary["tracking_rules_mean_ms"] = round(monitor.logic_latency.mean_ms, 3)
        summary["alerts_raised"] = monitor.alerts_raised
    log.info("Run summary: %s", summary)
    return summary
