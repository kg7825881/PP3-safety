"""Prometheus metrics for the live service (GET /metrics).

Two kinds:
  * Values the service already counts (frames captured/dropped/processed, people, alerts,
    viewers) are READ at scrape time by a custom collector, so there is one source of truth
    and nothing extra on the hot path.
  * Distributions (model latency, frame age) and alerts by item/zone are observed as they
    happen. Prometheus histograms are cumulative buckets, so percentiles can be computed
    over any time window and summed across cameras; the dashboard's percentiles cannot.

Each app gets its own registry, so tests can create many in one process. Metrics describe the
source being analysed now; counters restart when the user switches source (Prometheus'
rate() and increase() handle counter resets).

Example queries:
  rate(ppe_frames_dropped_total[5m]) / rate(ppe_frames_captured_total[5m])   drop rate
  histogram_quantile(0.95, rate(ppe_frame_age_seconds_bucket[5m]))           p95 frame age
  increase(ppe_alerts_total{item="helmet"}[1h])                              helmet alerts/h
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

if TYPE_CHECKING:
    from ppe_guard.service import LiveService

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# Seconds. Model time is ~6-60 ms depending on backend; frame age adds queueing.
LATENCY_BUCKETS = (0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1.0)


class _ServiceCollector:
    """Reads the service's own counters when Prometheus scrapes."""

    def __init__(self, get_service: Callable[[], LiveService | None]) -> None:
        self.get_service = get_service

    def collect(self):
        s = self.get_service()
        if s is None:  # idle: no source chosen yet
            up = GaugeMetricFamily("ppe_source_up", "1 while the source delivers frames")
            up.add_metric([], 0)
            yield up
            return
        g = s.grabber
        for name, doc, value in (
            ("ppe_frames_captured", "Frames read from the source", g.captured),
            ("ppe_frames_dropped", "Frames replaced before processing (overload)", g.dropped),
            ("ppe_frames_processed", "Frames run through detection and rules", s.monitor.frames),
        ):
            c = CounterMetricFamily(name, doc)
            c.add_metric([], value)
            yield c
        for name, doc, value in (
            ("ppe_people_in_view", "People tracked in the latest frame",
             len(s.snapshot.meta.get("people", []))),
            ("ppe_active_alerts", "Alerts currently open", len(s.monitor.active)),
            ("ppe_viewers", "Connected video viewers", s.viewers),
            ("ppe_source_up", "1 while the source delivers frames, 0 after an error or end",
             int(g.error is None and not g.finished)),
        ):
            gauge = GaugeMetricFamily(name, doc)
            gauge.add_metric([], value)
            yield gauge


class Telemetry:
    def __init__(self, get_service: Callable[[], LiveService | None]) -> None:
        self.registry = CollectorRegistry()
        self.model_latency = Histogram(
            "ppe_model_latency_seconds", "Detector time per frame (preprocess, model, NMS)",
            buckets=LATENCY_BUCKETS, registry=self.registry,
        )
        self.frame_age = Histogram(
            "ppe_frame_age_seconds", "Time from capture until the result is published",
            buckets=LATENCY_BUCKETS, registry=self.registry,
        )
        self.alerts = Counter(
            "ppe_alerts", "Compliance alerts raised", ["item", "zone"], registry=self.registry,
        )
        self.registry.register(_ServiceCollector(get_service))

    def observe_frame(self, model_ms: float, age_ms: float) -> None:
        self.model_latency.observe(model_ms / 1000)
        self.frame_age.observe(age_ms / 1000)

    def observe_event(self, ev: dict) -> None:
        if ev["kind"] == "violation":
            self.alerts.labels(item=ev["item"], zone=ev["zone"] or "none").inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)
