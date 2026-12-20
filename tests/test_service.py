"""Web service and capture thread, with a fake detector and synthetic frames (no weights)."""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ppe_guard.config import AppConfig, RulesConfig
from ppe_guard.live import FrameGrabber
from ppe_guard.monitor import Monitor
from ppe_guard.schema import Detection, FrameResult, StageTimings
from ppe_guard.service import LiveService, create_app


class FakeSource:
    """Stands in for VideoSource: `n` gray frames at `fps`."""

    def __init__(self, uri, n=400, fps=200.0, fail=False):
        self.n, self.fps, self.fail = n, fps, fail
        self.size = (320, 240)
        self.is_live = False

    def __enter__(self):
        if self.fail:
            raise RuntimeError("camera unplugged")
        return self

    def __exit__(self, *exc):
        pass

    def __iter__(self):
        for _ in range(self.n):
            yield np.full((240, 320, 3), 90, np.uint8)


class FakeDetector:
    """Always sees one worker without a helmet, wearing a vest."""

    device = "fake"

    def predict(self, frame, frame_index=0):
        dets = [
            Detection(100, 50, 160, 230, 0.9, 0, "person"),
            Detection(115, 45, 145, 75, 0.8, 3, "no_helmet"),
            Detection(105, 90, 155, 160, 0.8, 2, "vest"),
        ]
        return FrameResult(frame_index, dets, StageTimings(1.0, 2.0, 0.5))


def make_client(fail=False, n=400):
    cfg = AppConfig(rules=RulesConfig(grace_seconds=0.2))
    service = LiveService(
        cfg, Monitor(cfg, detector=FakeDetector()), loop_source=False,
        source_factory=lambda uri: FakeSource(uri, n=n, fail=fail),
    )
    return TestClient(create_app(cfg, service))


def wait_for(predicate, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_health_stats_and_alert_flow():
    with make_client() as client:
        assert client.get("/health").json()["status"] == "ok"
        assert wait_for(lambda: client.get("/api/stats").json()["alerts_raised"] == 1)
        stats = client.get("/api/stats").json()
        assert stats["device"] == "fake" and stats["frames_processed"] > 0
        (event,) = client.get("/api/events").json()
        assert (event["kind"], event["item"], event["track_id"], event["id"]) == (
            "violation", "helmet", 1, 1)
        (alert,) = client.get("/api/alerts").json()
        assert alert["item"] == "helmet"
        (person,) = client.get("/api/people").json()
        assert (person["helmet"], person["vest"], person["alerting"]) == (
            "no_helmet", "vest", ["helmet"])
        assert client.get("/api/events", params={"after_id": 1}).json() == []


def test_websocket_sends_metadata_then_jpeg_and_every_event():
    with make_client() as client, client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["type"] == "hello"
        seen_events = []
        for _ in range(200):
            meta = ws.receive_json()
            if meta["type"] != "frame":
                continue
            seen_events += meta["events"]
            jpeg = ws.receive_bytes()
            assert jpeg[:2] == b"\xff\xd8"  # JPEG magic number
            ws.send_text("ack")
            if seen_events:
                break
        assert [e["kind"] for e in seen_events] == ["violation"]
        assert meta["people"][0]["id"] == 1


def test_dashboard_is_served():
    with make_client() as client:
        page = client.get("/")
        assert page.status_code == 200 and "PPE Guard" in page.text


def test_capture_failure_reported_by_health():
    with make_client(fail=True) as client:
        assert wait_for(lambda: client.get("/health").status_code == 503)
        assert "camera unplugged" in client.get("/health").json()["error"]


def test_grabber_keeps_only_the_newest_frame():
    grabber = FrameGrabber("x", source_factory=lambda uri: FakeSource(uri, n=50, fps=500.0))
    grabber.start()
    assert wait_for(lambda: grabber.finished)
    frame = grabber.get(timeout=0.1)
    assert frame.index == 49                 # the newest one, not the oldest
    assert grabber.dropped == 49             # nobody consumed: all others were dropped
    assert frame.timestamp_s == pytest.approx(49 / 500)
    assert grabber.get(timeout=0.05) is None  # the slot is empty after taking it


def test_websocket_stops_sending_without_acks():
    """Flow control: a viewer that never acks gets at most 2 frames, not a backlog."""
    with make_client(n=2000) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()  # hello
        images = 0
        start = time.time()
        while time.time() - start < 1.0 and images < 3:
            meta = ws.receive_json()
            if meta["type"] == "frame":
                ws.receive_bytes()
                images += 1
                if images == 2:
                    break
        assert images == 2
        ws.send_text("ack")          # one credit back -> exactly one more frame flows
        while ws.receive_json()["type"] != "frame":
            pass
        assert ws.receive_bytes()[:2] == b"\xff\xd8"


def test_prometheus_metrics():
    with make_client() as client:
        assert wait_for(lambda: client.get("/api/stats").json()["alerts_raised"] == 1)
        text = client.get("/metrics").text
        lines = {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1])
                 for line in text.splitlines() if line and not line.startswith("#")}
        assert lines['ppe_alerts_total{item="helmet",zone="site"}'] == 1
        assert lines["ppe_frames_processed_total"] > 0
        assert lines["ppe_model_latency_seconds_count"] > 0
        assert lines["ppe_source_up"] in (0, 1)  # the 400-frame fake source may have ended
        assert "ppe_frame_age_seconds_bucket" in text
