"""Choosing sources in the service: demo, upload, CCTV URL, browser camera; and the report."""

import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_service import FakeDetector, FakeSource, wait_for

from ppe_guard.config import AppConfig, RulesConfig, ServiceConfig
from ppe_guard.schema import PersonStatus, Track
from ppe_guard.service import create_app
from ppe_guard.summary import SessionSummary


def make_app(tmp_path, **service):
    demo = tmp_path / "demo.mp4"
    demo.write_bytes(b"not decoded: FakeSource ignores the file")
    cfg = AppConfig(rules=RulesConfig(grace_seconds=0.2),
                    service=ServiceConfig(demo_video=str(demo), **service))
    return create_app(cfg, detector=FakeDetector(),
                      source_factory=lambda uri: FakeSource(uri, n=400))


def test_starts_idle_and_says_so(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        assert client.get("/api/source").json() is None
        assert client.get("/health").json() == {"status": "ok", "source": None}
        assert client.get("/api/stats").json()["state"] == "idle"
        assert client.get("/api/people").json() == []
        caps = client.get("/api/capabilities").json()
        assert caps["demo"] and caps["stream_urls"] and caps["upload"]["max_mb"] == 500
        with client.websocket_connect("/ws") as ws:
            assert ws.receive_json()["type"] == "hello"
            assert ws.receive_json() == {"type": "source", "source": None}


def test_demo_then_report_with_snapshot(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        info = client.post("/api/source/demo").json()
        assert (info["kind"], info["state"]) == ("demo", "running")
        assert wait_for(lambda: client.get("/api/summary").json()["people_seen"] == 1)
        report = client.get("/api/summary").json()
        (person,) = report["people"]
        assert person["verdict"] == "violation"
        assert person["items"]["helmet"]["status"] == "missing"
        assert person["items"]["vest"]["status"] == "worn"
        assert report["alerts_by_item"] == {"helmet": 1, "vest": 0}
        assert report["compliance_rate"] == 0.0
        (event,) = report["events"]
        assert event["snapshot"]
        photo = client.get(f"/api/snapshots/{event['id']}.jpg")
        assert photo.headers["content-type"] == "image/jpeg" and photo.content[:2] == b"\xff\xd8"
        assert client.get("/api/snapshots/999.jpg").status_code == 404


def test_upload_is_analysed_once_then_deleted(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        res = client.post("/api/source/upload",
                          files={"file": ("site walk.mp4", b"\x00" * 1000, "video/mp4")})
        assert res.status_code == 200, res.text
        assert (res.json()["kind"], res.json()["label"]) == ("upload", "site walk.mp4")
        manager = client.app.state.manager
        (stored,) = list(manager.upload_dir.iterdir())  # saved under a random name
        assert stored.name != "site walk.mp4"
        assert wait_for(lambda: client.get("/api/source").json()["state"] == "finished")
        assert client.get("/api/summary").json()["alerts"] == 1
        client.post("/api/source/stop")
        assert not stored.exists()  # uploads are not kept
        assert client.get("/api/source").json() is None


def test_upload_rejects_wrong_type_and_too_large(tmp_path):
    with TestClient(make_app(tmp_path, max_upload_mb=1)) as client:
        bad = client.post("/api/source/upload", files={"file": ("x.exe", b"MZ", "video/mp4")})
        assert bad.status_code == 415
        big = client.post("/api/source/upload",
                          files={"file": ("x.mp4", b"\x00" * (1024 * 1024 + 1), "video/mp4")})
        assert big.status_code == 413
        assert not list(client.app.state.manager.upload_dir.iterdir())  # nothing left behind
        assert client.get("/api/source").json() is None  # the failed upload changed nothing


def test_stream_url_checks_and_password_is_hidden(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        for url in ("file:///etc/passwd", "/dev/video0", "0", "rtsp://"):
            assert client.post("/api/source/stream", json={"url": url}).status_code == 400
        res = client.post("/api/source/stream",
                          json={"url": "rtsp://admin:secret@10.0.0.5:554/stream1"})
        assert res.status_code == 200
        assert "secret" not in res.text and res.json()["label"].startswith("rtsp://admin:***@")
        assert "secret" not in client.get("/api/stats").text


def test_failed_stream_error_hides_the_password(tmp_path):
    def unreachable(uri):
        from ppe_guard.video import VideoSource
        return VideoSource("rtsp://admin:secret@127.0.0.1:9/none")  # closed port: fails fast

    cfg = AppConfig(service=ServiceConfig(demo_video=None))
    with TestClient(create_app(cfg, detector=FakeDetector(), source_factory=unreachable)) as c:
        c.post("/api/source/stream", json={"url": "rtsp://admin:secret@127.0.0.1:9/none"})
        assert wait_for(lambda: c.get("/api/source").json()["state"] == "error", timeout=15)
        for path in ("/api/source", "/api/stats", "/health"):
            text = c.get(path).text
            assert "secret" not in text and "admin:***@127.0.0.1" in text, path


def test_stream_urls_can_be_turned_off(tmp_path):
    with TestClient(make_app(tmp_path, allow_stream_urls=False)) as client:
        assert not client.get("/api/capabilities").json()["stream_urls"]
        res = client.post("/api/source/stream", json={"url": "rtsp://10.0.0.5/live"})
        assert res.status_code == 403


def test_browser_camera_frames_are_analysed(tmp_path):
    ok, jpeg = cv2.imencode(".jpg", np.full((240, 320, 3), 90, np.uint8))
    with TestClient(make_app(tmp_path)) as client, client.websocket_connect("/ws/camera") as cam:
        assert cam.receive_json()["type"] == "ready"
        for _ in range(5):
            cam.send_bytes(jpeg.tobytes())
            assert cam.receive_json()["type"] == "ack"
        cam.send_bytes(b"not an image")
        assert cam.receive_json()["type"] == "error"
        source = client.get("/api/source").json()
        assert (source["kind"], source["state"]) == ("camera", "running")
        assert client.get("/api/stats").json()["frames_processed"] == 5
        assert client.get("/api/people").json()[0]["helmet"] == "no_helmet"


def _next_source_message(ws, timeout=5.0):
    """Skip frames (JSON + binary JPEG, acked like the dashboard) until a "source" message."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        message = ws.receive()
        if message.get("bytes") is not None:
            ws.send_text("ack")
        elif message.get("text") and '"type":"source"' in message["text"].replace(" ", ""):
            return json.loads(message["text"])["source"]
    raise AssertionError("no source message")


def test_viewer_follows_a_source_switch(tmp_path):
    with TestClient(make_app(tmp_path)) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()  # hello
        assert ws.receive_json()["source"] is None
        client.post("/api/source/demo")
        assert _next_source_message(ws)["kind"] == "demo"
        client.post("/api/source/stream", json={"url": "rtsp://10.0.0.5/live"})
        source = _next_source_message(ws)
        while source["kind"] == "demo":  # a late state update from the old source
            source = _next_source_message(ws)
        assert source["kind"] == "stream"


def _status(track_id, head, torso, zone="site"):
    return PersonStatus(Track(track_id, 0, 0, 10, 20, 0.9, 1), zone, head, torso)


def test_summary_verdicts():
    s = SessionSummary()
    for i in range(30):  # 3 s at 10 FPS
        t = i / 10
        s.update([_status(1, "helmet", "vest"),
                  _status(2, "unknown", "unknown"),         # never visible -> unclear
                  _status(3, "no_helmet", "vest", zone=None)], t)  # outside zones -> left out
    s.update([_status(4, "helmet", "vest")], 3.0)          # one frame -> too short
    report = s.report()
    verdicts = {p["id"]: p["verdict"] for p in report["people"]}
    assert verdicts == {1: "compliant", 2: "unclear"}
    assert report["compliance_rate"] == 1.0
    assert report["people"][1]["items"]["helmet"]["status"] == "not visible"


@pytest.mark.parametrize("box", [(0, 0, 2, 2), (5000, 5000, 6000, 6000)])
def test_snapshot_skipped_for_tiny_or_offscreen_boxes(box):
    s = SessionSummary()
    ev = {"id": 1, "kind": "violation", "track_id": 1, "item": "helmet"}
    s.add_event(ev, np.zeros((100, 100, 3), np.uint8), box)
    assert not s.snapshots and "snapshot" not in ev
