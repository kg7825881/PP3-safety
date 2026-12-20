"""Web service: the monitor runs in the background; clients watch it over HTTP and WebSocket.

Threads and why:
  frame-grabber  reads the camera/file at its own pace into a one-slot mailbox (live.py)
  processor      takes the newest frame, runs Monitor (detect, track, rules, draw), encodes
                 JPEG only when someone is watching, and publishes an immutable snapshot
  event loop     (uvicorn/asyncio) serves requests; it only READS snapshots, so a slow client
                 can never slow down detection

Each WebSocket viewer gets the newest snapshot, and at most 2 frames it hasn't acknowledged.
A viewer that falls behind skips frames instead of building a backlog in network buffers;
events are never skipped (each viewer tracks the last event id it has received).

Endpoints:
  GET  /                 dashboard (static HTML)
  GET  /health           liveness: 200 ok, 503 if capture failed
  GET  /metrics          Prometheus metrics (telemetry.py)
  GET  /api/stats        FPS, latency percentiles, frame age, drops, people, alerts
  GET  /api/people       people in view now, with helmet/vest state
  GET  /api/alerts       alerts currently open
  GET  /api/events       recent events, newest first (?limit=, ?after_id=)
  GET  /api/config       zones and rule settings
  GET  /stream.mjpg      MJPEG stream (works in an <img> tag, VLC, curl)
  WS   /ws               JSON metadata (text) + JPEG frames (binary); client acks each frame
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from ppe_guard.config import AppConfig
from ppe_guard.live import FrameGrabber
from ppe_guard.metrics import LatencyTracker
from ppe_guard.monitor import Monitor
from ppe_guard.telemetry import CONTENT_TYPE, Telemetry
from ppe_guard.video import VideoSource

log = logging.getLogger(__name__)
DASHBOARD = Path(__file__).parent / "dashboard" / "index.html"
WS_IN_FLIGHT = 2      # frames a viewer may have unacknowledged
STATS_EVERY_S = 0.5   # stats are sent at most this often per viewer


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Everything clients may read about one processed frame. Never mutated after creation."""

    seq: int
    jpeg: bytes | None
    meta: dict


class LiveService:
    def __init__(
        self, cfg: AppConfig, monitor: Monitor | None = None, loop_source: bool = True,
        source_factory=VideoSource, jpeg_quality: int = 80,
    ) -> None:
        self.cfg = cfg
        self.monitor = monitor or Monitor(cfg)
        self.grabber = FrameGrabber(cfg.source.uri, loop=loop_source,
                                    source_factory=source_factory)
        self.jpeg_quality = jpeg_quality
        self.snapshot = Snapshot(0, None, {})
        self.viewers = 0  # connected video clients; JPEG encoding is skipped when 0
        self.processing = LatencyTracker()  # one processed frame, wall clock
        self.frame_age = LatencyTracker()   # capture -> published snapshot
        self._events: deque[dict] = deque(maxlen=1000)
        self._event_id = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="processor", daemon=True)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._new_frame: asyncio.Event | None = None
        self._events_file = None
        self.telemetry = Telemetry(self)

    # ---------- lifecycle ----------
    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._new_frame = asyncio.Event()
        if self.cfg.output.events_path:
            Path(self.cfg.output.events_path).parent.mkdir(parents=True, exist_ok=True)
            self._events_file = open(self.cfg.output.events_path, "a")  # noqa: SIM115
        self.grabber.start()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.grabber.stop()
        self._thread.join(timeout=5)
        if self._events_file:
            self._events_file.close()

    # ---------- processor thread ----------
    def _run(self) -> None:
        while not self._stop.is_set():
            frame = self.grabber.get(timeout=0.5)
            if frame is None:
                if self.grabber.finished:
                    break
                continue
            t0 = time.perf_counter()
            out = self.monitor.process(frame.image, frame.index, frame.timestamp_s,
                                       hud_stats=self.processing.summary())
            for ev in out.events:
                self._record_event(asdict(ev))
            jpeg = None
            if self.viewers:
                ok, buf = cv2.imencode(".jpg", frame.image,
                                       [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                jpeg = buf.tobytes() if ok else None
            self.processing.record((time.perf_counter() - t0) * 1000)
            age_ms = (time.monotonic() - frame.captured_at) * 1000
            self.frame_age.record(age_ms)
            self.telemetry.observe_frame(out.model_ms, age_ms)
            meta = {
                "frame_index": frame.index,
                "timestamp_s": round(frame.timestamp_s, 3),
                "captured_wall": time.time() - (time.monotonic() - frame.captured_at),
                "people": [_person(p) for p in out.people],
                "active_alerts": len(self.monitor.active),
                "last_event_id": self._event_id,
            }
            self.snapshot = Snapshot(self.snapshot.seq + 1, jpeg, meta)
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._wake)

    def _record_event(self, ev: dict) -> None:
        with self._lock:
            self._event_id += 1
            ev = {"id": self._event_id, **ev}
            self._events.append(ev)
        self.telemetry.observe_event(ev)
        level = logging.WARNING if ev["kind"] == "violation" else logging.INFO
        log.log(level, "event %s", ev)
        if self._events_file:
            self._events_file.write(json.dumps(ev) + "\n")
            self._events_file.flush()

    def _wake(self) -> None:
        """Runs on the event loop: release everyone waiting, arm a fresh event."""
        event, self._new_frame = self._new_frame, asyncio.Event()
        event.set()

    # ---------- read side (event loop) ----------
    async def next_snapshot(self, after_seq: int, timeout: float = 2.0) -> Snapshot | None:
        if self.snapshot.seq > after_seq:
            return self.snapshot
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._new_frame.wait(), timeout)
        return self.snapshot if self.snapshot.seq > after_seq else None

    def events(self, after_id: int = 0, limit: int = 100) -> list[dict]:
        with self._lock:
            newer = [e for e in self._events if e["id"] > after_id]
        return newer[-limit:]

    def stats(self) -> dict:
        m, g = self.monitor, self.grabber
        return {
            "device": m.device,
            "weights": self.cfg.model.weights,
            "source": self.cfg.source.uri,
            "source_fps": round(g.fps, 1),
            "frames_captured": g.captured,
            "frames_processed": m.frames,
            "frames_dropped": g.dropped,
            "drop_rate": round(g.dropped / max(g.captured, 1), 3),
            "processing_fps": self.processing.summary()["fps"],
            "processing_ms": self.processing.summary(),
            "model_ms": m.model_latency.summary(),
            "tracking_rules_ms": round(m.logic_latency.mean_ms, 3),
            "frame_age_ms": self.frame_age.summary(),
            "people_in_view": len(self.snapshot.meta.get("people", [])),
            "active_alerts": len(m.active),
            "alerts_raised": m.alerts_raised,
            "viewers": self.viewers,
            "source_finished": g.finished,
            "error": g.error,
        }


def _person(p) -> dict:
    t = p.track
    return {
        "id": t.track_id, "box": [round(v, 1) for v in (t.x1, t.y1, t.x2, t.y2)],
        "zone": p.zone, "helmet": p.head, "vest": p.torso,
        "alerting": list(p.alerting), "pending": list(p.pending),
    }


def create_app(cfg: AppConfig, service: LiveService | None = None) -> FastAPI:
    """`service` can be injected (tests use a fake detector and synthetic frames)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = service or LiveService(cfg)
        app.state.service = svc
        svc.start(asyncio.get_running_loop())
        try:
            yield
        finally:
            svc.stop()

    app = FastAPI(title="PPE Guard", version="0.1.0", lifespan=lifespan)

    def svc() -> LiveService:
        return app.state.service

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(DASHBOARD)

    @app.get("/health")
    def health():
        s = svc()
        ok = s.grabber.error is None
        body = {"status": "ok" if ok else "error", "error": s.grabber.error,
                "source_finished": s.grabber.finished, "frames_processed": s.monitor.frames}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(svc().telemetry.render(), media_type=CONTENT_TYPE)

    @app.get("/api/stats")
    def stats():
        return svc().stats()

    @app.get("/api/people")
    def people():
        return svc().snapshot.meta.get("people", [])

    @app.get("/api/alerts")
    def alerts():
        return [{"track_id": k[0], "item": k[1], **asdict(ev)}
                for k, ev in list(svc().monitor.active.items())]

    @app.get("/api/events")
    def events(limit: int = Query(50, ge=1, le=1000), after_id: int = Query(0, ge=0)):
        return list(reversed(svc().events(after_id, limit)))

    @app.get("/api/config")
    def config():
        return {"rules": cfg.rules.model_dump(), "tracker": cfg.tracker.model_dump(),
                "model": {"weights": cfg.model.weights, "image_size": cfg.model.image_size,
                          "conf_threshold": cfg.model.conf_threshold}}

    @app.get("/stream.mjpg")
    async def mjpeg():
        s = svc()

        async def frames():
            s.viewers += 1
            seq = 0
            try:
                while True:
                    snap = await s.next_snapshot(seq)
                    if snap is None:
                        if s.grabber.finished:
                            return
                        continue
                    seq = snap.seq
                    if snap.jpeg:
                        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                               + snap.jpeg + b"\r\n")
            finally:
                s.viewers -= 1

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        """Flow-controlled: at most WS_IN_FLIGHT unacknowledged frames per viewer.

        Without this, a viewer slower than the camera gets frames piling up in network
        buffers, and what it shows falls further behind. The client sends any text message
        ("ack") after showing a frame; until then it only gets the NEWEST frame later.
        """
        s = svc()
        await socket.accept()
        s.viewers += 1
        credits = WS_IN_FLIGHT
        can_send = asyncio.Event()
        can_send.set()

        async def read_acks():
            nonlocal credits
            while True:
                await socket.receive_text()
                credits = min(credits + 1, WS_IN_FLIGHT)
                can_send.set()

        reader = asyncio.create_task(read_acks())
        seq, last_event, last_stats = 0, 0, 0.0
        try:
            await socket.send_json({"type": "hello", "config": config()})
            while not reader.done():
                credit = asyncio.create_task(can_send.wait())
                await asyncio.wait({credit, reader}, return_when=asyncio.FIRST_COMPLETED)
                credit.cancel()
                if reader.done():
                    break  # client disconnected
                snap = await s.next_snapshot(seq)
                now = time.monotonic()
                stats = s.stats() if now - last_stats >= STATS_EVERY_S else None
                if stats:
                    last_stats = now
                if snap is None:
                    if stats:
                        await socket.send_json({"type": "stats", "stats": stats})
                    continue
                seq = snap.seq
                new_events = s.events(after_id=last_event)
                if new_events:
                    last_event = new_events[-1]["id"]
                msg = {"type": "frame", "seq": seq, **snap.meta, "events": new_events}
                if stats:
                    msg["stats"] = stats
                await socket.send_json(msg)
                if snap.jpeg:
                    await socket.send_bytes(snap.jpeg)
                    credits -= 1
                    if credits <= 0:
                        can_send.clear()
        except (WebSocketDisconnect, RuntimeError):
            pass  # client went away
        finally:
            reader.cancel()
            s.viewers -= 1

    return app
