"""Web service: analyse a video source in the background; clients watch over HTTP / WebSocket.

Sources (one is analysed at a time; switching starts a fresh tracker, rules and report):
  demo      the configured demo clip, looped
  upload    a video file the user uploaded; played once at its own frame rate, then a report
  camera    the user's BROWSER camera: the page sends frames over /ws/camera. This works the
            same when the server is in the cloud, which a server-side webcam would not
  stream    a CCTV / IP-camera URL (rtsp://, http://). Only if `service.allow_stream_urls`:
            on a public server it would let anyone make the server open any address (SSRF)

Threads and why:
  frame-grabber  reads the source at its own pace into a one-slot mailbox (live.py); for the
                 browser camera, the WebSocket handler fills the mailbox instead
  processor      takes the newest frame, runs Monitor (detect, track, rules, draw), encodes
                 JPEG only when someone is watching, and publishes an immutable snapshot
  event loop     (uvicorn/asyncio) serves requests; it only READS snapshots, so a slow client
                 can never slow down detection

All sources share ONE loaded model (SharedDetector); each has its own Monitor.

Each WebSocket viewer gets the newest snapshot, and at most 2 frames it hasn't acknowledged.
A viewer that falls behind skips frames instead of building a backlog in network buffers;
events are never skipped (each viewer tracks the last event id it has received).

Endpoints:
  GET  /                      dashboard (static HTML)
  GET  /health                liveness: 200 ok (also when idle), 503 if the source failed
  GET  /metrics               Prometheus metrics (telemetry.py)
  GET  /api/capabilities      which sources this server offers, upload limit
  GET  /api/source            the source being analysed and its state
  POST /api/source/demo       analyse the demo clip
  POST /api/source/upload     upload a video (multipart field "file") and analyse it
  POST /api/source/stream     {"url": "rtsp://..."}: analyse a CCTV / IP camera
  POST /api/source/stop       stop analysing (an uploaded file is deleted)
  GET  /api/summary           report: people, verdicts, alerts (summary.py)
  GET  /api/snapshots/{id}.jpg  photo of the person when alert {id} fired
  GET  /api/stats             FPS, latency percentiles, frame age, drops, people, alerts
  GET  /api/people            people in view now, with helmet/vest state
  GET  /api/alerts            alerts currently open
  GET  /api/events            recent events, newest first (?limit=, ?after_id=)
  GET  /api/config            zones and rule settings
  GET  /stream.mjpg           MJPEG stream (works in an <img> tag, VLC, curl)
  WS   /ws                    viewer: JSON metadata (text) + JPEG frames (binary); client acks
  WS   /ws/camera             browser camera: client sends JPEG frames, server acks each one
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from ppe_guard.config import AppConfig
from ppe_guard.live import FrameGrabber, PushGrabber
from ppe_guard.metrics import LatencyTracker
from ppe_guard.monitor import Monitor, SharedDetector, make_detector
from ppe_guard.summary import SessionSummary
from ppe_guard.telemetry import CONTENT_TYPE, Telemetry
from ppe_guard.video import VideoSource, redact_url

log = logging.getLogger(__name__)
DASHBOARD = Path(__file__).parent / "dashboard" / "index.html"
WS_IN_FLIGHT = 2      # frames a viewer may have unacknowledged
STATS_EVERY_S = 0.5   # stats are sent at most this often per viewer
VIDEO_TYPES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
STREAM_SCHEMES = {"rtsp", "rtsps", "rtmp", "http", "https"}
CAMERA_MAX_SIDE = 1280  # larger browser frames are scaled down before analysis


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Everything clients may read about one processed frame. Never mutated after creation."""

    seq: int
    jpeg: bytes | None
    meta: dict


def required_items(cfg: AppConfig) -> tuple[str, ...]:
    """Items any zone requires (both when no zones are configured)."""
    if not cfg.rules.zones:
        return ("helmet", "vest")
    return tuple(i for i in ("helmet", "vest") if any(i in z.require for z in cfg.rules.zones))


class LiveService:
    """One source being analysed: its grabber, processor thread, events, report."""

    def __init__(
        self, cfg: AppConfig, monitor: Monitor | None = None, loop_source: bool = True,
        source_factory=VideoSource, jpeg_quality: int = 80, *, uri: str | None = None,
        kind: str = "file", label: str | None = None, grabber: FrameGrabber | None = None,
        on_close=None, telemetry: Telemetry | None = None,
    ) -> None:
        self.cfg = cfg
        self.monitor = monitor or Monitor(cfg)
        uri = uri if uri is not None else cfg.source.uri
        self.grabber = grabber or FrameGrabber(uri, loop=loop_source,
                                               source_factory=source_factory)
        self.kind, self.label = kind, label or uri
        self.jpeg_quality = jpeg_quality
        self.snapshot = Snapshot(0, None, {})
        self.viewers = 0  # connected video clients; JPEG encoding is skipped when 0
        self.processing = LatencyTracker()  # one processed frame, wall clock
        self.frame_age = LatencyTracker()   # capture -> published snapshot
        self.summary = SessionSummary(required_items(cfg))
        self.started_at = time.time()
        self._events: deque[dict] = deque(maxlen=1000)
        self._event_id = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="processor", daemon=True)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._new_frame: asyncio.Event | None = None
        self._events_file = None
        self._on_close = on_close
        self.done = False  # processor finished (source ended, failed or stopped)
        self.telemetry = telemetry or Telemetry(lambda: self)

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
        if self._thread.is_alive():
            self._thread.join(timeout=5)
        if self._events_file:
            self._events_file.close()
            self._events_file = None
        if self._on_close:
            self._on_close()
            self._on_close = None

    @property
    def state(self) -> str:
        if self.grabber.error:
            return "error"
        return "finished" if self.done else "running"

    def info(self) -> dict:
        return {"kind": self.kind, "label": self.label, "state": self.state,
                "error": self.grabber.error, "started_at": self.started_at}

    # ---------- processor thread ----------
    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                frame = self.grabber.get(timeout=0.5)
                if frame is None:
                    if self.grabber.finished:
                        break
                    continue
                self._process(frame)
        finally:
            self.done = True
            if self._loop is not None and not self._loop.is_closed():
                with suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._wake)

    def _process(self, frame) -> None:
        t0 = time.perf_counter()
        out = self.monitor.process(frame.image, frame.index, frame.timestamp_s,
                                   hud_stats=self.processing.summary())
        self.summary.update(out.people, frame.timestamp_s)
        boxes = {p.track.track_id: (p.track.x1, p.track.y1, p.track.x2, p.track.y2)
                 for p in out.people}
        for ev in out.events:
            ev = self._record_event(asdict(ev))
            self.summary.add_event(ev, frame.image, boxes.get(ev["track_id"]))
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

    def _record_event(self, ev: dict) -> dict:
        with self._lock:
            self._event_id += 1
            ev = {"id": self._event_id, **ev}
            self._events.append(ev)
        self.telemetry.observe_event(ev)
        level = logging.WARNING if ev["kind"] == "violation" else logging.INFO
        log.log(level, "event %s", ev)
        if self._events_file:
            self._events_file.write(json.dumps({"source": self.label, **ev}) + "\n")
            self._events_file.flush()
        return ev

    def _wake(self) -> None:
        """Runs on the event loop: release everyone waiting, arm a fresh event."""
        event, self._new_frame = self._new_frame, asyncio.Event()
        event.set()

    # ---------- read side (event loop) ----------
    async def next_snapshot(self, after_seq: int, timeout: float = 0.5) -> Snapshot | None:
        if self.snapshot.seq > after_seq:
            return self.snapshot
        if self._new_frame is not None and not self.done:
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
            "source": self.label,
            "source_kind": self.kind,
            "state": self.state,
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
            "video_time_s": round(self.summary.last_s, 1),
            "viewers": self.viewers,
            "source_finished": g.finished,
            "error": g.error,
        }


class SourceManager:
    """Owns the shared model and the source being analysed; switches between sources."""

    def __init__(self, cfg: AppConfig, detector=None, source_factory=VideoSource) -> None:
        self.cfg = cfg
        self.source_factory = source_factory
        self._detector = SharedDetector(detector) if detector is not None else None
        self._detector_lock = threading.Lock()
        self.current: LiveService | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.telemetry = Telemetry(lambda: self.current)
        self._switch = threading.Lock()
        self.upload_dir = Path(tempfile.mkdtemp(prefix="ppe-guard-uploads-"))

    def detector(self) -> SharedDetector:
        with self._detector_lock:  # loaded once, on first use
            if self._detector is None:
                self._detector = SharedDetector(make_detector(self.cfg))
            return self._detector

    def detector_info(self) -> dict:
        d = self._detector
        return {"device": d.device if d else None, "weights": self.cfg.model.weights}

    def adopt(self, service: LiveService) -> LiveService:
        """Make an already-built service current (tests inject one)."""
        service.telemetry = self.telemetry
        return self._replace(service)

    def start(self, uri: str, kind: str, label: str | None = None, *, loop_source: bool = False,
              grabber: FrameGrabber | None = None, on_close=None) -> LiveService:
        service = LiveService(
            self.cfg, Monitor(self.cfg, detector=self.detector()), loop_source=loop_source,
            source_factory=self.source_factory, uri=uri, kind=kind, label=label,
            grabber=grabber, on_close=on_close, telemetry=self.telemetry,
        )
        return self._replace(service)

    def _replace(self, service: LiveService) -> LiveService:
        with self._switch:
            old, self.current = self.current, service
            if old is not None:
                old.stop()  # the previous source's report is discarded with it
            service.start(self.loop)
        return service

    def stop(self) -> None:
        with self._switch:
            old, self.current = self.current, None
        if old is not None:
            old.stop()

    def close(self) -> None:
        self.stop()
        shutil.rmtree(self.upload_dir, ignore_errors=True)


def _person(p) -> dict:
    t = p.track
    return {
        "id": t.track_id, "box": [round(v, 1) for v in (t.x1, t.y1, t.x2, t.y2)],
        "zone": p.zone, "helmet": p.head, "vest": p.torso,
        "alerting": list(p.alerting), "pending": list(p.pending),
    }


def _kind_of(uri: str) -> str:
    return "stream" if "://" in uri else "device" if uri.isdigit() else "file"


class StreamRequest(BaseModel):
    url: str


def check_stream_url(url: str) -> str:
    """Accept only network-camera URLs: never local files or devices."""
    url = url.strip()
    parts = urlparse(url)
    if parts.scheme.lower() not in STREAM_SCHEMES or not parts.hostname:
        raise HTTPException(400, "Use a camera URL like rtsp://user:pass@192.168.1.20:554/stream1"
                                 " (rtsp, rtsps, rtmp, http or https)")
    return url


def create_app(
    cfg: AppConfig, service: LiveService | None = None, *, initial_source: str | None = None,
    loop_initial: bool = True, detector=None, source_factory=VideoSource,
) -> FastAPI:
    """`service` or `detector` + `source_factory` can be injected (tests use fakes).

    `initial_source` (a path, URL or webcam index) starts analysing at once; otherwise the
    server starts idle and the dashboard asks the user to pick a source.
    """
    manager = SourceManager(cfg, detector=detector, source_factory=source_factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager.loop = asyncio.get_running_loop()
        app.state.manager = manager
        if service is not None:
            manager.adopt(service)
        elif initial_source is not None:
            kind = _kind_of(initial_source)
            if initial_source == cfg.service.demo_video:
                kind = "demo"
            manager.start(initial_source, kind,
                          redact_url(initial_source) if kind == "stream" else initial_source,
                          loop_source=loop_initial and kind in ("file", "demo"))
        try:
            yield
        finally:
            manager.close()

    app = FastAPI(title="PPE Guard", version="0.2.0", lifespan=lifespan)

    def current() -> LiveService | None:
        return manager.current

    def need_current() -> LiveService:
        s = manager.current
        if s is None:
            raise HTTPException(404, "No source is being analysed")
        return s

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(DASHBOARD)

    @app.get("/health")
    def health():
        s = current()
        if s is None:
            return {"status": "ok", "source": None}
        ok = s.grabber.error is None
        body = {"status": "ok" if ok else "error", "error": s.grabber.error,
                "source_finished": s.grabber.finished, "frames_processed": s.monitor.frames,
                "source": s.info()}
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(manager.telemetry.render(), media_type=CONTENT_TYPE)

    # ---------- choosing a source ----------
    @app.get("/api/capabilities")
    def capabilities():
        demo = cfg.service.demo_video
        return {
            "demo": bool(demo and Path(demo).exists()),
            "upload": {"max_mb": cfg.service.max_upload_mb, "types": sorted(VIDEO_TYPES)},
            "camera": True,
            "stream_urls": cfg.service.allow_stream_urls,
            "model": manager.detector_info(),
            "rules": {"grace_seconds": cfg.rules.grace_seconds,
                      "clear_seconds": cfg.rules.clear_seconds,
                      "zones": [z.name for z in cfg.rules.zones],
                      "required": list(required_items(cfg))},
        }

    @app.get("/api/source")
    def source():
        s = current()
        return s.info() if s else None

    @app.post("/api/source/demo")
    def start_demo():
        demo = cfg.service.demo_video
        if not demo or not Path(demo).exists():
            raise HTTPException(404, "No demo video is configured on this server")
        return manager.start(demo, "demo", "Demo video", loop_source=True).info()

    @app.post("/api/source/upload")
    async def upload(file: UploadFile):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in VIDEO_TYPES:
            raise HTTPException(415, f"Unsupported file type. Use one of: "
                                     f"{', '.join(sorted(VIDEO_TYPES))}")
        limit = cfg.service.max_upload_mb * 1024 * 1024
        path = manager.upload_dir / f"{uuid.uuid4().hex}{suffix}"  # never the user's name
        size = 0
        try:
            with path.open("wb") as out:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(413, f"File is larger than "
                                                 f"{cfg.service.max_upload_mb} MB")
                    out.write(chunk)
            await asyncio.to_thread(_check_video, source_factory, str(path))
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        label = Path(file.filename or "upload").name[:120]
        started = await asyncio.to_thread(
            manager.start, str(path), "upload", label,
            on_close=lambda: path.unlink(missing_ok=True),  # uploads are not kept
        )
        return started.info()

    @app.post("/api/source/stream")
    def start_stream(req: StreamRequest):
        if not cfg.service.allow_stream_urls:
            raise HTTPException(403, "Camera URLs are disabled on this server. Run PPE Guard "
                                     "on the camera's network to connect CCTV.")
        url = check_stream_url(req.url)
        return manager.start(url, "stream", redact_url(url)).info()

    @app.post("/api/source/stop")
    def stop_source():
        manager.stop()
        return {"stopped": True}

    @app.get("/api/summary")
    def summary():
        s = need_current()
        return {"source": s.info(), **s.summary.report()}

    @app.get("/api/snapshots/{event_id}.jpg")
    def snapshot(event_id: int):
        jpeg = need_current().summary.snapshots.get(event_id)
        if jpeg is None:
            raise HTTPException(404, "No snapshot for this event")
        return Response(jpeg, media_type="image/jpeg")

    # ---------- reading the analysis ----------
    @app.get("/api/stats")
    def stats():
        s = current()
        return s.stats() if s else {"state": "idle", **manager.detector_info()}

    @app.get("/api/people")
    def people():
        s = current()
        return s.snapshot.meta.get("people", []) if s else []

    @app.get("/api/alerts")
    def alerts():
        s = current()
        if s is None:
            return []
        return [{"track_id": k[0], "item": k[1], **asdict(ev)}
                for k, ev in list(s.monitor.active.items())]

    @app.get("/api/events")
    def events(limit: int = Query(50, ge=1, le=1000), after_id: int = Query(0, ge=0)):
        s = current()
        return list(reversed(s.events(after_id, limit))) if s else []

    @app.get("/api/config")
    def config():
        return {"rules": cfg.rules.model_dump(), "tracker": cfg.tracker.model_dump(),
                "model": {"weights": cfg.model.weights, "image_size": cfg.model.image_size,
                          "conf_threshold": cfg.model.conf_threshold}}

    @app.get("/stream.mjpg")
    async def mjpeg():
        s = need_current()

        async def frames():
            s.viewers += 1
            seq = 0
            try:
                while manager.current is s:
                    snap = await s.next_snapshot(seq)
                    if snap is None:
                        if s.done:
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
        """Viewer. Flow-controlled: at most WS_IN_FLIGHT unacknowledged frames.

        Without this, a viewer slower than the camera gets frames piling up in network
        buffers, and what it shows falls further behind. The client sends any text message
        ("ack") after showing a frame; until then it only gets the NEWEST frame later.
        When the source changes, the viewer follows it and gets a {"type": "source"} message.
        """
        await socket.accept()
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
        watching: LiveService | None = None
        announced = False  # the client has been told which source (or none) it is seeing
        seq, last_event, last_stats, last_state = 0, 0, 0.0, None
        try:
            await socket.send_json({"type": "hello", "config": config(),
                                    "capabilities": capabilities()})
            while not reader.done():
                s = current()
                if s is not watching or not announced:  # switched or stopped: follow it
                    announced = True
                    if watching is not None:
                        watching.viewers -= 1
                    watching = s
                    if s is not None:
                        s.viewers += 1
                    seq, last_event, last_state = 0, 0, None
                    # The client drops the old source's frames, so their acks never come:
                    # start the new source with full credit, or the viewer would stall.
                    credits = WS_IN_FLIGHT
                    can_send.set()
                    await socket.send_json({"type": "source",
                                            "source": s.info() if s else None})
                if s is None:
                    await asyncio.sleep(0.25)
                    continue
                if s.state != last_state:
                    last_state = s.state
                    await socket.send_json({"type": "source", "source": s.info()})
                credit = asyncio.create_task(can_send.wait())
                await asyncio.wait({credit, reader}, return_when=asyncio.FIRST_COMPLETED,
                                   timeout=0.5)
                credit.cancel()
                if reader.done():
                    break  # client disconnected
                if not can_send.is_set():
                    continue  # no credit yet: re-check the source, then wait again
                snap = await s.next_snapshot(seq)
                now = time.monotonic()
                stats = s.stats() if now - last_stats >= STATS_EVERY_S else None
                if stats:
                    last_stats = now
                new_events = s.events(after_id=last_event)
                if new_events:
                    last_event = new_events[-1]["id"]
                if snap is None:
                    if stats or new_events:
                        await socket.send_json({"type": "stats", "stats": stats,
                                                "events": new_events})
                    if s.done:
                        await asyncio.sleep(0.25)  # nothing new will come: don't spin
                    continue
                seq = snap.seq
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
            if watching is not None:
                watching.viewers -= 1

    @app.websocket("/ws/camera")
    async def camera(socket: WebSocket):
        """The browser camera as a source. The page sends one JPEG (binary message), the server
        puts it in the mailbox and acks once it has been analysed; then the page sends the next.
        So at most one frame is in flight: the camera never builds a backlog, at any speed.
        """
        await socket.accept()
        grabber = PushGrabber()
        s = await asyncio.to_thread(manager.start, "camera", "camera", "Your camera",
                                    grabber=grabber)
        try:
            await socket.send_json({"type": "ready", "max_side": CAMERA_MAX_SIDE})
            while manager.current is s:
                data = await socket.receive_bytes()
                image = await asyncio.to_thread(_decode_jpeg, data)
                if image is None:
                    await socket.send_json({"type": "error", "message": "not a JPEG image"})
                    continue
                before = s.snapshot.seq
                grabber.push(image)
                for _ in range(20):  # wait for this frame's result, at most ~10 s
                    if await s.next_snapshot(before) is not None or s.done:
                        break
                await socket.send_json({"type": "ack", "seq": s.snapshot.seq})
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            grabber.close()  # the report stays available until another source starts

    return app


def _check_video(source_factory, path: str) -> None:
    """Reject files OpenCV cannot decode, before replacing the current source."""
    try:
        with source_factory(path) as src:
            if next(iter(src), None) is None:
                raise ValueError("no frames")
    except Exception as exc:
        raise HTTPException(422, f"Could not read this video ({exc})") from exc


def _decode_jpeg(data: bytes) -> np.ndarray | None:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    if max(h, w) > CAMERA_MAX_SIDE:
        scale = CAMERA_MAX_SIDE / max(h, w)
        image = cv2.resize(image, (round(w * scale), round(h * scale)))
    return image
