"""Capture on its own thread; hand the processor only the NEWEST frame.

Why: a camera produces frames at its own pace. If inference is slower for a moment and frames
wait in an unbounded queue, the system falls further and further behind real time (latency
grows without limit). With a one-slot "mailbox" the reader overwrites the frame that was not
picked up yet: the processor always works on the most recent picture, and we COUNT the drops
so the slowdown is visible instead of hidden.

For video files we pace reading to the file's frame rate, so a file behaves like a camera.
Each frame keeps its own index and video timestamp, so the rules' timers stay correct even
when frames in between are dropped.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from ppe_guard.video import VideoSource, redact_url


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    image: np.ndarray
    index: int            # position in the stream (counts dropped frames too)
    timestamp_s: float    # video time for files, seconds since start for live sources
    captured_at: float    # time.monotonic() when read: used to measure frame age


class FrameGrabber:
    def __init__(self, uri: str, loop: bool = False, source_factory=VideoSource) -> None:
        self.uri = uri
        self.loop = loop
        self._source_factory = source_factory
        self._slot: CapturedFrame | None = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self.captured = 0
        self.dropped = 0
        self.finished = False
        self.error: str | None = None
        self.fps = 0.0
        self.size = (0, 0)
        self._thread = threading.Thread(target=self._run, name="frame-grabber", daemon=True)

    def start(self) -> FrameGrabber:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=5)

    def get(self, timeout: float = 1.0) -> CapturedFrame | None:
        """Newest frame not yet taken, or None if none arrived within `timeout`."""
        with self._cond:
            if self._slot is None and not self.finished:
                self._cond.wait(timeout)
            frame, self._slot = self._slot, None
            return frame

    def _put(self, frame: CapturedFrame) -> None:
        with self._cond:
            if self._slot is not None:
                self.dropped += 1  # the processor never saw it: it was too slow
            self._slot = frame
            self.captured += 1
            self._cond.notify()

    def _run(self) -> None:
        index = 0
        offset = 0.0  # video time carried across loops of a file
        try:
            while not self._stop.is_set():
                with self._source_factory(self.uri) as source:
                    self.fps, self.size = source.fps, source.size
                    live = source.is_live
                    start = time.monotonic()
                    ts = None
                    for i, image in enumerate(source):
                        if self._stop.is_set():
                            return
                        if live:
                            ts = time.monotonic() - start + offset
                        else:
                            ts = offset + i / source.fps
                            # Pace a file like a camera: wait until this frame is "due".
                            delay = start + i / source.fps - time.monotonic()
                            if delay > 0:
                                time.sleep(delay)
                        self._put(CapturedFrame(image, index, ts, time.monotonic()))
                        index += 1
                if ts is None or live or not self.loop:
                    break  # empty source, camera ended, or a file played once
                offset = ts + 1 / source.fps
        except Exception as exc:  # surface to the API instead of dying silently
            # Never surface a camera password, whatever the library put in its message.
            self.error = f"{type(exc).__name__}: {exc}".replace(self.uri, redact_url(self.uri))
        finally:
            self._finish()

    def _finish(self) -> None:
        with self._cond:
            self.finished = True
            self._cond.notify_all()


class PushGrabber(FrameGrabber):
    """Frames arrive from outside (a browser camera over WebSocket) instead of being read.

    Same mailbox, same counters, so the processor and the stats don't know the difference.
    Timestamps are seconds since the first frame: a camera is a live source.
    """

    def __init__(self, label: str = "browser camera") -> None:
        super().__init__(label)
        self._index = 0
        self._t0: float | None = None

    def start(self) -> PushGrabber:
        return self  # no reading thread: push() is called by the WebSocket handler

    def stop(self) -> None:
        self._finish()

    def push(self, image: np.ndarray) -> None:
        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now
        elapsed = now - self._t0
        self.size = (image.shape[1], image.shape[0])
        self._put(CapturedFrame(image, self._index, elapsed, now))
        self._index += 1
        if elapsed > 0:
            self.fps = self._index / elapsed

    def close(self) -> None:
        """The camera was turned off: the processor ends after the last frame."""
        self._finish()
