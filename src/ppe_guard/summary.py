"""The report for one analysed source: who was seen, who complied, every alert with a photo.

Fed once per processed frame by the service (`update`). Kept separate from the rules engine:
rules decide WHEN to alert; the summary only remembers what happened, for the report a person
reads after an uploaded video ends (or at any moment for a live source).

Per person (track ID) it counts, over the frames where the person was inside a zone, how
often each item was seen worn, seen missing, or not visible. Verdicts:
  violation   at least one alert was raised for this person
  compliant   no alert, and the required items were seen worn in most frames where visible
  unclear     no alert, but helmet or vest was rarely visible (back turned, cut off, too small)
People seen for less than MIN_SECONDS are left out: brief tracks are usually detector flicker.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import cv2
import numpy as np

from ppe_guard.schema import PersonStatus

MIN_SECONDS = 1.0       # shorter tracks are not reported as people
VISIBLE_SHARE = 0.3     # an item must be visible in this share of frames to judge it
MAX_SNAPSHOTS = 200     # memory bound: oldest snapshots are forgotten first


@dataclass
class _Person:
    first_s: float
    last_s: float
    frames: int = 0
    zone_frames: int = 0
    zones: set[str] = field(default_factory=set)
    # item -> state -> frames, state in {"worn", "missing", "unknown"}
    seen: dict[str, dict[str, int]] = field(default_factory=lambda: {
        "helmet": {"worn": 0, "missing": 0, "unknown": 0},
        "vest": {"worn": 0, "missing": 0, "unknown": 0},
    })
    alerts: list[dict] = field(default_factory=list)


def _state(value: str, item: str) -> str:
    return "worn" if value == item else "missing" if value == f"no_{item}" else "unknown"


class SessionSummary:
    def __init__(self, required: tuple[str, ...] = ("helmet", "vest")) -> None:
        self.required = required
        self.people: dict[int, _Person] = {}
        self.events: list[dict] = []
        self.snapshots: OrderedDict[int, bytes] = OrderedDict()
        self.frames = 0
        self.first_s: float | None = None
        self.last_s = 0.0

    def update(self, statuses: list[PersonStatus], timestamp_s: float) -> None:
        self.frames += 1
        if self.first_s is None:
            self.first_s = timestamp_s
        self.last_s = timestamp_s
        for st in statuses:
            p = self.people.get(st.track.track_id)
            if p is None:
                p = self.people[st.track.track_id] = _Person(timestamp_s, timestamp_s)
            p.last_s = timestamp_s
            p.frames += 1
            if st.zone is None:
                continue  # outside every zone: no rules apply, nothing to judge
            p.zone_frames += 1
            p.zones.add(st.zone)
            p.seen["helmet"][_state(st.head, "helmet")] += 1
            p.seen["vest"][_state(st.torso, "vest")] += 1

    def add_event(self, ev: dict, frame: np.ndarray | None = None, box=None) -> None:
        """Record an event; for a violation, keep a JPEG crop of the person at that moment."""
        self.events.append(ev)
        if ev["kind"] == "violation":
            p = self.people.get(ev["track_id"])
            if p is not None:
                p.alerts.append(ev)
            if frame is not None and box is not None:
                jpeg = _crop_jpeg(frame, box)
                if jpeg:
                    self.snapshots[ev["id"]] = jpeg
                    ev["snapshot"] = True
                    while len(self.snapshots) > MAX_SNAPSHOTS:
                        self.snapshots.popitem(last=False)

    def report(self) -> dict:
        people = []
        for track_id, p in sorted(self.people.items()):
            if p.last_s - p.first_s < MIN_SECONDS or not p.zone_frames:
                continue
            items = {item: _item_verdict(p.seen[item]) for item in ("helmet", "vest")}
            if p.alerts:
                verdict = "violation"
            elif all(items[i]["status"] == "worn" for i in self.required):
                verdict = "compliant"
            else:
                verdict = "unclear"
            people.append({
                "id": track_id, "verdict": verdict,
                "first_s": round(p.first_s, 1), "last_s": round(p.last_s, 1),
                "zones": sorted(p.zones), "items": items,
                "alerts": [{"id": a["id"], "item": a["item"], "timestamp_s": a["timestamp_s"],
                            "snapshot": bool(a.get("snapshot"))} for a in p.alerts],
            })
        counts = {v: sum(1 for p in people if p["verdict"] == v)
                  for v in ("compliant", "violation", "unclear")}
        judged = counts["compliant"] + counts["violation"]
        violations = [e for e in self.events if e["kind"] == "violation"]
        return {
            "duration_s": round(self.last_s - (self.first_s or 0.0), 1),
            "frames_analysed": self.frames,
            "people_seen": len(people),
            **{f"people_{k}": v for k, v in counts.items()},
            # Share of judged people with no alert; None when nobody could be judged.
            "compliance_rate": round(counts["compliant"] / judged, 3) if judged else None,
            "alerts": len(violations),
            "alerts_by_item": {i: sum(1 for e in violations if e["item"] == i)
                               for i in ("helmet", "vest")},
            "people": people,
            "events": violations,
        }


def _item_verdict(seen: dict[str, int]) -> dict:
    total = sum(seen.values())
    visible = seen["worn"] + seen["missing"]
    if not total or visible / total < VISIBLE_SHARE:
        status = "not visible"
    else:
        status = "worn" if seen["worn"] >= seen["missing"] else "missing"
    return {"status": status, "worn_share": round(seen["worn"] / visible, 2) if visible else None,
            "visible_share": round(visible / total, 2) if total else 0.0}


def _crop_jpeg(frame: np.ndarray, box, margin: float = 0.15, quality: int = 80) -> bytes | None:
    """The person's box plus a margin, as JPEG."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(int(x1 - mx), 0), max(int(y1 - my), 0)
    x2, y2 = min(int(x2 + mx), w), min(int(y2 + my), h)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    ok, buf = cv2.imencode(".jpg", frame[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None
