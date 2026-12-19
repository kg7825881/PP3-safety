"""Compliance rules: from tracked people + PPE boxes to alerts.

The detector answers "what is where". This module answers "is someone breaking a rule,
for long enough to alert?". Three steps per frame:

1. ASSOCIATE each PPE box with a person. A helmet / no_helmet box belongs to the person
   whose head band (top of the box) contains most of it; vest / no_vest to the torso band.
   Bands were measured on TRAINING labels (docs/04-tracking-rules.md).
2. ZONE: a person is in a zone if their feet (bottom-center of the box) are inside its
   polygon. Each zone lists the PPE it requires. Outside every zone, nothing is enforced.
3. TIME: per (person, item) a small state machine turns noisy frames into stable events:
     - a violation frame starts a candidate violation;
     - it becomes an ALERT once it has lasted `grace_seconds` AND at least
       `min_violation_ratio` of the frames where the item was visible showed the violation;
     - `clear_seconds` of compliant frames ends it ("resolved");
     - "unknown" frames (item not visible, e.g. head occluded) neither start nor end it.
   One flickering frame can't raise an alert, and one good frame can't silence it.

Time comes from the caller (video timestamps), so the logic is deterministic and testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ppe_guard.config import RulesConfig, ZoneConfig
from ppe_guard.schema import ComplianceEvent, Detection, PersonStatus, Track

HEAD_CLASSES = {"helmet", "no_helmet"}
TORSO_CLASSES = {"vest", "no_vest"}
ITEMS = {"helmet": "head", "vest": "torso"}  # required item -> which observation decides it


def band_overlap(person: Track, ppe: Detection, band: tuple[float, float]) -> float:
    """Share of the PPE box's area inside the person's horizontal band (0-1)."""
    h = person.y2 - person.y1
    bx1, by1, bx2, by2 = person.x1, person.y1 + band[0] * h, person.x2, person.y1 + band[1] * h
    w = min(bx2, ppe.x2) - max(bx1, ppe.x1)
    hh = min(by2, ppe.y2) - max(by1, ppe.y1)
    area = max(ppe.width * ppe.height, 1e-9)
    return max(w, 0) * max(hh, 0) / area


def associate(
    people: list[Track], ppe: list[Detection], cfg: RulesConfig
) -> dict[int, tuple[str, str]]:
    """Map track_id -> (head, torso) observations for this frame.

    Each PPE box goes to the one person it overlaps most (so a helmet between two workers
    isn't counted twice). Each person then takes the most confident box per band.
    """
    best: dict[tuple[int, str], Detection] = {}
    for det in ppe:
        if det.label in HEAD_CLASSES:
            part, band = "head", cfg.head_region
        elif det.label in TORSO_CLASSES:
            part, band = "torso", cfg.torso_region
        else:
            continue
        scored = [(band_overlap(p, det, band), p.track_id) for p in people]
        overlap, owner = max(scored, default=(0.0, -1))
        if overlap < cfg.min_overlap:
            continue
        key = (owner, part)
        if key not in best or det.confidence > best[key].confidence:
            best[key] = det
    return {
        p.track_id: (
            best[(p.track_id, "head")].label if (p.track_id, "head") in best else "unknown",
            best[(p.track_id, "torso")].label if (p.track_id, "torso") in best else "unknown",
        )
        for p in people
    }


def zone_of(
    track: Track, zones: list[ZoneConfig], frame_size: tuple[int, int]
) -> ZoneConfig | None:
    """First zone whose polygon contains the person's feet."""
    w, h = frame_size
    fx, fy = track.foot
    # Feet are often cut off by the frame edge; judge by the lowest visible point.
    fx, fy = min(max(fx, 0), w - 1), min(max(fy, 0), h - 1)
    for zone in zones:
        poly = (np.array(zone.polygon) * [w, h]).astype(np.float32).reshape(-1, 1, 2)
        if cv2.pointPolygonTest(poly, (float(fx), float(fy)), False) >= 0:
            return zone
    return None


@dataclass
class _Violation:
    """Running state for one (person, item)."""

    started: float          # first violation frame
    zone: str
    last_seen: float
    bad: int = 0            # frames showing the violation
    known: int = 0          # frames where the item was visible either way
    good_since: float | None = None
    alerted: bool = False


@dataclass
class RulesEngine:
    cfg: RulesConfig = field(default_factory=RulesConfig)
    _open: dict[tuple[int, str], _Violation] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.zones = self.cfg.zones or [
            ZoneConfig(name="site", polygon=[(0, 0), (1, 0), (1, 1), (0, 1)])
        ]

    def update(
        self,
        people: list[Track],
        ppe: list[Detection],
        timestamp_s: float,
        frame_index: int,
        frame_size: tuple[int, int],
    ) -> tuple[list[PersonStatus], list[ComplianceEvent]]:
        cfg = self.cfg
        seen = associate(people, ppe, cfg)
        events: list[ComplianceEvent] = []
        statuses: list[PersonStatus] = []

        for person in people:
            head, torso = seen[person.track_id]
            zone = zone_of(person, self.zones, frame_size)
            observed = {"head": head, "torso": torso}
            for item, part in ITEMS.items():
                key = (person.track_id, item)
                state = self._open.get(key)
                if zone is None or item not in zone.require:
                    if state:  # walked out of the zone: stop enforcing
                        events += self._close(key, timestamp_s, frame_index, "left_zone")
                    continue
                obs = observed[part]
                if obs == f"no_{item}":
                    if state is None:
                        state = self._open[key] = _Violation(timestamp_s, zone.name, timestamp_s)
                    state.bad += 1
                    state.known += 1
                    state.good_since = None
                elif obs == item and state is not None:
                    state.known += 1
                    if state.good_since is None:
                        state.good_since = timestamp_s
                    if timestamp_s - state.good_since >= cfg.clear_seconds:
                        events += self._close(key, timestamp_s, frame_index, "compliant")
                        continue
                if state is None:
                    continue
                state.last_seen = timestamp_s
                lasted = timestamp_s - state.started
                if (
                    not state.alerted
                    and state.good_since is None  # only alert while the violation is visible
                    and lasted >= cfg.grace_seconds
                    and state.bad >= cfg.min_violation_ratio * state.known
                ):
                    state.alerted = True
                    events.append(ComplianceEvent(
                        "violation", person.track_id, item, state.zone,
                        timestamp_s, frame_index, round(lasted, 3),
                    ))

            statuses.append(PersonStatus(
                track=person,
                zone=zone.name if zone else None,
                head=head,
                torso=torso,
                alerting=tuple(i for i in ITEMS if self._is(person.track_id, i, alerted=True)),
                pending=tuple(i for i in ITEMS if self._is(person.track_id, i, alerted=False)),
            ))

        # People the tracker no longer reports: close their alerts after forget_seconds.
        for key, state in list(self._open.items()):
            if timestamp_s - state.last_seen > cfg.forget_seconds:
                events += self._close(key, timestamp_s, frame_index, "track_lost")
        return statuses, events

    def _is(self, track_id: int, item: str, alerted: bool) -> bool:
        state = self._open.get((track_id, item))
        return state is not None and state.alerted == alerted

    def _close(
        self, key: tuple[int, str], t: float, frame_index: int, reason: str
    ) -> list[ComplianceEvent]:
        state = self._open.pop(key)
        if not state.alerted:  # never alerted: nothing to resolve
            return []
        return [ComplianceEvent(
            "resolved", key[0], key[1], state.zone, t, frame_index,
            round(t - state.started, 3), reason,
        )]
