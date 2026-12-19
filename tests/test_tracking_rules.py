"""Tracker and rules engine on hand-made scenes. No model weights needed."""

import numpy as np
import pytest

from ppe_guard.config import RulesConfig, TrackerConfig, ZoneConfig
from ppe_guard.rules import RulesEngine, associate, band_overlap
from ppe_guard.schema import Detection, Track
from ppe_guard.tracking import ByteTracker, iou_matrix


def person(x, y=100, w=50, h=150, conf=0.9):
    return Detection(x, y, x + w, y + h, conf, 0, "person")


def item(label, x1, y1, x2, y2, conf=0.8):
    return Detection(x1, y1, x2, y2, conf, 1, label)


def track(tid=1, x=100, y=100, w=50, h=150):
    return Track(tid, x, y, x + w, y + h, 0.9, 10)


# ---------- tracker ----------

def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]], atol=1e-6)


def test_ids_stay_stable_for_two_walking_people():
    tr = ByteTracker()
    ids = set()
    for f in range(20):
        out = tr.update([person(100 + 3 * f), person(400 - 3 * f)], f)
        ids |= {t.track_id for t in out}
        assert len(out) == 2
    assert ids == {1, 2}


def test_same_id_after_short_occlusion():
    tr = ByteTracker(TrackerConfig(max_lost_frames=10))
    for f in range(10):
        (t,) = tr.update([person(100 + 4 * f)], f)
    for f in range(10, 15):  # hidden for 5 frames; Kalman keeps moving the box
        assert tr.update([], f) == []
    (t,) = tr.update([person(100 + 4 * 15)], 15)
    assert t.track_id == 1


def test_new_id_after_long_absence():
    tr = ByteTracker(TrackerConfig(max_lost_frames=3))
    tr.update([person(100)], 0)
    for f in range(1, 6):
        tr.update([], f)
    tr.update([person(100)], 6)  # tentative first
    (t,) = tr.update([person(100)], 7)
    assert t.track_id == 2


def test_low_score_detection_keeps_track_alive_but_never_starts_one():
    tr = ByteTracker()
    tr.update([person(100)], 0)
    (t,) = tr.update([person(102, conf=0.2)], 1)  # weak: partly hidden person
    assert t.track_id == 1
    assert tr.update([person(102, conf=0.2), person(400, conf=0.2)], 2)[0].track_id == 1
    assert len(tr.tracks) == 1  # the weak stranger did not start a track


def test_one_frame_false_positive_never_becomes_a_track():
    tr = ByteTracker()
    tr.update([person(100)], 0)
    out = tr.update([person(100), person(400)], 1)  # 400 appears once...
    assert [t.track_id for t in out] == [1]           # ...tentative, not reported
    out = tr.update([person(100)], 2)                 # ...and gone: dropped
    assert [t.track_id for t in out] == [1]
    assert len(tr.tracks) == 1


# ---------- association ----------

def test_band_overlap():
    p = track(x=100, y=100, h=100)  # head band (-0.1, 0.4) -> y 90..140
    assert band_overlap(p, item("helmet", 110, 95, 140, 120), (-0.1, 0.4)) == pytest.approx(1.0)
    assert band_overlap(p, item("helmet", 110, 130, 140, 150), (-0.1, 0.4)) == pytest.approx(0.5)


def test_helmet_goes_to_the_right_person_and_best_confidence_wins():
    a, b = track(1, x=100), track(2, x=300)
    ppe = [
        item("helmet", 110, 100, 140, 130, conf=0.6),
        item("no_helmet", 112, 100, 140, 130, conf=0.9),  # same head, more confident
        item("vest", 305, 150, 345, 220),
    ]
    seen = associate([a, b], ppe, RulesConfig())
    assert seen == {1: ("no_helmet", "unknown"), 2: ("unknown", "vest")}


def test_helmet_on_the_ground_is_not_anyones():
    p = track(x=100, y=100, h=150)
    assert associate([p], [item("helmet", 110, 230, 140, 250)], RulesConfig()) == {
        1: ("unknown", "unknown")
    }


# ---------- timed rules ----------

def run_frames(engine, frames, fps=10, people=None):
    """frames: list of head observations ('helmet' / 'no_helmet' / None) for one worker."""
    events = []
    p = people or track(1)
    for i, head in enumerate(frames):
        ppe = [item(head, p.x1 + 10, p.y1, p.x1 + 40, p.y1 + 30)] if head else []
        ppe.append(item("vest", p.x1 + 5, p.y1 + 40, p.x2 - 5, p.y1 + 110))
        _, ev = engine.update([p], ppe, i / fps, i, (640, 480))
        events += ev
    return events


def test_alert_only_after_grace_period():
    ev = run_frames(RulesEngine(RulesConfig(grace_seconds=3)), ["no_helmet"] * 31)
    assert [(e.kind, e.item, e.frame_index) for e in ev] == [("violation", "helmet", 30)]


def test_short_violation_never_alerts():
    ev = run_frames(RulesEngine(RulesConfig(grace_seconds=3, clear_seconds=1)),
                    ["no_helmet"] * 20 + ["helmet"] * 30)
    assert ev == []


def test_flicker_is_not_enough():
    # One violation frame in four for 5 s: below min_violation_ratio, no alert.
    ev = run_frames(RulesEngine(RulesConfig()), ["no_helmet", "helmet", "helmet", "helmet"] * 13)
    assert ev == []


def test_occlusion_neither_starts_nor_ends_a_violation():
    frames = ["no_helmet"] * 10 + [None] * 25 + ["no_helmet"]  # head hidden for 2.5 s
    ev = run_frames(RulesEngine(RulesConfig(grace_seconds=3)), frames)
    assert [e.kind for e in ev] == ["violation"]


def test_resolved_after_clear_seconds_of_compliance():
    frames = ["no_helmet"] * 35 + ["helmet"] * 11
    ev = run_frames(RulesEngine(RulesConfig(grace_seconds=3, clear_seconds=1)), frames)
    assert [(e.kind, e.reason) for e in ev] == [("violation", ""), ("resolved", "compliant")]
    assert ev[1].duration_s == pytest.approx(4.5)


def test_rules_apply_only_inside_zones_with_that_requirement():
    zones = [ZoneConfig(name="scaffold", polygon=[(0, 0), (0.5, 0), (0.5, 1), (0, 1)],
                        require=["helmet"])]
    inside, outside = track(1, x=100), track(2, x=500)  # frame 640 wide: x=320 splits
    engine = RulesEngine(RulesConfig(grace_seconds=1, zones=zones))
    events = []
    for i in range(15):
        ppe = [item("no_helmet", 110, 100, 140, 130), item("no_helmet", 510, 100, 540, 130),
               item("no_vest", 105, 150, 145, 220)]
        statuses, ev = engine.update([inside, outside], ppe, i / 10, i, (640, 480))
        events += ev
    assert [(e.track_id, e.item, e.zone) for e in events] == [(1, "helmet", "scaffold")]
    assert {s.track.track_id: s.zone for s in statuses} == {1: "scaffold", 2: None}


def test_alert_closes_when_person_disappears():
    engine = RulesEngine(RulesConfig(grace_seconds=1, forget_seconds=2))
    events = run_frames(engine, ["no_helmet"] * 12)
    for i in range(12, 40):
        events += engine.update([], [], i / 10, i, (640, 480))[1]
    assert [(e.kind, e.reason) for e in events] == [("violation", ""), ("resolved", "track_lost")]
