"""Pre/post-processing for exported models. Pure NumPy/OpenCV: no weights needed."""

import numpy as np
import pytest

from ppe_guard.backends import Letterbox, decode, letterbox, nms

NAMES = {0: "person", 1: "helmet"}


def test_letterbox_wide_frame_is_centered_with_gray_bars():
    frame = np.full((540, 960, 3), 255, dtype=np.uint8)  # 16:9
    out, box = letterbox(frame, 960)
    assert out.shape == (960, 960, 3)
    assert box == Letterbox(scale=1.0, pad_x=0, pad_y=210)
    assert (out[0, 0] == 114).all() and (out[480, 480] == 255).all()


def test_decode_undoes_letterbox_and_filters():
    box = Letterbox(scale=0.5, pad_x=0, pad_y=10)
    rows = np.array([
        [10, 20, 30, 40, 0.9, 1],   # kept
        [0, 0, 5, 5, 0.1, 0],       # below threshold
    ], dtype=np.float32)
    (d,) = decode(rows, box, (200, 200, 3), conf=0.25, names=NAMES)
    assert (d.x1, d.y1, d.x2, d.y2) == (20, 20, 60, 60)
    assert d.label == "helmet" and d.confidence == pytest.approx(0.9)


def test_decode_clips_to_frame_and_filters_classes():
    rows = np.array([[-10, -10, 500, 500, 0.9, 0], [0, 0, 1, 1, 0.9, 1]], dtype=np.float32)
    dets = decode(rows, Letterbox(1.0, 0, 0), (100, 200, 3), 0.25, NAMES, classes=[0])
    assert len(dets) == 1
    assert (dets[0].x1, dets[0].y1, dets[0].x2, dets[0].y2) == (0, 0, 200, 100)


def _raw(candidates):
    """Build a one-to-many output (1, 4 + 2, N) from (cx, cy, w, h, score0, score1) rows."""
    return np.array(candidates, dtype=np.float32).T[None]


def test_nms_removes_same_class_overlap_but_keeps_other_classes():
    raw = _raw([
        [50, 50, 20, 20, 0.9, 0.0],   # person
        [51, 50, 20, 20, 0.8, 0.0],   # duplicate person -> suppressed
        [50, 50, 20, 20, 0.0, 0.7],   # helmet in the same place -> kept (other class)
        [200, 200, 10, 10, 0.05, 0.0],  # low score -> dropped before NMS
    ])
    rows = nms(raw, conf=0.25, iou=0.5)
    assert rows.shape == (2, 6)
    assert rows[:, 5].tolist() == [0, 1]
    np.testing.assert_allclose(rows[0, :4], [40, 40, 60, 60])  # center format -> corners


def test_nms_with_nothing_above_threshold():
    assert nms(_raw([[5, 5, 2, 2, 0.1, 0.1]]), conf=0.5, iou=0.5).shape == (0, 6)


def test_letterbox_auto_pads_only_to_stride():
    """Dynamic-shape models: a 16:9 frame at 960 becomes 960x544, not 960x960."""
    frame = np.zeros((540, 960, 3), np.uint8)
    square, _ = letterbox(frame, 960)
    rect, box = letterbox(frame, 960, auto=True)
    assert square.shape[:2] == (960, 960)
    assert rect.shape[:2] == (544, 960)
    assert (box.scale, box.pad_x, box.pad_y) == (1.0, 0, 2)
