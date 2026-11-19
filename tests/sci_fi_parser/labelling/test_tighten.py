"""Tests for sci_fi_parser.labelling.tighten."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from sci_fi_parser.labelling.tighten import tighten_box


def _rotated_text(angle: float, text: str = "Jan 2024", size: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """A blank image with ``text`` drawn at ``angle`` degrees, plus the text's upright box."""

    src = np.full((size, size), 255, np.uint8)
    cv2.putText(src, text, (40, size // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_8)
    ys, xs = np.nonzero(src == 0)
    upright = np.array(
        [
            [xs.min(), ys.min()],
            [xs.max() + 1, ys.min()],
            [xs.max() + 1, ys.max() + 1],
            [xs.min(), ys.max() + 1],
        ],
        dtype=np.float64,
    )
    matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    rotated = cv2.warpAffine(src, matrix, (size, size), borderValue=255)
    rotated_box = (np.hstack([upright, np.ones((4, 1))]) @ matrix.T)[:, :2]
    return rotated, rotated_box


def _grow(points: np.ndarray, px: float) -> np.ndarray:
    """Grow an oriented box by ``px`` on every side, keeping centre and angle."""

    p0, p1, _, p3 = points
    u = p1 - p0
    v = p3 - p0
    w = np.linalg.norm(u)
    h = np.linalg.norm(v)
    u = u / w
    v = v / h
    c = points.mean(axis=0)
    hw, hh = w / 2 + px, h / 2 + px
    return np.array([c - u * hw - v * hh, c + u * hw - v * hh, c + u * hw + v * hh, c - u * hw + v * hh])


def _expected_tight(rotated: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Ink extent of the rotated image projected on the box axes, plus 1 px padding."""

    p0, p1, _, p3 = box
    u = p1 - p0
    v = p3 - p0
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    _, binary = cv2.threshold(rotated, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = binary == 0 if np.count_nonzero(binary == 0) < np.count_nonzero(binary) else binary == 255
    ys, xs = np.nonzero(ink)
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    t = points @ u
    s = points @ v
    t0, t1, s0, s1 = t.min() - 1, t.max() + 2, s.min() - 1, s.max() + 2

    def ts2xy(tt: float, ss: float) -> np.ndarray:
        return tt * u + ss * v

    return np.array([ts2xy(t0, s0), ts2xy(t1, s0), ts2xy(t1, s1), ts2xy(t0, s1)])


@pytest.mark.parametrize("angle", [0, 45, 90, -45, -90])
def test_tighten_matches_ink_bounds(angle: float) -> None:
    rotated, box = _rotated_text(angle)
    grown = _grow(box, 6.0)
    out = np.asarray(tighten_box(rotated, grown.tolist()))
    expected = _expected_tight(rotated, box)
    assert out.shape == (4, 2)
    assert np.abs(out - expected).max() <= 1.0


def test_tighten_matches_ink_bounds_on_color_image() -> None:
    rotated, box = _rotated_text(45)
    color = cv2.cvtColor(rotated, cv2.COLOR_GRAY2BGR)
    grown = _grow(box, 6.0)
    out = np.asarray(tighten_box(color, grown.tolist()))
    expected = _expected_tight(rotated, box)
    assert np.abs(out - expected).max() <= 1.0


def test_tighten_without_ink_returns_box_unchanged() -> None:
    blank = np.full((100, 100), 255, np.uint8)
    points = [[10, 10], [50, 10], [50, 30], [10, 30]]
    assert tighten_box(blank, points) == [[float(x), float(y)] for x, y in points]


def test_tighten_discards_components_under_2px() -> None:
    rotated, box = _rotated_text(0)
    grown = _grow(box, 20.0)  # wide enough to also cover a dot left of the text
    # A 1-px dot inside the grown box must be discarded; a 2-px blob must not.
    with_dot = rotated.copy()
    with_dot[140, 30] = 0
    out_with = np.asarray(tighten_box(with_dot, grown.tolist()))
    out_without = np.asarray(tighten_box(rotated, grown.tolist()))
    assert np.abs(out_with - out_without).max() <= 1.0
    with_blob = rotated.copy()
    with_blob[140:142, 30] = 0  # 2 px area
    out_blob = np.asarray(tighten_box(with_blob, grown.tolist()))
    assert np.abs(out_blob - out_without).max() > 1.0  # the blob extends the box


def test_tighten_degenerate_box_unchanged() -> None:
    image = np.full((50, 50), 255, np.uint8)
    cv2.putText(image, "abc", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 1, cv2.LINE_8)
    points = [[10, 10], [11, 10], [11, 40], [10, 40]]  # width 1 < 2
    assert tighten_box(image, points) == [[float(x), float(y)] for x, y in points]
