"""Tighten an oriented text box to its ink (spec section 4.3, "Tighten").

The box is grown by 3 px, warped to an upright crop, thresholded with Otsu, and the
ink (the minority class) is measured after discarding connected components under
2 px area. The new box is the ink extent plus 1 px padding on every side, mapped
back to the original angle. With no ink the box is returned unchanged.
"""

from __future__ import annotations

import cv2
import numpy as np

# Pixels grown on every side of the box before warping, so edge ink of neighbouring
# labels is not mistaken for this box's ink.
_GROW_PX = 3.0
# Padding added on every side of the measured ink extent.
_PAD_PX = 1.0
# Connected components smaller than this many pixels are noise, not ink.
_MIN_COMPONENT_AREA = 2
# Boxes smaller than this cannot be warped meaningfully.
_MIN_SIDE_PX = 2.0


def tighten_box(image: np.ndarray, points: list[list[float]]) -> list[list[float]]:
    """Return ``points`` tightened to the ink inside the oriented box they define.

    Args:
        image: The chart image (BGR or grayscale) in native pixels.
        points: Four ``[x, y]`` points, clockwise from the top-left corner of the text
            in its reading direction.

    Returns:
        Four ``[x, y]`` points in the same order, or ``points`` unchanged when the box
        holds no ink.
    """

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    original = [[float(x), float(y)] for x, y in pts]
    if pts.shape != (4, 2):
        return original
    p0, p1, _, p3 = pts
    u = p1 - p0
    v = p3 - p0
    w = float(np.linalg.norm(u))
    h = float(np.linalg.norm(v))
    if w < _MIN_SIDE_PX or h < _MIN_SIDE_PX:
        return original
    u /= w
    v /= h
    centre = pts.mean(axis=0)
    half_w = w / 2.0 + _GROW_PX
    half_h = h / 2.0 + _GROW_PX
    # The grown box, same centre and angle, corners in the order TL, TR, BR, BL.
    corners = np.array(
        [
            centre - u * half_w - v * half_h,
            centre + u * half_w - v * half_h,
            centre + u * half_w + v * half_h,
            centre - u * half_w + v * half_h,
        ]
    )
    crop_w = max(int(round(2 * half_w)), 1)
    crop_h = max(int(round(2 * half_h)), 1)
    dst = np.array([[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]], dtype=np.float64)
    to_crop = cv2.getPerspectiveTransform(corners.astype(np.float32), dst.astype(np.float32))
    crop = cv2.warpPerspective(image, to_crop, (crop_w, crop_h), borderValue=(255, 255, 255))
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop[..., :3], cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Ink is the minority class, whether text is dark on light or light on dark.
    ink = binary == 0 if np.count_nonzero(binary == 0) < np.count_nonzero(binary) else binary == 255
    mask, _ = _kept_components(ink.astype(np.uint8))
    if mask is None:
        return original
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    new_crop = np.array(
        [
            [x0 - _PAD_PX, y0 - _PAD_PX],
            [x1 + 1 + _PAD_PX, y0 - _PAD_PX],
            [x1 + 1 + _PAD_PX, y1 + 1 + _PAD_PX],
            [x0 - _PAD_PX, y1 + 1 + _PAD_PX],
        ],
        dtype=np.float32,
    )
    to_original = cv2.getPerspectiveTransform(dst.astype(np.float32), corners.astype(np.float32))
    homogeneous = np.hstack([new_crop, np.ones((4, 1), dtype=np.float32)])
    mapped = (homogeneous @ to_original.T)[:, :2]
    return [[float(x), float(y)] for x, y in mapped]


def _kept_components(ink: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Ink mask with connected components under the minimum area removed.

    Returns ``(None, stats)`` when no component survives, else the mask where kept
    components are 1 and ``stats`` of the full labelling.
    """

    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(ink.shape, dtype=np.uint8)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= _MIN_COMPONENT_AREA:
            keep[labels == index] = 1
    if not np.any(keep):
        return None, stats
    return keep, stats
