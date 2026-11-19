"""Use what is drawn beside an axis's labels: tick marks, and labels OCR did not read."""

from __future__ import annotations

import cv2
import numpy as np

from ..models import (
    ExtrapolationLimits,
    OcrBox,
    OcrOutput,
    OcrToken,
    ParsedNumber,
    RoleAssignment,
    RoleInferenceResult,
    YCalibrationResult,
)
from ..normalization import parse_numeric_token

# Labels sit a pixel or two off their ticks, which is around 1% of a small chart's axis.
_STRIP_WIDTH_SHARE = 0.06
_MIN_STRIP_PIXELS = 12
_SEARCH_LABEL_HEIGHTS = 0.6
_MIN_SEARCH_PIXELS = 4.0
_MIN_LINE_CONTRAST = 12.0
_MAX_LINE_THICKNESS = 4
_NEIGHBOURHOOD_PIXELS = 6
_MIN_SHARE_WITH_TICK = 0.6
_MAX_OFFSET_SPREAD_PIXELS = 2.0
# With this many drawn rows the scale is refitted on them, not just shifted.
_MIN_REFIT_LABELS = 3
# Grid of labels: every gap must be a whole number of the smallest one.
_MIN_GRID_LABELS = 2
_SMALLEST_GAP_CLUSTER = 1.3
_MAX_GRID_MISFIT = 0.2
# Ink stands out from the background about as much as the labels that were read, which may
# be pale grey; it must sit centred where the label should be.
_INK_SHARE_OF_LABEL_CONTRAST = 0.5
_MIN_INK_CONTRAST = 25.0
_MIN_INK_PIXELS = 4
# An axis line through the box is ink too, but no taller than a line.
_MIN_INK_HEIGHT_SHARE = 0.4
_MAX_INK_OFFSET_HEIGHTS = 0.35
_MAX_DECIMALS = 6
_CURRENCY_SIGNS = ("$", "€", "£", "¥")


def _line_near(contrast: np.ndarray, row: float, reach: float) -> float | None:
    """The centre of a thin dark line within ``reach`` of a row, weighted by its contrast."""

    first, last = max(int(round(row - reach)), 0), min(int(round(row + reach)) + 1, contrast.size)
    window = contrast[first:last]
    if window.size < 3:
        return None
    base = float(np.median(contrast[max(first - _NEIGHBOURHOOD_PIXELS, 0) : last + _NEIGHBOURHOOD_PIXELS]))
    peak = float(window.max())
    if peak - base < _MIN_LINE_CONTRAST:
        return None
    strong = window >= base + (peak - base) / 2
    rows = np.arange(first, last)[strong]
    if rows.max() - rows.min() > _MAX_LINE_THICKNESS:
        return None
    return float(np.average(rows, weights=window[strong] - base))


def align_to_tick_marks(
    image: np.ndarray, ocr: OcrOutput, calibration: YCalibrationResult
) -> YCalibrationResult:
    """Shift a fitted y-axis scale onto the lines beside its labels.

    Looks in a strip just right of the labels, where tick marks and gridlines start. With
    three or more lines the scale is refitted on them, since OCR box centres jitter by a
    pixel; with fewer it is shifted by their common offset. A chart with too few lines,
    or lines that disagree on the offset, keeps the positions of its labels.
    """

    if not calibration.succeeded or calibration.slope is None or calibration.intercept is None:
        return calibration
    token_by_id = {token.token_id: token for token in ocr.tokens}
    tokens = [token_by_id[label.token_id] for label in calibration.inliers]
    if len(tokens) < 2:
        return calibration

    gray = image if image.ndim == 2 else cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
    start = int(max(token.box.right for token in tokens)) + 1
    width = max(int(_STRIP_WIDTH_SHARE * gray.shape[1]), _MIN_STRIP_PIXELS)
    strip = gray[:, start : start + width].astype(float)
    if strip.shape[1] < 3:
        return calibration
    contrast = np.abs(strip - np.median(strip, axis=0, keepdims=True)).mean(axis=1)

    reach = max(
        float(np.median([token.box.height for token in tokens])) * _SEARCH_LABEL_HEIGHTS, _MIN_SEARCH_PIXELS
    )
    lines = {
        label.token_id: line
        for label, token in zip(calibration.inliers, tokens, strict=True)
        if (line := _line_near(contrast, token.box.center_y, reach)) is not None
    }
    offsets = [line - token_by_id[token_id].box.center_y for token_id, line in lines.items()]
    if (
        len(offsets) < max(2, _MIN_SHARE_WITH_TICK * len(tokens))
        or np.std(offsets) > _MAX_OFFSET_SPREAD_PIXELS
    ):
        return calibration

    offset = float(np.median(offsets))
    slope, intercept = calibration.slope, calibration.intercept - calibration.slope * offset
    if len(lines) >= _MIN_REFIT_LABELS:
        # the drawn rows are steadier than OCR box centres, which jitter by a pixel: refit on them
        values = {label.token_id: label.value for label in calibration.inliers}
        rows = np.array(list(lines.values()))
        fitted = np.array([values[token_id] for token_id in lines])
        if calibration.scale == "log":
            fitted = np.log10(fitted)
        if np.ptp(rows) > 0:
            slope, intercept = (float(term) for term in np.polyfit(rows, fitted, 1))
    aligned = calibration.model_copy(
        update={"slope": slope, "intercept": intercept, "tick_offset_pixels": offset}
    )
    limits = calibration.extrapolation_limits
    if limits is None:
        return aligned
    at_min, at_max = aligned.value_at(limits.pixel_y_min), aligned.value_at(limits.pixel_y_max)
    assert at_min is not None and at_max is not None
    aligned.extrapolation_limits = ExtrapolationLimits(
        pixel_y_min=limits.pixel_y_min,
        pixel_y_max=limits.pixel_y_max,
        value_at_pixel_y_min=at_min,
        value_at_pixel_y_max=at_max,
    )
    return aligned


def _crop(gray: np.ndarray, box: OcrBox) -> np.ndarray:
    left, top = max(int(box.left), 0), max(int(box.top), 0)
    return gray[top : int(box.bottom) + 1, left : int(box.right) + 1].astype(float)


def _label_contrast(gray: np.ndarray, box: OcrBox) -> float:
    crop = _crop(gray, box)
    return float(np.abs(crop - np.median(crop)).max()) if crop.size else 0.0


def _label_ink_at(gray: np.ndarray, box: OcrBox, contrast: float, line_height: float) -> bool:
    """Whether a label-sized box holds text-like ink centred on it."""

    crop = _crop(gray, box)
    if crop.size == 0:
        return False
    ink = np.abs(crop - np.median(crop)) >= contrast
    if int(ink.sum()) < _MIN_INK_PIXELS:
        return False
    rows = np.flatnonzero(ink.any(axis=1))
    centre = (rows[0] + rows[-1]) / 2
    tall_enough = rows[-1] - rows[0] + 1 >= _MIN_INK_HEIGHT_SHARE * line_height
    return bool(
        tall_enough and abs(centre - (crop.shape[0] - 1) / 2) <= _MAX_INK_OFFSET_HEIGHTS * crop.shape[0]
    )


def _decimals(text: str) -> int:
    digits = text.replace(",", ".").rpartition(".")[2]
    return len(digits) if "." in text.replace(",", ".") and digits.isdigit() else 0


def infer_missing_ticks(
    image: np.ndarray, ocr: OcrOutput, roles: RoleInferenceResult, calibration: YCalibrationResult
) -> tuple[OcrOutput, RoleInferenceResult, YCalibrationResult]:
    """Add value ticks OCR missed, wherever the labels' grid has a gap with a label's ink in it.

    The grid fixes their values, so these are inferred rather than read: confidence 0 and
    a reason saying so. Beyond the first and last labels it continues only while each
    next position is empty of other text but for a label's ink, and it does not cross zero
    or pass 100% unless the labels do. Within the labels, a token with no axis role may
    fill a position: it is a misread of the missing label. Log axes have no even grid, so
    they are left as they are.
    """

    if not calibration.succeeded or calibration.scale != "linear":
        return ocr, roles, calibration
    token_by_id = {token.token_id: token for token in ocr.tokens}
    labels = sorted(calibration.inliers, key=lambda label: label.pixel_y)
    if len(labels) < _MIN_GRID_LABELS:
        return ocr, roles, calibration
    tokens = [token_by_id[label.token_id] for label in labels]
    pixels = np.array([label.pixel_y for label in labels])
    values = np.array([label.value for label in labels])

    gaps = np.diff(pixels)
    pitch = float(np.median(gaps[gaps <= _SMALLEST_GAP_CLUSTER * gaps.min()]))
    if pitch <= 0:
        return ocr, roles, calibration
    steps = np.rint(gaps / pitch)
    if (steps < 1).any() or (np.abs(gaps / pitch - steps) > _MAX_GRID_MISFIT).any():
        return ocr, roles, calibration
    value_step = float(np.median(np.diff(values) / steps))

    right = float(np.median([token.box.right for token in tokens]))
    width = float(np.median([token.box.width for token in tokens]))
    height = float(np.median([token.box.height for token in tokens]))
    # Rotated labels have tall boxes, but a single digit of one is only a line high.
    line_height = min(width, height)
    gray = image if image.ndim == 2 else cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)

    def box_at(pixel: float) -> OcrBox:
        return OcrBox(
            left=max(right - width, 0.0), top=pixel - height / 2, right=right, bottom=pixel + height / 2
        )

    ink_contrast = max(
        _INK_SHARE_OF_LABEL_CONTRAST
        * float(np.median([_label_contrast(gray, token.box) for token in tokens])),
        _MIN_INK_CONTRAST,
    )
    role_by_id = {assignment.token_id: assignment.role for assignment in roles.assignments}
    axis_tokens = [token for token in ocr.tokens if role_by_id.get(token.token_id, "other") != "other"]
    # Beyond the labels, words are titles; a stray number or currency sign is what is left
    # of the missing label itself.
    text_tokens = [
        token
        for token in ocr.tokens
        if role_by_id.get(token.token_id, "other") != "other"
        or (
            token.normalized_text not in _CURRENCY_SIGNS
            and parse_numeric_token(token.normalized_text, cautious_corrections=True) is None
        )
    ]

    def free(box: OcrBox, blockers: list[OcrToken]) -> bool:
        middle = (box.top + box.bottom) / 2
        return (
            box.top >= 0
            and box.bottom <= gray.shape[0]
            and not any(
                token.box.left < box.right
                and token.box.right > box.left
                and token.box.top < middle + line_height / 2
                and token.box.bottom > middle - line_height / 2
                for token in blockers
            )
        )

    percent = all("%" in token.normalized_text for token in tokens)

    def in_domain(value: float) -> bool:
        low = min(values.min(), 0.0) if values.min() >= 0 else -np.inf
        high = max(values.max(), 100.0) if percent else np.inf
        return low <= value <= high

    found: list[tuple[float, float]] = []
    for pixel, value, step_count in zip(pixels[:-1], values[:-1], steps, strict=True):
        for step in range(1, int(step_count)):
            box = box_at(pixel + step * pitch)
            if free(box, axis_tokens) and _label_ink_at(gray, box, ink_contrast, line_height):
                found.append((pixel + step * pitch, value + step * value_step))
    for pixel, value, direction in ((pixels[0], values[0], -1), (pixels[-1], values[-1], 1)):
        step = 1
        while (
            in_domain(next_value := value + direction * step * value_step)
            and free(box := box_at(pixel + direction * step * pitch), text_tokens)
            and _label_ink_at(gray, box, ink_contrast, line_height)
        ):
            found.append((pixel + direction * step * pitch, next_value))
            step += 1
    # Labels off the fit sit on the grid but read wrong ("1000" for "10000").
    misread = {
        label.token_id: value
        for label in calibration.outliers
        if abs((offset := (label.pixel_y - pixels[0]) / pitch) - round(offset)) <= _MAX_GRID_MISFIT
        and (value := float(values[0] + round(offset) * value_step)) is not None
        and in_domain(value)
    }
    if not found and not misread:
        return ocr, roles, calibration

    selected = next(
        candidate
        for candidate in roles.y_candidates
        if candidate.candidate_id == roles.selected_y_candidate_id
    )
    multiplier = selected.score_components.get("axis_multiplier", 1.0)
    decimals = min(max(_decimals(token.normalized_text) for token in tokens), _MAX_DECIMALS)
    inferred = []
    for index, (pixel, value) in enumerate(found):
        text = f"{value / multiplier:.{decimals}f}"
        inferred.append(
            OcrToken(
                token_id=f"inferred-{index}",
                original_text=text,
                normalized_text=text,
                confidence=0.0,
                box=box_at(pixel),
                parsed_number=ParsedNumber(value=value / multiplier, parsed_text=text),
            )
        )
    assignments = [
        RoleAssignment(
            token_id=token.token_id,
            role="y_tick",
            confidence=0.0,
            reason="inferred from the axis grid, not read",
        )
        for token in inferred
    ]
    repaired = []
    for token in ocr.tokens:
        if token.token_id in misread:
            text = f"{misread[token.token_id] / multiplier:.{decimals}f}"
            token = token.model_copy(
                update={
                    "normalized_text": text,
                    "parsed_number": ParsedNumber(
                        value=misread[token.token_id] / multiplier, parsed_text=text
                    ),
                }
            )
        repaired.append(token)
    all_values = [*values.tolist(), *misread.values(), *(value for _, value in found)]
    return (
        ocr.model_copy(update={"tokens": [*repaired, *inferred]}),
        roles.model_copy(update={"assignments": [*roles.assignments, *assignments]}),
        calibration.model_copy(update={"visible_labeled_range": (min(all_values), max(all_values))}),
    )
