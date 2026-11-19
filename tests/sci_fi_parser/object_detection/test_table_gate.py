"""Tests for the table gate (``computer_vision.table_gate``).

All images are synthesized with cv2/numpy: no network, no corpus data, no
test_data writes.  File-based cases use pytest's ``tmp_path``.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from sci_fi_parser.object_detection.computer_vision.table_gate import (
    TABLE_GATE_THRESHOLD,
    detect_table_page,
)
from sci_fi_parser.object_detection.models import OcrBox, OcrToken, ParsedNumber

WHITE = (255, 255, 255)
INK = (60, 60, 60)
ORANGE = (60, 140, 200)  # BGR, mid-brightness so it counts as chart ink


def _table_page(width: int = 820, height: int = 640, skew_deg: float = 0.0) -> np.ndarray:
    """A rendered table: banner rules, a header, and 4×10 cells of text."""

    image = np.full((height, width, 3), WHITE, dtype=np.uint8)
    left, right = 40, width - 40
    top = 50
    # Two heavy banner rules above the header text.
    for y in (top, top + 6):
        cv2.line(image, (left, y), (right, y), INK, 2)
    columns = (60, 260, 460, 620)
    y = top + 24
    while y < height - 60:
        for x in columns:
            cv2.putText(image, "Fund 12.3%", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 1, cv2.LINE_AA)
        # A thin rule under every second row: 6+ full-width rules.
        cv2.line(image, (left, y + 8), (right, y + 8), INK, 1)
        y += 44
    if skew_deg:
        matrix = cv2.getRotationMatrix2D((width / 2, height / 2), skew_deg, 1.0)
        image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_NEAREST, borderValue=WHITE)
    return image


def _bar_chart(width: int = 760, height: int = 540) -> np.ndarray:
    """Horizontal colored bars with labels: the gate must not flag it."""

    image = np.full((height, width, 3), WHITE, dtype=np.uint8)
    y = 60
    for index, length in enumerate((560, 480, 400, 330, 270, 200, 140)):
        cv2.putText(image, f"Item {index}", (30, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 1, cv2.LINE_AA)
        cv2.rectangle(image, (140, y), (140 + length, y + 26), ORANGE, -1)
        cv2.putText(
            image,
            f"{57 - index * 7}.3%",
            (150 + length, y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            INK,
            1,
            cv2.LINE_AA,
        )
        y += 60
    return image


def _line_chart(width: int = 700, height: int = 480) -> np.ndarray:
    """Axes, dotted gridlines, tick labels, one series: no table flag."""

    image = np.full((height, width, 3), WHITE, dtype=np.uint8)
    left, bottom = 90, height - 70
    cv2.line(image, (left, 40), (left, bottom), INK, 2)
    cv2.line(image, (left, bottom), (width - 40, bottom), INK, 2)
    for i in range(1, 6):
        y = bottom - i * 60
        for x in range(left + 10, width - 40, 10):  # dotted gridlines
            cv2.line(image, (x, y), (x + 4, y), (180, 180, 180), 1)
        cv2.putText(image, str(i * 10), (40, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)
    points = np.array([(left + 20, bottom - 30), (300, 200), (450, 240), (620, 90)][0:5:2] + [(620, 90)])
    cv2.polylines(image, [points.reshape((-1, 1, 2))], False, INK, 3)
    return image


def _tokens_for_line_chart() -> list[OcrToken]:
    """Tick-value tokens left of the axis of the synthetic line chart."""

    tokens = []
    for i, value in enumerate(("10", "20", "30", "40", "50")):
        tokens.append(
            OcrToken(
                token_id=f"ocr-{i}",
                original_text=value,
                normalized_text=value,
                confidence=0.99,
                box=OcrBox(left=40, top=300 - i * 60, right=70, bottom=318 - i * 60),
                parsed_number=ParsedNumber(value=float(value), parsed_text=value),
            )
        )
    return tokens


def test_ruled_body_is_table() -> None:
    decision = detect_table_page(_table_page())
    assert decision.is_table
    assert decision.confidence >= TABLE_GATE_THRESHOLD
    assert decision.signals.rule_bands >= 6
    assert any("rules" in reason for reason in decision.reasons)


def test_skewed_table_detected_and_deskew_reported() -> None:
    decision = detect_table_page(_table_page(skew_deg=2.5))
    assert decision.is_table
    assert 1.0 <= abs(decision.signals.deskew_deg) <= 4.0


def test_bar_chart_is_not_table() -> None:
    decision = detect_table_page(_bar_chart())
    assert not decision.is_table
    assert decision.signals.colored_ink_share > 0.35
    assert any("colored" in reason for reason in decision.reasons)


def test_line_chart_is_not_table_even_with_tokens() -> None:
    image = _line_chart()
    pixels = detect_table_page(image)
    assert not pixels.is_table
    with_tokens = detect_table_page(image, _tokens_for_line_chart())
    assert not with_tokens.is_table


def test_low_contrast_scan_is_handled() -> None:
    """A washed-out scan still reads as a table: ink cutoff is relative."""

    table = _table_page()
    washed = cv2.convertScaleAbs(table, alpha=0.25, beta=190)
    decision = detect_table_page(washed)
    assert decision.is_table


def test_fragment_strip_is_not_a_table_page() -> None:
    strip = np.full((44, 394, 3), WHITE, dtype=np.uint8)
    cv2.line(strip, (10, 6), (384, 6), INK, 1)
    cv2.line(strip, (10, 38), (384, 38), INK, 1)
    cv2.putText(strip, "row of text", (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1)
    decision = detect_table_page(strip)
    assert not decision.is_table
    assert any("small" in reason for reason in decision.reasons)


def test_solid_dark_page_is_not_a_table() -> None:
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    decision = detect_table_page(image)
    assert not decision.is_table


def test_blank_image_is_not_a_table() -> None:
    decision = detect_table_page(np.full((600, 800), 255, dtype=np.uint8))
    assert not decision.is_table
    assert decision.confidence == 0.0


def test_decision_contract_is_serializable() -> None:
    decision = detect_table_page(_table_page(), _tokens_for_line_chart())
    assert 0.0 <= decision.confidence <= 1.0
    assert decision.signals.image_width == 820
    assert decision.reasons, "the decision must carry reasons"
    payload = json.dumps(decision.to_dict())
    assert payload  # JSON-safe


def test_higher_threshold_can_reject_a_table() -> None:
    decision = detect_table_page(_table_page(), threshold=0.95)
    assert not decision.is_table


def test_gate_reads_image_from_disk(tmp_path) -> None:
    """File-backed use (the pipeline reads images from ImageSet paths)."""

    path = tmp_path / "table.png"
    cv2.imwrite(str(path), _table_page())
    loaded = cv2.imread(str(path))
    assert loaded is not None
    assert detect_table_page(loaded).is_table


@pytest.mark.parametrize("image", [_bar_chart(), _line_chart()], ids=["bar", "line"])
def test_charts_stay_below_threshold(image: np.ndarray) -> None:
    assert detect_table_page(image).confidence < TABLE_GATE_THRESHOLD
