import numpy as np
import pytest

from sci_fi_parser.object_detection.normalization import (
    normalize_ocr_box,
    normalize_ocr_output,
    normalize_text,
    parse_numeric_token,
)


@pytest.mark.parametrize(
    ("text", "value", "percentage", "suffix"),
    [
        ("1,234.5", 1234.5, False, None),
        ("1.234,5", 1234.5, False, None),
        ("12,34", 12.34, False, None),
        ("1,234,567", 1_234_567.0, False, None),
        ("−2.5e2", -250.0, False, None),
        ("(42)", -42.0, False, None),
        ("3.2M", 3_200_000.0, False, "M"),
        ("10%", 10.0, True, None),
        ("$1.50", 1.5, False, None),
        ("-€20", -20.0, False, None),
        ("£2.5K", 2500.0, False, "K"),
    ],
)
def test_parse_numeric_token_formats(text, value, percentage, suffix):
    parsed = parse_numeric_token(text)

    assert parsed is not None
    assert parsed.value == value
    assert parsed.is_percentage is percentage
    assert parsed.magnitude_suffix == suffix


@pytest.mark.parametrize("text", ["", "not a number", "1.2.3", "(12", "--5", "$", "$$5"])
def test_parse_numeric_token_rejects_invalid_input(text):
    assert parse_numeric_token(text) is None


def test_numeric_corrections_are_only_applied_when_requested():
    assert parse_numeric_token("O.5") is None

    corrected = parse_numeric_token("O.5", cautious_corrections=True)

    assert corrected is not None
    assert corrected.value == 0.5
    assert corrected.parsed_text == "0.5"
    assert corrected.correction_applied


@pytest.mark.parametrize(("text", "value"), [("S8000", 8000.0), ("so", 0.0), ("025", 0.25), ("03", 0.3)])
def test_cautious_corrections_restore_dollar_signs_and_lost_decimal_points(text, value):
    corrected = parse_numeric_token(text, cautious_corrections=True)

    assert corrected is not None
    assert corrected.value == value
    assert corrected.correction_applied


@pytest.mark.parametrize("text", ["70-", "10 -", "0.0 -"])
def test_axis_tick_mark_read_after_a_number_is_ignored(text):
    parsed = parse_numeric_token(text)

    assert parsed is not None
    assert parsed.value == float(text.rstrip(" -"))


@pytest.mark.parametrize(("text", "value"), [("0,015", 0.015), ("1,500", 1500.0), ("0,5", 0.5)])
def test_comma_after_a_leading_zero_is_a_decimal_comma(text, value):
    parsed = parse_numeric_token(text)

    assert parsed is not None
    assert parsed.value == value


def test_normalize_text_canonicalizes_unicode_and_whitespace():
    assert normalize_text("  −１２\tkg\n") == "-12 kg"


def test_normalize_box_accepts_reversed_rectangle_and_numpy_polygon():
    rectangle = normalize_ocr_box([40, 30, 10, 20])
    polygon = normalize_ocr_box(np.asarray([[4, 8], [10, 7], [11, 15], [3, 16]]))

    assert rectangle.model_dump() == {"left": 10.0, "top": 20.0, "right": 40.0, "bottom": 30.0}
    assert polygon.model_dump() == {"left": 3.0, "top": 7.0, "right": 11.0, "bottom": 16.0}


@pytest.mark.parametrize("box", [[], [[1]], [1, 2, [3, 4], 5]])
def test_normalize_box_rejects_malformed_polygon(box):
    with pytest.raises(ValueError, match="polygon is malformed"):
        normalize_ocr_box(box)


def test_normalize_output_preserves_text_parses_numbers_and_clamps_confidence():
    output = normalize_ocr_output(
        [" 10% ", "label"],
        [1.2, -0.1],
        [[40, 30, 10, 20], [0, 0, 5, 5]],
    )

    number, label = output.tokens
    assert number.token_id == "ocr-0"
    assert number.original_text == " 10% "
    assert number.normalized_text == "10%"
    assert number.confidence == 1.0
    assert number.parsed_number is not None
    assert number.parsed_number.value == 10.0
    assert label.confidence == 0.0
    assert label.parsed_number is None


def test_normalize_output_accepts_none_and_rejects_mismatched_arrays():
    assert normalize_ocr_output(None, None, None).tokens == []

    with pytest.raises(ValueError, match="mismatched labels, confidences, and boxes: 1, 0, 1"):
        normalize_ocr_output(["x"], [], [[0, 0, 1, 1]])


def test_multiples_with_a_trailing_x_parse_as_numbers():
    from sci_fi_parser.object_detection.normalization import parse_numeric_token

    assert parse_numeric_token("6.70x").value == pytest.approx(6.7)
    assert parse_numeric_token("3.5×").value == pytest.approx(3.5)
    assert parse_numeric_token("x") is None
