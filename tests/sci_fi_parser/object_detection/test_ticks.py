import numpy as np
import pytest

from sci_fi_parser.object_detection.computer_vision.calibration import calibrate_y_axis
from sci_fi_parser.object_detection.computer_vision.roles import infer_axis_roles
from sci_fi_parser.object_detection.computer_vision.ticks import (
    align_to_tick_marks,
    infer_missing_ticks,
)
from sci_fi_parser.object_detection.normalization import normalize_ocr_output


def _chart(texts=("40", "30", "20", "10"), tick_offsets=(2, 2, 2, 2), draw=True):
    """Value labels centred 60 px apart, with a tick mark ``tick_offsets`` below each centre."""

    image = np.full((320, 512, 3), 255, np.uint8)
    centres = [46 + 60 * index for index in range(len(texts))]
    if draw:
        for centre, offset in zip(centres, tick_offsets, strict=True):
            image[centre + offset, 50:60] = 0
    boxes = [[20, centre - 6, 44, centre + 6] for centre in centres]
    ocr = normalize_ocr_output(list(texts), [0.99] * len(texts), boxes)
    return image, ocr, calibrate_y_axis(ocr, infer_axis_roles(ocr, (512, 320)), 320)


def test_scale_is_refitted_on_the_drawn_rows_when_label_centres_jitter():
    # label centres 1 px off in opposite directions tilt a fit through them; the rows are exact
    image, ocr, calibration = _chart(tick_offsets=(2, 2, 2, 2))
    for token, shift in zip(ocr.tokens, (-1.0, 1.0, -1.0, 1.0), strict=True):
        token.box.top += shift
        token.box.bottom += shift
    jittered = calibrate_y_axis(ocr, infer_axis_roles(ocr, (512, 320)), 320)
    assert jittered.slope != pytest.approx(-1 / 6, rel=1e-6)

    aligned = align_to_tick_marks(image, ocr, jittered)

    assert aligned.slope == pytest.approx(-1 / 6, rel=1e-6)
    assert aligned.value_at(46 + 2) == pytest.approx(40)


def test_scale_moves_onto_the_tick_marks():
    image, ocr, calibration = _chart()

    aligned = align_to_tick_marks(image, ocr, calibration)

    assert aligned.tick_offset_pixels == pytest.approx(2)
    assert aligned.slope == pytest.approx(calibration.slope)
    assert aligned.value_at(48) == pytest.approx(40)
    assert aligned.extrapolation_limits.value_at_pixel_y_min == pytest.approx(
        aligned.value_at(aligned.extrapolation_limits.pixel_y_min)
    )


def test_log_scale_moves_by_the_same_pixels():
    image, ocr, calibration = _chart(("1000", "100", "10", "1"))
    assert calibration.scale == "log"

    assert align_to_tick_marks(image, ocr, calibration).value_at(48) == pytest.approx(1000)


def test_chart_without_tick_marks_keeps_its_labels():
    image, ocr, calibration = _chart(draw=False)

    assert align_to_tick_marks(image, ocr, calibration) == calibration


def test_lines_that_disagree_are_ignored():
    image, ocr, calibration = _chart(tick_offsets=(-4, 4, -4, 4))

    assert align_to_tick_marks(image, ocr, calibration) == calibration


def test_failed_calibration_is_returned_unchanged():
    _, ocr, _ = _chart()
    empty = infer_axis_roles(normalize_ocr_output([], [], []), (512, 320))
    failed = calibrate_y_axis(ocr, empty, 320)

    assert align_to_tick_marks(np.full((320, 512, 3), 255, np.uint8), ocr, failed) is failed


def _column(read, drawn, centres=None):
    """A value column with ``drawn`` labels printed; OCR read only the ``read`` ones."""

    centres = centres or [46 + 40 * index for index in range(len(drawn))]
    image = np.full((320, 512, 3), 255, np.uint8)
    for text, centre in zip(drawn, centres, strict=True):
        if text:
            image[centre - 5 : centre + 5, 34:44] = 0
    boxes = [[20, centre - 6, 44, centre + 6] for text, centre in zip(read, centres, strict=True) if text]
    ocr = normalize_ocr_output([text for text in read if text], [0.99] * len(boxes), boxes)
    roles = infer_axis_roles(ocr, (512, 320))
    return image, ocr, roles, calibrate_y_axis(ocr, roles, 320)


def _inferred(ocr):
    return [
        (token.original_text, token.box.center_y)
        for token in ocr.tokens
        if token.token_id.startswith("inferred-")
    ]


def test_gaps_in_the_label_grid_are_filled_where_there_is_ink():
    drawn = ["70", "60", "50", "40", "30", "20", "10"]
    read = ["70", "60", "", "", "30", "20", "10"]

    ocr, roles, calibration = infer_missing_ticks(*_column(read, drawn))

    assert _inferred(ocr) == [("50", 126), ("40", 166)]
    assigned = {assignment.token_id: assignment for assignment in roles.assignments}
    assert assigned["inferred-0"].role == "y_tick"
    assert "inferred" in assigned["inferred-0"].reason
    assert ocr.tokens[-1].confidence == 0.0
    assert calibration.value_at(166) == pytest.approx(40, rel=0.01)


def test_a_gap_with_no_ink_stays_empty():
    read = ["70", "60", "", "", "30", "20", "10"]

    ocr, _, _ = infer_missing_ticks(*_column(read, read))

    assert _inferred(ocr) == []


def test_ticks_beyond_the_ends_extend_the_range_while_there_is_ink():
    drawn = ["50", "40", "30", "20", "10", "0"]
    read = ["", "40", "30", "20", "10", ""]

    ocr, _, calibration = infer_missing_ticks(*_column(read, drawn))

    assert sorted(_inferred(ocr)) == [("0", 246), ("50", 46)]
    assert calibration.visible_labeled_range == (0.0, 50.0)


def test_inferred_ticks_keep_the_columns_decimals():
    drawn = ["1.5", "1.0", "0.5", "0.0"]
    read = ["1.5", "1.0", "0.5", ""]

    ocr, _, _ = infer_missing_ticks(*_column(read, drawn))

    assert _inferred(ocr) == [("0.0", 166)]


def test_labels_off_any_grid_infer_nothing():
    centres = [46, 86, 146, 216]
    read = ["40", "30", "20", "10"]

    ocr, _, _ = infer_missing_ticks(*_column(read, read, centres))

    assert _inferred(ocr) == []


def test_log_axes_have_no_grid_to_fill():
    drawn = ["1000", "100", "", "1"]
    read = ["1000", "100", "", "1"]

    ocr, _, _ = infer_missing_ticks(*_column(read, drawn))

    assert _inferred(ocr) == []


def test_two_labels_are_enough_to_continue_the_grid():
    ocr, _, _ = infer_missing_ticks(*_column(["40", "30", "", ""], ["40", "30", "20", "10"]))

    assert _inferred(ocr) == [("20", 126), ("10", 166)]


def test_pale_labels_count_as_ink():
    image, ocr, roles, calibration = _column(["40", "30", "20", ""], ["40", "30", "20", "10"])
    image[image == 0] = 215

    filled, _, _ = infer_missing_ticks(image, ocr, roles, calibration)

    assert _inferred(filled) == [("10", 166)]


def test_a_misread_token_does_not_block_its_label():
    image, ocr, roles, calibration = _column(["50", "40", "", "20", "10"], ["50", "40", "30", "20", "10"])
    garbled = normalize_ocr_output(
        [token.original_text for token in ocr.tokens] + ["3 0"],
        [0.99] * (len(ocr.tokens) + 1),
        [[token.box.left, token.box.top, token.box.right, token.box.bottom] for token in ocr.tokens]
        + [[20, 120, 44, 132]],
    )

    filled, _, _ = infer_missing_ticks(image, garbled, roles, calibration)

    assert _inferred(filled) == [("30", 126)]


def test_extension_does_not_cross_zero_or_pass_a_full_percent_scale():
    drawn = ["120%", "100%", "80%", "60%", "40%", "20%", "0%", "-20%"]
    read = ["", "100%", "80%", "60%", "40%", "20%", "0%", ""]

    ocr, _, _ = infer_missing_ticks(*_column(read, drawn))

    assert _inferred(ocr) == []


def test_text_above_the_column_is_not_a_label_beyond_its_end():
    image, ocr, roles, calibration = _column(["", "40", "30", "20", "10"], ["(%)", "40", "30", "20", "10"])
    titled = normalize_ocr_output(
        ["(%)", *[token.original_text for token in ocr.tokens]],
        [0.99] * (len(ocr.tokens) + 1),
        [
            [22, 40, 46, 52],
            *[[token.box.left, token.box.top, token.box.right, token.box.bottom] for token in ocr.tokens],
        ],
    )

    filled, _, _ = infer_missing_ticks(image, titled, roles, calibration)

    assert _inferred(filled) == []


def test_an_axis_line_is_not_a_label():
    image, ocr, roles, calibration = _column(["40", "30", "20"], ["40", "30", "20"])
    image[166:168, :] = 0

    filled, _, _ = infer_missing_ticks(image, ocr, roles, calibration)

    assert _inferred(filled) == []


def test_a_stray_number_beyond_the_end_does_not_block_its_label():
    image, ocr, roles, calibration = _column(["40", "30", "20", ""], ["40", "30", "20", "10"])
    stray = normalize_ocr_output(
        [*[token.original_text for token in ocr.tokens], "1"],
        [0.99] * (len(ocr.tokens) + 1),
        [
            *[[token.box.left, token.box.top, token.box.right, token.box.bottom] for token in ocr.tokens],
            [36, 160, 40, 172],
        ],
    )

    filled, _, _ = infer_missing_ticks(image, stray, roles, calibration)

    assert _inferred(filled) == [("10", 166)]


def test_a_tall_label_box_is_not_blocked_by_the_row_below():
    # Rotated "2500"-style labels 30 px tall, with the x labels just under the bottom tick.
    drawn = ["300", "200", "100", "0"]
    image = np.full((320, 512, 3), 255, np.uint8)
    centres = [46 + 50 * index for index in range(4)]
    for centre in centres:
        image[centre - 5 : centre + 5, 24:34] = 0
    boxes = [[22, centre - 15, 36, centre + 15] for centre in centres[:3]] + [[60, 200, 90, 212]]
    ocr = normalize_ocr_output([*drawn[:3], "Apples"], [0.99] * 4, boxes)
    roles = infer_axis_roles(ocr, (512, 320))

    filled, _, _ = infer_missing_ticks(image, ocr, roles, calibrate_y_axis(ocr, roles, 320))

    assert [text for text, _ in _inferred(filled)] == ["0"]


def test_a_misread_label_off_the_fit_is_repaired_from_the_grid():
    labels = ["6000", "5000", "4000", "300", "2000", "1000"]
    image, ocr, roles, _ = _column(labels, labels)
    selected = next(c for c in roles.y_candidates if c.candidate_id == roles.selected_y_candidate_id)
    every_label = selected.model_copy(
        update={
            "token_ids": [token.token_id for token in ocr.tokens],
            "parsed_values": {token.token_id: token.parsed_number for token in ocr.tokens},
        }
    )
    roles = roles.model_copy(update={"y_candidates": [every_label]})
    calibration = calibrate_y_axis(ocr, roles, 320)
    assert [label.text for label in calibration.outliers] == ["300"]

    filled, _, repaired = infer_missing_ticks(image, ocr, roles, calibration)

    token = next(token for token in filled.tokens if token.original_text == "300")
    assert token.normalized_text == "3000"
    assert token.parsed_number.value == 3000
    assert repaired.visible_labeled_range == (1000.0, 6000.0)
