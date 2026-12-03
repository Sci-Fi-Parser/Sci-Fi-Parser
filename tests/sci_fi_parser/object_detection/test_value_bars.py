"""Tests for the upright value-axis bar reader.

Charts are drawn with numpy; OCR tokens, roles and the y calibration are given directly,
so each test exercises the reader alone. The drawn bar heights are the truth.
"""

from __future__ import annotations

import numpy as np
import pytest

from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv
from sci_fi_parser.object_detection.computer_vision.value_bars import (
    _composite,
    _joined_labels,
    _round_step,
    _year_positions,
    read_value_bars,
)
from sci_fi_parser.object_detection.detection_pipeline import cv_result
from sci_fi_parser.object_detection.models import (
    CalibrationLabel,
    RoleAssignment,
    RoleInferenceResult,
    YCalibrationResult,
)
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

# plot: y pixel 300 is value 0, pixel 60 is value 40 (6 px per unit)
BOTTOM, TOP, PER_UNIT = 300, 60, 6.0


def _calibration() -> YCalibrationResult:
    ticks = [0, 10, 20, 30, 40]
    return YCalibrationResult(
        succeeded=True,
        slope=-1 / PER_UNIT,
        intercept=BOTTOM / PER_UNIT,
        inliers=[
            CalibrationLabel(
                token_id=f"ocr-{k}",
                text=str(v),
                value=float(v),
                pixel_y=BOTTOM - v * PER_UNIT,
                residual_value=0.0,
                residual_pixels=0.0,
            )
            for k, v in enumerate(ticks)
        ],
        visible_labeled_range=(0.0, 40.0),
    )


def _chart(values, labels, centres, bar_width=30, colours=((180, 120, 40),), junk_box=False):
    """A 520x360 white chart with bars on a black axis rule, y ticks and x labels."""

    image = np.full((360, 520, 3), 255, np.uint8)
    image[BOTTOM : BOTTOM + 2, 60:500] = 0  # axis rule under the bars
    image[TOP:BOTTOM, 60] = 0  # y spine
    for index, (value, centre) in enumerate(zip(values, centres, strict=True)):
        if value is None:
            continue
        top = int(round(BOTTOM - value * PER_UNIT))
        half = bar_width // 2
        image[top:BOTTOM, centre - half : centre - half + bar_width] = colours[index % len(colours)]
    texts, boxes, roles = [], [], []
    for v in (0, 10, 20, 30, 40):
        row = BOTTOM - v * PER_UNIT
        texts.append(str(v))
        boxes.append([30.0, row - 7, 55.0, row + 7])
        roles.append("y_tick")
    for label, centre in zip(labels, centres, strict=True):
        texts.append(label)
        boxes.append([centre - 14.0, 310.0, centre + 14.0, 326.0])
        roles.append("x_label")
    if junk_box:  # an OCR box over the whole plot with no real text in it
        texts.append("山.山")
        boxes.append([62.0, 62.0, 498.0, 298.0])
        roles.append("other")
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    assignments = [
        RoleAssignment(token_id=token.token_id, role=role, confidence=1.0, reason="test")
        for token, role in zip(ocr.tokens, roles, strict=True)
    ]
    return image, ocr, RoleInferenceResult(assignments=assignments, confidence=1.0)


def test_bars_are_read_off_the_axis_with_their_labels():
    values = [12.0, 33.0, 5.5, 21.0]
    image, ocr, roles = _chart(values, ["A", "B", "C", "D"], [120, 220, 320, 420])

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None and not bars.dense
    assert [bar.label for bar in bars.bars] == ["A", "B", "C", "D"]
    assert [bar.value for bar in bars.bars] == pytest.approx(values, abs=0.25)


def test_a_label_without_a_bar_is_a_zero_bar():
    image, ocr, roles = _chart([12.0, None, 20.0], ["A", "B", "C"], [150, 260, 370])

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None
    assert [bar.label for bar in bars.bars] == ["A", "B", "C"]
    assert [bar.drawn for bar in bars.bars] == [True, False, True]
    assert bars.bars[1].value == pytest.approx(0.0, abs=0.25)


def test_an_ocr_box_over_the_whole_plot_does_not_hide_the_bars():
    values = [12.0, 33.0, 5.5]
    image, ocr, roles = _chart(values, ["A", "B", "C"], [150, 260, 370], junk_box=True)

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None
    assert [bar.value for bar in bars.bars] == pytest.approx(values, abs=0.25)


def test_dense_bars_keep_one_value_each_and_a_year_position():
    # 40 quarterly bars, 3 px wide with 1 px gaps, alternating shades; a label every 2 years
    # (bars touching with no gap at all are not taken as dense: they look like texture)
    rng = np.random.default_rng(3)
    values = list(np.round(rng.uniform(5, 35, 40), 1))
    centres = [100 + 4 * k + 1 for k in range(40)]
    years = ["98", "00", "02", "04", "06"]
    label_centres = [centres[8 * k] for k in range(5)]
    image, ocr, roles = _chart(
        values, ["", *[""] * 39], centres, bar_width=3, colours=((150, 90, 20), (220, 170, 110))
    )
    # replace the per-bar label boxes by five year labels
    texts = [t.original_text for t in ocr.tokens[:5]] + years
    boxes = [[t.box.left, t.box.top, t.box.right, t.box.bottom] for t in ocr.tokens[:5]]
    boxes += [[c - 7.0, 310.0, c + 7.0, 326.0] for c in label_centres]
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    roles = RoleInferenceResult(
        assignments=[
            RoleAssignment(
                token_id=t.token_id, role="y_tick" if k < 5 else "x_label", confidence=1.0, reason="test"
            )
            for k, t in enumerate(ocr.tokens)
        ],
        confidence=1.0,
    )

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None and bars.dense
    assert len(bars.bars) == 40
    assert [bar.value for bar in bars.bars] == pytest.approx(values, abs=0.4)
    assert bars.bars[0].position == pytest.approx(1998.0, abs=0.1)
    assert bars.bars[8].position == pytest.approx(2000.0, abs=0.1)


@pytest.mark.parametrize(
    ("texts", "first", "last"),
    [
        (["92", "94", "96", "98", "00", "02"], 1992.0, 2002.0),
        (["2002", "2004", "2006", "2008"], 2002.0, 2008.0),
    ],
)
def test_year_labels_give_positions_two_digit_ones_unwrapped(texts, first, last):
    labels = [(100.0 + 40 * k, text) for k, text in enumerate(texts)]

    slope, intercept = _year_positions(labels)

    assert slope * labels[0][0] + intercept == pytest.approx(first)
    assert slope * labels[-1][0] + intercept == pytest.approx(last)


def test_year_positions_leave_out_one_squeezed_label_and_refuse_words():
    # 2013 would sit at 320; squeezed in at the axis end it is 20 px early
    labels = [(100.0 + 40 * k, str(2002 + 2 * k)) for k in range(6)] + [(300.0, "2013")]
    slope, intercept = _year_positions(labels)
    assert slope * 140.0 + intercept == pytest.approx(2004.0, abs=1e-6)
    assert _year_positions([(100.0, "Jan"), (140.0, "Feb")]) is None


def test_the_stage_reads_upright_bars_and_cv_result_reports_them():
    values = [12.0, 33.0, 5.5, 21.0]
    image, ocr, _ = _chart(values, ["Ann", "Bob", "Cid", "Dan"], [120, 220, 320, 420])

    stage = analyze_ocr_cv(image, ocr, "bar_chart")
    result = cv_result(stage)

    assert stage.value_bars is not None
    assert result["chart_data"]["chart_type"] == "vertical_bar"
    points = result["chart_data"]["series"][0]["points"]
    assert [point["x"] for point in points] == ["Ann", "Bob", "Cid", "Dan"]
    assert [point["y"] for point in points] == pytest.approx(values, abs=0.5)
    assert result["needs_llm"] is True


def test_grouped_series_side_by_side_are_read_as_two_series():
    # two series per label, orange and blue bars touching: not one series of mixed bars
    values = [12.0, 30.0, 15.0, 22.0, 18.0, 9.0]
    centres = [130, 150, 250, 270, 370, 390]
    image, _, _ = _chart(values, [""] * 6, centres, bar_width=20, colours=((40, 140, 240), (200, 90, 20)))
    _, ocr, roles = _chart([None, None, None], ["2024", "2025", "2026"], [140, 260, 380])

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None and len(bars.series_names) == 2
    assert sorted({bar.series for bar in bars.bars}) == [0, 1]


def test_bars_of_one_colour_each_are_still_read():
    values = [12.0, 30.0, 15.0]
    image, ocr, roles = _chart(
        values, ["A", "B", "C"], [150, 260, 370], colours=((40, 140, 240), (200, 90, 20), (60, 180, 60))
    )

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None
    assert [bar.value for bar in bars.bars] == pytest.approx(values, abs=0.25)


def _signed_chart(values, labels, centres):
    """Bars either side of a zero line at y 180, -20..20 on 6 px per unit; labels under it all."""

    zero, per_unit = 180, 6.0
    image = np.full((360, 520, 3), 255, np.uint8)
    image[zero, 60:500] = 0
    for value, centre in zip(values, centres, strict=True):
        end = int(round(zero - value * per_unit))
        rows = slice(end, zero) if value > 0 else slice(zero + 1, end + 1)
        image[rows, centre - 15 : centre + 15] = (180, 120, 40)
    ticks = [-20, -10, 0, 10, 20]
    texts = [str(v) for v in ticks] + list(labels)
    boxes = [[30.0, zero - v * per_unit - 7, 55.0, zero - v * per_unit + 7] for v in ticks]
    boxes += [[c - 14.0, 312.0, c + 14.0, 328.0] for c in centres]
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    roles = RoleInferenceResult(
        assignments=[
            RoleAssignment(
                token_id=t.token_id, role="y_tick" if k < 5 else "x_label", confidence=1.0, reason="t"
            )
            for k, t in enumerate(ocr.tokens)
        ],
        confidence=1.0,
    )
    calibration = YCalibrationResult(
        succeeded=True,
        slope=-1 / per_unit,
        intercept=zero / per_unit,
        inliers=[
            CalibrationLabel(
                token_id=f"ocr-{k}",
                text=str(v),
                value=float(v),
                pixel_y=zero - v * per_unit,
                residual_value=0.0,
                residual_pixels=0.0,
            )
            for k, v in enumerate(ticks)
        ],
        visible_labeled_range=(-20.0, 20.0),
    )
    return image, ocr, roles, calibration


def test_bars_below_zero_are_read_at_their_lower_end():
    values = [12.0, -7.5, 4.0, -18.0]
    image, ocr, roles, calibration = _signed_chart(values, ["A", "B", "C", "D"], [120, 220, 320, 420])

    bars = read_value_bars(image, ocr, roles, calibration)

    assert bars is not None
    assert [bar.label for bar in bars.bars] == ["A", "B", "C", "D"]
    assert [bar.value for bar in bars.bars] == pytest.approx(values, abs=0.3)


def test_grouped_bars_in_two_shades_of_one_blue_are_read_as_two_series():
    values = [30.0, 25.0, 12.0, 15.0, 8.0, 10.0, 20.0, 18.0]
    centres = [100, 122, 200, 222, 300, 322, 400, 422]
    image, _, _ = _chart(values, [""] * 8, centres, bar_width=20, colours=((200, 120, 20), (240, 200, 150)))
    _, ocr, roles = _chart([None] * 4, ["2021", "2022", "2023", "2024"], [111, 211, 311, 411])

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None and len(bars.series_names) == 2
    assert sorted({bar.series for bar in bars.bars}) == [0, 1]


def test_labels_ocr_ran_together_are_split_into_their_slots():
    texts = ["A1", "B2", "C3 D4 E5", "F6"]
    boxes = [
        [90.0, 310.0, 110.0, 324.0],
        [140.0, 310.0, 160.0, 324.0],
        [190.0, 310.0, 310.0, 324.0],
        [340.0, 310.0, 360.0, 324.0],
    ]
    tokens = normalize_ocr_output(texts, [0.99] * 4, boxes).tokens

    labels = _joined_labels(tokens, line=14.0)

    assert [text for _, text in labels] == ["A1", "B2", "C3", "D4", "E5", "F6"]
    assert [round(x) for x, _ in labels][2:5] == [205, 250, 295]  # by character share of the box


def test_two_digit_years_after_2000_stay_in_this_century():
    labels = [(100.0 + 40 * k, text) for k, text in enumerate(["02", "04", "06", "08"])]

    slope, intercept = _year_positions(labels)

    assert slope * 100.0 + intercept == pytest.approx(2002.0)


@pytest.mark.parametrize(
    ("texts", "first", "last"),
    [
        (["1Q08", "3Q08", "1Q09", "3Q09"], 2008.0, 2009.5),
        (["Jan-07", "Mar-07", "May-07", "Jul-07"], 2007.0, 2007.5),
        (["11/11", "1/12", "3/12", "5/12"], 2011 + 10 / 12, 2012 + 4 / 12),
    ],
)
def test_quarter_and_month_labels_give_positions_in_time(texts, first, last):
    labels = [(100.0 + 40 * k, text) for k, text in enumerate(texts)]

    slope, intercept = _year_positions(labels)

    assert slope * labels[0][0] + intercept == pytest.approx(first)
    assert slope * labels[-1][0] + intercept == pytest.approx(last)


def test_labels_glued_without_spaces_split_at_capitals():
    texts = ["A1", "B2", "B3Caa1Caa2", "NR"]
    # the glued token spans three label slots (50 px apart), as three labels would
    boxes = [[90.0, 310.0, 110.0, 324.0], [140.0, 310.0, 160.0, 324.0], [190.0, 310.0, 330.0, 324.0]]
    boxes.append([340.0, 310.0, 360.0, 324.0])
    tokens = normalize_ocr_output(texts, [0.99] * 4, boxes).tokens

    labels = _joined_labels(tokens, line=14.0)

    assert [text for _, text in labels] == ["A1", "B2", "B3", "Caa1", "Caa2", "NR"]


def test_charts_stacked_on_one_page_are_composite_but_one_axis_is_not():
    def axis(values, left, top):
        return [
            (str(v), [left - 6 * len(str(v)), top + 20 * k, left, top + 20 * k + 12])
            for k, v in enumerate(values)
        ]

    one = axis([16, 14, 12, 10, 8, 6, 4, 2, 0], 70, 50)  # label widths differ, one axis
    stacked = axis([30, 20, 10, 0], 70, 40) + axis([100, 50, 0], 70, 300)
    for items, expected in ((one, False), (stacked, True)):
        ocr = normalize_ocr_output([t for t, _ in items], [0.99] * len(items), [b for _, b in items])
        assert _composite(ocr) is expected


def test_grouped_series_take_their_names_from_the_legend():
    values = [12.0, 30.0, 15.0, 22.0, 18.0, 9.0]
    centres = [130, 150, 250, 270, 370, 390]
    orange, blue = (40, 140, 240), (200, 90, 20)
    image, _, _ = _chart(values, [""] * 6, centres, bar_width=20, colours=(orange, blue))
    image[20:30, 300:310] = orange  # legend swatches beside their text
    image[36:46, 300:310] = blue
    _, ocr, roles = _chart([None] * 3, ["2024", "2025", "2026"], [140, 260, 380])
    texts = [t.original_text for t in ocr.tokens] + ["HY Bonds", "Loans"]
    boxes = [[t.box.left, t.box.top, t.box.right, t.box.bottom] for t in ocr.tokens]
    boxes += [[314.0, 18.0, 370.0, 31.0], [314.0, 34.0, 360.0, 47.0]]
    legend_ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    legend_roles = RoleInferenceResult(
        assignments=[*roles.assignments]
        + [
            RoleAssignment(token_id=t.token_id, role="other", confidence=1.0, reason="t")
            for t in legend_ocr.tokens[len(roles.assignments) :]
        ],
        confidence=1.0,
    )

    bars = read_value_bars(image, legend_ocr, legend_roles, _calibration())

    assert bars is not None and bars.series_names == ["HY Bonds", "Loans"]
    assert [b.value for b in bars.bars if b.series == 0] == pytest.approx(values[0::2], abs=0.3)
    assert [b.value for b in bars.bars if b.series == 1] == pytest.approx(values[1::2], abs=0.3)


def test_bars_over_a_pale_shading_band_are_read():
    values = [12.0, 30.0, 15.0, 22.0, 18.0]
    centres = [120, 190, 260, 330, 400]
    image, ocr, roles = _chart(values, ["A", "B", "C", "D", "E"], centres, bar_width=20)
    band = image[TOP:BOTTOM, 225:365]
    band[(band == 255).all(-1)] = (240, 228, 216)  # a highlighted period behind C and D

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None
    assert [bar.value for bar in bars.bars] == pytest.approx(values, abs=0.3)


@pytest.mark.parametrize(("step", "grid"), [(0.98, 1.0), (0.26, 0.25), (0.083, 1 / 12), (0.4, None)])
def test_bar_steps_near_a_round_time_step_snap_to_it(step, grid):
    assert _round_step(step) == (pytest.approx(grid) if grid else None)


def test_a_printed_value_over_a_bar_is_not_its_label_and_a_missed_label_on_the_row_is():
    values = [3.0, 30.0]
    centres = [150, 350]
    image, ocr, roles = _chart(values, ["Q4 2023", "Q1 2025"], centres)
    role_of = {a.token_id: a.role for a in roles.assignments}
    texts = [t.original_text for t in ocr.tokens] + ["3%"]
    boxes = [[t.box.left, t.box.top, t.box.right, t.box.bottom] for t in ocr.tokens]
    top = BOTTOM - 3.0 * PER_UNIT
    boxes.append([140.0, top - 18, 160.0, top - 4])  # printed just over the short bar
    wrong = [role_of[t.token_id] for t in ocr.tokens] + ["x_label"]
    wrong[texts.index("Q4 2023")] = "other"  # the role step missed this label
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    roles = RoleInferenceResult(
        assignments=[
            RoleAssignment(token_id=t.token_id, role=r, confidence=1.0, reason="test")
            for t, r in zip(ocr.tokens, wrong, strict=True)
        ],
        confidence=1.0,
    )

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None
    assert [(bar.label, round(bar.value)) for bar in bars.bars] == [("Q4 2023", 3), ("Q1 2025", 30)]


def _relabelled(image, ocr, roles, extra, role_by_text):
    """The chart's tokens plus ``extra`` (text, box, role), with roles changed by text."""

    role_of = {a.token_id: a.role for a in roles.assignments}
    items = [
        (t.original_text, [t.box.left, t.box.top, t.box.right, t.box.bottom], role_of[t.token_id])
        for t in ocr.tokens
    ]
    items = [(text, box, role_by_text.get(text, role)) for text, box, role in items] + extra
    ocr = normalize_ocr_output([i[0] for i in items], [0.99] * len(items), [i[1] for i in items])
    roles = RoleInferenceResult(
        assignments=[
            RoleAssignment(token_id=t.token_id, role=i[2], confidence=1.0, reason="test")
            for t, i in zip(ocr.tokens, items, strict=True)
        ],
        confidence=1.0,
    )
    return image, ocr, roles


def test_a_table_row_under_the_labels_is_not_taken_for_them():
    values = [12.0, 30.0, 18.0]
    centres = [150, 250, 350]
    image, ocr, roles = _chart(values, ["Bonds", "Stocks", "REITs"], centres)
    # the categories were left untagged; a returns table row under them was tagged instead
    table = [
        (f"{v}%", [c - 14.0, 345.0, c + 14.0, 359.0], "x_label")
        for v, c in zip((10.9, 6.5, 3.5), centres, strict=True)
    ]
    image, ocr, roles = _relabelled(
        image, ocr, roles, table, dict.fromkeys(("Bonds", "Stocks", "REITs"), "other")
    )

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None
    assert [(b.label, round(b.value)) for b in bars.bars] == [("Bonds", 12), ("Stocks", 30), ("REITs", 18)]


def test_a_stray_mark_beside_the_labels_does_not_join_them():
    values = [12.0, 30.0, 18.0]
    centres = [150, 250, 350]
    image, ocr, roles = _chart(values, ["20", "30", "40"], centres)
    marks = [("X", [480.0, 305.0, 490.0, 319.0], "other"), ("of", [40.0, 308.0, 60.0, 322.0], "other")]
    image, ocr, roles = _relabelled(image, ocr, roles, marks, {})

    bars = read_value_bars(image, ocr, roles, _calibration())

    assert bars is not None
    assert [b.label for b in bars.bars] == ["20", "30", "40"]


def test_bars_standing_on_the_lowest_tick_of_a_cut_axis_read_their_values():
    # the axis runs 20..40 (no zero); bars stand on its foot and print their values above
    values = [32.0, 26.0, 38.0]
    centres = [150, 250, 350]
    image, ocr, roles = _chart(values, ["A", "B", "C"], centres)
    image[BOTTOM - int(20 * PER_UNIT) : BOTTOM, 60:500] = 255  # nothing drawn under 20
    image[BOTTOM - int(20 * PER_UNIT) : BOTTOM - int(20 * PER_UNIT) + 2, 60:500] = 0  # the axis rule at 20
    printed = [
        (f"{v}%", [c - 12.0, BOTTOM - v * PER_UNIT - 18, c + 12.0, BOTTOM - v * PER_UNIT - 4], "x_label")
        for v, c in zip(values, centres, strict=True)
    ]
    image, ocr, roles = _relabelled(image, ocr, roles, printed, {})
    for token in ocr.tokens:  # the labels sit under the cut axis
        if token.original_text in ("A", "B", "C"):
            token.box.top, token.box.bottom = BOTTOM - 20 * PER_UNIT + 10, BOTTOM - 20 * PER_UNIT + 26
    calibration = _calibration()
    calibration.inliers = [label for label in calibration.inliers if label.value >= 20]
    calibration.visible_labeled_range = (20.0, 40.0)

    bars = read_value_bars(image, ocr, roles, calibration)

    assert bars is not None
    assert [(b.label, round(b.value)) for b in bars.bars] == [("A", 32), ("B", 26), ("C", 38)]
