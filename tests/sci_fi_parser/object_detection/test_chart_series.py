import cv2
import numpy as np
import pytest

from sci_fi_parser.object_detection.computer_vision import chart_series
from sci_fi_parser.object_detection.computer_vision.chart_series import (
    _drop_strays,
    _stands_alone,
    read_chart_series,
)
from sci_fi_parser.object_detection.computer_vision.multi_series import trace_series
from sci_fi_parser.object_detection.models import (
    LineSeries,
    OcrBox,
    PlotRegion,
    RoleAssignment,
    RoleInferenceResult,
    SeriesPoint,
    YCalibrationResult,
)
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

# A 640x360 chart with plot box (60, 60)-(460, 260) and x labels at 70, 260 and 450.
# The value scale is fitted on label centres: value = 100 * (260 - y), so y 260 is 0.
_REGION = PlotRegion(
    box=OcrBox(left=60, top=60, right=461, bottom=260),
    edge_sources={"left": "spine", "top": "band", "right": "band", "bottom": "band"},
    confidence=1.0,
)
_CALIBRATION = YCalibrationResult(
    succeeded=True, slope=-100.0, intercept=26000.0, visible_labeled_range=(0.0, 20000.0)
)
_NAVY, _ORANGE = (120, 60, 10), (40, 120, 240)
_X_LABELS = [("2021", 70), ("2022", 260), ("2023", 450)]


def _chart(lines, texts=(), *, x_labels=_X_LABELS):
    """An image with the lines drawn, and OCR with the x labels, y ticks and extra texts."""

    image = np.full((360, 640, 3), 255, np.uint8)
    image[60:261, 60] = 120
    image[260, 60:461] = 120
    for points, colour in lines:
        for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
            cv2.line(image, (x0, y0), (x1, y1), colour, 3)
    labels = [(text, [x - 16, 270, x + 16, 284], "x_label") for text, x in x_labels]
    labels += [(f"{100 * (260 - y):,}", [10, y - 7, 50, y + 7], "y_tick") for y in (60, 160, 260)]
    labels += [(text, box, "other") for text, box in texts]
    ocr = normalize_ocr_output(
        [text for text, _, _ in labels], [0.99] * len(labels), [box for _, box, _ in labels]
    )
    roles = RoleInferenceResult(
        assignments=[
            RoleAssignment(token_id=token.token_id, role=role, confidence=1.0, reason="")
            for token, (_, _, role) in zip(ocr.tokens, labels, strict=True)
        ],
        confidence=1.0,
    )
    return image, ocr, roles


def _read(lines, texts=(), **kwargs):
    image, ocr, roles = _chart(lines, texts, **kwargs)
    return read_chart_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION)


_FUND = [(70, 160), (260, 130), (450, 80)]
_INDEX = [(70, 160), (260, 150), (450, 120)]


def test_a_chart_with_one_line_is_left_to_the_single_series_reader():
    series, calibration = _read([(_FUND, _NAVY)])
    assert series == [] and calibration is _CALIBRATION


def test_each_line_has_its_points_at_the_labels():
    series, _ = _read([(_FUND, _NAVY), (_INDEX, _ORANGE)])
    assert len(series) == 2
    by_end = sorted(series, key=lambda one: one.points[-1].pixel_y)
    assert [point.x for point in by_end[0].points] == ["2021", "2022", "2023"]
    assert by_end[0].points[-1].value == pytest.approx(18000, abs=150)
    assert by_end[1].points[1].value == pytest.approx(11000, abs=150)


def test_printed_end_values_pair_by_height_and_shift_the_scale():
    # the labels sit 4 px below their ticks: every true value is 400 lower than the fit says
    texts = [("$17,600", [470, 73, 530, 87]), ("$13,600", [470, 113, 530, 127])]
    series, calibration = _read([(_FUND, _NAVY), (_INDEX, _ORANGE)], texts)
    top, bottom = sorted(series, key=lambda one: one.points[-1].pixel_y)
    assert (top.end_label, bottom.end_label) == (17600.0, 13600.0)
    assert top.points[-1].value == 17600.0  # the printed value, exactly
    assert calibration.tick_offset_pixels == pytest.approx(-4.0, abs=0.7)  # tick minus label
    assert top.points[1].value == pytest.approx(12600, abs=150)  # 13,000 on the unshifted scale
    assert top.diagnostics["end_measured"] == pytest.approx(17600, abs=100)


def test_a_last_label_set_off_the_line_end_still_gets_the_end_point():
    series, _ = _read(
        [(_FUND, _NAVY), (_INDEX, _ORANGE)], x_labels=[("2021", 70), ("2022", 260), ("Sep 2023", 462)]
    )
    assert all(one.points[-1].x == "Sep 2023" for one in series)


def test_names_come_from_the_legend_sample_of_the_same_colour():
    legend = [("Growth Fund", [120, 300, 220, 314]), ("Bond Index", [320, 300, 410, 314])]
    image, ocr, roles = _chart([(_FUND, _NAVY), (_INDEX, _ORANGE)], legend)
    image[306:309, 80:112] = _ORANGE  # samples left of each entry, colours crossed over
    image[306:309, 280:312] = _NAVY
    series, _ = read_chart_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION)
    names = {one.name: one.points[-1].pixel_y for one in series}
    assert names["Bond Index"] < names["Growth Fund"]  # navy, the upper line, is the index here


def test_legend_entries_that_print_end_values_are_matched_by_value():
    legend = [("Growth Fund - $18,000", [120, 300, 280, 314]), ("Bond Index - $14,000", [120, 320, 270, 334])]
    image, ocr, roles = _chart([(_FUND, _NAVY), (_INDEX, _ORANGE)], legend)
    image[306:309, 80:112] = (90, 90, 90)  # samples in a colour that tells nothing
    image[326:329, 80:112] = (90, 90, 90)
    series, _ = read_chart_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION)
    top, bottom = sorted(series, key=lambda one: one.points[-1].pixel_y)
    assert (top.name, top.end_label) == ("Growth Fund", 18000.0)
    assert (bottom.name, bottom.end_label) == ("Bond Index", 14000.0)


def test_coded_end_labels_name_the_series():
    texts = [
        ("$18,000 (b)", [470, 73, 550, 87]),
        ("$14,000 (a)", [470, 113, 550, 127]),
        ("(a) Bond Index", [120, 300, 230, 314]),
        ("(b) Growth Fund", [120, 320, 240, 334]),
    ]
    image, ocr, roles = _chart([(_FUND, _NAVY), (_INDEX, _ORANGE)], texts)
    image[306:309, 80:112] = (90, 90, 90)
    image[326:329, 80:112] = (90, 90, 90)
    series, _ = read_chart_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION)
    top, bottom = sorted(series, key=lambda one: one.points[-1].pixel_y)
    assert (top.name, bottom.name) == ("(b) Growth Fund", "(a) Bond Index")


def test_an_axis_in_thousands_takes_its_unit_from_the_end_values():
    calibration = _CALIBRATION.model_copy(
        update={"slope": -0.1, "intercept": 26.0, "visible_labeled_range": (0.0, 20.0)}
    )
    texts = [("$18,000", [470, 73, 530, 87]), ("$14,000", [470, 113, 530, 127])]
    image, ocr, roles = _chart([(_FUND, _NAVY), (_INDEX, _ORANGE)], texts)
    series, fitted = read_chart_series(image, ocr, roles, calibration, YCalibrationResult(), _REGION)
    assert fitted.slope == pytest.approx(-100.0)
    assert fitted.visible_labeled_range == (0.0, 20000.0)  # the stated range follows the unit
    assert sorted(one.points[0].value for one in series)[0] == pytest.approx(10000, abs=150)


def test_a_missed_line_leaves_its_end_value_out_and_the_rest_paired():
    # three values are printed, two lines are drawn: the middle value belongs to neither
    texts = [
        ("$18,000", [470, 73, 530, 87]),
        ("$16,000", [470, 93, 530, 107]),
        ("$14,000", [470, 113, 530, 127]),
    ]
    series, _ = _read([(_FUND, _NAVY), (_INDEX, _ORANGE)], texts)
    top, bottom = sorted(series, key=lambda one: one.points[-1].pixel_y)
    assert (top.end_label, bottom.end_label) == (18000.0, 14000.0)
    assert top.diagnostics["end_labels_unpaired"] == 1.0


def test_a_name_printed_beside_an_end_value_names_the_line():
    texts = [
        ("$18,000", [470, 73, 530, 87]),
        ("Growth Fund", [540, 73, 630, 87]),
        ("$14,000", [470, 113, 530, 127]),
        ("Bond Index", [540, 113, 620, 127]),
    ]
    series, _ = _read([(_FUND, _NAVY), (_INDEX, _ORANGE)], texts)
    top, bottom = sorted(series, key=lambda one: one.points[-1].pixel_y)
    assert (top.name, bottom.name) == ("Growth Fund", "Bond Index")


def test_a_sample_that_ocr_read_into_the_text_box_is_still_found():
    # the boxes start at the samples, as when OCR reads a drawn line as dashes
    legend = [("-Growth Fund", [80, 300, 220, 314]), ("-Bond Index", [280, 300, 410, 314])]
    image, ocr, roles = _chart([(_FUND, _NAVY), (_INDEX, _ORANGE)], legend)
    image[306:309, 82:112] = _NAVY
    image[306:309, 282:312] = _ORANGE
    for left in (120, 320):  # letters: ink as tall as the box
        image[301:313, left : left + 80 : 6] = 0
    series, _ = read_chart_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION)
    top, bottom = sorted(series, key=lambda one: one.points[-1].pixel_y)
    assert (top.name, bottom.name) == ("Growth Fund", "Bond Index")


def test_samples_that_do_not_tell_the_lines_apart_give_no_names():
    legend = [("Growth Fund", [120, 300, 220, 314]), ("Bond Index", [320, 300, 410, 314])]
    image, ocr, roles = _chart([(_FUND, _NAVY), (_INDEX, _ORANGE)], legend)
    image[306:309, 80:112] = (90, 90, 90)
    image[306:309, 280:312] = (90, 90, 90)
    series, _ = read_chart_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION)
    assert [one.name for one in series] == [None, None]


def _series(values):
    return LineSeries(
        points=[
            SeriesPoint(x=str(index), value=value, pixel_x=float(index), pixel_y=0.0, method="column")
            for index, value in enumerate(values)
        ]
    )


def test_a_flat_or_short_series_that_starts_off_the_common_start_is_dropped():
    lines = [_series([10000, 11000, 12500, 14000]), _series([10000, 10800, 11900, 12600])]
    gridline = _series([15000, 15010, 14995, 15000])
    arrow = _series([17800, 17900])
    kept = _drop_strays([*lines, gridline, arrow], _CALIBRATION)
    assert kept == lines


def test_a_real_line_with_a_misread_start_is_kept():
    lines = [_series([10000, 11000, 12500, 14000]), _series([10000, 10800, 11900, 12600])]
    misread = _series([16500, 11200, 12900, 15000])  # its start ran into a legend sample
    assert _drop_strays([*lines, misread], _CALIBRATION) == [*lines, misread]


def test_a_legend_sample_stands_alone_but_a_line_end_does_not():
    image = np.full((60, 200, 3), 255, np.uint8)
    image[20:23, 40:70] = 0  # a sample, with the plot's spine 3 px to its left
    image[10:50, 36] = 0
    image[40:43, 10:90] = 0  # a line whose last 20 px look like a sample beside a label
    assert _stands_alone(image, (40, 20, 70, 23), -1)
    assert not _stands_alone(image, (70, 40, 90, 43), -1)


@pytest.mark.parametrize("printed", [0, 2])
def test_a_rider_is_dropped_unless_a_printed_end_value_needs_its_line(monkeypatch, printed):
    grey = (170, 170, 170)
    texts = [("$18,000", [470, 73, 530, 87]), ("$17,000", [470, 86, 530, 100])][:printed]
    image, ocr, roles = _chart([], texts)
    for points, colour, thickness in [
        ([(70, 160), (260, 131), (400, 101), (450, 90)], grey, 2),
        (_FUND, (20, 20, 20), 4),
    ]:
        for start, end in zip(points, points[1:], strict=False):
            cv2.line(image, start, end, colour, thickness)

    def flagged(*args, **kwargs):  # the grey line, hidden under the black, flagged as a rider
        traced = trace_series(*args, **kwargs)
        for one in traced:
            one.rider = one.colour == grey
        return traced

    monkeypatch.setattr(chart_series, "trace_series", flagged)
    series, _ = read_chart_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION)
    assert len(series) == (2 if printed else 0)  # a single line is left to the single-series reader


def test_only_samples_centred_in_the_plot_are_hidden_from_tracing(monkeypatch):
    # one legend inside the plot's top left, one beside the plot's right edge, its sample across it
    legend = [("Growth Fund", [120, 68, 220, 82]), ("Bond Index", [482, 150, 560, 164])]
    image, ocr, roles = _chart([(_FUND, _NAVY), (_INDEX, _ORANGE)], legend)
    image[74:77, 72:112] = _NAVY
    image[156:159, 452:478] = _ORANGE
    seen = {}

    def spy(*args, hidden=(), **kwargs):
        seen["hidden"] = list(hidden)
        return trace_series(*args, hidden=hidden, **kwargs)

    monkeypatch.setattr(chart_series, "trace_series", spy)
    read_chart_series(image, ocr, roles, _CALIBRATION, YCalibrationResult(), _REGION)
    assert len(seen["hidden"]) == 1
    left, top, right, bottom = seen["hidden"][0]
    assert left < 80 and 70 <= top <= bottom <= 80
