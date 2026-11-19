import pytest

from sci_fi_parser.object_detection.computer_vision.bars import BarCandidate, BoundingBox
from sci_fi_parser.object_detection.computer_vision.calibration import (
    calibrate_label_axis,
    calibrate_y_axis,
)
from sci_fi_parser.object_detection.computer_vision.roles import infer_axis_roles
from sci_fi_parser.object_detection.models import AxisCandidate, RoleInferenceResult
from sci_fi_parser.object_detection.normalization import normalize_ocr_output


def _bars():
    return [
        BarCandidate(BoundingBox(75, 90, 30, 110)),
        BarCandidate(BoundingBox(165, 65, 30, 135)),
        BarCandidate(BoundingBox(255, 115, 30, 85)),
    ]


def _chart_ocr(*, x_labels=("A", "B", "C"), y_values=("100", "50", "0")):
    labels = [*y_values, *x_labels, "Revenue"]
    boxes = [
        [15, 34, 48, 46],
        [20, 124, 48, 136],
        [35, 214, 48, 226],
        *[[x - 15, 214, x + 15, 226] for x in (90, 180, 270)[: len(x_labels)]],
        [120, 10, 210, 25],
    ]
    return normalize_ocr_output(labels, [0.99] * len(labels), boxes)


def _roles_for_all_tokens(ocr, *, values=None):
    parsed_values = values or {token.token_id: token.parsed_number for token in ocr.tokens}
    candidate = AxisCandidate(
        candidate_id="y-0",
        kind="y_column",
        token_ids=[token.token_id for token in ocr.tokens],
        score=0.8,
        score_components={},
        bounds={"left": 10, "top": 10, "right": 40, "bottom": 150},
        parsed_values=parsed_values,
    )
    return RoleInferenceResult(
        y_candidates=[candidate],
        selected_y_candidate_id="y-0",
        confidence=0.8,
    )


def test_joint_inference_assigns_axes_and_leaves_annotations_unselected():
    roles = infer_axis_roles(_chart_ocr(), (360, 280), _bars())
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert roles.abstention_reason is None
    assert roles.selected_y_candidate_id is not None
    assert roles.selected_x_candidate_id is not None
    assert [assigned[f"ocr-{index}"] for index in range(3)] == ["y_tick"] * 3
    assert [assigned[f"ocr-{index}"] for index in range(3, 6)] == ["x_label"] * 3
    assert assigned["ocr-6"] == "other"
    assert any(pair.accepted and pair.shared_token_ids == ["ocr-2"] for pair in roles.pair_diagnostics)
    assert roles.winner_runner_up_margin is not None


def test_inference_without_tokens_reports_both_abstentions():
    roles = infer_axis_roles(normalize_ocr_output([], [], []), (200, 100))

    assert roles.confidence == 0.0
    assert roles.abstention_reason == "OCR returned no tokens"
    assert roles.x_abstention_reason == "OCR returned no tokens"
    assert roles.y_abstention_reason == "OCR returned no tokens"


def test_inference_without_numeric_column_keeps_tokens_as_other():
    ocr = normalize_ocr_output(
        ["A", "B"],
        [0.9, 0.9],
        [[50, 200, 70, 215], [150, 200, 170, 215]],
    )

    roles = infer_axis_roles(ocr, (240, 240))

    assert roles.selected_y_candidate_id is None
    assert roles.selected_x_candidate_id is None
    assert roles.x_abstention_reason == "no x/y pair passed endpoint ownership checks"
    assert all(assignment.role == "other" for assignment in roles.assignments)


def test_inference_without_element_anchors_uses_chart_geometry():
    roles = infer_axis_roles(_chart_ocr(), (360, 280))

    assert roles.selected_y_candidate_id is not None
    selected = next(
        candidate
        for candidate in roles.y_candidates
        if candidate.candidate_id == roles.selected_y_candidate_id
    )
    assert selected.score_components["elements_on_right"] > 0


def test_scientific_axis_multiplier_is_applied_to_tick_values():
    ocr = normalize_ocr_output(
        ["1.0", "0.5", "0.0", "1e6", "A", "B"],
        [1.0] * 6,
        [
            [20, 35, 48, 45],
            [20, 95, 48, 105],
            [20, 155, 48, 165],
            [50, 15, 80, 25],
            [100, 220, 120, 235],
            [200, 220, 220, 235],
        ],
    )

    roles = infer_axis_roles(ocr, (300, 260), _bars())
    selected = next(
        candidate
        for candidate in roles.y_candidates
        if candidate.candidate_id == roles.selected_y_candidate_id
    )

    assert selected.score_components["axis_multiplier"] == 1_000_000
    assert selected.parsed_values["ocr-0"].value == 1_000_000
    assert selected.parsed_values["ocr-0"].parsed_text == "1.0 * 1e+06"


def test_explicit_multiplier_joined_to_column_is_removed_from_ticks():
    ocr = normalize_ocr_output(
        ["0.0", "0.5", "1.0", "1e6", "A", "B"],
        [1.0] * 6,
        [
            [16, 155, 26, 165],
            [16, 95, 26, 105],
            [16, 35, 26, 45],
            [30, 15, 42, 25],
            [100, 220, 120, 235],
            [200, 220, 220, 235],
        ],
    )

    roles = infer_axis_roles(ocr, (300, 260), _bars())
    selected = next(
        candidate
        for candidate in roles.y_candidates
        if candidate.candidate_id == roles.selected_y_candidate_id
    )

    assert "ocr-3" not in selected.token_ids
    assert selected.score_components["axis_multiplier"] == 1_000_000


def test_large_tick_values_are_not_scaled_by_a_separate_multiplier():
    ocr = normalize_ocr_output(
        ["1000", "500", "0", "1e6", "A", "B"],
        [1.0] * 6,
        [
            [20, 35, 48, 45],
            [20, 95, 48, 105],
            [20, 155, 48, 165],
            [50, 15, 80, 25],
            [100, 220, 120, 235],
            [200, 220, 220, 235],
        ],
    )

    roles = infer_axis_roles(ocr, (300, 260), _bars())
    selected = next(
        candidate
        for candidate in roles.y_candidates
        if candidate.candidate_id == roles.selected_y_candidate_id
    )

    assert "axis_multiplier" not in selected.score_components
    assert selected.parsed_values["ocr-0"].value == 1000


def test_non_decreasing_and_duplicate_y_candidates_explain_rejection():
    non_decreasing = infer_axis_roles(
        _chart_ocr(y_values=("0", "50", "100")),
        (360, 280),
        _bars(),
    )
    duplicate = infer_axis_roles(
        _chart_ocr(y_values=("10", "10", "10")),
        (360, 280),
        _bars(),
    )

    assert any(
        "numeric values do not decrease down the image" in candidate.rejection_reasons
        for candidate in non_decreasing.y_candidates
    )
    assert any(
        "fewer than two distinct numeric values" in candidate.rejection_reasons
        for candidate in duplicate.y_candidates
    )


def test_pair_rejects_more_than_one_shared_token():
    ocr = normalize_ocr_output(
        ["100", "50", "A"],
        [1.0] * 3,
        [
            [20, 95, 48, 105],
            [20, 99, 48, 109],
            [100, 97, 130, 107],
        ],
    )

    roles = infer_axis_roles(ocr, (200, 200))

    assert any(
        pair.rejection_reason == "x/y candidates share more than one token" for pair in roles.pair_diagnostics
    )


def test_middle_y_tick_cannot_be_shared_with_an_x_label_row():
    ocr = normalize_ocr_output(
        ["100", "50", "0", "A", "B"],
        [1.0] * 5,
        [
            [15, 34, 48, 46],
            [20, 124, 48, 136],
            [35, 214, 48, 226],
            [100, 124, 130, 136],
            [200, 124, 230, 136],
        ],
    )

    roles = infer_axis_roles(ocr, (360, 280), _bars())

    assert roles.selected_x_candidate_id is None
    assert any(
        pair.shared_token_ids == ["ocr-1"]
        and pair.rejection_reason == "shared token is not the bottommost y tick"
        for pair in roles.pair_diagnostics
    )


def test_y_endpoint_alone_does_not_supply_x_axis_evidence():
    roles = infer_axis_roles(_chart_ocr(x_labels=()), (360, 280), _bars())

    assert roles.selected_y_candidate_id is not None
    assert roles.selected_x_candidate_id is None
    assert any(
        pair.rejection_reason == "shared y endpoint leaves no x-only evidence"
        for pair in roles.pair_diagnostics
    )


def test_x_evidence_must_extend_right_of_y_column():
    ocr = normalize_ocr_output(
        ["100", "50", "0", "left"],
        [1.0] * 4,
        [
            [15, 34, 48, 46],
            [20, 124, 48, 136],
            [35, 214, 48, 226],
            [0, 214, 25, 226],
        ],
    )

    roles = infer_axis_roles(ocr, (360, 280), _bars())

    assert any(
        pair.rejection_reason == "x-only evidence does not extend right of the y-label column"
        for pair in roles.pair_diagnostics
    )


def test_calibration_without_selected_candidate_preserves_role_failure():
    roles = RoleInferenceResult(confidence=0.0, abstention_reason="ambiguous labels")

    calibration = calibrate_y_axis(normalize_ocr_output([], [], []), roles, 200)

    assert not calibration.succeeded
    assert calibration.failure_reason == "ambiguous labels"


def test_calibration_requires_at_least_two_parsed_labels():
    ocr = normalize_ocr_output(
        ["100", "label"],
        [1.0, 1.0],
        [[10, 15, 40, 25], [10, 55, 40, 65]],
    )
    parsed_values = {"ocr-0": ocr.tokens[0].parsed_number}

    calibration = calibrate_y_axis(
        ocr,
        _roles_for_all_tokens(ocr, values=parsed_values),
        200,
    )

    assert calibration.failure_reason == "at least two numeric y labels are required"


def test_calibration_requires_distinct_positions_and_values():
    ocr = normalize_ocr_output(
        ["10", "10"],
        [1.0, 1.0],
        [[10, 15, 40, 25], [10, 55, 40, 65]],
    )

    calibration = calibrate_y_axis(ocr, _roles_for_all_tokens(ocr), 200)

    assert calibration.failure_reason == "y labels do not contain two distinct positions and values"


def test_calibration_rejects_non_decreasing_values():
    ocr = normalize_ocr_output(
        ["0", "50", "100"],
        [1.0] * 3,
        [[10, 15, 40, 25], [10, 75, 40, 85], [10, 135, 40, 145]],
    )

    calibration = calibrate_y_axis(ocr, _roles_for_all_tokens(ocr), 200)

    assert calibration.failure_reason == "all y-label pairs imply a non-negative slope"
    assert calibration.inlier_threshold_pixels == 7.5


def test_calibration_rejects_material_disagreement():
    ocr = normalize_ocr_output(
        ["100", "20", "90", "10"],
        [1.0] * 4,
        [[10, 15, 40, 25], [10, 55, 40, 65], [10, 95, 40, 105], [10, 135, 40, 145]],
    )

    calibration = calibrate_y_axis(ocr, _roles_for_all_tokens(ocr), 200)

    assert calibration.failure_reason == "numeric labels disagree materially with a linear scale"


def test_calibration_rejects_three_high_confidence_inconsistent_labels():
    # On neither a linear nor a log scale: evenly spaced 100, 10, 1 would be a log axis.
    ocr = normalize_ocr_output(
        ["100", "90", "1"],
        [0.99] * 3,
        [[10, 15, 40, 25], [10, 75, 40, 85], [10, 135, 40, 145]],
    )

    calibration = calibrate_y_axis(ocr, _roles_for_all_tokens(ocr), 200)

    assert calibration.failure_reason == "three high-confidence labels do not agree on a linear scale"


def test_calibration_reports_fit_diagnostics_and_extrapolation_limits():
    ocr = normalize_ocr_output(
        ["100", "50", "0"],
        [0.99] * 3,
        [[10, 15, 40, 25], [10, 75, 40, 85], [10, 135, 40, 145]],
    )

    calibration = calibrate_y_axis(ocr, _roles_for_all_tokens(ocr), 200)

    assert calibration.succeeded
    assert calibration.slope == pytest.approx(-50 / 60)
    assert calibration.visible_labeled_range == (0.0, 100.0)
    assert calibration.residual_pixel_mae == pytest.approx(0.0, abs=1e-12)
    assert all(item.fit_available for item in calibration.leave_one_out)
    assert calibration.extrapolation_limits is not None
    assert calibration.extrapolation_limits.pixel_y_min == 0.0
    assert calibration.extrapolation_limits.pixel_y_max == 170.0


def test_two_label_calibration_marks_leave_one_out_fits_unavailable():
    ocr = normalize_ocr_output(
        ["100", "0"],
        [1.0, 1.0],
        [[10, 15, 40, 25], [10, 135, 40, 145]],
    )

    calibration = calibrate_y_axis(ocr, _roles_for_all_tokens(ocr), 200)

    assert calibration.succeeded
    assert [item.fit_available for item in calibration.leave_one_out] == [False, False]


def _line_chart_with_corner_x_label():
    # A clean y column (100..0) plus the first x label ("1984") at the bottom-left,
    # right-aligned closely enough to join the column's candidate group.
    y_values = ["100", "80", "60", "40", "20", "0"]
    x_labels = ["1984", "1986", "1988", "1990"]
    labels = [*y_values, *x_labels]
    boxes = [
        *[[18, y - 6, 40, y + 6] for y in range(30, 231, 40)],
        [25, 244, 55, 256],
        *[[x - 15, 244, x + 15, 256] for x in (120, 195, 270)],
    ]
    return normalize_ocr_output(labels, [0.99] * len(labels), boxes)


def test_stray_corner_label_does_not_reject_an_otherwise_clean_y_column():
    ocr = _line_chart_with_corner_x_label()
    roles = infer_axis_roles(ocr, (360, 280))
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert roles.selected_y_candidate_id is not None
    assert [assigned[f"ocr-{index}"] for index in range(6)] == ["y_tick"] * 6
    assert assigned["ocr-6"] != "y_tick"
    assert calibrate_y_axis(ocr, roles, 280).succeeded


def test_rotated_labels_do_not_widen_y_column_alignment():
    # Upright y ticks plus tall, rotated x labels; tall boxes must not inflate the tolerance.
    y_values = ["1.0", "0.8", "0.6", "0.4", "0.2", "0.0"]
    years = [str(year) for year in range(1990, 1998)]
    labels = [*y_values, *years]
    boxes = [
        *[[18, y - 6, 40, y + 6] for y in range(30, 231, 40)],
        *[[x - 6, 240, x + 6, 280] for x in range(60, 341, 40)],
    ]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)

    roles = infer_axis_roles(ocr, (360, 290))
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert roles.thresholds["y_group_alignment_pixels"] == pytest.approx(18.0)
    assert [assigned[f"ocr-{index}"] for index in range(6)] == ["y_tick"] * 6
    assert all(assigned[f"ocr-{index}"] != "y_tick" for index in range(6, 14))


def test_ocr_jitter_on_one_tick_does_not_drop_it_from_a_clean_column():
    # The top tick sits a few pixels off the scale. Without an outlier threshold the
    # column minus that tick scores marginally better and the tick is lost.
    y_values = ["100", "80", "60", "40", "20", "0"]
    labels = [*y_values, "A", "B", "C"]
    boxes = [
        [21, 27, 43, 39],
        *[[18, y - 6, 40, y + 6] for y in range(70, 231, 40)],
        *[[x - 15, 244, x + 15, 256] for x in (90, 180, 270)],
    ]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)

    roles = infer_axis_roles(ocr, (360, 280))
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"] for index in range(6)] == ["y_tick"] * 6


def test_labels_hanging_from_the_axis_group_by_their_top_edge():
    # Rotated labels of different lengths share a top edge, but their centres spread
    # further apart than the row tolerance.
    labels = ["100", "50", "0", "A", "Bravo", "Charlie"]
    boxes = [
        [15, 34, 48, 46],
        [20, 124, 48, 136],
        [35, 214, 48, 226],
        [84, 230, 96, 242],
        [174, 230, 186, 270],
        [264, 230, 276, 300],
    ]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)

    roles = infer_axis_roles(ocr, (360, 320), _bars())
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"] for index in range(3, 6)] == ["x_label"] * 3


def _numeric_x_chart(y_zero_box, corner_box):
    # y ticks 100..0 every 40 px, right-aligned at x=40, and a numeric x axis whose first
    # label ("0") sits at the bottom-left corner. The text is tall enough that the corner
    # label's 20 px offset stays under the column's outlier threshold.
    labels = ["100", "80", "60", "40", "20", "0", "0", "50", "100", "150"]
    boxes = [
        *[[18, y - 10, 40, y + 10] for y in range(30, 191, 40)],
        y_zero_box,
        corner_box,
        *[[x - 12, 240, x + 12, 260] for x in (120, 195, 270)],
    ]
    return normalize_ocr_output(labels, [0.99] * len(labels), boxes)


def test_corner_label_off_the_y_scale_is_the_first_x_label():
    ocr = _numeric_x_chart([32, 220, 40, 240], [46, 240, 54, 260])

    roles = infer_axis_roles(ocr, (360, 280))
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"] for index in range(6)] == ["y_tick"] * 6
    assert [assigned[f"ocr-{index}"] for index in range(6, 10)] == ["x_label"] * 4


def test_right_aligned_bottom_tick_stays_on_the_y_axis_despite_jitter():
    # The y "0" sits 12 px (0.3 spacings) below its grid position, level with the x row,
    # but stays right-aligned with the column, so it is still a y tick.
    labels = ["100", "80", "60", "40", "20", "0", "A", "B", "C"]
    boxes = [
        *[[18, y - 6, 40, y + 6] for y in range(30, 191, 40)],
        [32, 236, 40, 248],
        *[[x - 12, 238, x + 12, 250] for x in (120, 195, 270)],
    ]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)

    roles = infer_axis_roles(ocr, (360, 280))
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"] for index in range(6)] == ["y_tick"] * 6
    assert [assigned[f"ocr-{index}"] for index in range(6, 9)] == ["x_label"] * 3


def test_selected_column_regains_an_on_scale_tick_left_out_of_its_group():
    # The y "0" is narrower and sits left of the column's right edge; a candidate group
    # seeded at the corner label leaves it out, and the column must take it back.
    ocr = _numeric_x_chart([14, 220, 22, 240], [46, 240, 54, 260])

    roles = infer_axis_roles(ocr, (360, 280))
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"] for index in range(6)] == ["y_tick"] * 6
    assert assigned["ocr-6"] == "x_label"


def test_band_keeps_labels_sharing_its_top_edge_where_bars_were_missed():
    # Six labels hang from the axis; the bar detector found bars under the four short
    # ones only. The two long labels share the top edge and still belong to the band.
    labels = ["100", "50", "0", "A", "B", "C", "D", "Long label", "Longer label"]
    boxes = [
        [15, 34, 40, 46],
        [20, 124, 40, 136],
        [28, 214, 40, 226],
        *[[x - 6, 240, x + 6, 252] for x in (60, 120, 180, 240)],
        *[[x - 6, 240, x + 6, 330] for x in (300, 360)],
    ]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)
    bars = [BarCandidate(BoundingBox(x - 15, 100, 30, 120)) for x in (60, 120, 180, 240)]

    roles = infer_axis_roles(ocr, (400, 360), bars)
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"] for index in range(3, 9)] == ["x_label"] * 6


def _distance_chart(extra_labels=(), extra_boxes=()):
    # Five labels hang from the axis; the first and fourth wrap onto a second line.
    labels = ["100", "50", "0", "Less than", "1-3Km", "3-5Km", "More than", "Undefined", *extra_labels]
    boxes = [
        [20, 40, 50, 58],
        [26, 130, 50, 148],
        [38, 220, 50, 238],
        *[[x - 30, 244, x + 30, 262] for x in (110, 200, 290, 380, 470)],
        *extra_boxes,
    ]
    return normalize_ocr_output(labels, [0.99] * len(labels), boxes)


def test_wrapped_lines_join_their_labels_and_the_band_hangs_from_the_first_line():
    # Bars were found under the wrapped labels only, so the band of second lines scores
    # best; the one-line labels share the first line and must still be labels.
    ocr = _distance_chart(["1Km", "5Km"], [[x - 16, 262, x + 16, 280] for x in (110, 380)])
    bars = [BarCandidate(BoundingBox(x - 20, 120, 40, 110)) for x in (110, 380)]

    roles = infer_axis_roles(ocr, (512, 300), bars)
    assigned = {assignment.token_id: assignment for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"].role for index in range(3, 10)] == ["x_label"] * 7
    assert assigned["ocr-8"].reason == "wrapped line of x label ocr-3"
    assert assigned["ocr-9"].reason == "wrapped line of x label ocr-6"


def _value_column(texts, tops, left=20, right=44):
    return normalize_ocr_output(texts, [0.99] * len(texts), [[left, top, right, top + 12] for top in tops])


def test_column_with_two_stray_numbers_still_finds_its_scale():
    ocr = _value_column(["7", "6", "5", "400", "3", "200"], [20, 70, 120, 170, 220, 270])

    roles = infer_axis_roles(ocr, (512, 320))

    selected = next(c for c in roles.y_candidates if c.candidate_id == roles.selected_y_candidate_id)
    assert sorted(parsed.value for parsed in selected.parsed_values.values()) == [3, 5, 6, 7]


def test_neat_minority_does_not_overrule_a_column_of_correct_ticks():
    # "1,000" misread as "1.000" parses as 1, so the misreads form a line of their own.
    texts = ["4.000", "3,500", "3,000", "2,500", "2.000", "1,500", "1.000", "500", "0"]
    ocr = _value_column(texts, [20 + 30 * index for index in range(9)])

    roles = infer_axis_roles(ocr, (512, 320))

    values = {
        tuple(sorted(parsed.value for parsed in candidate.parsed_values.values()))
        for candidate in roles.y_candidates
    }
    assert (0.0, 1.0, 2.0, 4.0) not in values


def test_axis_title_under_a_single_label_is_not_a_wrapped_line():
    ocr = _distance_chart(["Distance"], [[260, 263, 320, 281]])

    roles = infer_axis_roles(ocr, (512, 300))
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"] for index in range(3, 8)] == ["x_label"] * 5
    assert assigned["ocr-8"] == "other"


def test_lone_wrapped_line_away_from_the_band_centre_joins_its_label():
    ocr = _distance_chart(["Kingdom"], [[445, 263, 495, 281]])

    roles = infer_axis_roles(ocr, (512, 300))
    assigned = {assignment.token_id: assignment for assignment in roles.assignments}

    assert assigned["ocr-8"].role == "x_label"
    assert assigned["ocr-8"].reason == "wrapped line of x label ocr-7"


def test_text_under_a_row_of_numbers_is_a_title_not_a_wrapped_line():
    labels = ["30", "20", "10", "1990", "2000", "2010", "2020", "Year"]
    boxes = [[20, top, 44, top + 12] for top in (40, 130, 220)]
    boxes += [[x - 15, 262, x + 15, 276] for x in (100, 200, 300, 400)]
    boxes += [[385, 276, 415, 290]]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)

    assigned = {item.token_id: item.role for item in infer_axis_roles(ocr, (512, 300)).assignments}

    assert assigned["ocr-7"] == "other"


def test_a_word_inside_a_row_of_numbers_is_a_title():
    labels = ["30", "20", "10", "2", "4", "pH", "6", "8"]
    boxes = [[20, top, 44, top + 12] for top in (40, 130, 220)]
    boxes += [[x - 10, 262, x + 10, 278] for x in (100, 180, 240, 300, 400)]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)

    assigned = {item.token_id: item.role for item in infer_axis_roles(ocr, (512, 300)).assignments}

    assert assigned["ocr-5"] == "other"
    assert [assigned[f"ocr-{index}"] for index in (3, 4, 6, 7)] == ["x_label"] * 4


def test_first_lines_of_wrapped_ranges_are_not_numbers():
    labels = ["30", "20", "10", "1983-", "1988-", "1993-", "1987", "1992", "1997"]
    boxes = [[20, top, 44, top + 12] for top in (40, 130, 220)]
    boxes += [[x - 18, 256, x + 18, 270] for x in (150, 280, 410)]
    boxes += [[x - 16, 271, x + 16, 285] for x in (150, 280, 410)]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)

    assigned = {item.token_id: item.role for item in infer_axis_roles(ocr, (512, 300)).assignments}

    assert [assigned[f"ocr-{index}"] for index in range(3, 9)] == ["x_label"] * 6


def test_dot_among_thousands_commas_is_a_misread_comma():
    texts = ["4.000", "3,500", "3,000", "2,500", "2.000", "1,500", "1.000", "500", "0"]
    ocr = _value_column(texts, [20 + 30 * index for index in range(9)])

    calibration = calibrate_y_axis(ocr, infer_axis_roles(ocr, (512, 320)), 320)

    assert calibration.succeeded
    assert calibration.visible_labeled_range == (0.0, 4000.0)


def test_vertical_text_stacked_against_labels_is_not_a_wrapped_line():
    # In the rotated frame of a horizontal bar chart, text printed beside two labels
    # sits stacked against them but runs vertically.
    ocr = _distance_chart(["ab", "cd"], [[x - 7, 219, x + 7, 243] for x in (110, 200)])

    roles = infer_axis_roles(ocr, (512, 300))
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"] for index in range(3, 8)] == ["x_label"] * 5
    assert [assigned["ocr-8"], assigned["ocr-9"]] == ["other", "other"]


@pytest.mark.parametrize(
    ("label_size", "title", "title_box"),
    [
        ((28, 12), "(Year)", [390, 240, 430, 252]),  # closes a row of level labels
        ((12, 60), "Year", [215, 262, 245, 274]),  # centred under vertical labels, inside their row
    ],
)
def test_axis_title_beside_or_under_the_label_row_is_not_a_label(label_size, title, title_box):
    label_width, label_height = label_size
    labels = ["100", "50", "0", "2014", "2015", "2016", "2017", title]
    boxes = [
        [15, 34, 40, 46],
        [20, 124, 40, 136],
        [28, 214, 40, 226],
        *[[x - label_width / 2, 240, x + label_width / 2, 240 + label_height] for x in (90, 180, 270, 360)],
        title_box,
    ]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)

    roles = infer_axis_roles(ocr, (480, 300))
    assigned = {assignment.token_id: assignment.role for assignment in roles.assignments}

    assert [assigned[f"ocr-{index}"] for index in range(3, 7)] == ["x_label"] * 4
    assert assigned["ocr-7"] == "other"


def test_tick_with_a_lost_decimal_point_stays_on_the_scale():
    ocr = _chart_ocr(y_values=("0.8", "04", "0"))

    roles = infer_axis_roles(ocr, (320, 240), _bars())
    calibration = calibrate_y_axis(ocr, roles, 240)

    assert [assignment.role for assignment in roles.assignments[:3]] == ["y_tick"] * 3
    assert sorted(label.value for label in calibration.inliers) == [0.0, 0.4, 0.8]


def _log_column(texts=("10000", "1000", "100", "10", "1")):
    tops = [30 + 50 * index for index in range(len(texts))]
    return normalize_ocr_output(list(texts), [0.99] * len(texts), [[20, top, 50, top + 12] for top in tops])


def _calibrated(ocr, size=(512, 320)):
    return calibrate_y_axis(ocr, infer_axis_roles(ocr, size), size[1])


def test_evenly_spaced_powers_of_ten_are_a_log_scale():
    calibration = _calibrated(_log_column())

    assert calibration.succeeded
    assert calibration.scale == "log"
    assert calibration.visible_labeled_range == (1.0, 10000.0)
    assert calibration.value_at(36) == pytest.approx(10000, rel=1e-6)
    # Halfway between two gridlines is the geometric, not the arithmetic, mean.
    assert calibration.value_at(36 + 25) == pytest.approx(10000 / 10**0.5, rel=1e-6)


def test_log_scale_fits_powers_of_any_base_and_mixed_steps():
    assert _calibrated(_log_column(("32", "16", "8", "4", "2"))).scale == "log"

    # 1-5-10 steps: ticks at their log positions, as on the charts in the wild.
    values = ["100", "50", "10", "5", "1"]
    tops = [30 + 100 * position for position in (0.0, 0.301, 1.0, 1.301, 2.0)]
    ocr = normalize_ocr_output(values, [0.99] * 5, [[20, top, 50, top + 12] for top in tops])

    assert _calibrated(ocr).scale == "log"


def test_evenly_spaced_linear_ticks_stay_linear():
    calibration = _calibrated(_log_column(("50", "40", "30", "20", "10")))

    assert calibration.scale == "linear"
    assert calibration.value_at(36) == pytest.approx(50, rel=1e-6)


def test_two_labels_cannot_show_a_log_scale():
    ocr = normalize_ocr_output(["1000", "10"], [0.99] * 2, [[20, 30, 50, 42], [20, 230, 50, 242]])

    assert _calibrated(ocr).scale == "linear"


def test_a_zero_tick_means_linear():
    assert _calibrated(_log_column(("400", "300", "200", "100", "0"))).scale == "linear"


def _label_row(texts, centres=None, y=280):
    centres = centres or [100 + 80 * index for index in range(len(texts))]
    y_values = ["30", "20", "10"]
    boxes = [[20, top, 44, top + 12] for top in (40, 130, 220)]
    boxes += [[centre - 15, y, centre + 15, y + 12] for centre in centres]
    labels = [*y_values, *texts]
    return normalize_ocr_output(labels, [0.99] * len(labels), boxes)


def test_numeric_x_labels_get_a_range_and_a_pixel_scale():
    ocr = _label_row(["1990", "2000", "2010", "2020"])

    calibration = calibrate_label_axis(ocr, infer_axis_roles(ocr, (512, 320)), 512)

    assert calibration.succeeded
    assert calibration.value_axis == "x"
    assert calibration.scale == "linear"
    assert calibration.visible_labeled_range == (1990.0, 2020.0)
    assert calibration.value_at(140) == pytest.approx(1995, rel=1e-6)


def test_x_axis_may_run_backwards():
    ocr = _label_row(["2020", "2010", "2000", "1990"])

    calibration = calibrate_label_axis(ocr, infer_axis_roles(ocr, (512, 320)), 512)

    assert calibration.succeeded
    assert calibration.slope < 0
    assert calibration.visible_labeled_range == (1990.0, 2020.0)


def test_x_range_includes_labels_off_the_fitted_scale():
    # The first gap is uneven, so "1801" is an outlier of the fit but still the axis start.
    ocr = _label_row(["1801", "1900", "1910", "1920", "1930"], [100, 150, 230, 310, 390])

    calibration = calibrate_label_axis(ocr, infer_axis_roles(ocr, (512, 320)), 512)

    assert calibration.succeeded
    assert calibration.visible_labeled_range == (1801.0, 1930.0)


def test_x_axis_can_be_a_log_scale():
    ocr = _label_row(["1", "10", "100", "1000"])

    calibration = calibrate_label_axis(ocr, infer_axis_roles(ocr, (512, 320)), 512)

    assert calibration.scale == "log"
    assert calibration.value_at(140) == pytest.approx(10**0.5, rel=1e-6)


def test_unevenly_spaced_numeric_categories_keep_their_range_without_a_scale():
    # Equal-width bars labelled with unequal years have no pixel scale, but do have a range.
    ocr = _label_row(["1990", "1991", "2005", "2020", "2021"])

    calibration = calibrate_label_axis(ocr, infer_axis_roles(ocr, (512, 320)), 512)

    assert not calibration.succeeded
    assert calibration.visible_labeled_range == (1990.0, 2021.0)


def test_text_categories_have_no_numeric_range():
    ocr = _label_row(["Apples", "Pears", "Plums"])

    calibration = calibrate_label_axis(ocr, infer_axis_roles(ocr, (512, 320)), 512)

    assert not calibration.succeeded
    assert calibration.visible_labeled_range is None
    assert "not numeric" in calibration.failure_reason


def test_a_legend_row_under_the_axis_labels_is_not_the_label_row():
    years = [str(year) for year in range(2015, 2023)]
    labels = ["300", "200", "100", *years, "Growth Fund", "Bond Index", "Stock Index"]
    boxes = [
        [10, 34, 40, 46],
        [10, 114, 40, 126],
        [10, 194, 40, 206],
        *[[60 + 50 * index, 214, 90 + 50 * index, 226] for index in range(len(years))],
        *[[70 + 130 * index, 280, 170 + 130 * index, 292] for index in range(3)],
    ]
    ocr = normalize_ocr_output(labels, [0.99] * len(labels), boxes)
    roles = infer_axis_roles(ocr, (512, 320))
    by_text = {token.original_text: token.token_id for token in ocr.tokens}
    role = {assignment.token_id: assignment.role for assignment in roles.assignments}
    assert all(role[by_text[year]] == "x_label" for year in years)
    assert role[by_text["Growth Fund"]] == "other"
