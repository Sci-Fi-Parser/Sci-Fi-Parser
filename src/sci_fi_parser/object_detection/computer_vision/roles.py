"""Joint geometric inference of OCR x-label and y-label roles."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np

from ..models import (
    AxisCandidate,
    AxisPairDiagnostic,
    OcrBox,
    OcrOutput,
    ParsedNumber,
    RoleAssignment,
    RoleInferenceResult,
)
from ..normalization import parse_numeric_token
from .calibration import could_be_log

# A y token further than this many tick spacings from the column's scale is not one of its ticks.
_OFF_GRID_SPACINGS = 0.25
# Neighbouring wrapped labels leave room, so a line may run a little wider than the pitch.
_WRAP_SLOT_WIDTHS = 1.3
_NUMERIC_BAND_SHARE = 0.8
_THOUSANDS_COMMA = re.compile(r"[-+(]?[$€£¥]?\d{1,3}(,\d{3})+\)?%?")
_THOUSANDS_DOT = re.compile(r"[$€£¥]?\d{1,3}\.\d{3}")


# A label row with this many more tokens than a row under it is the axis's; the lower
# row's score is scaled by this.
_FULLER_ROW = 3
_UNDER_FULLER_ROW = 0.6


def _bounds(tokens) -> OcrBox:
    return OcrBox(
        left=min(token.box.left for token in tokens),
        top=min(token.box.top for token in tokens),
        right=max(token.box.right for token in tokens),
        bottom=max(token.box.bottom for token in tokens),
    )


def _text_height(token) -> float:
    # Rotated labels have tall boxes; the shorter side is the text-line height either way.
    # Diagonal labels have near-square boxes, so OCR records their line height directly.
    if token.text_height is not None:
        return float(max(token.text_height, 1.0))
    return float(max(min(token.box.width, token.box.height), 1.0))


def _candidate_groups(items, coordinate, tolerance: float, minimum: int) -> list[list]:
    groups: dict[tuple[str, ...], list] = {}
    for seed in items:
        selected = [item for item in items if abs(coordinate(item) - coordinate(seed)) <= tolerance]
        if len(selected) >= minimum:
            groups[tuple(sorted(item.token_id for item in selected))] = selected
    return list(groups.values())


def _residual_pixels(ys: np.ndarray, fitted: np.ndarray) -> float:
    """Mean distance in pixels of labels from the best line through them."""

    slope, intercept = np.polyfit(ys, fitted, 1)
    return float(np.mean(np.abs(fitted - (slope * ys + intercept))) / max(abs(float(slope)), 1e-12))


def _straightest(ys: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """The label values, or their logs if that is the space they lie on a line in."""

    if np.ptp(ys) < 1e-6 or not could_be_log(vals) or (vals <= 0).any():
        return vals
    log_vals = np.log10(vals)
    return log_vals if _residual_pixels(ys, log_vals) < _residual_pixels(ys, vals) else vals


def _without_worst_outlier(group, parsed_by_id: dict[str, ParsedNumber]) -> list | None:
    """Drop the token that fits the column's linear scale worst, as a competing candidate.

    A single stray number, such as the first x label at the bottom-left corner,
    otherwise breaks monotonicity and linearity for an otherwise clean column.
    Returns None unless that token is off the scale fitted to the others by more
    than 1.5 text heights, so clean columns keep all their ticks.
    """

    if len(group) < 4:
        return None
    ys = np.asarray([token.box.center_y for token in group], dtype=float)
    vals = _straightest(ys, np.asarray([parsed_by_id[token.token_id].value for token in group], dtype=float))
    residual_pixels = []
    for index in range(len(group)):
        keep = np.arange(len(group)) != index
        if np.ptp(ys[keep]) < 1e-6:
            residual_pixels.append(0.0)
            continue
        slope, intercept = np.polyfit(ys[keep], vals[keep], 1)
        residual = abs(vals[index] - (slope * ys[index] + intercept))
        residual_pixels.append(residual / abs(slope) if abs(slope) > 1e-12 else 0.0)
    worst = int(np.argmax(residual_pixels))
    if residual_pixels[worst] <= 1.5 * float(np.median([_text_height(token) for token in group])):
        return None
    return [token for index, token in enumerate(group) if index != worst]


def _off_y_grid(y_tokens, token_id: str, parsed_by_id: dict[str, ParsedNumber]) -> bool:
    """Whether a token lies off the scale and tick spacing of the other y tokens.

    The first x label at the bottom-left corner often aligns with the y column but sits
    below its last tick, between grid positions; a real bottom y tick sits on the grid.
    """

    others = [token for token in y_tokens if token.token_id != token_id]
    ys = np.asarray([token.box.center_y for token in others], dtype=float)
    if len(others) < 2 or np.ptp(ys) < 1e-6:
        return False
    vals = np.asarray([parsed_by_id[token.token_id].value for token in others], dtype=float)
    slope, intercept = np.polyfit(ys, vals, 1)
    if abs(slope) < 1e-12:
        return False
    token = next(token for token in y_tokens if token.token_id == token_id)
    residual = abs(parsed_by_id[token_id].value - (slope * token.box.center_y + intercept)) / abs(slope)
    return bool(residual > _OFF_GRID_SPACINGS * float(np.median(np.diff(np.sort(ys)))))


def _is_corner_x_label(y_tokens, token_id: str, parsed_by_id: dict[str, ParsedNumber]) -> bool:
    """Whether a shared bottom-left token is the first x label rather than the last y tick.

    The corner x label sits off the y scale and is centred under the axis line, so its
    right edge sticks out of the column; a jittery real y tick stays right-aligned.
    """

    others = [token for token in y_tokens if token.token_id != token_id]
    token = next(token for token in y_tokens if token.token_id == token_id)
    misalignment = abs(token.box.right - float(np.median([other.box.right for other in others])))
    text_height = float(np.median([_text_height(other) for other in others]))
    return misalignment > 0.25 * text_height and _off_y_grid(y_tokens, token_id, parsed_by_id)


def _grow_y_column(y_tokens, numeric, parsed_by_id: dict[str, ParsedNumber], excluded_ids, tolerance: float):
    """Add aligned numeric tokens that sit on the column's scale, such as a bottom "0" a candidate missed."""

    member_ids = {token.token_id for token in y_tokens}
    right = float(np.median([token.box.right for token in y_tokens]))
    center = float(np.median([token.box.center_x for token in y_tokens]))
    grown = list(y_tokens)
    for token in numeric:
        if token.token_id in member_ids or token.token_id in excluded_ids:
            continue
        if min(abs(token.box.right - right), abs(token.box.center_x - center)) > tolerance:
            continue
        if not _off_y_grid([*y_tokens, token], token.token_id, parsed_by_id):
            grown.append(token)
    return grown


def _grow_x_band(band, tokens, excluded_ids, row_tolerance: float):
    """Add tokens sharing the band's top edge that its candidate left out.

    Labels hang from the axis by their top edge, so long and short labels share it; a
    smaller candidate scored marginally higher when the bar detector missed some bars.
    """

    member_ids = {token.token_id for token in band}
    top = float(np.median([token.box.top for token in band]))
    return [
        *band,
        *[
            token
            for token in tokens
            if token.token_id not in member_ids
            and token.token_id not in excluded_ids
            and abs(token.box.top - top) <= row_tolerance / 2
        ],
    ]


def _trim_x_band(band):
    """Drop axis titles that row grouping took for labels.

    Labels hang from the axis by their top edge, so a line of text whose top is a line
    or more below the others is a title centred under them. Labels of a rotated
    horizontal-bar chart run vertically and may be left-aligned, which staggers this
    edge, so only upright text is checked. In a row of numbers, a lone word anywhere
    ("(Year)", "pH") is the axis title too.
    """

    top = float(np.median([token.box.top for token in band]))
    line_height = float(np.median([_text_height(token) for token in band]))
    trimmed = [
        token
        for token in band
        if token.box.width < token.box.height or abs(token.box.top - top) < line_height
    ]
    ordered = sorted(trimmed, key=lambda token: token.box.center_x)
    numeric = [parse_numeric_token(token.normalized_text) is not None for token in ordered]
    if len(ordered) >= 4 and sum(numeric) == len(ordered) - 1:
        ordered.pop(numeric.index(False))
    return ordered if len(ordered) >= 2 else band


def _wrapped_lines(band, tokens, excluded_ids) -> dict[str, str]:
    """Map each further line of a wrapped band label to the band token it continues.

    Wrapped labels stack centred lines of upright text, each no wider than a label slot,
    with almost no gap, above or below the band's row depending on which line the band
    was built from. Numbers do not wrap, so text under a row of them is a title. In the
    rotated frame of a horizontal-value chart, text beside a label looks stacked but runs
    vertically. An axis title centred under a single label looks
    the same as a wrapped line, so a lone wrapped label must lie away from the band's centre.
    """

    if len(band) < 2:
        return {}
    # "1983-" is the first line of a range, not a number with a tick mark after it.
    numeric = [
        parse_numeric_token(token.normalized_text) is not None and not token.normalized_text.endswith("-")
        for token in band
    ]
    numbers_only = np.mean(numeric) >= _NUMERIC_BAND_SHARE
    slot = float(np.median(np.diff(sorted(token.box.center_x for token in band))))
    head_by_id = {token.token_id: token.token_id for token in band}
    stacks = list(band)
    while stacks:
        member = stacks.pop()
        line_height = _text_height(member)
        for token in tokens:
            if token.token_id in head_by_id or token.token_id in excluded_ids:
                continue
            gap = max(token.box.top - member.box.bottom, member.box.top - token.box.bottom)
            if (
                abs(token.box.center_x - member.box.center_x) <= 0.35 * line_height
                and token.box.height <= token.box.width <= _WRAP_SLOT_WIDTHS * slot
                and (not numbers_only or token.normalized_text.endswith("-"))
                and -0.5 * line_height <= gap <= 0.4 * line_height
            ):
                head_by_id[token.token_id] = head_by_id[member.token_id]
                stacks.append(token)
    continued = {token_id: head for token_id, head in head_by_id.items() if token_id != head}
    if len(set(continued.values())) >= 2:
        return continued
    centres = [token.box.center_x for token in band]
    middle = (min(centres) + max(centres)) / 2
    is_title = any(
        token.token_id in continued and abs(token.box.center_x - middle) <= slot / 2 for token in tokens
    )
    return {} if is_title else continued


def _element_box(element):
    if hasattr(element, "bbox"):
        return element.bbox
    return element.box if hasattr(element, "box") else element


def _axis_multiplier(tokens, all_tokens, values: dict[str, ParsedNumber], width: int) -> float | None:
    bounds = _bounds(tokens)
    token_ids = {token.token_id for token in tokens}
    upper_label_center = float(np.quantile([token.box.center_y for token in tokens], 0.30))
    if max(abs(parsed.value) for parsed in values.values()) > 100:
        return None
    options = []
    for token in all_tokens:
        if token.token_id in token_ids:
            continue
        parsed = parse_numeric_token(token.normalized_text, cautious_corrections=True) or token.parsed_number
        if parsed is None or parsed.value < 100:
            continue
        explicit = "e" in token.normalized_text.lower() or parsed.magnitude_suffix is not None
        horizontally_near = token.box.left <= bounds.right + width * 0.15
        vertically_near_top = token.box.center_y <= upper_label_center
        if explicit and horizontally_near and vertically_near_top:
            options.append(parsed.value)
    return max(options) if options else None


def _score_y_candidate(
    tokens,
    values: dict[str, ParsedNumber],
    width: int,
    height: int,
    element_anchors,
    all_tokens,
) -> AxisCandidate:
    tokens = list(tokens)
    for token in tokens:
        parsed = values[token.token_id]
        explicit_multiplier = "e" in token.normalized_text.lower() or parsed.magnitude_suffix is not None
        others = [other for other in tokens if other.token_id != token.token_id]
        if (
            explicit_multiplier
            and parsed.value >= 100
            and len(others) >= 2
            and token.box.center_y <= min(other.box.center_y for other in others)
            and token.box.left >= max(other.box.right for other in others)
        ):
            tokens = others
            values = {token_id: value for token_id, value in values.items() if token_id != token.token_id}
            break
    multiplier = _axis_multiplier(tokens, all_tokens, values, width)
    if multiplier is not None:
        values = {
            token_id: parsed.model_copy(
                update={
                    "value": parsed.value * multiplier,
                    "parsed_text": f"{parsed.parsed_text} * {multiplier:g}",
                }
            )
            for token_id, parsed in values.items()
        }
    ordered = sorted(tokens, key=lambda token: token.box.center_y)
    ys = np.asarray([token.box.center_y for token in ordered], dtype=float)
    vals = np.asarray([values[token.token_id].value for token in ordered], dtype=float)
    span = float(np.ptp(ys))
    if span < 1e-6:
        slope = 0.0
        residual_px = math.inf
    else:
        slope, intercept = np.polyfit(ys, vals, 1)
        predicted = slope * ys + intercept
        residual_px = float(np.mean(np.abs(vals - predicted)) / max(abs(float(slope)), 1e-12))
    # A log scale's ticks fit a straight line and regular steps only in log space.
    fitted_vals = _straightest(ys, vals)
    if fitted_vals is not vals:
        residual_px = _residual_pixels(ys, fitted_vals)
    adjacent = np.diff(vals)
    monotonicity = float(np.mean(adjacent < 0)) if adjacent.size else 0.0
    median_height = float(np.median([_text_height(token) for token in tokens]))
    align_tolerance = max(6.0, width * 0.018, median_height * 1.5)
    right_alignment = math.exp(-float(np.std([token.box.right for token in tokens])) / align_tolerance)
    center_alignment = math.exp(-float(np.std([token.box.center_x for token in tokens])) / align_tolerance)
    alignment = max(right_alignment, center_alignment)
    span_score = min(1.0, span / max(height * 0.35, 1.0))
    linearity = math.exp(-residual_px / max(median_height, height * 0.015, 1.0))
    unique_score = min(1.0, len(set(vals.tolist())) / 4.0)
    differences = np.abs(np.diff(fitted_vals))
    regularity = 1.0
    if len(differences) > 1 and float(np.mean(differences)) > 0:
        regularity = 1.0 / (1.0 + float(np.std(differences) / np.mean(differences)))

    if element_anchors:
        boundary = max(token.box.right for token in tokens)
        elements_on_right = float(
            np.mean([_element_box(element).center_x > boundary for element in element_anchors])
        )
    else:
        elements_on_right = max(0.0, min(1.0, 1.0 - _bounds(tokens).right / max(width * 0.55, 1.0)))

    components = {
        "alignment": alignment,
        "vertical_span": span_score,
        "monotonicity": monotonicity,
        "linear_fit": linearity,
        "tick_regularity": regularity,
        "elements_on_right": elements_on_right,
        "distinct_values": unique_score,
    }
    if multiplier is not None:
        components["axis_multiplier"] = multiplier
    score = (
        0.17 * alignment
        + 0.18 * span_score
        + 0.20 * monotonicity
        + 0.18 * linearity
        + 0.07 * regularity
        + 0.15 * elements_on_right
        + 0.05 * unique_score
    )
    reasons = []
    if slope >= 0:
        reasons.append("numeric values do not decrease down the image")
        score *= 0.2
    if span < height * 0.12:
        reasons.append("numeric labels have insufficient vertical span")
    if len(set(vals.tolist())) < 2:
        reasons.append("fewer than two distinct numeric values")
        score = 0.0
    return AxisCandidate(
        candidate_id="",
        kind="y_column",
        token_ids=[token.token_id for token in ordered],
        score=max(0.0, min(1.0, score)),
        score_components=components,
        bounds=_bounds(tokens),
        parsed_values=values,
        rejection_reasons=reasons,
    )


def _score_x_candidate(tokens, width: int, height: int, element_anchors) -> AxisCandidate:
    centers = [token.box.center_x for token in tokens]
    horizontal_span = min(1.0, float(np.ptp(centers)) / max(width * 0.45, 1.0)) if len(tokens) > 1 else 0.15
    y_center = float(np.median([token.box.center_y for token in tokens]))
    lower_position = max(0.0, min(1.0, (y_center / max(height, 1) - 0.45) / 0.45))
    if element_anchors:
        bottoms = np.asarray([_element_box(element).bottom for element in element_anchors], dtype=float)
        below_elements = float(np.mean([token.box.center_y >= float(np.median(bottoms)) for token in tokens]))
        element_centers = np.asarray(
            [_element_box(element).center_x for element in element_anchors], dtype=float
        )
        nearest = [float(np.min(np.abs(element_centers - center))) for center in centers]
        anchor_match = math.exp(-float(np.mean(nearest)) / max(width * 0.08, 1.0))
    else:
        below_elements = lower_position
        anchor_match = min(1.0, len(tokens) / 4.0)
    count_score = min(1.0, len(tokens) / 4.0)
    score = (
        0.30 * horizontal_span
        + 0.25 * lower_position
        + 0.25 * below_elements
        + 0.15 * anchor_match
        + 0.05 * count_score
    )
    reasons = []
    if y_center < height * 0.45:
        reasons.append("label band is too high in the image")
    if horizontal_span < 0.15 and len(tokens) > 1:
        reasons.append("label band has insufficient horizontal span")
    return AxisCandidate(
        candidate_id="",
        kind="x_band",
        token_ids=[token.token_id for token in sorted(tokens, key=lambda token: token.box.center_x)],
        score=max(0.0, min(1.0, score)),
        score_components={
            "horizontal_span": horizontal_span,
            "lower_position": lower_position,
            "below_elements": below_elements,
            "element_anchor_match": anchor_match,
            "label_count": count_score,
        },
        bounds=_bounds(tokens),
        rejection_reasons=reasons,
    )


def infer_axis_roles(
    ocr: OcrOutput,
    image_size: tuple[int, int],
    element_anchors: Sequence = (),
) -> RoleInferenceResult:
    """Evaluate numeric columns and label bands together, retaining alternatives."""

    width, height = image_size
    tokens = ocr.tokens
    if not tokens:
        reason = "OCR returned no tokens"
        return RoleInferenceResult(
            confidence=0.0,
            abstention_reason=reason,
            x_abstention_reason=reason,
            y_abstention_reason=reason,
        )

    median_height = float(np.median([max(token.box.height, 1.0) for token in tokens]))
    y_tolerance = max(6.0, width * 0.018, float(np.median([_text_height(token) for token in tokens])) * 1.5)
    numeric = []
    parsed_by_id = {}
    # Commas beside "1.000" show its dot is a misread thousands comma, not a decimal point.
    has_commas = any(_THOUSANDS_COMMA.fullmatch(token.normalized_text) for token in tokens)
    for token in tokens:
        text = token.normalized_text
        if has_commas and _THOUSANDS_DOT.fullmatch(text):
            text = text.replace(".", ",")
        parsed = parse_numeric_token(text, cautious_corrections=True) or token.parsed_number
        if parsed is not None:
            numeric.append(token)
            parsed_by_id[token.token_id] = parsed

    y_groups = _candidate_groups(numeric, lambda token: token.box.right, y_tolerance, 2)
    y_groups += _candidate_groups(numeric, lambda token: token.box.center_x, y_tolerance, 2)
    trimmed_groups = []
    for group in y_groups:
        # A few misreads can line up on their own ("1.000", "2.000" among "1,500", "2,500"),
        # so trimming must not let a minority of the column overrule the rest.
        fewest_kept = len(group) // 2 + 1
        trimmed: list | None = group
        while trimmed is not None and len(trimmed) > fewest_kept:
            trimmed = _without_worst_outlier(trimmed, parsed_by_id)
            if trimmed is not None:
                trimmed_groups.append(trimmed)
    y_groups += trimmed_groups
    unique_y_groups = {tuple(sorted(token.token_id for token in group)): group for group in y_groups}.values()
    y_candidates = [
        _score_y_candidate(
            group,
            {token.token_id: parsed_by_id[token.token_id] for token in group},
            width,
            height,
            element_anchors,
            tokens,
        )
        for group in unique_y_groups
    ]
    y_candidates.sort(key=lambda candidate: candidate.score, reverse=True)
    for index, candidate in enumerate(y_candidates):
        candidate.candidate_id = f"y-{index}"

    row_tolerance = max(5.0, height * 0.018, median_height * 0.75)
    x_groups = _candidate_groups(tokens, lambda token: token.box.center_y, row_tolerance, 1)
    # Labels hang from the axis by their top edge; rotated or right-aligned labels of different
    # lengths line up there but not at their centres. Top edges align tightly, so a tighter
    # tolerance keeps out a neighbouring axis's end tick.
    x_groups += _candidate_groups(tokens, lambda token: token.box.top, row_tolerance / 2, 1)
    x_groups = list({tuple(sorted(token.token_id for token in group)): group for group in x_groups}.values())
    x_candidates = [_score_x_candidate(group, width, height, element_anchors) for group in x_groups]
    x_candidates.sort(key=lambda candidate: candidate.score, reverse=True)
    for index, candidate in enumerate(x_candidates):
        candidate.candidate_id = f"x-{index}"

    # A legend or a note under the axis is a row of text too, and lower in the image than
    # the labels; but the labels' own row then lies above it, and holds clearly more tokens.
    rows = [(candidate.bounds.center_y, len(candidate.token_ids)) for candidate in x_candidates]
    under_fuller_row = {
        candidate.candidate_id
        for candidate in x_candidates
        if any(
            height * 0.45 <= row < candidate.bounds.top and count >= len(candidate.token_ids) + _FULLER_ROW
            for row, count in rows
        )
    }
    token_by_id = {token.token_id: token for token in tokens}
    scored_pairs = []
    pair_diagnostics = []
    for y_candidate in y_candidates:
        y_ids = set(y_candidate.token_ids)
        for x_candidate in x_candidates:
            pair_y = y_candidate
            shared_ids = y_ids.intersection(x_candidate.token_ids)
            effective_x_ids = [token_id for token_id in x_candidate.token_ids if token_id not in y_ids]
            rejection_reason = None
            if len(shared_ids) > 1:
                rejection_reason = "x/y candidates share more than one token"
            elif shared_ids:
                shared_id = next(iter(shared_ids))
                y_group = [token_by_id[token_id] for token_id in y_candidate.token_ids]
                bottommost_y = max(
                    y_candidate.token_ids,
                    key=lambda token_id: token_by_id[token_id].box.center_y,
                )
                if shared_id != bottommost_y:
                    rejection_reason = "shared token is not the bottommost y tick"
                elif _is_corner_x_label(y_group, shared_id, parsed_by_id):
                    pair_y = _score_y_candidate(
                        [token for token in y_group if token.token_id != shared_id],
                        {
                            token.token_id: parsed_by_id[token.token_id]
                            for token in y_group
                            if token.token_id != shared_id
                        },
                        width,
                        height,
                        element_anchors,
                        tokens,
                    )
                    pair_y.candidate_id = y_candidate.candidate_id
                    effective_x_ids = list(x_candidate.token_ids)
                elif not effective_x_ids:
                    rejection_reason = "shared y endpoint leaves no x-only evidence"
                elif not any(
                    token_by_id[token_id].box.center_x > y_candidate.bounds.right
                    for token_id in effective_x_ids
                ):
                    rejection_reason = "x-only evidence does not extend right of the y-label column"
            if rejection_reason is not None:
                pair_diagnostics.append(
                    AxisPairDiagnostic(
                        y_candidate_id=y_candidate.candidate_id,
                        x_candidate_id=x_candidate.candidate_id,
                        accepted=False,
                        shared_token_ids=sorted(shared_ids),
                        effective_x_token_ids=effective_x_ids,
                        rejection_reason=rejection_reason,
                    )
                )
                continue

            effective_x = _score_x_candidate(
                [token_by_id[token_id] for token_id in effective_x_ids],
                width,
                height,
                element_anchors,
            )
            effective_x.candidate_id = x_candidate.candidate_id
            if x_candidate.candidate_id in under_fuller_row:
                effective_x.score *= _UNDER_FULLER_ROW
                effective_x.rejection_reasons.append("a fuller label row lies above it")
            vertical_order = 1.0 if effective_x.bounds.top >= pair_y.bounds.top else 0.5
            side_order = 1.0 if pair_y.bounds.right <= effective_x.bounds.right else 0.6
            pair_score = (
                0.55 * pair_y.score + 0.35 * effective_x.score + 0.05 * vertical_order + 0.05 * side_order
            )
            pair_diagnostics.append(
                AxisPairDiagnostic(
                    y_candidate_id=y_candidate.candidate_id,
                    x_candidate_id=x_candidate.candidate_id,
                    accepted=True,
                    shared_token_ids=sorted(shared_ids),
                    effective_x_token_ids=effective_x.token_ids,
                    pair_score=pair_score,
                )
            )
            scored_pairs.append((pair_score, pair_y, effective_x))

    scored_pairs.sort(key=lambda pair: pair[0], reverse=True)
    best_pair = scored_pairs[0] if scored_pairs else None
    winner_runner_up_margin = (
        best_pair[0] - scored_pairs[1][0] if best_pair is not None and len(scored_pairs) > 1 else None
    )

    selected_y = best_pair[1] if best_pair and best_pair[1].score >= 0.52 else None
    selected_x = best_pair[2] if best_pair and selected_y is not None and best_pair[2].score >= 0.35 else None
    if selected_y is None and y_candidates and y_candidates[0].score >= 0.52:
        selected_y = y_candidates[0]
    if selected_y is not None:
        y_tokens = [token_by_id[token_id] for token_id in selected_y.token_ids]
        excluded_ids = set(selected_x.token_ids if selected_x else [])
        grown = _grow_y_column(y_tokens, numeric, parsed_by_id, excluded_ids, y_tolerance)
        if len(grown) > len(y_tokens):
            candidate_id = selected_y.candidate_id
            selected_y = _score_y_candidate(
                grown,
                {token.token_id: parsed_by_id[token.token_id] for token in grown},
                width,
                height,
                element_anchors,
                tokens,
            )
            selected_y.candidate_id = candidate_id
        y_candidates = [
            selected_y if candidate.candidate_id == selected_y.candidate_id else candidate
            for candidate in y_candidates
        ]
    if selected_x is not None:
        band = [token_by_id[token_id] for token_id in selected_x.token_ids]
        excluded_ids = set(selected_y.token_ids if selected_y else [])
        # A band built from the second line of wrapped labels misses the one-line labels,
        # which share the wrapped labels' first line.
        stacks = {member.token_id: [member] for member in band}
        for token_id, head in _wrapped_lines(band, tokens, excluded_ids).items():
            stacks[head].append(token_by_id[token_id])
        first_lines = [min(stack, key=lambda token: token.box.top) for stack in stacks.values()]
        grown = _trim_x_band(_grow_x_band(first_lines, tokens, excluded_ids, row_tolerance))
        if {token.token_id for token in grown} != set(selected_x.token_ids):
            candidate_id = selected_x.candidate_id
            selected_x = _score_x_candidate(grown, width, height, element_anchors)
            selected_x.candidate_id = candidate_id
        x_candidates = [
            selected_x if candidate.candidate_id == selected_x.candidate_id else candidate
            for candidate in x_candidates
        ]

    selected_y_ids = set(selected_y.token_ids if selected_y else [])
    selected_x_ids = set(selected_x.token_ids if selected_x else [])
    continued_label = (
        _wrapped_lines([token_by_id[token_id] for token_id in selected_x.token_ids], tokens, selected_y_ids)
        if selected_x is not None
        else {}
    )
    assignments = []
    for token in tokens:
        if token.token_id in selected_y_ids:
            assert selected_y is not None
            assignments.append(
                RoleAssignment(
                    token_id=token.token_id,
                    role="y_tick",
                    confidence=selected_y.score,
                    reason=f"member of selected {selected_y.candidate_id}",
                )
            )
        elif token.token_id in selected_x_ids:
            assert selected_x is not None
            assignments.append(
                RoleAssignment(
                    token_id=token.token_id,
                    role="x_label",
                    confidence=selected_x.score,
                    reason=f"member of selected {selected_x.candidate_id}",
                )
            )
        elif token.token_id in continued_label:
            assert selected_x is not None
            assignments.append(
                RoleAssignment(
                    token_id=token.token_id,
                    role="x_label",
                    confidence=selected_x.score,
                    reason=f"wrapped line of x label {continued_label[token.token_id]}",
                )
            )
        else:
            assignments.append(
                RoleAssignment(token_id=token.token_id, role="other", confidence=0.5, reason="not selected")
            )

    confidence = 0.65 * selected_y.score if selected_y else 0.0
    if selected_x is not None:
        confidence += 0.35 * selected_x.score
    y_abstention = (
        None if selected_y is not None else "no numeric column passed the y-axis evidence threshold"
    )
    if selected_x is not None:
        x_abstention = None
    elif not scored_pairs:
        x_abstention = "no x/y pair passed endpoint ownership checks"
    else:
        x_abstention = "no x-label band passed the x-only evidence threshold"
    abstention = "; ".join(reason for reason in (y_abstention, x_abstention) if reason) or None
    return RoleInferenceResult(
        y_candidates=y_candidates,
        x_candidates=x_candidates,
        selected_y_candidate_id=selected_y.candidate_id if selected_y else None,
        selected_x_candidate_id=selected_x.candidate_id if selected_x else None,
        assignments=assignments,
        pair_diagnostics=pair_diagnostics,
        thresholds={
            "y_group_alignment_pixels": y_tolerance,
            "x_group_alignment_pixels": row_tolerance,
            "selected_y_score_min": 0.52,
            "selected_x_score_min": 0.35,
        },
        confidence=max(0.0, min(1.0, confidence)),
        abstention_reason=abstention,
        x_abstention_reason=x_abstention,
        y_abstention_reason=y_abstention,
        winner_runner_up_margin=winner_runner_up_margin,
    )
