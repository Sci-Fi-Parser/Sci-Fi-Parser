"""Constrained VLM repair harness: a VLM may only ADD to the OCR/CV reading.

Full-VLM chart routing underperforms the OCR/CV pipeline, so this experiment
keeps the pipeline in charge: the CV reading is handed to a VLM as immutable
ground, and the model may only propose *additions* -- whole series the reading
missed, or points missing from an existing series. Whatever the model replies
is merged under rules that make corruption impossible: every CV point and
series is deep-copied unchanged, a reply series whose name collides with an
existing series becomes point-additions to that series (never a duplicate), and
a proposed point survives only when (i) no existing point in that series is
closer than ``X_DUPLICATE_FRACTION`` of the x-range, (ii) on a known categorical
axis its x names a known category label (exact, or near-fuzzy at the
``axes.label_matches`` tolerance), (iii) its numeric x is inside the chart's x
range and its y inside the calibrated visible value range (each applied only
when that range is known), and (iv) its y is consistent with the signs and
magnitudes the CV measured in that series (the off-by-``MAGNITUDE_FOLD`` guard).
Kept/dropped proposal counts are recorded per chart and per guard.

The repairer interface is deliberately injectable: :class:`VlmRepairer` talks
to any OpenAI-compatible endpoint through the repo's ``vlm`` client (nothing
under ``sci_fi_parser.vlm`` is modified), while :class:`ScriptedRepairer` and
:class:`OracleRepairer` are deterministic fakes used by the tests and for
MOCK-VALIDATED end-to-end runs; results from the oracle are an upper bound for
the merge rules, never a MEASURED claim about a real VLM.

Scoring targets the Benetech dev line charts that fail the series gate in a
``bench-axes`` run (``series_needs_llm`` true or ``series_exact_x`` false) and
compares ``series_recall`` / ``series_exact_x`` / ``series_ok_5`` before vs
after repair. Both sides are scored by the same value-space metric
(:func:`value_metrics`), which mirrors ``axes._series_scores`` but reads each
predicted y in axis units instead of re-reading it ``TRUTH_LINE_OFFSET_PX``
higher in pixel space, because VLM-added points have no pixel position. The
pixel-corrected baseline numbers from the ``bench-axes`` records are carried
along for context and agreement checking, not as the comparison baseline.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import shutil
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from sci_fi_parser.object_detection.models import OcrCvStageResult
from sci_fi_parser.vlm.vlm import ChatCompletionsVLM
from sci_fi_parser.vlm.vlm_config import VLMProfile
from sci_fi_parser.vlm.vlm_schema import ChartData, Point, Series

# A proposed point is a duplicate -- dropped -- when an existing point of the same
# series has an x closer than this fraction of the chart's x-range. For a category
# axis two points are duplicates only when their normalized labels are equal.
X_DUPLICATE_FRACTION = 0.01
# In-range checks are inclusive with this much margin on each side (a share of the
# range's span), so a real value just past an end tick is not dropped by rounding.
RANGE_MARGIN_FRACTION = 0.01
# On a known categorical axis a proposed x must equal an existing category label
# (normalized); a label is accepted as near-fuzzy when it is within one edit per six
# characters of a known one, the tolerance ``axes.label_matches`` applies to misreads.
LABEL_FUZZY_EDITS_PER_CHAR = 6
# A proposed y whose magnitude is this many times the measured series' own extent is an
# off-by-magnitude error (e.g. the 200K/2,000,000 slip), not a plausible addition.
MAGNITUDE_FOLD = 10.0

# Subset of the per-chart bench-axes record carried into the repair results, for
# comparing the value-space baseline against the official pixel-corrected one.
_BASELINE_RECORD_KEYS = (
    "series_truth",
    "series_pred",
    "series_matched",
    "series_exact_x",
    "series_ok_5",
    "series_needs_llm",
    "both_clean",
    "plot_iou",
)

ADDITIONS_PROMPT = (
    "You repair an existing chart reading made by OCR and computer vision.\n"
    "The existing reading is IMMUTABLE GROUND TRUTH for this task:\n"
    "- Never change, move, correct, rename or drop an existing series or point.\n"
    "- You can ONLY ADD: whole series that are missing from the reading, or single\n"
    "  points that are missing from an existing series.\n"
    "- Give every added series the legend name it has on the chart.\n"
    "- An added series whose name already exists in the reading only adds its points\n"
    "  to that series; it never creates a second series under any variant of the name.\n"
    "- A point identical or nearly identical in x to an existing point of the same\n"
    "  series is discarded, so do not re-emit existing points.\n"
    "- On a category axis, use only category labels that are actually printed on the\n"
    "  axis; a category the chart does not print is discarded.\n"
    "- Read every y from the value-axis scale in the units of the existing points of\n"
    "  its series (same sign, same order of magnitude); a value that has plainly\n"
    "  slipped a decimal or a K/M suffix, or that lies outside the axis ranges, is\n"
    "  discarded.\n"
    "- Read x labels exactly as printed on the axis, and every y from the value-axis\n"
    "  scale (plain numbers: '200K' = 200000). Do not invent points that are not on\n"
    "  the chart.\n"
    'Return only the ADDITIONS as JSON: {"chart_type", "log_scale", "series":\n'
    '[{"name", "points": [{"x", "y"}]}]}. No renames, no edits, no repeated\n'
    "existing points, no commentary."
)


def empty_line_chart() -> ChartData:
    """The reading of a line chart whose series nothing measured: nothing to protect."""

    return ChartData.model_validate({"chart_type": "line", "log_scale": False, "series": []})


def _name_key(name: str) -> str:
    """A series-name key: case, accents, spacing and punctuation do not matter."""

    return "".join(
        character for character in unicodedata.normalize("NFKD", name) if character.isalnum()
    ).casefold()


def _point_key(x: str | float) -> str:
    """An x key for label matching, like ``axes._series_key`` but for both kinds of x."""

    if isinstance(x, str):
        return "".join(
            character for character in unicodedata.normalize("NFKD", x) if character.isalnum()
        ).casefold()
    return f"{float(x):.10g}"


def _as_number(x: str | float) -> float | None:
    """A numeric x: a number as is, or a string that parses as one; else None."""

    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(str(x).strip())
    except ValueError:
        return None


def _span(values: Sequence[float]) -> float:
    return (max(values) - min(values)) if len(values) >= 2 else 0.0


def _within(value: float, bounds: tuple[float, float] | None, margin_fraction: float) -> bool:
    """Inclusive in-range check with a per-side margin, skipped when the range is unknown."""

    if bounds is None:
        return True
    low, high = bounds
    margin = margin_fraction * (high - low)
    return low - margin <= value <= high + margin


@dataclass(slots=True)
class ChartContext:
    """What the CV stage knows about a chart's axes, for gating and for the prompt.

    Attributes:
        x_range: The x-axis's numeric labelled range, when its labels are numbers.
        y_range: The value axis's calibrated visible (labelled) range.
        y_scale: ``"linear"`` or ``"log"`` of the value axis, when calibrated.
        x_labels: The chart's x-axis category labels, in reading order.
        y_ticks: The value-axis tick labels, top to bottom.
        evidence: Extra prompt evidence (chart type, labels without a traced point,
            image size); anything here is already public CV knowledge.
    """

    x_range: tuple[float, float] | None = None
    y_range: tuple[float, float] | None = None
    y_scale: str | None = None
    x_labels: list[str] = field(default_factory=list)
    y_ticks: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def prompt_summary(self) -> dict[str, Any]:
        """The context as it goes into a repair prompt."""

        return {
            "x_range": list(self.x_range) if self.x_range else None,
            "x_labels": self.x_labels,
            "y_axis": {
                "scale": self.y_scale,
                "range": list(self.y_range) if self.y_range else None,
                "tick_labels": self.y_ticks,
            },
            **self.evidence,
        }


def _role_texts(stage: OcrCvStageResult, role: str) -> list[str]:
    """Printed text of the tokens with a role, top to bottom, left to right in a row."""

    roles = {assignment.token_id: assignment.role for assignment in stage.roles.assignments}
    ordered = sorted(
        (token for token in stage.ocr.tokens if roles[token.token_id] == role),
        key=lambda token: (token.box.center_y, token.box.left),
    )
    return [token.original_text for token in ordered]


def chart_context_from_stage(stage: OcrCvStageResult) -> ChartContext:
    """The chart context built from a CV stage result.

    ``calibration`` is the value axis whatever the orientation, so ``y_range`` gates
    the y of a ``ChartData`` point and the labelled axis calibration supplies the
    x range when the categories are numbers.
    """

    calibration = stage.calibration
    label_calibration = stage.label_calibration
    context = ChartContext(
        x_range=label_calibration.visible_labeled_range if label_calibration.succeeded else None,
        y_range=calibration.visible_labeled_range if calibration.succeeded else None,
        y_scale=calibration.scale if calibration.succeeded else None,
        x_labels=_role_texts(stage, "x_label"),
        y_ticks=list(reversed(_role_texts(stage, "y_tick"))),
        evidence={
            "chart_type": stage.chart_type,
            "image_size": [stage.image_width, stage.image_height],
        },
    )
    view = _series_view(stage)
    if view is not None:
        context.evidence["labels_without_point"] = view.get("missing") or []
        context.evidence["needs_review"] = (
            stage.line_series is not None
            and stage.line_series.risk is not None
            and stage.line_series.risk.needs_llm
        )
    if stage.series:
        context.evidence["other_lines"] = [
            {"name": one.name, "points": [[point.x, point.value] for point in one.points]}
            for one in stage.series
        ]
    return context


def _series_view(stage: OcrCvStageResult) -> dict | None:
    """``risk.series_view`` when the single-series reading is there, else None."""

    if stage.line_series is None or stage.series_trace is None or stage.plot_region is None:
        return None
    try:
        from sci_fi_parser.object_detection.computer_vision.risk import series_view  # noqa: PLC0415

        return series_view(stage)
    except (AssertionError, TypeError):
        return None


@dataclass(slots=True)
class MergeStats:
    """What became of the repairer's proposal, for diagnostics and the report."""

    series_proposed: int = 0
    # A reply series whose name collided with an existing one; its points gate into it.
    series_merged_into_existing: int = 0
    series_added_new: int = 0
    points_proposed: int = 0
    points_kept: int = 0
    points_dropped_duplicate: int = 0
    points_dropped_x_range: int = 0
    points_dropped_y_range: int = 0
    # A categorical x that matches no label of its known axis (and no measured point).
    points_dropped_label: int = 0
    # A y inconsistent with the series' measured signs and magnitudes.
    points_dropped_implausible: int = 0
    # A y that is not a finite number (NaN, infinity) can never calibrate against an axis.
    points_dropped_invalid: int = 0

    def dropped(self) -> int:
        return (
            self.points_dropped_duplicate
            + self.points_dropped_x_range
            + self.points_dropped_y_range
            + self.points_dropped_label
            + self.points_dropped_implausible
            + self.points_dropped_invalid
        )


@dataclass(slots=True)
class MergeResult:
    """A merged reading and the proposal's fate.

    Attributes:
        merged: The CV reading deep-copied, plus the additions that survived the rules.
        kept_additions: Only the surviving additions, as they were merged.
        stats: Kept/dropped counts for diagnostics.
    """

    merged: ChartData
    kept_additions: ChartData
    stats: MergeStats


def _is_duplicate(
    x_new: str | float, existing_xs: Sequence[str | float], x_range: tuple[float, float] | None
) -> bool:
    """Whether a proposed x is too close to an existing point of the same series.

    Numbers compare by distance: closer than ``X_DUPLICATE_FRACTION`` of the x-range
    (or of the span of the existing numeric x, when no axis range is known) counts
    as the same point. Labels -- any x a number cannot be read from -- compare by
    their normalized text: same label, same point.
    """

    new_number = _as_number(x_new)
    if new_number is None:
        return _point_key(x_new) in {_point_key(x) for x in existing_xs if _as_number(x) is None}
    numbers = [number for x in existing_xs if (number := _as_number(x)) is not None]
    span = (x_range[1] - x_range[0]) if x_range is not None else _span(numbers)
    return any(abs(new_number - number) < X_DUPLICATE_FRACTION * span for number in numbers)


def _edit_distance(first: str, second: str) -> int:
    previous = list(range(len(second) + 1))
    for row, left in enumerate(first, 1):
        current = [row]
        for column, right in enumerate(second, 1):
            current.append(min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (left != right)))
        previous = current
    return previous[-1]


def known_label_keys(cv_chart_data: ChartData, context: ChartContext) -> set[str] | None:
    """The category labels a proposed x must match on a *known categorical* axis.

    The axis is known and categorical when it has no numeric range but printed
    labels (``context.x_labels``) and/or measured points: a category the chart
    never printed, and CV never measured, is not one the merge may invent. A
    numeric axis (``x_range`` known) has value entries, not categories, so its
    entries are only bounded by the range: None there.
    """

    if context.x_range is not None:
        return None
    keys = {_point_key(label) for label in context.x_labels}
    for series in cv_chart_data.series:
        for point in series.points:
            keys.add(_point_key(point.x))
    return keys or None


def label_allowed(x: str | float, known: set[str]) -> bool:
    """Whether a proposed x names a known category, exactly or near-fuzzily.

    Near-fuzzy follows ``axes.label_matches``'s tolerant criterion: about one
    edit in six characters of a known label is a misread, not a new category.
    Short labels (fewer than six characters) must match exactly.
    """

    key = _point_key(x)
    if key in known:
        return True
    return any(
        _edit_distance(key, known_key) <= len(known_key) // LABEL_FUZZY_EDITS_PER_CHAR
        for known_key in known
        if abs(len(key) - len(known_key)) <= len(known_key) // LABEL_FUZZY_EDITS_PER_CHAR
    )


def plausible(y: float, measured: Sequence[float]) -> bool:
    """Whether a proposed y fits the signs and magnitudes the CV measured in that series.

    Guards against off-by-magnitude replies (the 200K / 2,000,000 slip) once the series
    has measured values to compare with: a strictly positive series does not gain a
    negative point (nor a strictly negative one a positive), and the proposal must stay
    within ``MAGNITUDE_FOLD`` of the measured nonzero magnitudes on both sides. A series
    the CV stage never measured (empty, or a genuinely new series), or one that measured
    only zeros, has no signs or magnitudes to compare with, so anything inside the
    visible range is accepted.
    """

    if not measured:
        return True
    positive = any(value > 0 for value in measured)
    negative = any(value < 0 for value in measured)
    if positive and not negative and y < 0:
        return False
    if negative and not positive and y > 0:
        return False
    magnitudes = [abs(value) for value in measured if value != 0]
    if not magnitudes:
        return True
    low, high = min(magnitudes), max(magnitudes)
    # A zero (an exactly measured baseline or a flat segment) fits any scale.
    return y == 0.0 or low / MAGNITUDE_FOLD <= abs(y) <= high * MAGNITUDE_FOLD


def merge_repair(cv_chart_data: ChartData, additions: ChartData, context: ChartContext) -> MergeResult:
    """Merge a repairer's proposal into the CV reading under the parts-only contract.

    Every CV series and point is deep-copied unchanged into the result. A proposed
    series whose normalized name matches an existing series contributes its points
    to that series only; one whose name is new becomes a new series. A proposed
    point is kept only when (i) no existing point of that series is closer than
    ``X_DUPLICATE_FRACTION`` of the x-range (labels: not already present), (ii) on
    a known categorical axis its x names a known category label, exactly or
    near-fuzzily, (iii) its x is inside the chart's numeric x range, when that
    range is known, and its y inside the calibrated visible value range, when
    that is known, and (iv) its y is consistent with the signs and magnitudes
    the CV measured in that series (:func:`plausible`); everything else is
    dropped with a counted reason. The merged chart's type and log flag stay
    the CV reading's.
    """

    # Plain dict copies of the CV reading; the merged ChartData is re-validated at
    # the end, so nothing that survives here can corrupt a CV point.
    merged_series: list[dict[str, Any]] = [
        {"name": series.name, "points": [{"x": point.x, "y": point.y} for point in series.points]}
        for series in cv_chart_data.series
    ]
    keys = [_name_key(series["name"]) for series in merged_series]
    # The category labels proposed x must name, on a known categorical axis.
    known = known_label_keys(cv_chart_data, context)
    # The CV's measured y per merged-series index, for the plausibility guard; a new
    # series starts with nothing measured, so its guard stays off by construction.
    measured_by_target: dict[int, list[float]] = {}
    # The kept additions per merged series, keyed by the series's final name.
    kept_by_name: dict[str, dict[str, Any]] = {}
    kept_series: list[dict[str, Any]] = []
    # Series indices this merge created, so one whose every point was dropped
    # leaves no empty phantom series behind.
    created: set[int] = set()
    stats = MergeStats()

    for added in additions.series:
        stats.series_proposed += 1
        target = next((index for index, key in enumerate(keys) if key == _name_key(added.name)), None)
        if target is None:
            # A genuinely new series; even an empty-named one keeps its own identity.
            merged_series.append({"name": added.name, "points": []})
            keys.append(_name_key(added.name))
            target = len(merged_series) - 1
            created.add(target)
            stats.series_added_new += 1
        else:
            # Name collision: a point addition to the existing series, never a duplicate.
            stats.series_merged_into_existing += 1
        if target not in measured_by_target:
            measured_by_target[target] = [entry["y"] for entry in merged_series[target]["points"]]
        measured = measured_by_target[target]
        target_name = merged_series[target]["name"]
        kept = kept_by_name.get(target_name)
        if kept is None:
            kept = {"name": target_name, "points": []}
            kept_by_name[target_name] = kept
            kept_series.append(kept)
        points = merged_series[target]["points"]
        for point in added.points:
            stats.points_proposed += 1
            x_number = _as_number(point.x)
            if point.y is None or not math.isfinite(point.y):
                stats.points_dropped_invalid += 1
                continue
            if _is_duplicate(point.x, [point_entry["x"] for point_entry in points], context.x_range):
                stats.points_dropped_duplicate += 1
                continue
            if known is not None and not label_allowed(point.x, known):
                stats.points_dropped_label += 1
                continue
            if x_number is not None and not _within(x_number, context.x_range, RANGE_MARGIN_FRACTION):
                stats.points_dropped_x_range += 1
                continue
            if not _within(float(point.y), context.y_range, RANGE_MARGIN_FRACTION):
                stats.points_dropped_y_range += 1
                continue
            if not plausible(float(point.y), measured):
                stats.points_dropped_implausible += 1
                continue
            points.append({"x": point.x, "y": point.y})
            kept["points"].append({"x": point.x, "y": point.y})
            stats.points_kept += 1

    merged_series = [
        series
        for index, series in enumerate(merged_series)
        if not (index in created and not series["points"])
    ]
    merged = ChartData.model_validate(
        {
            "chart_type": cv_chart_data.chart_type,
            "log_scale": cv_chart_data.log_scale,
            "series": merged_series,
        }
    )
    kept_additions = ChartData.model_validate(
        {
            "chart_type": cv_chart_data.chart_type,
            "log_scale": cv_chart_data.log_scale,
            "series": [series for series in kept_series if series["points"]],
        }
    )
    return MergeResult(merged=merged, kept_additions=kept_additions, stats=stats)


class Repairer(Protocol):
    """Proposes additions to one chart's CV reading, as a ``ChartData`` of additions."""

    def repair(self, image_path: Path, cv_chart_data: ChartData, context: ChartContext) -> ChartData: ...


def repair_prompt_payload(cv_chart_data: ChartData, context: ChartContext) -> dict[str, Any]:
    """The structured half of the repair prompt: the frozen reading plus the CV evidence."""

    return {
        "existing_reading": {
            "chart_type": cv_chart_data.chart_type,
            "log_scale": cv_chart_data.log_scale,
            "series": [
                {"name": series.name, "points": [[point.x, point.y] for point in series.points]}
                for series in cv_chart_data.series
            ],
        },
        "cv_evidence": context.prompt_summary(),
        "task": "Add only what is missing from existing_reading: new series and/or "
        "missing points, as JSON matching the schema. The existing reading cannot be "
        "changed, and duplicates or out-of-range points are discarded by the caller.",
    }


class VlmRepairer:
    """A repairer backed by the repo's ``ChatCompletionsVLM`` client.

    The additions contract (``ADDITIONS_PROMPT``) replaces the profile's plain
    extraction prompt; the CV reading, the chart evidence and the constraint
    reminder travel as the prompt suffix. Whatever the model returns is validated
    as ``ChartData`` by the same client ``bench-pipeline`` uses and then merged by
    :func:`merge_repair`, so a misbehaving reply can only lose points, never edit
    the CV reading. The client can be injected for tests.
    """

    def __init__(
        self,
        profile: VLMProfile,
        *,
        model_override: str | None = None,
        client: ChatCompletionsVLM | None = None,
        prompt: str = ADDITIONS_PROMPT,
    ):
        self._model = model_override or profile.model
        self._profile = dataclasses.replace(profile, prompt=prompt)
        self._client = client or ChatCompletionsVLM(self._profile, model_override)

    @property
    def model(self) -> str:
        return self._model

    def repair(self, image_path: Path, cv_chart_data: ChartData, context: ChartContext) -> ChartData:
        suffix = json.dumps(
            repair_prompt_payload(cv_chart_data, context),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        parsed, _raw = self._client.extract(image_path, prompt_suffix=suffix)
        return ChartData.model_validate(parsed)


class ScriptedRepairer:
    """A deterministic repairer for tests: one scripted proposal per chart stem.

    Args:
        proposals: Chart stem to the proposed additions, as a ``ChartData``, a
            plain ``ChartData``-shaped mapping, or None for "nothing to add".
            A missing stem is a KeyError, so a scripted run cannot quietly pass.
    """

    def __init__(self, proposals: Mapping[str, ChartData | Mapping[str, Any] | None]):
        self._proposals = {
            stem: (ChartData.model_validate(proposal) if proposal is not None else empty_line_chart())
            for stem, proposal in proposals.items()
        }

    def repair(self, image_path: Path, cv_chart_data: ChartData, context: ChartContext) -> ChartData:
        return self._proposals[image_path.stem]


def oracle_additions(
    cv_chart_data: ChartData,
    truth: Sequence[Mapping[str, Any]],
    *,
    value_noise: float = 0.0,
    rng: random.Random | None = None,
) -> ChartData:
    """What a perfect repairer would propose: the annotated points the reading missed.

    Only truth points whose x key does not exist in the CV reading are proposed,
    as one series named like the CV reading's (or the first existing series), so a
    single-series repair merges exactly where it should. ``value_noise`` perturbs
    each proposed y by that relative share for mock robustness runs. This helper
    reads the *annotation*, so anything scored through it is MOCK-VALIDATED only.
    """

    existing = {_point_key(point.x) for series in cv_chart_data.series for point in series.points}
    rng = rng or random.Random(0)
    points: list[Point] = []
    for entry in truth:
        if _point_key(entry["x"]) in existing:
            continue
        value = float(entry["y"])
        if value_noise:
            value *= 1.0 + rng.uniform(-value_noise, value_noise)
        points.append(Point.model_validate({"x": entry["x"], "y": value}))
    name = cv_chart_data.series[0].name if cv_chart_data.series else "repaired"
    series = [Series.model_validate({"name": name, "points": points})] if points else []
    return ChartData.model_validate(
        {"chart_type": cv_chart_data.chart_type, "log_scale": cv_chart_data.log_scale, "series": series}
    )


class OracleRepairer:
    """A scripted repairer that behaves perfectly and marginally recklessly.

    For each chart it proposes exactly the annotated points the CV reading missed,
    optionally with relative noise on the values. Scores produced with it are an
    upper bound on what the merge rules can rescue, labelled MOCK, never a
    measurement of a real VLM.
    """

    def __init__(
        self,
        truth_by_stem: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        value_noise: float = 0.0,
        seed: int = 0,
    ):
        self._truth = dict(truth_by_stem)
        self._value_noise = value_noise
        self._rng = random.Random(seed)

    def repair(self, image_path: Path, cv_chart_data: ChartData, context: ChartContext) -> ChartData:
        return oracle_additions(
            cv_chart_data, self._truth[image_path.stem], value_noise=self._value_noise, rng=self._rng
        )


def value_metrics(chart_data: ChartData | None, truth: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score a reading against the annotated data series, matched by x label.

    Mirrors ``axes._series_scores`` but entirely in axis values: no pixel re-read,
    because an added point has no pixel position. ``series_errors`` are shares of
    the truth's value range, so ``series_ok_5`` is the same 5% criterion; a truth
    with no value span cannot be scored at 5%, by the same rule ``axes`` applies.
    Multiple series (a reading or additions that grew one) flatten into one map by
    x key, matching how the gate's summary pools a chart's points.
    """

    if not truth:
        return {}
    truth_by_key: dict[str, float] = {}
    for entry in truth:
        truth_by_key[_point_key(entry["x"])] = float(entry["y"])
    pred: dict[str, float] = {}
    if chart_data is not None:
        for series in chart_data.series:
            for point in series.points:
                pred[_point_key(point.x)] = float(point.y)
    matched = [key for key in truth_by_key if key in pred]
    span = _span(list(truth_by_key.values()))
    errors = [abs(pred[key] - truth_by_key[key]) / span for key in matched] if span else []
    exact_x = len(matched) == len(truth) == len(pred)
    return {
        "series_truth": len(truth),
        "series_pred": len(pred),
        "series_matched": len(matched),
        "series_recall": len(matched) / len(truth),
        "series_exact_x": exact_x,
        "series_ok_5": exact_x and bool(errors) and max(errors) <= 0.05,
        "series_max_error": max(errors) if errors else None,
    }


def summarize_value_metrics(metrics: Sequence[Mapping[str, Any]]) -> dict[str, float | int | None]:
    """Pool per-chart value metrics the way ``axes._series_summary`` pools them."""

    charts = [metric for metric in metrics if "series_truth" in metric]
    matched = sum(metric["series_matched"] for metric in charts)
    truth = sum(metric["series_truth"] for metric in charts)
    pred = sum(metric["series_pred"] for metric in charts)
    return {
        "charts": len(metrics),
        "series_charts": len(charts),
        "series_recall": matched / truth if truth else None,
        "series_precision": matched / pred if pred else None,
        "series_exact_x": (
            sum(bool(metric.get("series_exact_x")) for metric in charts) / len(charts) if charts else None
        ),
        "series_ok_5": (
            sum(bool(metric.get("series_ok_5")) for metric in charts) / len(charts) if charts else None
        ),
        "points_matched": matched,
        "points_pred": pred,
    }


@dataclass(slots=True)
class RepairEvaluation:
    """One chart's before/after repair outcome, for the results payload."""

    stem: str
    image: str
    before: dict[str, Any]
    after: dict[str, Any]
    stats: MergeStats | None = None
    error: str | None = None
    seconds: float | None = None
    # The official pixel-corrected record of the baseline run, for agreement checks.
    baseline_record: dict[str, Any] = field(default_factory=dict)


def evaluate_chart(
    repairer: Repairer,
    image_path: Path,
    cv_chart_data: ChartData,
    context: ChartContext,
    truth: Sequence[Mapping[str, Any]],
    *,
    stem: str = "",
) -> RepairEvaluation:
    """Repair one chart and score the reading before and after with the same metric."""

    before = value_metrics(cv_chart_data, truth)
    started = time.perf_counter()
    try:
        merged = merge_repair(cv_chart_data, repairer.repair(image_path, cv_chart_data, context), context)
    except Exception as exc:  # noqa: BLE001 - a failed repair must leave the reading as is
        return RepairEvaluation(
            stem=stem,
            image=image_path.name,
            before=before,
            after=before,
            error=f"{type(exc).__name__}: {exc}",
            seconds=time.perf_counter() - started,
        )
    return RepairEvaluation(
        stem=stem,
        image=image_path.name,
        before=before,
        after=value_metrics(merged.merged, truth),
        stats=merged.stats,
        seconds=time.perf_counter() - started,
    )


def records_split(payload: Mapping[str, Any]) -> Literal["dev", "test", "all"]:
    """The split a bench-axes payload was run on, defaulting to dev."""

    split = payload.get("split")
    for value in ("dev", "test", "all"):
        if split == value:
            return value
    return "dev"


def failing_line_records(
    payload: Mapping[str, Any], *, selection: Literal["gate", "exact_x"] = "gate"
) -> list[dict[str, Any]]:
    """``bench-axes`` line-chart records for the repairer to work on.

    ``gate`` (default) takes a chart when its series gate wants an LLM
    (``series_needs_llm``) or its x set does not exactly match the truth
    (``series_exact_x``). Most of those charts carry a risk-model alarm but a
    complete reading; ``exact_x`` selects only the charts whose reading misses
    or adds x labels, the population an additions-only repair can actually fix
    (a wrong-but-complete value set is untouchable by contract). Records the gate
    never scored have nothing to compare.
    """

    return [
        record
        for record in payload.get("charts", [])
        if record.get("chart_type") == "line"
        and "series_truth" in record
        and (
            record.get("series_exact_x") is False
            if selection == "exact_x"
            else (bool(record.get("series_needs_llm")) or record.get("series_exact_x") is False)
        )
    ]


def summarize_repair_evals(evaluations: Sequence[RepairEvaluation]) -> dict[str, Any]:
    """Before/after pooled metrics, plus the merge rule and error diagnostics."""

    stats = [evaluation.stats for evaluation in evaluations if evaluation.stats is not None]
    repaired = [evaluation for evaluation in evaluations if evaluation.stats is not None]
    stat_fields = (
        "series_proposed",
        "series_merged_into_existing",
        "series_added_new",
        "points_proposed",
        "points_kept",
        "points_dropped_duplicate",
        "points_dropped_label",
        "points_dropped_x_range",
        "points_dropped_y_range",
        "points_dropped_implausible",
        "points_dropped_invalid",
    )
    totals = MergeStats(**{name: sum(getattr(stat, name) for stat in stats) for name in stat_fields})
    improved = sum(
        1
        for evaluation in evaluations
        if evaluation.after.get("series_ok_5") and not evaluation.before.get("series_ok_5")
    )
    worsened = sum(
        1
        for evaluation in evaluations
        if not evaluation.after.get("series_ok_5") and evaluation.before.get("series_ok_5")
    )
    return {
        "charts": len(evaluations),
        "repairs_attempted": len(repaired),
        "repair_failed": sum(1 for evaluation in evaluations if evaluation.error),
        "seconds_total": sum(evaluation.seconds or 0.0 for evaluation in evaluations),
        "before": summarize_value_metrics([evaluation.before for evaluation in evaluations]),
        "after": summarize_value_metrics([evaluation.after for evaluation in evaluations]),
        "series_ok_5_improved": improved,
        "series_ok_5_worsened": worsened,
        **dataclasses.asdict(totals),
    }


def _prepare_cache(out: Path, paddle_cache: Path | None) -> Path | None:
    """The PaddleOCR result cache to read: a copy of a given one, so it is never written to."""

    if paddle_cache is None:
        return None
    target = out / "paddle_cache"
    if not target.exists():
        shutil.copytree(paddle_cache, target)
    return target


def _cv_readings(
    charts: Sequence[Any], out: Path, *, threads: int, paddle_cache: Path | None
) -> list[tuple[Any, OcrCvStageResult]]:
    """Re-run the CV stage over charts with PaddleOCR results served from a cache.

    Uses the same cached-Paddle stand-in as ``axes.run_benchmark`` with the same
    worker settings, so a cache produced by the baseline run is a hit for every
    chart and a miss falls back to a real inference (force CPU with
    ``CUDA_VISIBLE_DEVICES=""`` so the shared GPU stays free).
    """

    import cv2  # noqa: PLC0415

    from sci_fi_parser.benchmark import axes  # noqa: PLC0415
    from sci_fi_parser.object_detection import ocr as ocr_module  # noqa: PLC0415
    from sci_fi_parser.object_detection.axis_analysis import analyze_ocr_cv  # noqa: PLC0415

    cache = _prepare_cache(out, paddle_cache)
    real_paddle = ocr_module.PaddleOCR
    ocr_module.PaddleOCR = lambda **settings: (
        axes._CachedPaddle(  # type: ignore[assignment]
            cache, threads, **settings
        )
        if cache
        else real_paddle(**settings)
    )
    try:
        engine = ocr_module.Ocr()
        readings = []
        for chart in charts:
            image = cv2.imread(str(chart.image_path))
            if image is None:
                raise ValueError(f"could not read image: {chart.image_path}")
            engine.read_image(image)
            ocr = engine.run_ocr()
            stage = analyze_ocr_cv(image, ocr, "line_chart", [])
            readings.append((chart, stage))
            print(f"cv reading done: {chart.stem}", flush=True)
        return readings
    finally:
        ocr_module.PaddleOCR = real_paddle


def run_repair_eval(
    repairer: Repairer,
    data: Path,
    records_path: Path,
    out: Path,
    *,
    limit: int | None = None,
    threads: int = 4,
    paddle_cache: Path | None = None,
    repairer_name: str = "repairer",
    selection: Literal["gate", "exact_x"] = "gate",
) -> dict[str, Any]:
    """Repair the gate-failing dev line charts and write per-chart results to ``out``.

    Reads the ``bench-axes`` records for the failing stems, re-runs the CV stage on
    those charts (PaddleOCR from a copied content cache, so a scoring-only run is
    fast), repairs each reading, and writes ``results.json`` with before/after
    metrics, the baseline record's official numbers, and the merge diagnostics.

    Returns:
        The results payload written to ``out / "results.json"``.
    """

    payload = json.loads(records_path.read_text(encoding="utf-8"))
    split = records_split(payload)
    failing = failing_line_records(payload, selection=selection)
    if limit is not None:
        failing = failing[:limit]
    if not failing:
        raise ValueError(f"no gate-failing line charts in {records_path}")

    from sci_fi_parser.benchmark.axes import load_charts  # noqa: PLC0415
    from sci_fi_parser.object_detection.detection_pipeline import cv_result  # noqa: PLC0415

    wanted = [record["stem"] for record in failing]
    by_stem = {chart.stem: chart for chart in load_charts(data, split)}
    charts = [by_stem[stem] for stem in wanted if stem in by_stem and by_stem[stem].series]
    baseline_by_stem = {record["stem"]: record for record in failing}
    out.mkdir(parents=True, exist_ok=True)

    evaluations: list[RepairEvaluation] = []
    for chart, stage in _cv_readings(charts, out, threads=threads, paddle_cache=paddle_cache):
        reading = cv_result(stage)["chart_data"]
        cv_chart_data = ChartData.model_validate(reading) if reading else empty_line_chart()
        context = chart_context_from_stage(stage)
        evaluation = evaluate_chart(
            repairer, chart.image_path, cv_chart_data, context, chart.series, stem=chart.stem
        )
        record = baseline_by_stem.get(chart.stem, {})
        evaluation.baseline_record = {key: record[key] for key in _BASELINE_RECORD_KEYS if key in record}
        evaluations.append(evaluation)
        status = "ok" if evaluation.stats else f"error: {evaluation.error}"
        print(
            f"repaired {chart.stem}: {evaluation.before.get('series_matched')}/"
            f"{evaluation.before.get('series_truth')} -> {evaluation.after.get('series_matched')}"
            f" [{status}]",
            flush=True,
        )

    results = {
        "repairer": repairer_name,
        "records_path": str(records_path),
        "data": str(data),
        "split": split,
        "charts_requested": len(failing),
        "selection": selection,
        "limit": limit,
        "summary": summarize_repair_evals(evaluations),
        "charts": [dataclasses.asdict(evaluation) for evaluation in evaluations],
    }
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(prog="vlm-repair", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("train_data/benetech_raw/train"))
    parser.add_argument(
        "--records",
        type=Path,
        default=Path("reports/detector/step0/baseline/results_dev_detected.json"),
        help="bench-axes results json with the dev records",
    )
    parser.add_argument("-o", "--out", type=Path, default=Path("reports/vlm_repair/run"))
    parser.add_argument("--limit", type=int, help="only the first N failing charts, by records order")
    parser.add_argument("--paddle-cache", type=Path, help="content-addressed PaddleOCR cache to copy")
    parser.add_argument("--threads", type=int, default=4, help="Paddle CPU threads, as in the baseline")
    parser.add_argument("--repairer", choices=("vlm", "oracle"), default="vlm")
    parser.add_argument(
        "--selection",
        choices=("gate", "exact_x"),
        default="gate",
        help="failing charts to repair: the whole gate set, or only exact-x mismatches",
    )
    parser.add_argument("--vlm-config", type=Path, default=Path("src/sci_fi_parser/config/vlm.toml"))
    parser.add_argument("--model", help="model to request instead of the profile's")
    parser.add_argument("--base-url", help="endpoint to send to instead of the profile's")
    parser.add_argument("--timeout", type=float, help="seconds per request instead of the profile's")
    parser.add_argument("--max-tokens", type=int, help="completion limit instead of the profile's")
    parser.add_argument("--noise", type=float, default=0.0, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.repairer == "vlm":
        from sci_fi_parser.vlm.vlm_config import load_profile  # noqa: PLC0415

        profile = load_profile(args.vlm_config)
        overrides: dict[str, Any] = {}
        for key in ("model", "base_url", "timeout", "max_tokens"):
            if getattr(args, key) is not None:
                overrides[key] = getattr(args, key)
        profile = dataclasses.replace(profile, **overrides)
        repairer: Repairer = VlmRepairer(profile)
        name = f"vlm:{profile.model}@{profile.base_url}"
    else:
        payload = json.loads(args.records.read_text(encoding="utf-8"))
        split = records_split(payload)
        from sci_fi_parser.benchmark.axes import load_charts  # noqa: PLC0415

        truth_by_stem = {chart.stem: chart.series for chart in load_charts(args.data, split)}
        repairer = OracleRepairer(truth_by_stem, value_noise=args.noise)
        name = f"oracle:noise={args.noise}"

    results = run_repair_eval(
        repairer,
        args.data,
        args.records,
        args.out,
        limit=args.limit,
        threads=args.threads,
        paddle_cache=args.paddle_cache,
        repairer_name=name,
        selection=args.selection,
    )
    print(json.dumps(results["summary"], indent=2, default=float))


if __name__ == "__main__":
    main()
