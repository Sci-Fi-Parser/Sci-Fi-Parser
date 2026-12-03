"""JSON-serializable models shared by the OCR/CV component stages."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StageModel(BaseModel):
    """Base model with strict assignment and JSON-friendly serialization."""

    model_config = ConfigDict(validate_assignment=True)


class OcrBox(StageModel):
    """Canonical top-left-origin OCR box."""

    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def center_x(self) -> float:
        return (self.left + self.right) / 2.0

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom) / 2.0


class ParsedNumber(StageModel):
    """Numeric interpretation kept separate from the OCR text."""

    value: float
    parsed_text: str
    is_percentage: bool = False
    magnitude_suffix: Literal["K", "M", "B"] | None = None
    correction_applied: bool = False


class OcrToken(StageModel):
    """One canonical OCR observation."""

    token_id: str
    original_text: str
    normalized_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: OcrBox
    parsed_number: ParsedNumber | None = None
    # Text-line height when the box is not aligned with the text, e.g. a diagonal label
    # whose axis-aligned box is roughly square.
    text_height: float | None = None
    # The oriented quad of a token that came from a rotated pass (4 points in image
    # pixels); None for tokens of an upright pass, whose box is already the quad.
    polygon: list[list[float]] | None = None


class OcrOutput(StageModel):
    """Canonical output produced immediately after PaddleOCR."""

    schema_version: Literal["ocr-token-v1"] = "ocr-token-v1"
    tokens: list[OcrToken] = Field(default_factory=list)


AxisKind = Literal["y_column", "x_band"]
TokenRole = Literal["y_tick", "x_label", "other"]
# Image axis carrying the numeric scale. Roles keep their names either way:
# "y_tick" is a value-axis tick and "x_label" a category-axis label.
ValueAxis = Literal["y", "x"]
AxisScale = Literal["linear", "log"]
ChartType = Literal["bar_chart", "line_chart", "pie_chart"]


class AxisCandidate(StageModel):
    """Scored row or column hypothesis retained for diagnosis."""

    candidate_id: str
    kind: AxisKind
    token_ids: list[str]
    score: float = Field(ge=0.0, le=1.0)
    score_components: dict[str, float]
    bounds: OcrBox
    parsed_values: dict[str, ParsedNumber] = Field(default_factory=dict)
    rejection_reasons: list[str] = Field(default_factory=list)


class RoleAssignment(StageModel):
    token_id: str
    role: TokenRole
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class AxisPairDiagnostic(StageModel):
    """Ownership resolution and scoring evidence for one x/y pair."""

    y_candidate_id: str
    x_candidate_id: str
    accepted: bool
    shared_token_ids: list[str] = Field(default_factory=list)
    effective_x_token_ids: list[str] = Field(default_factory=list)
    pair_score: float | None = None
    rejection_reason: str | None = None


class RoleInferenceResult(StageModel):
    """Joint axis-label inference, including alternatives and abstention."""

    y_candidates: list[AxisCandidate] = Field(default_factory=list)
    x_candidates: list[AxisCandidate] = Field(default_factory=list)
    selected_y_candidate_id: str | None = None
    selected_x_candidate_id: str | None = None
    assignments: list[RoleAssignment] = Field(default_factory=list)
    pair_diagnostics: list[AxisPairDiagnostic] = Field(default_factory=list)
    thresholds: dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    abstention_reason: str | None = None
    x_abstention_reason: str | None = None
    y_abstention_reason: str | None = None
    winner_runner_up_margin: float | None = None


class CalibrationLabel(StageModel):
    token_id: str
    text: str
    value: float
    pixel_y: float
    residual_value: float
    residual_pixels: float


class LeaveOneOutDiagnostic(StageModel):
    token_id: str
    fit_available: bool
    predicted_value: float | None = None
    residual_value: float | None = None
    residual_pixels: float | None = None


class ExtrapolationLimits(StageModel):
    pixel_y_min: float
    pixel_y_max: float
    value_at_pixel_y_min: float
    value_at_pixel_y_max: float


class YCalibrationResult(StageModel):
    """One axis's scale: value = slope * pixel_y + intercept calibration evidence.

    With ``value_axis="x"`` the scale runs along the image x axis: value = slope *
    pixel_x + intercept, and every ``pixel_y`` field holds the pixel coordinate along
    that axis. On a ``"log"`` scale the line fits log10(value), and residuals are in
    log10 units; use ``value_at`` to read a value off either scale.
    """

    value_axis: ValueAxis = "y"
    scale: AxisScale = "linear"
    succeeded: bool = False
    # How far the fit was moved from label centres onto drawn tick marks.
    tick_offset_pixels: float = 0.0
    slope: float | None = None
    intercept: float | None = None
    inliers: list[CalibrationLabel] = Field(default_factory=list)
    outliers: list[CalibrationLabel] = Field(default_factory=list)
    visible_labeled_range: tuple[float, float] | None = None
    pixel_span: float = 0.0
    inlier_threshold_pixels: float | None = None
    residual_value_mae: float | None = None
    residual_pixel_mae: float | None = None
    residual_pixel_max: float | None = None
    leave_one_out: list[LeaveOneOutDiagnostic] = Field(default_factory=list)
    extrapolation_limits: ExtrapolationLimits | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    failure_reason: str | None = None

    def value_at(self, pixel: float) -> float | None:
        """The axis value at a pixel coordinate along this axis, if a scale was fitted."""

        if self.slope is None or self.intercept is None:
            return None
        fitted = self.slope * pixel + self.intercept
        return 10.0**fitted if self.scale == "log" else fitted


class AxisRisk(StageModel):
    """How likely this chart's axes are to be wrong, for spending more on doubtful ones."""

    probability: float = Field(ge=0.0, le=1.0)
    needs_review: bool


class ChartRisk(StageModel):
    """How likely this chart's reading is to be wrong somewhere, not any one stage of it.

    A whole-chart doubt on top of the aspect flags: a chart that scores high may be at
    least partly wrong in its axes, its series or its labels, and deserves review before
    its data is trusted. ``None`` until a chart risk model has been trained, always.
    """

    probability: float = Field(ge=0.0, le=1.0)
    needs_review: bool


class PlotRegion(StageModel):
    """The plotting area of a chart, from drawn spines and gridlines, not text.

    ``edge_sources`` records which signal pinned each edge — ``spine`` (a drawn axis
    line), ``band`` (a gridline extending across the labels' span), ``spine-ext`` (the
    left spine's own extent), ``ink`` (data ink above the top tick), ``tick`` (a label
    centre, weakest), or ``cv`` (image alone, after role failure).
    """

    box: OcrBox
    edge_sources: dict[str, str] = Field(default_factory=dict)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class LineTrace(StageModel):
    """A traced line series inside the plot area, as one y per pixel column.

    Keys of ``y_by_column`` are pixel x coordinates as strings, spanning the plotted
    line's own extent (``x_start`` to ``x_end``), not the whole plot. ``kind_by_column``
    says how a column was read: ``piece`` (series ink), ``walk`` (ink followed between
    pieces, only where the walk landed on the next piece), ``fill`` (interpolation over
    a gap of at most ten columns). ``y_at`` reads the trace, reaching a few columns out
    for endpoints that sit on the plot border.
    """

    y_by_column: dict[str, float] = Field(default_factory=dict)
    kind_by_column: dict[str, str] = Field(default_factory=dict)
    x_start: int
    x_end: int
    pieces: int
    confidence: float = Field(ge=0.0, le=1.0)

    def y_at(self, x: float, reach: float = 2.0) -> float | None:
        """Mean traced y of the columns within ``reach`` of ``x``, else the nearest."""

        close = [column for column in self.y_by_column if abs(float(column) - x) <= reach]
        if close:
            return sum(self.y_by_column[column] for column in close) / len(close)
        columns = sorted(float(column) for column in self.y_by_column)
        if columns and 0 < columns[0] - x <= 6:
            return self.y_by_column[str(int(columns[0]))]
        if columns and 0 < x - columns[-1] <= 6:
            return self.y_by_column[str(int(columns[-1]))]
        return None


class SeriesPoint(StageModel):
    """One data point read off the drawn line at an x label's tick."""

    x: str  # label text as printed; wrapped lines joined by a space
    x_value: float | None = None  # the label as a number, when it parses
    value: float  # y in axis units, at full precision
    pixel_x: float  # where the point was read
    pixel_y: float
    method: Literal["vertex", "two_sided", "one_sided", "column"]
    residual: float = 0.0  # rms of the local line fit(s), pixels


class SeriesRisk(StageModel):
    """How likely the measured series is not fully right, and whether an LLM should repair it."""

    probability: float = Field(ge=0.0, le=1.0)  # that the series is not fully right
    needs_llm: bool


class LineSeries(StageModel):
    """The measured series of a line chart: its points at the labels, and the drawn curve."""

    points: list[SeriesPoint] = Field(default_factory=list)
    # The centreline simplified to its vertices, in pixels and, when both axes have a
    # scale, in data coordinates: the dense (x, y) list of the drawn curve.
    polyline_pixels: list[tuple[float, float]] = Field(default_factory=list)
    polyline_values: list[tuple[float, float]] | None = None
    diagnostics: dict[str, float] = Field(default_factory=dict)
    risk: SeriesRisk | None = None
    # How the series is drawn, on charts with several: BGR colour, stroke thickness in
    # pixels and the inked share of its span (about 1 solid, less dashed or dotted).
    colour: tuple[int, int, int] | None = None
    thickness: float | None = None
    duty: float | None = None
    # The legend entry matched to this drawing style, and the value printed at the
    # line's end (beside it, or in its legend entry) when the chart prints one.
    name: str | None = None
    end_label: float | None = None


class PieSlice(StageModel):
    """One labelled share of a pie chart."""

    label: str
    value: float  # percent, as printed
    measured: float | None = None  # percent of the circle, from the drawn slice matched to it
    printed: bool = True  # false when the chart prints no share for it and ``value`` is measured


class PieChart(StageModel):
    """A pie's printed entries and their check against the drawing.

    ``verified`` when the printed shares add up to 100 and, on a round pie, the drawing
    shows as many slices and one of each printed size.
    """

    slices: list[PieSlice] = Field(default_factory=list)
    total: float = 0.0
    drawn_slices: int | None = None  # ``None`` when the pie is not round or was not found
    drawn_shares: list[float] = Field(default_factory=list)  # percent, in drawing order
    agreement: float | None = None  # share of printed values with a drawn slice of that size
    verified: bool = False
    from_hints: bool = False  # labels and shares come from text around the chart, not from it


class LabelledBar(StageModel):
    """One row of a bar chart that prints its values."""

    label: str
    value: float  # as printed
    length: float  # of the drawn bar, pixels


class LabelledBars(StageModel):
    """The bars of a chart that prints each one's value, checked against bar lengths.

    ``agreement`` is the share of bars with a positive value that are as long as it says,
    at one pixels-per-unit factor for the chart; ``verified`` when nearly all are.
    """

    bars: list[LabelledBar] = Field(default_factory=list)
    vertical: bool = False  # values above the bars and labels under them
    agreement: float = 0.0
    verified: bool = False


class ValueBar(StageModel):
    """One upright bar read off the y axis."""

    label: str  # the x label under it; empty for a dense bar between labels
    position: float | None = None  # a dense bar's place between numeric labels (a year)
    value: float  # its top through the calibrated scale
    pixel_x: float  # centre column
    pixel_top: float  # top edge, with the top row's partial ink as a fraction
    drawn: bool = True  # False for a label with no bar above it, read as value 0
    series: int = 0  # which series, for grouped or overlaid bars (index into series_names)


class RangeBar(StageModel):
    """One floating bar: the span from ``low`` to ``high``, and a marker drawn inside it."""

    label: str
    position: float | None = None  # the time it stands for, when the x labels are dates
    low: float
    high: float
    mark: float | None = None
    pixel_x: float


class RangeBars(StageModel):
    """Floating bars (ranges or a waterfall's steps) read off the y axis; names from the legend."""

    bars: list[RangeBar] = Field(default_factory=list)
    range_name: str = ""
    mark_name: str = ""


class ValueBars(StageModel):
    """The bars of an upright bar chart that prints no values, read off its y axis.

    ``dense`` when several evenly spaced bars share each x label (quarterly bars under
    yearly labels); those bars carry ``position`` instead of a label of their own. Grouped
    or overlaid charts read one series per bar colour, told apart by ``ValueBar.series``.
    """

    bars: list[ValueBar] = Field(default_factory=list)
    dense: bool = False
    baseline_pixel: float = 0.0
    # One name per series (legend text matched by colour), "" where none was found; a single
    # series chart has one entry.
    series_names: list[str] = Field(default_factory=lambda: [""])


class StackedSeries(StageModel):
    """One stacked band's series identity: its drawing colour and legend name."""

    index: int  # order from the plot baseline (0 is the band nearest it)
    colour: tuple[int, int, int]  # BGR, as drawn
    name: str | None = None  # the legend entry matched by colour, when one is read


class StackedBand(StageModel):
    """One colour band of one stacked column, traced from the plot baseline."""

    series_index: int  # position in the chart's series order
    colour: tuple[int, int, int]  # BGR, of the band's ink
    # The band's extent along the value direction, in the image frame: for a
    # vertical chart ``top``/``bottom`` are pixels y; for a horizontal one they
    # hold pixel x with ``top <= bottom``. ``length`` is the band's own extent.
    top: float
    bottom: float
    length: float
    value: float | None = None  # of the band alone, from the calibrated axis
    cumulative: float | None = None  # everything below the band's far edge, from 0 at the baseline
    share: float | None = None  # the band's value as a share of its column's total


class StackedColumn(StageModel):
    """One category's column: its label, its bands, and the check on them."""

    label: str = ""
    bands: list[StackedBand] = Field(default_factory=list)
    # The column's extent along the value direction, in the same terms as a band's.
    top: float = 0.0
    bottom: float = 0.0
    total: float | None = None  # measured, from the axis
    printed_total: float | None = None  # the value the chart prints beside the column, if any
    tiled: bool = False  # the bands tile the column gap-free, in the legend's order


class StackedBars(StageModel):
    """A bar chart's columns as stacked colour bands, read only when they stack.

    ``kind`` is the geometric verdict on how the columns are drawn: ``stacked``
    (one column per category, several contiguous colour bands each, the same
    colours in the same order across columns), ``plain`` (single-colour bars)
    or ``grouped`` (side-by-side colours per category). Only ``stacked`` is
    read here; the other kinds fall through to the bar readers that own them.
    ``agreement`` is the share of columns with a printed total whose measured
    total matches it; ``verified`` requires gap-free tiling in the legend's
    order and, when totals are printed, agreement of nearly all of them.
    """

    kind: Literal["stacked", "plain", "grouped", "unknown"] = "unknown"
    vertical: bool = True  # columns grow up the image's y axis; False when along x
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    series: list[StackedSeries] = Field(default_factory=list)  # baseline order; the legend order
    columns: list[StackedColumn] = Field(default_factory=list)
    # How values were measured: the axis's fitted scale, or the printed totals.
    axis_source: Literal["calibrated", "printed", "none"] = "none"
    agreement: float = 0.0
    verified: bool = False


class ElementEvidence(StageModel):
    """Serializable geometry that can help anchor chart structure."""

    element_id: str
    kind: Literal["bar"]
    box: OcrBox


class OcrCvStageResult(StageModel):
    """Chart-neutral OCR, element, role, and calibration evidence."""

    schema_version: Literal["ocr-cv-stage-v2"] = "ocr-cv-stage-v2"
    chart_type: ChartType
    image_width: int
    image_height: int
    ocr: OcrOutput
    initial_elements: list[ElementEvidence] = Field(default_factory=list)
    roles: RoleInferenceResult
    calibration: YCalibrationResult
    # The scale of the other axis, when its labels are numbers; ``value_axis`` is on each.
    label_calibration: YCalibrationResult = Field(default_factory=YCalibrationResult)
    axis_risk: AxisRisk | None = None
    # Whole-chart doubt: the reading may be partly wrong somewhere (axes, series, labels).
    # None for pie charts and before a chart risk model has been trained.
    chart_risk: ChartRisk | None = None
    value_axis: ValueAxis = "y"
    # The plot's bounding box; line and bar charts, after the axis roles are known.
    plot_region: PlotRegion | None = None
    # The traced series inside the plot area; line charts only.
    series_trace: LineTrace | None = None
    # The points read off the trace; line charts only.
    line_series: LineSeries | None = None
    # Every series of a line chart that draws several, strongest first; empty when the
    # chart has one series, which is then ``line_series``.
    series: list[LineSeries] = Field(default_factory=list)
    # A pie chart's entries; pie charts only, which have no axes, so roles abstain.
    pie: PieChart | None = None
    # The rows of a bar chart that prints a percentage beside every bar, when it is one.
    labelled_bars: LabelledBars | None = None
    # The colour bands of a bar chart whose columns stack several series, when
    # they stack; attached only when the kind detector says ``stacked``.
    stacked_bars: StackedBars | None = None
    # Upright bars read off the y axis, for a bar chart that is neither stacked nor
    # labelled with its values.
    value_bars: ValueBars | None = None
    range_bars: RangeBars | None = None
    # Text found around the chart in its document, as the caller passed it in.
    hints: list[str] = Field(default_factory=list)
    stage_runtime_ms: dict[str, float] = Field(default_factory=dict)
    unsupported_scope: list[str] = Field(
        default_factory=lambda: [
            "line-series extraction",
            "grouped bars",
            "stacked bars",
            "log scales",
        ]
    )
