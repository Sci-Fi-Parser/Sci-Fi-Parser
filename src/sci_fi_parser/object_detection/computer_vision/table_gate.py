"""Table-page gate: catch rendered/scanned table pages posing as charts.

Chart-classified images in the fund-filings corpus are sometimes whole tables
(performance tables, holdings grids, rosters) that the classifier filed as pie /
bar / line charts.  The chart reader then reads nothing meaningful and the chart
metrics get polluted.  This module is a cheap, model-free gate that detects
"this is a table page, not a chart" from pixels plus (optionally) the OCR token
quads, before any chart CV runs.  It is classic CV only: projection profiles,
morphological line finding, and token-grid alignment.

Signals (all measured on the deskewed ink mask):
1. Horizontal rules — full-width ink rows (row coverage of the content span) at
   plausibly regular pitch.  Tables almost always have several; charts at most
   have plot spines and gridlines.
2. Regular text rows — periodicity of the row ink profile, refined with OCR row
   clustering when tokens are available.
3. Column structure — whitespace gutters in the column ink profile of text rows
   (a table body splits into several columns; a prose page does not).
4. Vertical rules — regular vertical separator lines (a bonus, from morphology).
5. Counter-signals of charts — a long axis corner pair, colored ink, thick
   regular full-width bands, or a large solid blob (pie/bar/wedge graphics) all
   reduce the score.

Photographed or scanned pages with a few degrees of skew are handled by
deskewing the ink mask (row-profile variance maximization) before analysis.

The decision carries a confidence (0..1; >= ``TABLE_GATE_THRESHOLD`` means table
page), the raw signal values, and a short reason list.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..models import OcrToken

# --------------------------------------------------------------------------- #
# Decision output (plain, serializable).
# --------------------------------------------------------------------------- #


class TableSignals(BaseModel):
    """Raw gate signals; kept in the decision for diagnosis and tuning."""

    model_config = ConfigDict(validate_assignment=True)

    image_width: int
    image_height: int
    # Estimated page skew corrected before analysis (degrees, cv2 convention).
    deskew_deg: float = 0.0
    # Share of ink pixels inside the content span, of all span pixels.
    ink_coverage: float = 0.0
    # Thin full-width horizontal rule bands and their pitch regularity.
    rule_bands: int = 0
    rule_pitch_px: float = 0.0
    rule_pitch_regularity: float = 0.0
    # Median ink coverage of the gaps between rules (table body text density).
    gap_occupancy: float = 1.0
    # Median share of rule-gap height actually covered by text rows.
    gap_row_fill: float = 1.0
    # Thick full-width bands: shaded table headers, but also chart bar rows.
    thick_bands: int = 0
    # Text-row periodicity from the row ink profile (0..1) and its pitch (px).
    row_periodicity: float = 0.0
    row_pitch_px: float = 0.0
    # Whitespace gutters splitting the table body into columns (the smaller
    # count of the top and bottom halves) and each half's own count.
    column_gutters: int = 0
    column_gutters_top: int = 0
    column_gutters_bottom: int = 0
    # Long vertical separator lines and their pitch regularity.
    vertical_rules: int = 0
    vertical_pitch_regularity: float = 0.0
    # OCR refinement: clustered token rows and mean tokens per row.
    token_rows: int = 0
    tokens_per_row: float = 0.0
    # Share of tokens carrying a parsed number (tables are number-dense).
    numeric_share: float = 0.0
    # Share of ink inside text-sized components (words); low for charts.
    text_ink_share: float = 0.0
    # Counter-signals of a chart.
    axis_corner: bool = False
    colored_ink_share: float = 0.0
    solid_blob_share: float = 0.0


class TableGateDecision(BaseModel):
    """Result of :func:`detect_table_page`."""

    model_config = ConfigDict(validate_assignment=True)

    is_table: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    signals: TableSignals

    def to_dict(self) -> dict:
        """Return a JSON-safe summary for reports and pipelines."""

        return {
            "is_table": self.is_table,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "signals": self.signals.model_dump(mode="json"),
        }


# --------------------------------------------------------------------------- #
# Tunable module constants.  Everything the gate uses lives here.
# --------------------------------------------------------------------------- #

# Decision threshold on the confidence: >= this means "table page".
TABLE_GATE_THRESHOLD = 0.45
# Below these pixel sizes the image is a fragment (strip), not a table page.
MIN_PAGE_HEIGHT = 90
MIN_PAGE_WIDTH = 300

# Ink = pixels clearly darker than the page background (see plot_region.py).
INK_BACKGROUND_MIN = 20.0
INK_BACKGROUND_SHARE = 0.10

# Deskew: search skew up to this many degrees (a photographed page, not a joke).
DESKEW_MAX_DEG = 8.0
DESKEW_STEP_COARSE = 1.0
DESKEW_STEP_FINE = 0.25
# Only images with at least this many ink pixels get deskewed at all.
DESKEW_MIN_PIXELS = 200

# A horizontal rule covers >= this share of the content-span width (per row of
# the ink mask).  Dashed or slightly curved rules still pass after deskew
# because coverage, not a morphological run, is measured.
RULE_COVERAGE = 0.45
# Rule bands thicker than this are shaded header banners / bar-like chunks and
# count separately from thin rules.
THICK_RULE_MAX_PX = 12
THICK_RULE_SHARE = 0.03
# All rule bands merged may not cover more than this share of the content
# height: a solid dark page has no structure to be a table.
RULE_AREA_MAX_SHARE = 0.55

# Row periodicity (autocorrelation of the ink row profile) is searched over
# this lag range in px.
ROW_PITCH_MIN_PX = 10
ROW_PITCH_MAX_PX = 100

# Column gutters: body columns split by empty runs at least this wide, holding
# ink below this share of the profile peak.
GUTTER_MIN_PX = 8
GUTTER_MIN_SHARE = 0.02  # of the content-span width
GUTTER_INK_SHARE = 0.12  # of the 95th-percentile column peak

# Vertical separator lines: >= this share of the content height, from
# morphological opening (regular pitch then counts toward a grid).
V_RULE_SHARE = 0.30
V_RULE_MIN_PX = 40

# Pitch regularity: share of consecutive gaps within tolerance of the median.
PITCH_TOL_SHARE = 0.25

# OCR refinement: token rows are clustered with this tolerance (share of the
# median token height) and few-token clusters are dropped.
TOKEN_ROW_TOL_SHARE = 0.6
TOKEN_ROW_TOL_MIN_PX = 4.0
MIN_TOKEN_ROWS = 4

# Text-likeness: tables are mostly small glyph components (words); chart ink
# concentrates in long thin components (gridlines, rules, series, bars).
TEXT_GLYPH_MIN_H = 5
TEXT_GLYPH_MAX_H = 45
TEXT_GLYPH_MAX_W = 200
# Score multiplier floor/ceiling for the text share (0.15 -> floor, 0.75 -> 1).
TEXT_SHARE_FLOOR = 0.15
TEXT_SHARE_FULL = 0.75
PENALTY_TEXT_FLOOR = 0.40
# A dense rule structure with shaded banners/columns is a shaded table style
# whose big flat components swallow the text: do not punish it for low share.
SHADED_TABLE_RULES = 6
SHADED_TABLE_BANDS = 2

# Chart counter-signals.
# An axis corner = a vertical line spanning >= this share of content height plus
# a horizontal line spanning >= this share of content width.
AXIS_CORNER_V_MAX_SHARE = 0.80
AXIS_CORNER_H_MAX_SHARE = 0.80
AXIS_CORNER_V_MIN_PX = 60
AXIS_CORNER_H_MIN_PX = 60
# The vertical axis member only counts when ink (tick labels) sits just
# *outside* it, beyond this share — a plain box frame has empty paper there.
AXIS_OUTSIDE_MIN_INK = 0.005
# Gap occupancy: above this mean coverage, rule-to-rule gaps hold text rows
# (table body); far below it, the rules are an empty chart grid.
GAP_OCC_FEATURE_MAX = 0.04
# A gap row counts as "occupied by text" above this coverage share.
ROW_GAP_COVERAGE = 0.02
# Below this gap occupancy together with several long vertical lines, the
# grid is an empty chart grid, not a ruled table.
EMPTY_GRID_OCC_MAX = 0.09
EMPTY_GRID_MIN_V_RULES = 4
# Saturated, non-gray ink above this share of ink pixels is chart colour.
COLOR_SATURATION_MIN = 0.25
COLOR_INK_SHARE = 0.35
# A solid blob: connected component with this fill ratio inside a bbox at least
# this share of the image (pie/bar/wedge graphics; thin table header banners are
# already counted as thick bands and do not reach this fill ratio * extent).
BLOB_FILL_RATIO = 0.55
BLOB_AREA_SHARE = 0.05

# Score weights (sum to 1); the confidence is their weighted signal sum after
# counter-signal penalties.
W_RULES = 0.37
W_ROWS = 0.22
W_COLUMNS = 0.19
W_CELL = 0.10
W_V_GRID = 0.12

# Penalties applied multiplicatively to the weighted signal sum.
PENALTY_AXIS_CORNER = 0.55
PENALTY_COLORED = 0.50
PENALTY_BLOB = 0.70
PENALTY_FRAGMENT = 0.50
PENALTY_EMPTY_GRID = 0.60
# Chart graphics penalties only apply when the rule structure is this weak:
# shaded table columns and banners (a chart look) coexist with strong rules.
PENALTY_RULES_GUARD = 8  # rule-band count above which blobs are shading, not graphics


# --------------------------------------------------------------------------- #
# Low-level helpers.
# --------------------------------------------------------------------------- #


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    """Return the binary ink mask: darker than the page background by 10%."""

    background = float(np.percentile(gray, 90))
    dip = max(INK_BACKGROUND_MIN, INK_BACKGROUND_SHARE * background)
    return (gray < background - dip).astype(np.uint8)


def _rotate(mask: np.ndarray, deg: float) -> np.ndarray:
    """Rotate a single-channel array about its centre by ``deg`` degrees."""

    height, width = mask.shape
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), deg, 1.0)
    return cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST)


def _deskew(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotate the ink mask upright by maximizing the row-profile variance.

    A skewed table page blurs its horizontal structure; aligned, the row
    profile spikes at each rule and text line.  Coarse then fine search,
    evaluated on a decimated mask for speed.  Returns the deskewed mask and the
    applied angle in degrees (positive = clockwise, cv2 convention).
    """

    if int(mask.sum()) < DESKEW_MIN_PIXELS:
        return mask, 0.0
    small = mask[::2, ::2]
    best_angle = 0.0
    best_variance = _row_profile_variance(small)
    for step in (DESKEW_STEP_COARSE, DESKEW_STEP_FINE):
        if step == DESKEW_STEP_FINE:
            angles = best_angle + np.arange(-DESKEW_STEP_COARSE, DESKEW_STEP_COARSE + 0.01, DESKEW_STEP_FINE)
        else:
            angles = np.arange(-DESKEW_MAX_DEG, DESKEW_MAX_DEG + 0.01, step)
        for angle in angles:
            rotated = _rotate(small, float(angle))
            variance = _row_profile_variance(rotated)
            if variance > best_variance:
                best_variance, best_angle = variance, float(angle)
    if best_angle == 0.0:
        return mask, 0.0
    return _rotate(mask, best_angle), best_angle


def _row_profile_variance(mask: np.ndarray) -> float:
    """Variance of the per-row ink sum; maximized when lines are axis-aligned."""

    return float(mask.sum(axis=1).astype(np.float64).var())


def _content_span(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Ink bounding box (x0, x1, y0, y1), inclusive; full image if empty."""

    height, width = mask.shape
    if int(mask.sum()) == 0:
        return 0, width - 1, 0, height - 1
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())


def _band_list(flags: np.ndarray, merge_gap: int = 2) -> list[tuple[int, int]]:
    """Contiguous True bands of ``flags`` as (start, end_inclusive), merged
    across gaps of ``merge_gap`` rows."""

    indices = np.flatnonzero(flags)
    if indices.size == 0:
        return []
    bands: list[tuple[int, int]] = []
    start = prev = int(indices[0])
    for index in indices[1:]:
        if int(index) - prev <= merge_gap:
            prev = int(index)
        else:
            bands.append((start, prev))
            start = prev = int(index)
    bands.append((start, prev))
    return bands


def _pitch_stats(centers: list[float]) -> tuple[float, float]:
    """Median gap and regularity (share of gaps near the median) of positions."""

    if len(centers) < 3:
        return 0.0, 0.0
    gaps = np.diff(np.sort(centers))
    median = float(np.median(gaps))
    if median <= 0.0:
        return 0.0, 0.0
    regular = float((np.abs(gaps - median) <= PITCH_TOL_SHARE * median).mean())
    return median, regular


def _row_periodicity(cov: np.ndarray) -> tuple[float, float]:
    """Periodicity (0..1) and pitch (px) of the row ink coverage profile.

    Autocorrelation over the plausible table-line pitch range; the peak of the
    normalized autocorrelation is the periodicity.  A page of sporadic rows has
    none; a ruled or line-structured document has a clear one.
    """

    signal = cov.astype(np.float64)
    signal = signal - signal.mean()
    scale = float(np.mean(signal * signal))
    if scale <= 1e-9 or signal.size < ROW_PITCH_MIN_PX * 3:
        return 0.0, 0.0
    best_periodicity, best_pitch = 0.0, 0.0
    max_lag = min(ROW_PITCH_MAX_PX, signal.size // 3)
    for lag in range(ROW_PITCH_MIN_PX, max_lag + 1):
        # Normalized correlation of the profile against itself at this shift,
        # computed on the overlapping part.
        left = signal[:-lag]
        right = signal[lag:]
        denom = float(np.sqrt(np.mean(left * left) * np.mean(right * right)))
        if denom <= 1e-9:
            continue
        value = float(np.mean(left * right)) / denom
        if value > best_periodicity:
            best_periodicity, best_pitch = value, float(lag)
    return max(best_periodicity, 0.0), best_pitch


def _rule_bands(mask: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """Full-width thin rule bands of the deskewed mask.

    Returns the (start, end) span of thin rules at RULE_COVERAGE of the content
    span, and the count of thick full-width bands (shaded headers, bar rows).
    """

    x0, x1, _, _ = _content_span(mask)
    coverage = mask[:, x0 : x1 + 1].mean(axis=1)
    rule_rows = coverage >= RULE_COVERAGE
    bands = _band_list(rule_rows)
    thick_max = max(THICK_RULE_MAX_PX, int(THICK_RULE_SHARE * mask.shape[0]))
    thin = [band for band in bands if band[1] - band[0] + 1 <= thick_max]
    thick = len(bands) - len(thin)
    return thin, thick


def _column_gutters(mask: np.ndarray, cov: np.ndarray) -> tuple[int, int]:
    """Whitespace gutters splitting the table body into columns, top and bottom.

    Returns the gutter count of the top and bottom halves of the ink extent:
    a table's columns persist over the page, a chart's incidental label layout
    usually does not.  The caller takes the smaller of the two.
    """

    x0, x1, y0, y1 = _content_span(mask)
    span = max(x1 - x0 + 1, 1)
    result = []
    body_rows = np.flatnonzero((cov > 0.01) & (cov < RULE_COVERAGE)) + y0
    for half in (body_rows[body_rows <= (y0 + y1) // 2], body_rows[body_rows > (y0 + y1) // 2]):
        if half.size == 0:
            result.append(0)
            continue
        profile = cv2.blur(mask[half, x0 : x1 + 1].sum(axis=0).astype(np.float32), (3, 1))
        peak = float(np.percentile(profile, 95))
        if peak <= 0.0:
            result.append(0)
            continue
        empty = profile <= GUTTER_INK_SHARE * peak
        min_gutter = max(GUTTER_MIN_PX, int(GUTTER_MIN_SHARE * span))
        count = 0
        for start, end in _band_list(empty):
            if end - start + 1 >= min_gutter and start > 0 and end < len(empty) - 1:
                count += 1
        result.append(count)
    return result[0], result[1]


def _vertical_rules(mask: np.ndarray) -> tuple[int, float]:
    """Count long vertical separator lines and their pitch regularity."""

    _, _, y0, y1 = _content_span(mask)
    height = max(y1 - y0 + 1, 1)
    kernel_len = max(int(V_RULE_SHARE * height), 8)
    kernel_len = max(kernel_len, min(V_RULE_MIN_PX, height // 2))
    vertical = cv2.morphologyEx(
        mask * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, kernel_len))
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(vertical)
    centers: list[float] = []
    for i in range(1, count):
        x, _, w, h, _area = (int(v) for v in stats[i])
        if h >= kernel_len and w <= max(3, kernel_len // 8):
            centers.append(x + w / 2.0)
    merged: list[float] = []
    for c in sorted(centers):
        if merged and c - merged[-1] <= 3.0:
            continue
        merged.append(c)
    _, regularity = _pitch_stats(merged)
    return len(merged), regularity


def _gap_row_fill(mask: np.ndarray, rules: list[tuple[int, int]]) -> float:
    """Median share of a rule gap's height that text rows actually occupy.

    A table body fills its rule-to-rule bands with text lines over most of
    their height; an empty chart grid has one thin series or label line inside
    an otherwise blank band.
    """

    if len(rules) < 2:
        return 1.0
    x0, x1, _, _ = _content_span(mask)
    coverage = mask[:, x0 : x1 + 1].mean(axis=1)
    fills = []
    for (_, top), (bottom, __) in zip(rules, rules[1:], strict=False):
        height = bottom - top - 2
        if height <= 2:
            continue
        gap = coverage[top + 2 : bottom]
        fills.append(float((gap > ROW_GAP_COVERAGE).sum()) / height)
    if not fills:
        return 1.0
    return float(np.median(fills))


def _axis_corner(mask: np.ndarray) -> bool:
    """True when a long horizontal and a long vertical line form a plot axis.

    The traces are found morphologically on the deskewed mask.  A boxed table
    frame looks similar at first glance, so the vertical member only counts
    when there is ink *outside* it (chart tick labels sit beyond the axis,
    while a table frame borders empty paper).
    """

    x0, x1, y0, y1 = _content_span(mask)
    span, height = max(x1 - x0 + 1, 1), max(y1 - y0 + 1, 1)
    h_len = max(int(AXIS_CORNER_H_MAX_SHARE * span), min(AXIS_CORNER_H_MIN_PX, span // 2))
    v_len = max(int(AXIS_CORNER_V_MAX_SHARE * height), min(AXIS_CORNER_V_MIN_PX, height // 2))
    horizontal = cv2.morphologyEx(
        mask * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    )
    vertical = cv2.morphologyEx(
        mask * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    )
    if int(horizontal.max(initial=0)) == 0 or int(vertical.max(initial=0)) == 0:
        return False
    # The outside of a vertical axis line carries the tick labels; a frame does
    # not.  Take the leftmost long vertical line and sample just beyond it.
    count, _, stats, _ = cv2.connectedComponentsWithStats(vertical)
    xs = sorted((int(stats[i][0]), int(stats[i][2])) for i in range(1, count) if stats[i][3] >= v_len)
    if not xs:
        return False
    left_x = xs[0][0]
    probe = max(2, span // 60)
    outside = mask[y0 : y1 + 1, max(x0, left_x - probe) : left_x]
    if outside.shape[1] == 0:
        return True
    return float(outside.mean()) > AXIS_OUTSIDE_MIN_INK


def _gap_occupancy(mask: np.ndarray, rules: list[tuple[int, int]]) -> float:
    """Median ink coverage of the gaps between consecutive rule bands.

    Ruled/gridlined chart bodies have almost empty gaps; table rows put text
    into every one of them.  The median (not the mean) ignores the one busy
    band of an axis label row or series label inside an empty chart grid.
    """

    if len(rules) < 2:
        return 1.0
    x0, x1, _, _ = _content_span(mask)
    coverage = mask[:, x0 : x1 + 1].mean(axis=1)
    values = []
    for (_, top), (bottom, __) in zip(rules, rules[1:], strict=False):
        if bottom - top - 2 <= 0:
            continue
        values.append(coverage[top + 2 : bottom].mean())
    if not values:
        return 1.0
    return float(np.median(values))


def _text_ink_share(mask: np.ndarray) -> float:
    """Share of ink pixels that live in text-sized components (words).

    Glyph runs of a document page are short in x and a few px to a few text
    lines tall; chart ink sits in long thin components (axes, gridlines,
    series, bars).  Counting the share separates ruled/gridded *charts* from
    text-bearing table pages even when both have a lattice of full-width rows.
    """

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask * 255)
    total = int(mask.sum())
    if total == 0:
        return 0.0
    textish = 0
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if TEXT_GLYPH_MIN_H <= h <= TEXT_GLYPH_MAX_H and w <= TEXT_GLYPH_MAX_W:
            textish += area
    return textish / total


def _colored_ink_share(image: np.ndarray) -> float:
    """Share of ink pixels that are clearly saturated (chart colours).

    Only mid-brightness pixels count: near-black shading has JPEG chroma
    noise, while real chart colour is mid-tone.
    """

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0
    ink = (val < 0.85) & (val > 0.20)
    colored = (sat > COLOR_SATURATION_MIN) & ink
    total = int(ink.sum())
    return float(colored.sum() / total) if total else 0.0


def _solid_blob_share(mask: np.ndarray) -> float:
    """Area share of the largest solid blob (pie/bar/wedge graphic)."""

    count, _, stats, _ = cv2.connectedComponentsWithStats(mask * 255)
    best = 0.0
    area_total = mask.shape[0] * mask.shape[1]
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i])
        if w * h > 0 and area >= BLOB_AREA_SHARE * area_total and area / (w * h) >= BLOB_FILL_RATIO:
            best = max(best, area / area_total)
    return best


def _token_grid(tokens: list[OcrToken], skew_deg: float, shape: tuple[int, int]) -> tuple[int, float, float]:
    """Cluster OCR tokens into rows; returns (rows, mean tokens/row, numeric share).

    Tokens are first deskewed by ``-skew_deg`` so token rows line up with the
    pixel rows the rest of the gate measured.  Rows are chains of tokens whose
    rotated centre-y falls within the row tolerance of the running row.
    """

    if not tokens:
        return 0, 0.0, 0.0
    height, width = shape
    media = [max(token.box.height, 1.0) for token in tokens]
    tolerance = max(TOKEN_ROW_TOL_MIN_PX, TOKEN_ROW_TOL_SHARE * float(np.median(media)))
    angle = -skew_deg * np.pi / 180.0
    cos, sin = np.cos(angle), np.sin(angle)
    cx, cy = width / 2.0, height / 2.0
    rotated = []
    for token in tokens:
        dx, dy = token.box.center_x - cx, token.box.center_y - cy
        rotated.append((cy + dy * cos - dx * sin, token))
    rotated.sort(key=lambda item: item[0])
    rows: list[list[OcrToken]] = []
    current_y: float | None = None
    for y, token in rotated:
        if current_y is None or abs(y - current_y) > tolerance:
            rows.append([token])
            current_y = y
        else:
            rows[-1].append(token)
    tokens_per_row = float(np.mean([len(r) for r in rows])) if rows else 0.0
    numeric = sum(1 for token in tokens if token.parsed_number is not None)
    return len(rows), tokens_per_row, numeric / len(tokens)


# --------------------------------------------------------------------------- #
# Main gate.
# --------------------------------------------------------------------------- #


def detect_table_page(
    image: np.ndarray,
    tokens: list[OcrToken] | None = None,
    threshold: float = TABLE_GATE_THRESHOLD,
) -> TableGateDecision:
    """Decide whether ``image`` is most likely a rendered/scanned table page.

    Args:
        image: BGR or grayscale ndarray, as read by ``cv2.imread``.
        tokens: OCR tokens for the image, if any (any subset works; the gate
            degrades gracefully without them).
        threshold: confidence threshold for the table decision.

    Returns:
        A :class:`TableGateDecision` with ``is_table``, ``confidence``
        (0..1), a short ``reasons`` list, and the raw ``signals`` for diagnosis.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape[:2]
    reasons: list[str] = []

    mask = _ink_mask(gray)
    deskewed, skew_deg = _deskew(mask)
    x0, x1, y0, y1 = _content_span(deskewed)
    span = max(x1 - x0 + 1, 1)
    content_height = max(y1 - y0 + 1, 1)
    coverage = deskewed[:, x0 : x1 + 1].mean(axis=1)
    ink_coverage = float(deskewed.sum() / (span * content_height))

    rules, thick = _rule_bands(deskewed)
    rule_area = sum(b - a + 1 for a, b in rules) / max(content_height, 1)
    rule_centers = [(a + b) / 2.0 for a, b in rules]
    rule_pitch, rule_regularity = _pitch_stats(rule_centers)
    periodicity, row_pitch = _row_periodicity(coverage)
    gap_occupancy = _gap_occupancy(deskewed, rules)
    gap_row_fill = _gap_row_fill(deskewed, rules)

    band = coverage[y0 : y1 + 1]
    gutters_top, gutters_bottom = _column_gutters(deskewed, band)
    gutters = min(gutters_top, gutters_bottom)
    vertical_rules, vertical_regularity = _vertical_rules(deskewed)
    token_rows, tokens_per_row, numeric_share = _token_grid(tokens or [], skew_deg, gray.shape)

    text_share = _text_ink_share(deskewed)
    axis_corner = _axis_corner(deskewed)
    colored = _colored_ink_share(image) if image.ndim == 3 else 0.0
    blob = _solid_blob_share(deskewed)

    signals = TableSignals(
        image_width=width,
        image_height=height,
        deskew_deg=skew_deg,
        ink_coverage=ink_coverage,
        rule_bands=len(rules),
        rule_pitch_px=rule_pitch,
        rule_pitch_regularity=rule_regularity,
        gap_occupancy=gap_occupancy,
        gap_row_fill=gap_row_fill,
        thick_bands=thick,
        row_periodicity=periodicity,
        row_pitch_px=row_pitch,
        column_gutters=gutters,
        column_gutters_top=gutters_top,
        column_gutters_bottom=gutters_bottom,
        vertical_rules=vertical_rules,
        vertical_pitch_regularity=vertical_regularity,
        token_rows=token_rows,
        tokens_per_row=tokens_per_row,
        numeric_share=numeric_share,
        text_ink_share=text_share,
        axis_corner=axis_corner,
        colored_ink_share=colored,
        solid_blob_share=blob,
    )

    # --- scoring ----------------------------------------------------------- #
    fragment = height < MIN_PAGE_HEIGHT or width < MIN_PAGE_WIDTH
    solid_page = rule_area > RULE_AREA_MAX_SHARE

    rules_score = min(len(rules) / 6.0, 1.0)
    if len(rules) >= 4:
        rules_score *= 0.75 + 0.25 * rule_regularity
    rules_score *= 0.55 + 0.45 * min(gap_occupancy / GAP_OCC_FEATURE_MAX, 1.0)
    rows_score = periodicity
    if tokens:
        # With tokens, rows that carry more than one token make the periodicity
        # table-like (label plus value cells) instead of a chart tick column.
        rows_score *= 0.6 + 0.4 * min(tokens_per_row / 2.0, 1.0)
    columns_score = min(gutters / 4.0, 1.0)
    if len(rules) < 2:
        columns_score *= 0.5  # no ruled structure: trust gutters less
    # Cell structure: many short tokens aligned in several columns.
    cell_score = (
        min(tokens_per_row / 3.0, 1.0)
        * min((gutters + 1) / 3.0, 1.0)
        * min(gap_occupancy / GAP_OCC_FEATURE_MAX, 1.0)
        if tokens
        else 0.0
    )
    grid_score = min(max(vertical_rules - 1, 0) / 8.0, 1.0) * (0.5 + 0.5 * vertical_regularity)
    # An empty grid (regular rules + verticals, nothing in the cells) is a
    # chart's background lattice, not a table.
    empty_grid = (
        vertical_rules >= EMPTY_GRID_MIN_V_RULES and gap_occupancy < EMPTY_GRID_OCC_MAX and len(rules) >= 3
    )
    if empty_grid:
        # A labelled lattice with empty cells is a chart's background grid.
        grid_score = 0.0
        rules_score *= PENALTY_EMPTY_GRID
        columns_score *= 0.5
        cell_score = 0.0

    score = (
        W_RULES * rules_score
        + W_ROWS * rows_score
        + W_COLUMNS * columns_score
        + W_CELL * cell_score
        + W_V_GRID * grid_score
    )
    # Tables are glyph-dense; chart lattices are not.  Shaded-table style (dense
    # rules plus shaded banners/columns) is exempt: its flat fills swallow the
    # text components without the page being any less a table.
    text_factor = PENALTY_TEXT_FLOOR + (1.0 - PENALTY_TEXT_FLOOR) * float(
        np.clip((text_share - TEXT_SHARE_FLOOR) / (TEXT_SHARE_FULL - TEXT_SHARE_FLOOR), 0.0, 1.0)
    )
    if len(rules) >= SHADED_TABLE_RULES and thick >= SHADED_TABLE_BANDS:
        text_factor = max(text_factor, 0.85)
    score *= text_factor

    guard = len(rules) >= PENALTY_RULES_GUARD and gap_occupancy >= EMPTY_GRID_OCC_MAX
    for penalty, flag, cause in (
        (PENALTY_AXIS_CORNER, axis_corner, "axis corner pair present"),
        (PENALTY_COLORED, colored > COLOR_INK_SHARE, "colored ink is dominant"),
        (PENALTY_BLOB, blob > 0 and not guard, "large solid blob (pie/bar graphic)"),
        (PENALTY_FRAGMENT, fragment, "image too small to be a page"),
        (0.0, solid_page, "solid dark region, no page structure"),
    ):
        if flag:
            score *= penalty
            reasons.append(cause)

    if solid_page:
        score = 0.0

    confidence = float(min(max(score, 0.0), 1.0))

    positives = []
    if len(rules) >= 4:
        positives.append(
            f"{len(rules)} full-width rules at {rule_pitch:.0f}px pitch (regularity {rule_regularity:.2f},"
            f" gap occupancy {gap_occupancy:.03f})"
        )
    elif len(rules) >= 2:
        positives.append(f"{len(rules)} full-width rules")
    if periodicity > 0.3:
        positives.append(f"row period {row_pitch:.0f}px (strength {periodicity:.2f})")
    if token_rows >= MIN_TOKEN_ROWS and tokens_per_row >= 2:
        positives.append(f"{token_rows} token rows x {tokens_per_row:.1f} tokens")
    if gutters >= 1:
        positives.append(f"{gutters + 1} body columns")
    if vertical_rules >= 3 and vertical_regularity > 0.5:
        positives.append(f"{vertical_rules} vertical separators, regular pitch")
    reasons = positives + reasons

    if confidence >= threshold:
        decision = "table page"
    elif fragment:
        decision = "fragment (too small for a page)"
    elif not positives:
        decision = "no table structure"
    else:
        decision = "not a table page"
    reasons.append(decision)

    return TableGateDecision(
        is_table=confidence >= threshold, confidence=confidence, reasons=reasons, signals=signals
    )
