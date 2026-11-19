"""Trace the plotted line series inside a detected plot area.

Method, measured on the dev split of the real Benetech line charts (204 charts,
all single-series, with every data point sitting on an x-tick):

1. Inside the plot box, ink is whatever differs from the box's own median brightness
   (so shaded and dark plots work). Ink that is not a drawn line belongs to the series.
   Rows or columns covering most of the box are gridlines and spines, so they are cut;
   where the series crosses a cut, the cut's own ink touching the series ink is given
   back (up to three pixel layers), so a crossing does not split the series. Measured
   on dev: +4.5 points of charts with every label read.
   Components lying almost entirely inside OCR text boxes, and no taller than that
   text, are text and never seed or join the chain (+3 points); boxes big in both
   directions are OCR misreads of the chart itself and do not count.
   A plot edge placed only at a label's centre (no spine) is widened by 12 px for the
   trace, since the last data point sits on that label (+1 point of charts exact).
2. Remaining ink forms components. The series is the chain: pieces link when their
   ends sit within a few pixels of each other (solid lines become one component,
   dashed lines a row of them). Stray text never links because its height breaks
   the chain.
3. When direct links run out, a walker follows raw ink (gridline rows back in) from
   the open seam at the expected continuation height, and the walked columns are
   kept only if the walk lands on the next unused piece. A free-running walk would
   lock onto a gridline and drag the trace flat, so unlanded walks are discarded.
4. Gaps of at most ten columns between traced columns are interpolated.

The trace is one y per column, ``LineTrace``; values come from the axis scales.
"""

from __future__ import annotations

from typing import TypedDict

import cv2
import numpy as np

from ..models import LineTrace, OcrOutput, PlotRegion


class _Piece(TypedDict):
    pixels: np.ndarray
    x0: int
    x1: int
    area: int
    used: bool


# Ink is anything clearly darker than the image's background brightness.
_INK_BACKGROUND_MIN = 20.0
_INK_BACKGROUND_SHARE = 0.10
# A row or column of ink covering this share of the box is a gridline, not data.
_GRID_SHARE = 0.85
# Ink components smaller than this are specks and JPEG noise.
_PIECE_MIN_AREA = 25
# Solid or dashed pieces chain when their seam faces sit this close.
_LINK_X = 26.0
_LINK_Y = 15.0
# After the walker, the last resort bridges an ink-free gap of up to this many
# columns if the two heights agree to within a plausible slope.
_BRIDGE_X = 64.0
_BRIDGE_SLOPE = 0.35
# The walker accepts ink this far from its expected height, jumps short holes,
# and only trusts a walk that lands within this many pixels of the piece's height.
_WALK_LOOK = 4.0
_WALK_HOLE = 5
_WALK_MAX = 200
_LAND_TOL = 12.0
# Gaps of at most this many columns between traced columns are interpolated.
_FILL_MAX_GAP = 10
_TRACE_MIN_COLUMNS = 3
# A piece with this share of its pixels inside text boxes, and no taller, is text.
_TEXT_INSIDE = 0.8
_TICK_EDGE_MARGIN = 12
# A gridline cut is bridged through at most this many pixel layers.
_BRIDGE_LAYERS = 3
_TEXT_MAX_THICKNESS = 3.0


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    """Pixels that differ clearly from the plot's own background (its median brightness)."""

    background = float(np.median(gray))
    return np.abs(gray.astype(float) - background) > max(
        _INK_BACKGROUND_MIN, _INK_BACKGROUND_SHARE * background
    )


def _components(mask: np.ndarray, min_area: int) -> list[_Piece]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    components: list[_Piece] = []
    for index in range(1, count):
        left, _, width, _, area = stats[index]
        if area >= min_area:
            components.append(
                {
                    "pixels": labels == index,
                    "x0": int(left),
                    "x1": int(left + width - 1),
                    "area": int(area),
                    "used": False,
                }
            )
    return components


def _bridge_cuts(
    raw: np.ndarray, keep: np.ndarray, cut_rows: np.ndarray, cut_columns: np.ndarray
) -> np.ndarray:
    """Give back the ink of a cut gridline row or column that touches the series ink beside it.

    A series crossing a gridline is split in two by the cut; the ink of the gridline's own
    pixels under the crossing joins the halves, a pixel layer at a time.
    """

    cut = np.zeros(raw.shape, dtype=bool)
    cut[cut_rows, :] = True
    cut[:, cut_columns] = True
    bridged = keep.copy()
    for _ in range(_BRIDGE_LAYERS):
        grown = bridged.copy()
        grown[1:] |= bridged[:-1]
        grown[:-1] |= bridged[1:]
        grown[:, 1:] |= bridged[:, :-1]
        grown[:, :-1] |= bridged[:, 1:]
        bridged |= grown & cut & raw
    return bridged


def _is_text(piece: _Piece, text: np.ndarray, heights: np.ndarray) -> bool:
    """A piece lying almost entirely inside OCR text boxes, no taller than that text."""

    rows = np.flatnonzero(piece["pixels"].any(axis=1))
    inside = float((piece["pixels"] & text).sum()) / piece["area"]
    return inside >= _TEXT_INSIDE and rows[-1] - rows[0] + 1 <= heights[piece["pixels"] & text].max(initial=0)


def _edge_y(piece: _Piece, side: str) -> float:
    """Median traced height of a piece at its left or right edge column."""

    columns = np.flatnonzero(piece["pixels"].any(axis=0))
    column = columns[0] if side == "left" else columns[-1]
    return float(np.median(np.flatnonzero(piece["pixels"][:, column])))


def _column_y(mask: np.ndarray, x: int, around: float, look: float) -> float | None:
    rows = np.flatnonzero(mask[:, x])
    if rows.size == 0:
        return None
    rows = rows[np.abs(rows - around) <= look]
    if rows.size == 0:
        return None
    return float(np.median(rows))


class _Walker:
    """Follows series ink across gaps; a walk is kept only when it lands on a piece."""

    def __init__(self, raw: np.ndarray, keep: np.ndarray, pieces: list[_Piece]):
        self.raw = raw
        self.keep = keep
        self.pieces = pieces

    def _piece_at(self, x: int) -> _Piece | None:
        for piece in self.pieces:
            if piece["used"]:
                continue
            if piece["x0"] <= x <= piece["x1"]:  # type: ignore[operator]
                return piece
        return None

    def walk(self, x: int, y: float, direction: int) -> tuple[dict[int, float], _Piece | None]:
        """Walked columns and the piece landed on; a walk with no landing is discarded."""

        walked: dict[int, float] = {}
        holes = 0
        for _ in range(_WALK_MAX):
            x += direction
            if not 0 <= x < self.raw.shape[1]:
                break
            hit = self._piece_at(x)
            if hit is not None:
                rows = np.flatnonzero(hit["pixels"][:, x])
                if rows.size and abs(float(np.median(rows)) - y) <= _LAND_TOL:
                    return walked, hit
                return {}, None
            near = _column_y(self.raw, x, y, _WALK_LOOK)
            if near is None:
                holes += 1
                if holes > _WALK_HOLE:
                    return {}, None
                continue
            holes = 0
            walked[x] = near
            y = near
        return {}, None


def trace_line_series(
    image: np.ndarray, region: PlotRegion, ocr: OcrOutput | None = None
) -> LineTrace | None:
    """Trace the series inside ``region``'s plot box, or ``None`` with nothing usable.

    Needs the plot area from step 2; the result's columns are absolute image pixels.
    """

    height, width = image.shape[:2]
    box = region.box
    # an edge placed only at a label's centre (no spine) lies inside the last data point's ink
    left_margin = _TICK_EDGE_MARGIN if region.edge_sources.get("left") == "tick" else 0
    right_margin = _TICK_EDGE_MARGIN if region.edge_sources.get("right") == "tick" else 0
    left = max(int(round(box.left)) - left_margin, 0)
    right = min(int(round(box.right)) + right_margin, width)
    top = max(int(round(box.top)), 0)
    bottom = min(int(round(box.bottom)), height)
    if right - left < 8 or bottom - top < 8:
        return None
    gray = image if image.ndim == 2 else cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    raw = _ink_mask(gray[top:bottom, left:right])
    row_share = raw.mean(axis=1)
    column_share = raw.mean(axis=0)
    keep = raw.copy()
    keep[row_share > _GRID_SHARE, :] = False
    keep[:, column_share > _GRID_SHARE] = False
    keep = _bridge_cuts(raw, keep, row_share > _GRID_SHARE, column_share > _GRID_SHARE)
    pieces = _components(keep, _PIECE_MIN_AREA)
    if ocr is not None:
        text = np.zeros(raw.shape, dtype=bool)
        heights = np.zeros(raw.shape)
        typical = float(np.median([token.box.height for token in ocr.tokens])) if ocr.tokens else 0.0
        for token in ocr.tokens:
            # a box big in both directions is a misread of the chart itself, not text
            if min(token.box.width, token.box.height) > _TEXT_MAX_THICKNESS * typical:
                continue
            first_row, last_row = (
                max(int(token.box.top) - top, 0),
                max(int(np.ceil(token.box.bottom)) - top, 0),
            )
            first_col, last_col = (
                max(int(token.box.left) - left, 0),
                max(int(np.ceil(token.box.right)) - left, 0),
            )
            text[first_row:last_row, first_col:last_col] = True
            heights[first_row:last_row, first_col:last_col] = np.maximum(
                heights[first_row:last_row, first_col:last_col], token.box.height
            )
        pieces = [piece for piece in pieces if not _is_text(piece, text, heights)]
    if not pieces:
        # A flat run of series lying on a gridline was cut with its row; let rows
        # back in and find it again, but drop anything that is just the frame: a
        # band spanning nearly the whole box from its very edge is a spine.
        keep = raw.copy()
        keep[:, column_share > _GRID_SHARE] = False
        pieces = _components(keep, _PIECE_MIN_AREA)
        pieces = [
            piece
            for piece in pieces
            if not (piece["x1"] - piece["x0"] >= 0.95 * keep.shape[1] and piece["x0"] <= 1)
        ]
    if not pieces:
        return None

    # seed on x reach first: a series spans far more columns than a text blob or a dash
    seed = max(pieces, key=lambda piece: (piece["x1"] - piece["x0"], piece["area"]))
    chain = [seed]
    seed["used"] = True
    walker = _Walker(raw, keep, pieces)
    walked_columns: dict[int, float] = {}

    def extend(direction: int) -> None:
        while True:
            current = chain[0] if direction < 0 else chain[-1]
            edge = "left" if direction < 0 else "right"
            x_edge = current["x0"] if direction < 0 else current["x1"]
            y_edge = _edge_y(current, edge)
            # 1) a piece whose seam lines up, within a short gap
            linked = None
            for piece in pieces:
                if piece["used"]:
                    continue
                gap = (x_edge - piece["x1"]) if direction < 0 else (piece["x0"] - x_edge)
                if not 0 <= gap <= _LINK_X:
                    continue
                far = _edge_y(piece, "right" if direction < 0 else "left")
                if abs(far - y_edge) <= _LINK_Y and (
                    linked is None
                    or ((piece["x1"] > linked["x1"]) if direction < 0 else (piece["x0"] < linked["x0"]))
                ):
                    linked = piece
            if linked is not None:
                linked["used"] = True
                chain.insert(0, linked) if direction < 0 else chain.append(linked)
                continue
            # 2) walk across raw ink, keeping the walked columns only on landing
            walked, landed = walker.walk(int(x_edge), y_edge, direction)
            if landed is not None:
                for wx, wy in walked.items():
                    walked_columns[wx] = wy
                landed["used"] = True
                chain.insert(0, landed) if direction < 0 else chain.append(landed)
                continue
            # 3) bridge an ink-free gap when the heights agree to within a plausible slope
            bridged = None
            for piece in pieces:
                if piece["used"]:
                    continue
                gap = (x_edge - piece["x1"]) if direction < 0 else (piece["x0"] - x_edge)
                if not 0 < gap <= _BRIDGE_X:
                    continue
                far = _edge_y(piece, "right" if direction < 0 else "left")
                if abs(far - y_edge) <= _LINK_Y + _BRIDGE_SLOPE * gap and (
                    bridged is None
                    or ((piece["x1"] > bridged["x1"]) if direction < 0 else (piece["x0"] < bridged["x0"]))
                ):
                    bridged = piece
            if bridged is None:
                return
            bridged["used"] = True
            chain.insert(0, bridged) if direction < 0 else chain.append(bridged)

    extend(-1)
    extend(+1)

    observed: dict[int, float] = {}
    kinds: dict[int, str] = {}
    for piece in chain:
        for x in np.flatnonzero(piece["pixels"].any(axis=0)):
            observed[int(x)] = float(np.median(np.flatnonzero(piece["pixels"][:, x])))
            kinds[int(x)] = "piece"
    for x, y in walked_columns.items():
        if x not in observed:
            observed[x] = y
            kinds[x] = "walk"
    if len(observed) < _TRACE_MIN_COLUMNS:
        return None
    trace = dict(observed)
    columns = sorted(observed)
    for start, end in zip(columns, columns[1:], strict=False):
        if 1 < end - start <= _FILL_MAX_GAP:
            for x in range(start + 1, end):
                share = (x - start) / (end - start)
                trace[x] = observed[start] * (1 - share) + observed[end] * share
                kinds[x] = "fill"
    span = columns[-1] - columns[0] + 1
    confidence = sum(kind != "fill" for kind in kinds.values()) / span
    return LineTrace(
        y_by_column={str(int(x) + left): y + top for x, y in trace.items()},
        kind_by_column={str(int(x) + left): kinds[x] for x in trace},
        x_start=int(columns[0]) + left,
        x_end=int(columns[-1]) + left,
        pieces=len(chain),
        confidence=min(max(confidence, 0.0), 1.0),
    )
