"""Re-read OCR tokens from padded crops and keep the more confident read.

Why: a detector fine-tuned on hand labels that are tight to the ink emits tight
polygons. The recogniser was tuned on the stock detector's DB-unclip geometry, where a
crop holds a margin around the text, so on tight crops it drops or invents edge
characters ("1993" read as "21993", "Less than 2years" as "Lessthan").

The padding is applied at recognition time, not detection time, so it cannot merge
neighbouring labels: each side grows by at most half the blank run to the nearest other
token, and by no more than ``max_pad`` pixels. Each token is re-read from the padded
quad with the production crop routine, and the read with the higher confidence wins
(a read that only repeats the original text is a no-op).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sci_fi_parser.object_detection.models import OcrOutput, OcrToken
from sci_fi_parser.object_detection.normalization import normalize_text, parse_numeric_token

# Padding as a share of the token's text height, and its absolute bounds in pixels.
DEFAULT_PAD_RATIO = 0.35
DEFAULT_MIN_PAD = 1.0
DEFAULT_MAX_PAD = 8.0
# A padded read must beat the original confidence by this much to replace its text.
DEFAULT_MIN_GAIN = 0.0


def pipeline_cropper() -> Any:
    """The crop routine the installed paddlex OCR pipeline applies to detection quads."""

    from paddlex.inference.pipelines.components.common.crop_image_regions import (  # type: ignore[import-untyped]
        CropByPolys,
    )

    return CropByPolys(det_box_type="quad")


@dataclass(slots=True)
class RereadStats:
    """Bookkeeping for one chart's re-read."""

    tokens: int = 0
    reread: int = 0
    changed: int = 0
    changes: list[tuple[str, str, float, float]] = field(default_factory=list)


def token_quad(token: OcrToken) -> np.ndarray:
    """The token's oriented quad: its rotated-pass polygon when it has one, else its box."""

    if token.polygon is not None and len(token.polygon) == 4:
        return np.asarray(token.polygon, dtype=np.float64)
    box = token.box
    return np.array(
        [
            [box.left, box.top],
            [box.right, box.top],
            [box.right, box.bottom],
            [box.left, box.bottom],
        ],
        dtype=np.float64,
    )


def _expand_quad(quad: np.ndarray, pad: float) -> np.ndarray:
    """Grow a 4-point quad by ``pad`` pixels on every side, in the quad's own axes."""

    if pad <= 0:
        return quad
    centre = quad.mean(axis=0)
    along_x = quad[1] - quad[0]
    along_y = quad[3] - quad[0]
    unit_x = along_x / max(float(np.linalg.norm(along_x)), 1e-6)
    unit_y = along_y / max(float(np.linalg.norm(along_y)), 1e-6)
    expanded = []
    for point in quad:
        delta = point - centre
        dx = float(np.dot(delta, unit_x))
        dy = float(np.dot(delta, unit_y))
        shifted = centre + unit_x * (dx + np.sign(dx) * pad) + unit_y * (dy + np.sign(dy) * pad)
        expanded.append(shifted)
    return np.asarray(expanded, dtype=np.float64)


def _text_height(token: OcrToken) -> float:
    if token.text_height is not None and token.text_height > 0:
        return float(token.text_height)
    return max(token.box.height, 1.0)


def neighbour_limited_pad(token: OcrToken, others: list[OcrToken], pad: float) -> float:
    """``pad`` capped so the grown box stays clear of every other token's box.

    The cap is half the blank run to the nearest box on each side, so the padded crop
    never swallows a neighbouring label. Zero when the boxes already overlap.
    """

    if pad <= 0 or not others:
        return pad
    left, top, right, bottom = token.box.left, token.box.top, token.box.right, token.box.bottom
    limits = [pad, pad, pad, pad]
    for other in others:
        o_left, o_top = other.box.left, other.box.top
        o_right, o_bottom = other.box.right, other.box.bottom
        vertical_overlap = o_bottom > top and o_top < bottom
        horizontal_overlap = o_right > left and o_left < right
        if vertical_overlap:
            if o_right <= left:
                limits[0] = min(limits[0], (left - o_right) / 2.0)
            elif o_left >= right:
                limits[2] = min(limits[2], (o_left - right) / 2.0)
        if horizontal_overlap:
            if o_bottom <= top:
                limits[1] = min(limits[1], (top - o_bottom) / 2.0)
            elif o_top >= bottom:
                limits[3] = min(limits[3], (o_top - bottom) / 2.0)
    return max(0.0, min(limits))


def reread_tokens(
    output: OcrOutput,
    image: np.ndarray,
    *,
    rec_model: Any,
    cropper: Any,
    pad_ratio: float = DEFAULT_PAD_RATIO,
    min_pad: float = DEFAULT_MIN_PAD,
    max_pad: float = DEFAULT_MAX_PAD,
    min_gain: float = DEFAULT_MIN_GAIN,
) -> tuple[OcrOutput, RereadStats]:
    """Re-read every token from a padded crop; keep the more confident read.

    ``rec_model`` is the recogniser the production pipeline uses (callable on a list of
    BGR crops, with ``return_word_box=True``), ``cropper`` its own det-quad crop routine
    (``axes.pipeline_cropper()``). Tokens whose padded quad is no bigger than their own
    (a touching neighbour) are left alone.
    """

    stats = RereadStats(tokens=len(output.tokens))
    quads: list[np.ndarray] = []
    for token in output.tokens:
        quad = token_quad(token)
        others = [other for other in output.tokens if other.token_id != token.token_id]
        pad = neighbour_limited_pad(token, others, pad_ratio * _text_height(token))
        pad = min(max(pad, min_pad), max_pad)
        quads.append(_expand_quad(quad, pad))
    if not quads:
        return output, stats
    crops = cropper(image, quads)
    recognitions = list(rec_model(crops, return_word_box=True))
    if len(recognitions) != len(output.tokens):  # pragma: no cover - defensive
        return output, stats

    tokens: list[OcrToken] = []
    for token, recognition in zip(output.tokens, recognitions, strict=True):
        text = recognition["rec_text"]
        if isinstance(text, (list, tuple)):  # return_word_box=True: (text, words)
            text = text[0]
        text = str(text)
        score = float(recognition["rec_score"])
        stats.reread += 1
        if text and score > token.confidence + min_gain and text != token.original_text:
            stats.changed += 1
            stats.changes.append((token.original_text, text, token.confidence, score))
            tokens.append(
                token.model_copy(
                    update={
                        "original_text": text,
                        "normalized_text": normalize_text(text),
                        "confidence": max(0.0, min(1.0, score)),
                        "parsed_number": parse_numeric_token(normalize_text(text)),
                    }
                )
            )
        else:
            tokens.append(token)
    return OcrOutput(tokens=tokens), stats
