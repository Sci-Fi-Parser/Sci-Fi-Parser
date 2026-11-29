from __future__ import annotations

import numpy as np
import pytest

from sci_fi_parser.benchmark import rec_reread
from sci_fi_parser.object_detection.models import OcrOutput
from sci_fi_parser.object_detection.normalization import normalize_ocr_output


def _token(box: list[float], text: str = "1993", confidence: float = 0.7):
    return normalize_ocr_output([text], [confidence], [box]).tokens[0]


def _cropper(image, quads):
    return [np.zeros((8, 8, 3), dtype=np.uint8) for _ in quads]


def _recogniser(reads):
    def call(crops, return_word_box=False):
        return [{"rec_text": text, "rec_score": score} for text, score in reads]

    return call


def test_expand_quad_grows_an_upright_quad_on_every_side():
    quad = np.array([[10.0, 20.0], [20.0, 20.0], [20.0, 24.0], [10.0, 24.0]])
    grown = rec_reread._expand_quad(quad, 2.0)
    assert grown.min(axis=0).tolist() == pytest.approx([8.0, 18.0])
    assert grown.max(axis=0).tolist() == pytest.approx([22.0, 26.0])


def test_expand_quad_keeps_a_rotated_quad_square_and_centred():
    quad = np.array([[0.0, 0.0], [10.0, 10.0], [6.0, 14.0], [-4.0, 4.0]])
    grown = rec_reread._expand_quad(quad, 2.0)
    assert grown.mean(axis=0) == pytest.approx(quad.mean(axis=0))
    assert np.linalg.norm(grown[1] - grown[0]) == pytest.approx(np.linalg.norm(quad[1] - quad[0]) + 4.0)


def test_neighbour_limited_pad_caps_at_half_the_blank_run():
    token = _token([0.0, 0.0, 10.0, 10.0])
    neighbour = _token([16.0, 0.0, 26.0, 10.0])
    assert rec_reread.neighbour_limited_pad(token, [neighbour], 5.0) == pytest.approx(3.0)
    close = _token([12.0, 0.0, 22.0, 10.0])
    assert rec_reread.neighbour_limited_pad(token, [close], 5.0) == pytest.approx(1.0)


def test_neighbour_limited_pad_is_zero_for_touching_boxes():
    token = _token([0.0, 0.0, 10.0, 10.0])
    touching = _token([10.0, 0.0, 20.0, 10.0])
    assert rec_reread.neighbour_limited_pad(token, [touching], 4.0) == 0.0


def test_reread_keeps_the_more_confident_read():
    output = normalize_ocr_output(["21993"], [0.70], [[0.0, 0.0, 40.0, 10.0]])
    refined, stats = rec_reread.reread_tokens(
        output,
        np.zeros((20, 60, 3), dtype=np.uint8),
        rec_model=_recogniser([("1993", 0.95)]),
        cropper=_cropper,
    )
    assert refined.tokens[0].original_text == "1993"
    assert refined.tokens[0].confidence == pytest.approx(0.95)
    assert refined.tokens[0].normalized_text == "1993"
    assert stats.changed == 1
    assert stats.changes == [("21993", "1993", 0.70, 0.95)]


def test_reread_ignores_a_less_confident_or_identical_read():
    output = normalize_ocr_output(
        ["1993", "Jan"], [0.90, 0.60], [[0.0, 0.0, 40.0, 10.0], [50.0, 0.0, 90.0, 10.0]]
    )
    refined, stats = rec_reread.reread_tokens(
        output,
        np.zeros((20, 100, 3), dtype=np.uint8),
        rec_model=_recogniser([("21993", 0.50), ("Jan", 0.60)]),
        cropper=_cropper,
    )
    assert [token.original_text for token in refined.tokens] == ["1993", "Jan"]
    assert stats.changed == 0


def test_reread_respects_the_confidence_margin():
    output = normalize_ocr_output(["21993"], [0.90], [[0.0, 0.0, 40.0, 10.0]])
    refined, stats = rec_reread.reread_tokens(
        output,
        np.zeros((20, 60, 3), dtype=np.uint8),
        rec_model=_recogniser([("1993", 0.92)]),
        cropper=_cropper,
        min_gain=0.05,
    )
    assert refined.tokens[0].original_text == "21993"
    assert stats.changed == 0


def test_reread_rebuilds_the_parsed_number():
    output = normalize_ocr_output(["1,993"], [0.60], [[0.0, 0.0, 40.0, 10.0]])
    refined, _ = rec_reread.reread_tokens(
        output,
        np.zeros((20, 60, 3), dtype=np.uint8),
        rec_model=_recogniser([("2,993", 0.99)]),
        cropper=_cropper,
    )
    token = refined.tokens[0]
    assert token.parsed_number is not None and token.parsed_number.value == 2993.0


def test_reread_uses_the_rotated_pass_polygon_when_present():
    output = normalize_ocr_output(["A"], [0.5], [[0.0, 0.0, 10.0, 10.0]])
    output.tokens[0].polygon = [[0.0, 0.0], [10.0, 10.0], [6.0, 14.0], [-4.0, 4.0]]
    seen: list[np.ndarray] = []

    def cropper(image, quads):
        seen.extend(quads)
        return [np.zeros((8, 8, 3), dtype=np.uint8) for _ in quads]

    rec_reread.reread_tokens(
        output,
        np.zeros((20, 20, 3), dtype=np.uint8),
        rec_model=_recogniser([("A", 0.5)]),
        cropper=cropper,
    )
    assert np.asarray(seen[0]).shape == (4, 2)
    # the padded quad grew along the diagonal, not into an axis-aligned box
    assert np.linalg.norm(np.asarray(seen[0])[1] - np.asarray(seen[0])[0]) > np.linalg.norm(
        np.array([10.0, 10.0])
    )


def test_reread_of_an_empty_output_is_a_no_op():
    refined, stats = rec_reread.reread_tokens(
        OcrOutput(tokens=[]),
        np.zeros((4, 4, 3), dtype=np.uint8),
        rec_model=_recogniser([]),
        cropper=_cropper,
    )
    assert refined.tokens == []
    assert stats.tokens == 0
