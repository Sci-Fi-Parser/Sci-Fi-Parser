from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from sci_fi_parser.object_detection.ocr import Ocr


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_constructor_passes_expected_kwargs(mock_paddleocr):
    Ocr("some/path.png")
    mock_paddleocr.assert_called_once_with(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="en",
        return_word_box=True,
    )


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_run_ocr_splits_merged_numeric_line_into_words(mock_paddleocr_cls):
    fake_result = MagicMock()
    fake_result.get.side_effect = lambda k: {
        "rec_texts": ["2000 2001 2002", "United Kingdom"],
        "rec_scores": [0.95, 0.9],
        "rec_boxes": [[0, 50, 60, 60], [0, 70, 60, 80]],
        "text_word": [["2000", " ", "2001", " ", "2002"], ["United", " ", "Kingdom"]],
        "text_word_boxes": [
            [[0, 50, 16, 60], [17, 50, 20, 60], [21, 50, 38, 60], [39, 50, 42, 60], [43, 50, 60, 60]],
            [[0, 70, 25, 80], [26, 70, 29, 80], [30, 70, 60, 80]],
        ],
    }.get(k)
    mock_paddleocr_cls.return_value.predict.return_value = [fake_result]

    result = Ocr("some/path.png").run_ocr()

    assert [token.original_text for token in result.tokens] == ["2000", "2001", "2002", "United Kingdom"]
    assert [token.box.left for token in result.tokens] == [0.0, 21.0, 43.0, 0.0]
    assert all(token.confidence == 0.95 for token in result.tokens[:3])


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_run_ocr_returns_extracted(mock_paddleocr_cls):
    fake_result = MagicMock()
    fake_result.get.side_effect = lambda k: {
        "rec_texts": ["hello"],
        "rec_scores": [0.99],
        "rec_boxes": [[0, 0, 10, 10]],
    }.get(k)

    mock_paddleocr_cls.return_value.predict.return_value = [fake_result]

    ocr = Ocr("some/path.png")
    result = ocr.run_ocr()

    assert result.schema_version == "ocr-token-v1"
    assert len(result.tokens) == 1
    assert result.tokens[0].original_text == "hello"
    assert result.tokens[0].confidence == 0.99
    assert result.tokens[0].box.model_dump() == {
        "left": 0.0,
        "top": 0.0,
        "right": 10.0,
        "bottom": 10.0,
    }


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_read_image_works(_):
    ocr = Ocr()
    path = "some/path.png"
    ocr.read_image(path)

    assert ocr.input_data == path


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_run_ocr_combines_multiple_paddle_results(mock_paddleocr_cls):
    first = MagicMock()
    first.get.side_effect = lambda key: {
        "rec_texts": ["10"],
        "rec_scores": [0.9],
        "rec_boxes": [[8, 2, 2, 6]],
    }.get(key)
    second = MagicMock()
    second.get.side_effect = lambda key: {
        "rec_texts": ["20"],
        "rec_scores": [0.8],
        "rec_boxes": [[10, 12, 20, 18]],
    }.get(key)
    mock_paddleocr_cls.return_value.predict.return_value = [first, second]

    result = Ocr("some/path.png").run_ocr()

    assert [token.token_id for token in result.tokens] == ["ocr-0", "ocr-1"]
    assert [token.original_text for token in result.tokens] == ["10", "20"]
    assert result.tokens[0].box.left == 2


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_run_ocr_rereads_diagonal_labels_from_a_rotated_pass(mock_paddleocr_cls):
    upright = MagicMock()
    upright.get.side_effect = lambda k: {
        "rec_texts": ["100", "uaala"],
        "rec_scores": [0.99, 0.6],
        "rec_boxes": [[10, 10, 30, 20], [85, 90, 115, 110]],
    }.get(k)
    # The image is 200x200; rotated by 45 degrees it is 282x282 with the same centre,
    # so a level token at (141, 141) maps back to a diagonal one at (100, 100).
    rotated = MagicMock()
    rotated.get.side_effect = lambda k: {
        "rec_texts": ["Guatemala", "slanted", "70"],
        "rec_scores": [0.97, 0.95, 0.9],
        "rec_polys": [
            [[111, 146], [111, 136], [171, 136], [171, 146]],  # short side listed first
            [[20, 20], [60, 60], [55, 65], [15, 25]],
            [[30, 120], [40, 120], [40, 130], [30, 130]],  # near-square: its angle is meaningless
        ],
    }.get(k)
    mock_paddleocr_cls.return_value.predict.side_effect = [
        [upright],
        [],
        [rotated],
    ]  # enlarged read finds nothing

    ocr = Ocr()
    ocr.read_image(np.full((200, 200, 3), 255, np.uint8))
    result = ocr.run_ocr()

    assert [token.original_text for token in result.tokens] == ["100", "Guatemala"]
    guatemala = result.tokens[1]
    assert guatemala.box.center_x == pytest.approx(100, abs=1)
    assert guatemala.box.center_y == pytest.approx(100, abs=1)
    assert guatemala.box.width == pytest.approx(guatemala.box.height, abs=1)  # diagonal: square bounds


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_run_ocr_keeps_the_more_confident_of_native_and_enlarged_reads(mock_paddleocr_cls):
    native = MagicMock()
    native.get.side_effect = lambda k: {
        "rec_texts": ["10", "5O"],
        "rec_scores": [0.95, 0.5],
        "rec_boxes": [[10, 10, 30, 20], [10, 40, 30, 50]],
    }.get(k)
    # A 200x200 image is read at 3x. The enlarged read is less sure of "10", fixes "5O",
    # and finds a "0" the native read missed.
    enlarged = MagicMock()
    enlarged.get.side_effect = lambda k: {
        "rec_texts": ["1O", "50", "0"],
        "rec_scores": [0.9, 0.97, 0.9],
        "rec_boxes": [[30, 30, 90, 60], [30, 120, 90, 150], [60, 210, 75, 240]],
    }.get(k)
    mock_paddleocr_cls.return_value.predict.side_effect = [[native], [enlarged], []]

    ocr = Ocr()
    ocr.read_image(np.full((200, 200, 3), 255, np.uint8))
    result = ocr.run_ocr()

    assert [token.original_text for token in result.tokens] == ["10", "50", "0"]
    assert result.tokens[2].box.model_dump() == {"left": 20.0, "top": 70.0, "right": 25.0, "bottom": 80.0}


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_run_ocr_keeps_separate_numbers_over_a_confident_run_together_read(mock_paddleocr_cls):
    native = MagicMock()
    native.get.side_effect = lambda k: {
        "rec_texts": ["1990", "1992"],
        "rec_scores": [0.9, 0.9],
        "rec_boxes": [[10, 10, 30, 20], [40, 10, 60, 20]],
    }.get(k)
    enlarged = MagicMock()
    enlarged.get.side_effect = lambda k: {
        "rec_texts": ["19901992"],
        "rec_scores": [0.99],
        "rec_boxes": [[30, 30, 180, 60]],
    }.get(k)
    mock_paddleocr_cls.return_value.predict.side_effect = [[native], [enlarged], []]

    ocr = Ocr()
    ocr.read_image(np.full((200, 200, 3), 255, np.uint8))

    assert [token.original_text for token in ocr.run_ocr().tokens] == ["1990", "1992"]
