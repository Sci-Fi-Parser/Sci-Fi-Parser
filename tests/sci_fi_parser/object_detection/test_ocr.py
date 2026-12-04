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
def test_constructor_passes_an_engine_through(mock_paddleocr):
    config = {"providers": ["CPUExecutionProvider"]}

    Ocr(engine="onnxruntime", engine_config=config)

    kwargs = mock_paddleocr.call_args.kwargs
    assert kwargs["engine"] == "onnxruntime"
    assert kwargs["engine_config"] == config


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
    # The 200x200 image is read enlarged 3x, so the diagonal pass sees 600x600; rotated by
    # 45 degrees that is 848x848 with the same centre, so a level token at (424, 424) maps
    # back to a diagonal one at (100, 100) in the original image.
    rotated = MagicMock()
    rotated.get.side_effect = lambda k: {
        "rec_texts": ["Guatemala", "slanted", "70"],
        "rec_scores": [0.97, 0.95, 0.9],
        "rec_polys": [
            [[333, 439], [333, 409], [513, 409], [513, 439]],  # short side listed first
            [[60, 60], [180, 180], [165, 195], [45, 75]],
            [[90, 360], [120, 360], [120, 390], [90, 390]],  # near-square: its angle is meaningless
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


def _read_line(text, words, ink_columns, word_columns=None):
    """OCR tokens for one 10 px tall line of black word blocks, on an image too big to enlarge."""
    image = np.full((200, 1300, 3), 255, np.uint8)
    for left, right in ink_columns:
        image[50:60, left:right] = 0
    line = MagicMock()
    line.get.side_effect = lambda k: {
        "rec_texts": [text],
        "rec_scores": [0.95],
        "rec_boxes": [[ink_columns[0][0] - 2, 48, ink_columns[-1][1] + 2, 62]],
        "text_word": [words],
        "text_word_boxes": [np.array([[left, 48, right, 62] for left, right in word_columns or ink_columns])],
    }.get(k)
    with patch("sci_fi_parser.object_detection.ocr.PaddleOCR") as mock_paddleocr_cls:
        mock_paddleocr_cls.return_value.predict.side_effect = [[line], [], []]
        ocr = Ocr()
        ocr.read_image(image)
        return ocr.run_ocr().tokens


def test_line_of_neighbouring_labels_is_split_at_its_wide_gaps():
    tokens = _read_line(
        "West End Tuesday Friday",
        ["West", "End", "Tuesday", "Friday"],
        [(10, 40), (44, 70), (100, 150), (180, 220)],
    )

    assert [token.original_text for token in tokens] == ["West End", "Tuesday", "Friday"]
    assert [(token.box.left, token.box.right) for token in tokens] == [(10, 70), (100, 150), (180, 220)]


def test_line_with_ordinary_word_spaces_stays_whole():
    tokens = _read_line(
        "Day of the week", ["Day", "of", "the", "week"], [(10, 30), (34, 44), (48, 68), (72, 100)]
    )

    assert [token.original_text for token in tokens] == ["Day of the week"]


def test_evenly_spaced_labels_are_split_at_gaps_narrower_than_any_label_gap():
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    # Three 6 px letters a label, 5 px between labels: under the fixed gap on this 10 px line.
    lefts = [10 + 29 * index for index in range(6)]
    letters = [(left + offset, left + offset + 6) for left in lefts for offset in (0, 9, 18)]

    tokens = _read_line(" ".join(months), months, letters, [(left, left + 24) for left in lefts])

    assert [token.original_text for token in tokens] == months
    assert [(token.box.left, token.box.right) for token in tokens] == [
        (float(left), float(left + 24)) for left in lefts
    ]


def test_unevenly_spaced_words_with_narrow_gaps_stay_whole():
    words = ["a", "very", "uneven", "phrase", "of", "many", "words"]
    columns = [(10, 16), (22, 50), (56, 100), (106, 150), (156, 168), (174, 200), (206, 244)]
    tokens = _read_line(" ".join(words), words, columns)

    assert [token.original_text for token in tokens] == [" ".join(words)]


def test_a_few_evenly_spaced_words_stay_whole():
    words = ["West", "Olympic", "Gold", "Medals"]
    lefts = [10 + 29 * index for index in range(4)]
    letters = [(left + offset, left + offset + 6) for left in lefts for offset in (0, 9, 18)]

    tokens = _read_line(" ".join(words), words, letters, [(left, left + 24) for left in lefts])

    assert [token.original_text for token in tokens] == [" ".join(words)]


def test_evenly_spaced_characters_of_a_label_row_are_not_cut_apart():
    # Letters within a label are evenly spaced too; only the coarser cut is a label row.
    columns = [(left + offset, left + offset + 6) for left in (10, 70, 130, 190) for offset in (0, 8, 16, 24)]
    words = ["abcd", "efgh", "ijkl", "mnop"]
    tokens = _read_line(" ".join(words), words, columns, [(10 + 60 * i, 40 + 60 * i) for i in range(4)])

    assert [token.original_text for token in tokens] == words


def test_numbers_run_together_in_a_row_of_numbers_are_cut_by_digit_count():
    tokens = _read_line(
        "50 100150 200",
        ["50", "100150", "200"],
        [(10, 22), (40, 95), (110, 130)],
    )

    assert [token.original_text for token in tokens] == ["50", "100", "150", "200"]
    assert (tokens[1].box.left, tokens[1].box.right) == (40.0, 67.5)


def test_run_of_years_is_cut_into_years():
    tokens = _read_line("199019911992", ["199019911992"], [(10, 130)])

    assert [token.original_text for token in tokens] == ["1990", "1991", "1992"]


def test_long_number_alone_is_not_a_run_of_years():
    tokens = _read_line("1234567890", ["1234567890"], [(10, 130)])

    assert [token.original_text for token in tokens] == ["1234567890"]


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_run_ocr_prefers_the_enlarged_read_when_it_splits_a_line(mock_paddleocr_cls):
    native = MagicMock()
    native.get.side_effect = lambda k: {
        "rec_texts": ["Far left Left"],
        "rec_scores": [0.99],
        "rec_boxes": [[10, 10, 90, 20]],
    }.get(k)
    enlarged = MagicMock()
    enlarged.get.side_effect = lambda k: {
        "rec_texts": ["Far left", "Left"],
        "rec_scores": [0.9, 0.9],
        "rec_boxes": [[30, 30, 130, 60], [190, 30, 270, 60]],
    }.get(k)
    mock_paddleocr_cls.return_value.predict.side_effect = [[native], [enlarged], []]

    ocr = Ocr()
    ocr.read_image(np.full((200, 200, 3), 255, np.uint8))

    assert [token.original_text for token in ocr.run_ocr().tokens] == ["Far left", "Left"]


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_run_ocr_rereads_vertical_labels_when_there_is_tall_text(mock_paddleocr_cls):
    upright = MagicMock()
    upright.get.side_effect = lambda k: {
        "rec_texts": ["18-0861", "1669", "1668"],
        "rec_scores": [0.99, 0.99, 0.99],
        "rec_boxes": [[100, 300, 112, 360], [130, 300, 142, 360], [160, 300, 172, 360]],
    }.get(k)
    # Text level in the pass rotated 90 degrees clockwise: x' = H - y, y' = x.
    vertical = MagicMock()
    polygons = [
        np.array([[1300 - bottom, x], [1300 - top, x], [1300 - top, x + 12], [1300 - bottom, x + 12]], float)
        for x, top, bottom in ((100, 300, 360), (130, 300, 360), (160, 300, 360))
    ]
    vertical.get.side_effect = lambda k: {
        "rec_texts": ["1980-81", "1999", "1998"],
        "rec_scores": [1.0, 1.0, 1.0],
        "rec_polys": polygons,
    }.get(k)
    mock_paddleocr_cls.return_value.predict.side_effect = [[upright], [], [vertical]]

    ocr = Ocr()
    ocr.read_image(np.full((1300, 1300, 3), 255, np.uint8))

    assert sorted(token.original_text for token in ocr.run_ocr().tokens) == ["1980-81", "1998", "1999"]


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_vertical_value_axis_read_as_one_line_is_split(mock_paddleocr_cls):
    upright = MagicMock()
    upright.get.side_effect = lambda k: {
        "rec_texts": ["a", "b", "c"],
        "rec_scores": [0.5, 0.5, 0.5],
        "rec_boxes": [[100, 300, 112, 360], [100, 400, 112, 460], [100, 500, 112, 560]],
    }.get(k)
    vertical = MagicMock()
    vertical.get.side_effect = lambda k: {
        "rec_texts": [".46 .48"],
        "rec_scores": [1.0],
        "rec_polys": [np.array([[700, 100.0], [900, 100], [900, 112], [700, 112]])],
        "text_word": [[".46", " ", ".48"]],
        "text_word_boxes": [np.array([[700, 100, 760, 112], [760, 100, 800, 112], [800, 100, 900, 112]])],
    }.get(k)
    mock_paddleocr_cls.return_value.predict.side_effect = [[upright], [], [vertical]]

    ocr = Ocr()
    ocr.read_image(np.full((1300, 1300, 3), 255, np.uint8))

    assert [token.original_text for token in ocr.run_ocr().tokens if token.original_text.startswith(".")] == [
        ".46",
        ".48",
    ]


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_run_ocr_skips_the_vertical_pass_for_a_lone_rotated_title(mock_paddleocr_cls):
    upright = MagicMock()
    upright.get.side_effect = lambda k: {
        "rec_texts": ["Percent"],
        "rec_scores": [0.99],
        "rec_boxes": [[100, 300, 112, 360]],
    }.get(k)
    mock_paddleocr_cls.return_value.predict.side_effect = [[upright], []]

    ocr = Ocr()
    ocr.read_image(np.full((1300, 1300, 3), 255, np.uint8))
    ocr.run_ocr()

    assert mock_paddleocr_cls.return_value.predict.call_count == 2


def test_run_together_labels_are_shared_out_by_ink_width():
    tokens = _read_line("192019301947", ["192019301947"], [(10, 40), (70, 100), (130, 160)], [(10, 160)])

    assert [token.original_text for token in tokens] == ["1920", "1930", "1947"]


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_constructor_with_det_model_dir_passes_name_from_exported_config(mock_paddleocr, tmp_path):
    model_dir = tmp_path / "chart_det_pilot"
    model_dir.mkdir()
    (model_dir / "inference.yml").write_text("Global:\n  model_name: chart_det_pilot\n", encoding="utf-8")

    Ocr(det_model_dir=model_dir)

    mock_paddleocr.assert_called_once_with(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="en",
        return_word_box=True,
        text_detection_model_name="chart_det_pilot",
        text_detection_model_dir=str(model_dir),
    )


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_constructor_with_unclip_ratio_passes_it_to_paddle(mock_paddleocr):
    Ocr(det_unclip_ratio=2.4)
    kwargs = mock_paddleocr.call_args.kwargs
    assert kwargs["text_det_unclip_ratio"] == 2.4
    assert "text_detection_model_dir" not in kwargs


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_constructor_with_rec_model_dir_passes_name_from_exported_config(mock_paddleocr, tmp_path):
    model_dir = tmp_path / "chart_rec_tuned"
    model_dir.mkdir()
    (model_dir / "inference.yml").write_text("Global:\n  model_name: PP-OCRv6_medium_rec\n", encoding="utf-8")

    Ocr(rec_model_dir=model_dir)

    kwargs = mock_paddleocr.call_args.kwargs
    assert kwargs["text_recognition_model_name"] == "PP-OCRv6_medium_rec"
    assert kwargs["text_recognition_model_dir"] == str(model_dir)


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_constructor_without_det_model_dir_is_unchanged(mock_paddleocr, tmp_path):
    Ocr()
    kwargs = mock_paddleocr.call_args.kwargs
    assert "text_detection_model_dir" not in kwargs
    assert "text_detection_model_name" not in kwargs
    assert "text_det_unclip_ratio" not in kwargs
    assert "text_recognition_model_dir" not in kwargs


def test_rotate_image_round_trips_points():
    import cv2

    from sci_fi_parser.object_detection.ocr import _rotate_image

    image = np.zeros((200, 300, 3), dtype=np.uint8)
    rotated, inverse = _rotate_image(image, -45.0)
    points = np.array([[10.0, 20.0], [250.0, 180.0], [150.0, 90.0]])
    forward = cv2.invertAffineTransform(inverse)
    mapped = np.hstack([points, np.ones((len(points), 1))]) @ forward.T
    back = np.hstack([mapped, np.ones((len(mapped), 1))]) @ inverse.T
    np.testing.assert_allclose(back[:, :2], points, atol=1e-6)
    assert rotated.shape[0] > image.shape[0]  # canvas grows to fit the rotated image


@patch("sci_fi_parser.object_detection.ocr.PaddleOCR")
def test_rotated_pass_tokens_carry_their_polygon(mock_paddleocr_cls):
    upright = MagicMock()
    upright.get.side_effect = lambda k: {
        "rec_texts": ["1669", "1668", "1667"],
        "rec_scores": [0.99, 0.99, 0.99],
        "rec_boxes": [[100, 300, 112, 360], [130, 300, 142, 360], [160, 300, 172, 360]],
    }.get(k)
    # Text level in the pass rotated 90 degrees clockwise: x' = H - y, y' = x.
    vertical = MagicMock()
    polygon = np.array([[1300 - 360, 130], [1300 - 300, 130], [1300 - 300, 142], [1300 - 360, 142]], float)
    vertical.get.side_effect = lambda k: {
        "rec_texts": ["1999"],
        "rec_scores": [1.0],
        "rec_polys": [polygon],
    }.get(k)
    mock_paddleocr_cls.return_value.predict.side_effect = [[upright], [], [vertical]]

    ocr = Ocr()
    ocr.read_image(np.full((1300, 1300, 3), 255, np.uint8))
    tokens = ocr.run_ocr().tokens

    by_text = {token.original_text: token for token in tokens}
    rotated = by_text["1999"]
    assert rotated.polygon is not None
    # the polygon is stored mapped back to original image coordinates: x = y', y = H - x'
    expected = np.array([[y, 1300 - x] for x, y in polygon])
    np.testing.assert_allclose(np.array(rotated.polygon), expected, atol=1e-4)
    assert rotated.text_height is not None
    assert all(token.polygon is None for text, token in by_text.items() if text != "1999")
