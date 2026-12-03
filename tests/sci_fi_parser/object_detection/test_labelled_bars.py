import numpy as np

from sci_fi_parser.object_detection.computer_vision.labelled_bars import read_labelled_bars
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

_ROWS = [("Technology", 40.0), ("Financials", 25.0), ("Health Care", 20.0), ("Energy", 10.0), ("Cash", 5.0)]


def _chart(rows=_ROWS, *, pixels_per_point=6.0, lengths=None):
    """Rows of label, bar and percentage; ``lengths`` overrides a bar's drawn length."""

    image = np.full((60 + 40 * len(rows), 640, 3), 255, np.uint8)
    texts = []
    for index, (label, value) in enumerate(rows):
        y = 40 + 40 * index
        length = int((lengths or {}).get(label, pixels_per_point * value))
        image[y - 8 : y + 8, 160 : 160 + length] = (90, 70, 10)
        texts.append((label, [20, y - 7, 140, y + 7]))
        texts.append((f"{value}%", [170 + length, y - 7, 215 + length, y + 7]))
    ocr = normalize_ocr_output([text for text, _ in texts], [0.99] * len(texts), [box for _, box in texts])
    return image, ocr


def test_rows_are_read_with_their_printed_values_and_verified_by_bar_length():
    chart = read_labelled_bars(*_chart())
    assert [(bar.label, bar.value) for bar in chart.bars] == _ROWS
    assert chart.verified and chart.agreement == 1.0
    assert chart.bars[0].length == 240.0


def test_a_value_that_does_not_fit_its_bar_leaves_the_chart_unverified():
    chart = read_labelled_bars(*_chart(lengths={"Financials": 60, "Energy": 200}))
    assert not chart.verified and chart.agreement == 0.6


def test_a_chart_without_rows_of_label_and_percentage_is_not_read():
    image = np.full((200, 400, 3), 255, np.uint8)
    ocr = normalize_ocr_output(
        ["2019", "2020", "50%"], [0.99] * 3, [[60, 180, 90, 194], [160, 180, 190, 194], [10, 40, 40, 54]]
    )
    assert read_labelled_bars(image, ocr) is None


def _upright(columns, *, pixels_per_point=3.0, heights=None):
    """Bars standing on a baseline, each with its value above it and its label under it."""

    image = np.full((320, 100 + 110 * len(columns), 3), 255, np.uint8)
    texts = []
    for index, (label, value) in enumerate(columns):
        x = 100 + 110 * index
        height = int((heights or {}).get(label, pixels_per_point * max(value, 0)))
        image[260 - height : 260, x - 25 : x + 25] = (120, 120, 120)
        texts.append((f"{value}%", [x - 18, 240 - height, x + 18, 254 - height]))
        texts.append((label, [x - 40, 270, x + 40, 284]))
    ocr = normalize_ocr_output([text for text, _ in texts], [0.99] * len(texts), [box for _, box in texts])
    return image, ocr


def test_values_above_upright_bars_are_read_with_the_labels_under_them():
    columns = [("Long/Short", 58.4), ("Sector", 32.1), ("Money Market", 0.0), ("Other", 9.5)]
    chart = read_labelled_bars(*_upright(columns))
    assert chart.vertical and chart.verified
    assert [(bar.label, bar.value) for bar in chart.bars] == columns


def test_upright_bars_that_do_not_fit_their_values_are_not_read():
    columns = [("Long/Short", 58.4), ("Sector", 32.1), ("Other", 9.5)]
    assert read_labelled_bars(*_upright(columns, heights={"Sector": 20, "Other": 150})) is None


def _bar_then_value(rows, *, pixels_per_point=3.0, lengths=None, wrap=None):
    """Bars from the left edge, each followed by one token "value% label" (fund weightings)."""

    image = np.full((40 + 24 * len(rows), 420, 3), 255, np.uint8)
    texts, boxes = [], []
    for index, (label, value) in enumerate(rows):
        top = 20 + 24 * index
        length = int(round(lengths[index] if lengths else value * pixels_per_point))
        image[top : top + 12, 2 : 2 + length] = (120, 80, 20)
        texts.append(f"{value}% {label}")
        boxes.append([length + 8.0, top - 1.0, length + 150.0, top + 13.0])
        if wrap and label in wrap:
            texts.append(wrap[label])
            boxes.append([length + 8.0, top + 11.0, length + 110.0, top + 24.0])
    return image, normalize_ocr_output(texts, [0.99] * len(texts), boxes)


def test_bars_followed_by_their_value_and_label_are_read_and_verified():
    rows = [("Equity", 58.1), ("Fixed Income", 22.8), ("Asset Allocation", 19.1)]
    image, ocr = _bar_then_value(rows, wrap={"Fixed Income": "Securities"})

    bars = read_labelled_bars(image, ocr)

    assert bars is not None and bars.verified and not bars.vertical
    assert [(bar.label, bar.value) for bar in bars.bars] == [
        ("Equity", 58.1),
        ("Fixed Income Securities", 22.8),
        ("Asset Allocation", 19.1),
    ]


def test_bars_followed_by_values_they_do_not_fit_are_not_read():
    rows = [("Equity", 58.1), ("Fixed Income", 22.8), ("Asset Allocation", 19.1)]
    image, ocr = _bar_then_value(rows, lengths=[60.0, 150.0, 40.0])

    assert read_labelled_bars(image, ocr) is None


def test_two_bars_followed_by_values_need_lengths_proportional_to_them():
    rows = [("Asset-Backed Securities", 87.0), ("Short-Term Investment", 13.0)]
    good, good_ocr = _bar_then_value(rows)
    bad, bad_ocr = _bar_then_value(rows, lengths=[150.0, 100.0])

    assert read_labelled_bars(good, good_ocr) is not None
    assert read_labelled_bars(bad, bad_ocr) is None
