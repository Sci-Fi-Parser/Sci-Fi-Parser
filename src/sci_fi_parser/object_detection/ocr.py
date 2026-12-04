"""OCR wrapper around PaddleOCR.

Provides a small helper class for loading an input image path and running OCR
with predefined PaddleOCR settings.
"""

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from paddleocr import PaddleOCR  # type: ignore[import-untyped]

from sci_fi_parser.image_io import read_bgr
from sci_fi_parser.object_detection.models import OcrOutput
from sci_fi_parser.object_detection.normalization import normalize_ocr_output, parse_numeric_token

# Diagonal tick labels nearly always rise at 45 degrees; cv2 angles are counter-clockwise.
_DIAGONAL_ANGLE = -45.0
# Paddle levels tall crops by turning them one way only, which leaves text running up the
# page upside down ("1980-81" reads "18-0861"). A lone rotated axis title is not worth a pass.
_VERTICAL_ANGLE = -90.0
_TALL_ASPECT = 1.5
_MIN_TALL_TOKENS = 3
_LEVEL_TOLERANCE_DEGREES = 15.0
_DIAGONAL_MIN_CONFIDENCE = 0.8
# Short text (e.g. a tick value "70") gets near-square boxes whose angle means nothing.
_DIAGONAL_MIN_ELONGATION = 1.2
# Small charts are re-read enlarged so their long side is about this many pixels; tick
# labels a few pixels tall are often missed or misread at native size.
_UPSCALED_LONG_SIDE = 1536
_MAX_UPSCALE = 3.0
_MIN_UPSCALE = 1.25
# Paddle reads a row of neighbouring labels as one line. Blank runs between labels are at
# least this many ink heights wide; spaces between words stay under about 0.45.
_LABEL_GAP_HEIGHTS = 0.6
_MIN_LABEL_GAP_PIXELS = 4
# Tight rows have narrower gaps, but tick labels are evenly spaced and the words of a
# phrase are not. Below this many ink heights a gap is the space between letters.
_MIN_ROW_LABELS = 6
_MAX_ROW_PITCH_SPREAD = 0.055
_MIN_ROW_GAP_HEIGHTS = 0.25
# Fragments of a decimal point or a minus sign read as their own word (".", "46") are glued
# back onto the number they belong to; a comma never is, because it splits thousands.
_GLUE_RUN = re.compile(r"^[.\-−]+$")
_YEAR_RUN = re.compile(r"(?:(?:19|20)\d\d){2,}")


def _exported_model_name(model_dir: Path) -> str:
    """The model name recorded in an exported inference model's own config."""

    from paddlex.inference.models.utils.model_config import (  # type: ignore[import-untyped]
        load_model_config,
    )

    return str(load_model_config(model_dir)["Global"]["model_name"])


class Ocr:
    """Wrapper around PaddleOCR.

    Attributes:
        input_data: Data to be predicted.
    """

    def __init__(
        self,
        input_data=None,
        *,
        det_model_dir: str | Path | None = None,
        det_unclip_ratio: float | None = None,
        rec_model_dir: str | Path | None = None,
        engine: str | None = None,
        engine_config: dict[str, Any] | None = None,
    ):
        """Create an OCR helper and optionally set the input path.

        Attributes:
            input_data (optional): Data to be predicted. Can be `MatLike`, `numpy.ndarray`,
            `str` of local path of an image file or PDf file. See PaddleOCR
            documentation for predict() for more.
            det_model_dir (optional): Directory of an exported text detection model to
            use instead of the stock one. The matching model name is read from the
            exported model's own config. When None, the engine is built exactly as
            before.
            det_unclip_ratio (optional): DB post-processing unclip ratio for the text
            detector. Raises the margin around each detected polygon in proportion to
            its size. When None, the model's own default is used.
            rec_model_dir (optional): Directory of an exported text recognition model to
            use instead of the stock one. The matching model name is read from the
            exported model's own config. When None, the engine is built exactly as
            before.
            engine (optional): PaddleX inference engine, e.g. "onnxruntime" for models
            converted with paddle2onnx (pass det_model_dir and rec_model_dir pointing
            at folders holding inference.onnx and the model's inference.yml). When
            None, Paddle Inference is used as before.
            engine_config (optional): The engine's settings, e.g. {"providers":
            ["CUDAExecutionProvider", "CPUExecutionProvider"]} for onnxruntime.
        """
        if input_data:
            self.input_data = input_data

        model_settings: dict[str, Any] = {}
        if det_model_dir is not None:
            det_model_dir = Path(det_model_dir)
            model_settings = {
                "text_detection_model_name": _exported_model_name(det_model_dir),
                "text_detection_model_dir": str(det_model_dir),
            }
        if det_unclip_ratio is not None:
            model_settings["text_det_unclip_ratio"] = float(det_unclip_ratio)
        if rec_model_dir is not None:
            rec_model_dir = Path(rec_model_dir)
            model_settings |= {
                "text_recognition_model_name": _exported_model_name(rec_model_dir),
                "text_recognition_model_dir": str(rec_model_dir),
            }
        if engine is not None:
            model_settings["engine"] = engine
        if engine_config is not None:
            model_settings["engine_config"] = engine_config
        self.ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            # Disables document orientation classification model
            use_doc_unwarping=False,  # Disables text image rectification model
            use_textline_orientation=False,
            # Disables text line orientation classification model
            lang="en",
            return_word_box=True,  # Word boxes for splitting merged numeric rows
            **model_settings,
        )

    def read_image(self, input_data) -> None:
        """Store the image data that should be processed next."""
        self.input_data = input_data

    def run_ocr(self) -> OcrOutput:
        """Run OCR and immediately convert Paddle's parallel arrays to typed tokens.

        Small images are also read enlarged; wherever the two reads overlap, the more
        confident one is kept. Further passes on the (enlarged) image rotated by 45 degrees,
        and by 90 degrees if there is tall text, re-read diagonal and vertical tick labels,
        which the upright pass garbles; their level text replaces the upright tokens it covers.
        """
        image = self.input_data if isinstance(self.input_data, np.ndarray) else read_bgr(self.input_data)
        scale = 1.0 if image is None else min(_MAX_UPSCALE, _UPSCALED_LONG_SIDE / max(image.shape[:2]))
        enlarges = scale >= _MIN_UPSCALE
        # Gaps a few pixels wide are too coarse to tell word spaces from label boundaries.
        labels, confidences, boxes = _upright_tokens(
            self.ocr.predict(self.input_data), None if enlarges else image
        )

        if image is not None:
            rotated_image, rotated_scale = image, 1.0
            if enlarges:
                enlarged = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                rotated_image, rotated_scale = enlarged, scale
                big_labels, big_confidences, big_boxes = _upright_tokens(self.ocr.predict(enlarged), enlarged)
                big_boxes = [[float(value) / scale for value in _box_values(box)] for box in big_boxes]
                labels, confidences, boxes = _merge_by_confidence(
                    (labels, confidences, boxes), (big_labels, big_confidences, big_boxes)
                )

            angles = [_DIAGONAL_ANGLE]
            if sum(_is_tall(box) for box in boxes) >= _MIN_TALL_TOKENS:
                angles.append(_VERTICAL_ANGLE)
            rotated = [
                (
                    text,
                    confidence,
                    [value / rotated_scale for value in box],
                    (polygon / rotated_scale).astype(np.float32),
                    line_height / rotated_scale,
                )
                for angle in angles
                for text, confidence, box, polygon, line_height in _rotated_tokens(
                    self.ocr, rotated_image, angle
                )
            ]
            covered = [
                any(
                    cv2.pointPolygonTest(polygon, _box_centre(box), False) >= 0
                    for _, _, _, polygon, _ in rotated
                )
                for box in boxes
            ]
            labels = [label for label, drop in zip(labels, covered, strict=True) if not drop]
            confidences = [value for value, drop in zip(confidences, covered, strict=True) if not drop]
            boxes = [box for box, drop in zip(boxes, covered, strict=True) if not drop]
            for text, confidence, box, _, _ in rotated:
                labels.append(text)
                confidences.append(confidence)
                boxes.append(box)
        output = normalize_ocr_output(labels, confidences, boxes)
        if image is not None and rotated:
            first = len(output.tokens) - len(rotated)
            for token, (_, _, _, polygon, line_height) in zip(output.tokens[first:], rotated, strict=True):
                token.text_height = line_height
                token.polygon = [[float(x), float(y)] for x, y in polygon]
        return output


def _upright_tokens(result, image: np.ndarray | None) -> tuple[list[Any], list[Any], list[Any]]:
    """Flatten Paddle results into parallel label, confidence and box lists."""
    gray = None
    if image is not None:
        gray = image if image.ndim == 2 else cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
    labels: list[Any] = []
    confidences: list[Any] = []
    boxes: list[Any] = []
    for res in result:
        raw_labels = res.get("rec_texts")
        raw_confidences = res.get("rec_scores")
        raw_boxes = res.get("rec_boxes")
        line_labels = raw_labels.tolist() if hasattr(raw_labels, "tolist") else raw_labels or []
        line_confidences = (
            raw_confidences.tolist() if hasattr(raw_confidences, "tolist") else raw_confidences or []
        )
        line_boxes = raw_boxes.tolist() if hasattr(raw_boxes, "tolist") else raw_boxes or []
        line_words = res.get("text_word") or [None] * len(line_labels)
        line_word_boxes = res.get("text_word_boxes") or [None] * len(line_labels)
        for label, confidence, box, words, word_boxes in zip(
            line_labels, line_confidences, line_boxes, line_words, line_word_boxes, strict=True
        ):
            split = _split_numeric_line(words, word_boxes)
            if split is None and gray is not None:
                split = _split_at_label_gaps(label, box, words, word_boxes, gray)
            if split is None:
                split = [(label, box)]
            for text, text_box in split:
                labels.append(text)
                confidences.append(confidence)
                boxes.append(text_box)
    return labels, confidences, boxes


def _box_values(box) -> list[float]:
    values = box.tolist() if hasattr(box, "tolist") else box
    return [float(value) for value in values]


def _box_centre(box) -> tuple[float, float]:
    values = _box_values(box)
    return (values[0] + values[2]) / 2.0, (values[1] + values[3]) / 2.0


def _overlaps(first, second) -> bool:
    """Whether either box contains the other's centre."""

    def contains(box, point: tuple[float, float]) -> bool:
        values = _box_values(box)
        return values[0] <= point[0] <= values[2] and values[1] <= point[1] <= values[3]

    return contains(first, _box_centre(second)) or contains(second, _box_centre(first))


def _merge_by_confidence(native, enlarged):
    """Merge two reads of the same image, given as (labels, confidences, boxes) lists.

    Overlapping tokens from the two reads form groups; each group keeps the read whose
    tokens are more confident on average. A read that splits a group into more tokens wins
    if it is the enlarged one, or if all its tokens are numbers: the other has run adjacent
    labels together ("19901992"). Tokens found by only one read are kept.
    """
    tokens = [
        (*token, source)
        for source, read in enumerate((native, enlarged))
        for token in zip(*read, strict=True)
    ]
    merged: tuple[list[Any], list[Any], list[Any]] = ([], [], [])
    unvisited = set(range(len(tokens)))
    while unvisited:
        group, frontier = [], [min(unvisited)]
        unvisited.discard(frontier[0])
        while frontier:
            current = frontier.pop()
            group.append(current)
            near = {
                other
                for other in unvisited
                if tokens[other][3] != tokens[current][3] and _overlaps(tokens[other][2], tokens[current][2])
            }
            unvisited -= near
            frontier.extend(near)
        members = [[member for member in group if tokens[member][3] == source] for source in (0, 1)]
        mean_confidence = [
            np.mean([float(tokens[member][1]) for member in read] or [-1.0]) for read in members
        ]
        winner = 1 if mean_confidence[1] > mean_confidence[0] else 0
        finer = 1 if len(members[1]) > len(members[0]) else 0
        if (
            all(members)
            and len(members[0]) != len(members[1])
            and (
                finer == 1
                or all(parse_numeric_token(str(tokens[member][0])) is not None for member in members[finer])
            )
        ):
            winner = finer
        for member in sorted(group):
            if tokens[member][3] == winner:
                for column in range(3):
                    merged[column].append(tokens[member][column])
    return merged


def _box_polygon(box) -> np.ndarray:
    left, top, right, bottom = _box_values(box)
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float64)


def _is_tall(box) -> bool:
    left, top, right, bottom = _box_values(box)
    return bottom - top >= _TALL_ASPECT * (right - left)


def _rotate_image(image: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate ``image`` by ``angle`` (cv2 degrees) on a canvas that fits the result.

    Returns the rotated image and the inverse affine matrix mapping rotated
    coordinates back to the original image.
    """
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    rotated_width, rotated_height = int(height * sin + width * cos), int(height * cos + width * sin)
    matrix[0, 2] += rotated_width / 2 - width / 2
    matrix[1, 2] += rotated_height / 2 - height / 2
    rotated = cv2.warpAffine(image, matrix, (rotated_width, rotated_height), borderValue=(255, 255, 255))
    return rotated, cv2.invertAffineTransform(matrix)


def _rotated_tokens(
    ocr, image: np.ndarray, angle: float
) -> list[tuple[str, float, list[float], np.ndarray, float]]:
    """Read text at an angle by OCRing the image rotated until that text is level.

    Returns (text, confidence, axis-aligned box, polygon, line height) in original image
    coordinates for text that is level in the rotated image.
    """
    rotated, inverse = _rotate_image(image, angle)

    tokens = []
    for res in ocr.predict(rotated):
        texts, scores, polygons = res.get("rec_texts"), res.get("rec_scores"), res.get("rec_polys")
        if texts is None or scores is None or polygons is None:
            continue
        words = res.get("text_word") or [None] * len(texts)
        word_boxes = res.get("text_word_boxes") or [None] * len(texts)
        lines = [
            (piece_text, score, polygon if pieces is None else _box_polygon(piece_box))
            for text, score, polygon, line_words, line_boxes in zip(
                texts, scores, polygons, words, word_boxes, strict=True
            )
            for pieces in [_split_numeric_line(line_words, line_boxes)]
            for piece_text, piece_box in pieces or [(text, polygon)]
        ]
        for text, score, polygon in lines:
            points = np.asarray(polygon, dtype=np.float64)
            # Paddle does not always list the long side first; measure the text direction along it.
            sides = (points[1] - points[0], points[2] - points[1])
            lengths = [float(np.linalg.norm(side)) for side in sides]
            along = sides[int(np.argmax(lengths))]
            angle = (np.degrees(np.arctan2(along[1], along[0])) + 90.0) % 180.0 - 90.0
            elongated = max(lengths) >= _DIAGONAL_MIN_ELONGATION * max(min(lengths), 1e-6)
            level = abs(angle) < _LEVEL_TOLERANCE_DEGREES and elongated
            readable = float(score) >= _DIAGONAL_MIN_CONFIDENCE and sum(c.isalnum() for c in str(text)) >= 2
            if not (level and readable):
                continue
            original = np.hstack([points, np.ones((len(points), 1))]) @ inverse.T
            box = [float(original[:, 0].min()), float(original[:, 1].min())]
            box += [float(original[:, 0].max()), float(original[:, 1].max())]
            tokens.append((str(text), float(score), box, original.astype(np.float32), min(lengths)))
    return tokens


def _split_numeric_line(words, word_boxes) -> list[tuple[str, Any]] | None:
    """Split a detected text line into words when every word is a number.

    PaddleOCR often merges a dense row of tick labels ("2000 2001 2002") into one
    line, and a stacked column of tiny labels into one line ("987654321", or
    ".46 .48 .5" with the decimal points as words of their own). Lines with any
    other non-numeric word are kept whole, so multi-word category labels such as
    "United Kingdom" are not split.
    """
    if words is None or word_boxes is None:
        return None
    pairs = [
        (str(word).strip(), box.tolist() if hasattr(box, "tolist") else box)
        for word, box in zip(words, word_boxes, strict=True)
        if str(word).strip()
    ]
    pairs = _glue_numeric_fragments(pairs)
    if len(pairs) == 1 and _YEAR_RUN.fullmatch(pairs[0][0]):
        return _cut_digit_run(*pairs[0], 4)
    if len(pairs) < 2 or any(parse_numeric_token(word) is None for word, _ in pairs):
        return None
    digits = int(np.median([len(word) for word, _ in pairs]))
    return [
        piece
        for word, word_box in pairs
        for piece in (
            _cut_digit_run(word, word_box, digits)
            if digits >= 2 and word.isdigit() and len(word) >= 2 * digits and len(word) % digits == 0
            else [(word, word_box)]
        )
    ]


def _glue_numeric_fragments(pairs: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """Rejoin a leading "." or "-" read as its own word to the number following it."""

    glued: list[tuple[str, Any]] = []
    pending = ("", None)
    for word, box in pairs:
        if _GLUE_RUN.fullmatch(word):
            pending = (pending[0] + word, _union_box(pending[1], box))
            continue
        if pending[0]:
            word, box = pending[0] + word, _union_box(pending[1], box)
            pending = ("", None)
        glued.append((word, box))
    if pending[0]:
        glued.append(pending)
    return glued


def _union_box(first, second) -> Any:
    if first is None:
        return second
    values = [box.tolist() if hasattr(box, "tolist") else box for box in (first, second)]
    return [
        min(values[0][0], values[1][0]),
        min(values[0][1], values[1][1]),
        max(values[0][2], values[1][2]),
        max(values[0][3], values[1][3]),
    ]


def _cut_digit_run(word: str, box, digits: int) -> list[tuple[str, list[float]]]:
    """Cut digits run together ("100150") into equal parts, sharing out their box by width."""
    left, top, right, bottom = _box_values(box)
    step = (right - left) * digits / len(word)
    return [
        (word[start : start + digits], [left + index * step, top, left + (index + 1) * step, bottom])
        for index, start in enumerate(range(0, len(word), digits))
    ]


def _label_row_gap(inked: np.ndarray, ink_height: int) -> float:
    """Blank width that a cut must exceed to part an evenly spaced row of labels.

    Tries the widest blanks first and stops once a finer cut breaks the spacing, because
    the letters inside labels can be evenly spaced too. Infinite for any other line.
    """
    steps = np.diff(inked)
    row_gap = np.inf
    for step in sorted(set(steps[steps > max(_MIN_ROW_GAP_HEIGHTS * ink_height, 1)].tolist()), reverse=True):
        cuts = np.flatnonzero(steps >= step)
        if cuts.size + 1 < _MIN_ROW_LABELS:
            continue
        pitches = np.diff((inked[np.r_[0, cuts + 1]] + inked[np.r_[cuts, inked.size - 1]]) / 2)
        if pitches.std() <= _MAX_ROW_PITCH_SPREAD * pitches.mean():
            row_gap = step - 1
        elif np.isfinite(row_gap):
            break
    return row_gap


def _split_at_label_gaps(text: str, box, words, word_boxes, gray: np.ndarray) -> list[tuple[str, Any]] | None:
    """Split a line where neighbouring labels were read together across a wide blank gap.

    Gaps are measured on pixels: Paddle's word boxes are too coarse to tell a word space
    from the gap between two labels. A line of several words is cut between words; a
    single word ("192019301947") is shared out in proportion to each piece's ink width.
    Each piece's box is tightened to its own ink.
    """
    left, top, right, bottom = (int(round(value)) for value in _box_values(box))
    left, top = max(left, 0), max(top, 0)
    crop = gray[top:bottom, left:right]
    if crop.size == 0:
        return None
    _, binary = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Text is the minority colour, whether dark on light or light on dark.
    ink = binary == 0 if np.count_nonzero(binary == 0) < np.count_nonzero(binary) else binary == 255
    rows = np.flatnonzero(ink.any(axis=1))
    inked = np.flatnonzero(ink.any(axis=0))
    if rows.size == 0:
        return None
    ink_height = int(rows[-1] - rows[0] + 1)
    min_gap = max(_LABEL_GAP_HEIGHTS * ink_height, _MIN_LABEL_GAP_PIXELS)
    min_gap = min(min_gap, _label_row_gap(inked, ink_height))
    gaps = np.flatnonzero(np.diff(inked) > min_gap)
    if gaps.size == 0:
        return None
    # Pieces as (first inked column, last inked column) within the crop.
    spans = list(zip(inked[np.r_[0, gaps + 1]], inked[np.r_[gaps, inked.size - 1]], strict=True))

    pairs = []
    if words is not None and word_boxes is not None:
        pairs = [
            (str(word).strip(), _box_values(word_box))
            for word, word_box in zip(words, word_boxes, strict=False)
            if str(word).strip()
        ]
    if len(pairs) >= 2:
        # Locate each word in the line text, so pieces keep the recognised spacing and punctuation.
        offsets, cursor = [], 0
        for word, _ in pairs:
            position = text.find(word, cursor)
            if position < 0:
                return None
            offsets.append(position)
            cursor = position + len(word)
        centres = [(word_box[0] + word_box[2]) / 2 - left for _, word_box in pairs]
        firsts = [sum(centre < start for centre in centres) for start, _ in spans[1:]]
        # A gap no word centre falls on either side of is inside a word; keep the word whole.
        kept = [index for index, first in enumerate(firsts) if 0 < first < len(pairs)]
        kept = [
            index
            for position, index in enumerate(kept)
            if position == 0 or firsts[index] > firsts[kept[position - 1]]
        ]
        if not kept:
            return None
        cut_words = [0, *[firsts[index] for index in kept]]
        cut_text = [offsets[first] for first in cut_words] + [len(text)]
        span_groups = [0, *[index + 1 for index in kept], len(spans)]
    elif " " not in text.strip():
        widths = np.array([last - first + 1 for first, last in spans], dtype=float)
        cut_text = [int(round(value)) for value in np.r_[0, np.cumsum(widths)] / widths.sum() * len(text)]
        span_groups = list(range(len(spans) + 1))
    else:
        return None

    pieces = []
    for index in range(len(span_groups) - 1):
        piece_text = text[cut_text[index] : cut_text[index + 1]].strip()
        if not piece_text:
            return None
        first_column = spans[span_groups[index]][0]
        last_column = spans[span_groups[index + 1] - 1][1]
        pieces.append((piece_text, [float(left + first_column), top, float(left + last_column + 1), bottom]))
    return pieces


if __name__ == "__main__":
    input_path = input("Enter path for input: ")
    ocr = Ocr(input_path)
    result = ocr.run_ocr()
    print(result)
