"""OCR wrapper around PaddleOCR.

Provides a small helper class for loading an input image path and running OCR
with predefined PaddleOCR settings.
"""

from typing import Any

import cv2
import numpy as np
from paddleocr import PaddleOCR  # type: ignore[import-untyped]

from sci_fi_parser.object_detection.models import OcrOutput
from sci_fi_parser.object_detection.normalization import normalize_ocr_output, parse_numeric_token

# Diagonal tick labels nearly always rise at 45 degrees; cv2 angles are counter-clockwise.
_DIAGONAL_ANGLE = -45.0
_LEVEL_TOLERANCE_DEGREES = 15.0
_DIAGONAL_MIN_CONFIDENCE = 0.8
# Short text (e.g. a tick value "70") gets near-square boxes whose angle means nothing.
_DIAGONAL_MIN_ELONGATION = 1.2


class Ocr:
    """Wrapper around PaddleOCR.

    Attributes:
        input_data: Data to be predicted.
    """

    def __init__(self, input_data=None):
        """Create an OCR helper and optionally set the input path.

        Attributes:
            input_data (optional): Data to be predicted. Can be `MatLike`, `numpy.ndarray`,
            `str` of local path of an image file or PDf file. See PaddleOCR
            documentation for predict() for more.
        """
        if input_data:
            self.input_data = input_data

        self.ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            # Disables document orientation classification model
            use_doc_unwarping=False,  # Disables text image rectification model
            use_textline_orientation=False,
            # Disables text line orientation classification model
            lang="en",
            return_word_box=True,  # Word boxes for splitting merged numeric rows
        )

    def read_image(self, input_data) -> None:
        """Store the image data that should be processed next."""
        self.input_data = input_data

    def run_ocr(self) -> OcrOutput:
        """Run OCR and immediately convert Paddle's parallel arrays to typed tokens.

        A second pass on the image rotated by 45 degrees re-reads diagonal tick labels,
        which the upright pass often garbles; its level text replaces the upright tokens
        it covers.
        """
        result = self.ocr.predict(self.input_data)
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
                if split is None:
                    split = [(label, box)]
                for text, text_box in split:
                    labels.append(text)
                    confidences.append(confidence)
                    boxes.append(text_box)

        image = (
            self.input_data if isinstance(self.input_data, np.ndarray) else cv2.imread(str(self.input_data))
        )
        if image is not None:
            diagonal = _diagonal_tokens(self.ocr, image)
            covered = [
                any(
                    cv2.pointPolygonTest(polygon, _box_centre(box), False) >= 0
                    for _, _, _, polygon, _ in diagonal
                )
                for box in boxes
            ]
            labels = [label for label, drop in zip(labels, covered, strict=True) if not drop]
            confidences = [value for value, drop in zip(confidences, covered, strict=True) if not drop]
            boxes = [box for box, drop in zip(boxes, covered, strict=True) if not drop]
            for text, confidence, box, _, _ in diagonal:
                labels.append(text)
                confidences.append(confidence)
                boxes.append(box)
        output = normalize_ocr_output(labels, confidences, boxes)
        if image is not None and diagonal:
            first = len(output.tokens) - len(diagonal)
            for token, (*_, line_height) in zip(output.tokens[first:], diagonal, strict=True):
                token.text_height = line_height
        return output


def _box_centre(box) -> tuple[float, float]:
    values = box.tolist() if hasattr(box, "tolist") else box
    return (float(values[0]) + float(values[2])) / 2.0, (float(values[1]) + float(values[3])) / 2.0


def _diagonal_tokens(ocr, image: np.ndarray) -> list[tuple[str, float, list[float], np.ndarray, float]]:
    """Read text rising at 45 degrees by OCRing the image rotated clockwise by 45 degrees.

    Returns (text, confidence, axis-aligned box, polygon, line height) in original image
    coordinates for text that is level in the rotated image, i.e. diagonal in the original.
    """
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), _DIAGONAL_ANGLE, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    rotated_width, rotated_height = int(height * sin + width * cos), int(height * cos + width * sin)
    matrix[0, 2] += rotated_width / 2 - width / 2
    matrix[1, 2] += rotated_height / 2 - height / 2
    rotated = cv2.warpAffine(image, matrix, (rotated_width, rotated_height), borderValue=(255, 255, 255))
    inverse = cv2.invertAffineTransform(matrix)

    tokens = []
    for res in ocr.predict(rotated):
        texts, scores, polygons = res.get("rec_texts"), res.get("rec_scores"), res.get("rec_polys")
        if texts is None or scores is None or polygons is None:
            continue
        for text, score, polygon in zip(texts, scores, polygons, strict=True):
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
    line. Lines with any non-numeric word are kept whole, so multi-word category
    labels such as "United Kingdom" are not split.
    """
    if words is None or word_boxes is None:
        return None
    pairs = [
        (str(word).strip(), box.tolist() if hasattr(box, "tolist") else box)
        for word, box in zip(words, word_boxes, strict=True)
        if str(word).strip()
    ]
    if len(pairs) < 2 or any(parse_numeric_token(word) is None for word, _ in pairs):
        return None
    return pairs


if __name__ == "__main__":
    input_path = input("Enter path for input: ")
    ocr = Ocr(input_path)
    result = ocr.run_ocr()
    print(result)
