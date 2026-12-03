"""Reading chart images of any common format into OpenCV's BGR arrays."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def read_bgr(path: str | Path) -> np.ndarray | None:
    """The image as a BGR uint8 array, or None if it cannot be read.

    OpenCV reads PNG and JPEG; GIF (common in older filings) and other formats it cannot read
    are decoded with Pillow, first frame only.
    """

    image = cv2.imread(str(path))
    if image is not None:
        return image
    try:
        with Image.open(path) as im:
            return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (OSError, ValueError):
        return None
