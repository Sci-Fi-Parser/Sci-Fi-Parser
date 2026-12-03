import numpy as np
from PIL import Image

from sci_fi_parser.image_io import read_bgr


def test_a_gif_is_read_as_bgr(tmp_path):
    path = tmp_path / "chart.gif"
    Image.fromarray(np.full((4, 6, 3), (255, 0, 0), np.uint8)).save(path)  # red

    image = read_bgr(path)

    assert image.shape == (4, 6, 3)
    assert tuple(image[0, 0]) == (0, 0, 255)  # red in BGR


def test_an_unreadable_file_gives_none(tmp_path):
    path = tmp_path / "broken.gif"
    path.write_bytes(b"not an image")

    assert read_bgr(path) is None
