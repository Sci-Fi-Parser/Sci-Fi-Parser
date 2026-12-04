import numpy as np

from sci_fi_parser.object_detection.computer_vision.plot_region import detect_plot_region
from sci_fi_parser.object_detection.computer_vision.roles import infer_axis_roles
from sci_fi_parser.object_detection.normalization import normalize_ocr_output

# A 512x320 chart whose plotting area is the box (60, 60)-(460, 260), with a value
# axis down the left ("10" to "40") and evenly spaced labels below the bottom spine.


def _chart(*, frame=True, gridlines=True, series=False, x_labels=("0", "2", "4", "6")):
    image = np.full((320, 512, 3), 255, np.uint8)
    y_centres = [80, 140, 200, 260]
    if gridlines:
        for centre in y_centres[1:]:
            image[centre, 60:461] = 120
    if frame:
        image[60:261, 60] = 0  # left spine
        image[260, 60:461] = 0  # bottom spine
        image[60, 60:461] = 0  # top spine
    if series:
        image[140, 200:441] = 10  # a flat data stroke crossing the second tick row
    # tick marks left of the spine, as renderers draw them
    for centre in y_centres:
        image[centre - 1 : centre + 2, 56:60] = 90
    texts = ["40", "30", "20", "10"]
    boxes = [[20, centre - 7, 46, centre + 7] for centre in y_centres]
    x_centres = [60 + 100 * index for index in range(len(x_labels))]
    for centre in x_centres:
        image[268:274, centre - 8 : centre + 8] = 30
    texts += list(x_labels)
    boxes += [[centre - 8, 270, centre + 8, 284] for centre in x_centres]
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    return image, ocr, infer_axis_roles(ocr, (512, 320))


def _assert_box(result, expected, tolerance=3.0):
    assert result is not None
    for edge, value in zip(("left", "top", "right", "bottom"), expected, strict=True):
        assert abs(getattr(result.box, edge) - value) <= tolerance, edge


def test_full_frame_is_read_from_the_spines():
    image, ocr, roles = _chart()
    _assert_box(detect_plot_region(image, ocr, roles), (60, 60, 461, 260))


def test_gridlines_pin_the_edges_without_a_top_spine():
    image, ocr, roles = _chart(frame=False, gridlines=True)
    # without spines, gridlines at tick rows span the full width; the top tick at 80
    # has no line, so the top falls back to the tick and the ink bound finds none
    _assert_box(detect_plot_region(image, ocr, roles), (60, 80, 461, 260))


def test_gridlines_reaching_beyond_the_label_span_set_the_right_edge():
    # the axis continues past the last labelled tick; the bottom spine still spans it
    image, ocr, roles = _chart(x_labels=("0", "2"))
    result = detect_plot_region(image, ocr, roles)
    assert result is not None
    assert result.box.right > 400


def test_a_flat_data_stroke_is_not_taken_for_a_spine():
    image, ocr, roles = _chart(series=True)
    result = detect_plot_region(image, ocr, roles)
    _assert_box(result, (60, 60, 461, 260))
    assert result.box.left < 100  # the stroke starts at 200 and must not pin the left


def test_without_lines_the_label_anchors_are_used():
    image = np.full((320, 512, 3), 255, np.uint8)
    y_centres = [80, 140, 200, 260]
    texts = ["40", "30", "20", "10"]
    boxes = [[20, centre - 7, 46, centre + 7] for centre in y_centres]
    x_centres = [60 + 100 * (index + 1) for index in range(4)]  # 160, 260, 360, 460
    texts += ["0", "2", "4", "6"]
    boxes += [[centre - 8, 270, centre + 8, 284] for centre in x_centres]
    ocr = normalize_ocr_output(texts, [0.99] * len(texts), boxes)
    roles = infer_axis_roles(ocr, (512, 320))
    result = detect_plot_region(image, ocr, roles)
    assert result is not None
    for edge in ("top", "bottom"):
        assert getattr(result.box, edge) in (80.0, 260.0)
    assert result.confidence < 1.0


def test_failed_roles_fall_back_to_the_image_alone():
    image = np.full((320, 512, 3), 255, np.uint8)
    image[260, 60:461] = 0  # bottom spine
    image[60:261, 60] = 0  # left spine
    ocr = normalize_ocr_output([], [], [])
    roles = infer_axis_roles(ocr, (512, 320))
    result = detect_plot_region(image, ocr, roles)
    assert result is not None
    assert result.edge_sources == {edge: "cv" for edge in ("left", "top", "right", "bottom")}
    for edge, value in (("left", 60), ("top", 60), ("right", 461), ("bottom", 260)):
        assert abs(getattr(result.box, edge) - value) <= 1.0, edge


def test_no_evidence_at_all_abstains():
    image = np.full((320, 512, 3), 255, np.uint8)
    ocr = normalize_ocr_output([], [], [])
    roles = infer_axis_roles(ocr, (512, 320))
    assert detect_plot_region(image, ocr, roles) is None


def test_inverted_evidence_abstains_instead_of_returning_a_bad_box():
    image = np.full((320, 512, 3), 255, np.uint8)
    ocr = normalize_ocr_output(["40", "30"], [0.99, 0.99], [[20, 73, 46, 87], [20, 196, 46, 204]])
    roles = infer_axis_roles(ocr, (512, 320))
    # two tick rows that the roles read upside down cannot form a box with x evidence
    result = detect_plot_region(image, ocr, roles)
    assert result is None or result.box.left < result.box.right


def test_a_title_banner_above_the_plot_is_not_its_top():
    image, ocr, roles = _chart(frame=False)
    image[260, 60:461] = 0  # bottom spine only; the top gridline at the 40 tick is the top
    image[80, 60:461] = 120
    image[50:62, 40:300] = 60  # a dark title banner, short of the labels, just above it
    _assert_box(detect_plot_region(image, ocr, roles), (60, 80, 460, 260))
