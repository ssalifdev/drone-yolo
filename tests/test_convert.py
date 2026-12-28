import pytest

from drone_cv.convert import VocBox, parse_voc, voc_to_yolo_lines

XML = """<annotation><size><width>550</width><height>412</height><depth>3</depth></size>
<object><name>UAV</name><bndbox><xmin>228</xmin><ymin>155</ymin><xmax>353</xmax><ymax>245</ymax></bndbox></object>
<object><name>UAV</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>20</xmax><ymax>30</ymax></bndbox></object>
</annotation>"""


def test_parse_voc():
    w, h, boxes = parse_voc(XML)
    assert (w, h) == (550, 412)
    assert boxes[0] == VocBox("UAV", 228, 155, 353, 245)
    assert len(boxes) == 2


def test_yolo_line_values():
    line = voc_to_yolo_lines([VocBox("UAV", 0, 0, 50, 100)], 100, 200)[0]
    assert line == "0 0.250000 0.250000 0.500000 0.500000"


def test_clips_out_of_bounds_and_drops_degenerate():
    lines = voc_to_yolo_lines([VocBox("UAV", -10, -10, 50, 50), VocBox("UAV", 30, 30, 30.5, 60)], 100, 100)
    assert lines == ["0 0.250000 0.250000 0.500000 0.500000"]


def test_swapped_coordinates_are_fixed():
    assert voc_to_yolo_lines([VocBox("UAV", 50, 100, 0, 0)], 100, 200) == ["0 0.250000 0.250000 0.500000 0.500000"]


def test_invalid_size_raises():
    with pytest.raises(ValueError):
        voc_to_yolo_lines([], 0, 100)
