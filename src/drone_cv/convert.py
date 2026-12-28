"""Pascal VOC XML -> YOLO label conversion (single class: drone)."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass


@dataclass(frozen=True)
class VocBox:
    name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


def parse_voc(xml_text: str) -> tuple[int, int, list[VocBox]]:
    """Return (width, height, boxes). Width/height may be 0 if the XML omits them."""
    root = ET.fromstring(xml_text)
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    boxes = []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        boxes.append(VocBox(
            name=(obj.findtext("name") or "").strip(),
            xmin=float(bb.findtext("xmin")), ymin=float(bb.findtext("ymin")),
            xmax=float(bb.findtext("xmax")), ymax=float(bb.findtext("ymax")),
        ))
    return w, h, boxes


def voc_to_yolo_lines(boxes: list[VocBox], width: int, height: int, class_id: int = 0,
                      min_size: float = 1.0) -> list[str]:
    """Clip to the image, drop degenerate boxes, emit 'cls cx cy w h' (normalised)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size {width}x{height}")
    lines = []
    for b in boxes:
        x1, x2 = sorted((min(max(b.xmin, 0), width), min(max(b.xmax, 0), width)))
        y1, y2 = sorted((min(max(b.ymin, 0), height), min(max(b.ymax, 0), height)))
        if x2 - x1 < min_size or y2 - y1 < min_size:
            continue
        cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines
