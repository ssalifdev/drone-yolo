"""Convert raw DUT Anti-UAV detection data (VOC XML) into a YOLO dataset.

Input : data/raw/{train,val,test}/<split>/{img,xml}/*.{jpg,xml}   (from download_dut.py)
Output: data/dut_yolo/{images,labels}/{train,val,test}/  +  data/dut_yolo/data.yaml

Images are hard-linked when possible (no extra disk use), otherwise copied.
"""
from __future__ import annotations

import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from drone_cv.convert import parse_voc, voc_to_yolo_lines
from drone_cv.metrics import SIZE_BINS

RAW = Path("data/raw")
OUT = Path("data/dut_yolo")
SPLITS = ("train", "val", "test")


def find_split_dir(split: str) -> Path:
    """The archive nests as data/raw/<split>/<split>/{img,xml}; tolerate one level less."""
    for cand in (RAW / split / split, RAW / split):
        if (cand / "img").is_dir() and (cand / "xml").is_dir():
            return cand
    raise FileNotFoundError(f"No img/ and xml/ folders for split '{split}' under {RAW / split}")


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_split(split: str) -> dict:
    src = find_split_dir(split)
    img_out, lbl_out = OUT / "images" / split, OUT / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    stats = Counter({k: 0 for k in ("images", "boxes", "background_images", "dropped_boxes",
                                    "xml_size_mismatch", "missing_xml")})
    sizes: list[float] = []
    names = Counter()
    for img in sorted((src / "img").glob("*.jpg")):
        xml = src / "xml" / f"{img.stem}.xml"
        with Image.open(img) as im:  # trust the real image size over the XML
            w, h = im.size
        boxes = []
        if xml.exists():
            xw, xh, boxes = parse_voc(xml.read_text(encoding="utf-8"))
            if (xw, xh) != (w, h):
                stats["xml_size_mismatch"] += 1
        else:
            stats["missing_xml"] += 1
        names.update(b.name for b in boxes)
        lines = voc_to_yolo_lines(boxes, w, h)
        stats["dropped_boxes"] += len(boxes) - len(lines)
        stats["boxes"] += len(lines)
        stats["images"] += 1
        stats["background_images"] += not lines
        for b in boxes:
            sizes.append(float(np.sqrt(max((b.xmax - b.xmin) * (b.ymax - b.ymin), 0))))
        link_or_copy(img, img_out / img.name)
        (lbl_out / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    s = np.array(sizes) if sizes else np.zeros(1)
    bins = {name: int(((s >= lo) & (s < hi)).sum()) for name, lo, hi in SIZE_BINS}
    return {**stats, "classes": dict(names), "box_side_px": {"median": float(np.median(s)),
            "p10": float(np.percentile(s, 10)), "p90": float(np.percentile(s, 90))}, "size_bins": bins}


def main() -> None:
    report = {}
    for split in SPLITS:
        print(f"Converting {split} ...")
        report[split] = convert_split(split)
        r = report[split]
        print(f"  images={r['images']} boxes={r['boxes']} background={r['background_images']} "
              f"dropped={r['dropped_boxes']} xml_size_mismatch={r['xml_size_mismatch']} classes={r['classes']}")
        print(f"  box side px: {r['box_side_px']}  bins: {r['size_bins']}")

    data_yaml = {
        "path": str(OUT.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "drone"},
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
    (OUT / "stats.yaml").write_text(yaml.safe_dump(report, sort_keys=False))
    print(f"\nWrote {OUT / 'data.yaml'} and {OUT / 'stats.yaml'}")


if __name__ == "__main__":
    main()
