"""Score base and fine-tuned models on the DUT test split with identical metric code.

The base COCO model's airplane/bird/kite predictions count as "drone".

Example:
    python scripts/evaluate.py --models yolo11m.pt runs/detect/drone_ft/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO

from drone_cv.metrics import DetectionAccumulator
from drone_cv.tracking import drone_class_ids
from drone_cv.video_io import IMAGE_EXTS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--data", default="data/dut_yolo/data.yaml")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--limit", type=int, default=0, help="only first N images (0 = all)")
    p.add_argument("--clean", action="store_true", help="only test images with no near-duplicate in train/val")
    p.add_argument("--leakage", default="data/dut_yolo/leakage.json", help="from find_leakage.py")
    p.add_argument("--out", default=None, help="default: runs/eval/metrics[_clean].json")
    return p.parse_args()


def load_split(data_yaml: str, split: str) -> list[Path]:
    cfg = yaml.safe_load(Path(data_yaml).read_text())
    img_dir = Path(cfg["path"]) / cfg[split]
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def label_path(img_path: Path) -> Path:
    """.../images/<split>/x.jpg -> .../labels/<split>/x.txt (last 'images' component)."""
    parts = list(img_path.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def load_gt(img_path: Path, w: int, h: int) -> np.ndarray:
    """YOLO label (cls cx cy w h, normalised) -> (M,4) xyxy pixels."""
    label = label_path(img_path)
    if not label.exists() or not label.read_text().strip():
        return np.zeros((0, 4), np.float32)
    arr = np.loadtxt(label, ndmin=2)[:, 1:5]
    cx, cy, bw, bh = arr.T
    return np.stack([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], 1).astype(np.float32)


def evaluate(weights: str, images: list[Path], args: argparse.Namespace) -> dict:
    model = YOLO(weights)
    classes = drone_class_ids(model.names)
    device = int(args.device) if args.device.isdigit() else args.device
    acc = DetectionAccumulator()
    for i in range(0, len(images), args.batch):
        chunk = [str(p) for p in images[i:i + args.batch]]
        results = model.predict(chunk, imgsz=args.imgsz, conf=0.001, iou=0.6, classes=classes, agnostic_nms=True,
                                device=device, quantize=16 if device != "cpu" else None, verbose=False, max_det=100)
        for path, r in zip(chunk, results):
            h, w = r.orig_shape
            acc.add(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), load_gt(Path(path), w, h))
        print(f"\r  {weights}: {min(i + args.batch, len(images))}/{len(images)}", end="", flush=True)
    print()
    return acc.summary()


def print_table(results: dict[str, dict]) -> None:
    names = list(results)
    rows = [("mAP50", "mAP50"), ("mAP50-95", "mAP50_95"), ("Precision", "precision"),
            ("Recall", "recall"), ("F1", "f1"), ("best conf", "best_conf")]
    width = max(len(Path(n).parent.parent.name or n) for n in names) + 2
    header = "metric".ljust(16) + "".join((Path(n).parent.parent.name or n).rjust(max(width, 14)) for n in names)
    print("\n" + header + "\n" + "-" * len(header))
    for label, key in rows:
        print(label.ljust(16) + "".join(f"{results[n][key]:.3f}".rjust(max(width, 14)) for n in names))
    print("Recall@IoU0.5 by size (conf>=0.25):")
    for b in next(iter(results.values()))["recall_by_size"]:
        cells = []
        for n in names:
            r, cnt = results[n]["recall_by_size"][b]
            cells.append(("-" if r is None else f"{r:.3f}").rjust(max(width, 14)))
        print(f"  {b} (n={cnt})".ljust(16) + "".join(cells))


def main() -> None:
    args = parse_args()
    images = load_split(args.data, args.split)
    if args.clean:
        if args.split != "test":
            raise SystemExit("--clean only applies to --split test")
        keep = set(json.loads(Path(args.leakage).read_text())["test_clean"])
        images = [p for p in images if p.name in keep]
    if args.limit:
        images = images[: args.limit]
    print(f"Evaluating on {len(images)} {args.split} images")
    results = {w: evaluate(w, images, args) for w in args.models}
    print_table(results)
    out = Path(args.out or f"runs/eval/metrics{'_clean' if args.clean else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
