"""Fine-tune a YOLO model on the prepared DUT Anti-UAV dataset.

Examples:
    # quick pipeline check (~10 min): nano, 640, 10 epochs on 25% of the data
    python scripts/train.py --smoke
    # full run (overnight on an 8 GB GPU)
    python scripts/train.py --model yolo11m.pt --imgsz 960 --epochs 80
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

DATA = "data/dut_yolo/data.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="weights/yolo11m.pt", help="pretrained weights to start from")
    p.add_argument("--data", default=DATA)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=float, default=-1, help="-1 = auto (fit GPU memory); 0<x<1 = memory fraction")
    p.add_argument("--patience", type=int, default=20, help="early-stop after N epochs without val improvement")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--name", default="drone_ft")
    p.add_argument("--resume", action="store_true", help="resume runs/detect/<name>/weights/last.pt")
    p.add_argument("--smoke", action="store_true", help="tiny fast run to validate the pipeline")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available — training on CPU would take days.")

    if args.smoke:
        args.model, args.imgsz, args.epochs, args.name = "weights/yolo11n.pt", 640, 10, "smoke"
    batch = int(args.batch) if args.batch >= 1 or args.batch == -1 else args.batch

    if args.resume:
        YOLO(str(Path("runs/detect").resolve() / args.name / "weights" / "last.pt")).train(resume=True)
        return

    model = YOLO(args.model)
    train_kwargs = dict(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=batch,
        patience=args.patience,
        workers=args.workers,
        project=str(Path("runs/detect").resolve()),
        name=args.name,
        exist_ok=True,
        amp=True,
        cos_lr=True,
        close_mosaic=10,
        plots=True,
        seed=0,
        deterministic=False,
    )
    if args.smoke:
        train_kwargs["fraction"] = 0.25
    try:
        model.train(**train_kwargs)
    except torch.OutOfMemoryError:
        fallback = 4 if args.imgsz >= 960 else 8
        print(f"\nCUDA OOM with batch={batch}; retrying with batch={fallback}")
        torch.cuda.empty_cache()
        model = YOLO(args.model)
        model.train(**{**train_kwargs, "batch": fallback})


if __name__ == "__main__":  # required on Windows (dataloader workers use spawn)
    main()
