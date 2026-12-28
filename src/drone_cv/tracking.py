"""Thin wrapper around Ultralytics `YOLO.track` that returns `Detection`s.

The COCO-pretrained base model has no "drone" class, so for a fair comparison
its closest classes (airplane, bird, kite) are treated as drone proxies.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from .overlay import Detection

# COCO class ids that a drone is most often confused with.
COCO_DRONE_PROXY: dict[int, str] = {4: "airplane", 14: "bird", 33: "kite"}
DRONE_KEYWORDS = ("drone", "uav")


def is_drone_model(names: dict[int, str]) -> bool:
    """A model fine-tuned on drones: a drone/uav class, or a single-class model (single_cls -> 'item')."""
    return len(names) == 1 or any(k in n.lower() for n in names.values() for k in DRONE_KEYWORDS)


def drone_class_ids(names: dict[int, str]) -> list[int]:
    """Class ids the model should keep: its drone class(es), or the COCO proxies."""
    if len(names) == 1:
        return list(names)
    if is_drone_model(names):
        return [i for i, n in names.items() if any(k in n.lower() for k in DRONE_KEYWORDS)]
    missing = [i for i in COCO_DRONE_PROXY if i not in names]
    if missing:
        raise ValueError(f"Model has neither a drone class nor COCO proxy classes {missing}")
    return list(COCO_DRONE_PROXY)


class DroneTracker:
    """One model + one tracker state. Use one instance per video stream."""

    def __init__(
        self,
        weights: str | Path,
        tracker_cfg: str | Path = "configs/bytetrack_drone.yaml",
        imgsz: int = 960,
        conf: float = 0.15,
        device: int | str = 0,
        half: bool = True,
    ) -> None:
        self.model = YOLO(str(weights))
        self.names: dict[int, str] = self.model.names
        self.classes = drone_class_ids(self.names)
        self.is_finetuned = is_drone_model(self.names)
        self.tracker_cfg = str(tracker_cfg)
        self.imgsz = imgsz
        self.conf = conf
        self.device = device
        self.half = half

    def step(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        """Track one BGR frame. Returns (detections, inference seconds)."""
        t0 = time.perf_counter()
        result = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker_cfg,
            imgsz=self.imgsz,
            conf=self.conf,
            classes=self.classes,
            agnostic_nms=True,  # base model: one drone must not count twice as airplane + bird
            device=self.device,
            quantize=16 if self.half else None,
            verbose=False,
        )[0]
        elapsed = time.perf_counter() - t0
        return self._to_detections(result), elapsed

    def reset(self) -> None:
        """Forget all track state (call between unrelated videos)."""
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()

    def _to_detections(self, result) -> list[Detection]:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(boxes)
        return [
            Detection(xyxy=tuple(map(float, b)), conf=float(c), label=self.names[k],
                      track_id=None if t is None else int(t))
            for b, c, k, t in zip(xyxy, confs, clss, ids)
        ]
