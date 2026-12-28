"""Frame sources (video file or image-sequence folder), MP4 writer, side-by-side stacking."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


class FrameSource:
    """Iterate BGR frames from a video file or a folder of images (sorted by name)."""

    def __init__(self, source: str | Path, folder_fps: float = 25.0) -> None:
        self.path = Path(source)
        if not self.path.exists():
            raise FileNotFoundError(f"Source not found: {self.path}")
        self._images: list[Path] | None = None
        self._cap: cv2.VideoCapture | None = None
        if self.path.is_dir():
            self._images = sorted(p for p in self.path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
            if not self._images:
                raise ValueError(f"No images found in folder: {self.path}")
            first = cv2.imread(str(self._images[0]))
            if first is None:
                raise ValueError(f"Cannot read image: {self._images[0]}")
            self.height, self.width = first.shape[:2]
            self.fps = folder_fps
            self.frame_count = len(self._images)
        else:
            self._cap = cv2.VideoCapture(str(self.path))
            if not self._cap.isOpened():
                raise ValueError(f"Cannot open video: {self.path}")
            self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
            self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def __iter__(self) -> Iterator[np.ndarray]:
        if self._images is not None:
            for p in self._images:
                frame = cv2.imread(str(p))
                if frame is None:
                    raise ValueError(f"Cannot read image: {p}")
                yield frame
            return
        assert self._cap is not None
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            yield frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def list_sources(source: str | Path) -> list[Path]:
    """A video file, an image folder, or a folder containing videos / image folders."""
    p = Path(source)
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise FileNotFoundError(f"Source not found: {p}")
    if any(c.suffix.lower() in IMAGE_EXTS for c in p.iterdir()):
        return [p]
    children = sorted(c for c in p.iterdir() if c.suffix.lower() in VIDEO_EXTS or c.is_dir())
    if not children:
        raise ValueError(f"No videos or image folders in: {p}")
    return children


def make_writer(path: str | Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {path}")
    return writer


def side_by_side(left: np.ndarray, right: np.ndarray, divider: int = 4) -> np.ndarray:
    """Stack two frames horizontally (right resized to left's height) with a divider."""
    h = left.shape[0]
    if right.shape[0] != h:
        scale = h / right.shape[0]
        right = cv2.resize(right, (int(right.shape[1] * scale), h))
    bar = np.full((h, divider, 3), 255, dtype=left.dtype)
    return np.hstack([left, bar, right])


def fit_width(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale for display only (keeps aspect ratio)."""
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame
    s = max_width / w
    return cv2.resize(frame, (max_width, int(h * s)), interpolation=cv2.INTER_AREA)
