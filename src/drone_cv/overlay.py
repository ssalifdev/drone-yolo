"""Visual overlay for tracked drones: boxes, IDs, motion trails, HUD and zoom inset."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

# Distinct, saturated BGR colours that stay readable on sky / foliage backgrounds.
PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 200, 255), (255, 120, 0), (80, 255, 80), (255, 0, 200), (0, 90, 255),
    (255, 255, 0), (180, 80, 255), (0, 255, 200), (120, 180, 255), (255, 60, 60),
)
UNTRACKED_COLOR = (160, 160, 160)


@dataclass(frozen=True)
class Detection:
    """One detected (optionally tracked) object in pixel coordinates."""

    xyxy: tuple[float, float, float, float]
    conf: float
    label: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.xyxy
        return int((x1 + x2) / 2), int((y1 + y2) / 2)


def color_for_id(track_id: int | None) -> tuple[int, int, int]:
    if track_id is None:
        return UNTRACKED_COLOR
    return PALETTE[track_id % len(PALETTE)]


class TrackOverlay:
    """Stateful painter: remembers trails and unique IDs across frames of one stream."""

    def __init__(
        self,
        title: str,
        trail_len: int = 40,
        min_marker: int = 28,
        show_inset: bool = True,
        inset_zoom: float = 3.0,
    ) -> None:
        self.title = title
        self.trail_len = trail_len
        self.min_marker = min_marker
        self.show_inset = show_inset
        self.inset_zoom = inset_zoom
        self._trails: dict[int, deque[tuple[int, int]]] = {}
        self._last_seen: dict[int, int] = {}
        self._frame_idx = 0
        self.unique_ids: set[int] = set()

    def reset(self) -> None:
        self._trails.clear()
        self._last_seen.clear()
        self._frame_idx = 0
        self.unique_ids.clear()

    # ------------------------------------------------------------------ public
    def draw(self, frame: np.ndarray, detections: list[Detection], fps: float | None = None) -> np.ndarray:
        """Return an annotated copy of `frame`; `frame` itself is not modified."""
        canvas = frame.copy()
        self._update_trails(detections)
        self._draw_trails(canvas)
        for det in detections:
            self._draw_box(canvas, det)
        if self.show_inset and detections:
            self._draw_inset(canvas, frame, max(detections, key=lambda d: d.conf))
        self._draw_hud(canvas, len(detections), fps)
        self._frame_idx += 1
        return canvas

    # ----------------------------------------------------------------- helpers
    def _update_trails(self, detections: list[Detection]) -> None:
        for det in detections:
            if det.track_id is None:
                continue
            tid = det.track_id
            self.unique_ids.add(tid)
            self._trails.setdefault(tid, deque(maxlen=self.trail_len)).append(det.center)
            self._last_seen[tid] = self._frame_idx
        stale = [t for t, seen in self._last_seen.items() if self._frame_idx - seen > self.trail_len]
        for tid in stale:
            self._trails.pop(tid, None)
            self._last_seen.pop(tid, None)

    def _draw_trails(self, canvas: np.ndarray) -> None:
        for tid, pts in self._trails.items():
            color = color_for_id(tid)
            n = len(pts)
            for i in range(1, n):
                thickness = max(1, int(1 + 3 * i / n))  # thicker toward the newest point
                cv2.line(canvas, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

    def _draw_box(self, canvas: np.ndarray, det: Detection) -> None:
        color = color_for_id(det.track_id)
        x1, y1, x2, y2 = (int(v) for v in det.xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        # Tiny drones: add corner brackets around an enlarged area so they stay visible.
        if (x2 - x1) < self.min_marker or (y2 - y1) < self.min_marker:
            cx, cy = det.center
            r = self.min_marker
            self._draw_brackets(canvas, (cx - r, cy - r, cx + r, cy + r), color)

        tag = f"#{det.track_id} " if det.track_id is not None else ""
        text = f"{tag}{det.label} {det.conf:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y1 - 6, th + 4)
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 6, ty + base - 2), color, -1)
        cv2.putText(canvas, text, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_brackets(canvas: np.ndarray, box: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
        x1, y1, x2, y2 = box
        L = max(6, (x2 - x1) // 4)
        for (px, py, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(canvas, (px, py), (px + dx * L, py), color, 2, cv2.LINE_AA)
            cv2.line(canvas, (px, py), (px, py + dy * L), color, 2, cv2.LINE_AA)

    def _draw_inset(self, canvas: np.ndarray, source: np.ndarray, det: Detection) -> None:
        """Zoomed crop of the most confident detection in the bottom-right corner."""
        h, w = source.shape[:2]
        size = max(64, min(h, w) // 4)
        crop_half = max(8, int(size / self.inset_zoom / 2))
        cx, cy = det.center
        x1, y1 = max(0, cx - crop_half), max(0, cy - crop_half)
        x2, y2 = min(w, cx + crop_half), min(h, cy + crop_half)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        zoom = cv2.resize(source[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_NEAREST)
        ox, oy = w - size - 10, h - size - 10
        canvas[oy:oy + size, ox:ox + size] = zoom
        color = color_for_id(det.track_id)
        cv2.rectangle(canvas, (ox, oy), (ox + size, oy + size), color, 2)
        cv2.putText(canvas, f"zoom x{self.inset_zoom:g}", (ox + 4, oy + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    def _draw_hud(self, canvas: np.ndarray, n_now: int, fps: float | None) -> None:
        w = canvas.shape[1]
        bar_h = 34
        overlay = canvas[:bar_h].copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (20, 20, 20), -1)
        canvas[:bar_h] = cv2.addWeighted(overlay, 0.7, canvas[:bar_h], 0.3, 0)
        parts = [self.title, f"drones: {n_now}", f"unique IDs: {len(self.unique_ids)}"]
        if fps is not None:
            parts.append(f"{fps:5.1f} FPS")
        cv2.putText(canvas, "   |   ".join(parts), (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)


class FpsMeter:
    """Exponential moving average of frames per second."""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.value: float | None = None

    def update(self, seconds: float) -> float:
        inst = 1.0 / max(seconds, 1e-6)
        self.value = inst if self.value is None else (1 - self.alpha) * self.value + self.alpha * inst
        return self.value
