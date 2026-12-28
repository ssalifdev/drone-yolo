"""Single-class detection metrics (COCO-style mAP, best-F1 P/R, recall by object size).

Implemented in NumPy so both the base model (COCO proxy classes) and the
fine-tuned model are scored with exactly the same code.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
# sqrt(box area) in pixels -> bin name
SIZE_BINS: tuple[tuple[str, float, float], ...] = (
    ("tiny(<16px)", 0, 16), ("small(16-32px)", 16, 32), ("medium(32-96px)", 32, 96), ("large(>96px)", 96, 1e9),
)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_predictions(
    pred_boxes: np.ndarray, pred_conf: np.ndarray, gt_boxes: np.ndarray, iou_thrs: np.ndarray = IOU_THRESHOLDS
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy (highest confidence first) matching per IoU threshold.

    Returns:
        tp: (N, T) bool — prediction i is a true positive at threshold t.
        gt_hit: (M, T) bool — ground truth j was matched at threshold t.
    """
    n, m, t = len(pred_boxes), len(gt_boxes), len(iou_thrs)
    tp = np.zeros((n, t), dtype=bool)
    gt_hit = np.zeros((m, t), dtype=bool)
    if n == 0 or m == 0:
        return tp, gt_hit
    iou = box_iou(pred_boxes, gt_boxes)
    order = np.argsort(-pred_conf, kind="stable")
    for ti, thr in enumerate(iou_thrs):
        taken = np.zeros(m, dtype=bool)
        for i in order:
            cand = np.where((iou[i] >= thr) & ~taken)[0]
            if cand.size:
                j = cand[np.argmax(iou[i, cand])]
                taken[j] = True
                tp[i, ti] = True
        gt_hit[:, ti] = taken
    return tp, gt_hit


def average_precision(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    """COCO 101-point interpolated AP for one IoU threshold."""
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    order = np.argsort(-conf, kind="stable")
    tps = np.cumsum(tp[order])
    fps = np.cumsum(~tp[order])
    recall = tps / n_gt
    precision = tps / np.maximum(tps + fps, 1e-9)
    # Make precision monotonically decreasing (precision envelope).
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    points = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, points, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def size_bin(box: np.ndarray) -> str:
    side = float(np.sqrt(max((box[2] - box[0]) * (box[3] - box[1]), 0.0)))
    for name, lo, hi in SIZE_BINS:
        if lo <= side < hi:
            return name
    return SIZE_BINS[-1][0]


@dataclass
class DetectionAccumulator:
    """Collects per-image matches; call `summary()` at the end."""

    recall_conf: float = 0.25
    _tp: list[np.ndarray] = field(default_factory=list)
    _conf: list[np.ndarray] = field(default_factory=list)
    _n_gt: int = 0
    _size_total: dict[str, int] = field(default_factory=lambda: {b[0]: 0 for b in SIZE_BINS})
    _size_hit: dict[str, int] = field(default_factory=lambda: {b[0]: 0 for b in SIZE_BINS})

    def add(self, pred_boxes: np.ndarray, pred_conf: np.ndarray, gt_boxes: np.ndarray) -> None:
        pred_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
        pred_conf = np.asarray(pred_conf, dtype=np.float32).reshape(-1)
        gt_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        tp, _ = match_predictions(pred_boxes, pred_conf, gt_boxes)
        self._tp.append(tp)
        self._conf.append(pred_conf)
        self._n_gt += len(gt_boxes)

        keep = pred_conf >= self.recall_conf
        _, hit = match_predictions(pred_boxes[keep], pred_conf[keep], gt_boxes, np.array([0.5]))
        for box, h in zip(gt_boxes, hit[:, 0]):
            b = size_bin(box)
            self._size_total[b] += 1
            self._size_hit[b] += int(h)

    def summary(self) -> dict:
        tp = np.concatenate(self._tp) if self._tp else np.zeros((0, len(IOU_THRESHOLDS)), bool)
        conf = np.concatenate(self._conf) if self._conf else np.zeros(0, np.float32)
        aps = [average_precision(tp[:, i], conf, self._n_gt) for i in range(len(IOU_THRESHOLDS))]

        # Precision / recall at the confidence that maximises F1 (IoU 0.5).
        p_best = r_best = f1_best = conf_best = 0.0
        if len(conf) and self._n_gt:
            order = np.argsort(-conf, kind="stable")
            tps = np.cumsum(tp[order, 0])
            prec = tps / np.arange(1, len(tps) + 1)
            rec = tps / self._n_gt
            f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
            k = int(np.argmax(f1))
            p_best, r_best, f1_best, conf_best = float(prec[k]), float(rec[k]), float(f1[k]), float(conf[order][k])

        return {
            "n_gt": self._n_gt,
            "mAP50": aps[0],
            "mAP50_95": float(np.nanmean(aps)),
            "precision": p_best,
            "recall": r_best,
            "f1": f1_best,
            "best_conf": conf_best,
            "recall_by_size": {
                b: (self._size_hit[b] / self._size_total[b] if self._size_total[b] else None, self._size_total[b])
                for b in self._size_total
            },
        }
