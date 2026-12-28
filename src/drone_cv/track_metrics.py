"""Tracking metrics for single-target ground truth (one drone per frame, as in DUT Anti-UAV).

Implements CLEAR-MOT (MOTA, ID switches), IDF1, plus single-object-tracking style
coverage, mean IoU and centre-error precision. Written in NumPy because
motmetrics 1.4 is incompatible with NumPy 2.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .metrics import box_iou

ABSENT = -100


def load_dut_gt(path: str | Path) -> dict[int, np.ndarray | None]:
    """frame (1-based) -> xyxy box, or None when the target is absent (-100 rows)."""
    gt: dict[int, np.ndarray | None] = {}
    for i, line in enumerate(Path(path).read_text().split("\n"), start=1):
        vals = line.replace(",", " ").split()
        if len(vals) < 4:
            continue
        x, y, w, h = map(float, vals[:4])
        gt[i] = None if (w <= 0 or h <= 0 or x == ABSENT) else np.array([x, y, x + w, y + h], np.float32)
    return gt


def load_mot(path: str | Path) -> dict[int, list[tuple[int, np.ndarray]]]:
    """MOT txt (frame,id,x,y,w,h,conf,...) -> frame -> [(track_id, xyxy)]."""
    preds: dict[int, list[tuple[int, np.ndarray]]] = {}
    p = Path(path)
    if not p.exists():
        return preds
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        f, tid, x, y, w, h = line.split(",")[:6]
        box = np.array([float(x), float(y), float(x) + float(w), float(y) + float(h)], np.float32)
        preds.setdefault(int(f), []).append((int(tid), box))
    return preds


def evaluate_sequence(gt: dict[int, np.ndarray | None], preds: dict[int, list[tuple[int, np.ndarray]]],
                      iou_thr: float = 0.5, px_thr: float = 20.0) -> dict:
    n_gt = tp = fp = fn = idsw = n_pred = 0
    last_id: int | None = None
    overlap_per_id: Counter[int] = Counter()  # frames where id overlaps GT >= thr (for IDF1)
    ious: list[float] = []
    center_hits = 0

    for frame in sorted(set(gt) | set(preds)):
        g = gt.get(frame)
        plist = preds.get(frame, [])
        n_pred += len(plist)
        if g is None:
            fp += len(plist)
            continue
        n_gt += 1
        if not plist:
            fn += 1
            ious.append(0.0)
            continue
        boxes = np.stack([b for _, b in plist])
        iou = box_iou(g[None], boxes)[0]
        for (tid, _), v in zip(plist, iou):
            if v >= iou_thr:
                overlap_per_id[tid] += 1
        best = int(np.argmax(iou))
        ious.append(float(iou[best]))
        gc = (g[:2] + g[2:]) / 2
        pc = (boxes[best, :2] + boxes[best, 2:]) / 2
        center_hits += float(np.linalg.norm(gc - pc)) <= px_thr
        if iou[best] >= iou_thr:
            tp += 1
            fp += len(plist) - 1
            tid = plist[best][0]
            if last_id is not None and tid != last_id:
                idsw += 1
            last_id = tid
        else:
            fn += 1
            fp += len(plist)

    idtp = max(overlap_per_id.values(), default=0)
    idf1 = 2 * idtp / max(2 * idtp + (n_pred - idtp) + (n_gt - idtp), 1)
    return {
        "gt_frames": n_gt, "tp": tp, "fp": fp, "fn": fn, "id_switches": idsw,
        "mota": 1 - (fn + fp + idsw) / max(n_gt, 1),
        "idf1": idf1,
        "coverage": tp / max(n_gt, 1),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "precision_20px": center_hits / max(n_gt, 1),
        "unique_ids": len({tid for pl in preds.values() for tid, _ in pl}),
    }


def aggregate(results: dict[str, dict]) -> dict:
    """Overall metrics computed from summed counts (frame-weighted)."""
    keys = ("gt_frames", "tp", "fp", "fn", "id_switches")
    tot = {k: sum(r[k] for r in results.values()) for k in keys}
    n = max(tot["gt_frames"], 1)
    w = {name: r["gt_frames"] / n for name, r in results.items()}
    return {
        **tot,
        "mota": 1 - (tot["fn"] + tot["fp"] + tot["id_switches"]) / n,
        "coverage": tot["tp"] / n,
        "idf1": sum(r["idf1"] * w[k] for k, r in results.items()),
        "mean_iou": sum(r["mean_iou"] * w[k] for k, r in results.items()),
        "precision_20px": sum(r["precision_20px"] * w[k] for k, r in results.items()),
    }
