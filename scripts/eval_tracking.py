"""Score tracker output (from track_video.py) against DUT Anti-UAV tracking ground truth.

Example:
    python scripts/track_video.py --weights runs/detect/drone_ft/weights/best.pt \
        --source data/raw/track_img/Anti-UAV-Tracking-V0
    python scripts/eval_tracking.py --pred runs/track/best runs/track/yolo11m
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from drone_cv.track_metrics import aggregate, evaluate_sequence, load_dut_gt, load_mot

GT_DIR = "data/raw/track_gt/Anti-UAV-Tracking-V0GT"
COLS = ("mota", "idf1", "coverage", "mean_iou", "precision_20px", "id_switches", "fp", "fn")


def score_dir(pred_dir: Path, gt_dir: Path) -> dict:
    per_video = {}
    for gt_file in sorted(gt_dir.glob("*_gt.txt")):
        video = gt_file.name.removesuffix("_gt.txt")
        mot = pred_dir / f"{video}_mot.txt"
        if not mot.exists():
            continue
        per_video[video] = evaluate_sequence(load_dut_gt(gt_file), load_mot(mot))
    if not per_video:
        raise SystemExit(f"No <video>_mot.txt files in {pred_dir} matching GT in {gt_dir}")
    return {"videos": per_video, "overall": aggregate(per_video)}


def fmt(v) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pred", nargs="+", required=True, help="one or more runs/track/<model> folders")
    p.add_argument("--gt", default=GT_DIR)
    p.add_argument("--per-video", action="store_true")
    p.add_argument("--leakage", default="data/dut_yolo/leakage.json", help="from find_leakage.py")
    p.add_argument("--out", default="runs/eval/tracking.json")
    args = p.parse_args()

    results = {d: score_dir(Path(d), Path(args.gt)) for d in args.pred}
    groups = {}
    if Path(args.leakage).exists():
        leak = json.loads(Path(args.leakage).read_text())
        groups = {"clean": leak["clean_videos"], "leaked": leak["leaked_videos"]}
    for r in results.values():
        for g, names in groups.items():
            subset = {v: m for v, m in r["videos"].items() if v in names}
            if subset:
                r[g] = aggregate(subset)
    header = "model".ljust(24) + "".join(c.rjust(15) for c in COLS)
    print(header + "\n" + "-" * len(header))
    for d, r in results.items():
        if args.per_video:
            for v, m in r["videos"].items():
                print(f"  {v}".ljust(24) + "".join(fmt(m[c]).rjust(15) for c in COLS))
        for g in ("overall", *groups):
            if g in r:
                print(f"{Path(d).name} [{g}]".ljust(24) + "".join(fmt(r[g][c]).rjust(15) for c in COLS))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
