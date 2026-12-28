"""Side-by-side live comparison: base COCO model (left) vs fine-tuned drone model (right).

Both models see the exact same frame and run in parallel threads, each with its
own tracker. Keys: q = quit, space = pause.

Example:
    python scripts/compare_live.py --source videos/my_drone.mp4 \
        --base yolo11m.pt --finetuned runs/detect/drone_ft/weights/best.pt --save
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from drone_cv.overlay import FpsMeter, TrackOverlay
from drone_cv.tracking import DroneTracker
from drone_cv.video_io import FrameSource, fit_width, make_writer, side_by_side


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", required=True, help="video file or image-sequence folder")
    p.add_argument("--base", default="weights/yolo11m.pt", help="base (COCO) weights")
    p.add_argument("--finetuned", default="runs/detect/drone_ft/weights/best.pt")
    p.add_argument("--tracker", default="configs/bytetrack_drone.yaml")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--device", default="0")
    p.add_argument("--save", action="store_true", help="write runs/compare/<name>_compare.mp4")
    p.add_argument("--no-show", action="store_true", help="no preview window (render to file only)")
    p.add_argument("--max-display-width", type=int, default=1800)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_show and not args.save:
        raise SystemExit("--no-show without --save would produce no output")
    device = int(args.device) if args.device.isdigit() else args.device
    half = device != "cpu"
    sides = [
        (DroneTracker(args.base, args.tracker, args.imgsz, args.conf, device, half), "BASE (COCO proxy)"),
        (DroneTracker(args.finetuned, args.tracker, args.imgsz, args.conf, device, half), "FINE-TUNED"),
    ]
    overlays = [TrackOverlay(title) for _, title in sides]
    meters = [FpsMeter(), FpsMeter()]
    totals = [0, 0]  # frames with >=1 detection, per side

    src = FrameSource(args.source)
    writer = None
    if args.save:
        out = Path("runs/compare") / f"{Path(args.source).stem}_compare.mp4"
        writer = make_writer(out, src.fps, (src.width * 2 + 4, src.height))
        print(f"Saving to {out}")

    paused = False
    n = 0
    t_start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            for frame in src:
                n += 1
                futures = [pool.submit(trk.step, frame) for trk, _ in sides]
                panels = []
                for i, fut in enumerate(futures):
                    dets, secs = fut.result()
                    totals[i] += bool(dets)
                    panels.append(overlays[i].draw(frame, dets, meters[i].update(secs)))
                combined = side_by_side(panels[0], panels[1])
                if writer is not None:
                    writer.write(combined)
                if not args.no_show:
                    cv2.imshow("base vs fine-tuned", fit_width(combined, args.max_display_width))
                    key = cv2.waitKey(0 if paused else 1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord(" "):
                        paused = not paused
    finally:
        src.close()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    wall = time.perf_counter() - t_start
    print(f"\nFrames: {n}  wall-clock: {n / max(wall, 1e-6):.1f} FPS (both models)")
    for (_, title), ov, tot in zip(sides, overlays, totals):
        pct = 100 * tot / max(n, 1)
        print(f"  {title:18s} frames with detection: {tot}/{n} ({pct:.1f}%)  unique IDs: {len(ov.unique_ids)}")


if __name__ == "__main__":
    main()
