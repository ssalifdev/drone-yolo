"""Track drones in a video (or image-sequence folder) and write an annotated MP4.

Also writes MOT-format results (frame,id,x,y,w,h,conf,-1,-1,-1) for eval_tracking.py.

Example:
    python scripts/track_video.py --weights runs/detect/drone_ft/weights/best.pt \
        --source videos/my_drone.mp4 --show
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from drone_cv.overlay import FpsMeter, TrackOverlay
from drone_cv.tracking import DroneTracker
from drone_cv.video_io import FrameSource, fit_width, list_sources, make_writer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="model weights (.pt)")
    p.add_argument("--source", required=True, help="video file, image folder, or folder of those")
    p.add_argument("--tracker", default="configs/bytetrack_drone.yaml")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument("--device", default="0")
    p.add_argument("--title", default=None, help="HUD title (default: weights file stem)")
    p.add_argument("--out", default="runs/track")
    p.add_argument("--show", action="store_true", help="show a live preview window")
    p.add_argument("--max-display-width", type=int, default=1600)
    return p.parse_args()


def track_one(tracker: DroneTracker, src_path: Path, args: argparse.Namespace, out_dir: Path) -> bool:
    """Returns False if the user pressed q (stop all)."""
    tracker.reset()
    overlay = TrackOverlay(args.title or Path(args.weights).stem)
    fps_meter = FpsMeter()
    name = src_path.stem
    with FrameSource(src_path) as src:
        writer = make_writer(out_dir / f"{name}_tracked.mp4", src.fps, (src.width, src.height))
        mot_lines: list[str] = []
        paused = False
        try:
            for idx, frame in enumerate(src, start=1):
                dets, secs = tracker.step(frame)
                annotated = overlay.draw(frame, dets, fps_meter.update(secs))
                writer.write(annotated)
                for d in dets:
                    if d.track_id is None:
                        continue
                    x1, y1, x2, y2 = d.xyxy
                    mot_lines.append(f"{idx},{d.track_id},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{d.conf:.3f},-1,-1,-1")
                if args.show:
                    cv2.imshow("drone tracking", fit_width(annotated, args.max_display_width))
                    key = cv2.waitKey(0 if paused else 1) & 0xFF
                    if key == ord("q"):
                        return False
                    if key == ord(" "):
                        paused = not paused
                if idx % 100 == 0:
                    print(f"  {name}: frame {idx}/{src.frame_count}  {fps_meter.value:.1f} FPS")
        finally:
            writer.release()
            (out_dir / f"{name}_mot.txt").write_text("\n".join(mot_lines) + "\n")
    print(f"  {name}: {len(overlay.unique_ids)} unique IDs -> {out_dir / f'{name}_tracked.mp4'}")
    return True


def main() -> None:
    args = parse_args()
    device = int(args.device) if args.device.isdigit() else args.device
    tracker = DroneTracker(args.weights, args.tracker, args.imgsz, args.conf, device, half=device != "cpu")
    kind = "fine-tuned" if tracker.is_finetuned else f"base (proxy classes {tracker.classes})"
    print(f"Model: {args.weights} [{kind}]")
    out_dir = Path(args.out) / Path(args.weights).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        for src_path in list_sources(args.source):
            print(f"Tracking {src_path}")
            if not track_one(tracker, src_path, args, out_dir):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
