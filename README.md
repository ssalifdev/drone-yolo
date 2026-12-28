# Drone detection & tracking with a fine-tuned YOLO

Fine-tunes **YOLO11m @ 960 px** on the free **DUT Anti-UAV** dataset, then tracks drones in
videos with a visual overlay and compares the **base COCO model** against the **fine-tuned
model** side by side.

## Setup (Windows, NVIDIA GPU)
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m pytest -q
```

## Pipeline
| Step | Command |
|---|---|
| 1. Download DUT Anti-UAV (~2.5 GB) | `python scripts/download_dut.py` |
| 2. Convert VOC → YOLO | `python scripts/prepare_dataset.py` |
| 2b. Find test data that leaked into training | `python scripts/find_leakage.py` |
| 3a. Pipeline check (nano, 640, 10 ep) | `python scripts/train.py --smoke` |
| 3b. Full fine-tune (last epochs took ~6 min each on a 2060 SUPER) | `python scripts/train.py --batch 6` |
| 3c. Resume if interrupted | `python scripts/train.py --resume` |
| 4. Detection metrics, base vs fine-tuned | `python scripts/evaluate.py --clean --models weights/yolo11m.pt runs/detect/drone_ft/weights/best.pt` |
| 5. Track a video with overlay | `python scripts/track_video.py --weights runs/detect/drone_ft/weights/best.pt --source videos/clip.mp4 --show` |
| 6. Tracking metrics on DUT videos | `python scripts/track_video.py --weights <w> --source data/raw/track_img/Anti-UAV-Tracking-V0 --out runs/track_full` for each model, then `python scripts/eval_tracking.py --pred runs/track_full/best runs/track_full/yolo11m` |
| 7. Side-by-side comparison | `python scripts/compare_live.py --source videos/clip.mp4 --save` |

Run all commands from the project root with the venv's Python (`.venv\Scripts\python`).
`--source` accepts a video file or a folder of frames; `track_video.py` also accepts a folder
of videos / frame folders.

## Overlay
- Box + `#ID label conf` per drone, colour stable per track ID
- Motion trail (last 40 positions) per track
- Corner brackets around tiny (<28 px) drones so they stay visible
- Zoom inset (×3) of the most confident drone, bottom-right
- HUD: model name, drones in frame, unique IDs so far, FPS

Keys in preview windows: `q` quit, `space` pause.

## Fair comparison
The COCO base model has no drone class. Its **airplane / bird / kite** predictions are
treated as "drone" (see `src/drone_cv/tracking.py`), and both models are scored with the same
NumPy metric code (`src/drone_cv/metrics.py`, `src/drone_cv/track_metrics.py`).

## Dataset
DUT Anti-UAV — Zhao et al., *Vision-based Anti-UAV Detection and Tracking*, IEEE T-ITS 2022
([repo](https://github.com/wangdongdut/DUT-Anti-UAV)). 10,000 detection images
(5200/2600/2200) + 20 tracking videos with per-frame ground truth. Median drone box side ≈ 31 px.

## Layout
```
configs/        tracker configs (ByteTrack / BoT-SORT tuned for small drones)
scripts/        download, prepare, train, evaluate, track, eval_tracking, compare
src/drone_cv/   overlay, tracking wrapper, video I/O, metrics, VOC conversion
tests/          pytest unit tests (no GPU / data needed)
weights/        base COCO weights (downloaded)
data/ runs/     dataset and outputs (git-ignored)
```

## Notes
- On 8 GB Windows GPUs use a fixed `--batch 6` (≈7 GB). AutoBatch overshoots, and Windows
  then silently spills VRAM into system RAM, making training ~20× slower. Close GPU-heavy
  apps (games, launchers) while training.
- Measured on an RTX 2060 SUPER (FP16, 1080p input, imgsz 960): YOLO11n ≈ 38 ms/frame,
  YOLO11m ≈ 49 ms/frame. The side-by-side view with two m models runs at ≈ 10 FPS; export to
  TensorRT (`yolo export model=best.pt format=engine half=True imgsz=960`) for more speed.

## License
AGPL-3.0, see [LICENSE](LICENSE). This project builds on Ultralytics YOLO, which is AGPL-3.0.
The dataset is not included; its [repo](https://github.com/wangdongdut/DUT-Anti-UAV) is Apache-2.0.

## Results
YOLO11m @ 960, 80 epochs. "Base" is COCO YOLO11m with airplane/bird/kite counted as drone.

**Leakage in the dataset.** DUT's official splits share scenes. Only 667 of 2200 test images have
no near-duplicate in train/val, and tracking videos 11-19 are near-duplicates of training images.
**Use the clean rows.** Validation scores (used to pick `best.pt`) are inflated the same way.
Clean means no near-duplicate by image hash (`scripts/find_leakage.py`); it is a heuristic.

Detection (`evaluate.py`, add `--clean` for the clean subset). Precision/recall are at each
model's best-F1 confidence, chosen on the same images.

| Test images | Model | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| **Clean (667)** | Base | 0.726 | 0.545 | 0.821 | 0.681 |
| **Clean (667)** | Fine-tuned | **0.946** | **0.728** | 0.952 | 0.916 |
| All (2200, leaked) | Base | 0.633 | 0.440 | 0.803 | 0.571 |
| All (2200, leaked) | Fine-tuned | 0.966 | 0.701 | 0.975 | 0.936 |

The clean subset has only 2 tiny (<16 px) drones, so it says nothing about that size.

Tracking (ByteTrack, `eval_tracking.py`):

| Videos | Model | MOTA | IDF1 | Coverage | ID switches | False positives | Misses |
|---|---|---|---|---|---|---|---|
| **Clean (11)** | Base | 0.648 | 0.419 | 0.709 | 113 | 586 | 3389 |
| **Clean (11)** | Fine-tuned | **0.855** | **0.651** | **0.965** | 89 | 1181 | 411 |
| Leaked (9) | Base | 0.199 | 0.133 | 0.261 | 40 | 626 | 7822 |
| Leaked (9) | Fine-tuned | 0.603 | 0.577 | 0.830 | 43 | 2357 | 1805 |

Known weaknesses of the fine-tuned model: about twice as many false positives as the base on clean
videos (video09 repeatedly boxes a structure behind trees and scores below the base there), and IDs
break often in video07/video08. The tracking thresholds were not tuned for it.
Side-by-side speed: 8-11 FPS with both models.

Reproduce: `find_leakage.py`, then `track_video.py ... --out runs/track_full` for both models, then
`eval_tracking.py --pred runs/track_full/best runs/track_full/yolo11m --per-video`.
