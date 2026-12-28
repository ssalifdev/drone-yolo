# Drone detection and tracking with a fine-tuned YOLO11

I fine-tuned YOLO11m to find and track small drones in video, then measured how much better it is
than the pretrained model it started from.

![Side-by-side video: the pretrained model loses the drone while the fine-tuned model keeps tracking it](docs/comparison.gif)

*Same frames, both models. The base model calls the drone an "airplane" and then loses it; the
fine-tuned model keeps the same track. This video was not in the training data. Footage: DUT Anti-UAV.*

| On footage not seen in training | Base YOLO11m | Fine-tuned |
|---|---|---|
| Detection mAP50 | 0.726 | **0.946** |
| Frames where the drone was found | 70.9% | **96.5%** |
| Tracking accuracy (MOTA) | 0.648 | **0.855** |

**Built with:** Python, PyTorch (CUDA), Ultralytics YOLO11, ByteTrack, OpenCV, NumPy, pytest

## What I learned

- **The dataset's official test split leaks.** Many test images are near-copies of training images,
  filmed moments apart. I wrote a [duplicate check](scripts/find_leakage.py) based on image hashes:
  only 667 of 2,200 test images and 11 of 20 videos are clean, and the table above uses only those.
- **Resolution matters for small objects.** The median drone box is about 31 px wide, so I trained at
  960 px instead of the usual 640. YOLO11m with batch size 6 was the largest setup I ran within 8 GB of GPU memory.
- **A fair baseline takes some care.** The pretrained model has no "drone" class, so its airplane, bird
  and kite detections count as drones, and overlapping ones are merged. Both models are scored by the
  same code, which I wrote in NumPy and unit-tested.

## What still goes wrong

- The fine-tuned model has about twice as many false positives as the base model (1,181 vs 586 on the
  clean videos). In one video it keeps boxing a structure behind trees and scores below the base.
- Track IDs still break often in some long videos.
- The clean test set has only two drones under 16 px, so it says nothing about that size.
- Running both models side by side reaches 8-11 FPS on an RTX 2060 SUPER, which is below real time.

A next step would be raising the tracker's confidence thresholds, which I have not tuned on data yet.

## How it works

1. **Prepare:** download [DUT Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV) and convert its labels to YOLO format.
2. **Check:** find test images and videos that also appear in the training data.
3. **Train:** fine-tune YOLO11m for 80 epochs at 960 px.
4. **Evaluate:** score both models on detection, and on tracking against per-frame ground truth.
5. **Visualise:** draw boxes, track IDs, motion trails and a zoomed view of the drone, for one model or both side by side.

```
configs/        ByteTrack and BoT-SORT settings
scripts/        one command-line script per step
src/drone_cv/   overlay, tracking, video I/O, metrics, label conversion
tests/          unit tests (no GPU or dataset needed)
```

## Full results

Clean data has no near-duplicate in the training or validation images. The check is a heuristic.
Precision and recall are at each model's best-F1 confidence, chosen on the same images.

| Test images | Model | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| **Clean (667)** | Base | 0.726 | 0.545 | 0.821 | 0.681 |
| **Clean (667)** | Fine-tuned | **0.946** | **0.728** | 0.952 | 0.916 |
| All (2,200) | Base | 0.633 | 0.440 | 0.803 | 0.571 |
| All (2,200) | Fine-tuned | 0.966 | 0.701 | 0.975 | 0.936 |

| Videos | Model | MOTA | IDF1 | Drone found | ID switches | False positives | Misses |
|---|---|---|---|---|---|---|---|
| **Clean (11)** | Base | 0.648 | 0.419 | 70.9% | 113 | 586 | 3,389 |
| **Clean (11)** | Fine-tuned | **0.855** | **0.651** | **96.5%** | 89 | 1,181 | 411 |
| Leaked (9) | Base | 0.199 | 0.133 | 26.1% | 40 | 626 | 7,822 |
| Leaked (9) | Fine-tuned | 0.603 | 0.577 | 83.0% | 43 | 2,357 | 1,805 |

## Run it yourself

Tested on Windows with an NVIDIA GPU. The trained weights are not included.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .
pytest -q
```

| Step | Command |
|---|---|
| Download the dataset | `python scripts/download_dut.py` |
| Convert the labels | `python scripts/prepare_dataset.py` |
| Find leaked test data | `python scripts/find_leakage.py` |
| Quick training check | `python scripts/train.py --smoke` |
| Full training | `python scripts/train.py --batch 6` |
| Resume training | `python scripts/train.py --resume` |
| Score detection | `python scripts/evaluate.py --clean --models weights/yolo11m.pt runs/detect/drone_ft/weights/best.pt` |
| Track a video | `python scripts/track_video.py --weights runs/detect/drone_ft/weights/best.pt --source clip.mp4 --show` |
| Compare side by side | `python scripts/compare_live.py --source clip.mp4 --save` |

To score tracking, track the DUT videos with each model, then compare:

```powershell
python scripts/track_video.py --weights runs/detect/drone_ft/weights/best.pt --source data/raw/track_img/Anti-UAV-Tracking-V0 --out runs/track_full
python scripts/track_video.py --weights weights/yolo11m.pt --source data/raw/track_img/Anti-UAV-Tracking-V0 --out runs/track_full
python scripts/eval_tracking.py --pred runs/track_full/best runs/track_full/yolo11m --per-video
```

In preview windows, `q` quits and `space` pauses.

**GPU memory on Windows:** with 8 GB, set `--batch 6` yourself. Automatic batch sizing tried sizes that
did not fit, and Windows moved the overflow into system memory, which made it extremely slow.

## Credits and license

- **Dataset:** Zhao et al., *Vision-based Anti-UAV Detection and Tracking*, IEEE T-ITS 2022
  ([paper](https://arxiv.org/abs/2205.10851), [repository](https://github.com/wangdongdut/DUT-Anti-UAV), Apache-2.0).
  The dataset itself is not included here.
- **License:** [AGPL-3.0](LICENSE), because the project builds on Ultralytics YOLO, which uses the same license.
