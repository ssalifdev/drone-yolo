"""Find evaluation data that also appears (near-identically) in train/val.

DUT Anti-UAV's official splits share scenes: many test images, and several tracking
videos, are neighbouring frames of training images. Scores on those measure memory,
not generalisation. Images are compared with a 256-bit difference hash.

Writes data/dut_yolo/leakage.json, read by evaluate.py and eval_tracking.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

IMAGES = Path("data/dut_yolo/images")
VIDEOS = Path("data/raw/track_img/Anti-UAV-Tracking-V0")
OUT = Path("data/dut_yolo/leakage.json")
CLEAN_MIN_BITS = 40  # a test image is clean only if it differs by more than this from all train+val images
NEAR_BITS = 20  # a video frame this close to a train/val image is a near-duplicate
MAX_NEAR_FRACTION = 0.05  # videos above this share of near-duplicate frames are leaked
FRAME_STEP = 10
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint16)


def dhash(path: Path) -> np.ndarray:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot read image: {path}")
    small = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1])


def main() -> None:
    seen = np.stack([dhash(p) for s in ("train", "val") for p in sorted((IMAGES / s).glob("*.jpg"))])

    def distance(path: Path) -> int:
        return int(POPCOUNT[seen ^ dhash(path)].sum(1).min())

    test = sorted((IMAGES / "test").glob("*.jpg"))
    clean = [p.name for p in test if distance(p) > CLEAN_MIN_BITS]
    print(f"test: {len(clean)} of {len(test)} images are clean")

    clean_videos, leaked_videos = [], []
    for video in sorted(p for p in VIDEOS.iterdir() if p.is_dir()):
        near = np.mean([distance(f) <= NEAR_BITS for f in sorted(video.glob("*.jpg"))[::FRAME_STEP]])
        (leaked_videos if near > MAX_NEAR_FRACTION else clean_videos).append(video.name)
        print(f"{video.name}: {100 * near:.1f}% near-duplicate frames")
    print(f"clean videos: {clean_videos}\nleaked videos: {leaked_videos}")
    OUT.write_text(json.dumps(
        {"test_clean": clean, "clean_videos": clean_videos, "leaked_videos": leaked_videos}, indent=1))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
