import cv2
import numpy as np
import pytest

from drone_cv.video_io import FrameSource, fit_width, list_sources, make_writer, side_by_side


def test_side_by_side_resizes_right_to_left_height():
    left = np.zeros((100, 200, 3), np.uint8)
    right = np.zeros((50, 80, 3), np.uint8)
    out = side_by_side(left, right, divider=4)
    assert out.shape == (100, 200 + 4 + 160, 3)


def test_fit_width_only_downscales():
    f = np.zeros((100, 400, 3), np.uint8)
    assert fit_width(f, 200).shape == (50, 200, 3)
    assert fit_width(f, 1000).shape == f.shape


def test_image_folder_source(tmp_path):
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i:04d}.jpg"), np.full((40, 60, 3), i * 50, np.uint8))
    src = FrameSource(tmp_path)
    frames = list(src)
    assert (src.width, src.height, src.frame_count) == (60, 40, 3)
    assert len(frames) == 3
    assert list_sources(tmp_path) == [tmp_path]


def test_video_roundtrip(tmp_path):
    path = tmp_path / "clip.mp4"
    w = make_writer(path, 10, (64, 48))
    for _ in range(5):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    with FrameSource(path) as src:
        assert (src.width, src.height) == (64, 48)
        assert len(list(src)) == 5


def test_missing_source_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        FrameSource(tmp_path / "nope.mp4")
