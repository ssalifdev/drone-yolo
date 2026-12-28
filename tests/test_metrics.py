import numpy as np
import pytest

from drone_cv.metrics import DetectionAccumulator, average_precision, box_iou, match_predictions, size_bin


def test_box_iou_identical_and_disjoint():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]], np.float32)
    iou = box_iou(a, b)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(0.0)
    assert iou[0, 2] == pytest.approx(50 / 150)


def test_match_prefers_higher_confidence_and_no_double_match():
    gt = np.array([[0, 0, 10, 10]], np.float32)
    preds = np.array([[0, 0, 10, 10], [1, 1, 10, 10]], np.float32)
    tp, hit = match_predictions(preds, np.array([0.4, 0.9]), gt, np.array([0.5]))
    assert tp[:, 0].tolist() == [False, True]  # higher-conf box wins the single GT
    assert hit[:, 0].tolist() == [True]


def test_average_precision_perfect_and_empty():
    assert average_precision(np.array([True, True]), np.array([0.9, 0.8]), 2) == pytest.approx(1.0)
    assert average_precision(np.array([], bool), np.array([]), 3) == 0.0
    assert np.isnan(average_precision(np.array([], bool), np.array([]), 0))


def test_accumulator_perfect_detector():
    acc = DetectionAccumulator()
    gt = np.array([[10, 10, 20, 20], [50, 50, 150, 150]], np.float32)
    acc.add(gt.copy(), np.array([0.9, 0.8]), gt)
    acc.add(np.zeros((0, 4)), np.zeros(0), np.zeros((0, 4)))  # empty background image
    s = acc.summary()
    assert s["mAP50"] == pytest.approx(1.0)
    assert s["mAP50_95"] == pytest.approx(1.0)
    assert s["precision"] == pytest.approx(1.0) and s["recall"] == pytest.approx(1.0)
    assert s["recall_by_size"]["tiny(<16px)"] == (1.0, 1)
    assert s["recall_by_size"]["large(>96px)"] == (1.0, 1)


def test_accumulator_counts_missed_gt():
    acc = DetectionAccumulator()
    acc.add(np.zeros((0, 4)), np.zeros(0), np.array([[0, 0, 40, 40]], np.float32))
    s = acc.summary()
    assert s["mAP50"] == 0.0 and s["recall"] == 0.0
    assert s["recall_by_size"]["medium(32-96px)"] == (0.0, 1)


def test_size_bin_edges():
    assert size_bin(np.array([0, 0, 15, 15])) == "tiny(<16px)"
    assert size_bin(np.array([0, 0, 16, 16])) == "small(16-32px)"
