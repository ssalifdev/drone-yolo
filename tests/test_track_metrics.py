import numpy as np
import pytest

from drone_cv.track_metrics import aggregate, evaluate_sequence, load_dut_gt, load_mot

B = np.array([0, 0, 10, 10], np.float32)
FAR = np.array([100, 100, 110, 110], np.float32)


def test_perfect_single_track():
    gt = {1: B, 2: B, 3: B}
    preds = {f: [(1, B)] for f in gt}
    r = evaluate_sequence(gt, preds)
    assert r["mota"] == 1.0 and r["idf1"] == 1.0 and r["id_switches"] == 0 and r["coverage"] == 1.0


def test_id_switch_and_idf1():
    gt = {1: B, 2: B, 3: B, 4: B}
    preds = {1: [(1, B)], 2: [(1, B)], 3: [(2, B)], 4: [(2, B)]}
    r = evaluate_sequence(gt, preds)
    assert r["id_switches"] == 1
    assert r["mota"] == pytest.approx(0.75)
    assert r["idf1"] == pytest.approx(0.5)  # best id covers 2 of 4 frames


def test_absent_frames_count_false_positives_only():
    gt = {1: B, 2: None}
    preds = {1: [(1, B)], 2: [(1, FAR)]}
    r = evaluate_sequence(gt, preds)
    assert (r["gt_frames"], r["tp"], r["fp"], r["fn"]) == (1, 1, 1, 0)


def test_miss_and_wrong_location():
    gt = {1: B, 2: B}
    preds = {2: [(3, FAR)]}
    r = evaluate_sequence(gt, preds)
    assert (r["tp"], r["fn"], r["fp"]) == (0, 2, 1)
    assert r["coverage"] == 0.0


def test_loaders(tmp_path):
    g = tmp_path / "v_gt.txt"
    g.write_text(" 10 20 5 5\n -100 -100 -100 -100\n")
    gt = load_dut_gt(g)
    assert gt[1].tolist() == [10, 20, 15, 25] and gt[2] is None
    m = tmp_path / "v_mot.txt"
    m.write_text("1,7,10.0,20.0,5.0,5.0,0.9,-1,-1,-1\n")
    p = load_mot(m)
    assert p[1][0][0] == 7 and p[1][0][1].tolist() == [10, 20, 15, 25]
    assert load_mot(tmp_path / "missing.txt") == {}


def test_aggregate_weights_by_frames():
    a = evaluate_sequence({1: B}, {1: [(1, B)]})
    b = evaluate_sequence({1: B, 2: B, 3: B}, {})
    agg = aggregate({"a": a, "b": b})
    assert agg["coverage"] == pytest.approx(0.25)
