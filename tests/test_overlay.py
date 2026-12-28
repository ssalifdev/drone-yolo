import numpy as np

from drone_cv.overlay import Detection, FpsMeter, TrackOverlay, color_for_id


def blank(h=240, w=320):
    return np.zeros((h, w, 3), np.uint8)


def test_draw_returns_copy_and_does_not_mutate_input():
    frame = blank()
    out = TrackOverlay("t").draw(frame, [Detection((50, 50, 90, 90), 0.9, "drone", 1)], fps=30)
    assert out.shape == frame.shape
    assert frame.sum() == 0
    assert out.sum() > 0


def test_unique_ids_and_trails_accumulate():
    ov = TrackOverlay("t", show_inset=False)
    for x in range(0, 50, 10):
        ov.draw(blank(), [Detection((x, 100, x + 10, 110), 0.8, "drone", 7),
                          Detection((200, 50, 210, 60), 0.5, "drone", 9)])
    assert ov.unique_ids == {7, 9}
    assert len(ov._trails[7]) == 5


def test_stale_trails_are_dropped():
    ov = TrackOverlay("t", trail_len=3, show_inset=False)
    ov.draw(blank(), [Detection((0, 0, 10, 10), 0.9, "drone", 1)])
    for _ in range(5):
        ov.draw(blank(), [])
    assert 1 not in ov._trails
    assert ov.unique_ids == {1}  # still counted as seen


def test_untracked_detection_and_empty_frame_ok():
    ov = TrackOverlay("t")
    ov.draw(blank(), [Detection((5, 5, 8, 8), 0.3, "bird", None)])
    ov.draw(blank(), [])
    assert ov.unique_ids == set()


def test_tiny_box_at_image_edge_does_not_crash():
    ov = TrackOverlay("t")
    out = ov.draw(blank(), [Detection((0, 0, 3, 3), 0.9, "drone", 2), Detection((317, 237, 320, 240), 0.8, "drone", 3)])
    assert out.shape == (240, 320, 3)


def test_color_for_id_stable():
    assert color_for_id(3) == color_for_id(3)
    assert color_for_id(None) != color_for_id(0)


def test_fps_meter_ema():
    m = FpsMeter(alpha=0.5)
    assert m.update(0.1) == 10.0
    assert m.update(0.05) == 15.0
