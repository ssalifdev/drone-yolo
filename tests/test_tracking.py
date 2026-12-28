import pytest

pytest.importorskip("ultralytics")

from drone_cv.tracking import COCO_DRONE_PROXY, drone_class_ids, is_drone_model  # noqa: E402


def test_finetuned_model_uses_its_drone_class():
    names = {0: "drone"}
    assert is_drone_model(names)
    assert drone_class_ids(names) == [0]


def test_single_class_model_counts_as_drone_model():
    names = {0: "item"}
    assert is_drone_model(names)
    assert drone_class_ids(names) == [0]


def test_coco_model_uses_proxy_classes():
    names = {i: f"c{i}" for i in range(80)}
    names.update(COCO_DRONE_PROXY)
    assert not is_drone_model(names)
    assert drone_class_ids(names) == [4, 14, 33]


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        drone_class_ids({0: "cat", 1: "dog"})
