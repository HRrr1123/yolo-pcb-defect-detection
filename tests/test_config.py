"""配置一致性测试。"""

from src.utils.config import CLASS_NAMES, CLASS_TO_ID, ID_TO_CLASS, load_yaml


def test_data_yaml_matches_class_names():
    d = load_yaml("configs/data.yaml")
    assert d["nc"] == 6
    assert len(CLASS_NAMES) == 6
    assert [d["names"][i] for i in range(6)] == CLASS_NAMES
    assert CLASS_TO_ID == {name: i for i, name in enumerate(CLASS_NAMES)}
    assert ID_TO_CLASS == {i: name for i, name in enumerate(CLASS_NAMES)}


def test_train_yaml_keys():
    c = load_yaml("configs/train.yaml")
    for key in ("model", "data", "epochs", "imgsz", "device", "seed", "subset_size"):
        assert key in c
