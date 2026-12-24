"""推理数据结构与结果统计测试。"""

import numpy as np

from src.infer import Detection, InferenceResult
from src.utils.viz import draw_boxes


def test_inference_result_counts():
    dets = [
        Detection(0, "missing_hole", 0.9, (1, 2, 10, 20)),
        Detection(0, "missing_hole", 0.8, (5, 6, 15, 25)),
        Detection(3, "short", 0.7, (30, 40, 50, 60)),
    ]
    counts = {}
    for d in dets:
        counts[d.class_name] = counts.get(d.class_name, 0) + 1
    r = InferenceResult("test.jpg", dets, counts, len(dets), 12.5)
    assert r.total == 3
    assert r.counts == {"missing_hole": 2, "short": 1}
    assert r.to_dict()["detections"][0]["class_name"] == "missing_hole"


def test_draw_boxes_keeps_shape():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    out = draw_boxes(img, [(10, 10, 40, 40)], ["missing_hole"], [0.9])
    assert out.shape == img.shape
    # 输入未被就地修改
    assert img.sum() == 0
    assert out.sum() > 0
