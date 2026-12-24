"""评估模块辅助函数测试（IoU 计算与指标解析）。"""

import numpy as np

from src.evaluate import _box_iou, _extract_metrics, _extract_pr_points


def test_box_iou_basic():
    a = (0.0, 0.0, 10.0, 10.0)
    assert abs(_box_iou(a, a) - 1.0) < 1e-9
    assert abs(_box_iou(a, (5.0, 0.0, 15.0, 10.0)) - 1.0 / 3.0) < 1e-9
    assert _box_iou(a, (20.0, 20.0, 30.0, 30.0)) == 0.0
    assert _box_iou(a, (0.0, 0.0, 0.0, 0.0)) == 0.0


def test_extract_metrics_with_ap_class_index():
    """Ultralytics 8.4.x 仅返回有预测类别的 AP，需按 ap_class_index 还原类别名。"""
    class Box:
        map50 = 0.7029
        map = 0.2859
        mp = 0.8479
        mr = 0.7203
        ap50 = np.array([0.98, 0.6359])
        ap_class_index = np.array([0, 4])

    class Res:
        box = Box()
        results_dict = {}

    m = _extract_metrics(Res())
    assert m["map50"] == 0.7029
    assert m["per_class_ap50"] == {"missing_hole": 0.98, "spur": 0.6359}
    assert m["f1"] > 0.7


def test_extract_pr_points_legacy():
    class Curves:
        recall = [0.0, 0.5, 1.0]
        precision = [1.0, 0.8, 0.0]

    class Box:
        curves = Curves()

    class Res:
        box = Box()

    assert _extract_pr_points(Res()) == [(0.0, 1.0), (0.5, 0.8), (1.0, 0.0)]
