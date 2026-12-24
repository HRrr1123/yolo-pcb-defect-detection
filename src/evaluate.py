"""模型评估：测试集指标、混淆矩阵、PR 曲线与误判样本导出。

CLI:
    python -m src.evaluate
    python -m src.evaluate --weights outputs/weights/best.pt --limit 300
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

from src.utils.config import CLASS_NAMES, ID_TO_CLASS, load_yaml, resolve_path
from src.utils.viz import plot_confusion_matrix, plot_pr_curve


def _pick_weights(weights: str | Path | None) -> tuple[Path, str]:
    """返回 (权重路径, 来源标记)。"""
    if weights is not None:
        return resolve_path(weights), "custom"
    best = resolve_path("outputs/weights/best.pt")
    if best.exists():
        return best, "trained"
    return Path("yolov8n.pt"), "pretrained_coco"


def _extract_metrics(results) -> dict:
    """兼容 Ultralytics 8.x 不同版本的指标字段。"""
    box = getattr(results, "box", None)
    rd = getattr(results, "results_dict", {}) or {}

    def pick(*keys, default=0.0):
        for k in keys:
            if box is not None and hasattr(box, k):
                v = getattr(box, k)
                if isinstance(v, (int, float, np.floating)):
                    return float(v)
            if k in rd:
                v = rd[k]
                if isinstance(v, (int, float, np.floating)):
                    return float(v)
        return default

    map50 = pick("map50", "metrics/mAP50(B)")
    map50_95 = pick("map", "map5095", "metrics/mAP50-95(B)")
    precision = pick("mp", "metrics/precision(B)")
    recall = pick("mr", "metrics/recall(B)")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    ap50 = getattr(box, "ap50", None) if box is not None else None
    if ap50 is None:
        ap50 = [rd.get(f"metrics/AP50_{n}", 0.0) for n in CLASS_NAMES]
    per_class = {
        CLASS_NAMES[i]: round(float(ap50[i]), 4)
        for i in range(min(len(CLASS_NAMES), len(ap50)))
    }
    return {
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_class_ap50": per_class,
    }


def _extract_pr_points(results) -> list[tuple[float, float]]:
    """提取总体 PR 曲线点。"""
    box = getattr(results, "box", None)
    curves = getattr(box, "curves", None) if box is not None else None
    if curves is None:
        return []
    recall = np.asarray(getattr(curves, "recall", []), dtype=float).ravel()
    precision = np.asarray(getattr(curves, "precision", []), dtype=float).ravel()
    n = min(len(recall), len(precision))
    return [(float(recall[i]), float(precision[i])) for i in range(n)]


def export_misclassified(
    model, image_dir: Path, out_dir: Path, conf: float = 0.25, iou: float = 0.45,
    max_samples: int = 20,
) -> list[dict]:
    """从图片目录中抽取检测数量异常/低置信度的样本，记录用于定性分析。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(image_dir.glob("*.jpg"))[: max_samples * 6]
    records: list[dict] = []
    for img in images:
        if len(records) >= max_samples:
            break
        res = model.predict(str(img), conf=conf, iou=iou, verbose=False)[0]
        boxes = res.boxes
        n = len(boxes) if boxes is not None else 0
        confs = [float(c) for c in boxes.conf] if boxes is not None else []
        low_conf = any(c < 0.5 for c in confs)
        # 记录低置信度或零检测的样本作为复核候选
        if n == 0 or low_conf:
            dst = out_dir / img.name
            shutil.copy2(img, dst)
            records.append({
                "file": img.name,
                "detections": n,
                "min_confidence": round(min(confs), 4) if confs else None,
                "reason": "no_detection" if n == 0 else "low_confidence",
            })
    (out_dir / "misclassified.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return records


def _make_limited_data_yaml(
    data_yaml: Path, split: str, limit: int, out_dir: Path
) -> Path:
    """生成仅含前 limit 张图片的临时 data.yaml（兼容新版 Ultralytics val）。"""
    cfg = load_yaml(data_yaml)
    img_dir = resolve_path(cfg["path"]) / cfg.get(split, f"images/{split}")
    images = sorted(img_dir.glob("*.jpg"))[:limit]
    list_file = out_dir / f"eval_{split}_{limit}_list.txt"
    list_file.write_text("\n".join(str(p.resolve()) for p in images), encoding="utf-8")
    limited = dict(cfg)
    limited[split] = str(list_file)
    limited["path"] = str(resolve_path(cfg["path"]).resolve())
    out_yaml = out_dir / f"eval_{split}_{limit}.yaml"
    from src.utils.config import dump_yaml
    dump_yaml(limited, out_yaml)
    return out_yaml


def evaluate(
    weights: str | Path | None = None,
    data_yaml: str | Path = "configs/data.yaml",
    split: str = "test",
    conf: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 640,
    limit: int = 0,
    out_dir: str | Path = "outputs/metrics",
) -> dict:
    """在独立测试集上评估模型并产出指标、图表与误判样本。"""
    from ultralytics import YOLO

    w_path, source = _pick_weights(weights)
    data_path = resolve_path(data_yaml)
    out = resolve_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 新版 Ultralytics 的 val() 不再支持 limit 参数，改用临时图片清单实现子集评估
    eval_data = data_path
    if limit > 0:
        eval_data = _make_limited_data_yaml(data_path, split, limit, out)

    model = YOLO(str(w_path))
    kwargs = dict(data=str(eval_data), split=split, conf=conf, iou=iou,
                  imgsz=imgsz, device="cpu", workers=0, plots=False, verbose=False)

    t0 = time.time()
    results = model.val(**kwargs)
    elapsed = time.time() - t0

    metrics = _extract_metrics(results)
    metrics.update({
        "weights": str(w_path),
        "weights_source": source,
        "data": str(data_path),
        "split": split,
        "limit": limit,
        "conf": conf,
        "iou": iou,
        "elapsed_sec": round(elapsed, 2),
        "evaluated_images": limit if limit > 0 else "all",
    })

    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            if isinstance(v, (int, float, str)):
                writer.writerow([k, v])

    cm = getattr(results, "confusion_matrix", None)
    cm_mat = getattr(cm, "matrix", None) if cm is not None else None
    if cm_mat is not None:
        mat = np.asarray(cm_mat)
        # Ultralytics 混淆矩阵含背景类，取前 6x6 对应 6 个缺陷类
        n = len(CLASS_NAMES)
        if mat.shape[0] >= n and mat.shape[1] >= n:
            plot_confusion_matrix(mat[:n, :n], CLASS_NAMES, out / "confusion_matrix.png")
            metrics["confusion_matrix"] = mat[:n, :n].astype(int).tolist()

    pr = _extract_pr_points(results)
    if pr:
        plot_pr_curve(pr, ap=metrics["map50"], out_path=out / "pr_curve.png")

    # 抽样误判/低置信度样本（仅当 limit 未限制或目录可读时）
    try:
        data_cfg = load_yaml(data_path)
        img_dir = resolve_path(data_cfg["path"]) / data_cfg.get(split, f"images/{split}")
        if img_dir.exists():
            recs = export_misclassified(model, img_dir, out / "misclassified", conf, iou)
            metrics["misclassified_samples"] = len(recs)
    except Exception as exc:  # noqa: BLE001
        metrics["misclassified_error"] = str(exc)

    (out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== 评估完成 ===")
    print(f"权重来源     : {source} ({w_path})")
    print(f"mAP@0.5      : {metrics['map50']:.4f}")
    print(f"mAP@0.5:0.95 : {metrics['map50_95']:.4f}")
    print(f"Precision    : {metrics['precision']:.4f}")
    print(f"Recall       : {metrics['recall']:.4f}")
    print(f"F1           : {metrics['f1']:.4f}")
    print(f"耗时         : {metrics['elapsed_sec']}s")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="评估 YOLOv8 PCB 缺陷检测模型")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--limit", type=int, default=0, help="限制评估图片数，0 表示全部")
    args = parser.parse_args()
    evaluate(args.weights, args.data, args.split, args.conf, args.iou,
             args.imgsz, args.limit)


if __name__ == "__main__":
    main()
