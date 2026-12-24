"""可视化工具：画检测框、标注抽检图、混淆矩阵与 PR 曲线。

对应《详细设计文档》3.3。
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from src.utils.config import CLASS_NAMES, ID_TO_CLASS, resolve_path

# 6 类固定配色 (BGR)
COLORS_BGR: list[tuple[int, int, int]] = [
    (0, 0, 255),    # missing_hole - 红
    (0, 165, 255),  # mouse_bite - 橙
    (255, 0, 0),    # open_circuit - 蓝
    (0, 255, 255),  # short - 黄
    (0, 255, 0),    # spur - 绿
    (255, 0, 255),  # spurious_copper - 品红
]


def _color_for(label: str | int) -> tuple[int, int, int]:
    if isinstance(label, int):
        return COLORS_BGR[label % len(COLORS_BGR)]
    if label in CLASS_NAMES:
        return COLORS_BGR[CLASS_NAMES.index(label)]
    return COLORS_BGR[0]


def draw_boxes(
    image: np.ndarray,
    boxes: Sequence[tuple[float, float, float, float]],
    labels: Sequence[str | int],
    scores: Sequence[float] | None = None,
    normalized: bool = False,
    thickness: int = 2,
    font_scale: float = 0.5,
) -> np.ndarray:
    """在 BGR 图像上绘制矩形框与类别标签，返回新图像（不修改输入）。

    Args:
        boxes: [(x1, y1, x2, y2)]，normalized=True 时为 0~1 的 YOLO 格式
               (cx, cy, w, h)
        labels: 与 boxes 等长的类别名或 class_id
        scores: 可选置信度，与 boxes 等长
    """
    import cv2

    canvas = image.copy()
    h, w = canvas.shape[:2]
    for i, box in enumerate(boxes):
        if normalized:
            cx, cy, bw, bh = box
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
        else:
            x1, y1, x2, y2 = (int(v) for v in box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        color = _color_for(labels[i])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        name = (
            labels[i]
            if isinstance(labels[i], str)
            else ID_TO_CLASS.get(int(labels[i]), str(labels[i]))
        )
        text = f"{name} {scores[i]:.2f}" if scores is not None else str(name)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        # 框贴近顶部时把标签放到框内下方，避免文字被裁切
        if y1 >= th + 8:
            ty = y1 - 4
            label_top = ty - th - 4
        else:
            ty = y2 + th + 2
            label_top = y2 + 2
        cv2.rectangle(canvas, (x1, label_top), (x1 + tw + 4, label_top + th + 6), color, -1)
        cv2.putText(
            canvas, text, (x1 + 2, label_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA,
        )
    return canvas


def make_sample_grid(
    samples_dir: str | Path = "samples",
    out_dir: str | Path = "samples",
) -> list[Path]:
    """为 samples/ 中每类样本生成「原图 + 标注框」对照图 preview_<class>.jpg。"""
    import cv2

    from src.data.voc2yolo import parse_voc_xml

    samples_dir = resolve_path(samples_dir)
    out_dir = resolve_path(out_dir)
    created: list[Path] = []
    for name in CLASS_NAMES:
        img_path = samples_dir / f"{name}.jpg"
        xml_path = samples_dir / f"{name}.xml"
        if not (img_path.exists() and xml_path.exists()):
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        boxes, _, (width, height) = parse_voc_xml(xml_path)
        if width <= 0 or height <= 0:
            height, width = image.shape[:2]
        abs_boxes = [(b.xmin, b.ymin, b.xmax, b.ymax) for b in boxes]
        labels = [b.name for b in boxes]
        annotated = draw_boxes(image, abs_boxes, labels)
        out_path = out_dir / f"preview_{name}.jpg"
        cv2.imwrite(str(out_path), annotated)
        created.append(out_path)
    return created


def plot_confusion_matrix(
    cm: np.ndarray,
    names: Sequence[str] = CLASS_NAMES,
    out_path: str | Path = "outputs/metrics/confusion_matrix.png",
    title: str = "Confusion Matrix",
) -> Path:
    """绘制混淆矩阵热力图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)
    ax.set(xticks=range(len(names)), yticks=range(len(names)),
           xticklabels=names, yticklabels=names, title=title,
           ylabel="True", xlabel="Predicted")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size and cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(int(cm[i, j]), "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_pr_curve(
    pr_points: Iterable[tuple[float, float]],
    ap: float | None = None,
    out_path: str | Path = "outputs/metrics/pr_curve.png",
    title: str = "PR Curve",
) -> Path:
    """绘制 PR 曲线。pr_points 为 [(recall, precision)]。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = list(pr_points)
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    if points:
        recalls, precisions = zip(*points)
        ax.plot(recalls, precisions, color="#2563eb", linewidth=2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{title}" + (f" (AP={ap:.3f})" if ap is not None else ""))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
