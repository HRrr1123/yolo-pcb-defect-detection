"""VOC → YOLO 数据转换、类别白名单清洗与清洗报告。

本模块是「独立完成的一项关键改动」，对应：
- 《总体设计文档》3.3 数据清洗规则
- 《详细设计文档》3.1 与 7.1
- docs/05_关键改动说明.md

设计要点：
1. 仅遍历 <object> 节点读取 <name> 与 <bndbox>；<owner><name>idaneel</name>
   等元数据字段天然不会被解析，再叠加 CLASS_TO_ID 白名单双重过滤。
2. clean_box() 校验框合法性并裁剪到图像边界，记录被剔除/裁剪的数量。
3. CleanReport 记录全过程统计，落盘 outputs/metrics/clean_report.json，
   使清洗过程可追溯、可复核。
"""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.utils.config import CLASS_TO_ID, ensure_dir, resolve_path

# 最小框宽高（像素），小于该值的框视为噪声剔除
MIN_BOX_SIZE = 2


@dataclass
class BoxRecord:
    """单个目标框（绝对像素坐标）。"""

    name: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int


@dataclass
class CleanReport:
    """数据清洗与转换统计报告。"""

    total_images: int = 0
    total_boxes: int = 0
    dropped_boxes: int = 0
    clipped_boxes: int = 0
    missing_images: list[str] = field(default_factory=list)
    missing_xml: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, out_path: str | Path) -> Path:
        p = resolve_path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return p


def _text(node: ET.Element | None, tag: str) -> str | None:
    """安全读取子节点文本。"""
    if node is None:
        return None
    child = node.find(tag)
    return child.text.strip() if child is not None and child.text else None


def parse_voc_xml(xml_path: Path) -> tuple[list[BoxRecord], list[str], tuple[int, int]]:
    """解析单个 VOC XML 文件。

    仅遍历 <object> 节点（不会触及 <owner><name>），并校验类别在白名单内。

    Returns:
        (有效框列表, 告警列表, (width, height))
    """
    warnings: list[str] = []
    boxes: list[BoxRecord] = []
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError as exc:
        return boxes, [f"XML 解析失败 {xml_path.name}: {exc}"], (0, 0)

    root = tree.getroot()
    size_node = root.find("size")
    width = int(float(_text(size_node, "width") or 0))
    height = int(float(_text(size_node, "height") or 0))
    if width <= 0 or height <= 0:
        warnings.append(f"{xml_path.name}: 图像尺寸非法 ({width}x{height})")

    # 关键：只遍历 <object>，不读取 <owner> 等其他层级下的 <name>
    for obj in root.findall("object"):
        name = _text(obj, "name")
        if name is None:
            warnings.append(f"{xml_path.name}: <object> 缺少 <name>")
            continue
        if name not in CLASS_TO_ID:
            warnings.append(f"{xml_path.name}: 类别 '{name}' 不在 6 类白名单，已跳过")
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            warnings.append(f"{xml_path.name}: 类别 '{name}' 缺少 <bndbox>")
            continue
        try:
            xmin = int(float(_text(bndbox, "xmin") or -1))
            ymin = int(float(_text(bndbox, "ymin") or -1))
            xmax = int(float(_text(bndbox, "xmax") or -1))
            ymax = int(float(_text(bndbox, "ymax") or -1))
        except ValueError:
            warnings.append(f"{xml_path.name}: 类别 '{name}' 坐标非数值")
            continue
        boxes.append(BoxRecord(name, xmin, ymin, xmax, ymax))
    return boxes, warnings, (width, height)


def clean_box(
    box: BoxRecord, width: int, height: int
) -> tuple[BoxRecord | None, bool]:
    """校验并裁剪单个框。

    Returns:
        (清洗后的框或 None, 是否发生裁剪)
    """
    if width <= 0 or height <= 0:
        return None, False
    xmin, ymin, xmax, ymax = box.xmin, box.ymin, box.xmax, box.ymax
    if xmin >= xmax or ymin >= ymax:
        return None, False
    cxmin, cymin = max(0, xmin), max(0, ymin)
    cxmax, cymax = min(width, xmax), min(height, ymax)
    clipped = (cxmin, cymin, cxmax, cymax) != (xmin, ymin, xmax, ymax)
    if cxmax - cxmin < MIN_BOX_SIZE or cymax - cymin < MIN_BOX_SIZE:
        return None, clipped
    return BoxRecord(box.name, cxmin, cymin, cxmax, cymax), clipped


def to_yolo_line(box: BoxRecord, width: int, height: int) -> str:
    """将绝对像素框转为 YOLO 归一化格式字符串。"""
    cid = CLASS_TO_ID[box.name]
    cx = (box.xmin + box.xmax) / 2.0 / width
    cy = (box.ymin + box.ymax) / 2.0 / height
    w = (box.xmax - box.xmin) / width
    h = (box.ymax - box.ymin) / height
    # 裁剪到 [0, 1] 防止浮点误差
    cx, cy, w, h = (
        min(1.0, max(0.0, cx)),
        min(1.0, max(0.0, cy)),
        min(1.0, max(0.0, w)),
        min(1.0, max(0.0, h)),
    )
    return f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def convert_one(
    stem: str, voc_root: Path, out_root: Path, split: str
) -> tuple[CleanReport, bool]:
    """转换单张图：复制图片、写 YOLO 标签、返回报告与是否成功。"""
    report = CleanReport()
    img_src = voc_root / "JPEGImages" / f"{stem}.jpg"
    xml_src = voc_root / "Annotations" / f"{stem}.xml"
    img_dst_dir = out_root / "images" / split
    lbl_dst_dir = out_root / "labels" / split

    if not xml_src.exists():
        report.missing_xml.append(stem)
        return report, False
    if not img_src.exists():
        report.missing_images.append(stem)
        return report, False

    boxes, warnings, (width, height) = parse_voc_xml(xml_src)
    report.warnings.extend(warnings)

    yolo_lines: list[str] = []
    for box in boxes:
        report.total_boxes += 1
        cleaned, clipped = clean_box(box, width, height)
        if clipped:
            report.clipped_boxes += 1
        if cleaned is None:
            report.dropped_boxes += 1
            continue
        yolo_lines.append(to_yolo_line(cleaned, width, height))

    img_dst_dir.mkdir(parents=True, exist_ok=True)
    lbl_dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(img_src, img_dst_dir / f"{stem}.jpg")
    (lbl_dst_dir / f"{stem}.txt").write_text(
        "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
    )
    report.total_images = 1
    return report, True


def convert_all(
    voc_root: str | Path,
    out_root: str | Path,
    splits: dict[str, list[str]],
    report_path: str | Path = "outputs/metrics/clean_report.json",
) -> CleanReport:
    """按划分转换全部数据并汇总清洗报告。"""
    voc_root = resolve_path(voc_root)
    out_root = resolve_path(out_root)
    total = CleanReport()
    for split, stems in splits.items():
        for stem in stems:
            rep, _ = convert_one(stem, voc_root, out_root, split)
            total.total_images += rep.total_images
            total.total_boxes += rep.total_boxes
            total.dropped_boxes += rep.dropped_boxes
            total.clipped_boxes += rep.clipped_boxes
            total.missing_images.extend(rep.missing_images)
            total.missing_xml.extend(rep.missing_xml)
            total.warnings.extend(rep.warnings)
    total.save(report_path)
    return total


if __name__ == "__main__":
    from src.data.split_dataset import main

    main()
