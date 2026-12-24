"""读取 ImageSets/Main 划分，生成标准 YOLO 数据集与 data.yaml。

CLI: python -m src.data.split_dataset
"""

from __future__ import annotations

import argparse

from src.data.voc2yolo import convert_all
from src.utils.config import (
    CLASS_NAMES,
    DEFAULT_VOC_ROOT,
    dump_yaml,
    ensure_dir,
    resolve_path,
)

SPLITS = ("train", "val", "test")


def read_split_ids(voc_root, split: str) -> list[str]:
    """读取 ImageSets/Main/{split}.txt，去空行与重复并保持顺序。"""
    path = resolve_path(voc_root) / "ImageSets" / "Main" / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"划分文件不存在: {path}")
    seen: set[str] = set()
    result: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stem = line.strip()
        if stem and stem not in seen:
            seen.add(stem)
            result.append(stem)
    return result


def build_data_yaml(out_root) -> dict:
    """生成 Ultralytics 标准 data.yaml 内容。"""
    rel = out_root.relative_to(resolve_path(".")) if out_root.is_absolute() else out_root
    return {
        "path": str(rel).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }


def build_dataset(
    voc_root: str | Path = DEFAULT_VOC_ROOT,
    out_root: str | Path = "data/pcb_yolo",
    data_yaml: str | Path = "configs/data.yaml",
):
    """端到端构建 YOLO 数据集并返回清洗报告。"""
    voc_root = resolve_path(voc_root)
    out_root = resolve_path(out_root)
    ensure_dir(out_root)
    splits = {s: read_split_ids(voc_root, s) for s in SPLITS}
    report = convert_all(voc_root, out_root, splits)
    dump_yaml(build_data_yaml(out_root), data_yaml)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="VOC → YOLO 数据集转换")
    parser.add_argument("--voc-root", default=str(DEFAULT_VOC_ROOT))
    parser.add_argument("--out-root", default="data/pcb_yolo")
    parser.add_argument("--data-yaml", default="configs/data.yaml")
    args = parser.parse_args()

    report = build_dataset(args.voc_root, args.out_root, args.data_yaml)
    print("=== 数据转换完成 ===")
    print(f"图片总数      : {report.total_images}")
    print(f"标注框总数    : {report.total_boxes}")
    print(f"剔除异常框    : {report.dropped_boxes}")
    print(f"裁剪越界框    : {report.clipped_boxes}")
    print(f"缺失图片/XML  : {len(report.missing_images)} / {len(report.missing_xml)}")
    print(f"告警条数      : {len(report.warnings)}")
    print(f"data.yaml     : {resolve_path(args.data_yaml)}")


if __name__ == "__main__":
    main()
