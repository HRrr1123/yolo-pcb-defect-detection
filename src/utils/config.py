"""配置管理与公共常量。

对应《详细设计文档》1.1 类别常量、1.2 路径约定。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VOC_ROOT = Path(os.environ.get("PCB_VOC_ROOT", "D:/biyesheji/DS/VOC_PCB"))

CLASS_NAMES: list[str] = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]
CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}

CLASS_NAMES_CN: dict[str, str] = {
    "missing_hole": "缺孔",
    "mouse_bite": "鼠咬",
    "open_circuit": "断路",
    "short": "短路",
    "spur": "毛刺",
    "spurious_copper": "多余铜",
}


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置，返回字典；文件不存在时抛 FileNotFoundError。"""
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def dump_yaml(data: dict[str, Any], path: str | Path) -> None:
    """写出 YAML 配置，自动创建父目录。"""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def resolve_path(path: str | Path) -> Path:
    """将相对路径解析到项目根目录，绝对路径原样返回。"""
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def ensure_dir(path: str | Path) -> Path:
    """创建目录（若不存在）并返回 Path。"""
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
