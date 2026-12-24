"""配置驱动的 YOLOv8 训练入口（CPU 小样本微调）。

CLI:
    python -m src.train
    python -m src.train --epochs 3 --subset 300
    python -m src.train --subset 0            # 0 表示全量训练
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from src.utils.config import load_yaml, resolve_path


def _copy_subset(
    src_images: Path, src_labels: Path, dst_images: Path, dst_labels: Path,
    stems: list[str],
) -> None:
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        img = src_images / f"{stem}.jpg"
        lbl = src_labels / f"{stem}.txt"
        if img.exists():
            shutil.copy2(img, dst_images / img.name)
        if lbl.exists():
            shutil.copy2(lbl, dst_labels / lbl.name)


def prepare_subset(
    data_root: Path, subset_size: int, seed: int,
    val_size: int = 300,
) -> Path:
    """从完整 YOLO 数据集抽样构建 CPU 快速训练子集，返回子集 data.yaml 路径。

    子集目录：data/pcb_yolo_subset/（images/{train,val}, labels/{train,val}）
    """
    rng = random.Random(seed)
    train_imgs = data_root / "images" / "train"
    val_imgs = data_root / "images" / "val"
    train_stems = sorted(p.stem for p in train_imgs.glob("*.jpg"))
    val_stems = sorted(p.stem for p in val_imgs.glob("*.jpg"))
    if subset_size > 0 and subset_size < len(train_stems):
        train_stems = rng.sample(train_stems, subset_size)
    if val_size > 0 and val_size < len(val_stems):
        val_stems = rng.sample(val_stems, val_size)

    sub_root = resolve_path("data/pcb_yolo_subset")
    _copy_subset(train_imgs, data_root / "labels" / "train",
                 sub_root / "images" / "train", sub_root / "labels" / "train",
                 train_stems)
    _copy_subset(val_imgs, data_root / "labels" / "val",
                 sub_root / "images" / "val", sub_root / "labels" / "val",
                 val_stems)

    sub_yaml = {
        "path": "data/pcb_yolo_subset",
        "train": "images/train",
        "val": "images/val",
        "test": str((data_root / "images" / "test").as_posix()),
        "nc": 6,
        "names": {
            0: "missing_hole", 1: "mouse_bite", 2: "open_circuit",
            3: "short", 4: "spur", 5: "spurious_copper",
        },
    }
    from src.utils.config import dump_yaml
    out = resolve_path("configs/data_subset.yaml")
    dump_yaml(sub_yaml, out)
    print(f"[子集] 训练集 {len(train_stems)} 张, 验证集 {len(val_stems)} 张 -> {out}")
    return out


def build_train_args(cfg: dict, data_yaml: Path) -> dict:
    """组装 Ultralytics model.train() 参数。"""
    keys = [
        "epochs", "imgsz", "batch", "lr0", "device", "seed", "workers",
        "project", "name", "exist_ok",
    ]
    args = {k: cfg[k] for k in keys if k in cfg}
    args["data"] = str(data_yaml)
    # Ultralytics 对相对 project 会拼到 runs/detect 下，统一解析为绝对路径
    if "project" in args:
        args["project"] = str(resolve_path(args["project"]))
    return args


def train(cfg_path: str | Path = "configs/train.yaml") -> dict:
    """执行训练并归档最优权重与训练摘要。"""
    from ultralytics import YOLO

    cfg = load_yaml(cfg_path)
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    full_data = resolve_path(cfg.get("data", "configs/data.yaml"))
    data_root = resolve_path(load_yaml(full_data).get("path", "data/pcb_yolo"))
    subset_size = cfg.get("subset_size")
    if subset_size:
        data_yaml = prepare_subset(data_root, int(subset_size), seed)
    else:
        data_yaml = full_data

    model_name = cfg.get("model", "yolov8n.pt")
    print(f"[训练] 加载模型 {model_name} (device={cfg.get('device', 'cpu')})")
    model = YOLO(model_name)
    args = build_train_args(cfg, data_yaml)
    print(f"[训练] 参数: {args}")

    t0 = time.time()
    results = model.train(**args)
    elapsed = time.time() - t0

    # 归档最优权重
    save_dir = Path(results.save_dir)
    best_src = save_dir / "weights" / "best.pt"
    dst = resolve_path("outputs/weights/best.pt")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if best_src.exists():
        shutil.copy2(best_src, dst)

    metrics = getattr(results, "results_dict", {}) or {}
    summary = {
        "model": model_name,
        "data": str(data_yaml),
        "subset_size": subset_size,
        "epochs": args.get("epochs"),
        "device": args.get("device"),
        "elapsed_sec": round(elapsed, 2),
        "best_weights": str(dst) if dst.exists() else str(best_src),
        "metrics": {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                    for k, v in metrics.items()},
        "save_dir": str(save_dir),
    }
    summary_path = resolve_path("outputs/metrics/train_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[训练] 完成，耗时 {elapsed:.1f}s，最优权重: {summary['best_weights']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8 PCB 缺陷检测训练")
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--subset", type=int, default=None, help="训练子集张数，0 表示全量")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg_path = resolve_path(args.config)
    if any(v is not None for v in (args.epochs, args.subset, args.device)):
        cfg = load_yaml(cfg_path)
        if args.epochs is not None:
            cfg["epochs"] = args.epochs
        if args.subset is not None:
            cfg["subset_size"] = args.subset
        if args.device is not None:
            cfg["device"] = args.device
        from src.utils.config import dump_yaml
        override = resolve_path("configs/train_override.yaml")
        dump_yaml(cfg, override)
        cfg_path = override
    train(cfg_path)


if __name__ == "__main__":
    main()
