"""环境自检脚本：检查依赖、GPU、数据集与样例。

CLI: python scripts/setup_env.py
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.config import CLASS_NAMES, DEFAULT_VOC_ROOT, PROJECT_ROOT

REQUIRED = [
    "torch", "torchvision", "ultralytics", "cv2", "numpy",
    "pandas", "matplotlib", "yaml", "PIL", "fastapi", "uvicorn",
    "multipart",
]


def check_dependencies() -> list[str]:
    missing = []
    for mod in REQUIRED:
        ok = importlib.util.find_spec(mod) is not None
        print(f"  [{'OK' if ok else 'MISSING'}] {mod}")
        if not ok:
            missing.append(mod)
    return missing


def check_dataset() -> None:
    voc = DEFAULT_VOC_ROOT
    imgs = voc / "JPEGImages"
    anns = voc / "Annotations"
    n_img = len(list(imgs.glob("*.jpg"))) if imgs.exists() else 0
    n_ann = len(list(anns.glob("*.xml"))) if anns.exists() else 0
    print(f"  数据集路径: {voc}")
    print(f"  图片 {n_img} 张 / 标注 {n_ann} 个；类别: {', '.join(CLASS_NAMES)}")


def main() -> None:
    print("=== 环境自检 ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"项目根: {PROJECT_ROOT}")
    missing = check_dependencies()
    print("=== 数据集 ===")
    check_dataset()
    print("=== GPU ===")
    import torch
    print(f"  torch={torch.__version__}, cuda_available={torch.cuda.is_available()}")
    if missing:
        print("\n[!] 缺少依赖:", ", ".join(missing))
        print("    请先运行: pip install -r requirements.txt")
        sys.exit(1)
    print("\n[OK] 环境自检通过")


if __name__ == "__main__":
    main()
