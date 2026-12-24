# 基于 YOLO 的 PCB 表面缺陷检测系统设计与实现

江西水利电力大学 · 大数据综合实训项目。独立交付一个**可运行、可复核**的 PCB 表面缺陷检测系统：数据清洗与格式转换 → 模型训练与评估 → 推理检测 → 轻量 Web 演示界面。

## 功能与指标

- 数据集：PKU-Market-PCB（VOC 格式，10668 张 600×600 图，6 类缺陷、21664 个框）。
- 算法：Ultralytics YOLOv8n + 官方预训练权重 CPU 微调。
- 评价：mAP@0.5、mAP@0.5:0.95、Precision/Recall/F1、每类 AP、混淆矩阵、PR 曲线、误判样本。
- 界面：FastAPI + 单页前端，支持上传检测、缺陷统计、历史记录回看。

## 目录结构

```
docs/        总体/详细设计文档、里程碑与进度、AI 决策记录、关键改动说明
configs/     data.yaml、train.yaml
src/         数据转换、训练、评估、推理、Web 服务及前端
scripts/     环境自检与一键运行脚本
tests/       单元测试与集成测试
samples/     可分享样例
data/        转换后的 YOLO 数据集（运行时生成，不入库）
outputs/     权重、指标、图表、检测记录（运行时生成，不入库）
```

## 环境说明

本项目在 **Python 3.12（CPU）** 环境下开发验证，推荐直接使用本机已配置好的
`C:\Program Files\Python312\python.exe`（已含 torch 2.7.1+cpu、torchvision、
ultralytics、opencv-python、numpy、pandas、matplotlib、PyYAML、fastapi、uvicorn、
python-multipart、pytest、httpx）。

若在全新环境安装：

```bash
# 1. 安装 CPU 版 PyTorch（无 GPU 环境）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# 2. 安装其余依赖
pip install -r requirements.txt
# 3. 环境自检
python scripts/setup_env.py
```

> 预训练权重 `yolov8n.pt` 已随仓库提供（从 ModelScope `AI-ModelScope/yolov8` 获取），
> 无需联网即可训练；Ultralytics 首次运行时若检测到同目录已有该文件则直接复用。

## 快速开始

```bash
# 1. VOC → YOLO 转换、清洗、划分（约 3 分钟）
python -m src.data.split_dataset

# 2. 训练（CPU 小样本微调；默认 configs/train.yaml）
python -m src.train
#    增强训练：python -m src.train --config configs/train_strong.yaml

# 3. 评估（独立测试集）
python -m src.evaluate --limit 300
#    全量测试集：python -m src.evaluate

# 4. 单图 / 批量推理
python -m src.infer --source samples --out outputs/detections

# 5. 启动 Web 演示界面（浏览器访问 http://127.0.0.1:8000）
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000

# 6. 单元测试
python -m pytest tests/ -q
```

Windows 一键复现脚本：`scripts/run_all.bat`（需先将其中的 `python` 指向 Python 3.12）。

> 原始数据集位于 `D:/biyesheji/DS/VOC_PCB`，不纳入 Git 仓库；可通过 `configs/` 或命令行参数调整路径。

## 文档

- [总体设计文档](docs/01_总体设计文档.md)
- [详细设计文档](docs/02_详细设计文档.md)
- [里程碑与进度](docs/03_里程碑与进度.md)
- [AI 协作决策记录](docs/04_AI协作决策记录.md)
- [关键改动说明](docs/05_关键改动说明.md)
- [实训报告](docs/06_实训报告.md)（完整 Word 版见 `实训报告.docx`，首页附任务书与过程截图）
- [现场演示脚本](docs/07_现场演示脚本.md)（答辩/抽查：运行复现、设计解释、现场变更与复测）

## 实测指标（增强模型）

| 数据集 | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 验证集（训练过程最优） | 0.8558 | 0.3828 | 0.8749 | 0.7896 | 0.8301 |
| 独立测试集前 300 张 | 0.7029 | 0.2859 | 0.8479 | 0.7203 | 0.7789 |

> 单元测试 14 项通过（`python -m pytest tests/ -q`）。评估脚本已适配 Ultralytics 8.4.x，按 IoU 匹配自算混淆矩阵与 PR 曲线，并按 `ap_class_index` 正确映射每类 AP。
