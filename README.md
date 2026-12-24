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

## 环境安装

```bash
# 1. 安装 CPU 版 PyTorch（无 GPU 环境）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# 2. 安装其余依赖
pip install -r requirements.txt
# 3. 环境自检
python scripts/setup_env.py
```

## 快速开始（M3 完成后可用）

```bash
# 1. VOC → YOLO 转换、清洗、划分
python -m src.data.split_dataset

# 2. 训练（CPU 小样本微调）
python -m src.train

# 3. 评估（独立测试集）
python -m src.evaluate

# 4. 单图推理
python -m src.infer --source path/to/image.jpg

# 5. 启动 Web 演示界面
uvicorn src.app:app --host 127.0.0.1 --port 8000
```

> 原始数据集位于 `D:/biyesheji/DS/VOC_PCB`，不纳入 Git 仓库；可通过 `configs/` 或命令行参数调整路径。

## 文档

- [总体设计文档](docs/01_总体设计文档.md)
- [详细设计文档](docs/02_详细设计文档.md)
- [里程碑与进度](docs/03_里程碑与进度.md)
- [AI 协作决策记录](docs/04_AI协作决策记录.md)
- [关键改动说明](docs/05_关键改动说明.md)
