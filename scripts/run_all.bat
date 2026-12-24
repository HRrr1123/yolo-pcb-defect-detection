@echo off
chcp 65001 >nul
REM 一键复现脚本：环境自检 → 数据转换 → 训练 → 评估 → 推理 → 测试 → 启动界面
cd /d "%~dp0.."

REM 优先使用已配置好依赖的 Python 3.12，否则回退到 PATH 中的 python
set "PY=python"
if exist "C:\Program Files\Python312\python.exe" set "PY=C:\Program Files\Python312\python.exe"

echo [1/7] 环境自检
"%PY%" scripts/setup_env.py || goto :error

echo [2/7] VOC 转 YOLO + 清洗 + 划分
"%PY%" -m src.data.split_dataset || goto :error

echo [3/7] 训练（CPU 小样本微调；增强配置见 configs/train_strong.yaml）
"%PY%" -m src.train || goto :error

echo [4/7] 评估（独立测试集前 300 张）
"%PY%" -m src.evaluate --limit 300 || goto :error

echo [5/7] 推理样例
"%PY%" -m src.infer --source samples --out outputs/detections || goto :error

echo [6/7] 单元测试
"%PY%" -m pytest tests/ -q || goto :error

echo [7/7] 启动 Web 演示界面 (http://127.0.0.1:8000)
"%PY%" -m uvicorn src.app:app --host 127.0.0.1 --port 8000
goto :eof

:error
echo [失败] 上一步出错，请检查错误信息后重试。
exit /b 1
