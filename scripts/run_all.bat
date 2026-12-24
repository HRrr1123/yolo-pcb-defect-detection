@echo off
chcp 65001 >nul
REM 一键复现脚本：环境自检 → 数据转换 → 训练 → 评估 → 推理 → 启动界面
cd /d "%~dp0.."

echo [1/6] 环境自检
python scripts/setup_env.py || goto :error

echo [2/6] VOC 转 YOLO + 清洗 + 划分
python -m src.data.split_dataset || goto :error

echo [3/6] 训练（CPU 小样本微调）
python -m src.train || goto :error

echo [4/6] 评估（测试集）
python -m src.evaluate --limit 300 || goto :error

echo [5/6] 推理样例
python -m src.infer --source samples --out outputs/detections || goto :error

echo [6/6] 启动 Web 演示界面 (http://127.0.0.1:8000)
uvicorn src.app:app --host 127.0.0.1 --port 8000
goto :eof

:error
echo [失败] 上一步出错，请检查错误信息后重试。
exit /b 1
