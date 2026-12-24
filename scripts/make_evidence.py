"""生成过程证据图（训练曲线、里程碑与 AI 决策记录可视化），供实训报告引用。

运行：python scripts/make_evidence.py
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "outputs" / "evidence"
EVIDENCE.mkdir(parents=True, exist_ok=True)

FONT_PATH = Path("C:/Windows/Fonts/msyh.ttc")
if FONT_PATH.exists():
    font_manager.fontManager.addfont(str(FONT_PATH))
    plt.rcParams["font.family"] = font_manager.FontProperties(
        fname=str(FONT_PATH)
    ).get_name()
plt.rcParams["axes.unicode_minus"] = False


def render_text_image(
    title: str,
    lines: list[str],
    out_path: Path,
    width: float = 12.0,
    line_height: float = 0.28,
    font_size: float = 9.0,
) -> None:
    """把真实文件内容渲染成可读的证据图片。"""
    height = max(3.0, 1.0 + len(lines) * line_height)
    fig = plt.figure(figsize=(width, height), facecolor="#f8fafc")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0.94), 1, 0.06, facecolor="#1e3a8a", edgecolor="none"))
    ax.text(0.025, 0.968, title, color="white", fontsize=13, fontweight="bold",
            va="center", family=plt.rcParams["font.family"])
    y = 0.905
    for line in lines:
        color = "#1e293b"
        weight = "normal"
        if line.startswith("#"):
            color, weight = "#0f172a", "bold"
        elif line.startswith("├") or line.startswith("└") or line.startswith("│"):
            color = "#334155"
        ax.text(0.025, y, line[:150], color=color, fontsize=font_size,
                fontweight=weight, va="top", family=plt.rcParams["font.family"],
                fontproperties=font_manager.FontProperties(
                    fname=str(FONT_PATH), size=font_size, weight="bold" if weight == "bold" else "normal"
                ) if FONT_PATH.exists() else None)
        y -= line_height / height
        if y < 0.02:
            break
    fig.savefig(out_path, dpi=140, facecolor="#f8fafc")
    plt.close(fig)


def plot_training_curve() -> None:
    csv_path = ROOT / "outputs" / "runs" / "pcb_yolo8n_strong" / "results.csv"
    if not csv_path.exists():
        return
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    epochs = [int(r["epoch"]) for r in rows]
    map50 = [float(r["metrics/mAP50(B)"]) for r in rows]
    map5095 = [float(r["metrics/mAP50-95(B)"]) for r in rows]
    precision = [float(r["metrics/precision(B)"]) for r in rows]
    recall = [float(r["metrics/recall(B)"]) for r in rows]
    box_loss = [float(r["train/box_loss"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(epochs, map50, "o-", color="#dc2626", label="mAP@0.5")
    ax1.plot(epochs, map5095, "s-", color="#2563eb", label="mAP@0.5:0.95")
    ax1.plot(epochs, precision, "^--", color="#16a34a", label="Precision")
    ax1.plot(epochs, recall, "v--", color="#d97706", label="Recall")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Metric")
    ax1.set_title("增强训练验证集指标曲线（1500 张 / 10 轮 / 416）")
    ax1.set_xticks(epochs)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(epochs, box_loss, "o-", color="#7c3aed", label="train/box_loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_title("训练框回归损失下降")
    ax2.set_xticks(epochs)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EVIDENCE / "training_curve.png", dpi=140)
    plt.close(fig)


def main() -> None:
    plot_training_curve()
    milestone = (ROOT / "docs" / "03_里程碑与进度.md").read_text(encoding="utf-8").splitlines()
    render_text_image("开发里程碑与进度（源自 docs/03_里程碑与进度.md）",
                      milestone[:40], EVIDENCE / "milestone_progress.png",
                      line_height=0.25, font_size=8.5)
    ai = (ROOT / "docs" / "04_AI协作决策记录.md").read_text(encoding="utf-8").splitlines()
    render_text_image("AI 协作方案与决策记录（源自 docs/04_AI协作决策记录.md）",
                      ai[:48], EVIDENCE / "ai_decision.png",
                      line_height=0.22, font_size=8.0)
    git_log = subprocess.check_output(
        ["git", "log", "--oneline", "--decorate"], cwd=ROOT, text=True, encoding="utf-8"
    ).splitlines()
    tests = (ROOT / "outputs" / "metrics" / "test_report.txt").read_text(
        encoding="utf-8", errors="replace"
    ).splitlines()
    lines = ["Git 版本历史（git log --oneline --decorate）", *git_log, "",
             "单元测试报告（pytest tests/）", tests[-1] if tests else "",
             "仓库：https://github.com/HRrr1123/yolo-pcb-defect-detection"]
    render_text_image("Git 版本历史与测试记录（过程证据）", lines,
                      EVIDENCE / "git_and_tests.png", line_height=0.38, font_size=9.5)
    for p in sorted(EVIDENCE.glob("*.png")):
        print("生成:", p.name, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
