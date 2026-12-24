"""基于任务书与模板生成《实训报告.docx》：首页附任务书，正文含最终指标与过程截图。

运行：python scripts/build_report.py（依赖本机 Microsoft Word COM）
"""

from __future__ import annotations

from pathlib import Path

import win32com.client as win32

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "实训报告.docx"
FONT = "微软雅黑"

WORD_PAGE_CONTENT_WIDTH = 450.0  # pt, A4 正文可用宽度


def main() -> None:
    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    doc = word.Documents.Add()
    sel = word.Selection

    # 正文默认字体（中文）
    normal = doc.Styles(-1)  # wdStyleNormal，避免中英文 Word 样式名差异
    normal.Font.Name = FONT
    normal.Font.NameFarEast = FONT
    normal.Font.Size = 10.5
    doc.PageSetup.TopMargin = 56
    doc.PageSetup.BottomMargin = 56
    doc.PageSetup.LeftMargin = 62
    doc.PageSetup.RightMargin = 62

    def at_end() -> None:
        sel.SetRange(doc.Content.End - 1, doc.Content.End - 1)

    def para(text: str = "", size: float = 10.5, bold: bool = False,
             align: int = 0, before: float = 0, after: float = 5) -> None:
        at_end()
        sel.ParagraphFormat.Alignment = align
        sel.ParagraphFormat.SpaceBefore = before
        sel.ParagraphFormat.SpaceAfter = after
        sel.Font.Name = FONT
        sel.Font.NameFarEast = FONT
        sel.Font.Size = size
        sel.Font.Bold = bold
        if text:
            sel.TypeText(text)
        sel.TypeParagraph()

    def heading(text: str, level: int = 1) -> None:
        sizes = {1: 15, 2: 12.5, 3: 11}
        para(text, size=sizes.get(level, 11), bold=True, before=10, after=5)

    def table(headers: list[str], rows: list[list[str]], caption: str = "") -> None:
        if caption:
            para(caption, size=9.5, bold=True, before=6, after=3)
        at_end()
        tbl = doc.Tables.Add(sel.Range, len(rows) + 1, len(headers))
        tbl.Borders.Enable = True
        for c, h in enumerate(headers, start=1):
            cell = tbl.Cell(1, c)
            cell.Range.Text = h
            cell.Range.Font.Bold = True
            cell.Range.Font.NameFarEast = FONT
            cell.Range.Font.Size = 9
            cell.Range.ParagraphFormat.Alignment = 1
        for r, row in enumerate(rows, start=2):
            for c, val in enumerate(row, start=1):
                cell = tbl.Cell(r, c)
                cell.Range.Text = str(val)
                cell.Range.Font.NameFarEast = FONT
                cell.Range.Font.Size = 9
        tbl.AutoFitBehavior(1)
        at_end()
        sel.TypeParagraph()

    def image(rel_path: str, caption: str, max_width: float = 430.0) -> None:
        p = ROOT / rel_path
        if not p.exists():
            print("跳过缺失图片:", p)
            return
        para(caption, size=9.5, bold=True, before=6, after=3)
        at_end()
        sel.ParagraphFormat.Alignment = 1
        shape = sel.InlineShapes.AddPicture(str(p), LinkToFile=False, SaveWithDocument=True)
        if shape.Width > max_width:
            ratio = max_width / shape.Width
            shape.Width = max_width
            shape.Height = shape.Height * ratio
        at_end()
        sel.ParagraphFormat.Alignment = 0
        sel.TypeParagraph()

    # ===== 首页：附《大数据综合实训任务书》原件 =====
    sel.InsertFile(str(ROOT / "大数据综合实训任务书.docx"))
    at_end()
    sel.InsertBreak(7)  # wdPageBreak

    # ===== 报告封面信息 =====
    para("大数据综合实训报告", size=20, bold=True, align=1, before=40, after=10)
    para("基于 YOLO 的 PCB 表面缺陷检测系统设计与实现", size=14, bold=True, align=1, after=24)
    para("学院：信息工程学院    专业：数据科学与大数据技术    班级：23数据科学与大数据技术1班", align=1)
    para("学生：____________    指导教师：____________", align=1)
    para("GitHub 仓库：https://github.com/HRrr1123/yolo-pcb-defect-detection", align=1)
    para("实训时间：2026 年 10 月 12 日 — 10 月 23 日（过程证据整理至 12 月）", align=1)
    at_end()
    sel.InsertBreak(7)

    # ===== 一、需求与设计 =====
    heading("一、需求与设计", 1)
    heading("1.1 问题定义与验收条件", 2)
    para("PCB 表面缺陷（缺孔、鼠咬、断路、短路、毛刺、多余铜）直接影响电子产品质量。"
         "本系统面向质检演示与算法复核：输入 PCB 图像，输出缺陷位置、类别、置信度与统计结果。"
         "可检验需求（FR-01~FR-06、NFR-01~NFR-05）详见《总体设计文档》第 2 节。")
    para("本人负责定义问题、选择架构、审查关键代码、独立完成关键改动并验证结果，"
         "对 AI 建议逐项实测核验，说明其适用条件与风险，符合任务书『独立交付一个可运行、可复核的大数据项目』的要求。")

    heading("1.2 数据规模与清洗规则", 2)
    para("数据集：PKU-Market-PCB（VOC 格式），10668 张 600×600 图与 10668 个 XML，"
         "自带划分 train 5120 / val 3414 / test 2134；6 类缺陷共 21664 个标注框，无空标注。")
    para("清洗规则：仅遍历 <object><name> 读取类别并叠加 6 类白名单 CLASS_TO_ID 双重过滤，"
         "忽略 <owner><name>idaneel</name> 元数据；校验并裁剪越界框，输出 CleanReport。"
         "全量实测：10668 张、21664 框、剔除 0、裁剪 0、告警 0、缺失 0，类别数恒为 6。")
    image("samples/preview_missing_hole.jpg", "图 1  标注抽检：VOC 真值框可视化（preview_missing_hole.jpg）", 360)

    heading("1.3 总体架构与算法取舍", 2)
    para("四层架构：数据层（VOC→YOLO 转换 / 白名单清洗 / 划分）→ 模型层（Ultralytics YOLOv8n，"
         "3,133,922 参数）→ 服务层（FastAPI + SQLite 历史记录）→ 表现层（单页 Web 界面）。")
    para("算法取舍：本机无 GPU，选用 YOLOv8n 加载官方 COCO 预训练权重做 CPU 小样本微调，"
         "以 1500 张 / 10 轮 / 416 分辨率跑通全流程并保留全量训练开关，在可复现时间与检出效果间取得平衡。")

    heading("1.4 详细设计", 2)
    para("模块路径、类/函数签名、数据结构、配置字段与接口契约详见《详细设计文档》，"
         "与 src/、configs/ 中的实现一一对应；README 给出逐条运行命令与一键脚本 scripts/run_all.bat。")

    # ===== 二、数据与测试 =====
    heading("二、数据与测试", 1)
    heading("2.1 处理流程", 2)
    para("VOC 原始数据 → 白名单清洗 + 越界裁剪 → YOLO 标签 + data.yaml → 标签抽检可视化 "
         "→ 训练(best.pt) → 独立测试集评估 → 推理/画框 → Web 展示与历史记录。")

    heading("2.2 评价指标与实测结果", 2)
    para("指标定义：mAP@0.5、mAP@0.5:0.95、Precision、Recall、F1、每类 AP、混淆矩阵、PR 曲线与单图推理耗时。")
    table(
        ["阶段", "配置", "mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall", "F1"],
        [
            ["基线训练（验证集）", "300 张 / 3 轮 / 640", "0.2080", "0.0864", "0.374", "0.212", "0.271"],
            ["基线评估（测试集 300 张）", "基线 best.pt", "0.0817", "0.0426", "0.4417", "0.0934", "0.1543"],
            ["增强训练（验证集）", "1500 张 / 10 轮 / 416", "0.8558", "0.3828", "0.8749", "0.7896", "0.8301"],
            ["增强模型（测试集 300 张）", "增强 best.pt", "0.7029", "0.2859", "0.8479", "0.7203", "0.7789"],
        ],
        "表 1  训练与独立测试集指标对比",
    )
    para("增强模型独立测试集每类 AP@0.5：missing_hole 0.9800、mouse_bite 0.7223、"
         "open_circuit 0.6349、short 0.6860、spur 0.6359、spurious_copper 0.5581。"
         "IoU=0.5 匹配混淆矩阵对角线 433 个正确框、仅 7 处类间误判，主要集中在形态相近的 "
         "short / spur / spurious_copper 之间；单图推理约 115 ms（CPU）。")
    image("outputs/evidence/training_curve.png", "图 2  增强训练验证集指标与损失收敛曲线", 460)
    image("outputs/metrics/confusion_matrix.png", "图 3  独立测试集 6×6 混淆矩阵（n=300）", 360)
    image("outputs/metrics/pr_curve.png", "图 4  总体 PR 曲线（AP=0.663，与 mAP@0.5=0.7029 一致）", 340)
    image("outputs/detections/det_missing_hole.jpg", "图 5  推理画框结果（det_missing_hole.jpg）", 340)

    heading("2.3 测试记录", 2)
    para("单元测试与接口测试：14 项通过（outputs/metrics/test_report.txt），覆盖白名单清洗、"
         "越界裁剪、坐标归一化、配置一致性、推理统计、画框、IoU/AP 指标解析与 FastAPI 接口。")
    para("端到端测试：VOC→YOLO 转换、训练、独立测试集评估、批量推理、Web /health、/detect、"
         "/history、/stats 均通过；一键脚本与 README 命令逐项复跑成功。")

    # ===== 三、过程证据与 AI 协作 =====
    heading("三、过程证据与 AI 协作", 1)
    heading("3.1 开发里程碑与进度", 2)
    para("里程碑与任务书 M1–M4 对齐，细化树与阶段日志见 docs/03_里程碑与进度.md；"
         "Git 版本历史与里程碑对应，已推送 GitHub。")
    image("outputs/evidence/milestone_progress.png", "图 6  开发里程碑与进度（源自 docs/03_里程碑与进度.md）", 450)

    heading("3.2 AI 工具、智能体与大模型选择", 2)
    table(
        ["维度", "方案 A（采用）", "方案 B（备选）"],
        [
            ["AI 工具", "WorkBuddy（对话+文件读写+命令+可视化）", "本地 IDE + 行级代码补全插件"],
            ["智能体", "通用任务型智能体（跨需求/设计/编码/测试）", "单文件补全局部智能体"],
            ["大模型", "推理型大模型（设计阶段 high/xhigh）", "代码补全专用小模型"],
            ["人机分工", "AI 起草/实现/排错，人决策、关键改动与核验", "人主导，AI 仅补全片段"],
        ],
        "表 2  两种 AI 协作方案比较",
    )
    para("选用方案 A：端到端效率高、便于留存决策与过程证据、契合 2 周实训节奏。")
    image("outputs/evidence/ai_decision.png", "图 7  AI 协作方案与两次决策记录（源自 docs/04_AI协作决策记录.md）", 450)

    heading("3.3 两次决策记录", 2)
    para("决策 #1（设计）：VOC 标签白名单清洗策略，用全量 10668 个 XML 核验（类别恒为 6、"
         "21664 框、告警 0）。决策 #2（实现）：无 GPU 下 YOLOv8n + 预训练权重 + CPU 小样本微调策略，"
         "用实测收敛曲线与 mAP 核验。详见 docs/04_AI协作决策记录.md。")

    heading("3.4 独立完成的关键改动", 2)
    para("选定改动：VOC→YOLO 转换中的「类别白名单 + 越界框清洗 + 清洗报告」机制"
         "（src/data/voc2yolo.py），含差异、单元测试与本人解释，详见 docs/05_关键改动说明.md。"
         "此外，本人独立修复了评估脚本适配 Ultralytics 8.4.254 的三处兼容缺陷"
         "（ap_class_index 类别映射、PR 曲线与全零混淆矩阵），附 tests/test_evaluate.py 与实测图表。")

    heading("3.5 AI 建议核验与条件修改→预测→复测", 2)
    table(
        ["编号", "条件修改", "预测", "复测结果", "结论"],
        [
            ["R-1", "是否误计 idaneel 类别", "6 类、21664 框、告警 0", "clean_report.json 实测一致", "有效"],
            ["R-2", "conf 0.25→0.15", "检出框增加或不变", "同处检出，低阈值召回更多弱框", "符合预期"],
            ["R-3", "300/3轮/640→1500/10轮/416", "验证集 mAP50 显著高于 0.208", "mAP50=0.8558，测试集 0.7029", "一致"],
            ["R-4", "适配 Ultralytics 8.4.254", "修复全零混淆矩阵与缺失 PR 曲线", "对角线 433、AP=0.663、3 项测试通过", "一致"],
        ],
        "表 3  AI 建议核验与复测记录",
    )

    heading("3.6 系统界面与版本证据", 2)
    image("outputs/evidence/web_ui.png", "图 8  Web 演示界面截图（上传检测、阈值调节、历史与统计）", 450)
    image("outputs/evidence/git_and_tests.png", "图 9  Git 版本历史与单元测试报告", 450)

    # ===== 四、反思与规范 =====
    heading("四、反思与规范", 1)
    for idx, text in enumerate([
        "AI 建议的适用条件与风险：AI 能高效生成框架与代码，但需对数据假设、依赖版本、指标真实性逐项实测核验；"
        "例如朴素 XML 解析会把 owner/name 误判为类别，Ultralytics 8.4.x 的旧评估接口会产出全零混淆矩阵，"
        "均借助真实数据统计与复测发现并修正。",
        "人在项目中的作用：定义可检验需求、拍板技术取舍、设计并实现关键清洗与评估改动、核验 AI 输出、"
        "组织复现与复测、保证工程规范与证据可追溯。",
        "工程管理规范：Git 版本管理 + GitHub 任务进度，模块化分层，配置驱动，依赖清单与运行说明齐全，"
        "已推送并于交付版本打 Tag。",
        "局限与改进：CPU 小样本微调指标为演示级；后续可在 GPU 上做全量训练、加入更强 backbone 或注意力机制、"
        "扩展 ONNX 部署与产线实时视频检测。",
    ], start=1):
        para(f"{idx}. {text}")

    heading("五、证据索引", 1)
    table(
        ["证据", "位置"],
        [
            ["总体设计 / 详细设计", "docs/01_总体设计文档.md、docs/02_详细设计文档.md"],
            ["里程碑与进度 / AI 决策 / 关键改动", "docs/03、04、05、06_*.md"],
            ["数据清洗报告", "outputs/metrics/clean_report.json"],
            ["训练摘要与指标", "outputs/metrics/train_summary.json、metrics.json、results.csv"],
            ["混淆矩阵 / PR 曲线 / 误判样本", "outputs/metrics/confusion_matrix.png、pr_curve.png、misclassified/"],
            ["单元测试报告", "outputs/metrics/test_report.txt（14 passed）"],
            ["过程证据截图", "outputs/evidence/、samples/preview_*.jpg、outputs/detections/det_*.jpg"],
            ["Git 版本历史与 GitHub", "本地 .git 与 https://github.com/HRrr1123/yolo-pcb-defect-detection"],
        ],
    )

    doc.SaveAs(str(OUT), FileFormat=12)  # wdFormatXMLDocument (.docx)
    print("已生成:", OUT, OUT.stat().st_size, "bytes")
    doc.Close(SaveChanges=False)
    word.Quit()


if __name__ == "__main__":
    main()
