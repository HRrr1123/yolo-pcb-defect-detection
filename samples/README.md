# 可分享样例

每类缺陷抽取 1 张代表性样本（原图 `.jpg` + VOC 标注 `.xml`），来自 PKU-Market-PCB 公开数据集，不含个人隐私信息，可随仓库公开。

| 类别 | 中文含义 | 文件 |
|---|---|---|
| missing_hole | 缺孔 | `missing_hole.jpg` / `.xml` |
| mouse_bite | 鼠咬 | `mouse_bite.jpg` / `.xml` |
| open_circuit | 断路 | `open_circuit.jpg` / `.xml` |
| short | 短路 | `short.jpg` / `.xml` |
| spur | 毛刺 | `spur.jpg` / `.xml` |
| spurious_copper | 多余铜 | `spurious_copper.jpg` / `.xml` |

M3 数据工程完成后，将补充「原图 + 标注框」对照可视化图 `samples/preview_*.jpg`。
