"""数据转换与清洗单元测试（关键改动测试）。"""

import pytest

from src.data.voc2yolo import clean_box, convert_one, parse_voc_xml, to_yolo_line
from src.utils.config import CLASS_TO_ID


SAMPLE_XML = """<?xml version="1.0" ?>
<annotation>
  <folder>PCB</folder>
  <filename>demo</filename>
  <owner><name>idaneel</name></owner>
  <size><width>600</width><height>600</height><depth>3</depth></size>
  <object><name>missing_hole</name><bndbox>
    <xmin>100</xmin><ymin>200</ymin><xmax>140</xmax><ymax>240</ymax>
  </bndbox></object>
  <object><name>idaneel</name><bndbox>
    <xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax>
  </bndbox></object>
  <object><name>short</name><bndbox>
    <xmin>-5</xmin><ymin>300</ymin><xmax>610</xmax><ymax>320</ymax>
  </bndbox></object>
</annotation>
"""


def test_parse_voc_xml_ignores_owner_and_whitelists(tmp_path):
    xml = tmp_path / "demo.xml"
    xml.write_text(SAMPLE_XML, encoding="utf-8")
    boxes, warnings, (w, h) = parse_voc_xml(xml)
    assert (w, h) == (600, 600)
    # 只解析出 missing_hole 与 short，owner/name 与伪 object 类别 idaneel 均被忽略
    assert [b.name for b in boxes] == ["missing_hole", "short"]
    assert any("idaneel" in w for w in warnings)


def test_clean_box_clips_and_drops():
    from src.data.voc2yolo import BoxRecord

    clipped, flag = clean_box(BoxRecord("short", -5, 300, 610, 320), 600, 600)
    assert flag is True
    assert (clipped.xmin, clipped.ymin, clipped.xmax, clipped.ymax) == (0, 300, 600, 320)

    invalid, _ = clean_box(BoxRecord("short", 10, 10, 5, 50), 600, 600)
    assert invalid is None
    tiny, _ = clean_box(BoxRecord("short", 10, 10, 11, 11), 600, 600)
    assert tiny is None


def test_to_yolo_line():
    from src.data.voc2yolo import BoxRecord

    line = to_yolo_line(BoxRecord("missing_hole", 100, 200, 140, 240), 600, 600)
    cid, cx, cy, w, h = line.split()
    assert int(cid) == CLASS_TO_ID["missing_hole"]
    assert abs(float(cx) - 0.2) < 1e-5
    assert abs(float(cy) - 600 / 3 / 600) < 1e-5 or abs(float(cy) - 0.366667) < 1e-5
    assert abs(float(w) - 40 / 600) < 1e-5


def test_convert_one_writes_label_and_report(tmp_path):
    import shutil

    voc = tmp_path / "voc"
    (voc / "JPEGImages").mkdir(parents=True)
    (voc / "Annotations").mkdir(parents=True)
    (voc / "JPEGImages" / "demo.jpg").write_bytes(b"fake-jpeg")
    (voc / "Annotations" / "demo.xml").write_text(SAMPLE_XML, encoding="utf-8")
    out = tmp_path / "yolo"

    report, ok = convert_one("demo", voc, out, "train")
    assert ok is True
    assert report.total_images == 1
    assert report.total_boxes == 2
    assert report.clipped_boxes == 1
    assert report.dropped_boxes == 0
    lines = (out / "labels" / "train" / "demo.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert (out / "images" / "train" / "demo.jpg").exists()
