"""FastAPI 演示服务：上传检测、结果可视化、缺陷统计与历史回看。

对应《详细设计文档》5.1。启动：
    uvicorn src.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.infer import Detector
from src.utils.config import CLASS_NAMES, ensure_dir, resolve_path

DB_PATH = resolve_path("outputs/history.db")
DETECT_DIR = resolve_path("outputs/detections")
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="PCB 表面缺陷检测系统", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_detector: Detector | None = None


def get_detector() -> Detector:
    """首次请求时懒加载推理引擎。"""
    global _detector
    if _detector is None:
        try:
            _detector = Detector()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503,
                detail=f"模型加载失败，请先安装依赖并训练或放置权重: {exc}",
            )
    return _detector


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                total INTEGER NOT NULL,
                counts_json TEXT NOT NULL,
                detections_json TEXT NOT NULL,
                result_image TEXT
            )"""
        )
        conn.commit()


init_db()


@app.get("/health")
def health() -> dict:
    det = get_detector()
    return {
        "status": "ok",
        "model": det.weights,
        "classes": CLASS_NAMES,
        "weights_source": det.weights_source,
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
) -> dict:
    if not file.filename or Path(file.filename).suffix.lower() not in {
        ".jpg", ".jpeg", ".png", ".bmp"
    }:
        raise HTTPException(status_code=400, detail="仅支持 jpg/jpeg/png/bmp 图片")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传文件为空")

    tmp_dir = ensure_dir(DETECT_DIR / "uploads")
    token = uuid.uuid4().hex[:8]
    safe_name = f"{token}_{Path(file.filename).name}"
    upload_path = tmp_dir / safe_name
    upload_path.write_bytes(content)

    try:
        result = get_detector().detect_image(
            upload_path, conf=conf, iou=iou,
            save_path=DETECT_DIR / f"result_{safe_name}",
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"检测失败: {exc}")

    result_image = Path(result.annotated_path).name if result.annotated_path else None
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """INSERT INTO detections
               (filename, timestamp, total, counts_json, detections_json, result_image)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (file.filename, ts, result.total,
             json.dumps(result.counts, ensure_ascii=False),
             json.dumps([d.to_dict() for d in result.detections], ensure_ascii=False),
             result_image),
        )
        conn.commit()

    payload = result.to_dict()
    payload["filename"] = file.filename
    payload["timestamp"] = ts
    payload["result_image"] = f"/results/{result_image}" if result_image else None
    payload.pop("annotated_path", None)
    payload.pop("source", None)
    return payload


@app.get("/history")
def history(limit: int = Query(20, ge=1, le=200)) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    items = []
    for r in rows:
        items.append({
            "id": r["id"],
            "filename": r["filename"],
            "timestamp": r["timestamp"],
            "total": r["total"],
            "counts": json.loads(r["counts_json"]),
            "result_image": f"/results/{r['result_image']}" if r["result_image"] else None,
        })
    return {"items": items}


@app.get("/stats")
def stats() -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT total, counts_json FROM detections").fetchall()
    by_class = {name: 0 for name in CLASS_NAMES}
    total_defects = 0
    for r in rows:
        total_defects += r["total"]
        for k, v in json.loads(r["counts_json"]).items():
            by_class[k] = by_class.get(k, 0) + int(v)
    return {
        "total_detections": len(rows),
        "total_defects": total_defects,
        "by_class": by_class,
    }


@app.get("/results/{name}")
def get_result(name: str) -> FileResponse:
    """返回检测画框图，限制在 DETECT_DIR 内防止路径穿越。"""
    p = (DETECT_DIR / Path(name).name).resolve()
    if not p.is_file() or DETECT_DIR.resolve() not in p.parents:
        raise HTTPException(status_code=404, detail="结果图不存在")
    return FileResponse(str(p))


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    page = STATIC_DIR / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>前端页面缺失</h1>", status_code=500)
    return HTMLResponse(page.read_text(encoding="utf-8"))
