"""FastAPI 接口测试（使用合成图片，不依赖真实模型）。"""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.app as app_module
from src.infer import Detection, InferenceResult


class FakeDetector:
    weights = "fake.pt"
    weights_source = "trained"

    def detect_image(self, image, conf=None, iou=None, save_path=None):
        import cv2
        img = cv2.imread(str(image))
        if save_path and img is not None:
            from pathlib import Path
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), img)
        return InferenceResult(
            source=str(image),
            detections=[Detection(0, "missing_hole", 0.91, (1, 2, 10, 20))],
            counts={"missing_hole": 1}, total=1, elapsed_ms=1.0,
            annotated_path=str(save_path) if save_path else None,
            weights_source="trained",
        )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "get_detector", lambda: FakeDetector())
    return TestClient(app_module.app)


def _make_png_bytes() -> bytes:
    import cv2
    ok, buf = cv2.imencode(".png", np.zeros((32, 32, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert len(r.json()["classes"]) == 6


def test_detect_and_history(client):
    r = client.post("/detect", files={"file": ("pcb.png", _make_png_bytes(), "image/png")})
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 1
    assert data["counts"]["missing_hole"] == 1
    assert data["result_image"].startswith("/results/")
    h = client.get("/history").json()
    assert len(h["items"]) >= 1
    s = client.get("/stats").json()
    assert s["total_defects"] >= 1


def test_reject_non_image(client):
    r = client.post("/detect", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400
