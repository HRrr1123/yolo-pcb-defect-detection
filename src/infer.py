"""统一推理引擎：单图 / 批量 / 视频检测，阈值与 NMS 可调。

对应《详细设计文档》4.3。
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from src.utils.config import ID_TO_CLASS, ensure_dir, resolve_path
from src.utils.viz import draw_boxes


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) 绝对像素

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InferenceResult:
    source: str
    detections: list[Detection] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    total: int = 0
    elapsed_ms: float = 0.0
    annotated_path: str | None = None
    weights_source: str = "trained"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["detections"] = [x.to_dict() for x in self.detections]
        return d


class Detector:
    """封装 YOLO 模型推理，供脚本与 Web 服务共用。"""

    def __init__(
        self,
        weights: str | Path | None = None,
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
    ) -> None:
        from ultralytics import YOLO

        self.conf = conf
        self.iou = iou
        self.device = device
        if weights is not None:
            w = resolve_path(weights)
            self.weights_source = "custom" if w.exists() else "pretrained_coco"
            self.weights = str(w) if w.exists() else "yolov8n.pt"
        else:
            best = resolve_path("outputs/weights/best.pt")
            if best.exists():
                self.weights, self.weights_source = str(best), "trained"
            else:
                self.weights, self.weights_source = "yolov8n.pt", "pretrained_coco"
        self.model = YOLO(self.weights)

    def _parse_result(self, res, source: str, elapsed_ms: float) -> InferenceResult:
        detections: list[Detection] = []
        counts: dict[str, int] = {}
        boxes = getattr(res, "boxes", None)
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, cid in zip(xyxy, confs, clss):
                name = ID_TO_CLASS.get(int(cid), f"class_{cid}")
                detections.append(
                    Detection(int(cid), name, round(float(conf), 4),
                              (round(float(x1), 1), round(float(y1), 1),
                               round(float(x2), 1), round(float(y2), 1)))
                )
                counts[name] = counts.get(name, 0) + 1
        return InferenceResult(
            source=source, detections=detections, counts=counts,
            total=len(detections), elapsed_ms=round(elapsed_ms, 2),
            weights_source=self.weights_source,
        )

    def detect_image(
        self,
        image: str | Path | np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
        save_path: str | Path | None = None,
    ) -> InferenceResult:
        """单图推理。image 可为路径或 BGR ndarray。"""
        t0 = time.time()
        src = image if isinstance(image, np.ndarray) else str(image)
        res = self.model.predict(
            src, conf=self.conf if conf is None else conf,
            iou=self.iou if iou is None else iou,
            device=self.device, verbose=False,
        )[0]
        label = "ndarray" if isinstance(image, np.ndarray) else str(image)
        result = self._parse_result(res, label, (time.time() - t0) * 1000)
        if save_path is not None:
            import cv2

            img = image if isinstance(image, np.ndarray) else cv2.imread(str(image))
            if img is not None:
                annotated = self.annotate(img, result.detections)
                out = resolve_path(save_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), annotated)
                result.annotated_path = str(out)
        return result

    def detect_batch(
        self, image_dir: str | Path, out_dir: str | Path = "outputs/detections",
        conf: float | None = None, iou: float | None = None,
    ) -> list[InferenceResult]:
        """批量检测目录下所有图片并保存画框图与汇总 JSON。"""
        src_dir = resolve_path(image_dir)
        dst_dir = ensure_dir(out_dir)
        results = []
        for img in sorted(src_dir.glob("*")):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            results.append(self.detect_image(
                img, conf=conf, iou=iou, save_path=dst_dir / f"det_{img.name}"
            ))
        (dst_dir / "batch_results.json").write_text(
            json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return results

    def detect_video(
        self, video_path: str | Path, out_path: str | Path = "outputs/detections/video_out.mp4",
        conf: float | None = None, iou: float | None = None,
    ) -> dict:
        """逐帧检测视频并写出带框视频。"""
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"无法打开视频: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = resolve_path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        frames = 0
        total_defects = 0
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = self.detect_image(frame, conf=conf, iou=iou)
            total_defects += res.total
            writer.write(self.annotate(frame, res.detections))
            frames += 1
        cap.release()
        writer.release()
        return {
            "frames": frames, "total_defects": total_defects,
            "elapsed_sec": round(time.time() - t0, 2), "output": str(out),
        }

    def annotate(self, image: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """在图像上绘制检测结果。"""
        boxes = [d.bbox for d in detections]
        labels = [d.class_id for d in detections]
        scores = [d.confidence for d in detections]
        return draw_boxes(image, boxes, labels, scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="PCB 缺陷检测推理")
    parser.add_argument("--source", default="samples", help="图片/目录/视频路径")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--out", default="outputs/detections")
    args = parser.parse_args()

    det = Detector(args.weights, conf=args.conf, iou=args.iou)
    src = resolve_path(args.source)
    if src.is_dir():
        results = det.detect_batch(src, args.out, args.conf, args.iou)
        for r in results:
            print(f"{Path(r.source).name}: {r.total} 处缺陷, {r.elapsed_ms}ms, {r.counts}")
    elif src.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        info = det.detect_video(src, resolve_path(args.out) / "video_out.mp4",
                                args.conf, args.iou)
        print("视频检测完成:", info)
    else:
        r = det.detect_image(
            src, args.conf, args.iou,
            save_path=resolve_path(args.out) / f"det_{src.name}",
        )
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
