"""Boc Ultralytics: load ONNX, tracking ByteTrack, chi giu cac class can do."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detections:
    ids: np.ndarray       # (N,) int
    classes: np.ndarray   # (N,) int
    boxes: np.ndarray     # (N, 4) xyxy pixel
    confs: np.ndarray     # (N,)

    @classmethod
    def empty(cls) -> "Detections":
        """Tạo kết quả phát hiện rỗng (không có xe).

        Input: không có
        Output: Detections có 0 phần tử
        """
        return cls(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 4)), np.zeros(0))

    def __len__(self) -> int:
        return len(self.ids)


def resolve_device(device: str | int) -> str | int:
    """Chọn thiết bị chạy model; 'auto' -> GPU 0 nếu có CUDA, ngược lại 'cpu'.

    Input: device: 'auto' | 'cpu' | số GPU
    Output: 'cpu' hoặc chỉ số GPU để truyền cho Ultralytics
    """
    if device != "auto":
        return device
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:  # torch khong co
        return "cpu"


class Detector:
    def __init__(self, model_path: str, classes: list[int], conf: float = 0.35, iou: float = 0.5,
                 imgsz: int = 640, device: str | int = "auto", tracker: str = "bytetrack.yaml"):
        """Nạp model YOLO (ONNX) và lưu tham số phát hiện/theo dõi.

        Input: model_path, classes (id COCO cần giữ), conf, iou, imgsz, device, tracker
        Output: None (tạo đối tượng Detector)
        """
        from ultralytics import YOLO

        self.model = YOLO(model_path, task="detect")
        self.names: dict[int, str] = dict(self.model.names)
        self.classes = list(classes)
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.device = resolve_device(device)
        self.tracker = tracker

    def track(self, frame: np.ndarray) -> Detections:
        """Phát hiện và gán ID cho các xe trong một frame (ByteTrack).

        Input: frame: ảnh BGR (H, W, 3)
        Output: Detections gồm ids, classes, boxes xyxy (pixel), confs; rỗng nếu không có xe nào có ID
        """
        res = self.model.track(
            frame, persist=True, tracker=self.tracker, classes=self.classes,
            conf=self.conf, iou=self.iou, imgsz=self.imgsz, device=self.device, verbose=False,
        )[0]
        b = res.boxes
        if b is None or b.id is None or len(b) == 0:
            return Detections.empty()
        return Detections(
            ids=b.id.cpu().numpy().astype(int),
            classes=b.cls.cpu().numpy().astype(int),
            boxes=b.xyxy.cpu().numpy(),
            confs=b.conf.cpu().numpy(),
        )

    def runtime_info(self) -> str:
        """Cho biết thiết bị và provider ONNX Runtime đang dùng (để kiểm tra có chạy GPU không).

        Input: không có (gọi sau khi đã track ít nhất 1 frame)
        Output: chuỗi mô tả, vd. 'device=0, providers=[...]'
        """
        try:
            backend = self.model.predictor.model  # AutoBackend, co sau lan predict dau tien
            sess = getattr(backend, "session", None)
            if sess is not None:
                return f"device={self.device}, providers={sess.get_providers()}"
        except Exception:
            pass
        return f"device={self.device}"
