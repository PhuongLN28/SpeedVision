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
        return cls(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 4)), np.zeros(0))

    def __len__(self) -> int:
        return len(self.ids)


def resolve_device(device: str | int) -> str | int:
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
        from ultralytics import YOLO

        self.model = YOLO(model_path, task="detect")
        self.names: dict[int, str] = dict(self.model.names)
        self.classes = list(classes)
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.device = resolve_device(device)
        self.tracker = tracker

    def track(self, frame: np.ndarray) -> Detections:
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
        """Provider ONNX Runtime dang dung (de kiem tra co chay GPU khong)."""
        try:
            backend = self.model.predictor.model  # AutoBackend, co sau lan predict dau tien
            sess = getattr(backend, "session", None)
            if sess is not None:
                return f"device={self.device}, providers={sess.get_providers()}"
        except Exception:
            pass
        return f"device={self.device}"
