"""Doc va kiem tra file cau hinh YAML."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SourceConfig:
    type: str = "video"            # video | stream
    path: str = ""                 # file video (type=video)
    url: str | int = ""            # rtsp/http url hoac so webcam (type=stream)
    fps: float = 25.0              # fps dung khi ghi video output o che do stream
    max_seconds: float | None = None  # gioi han thoi gian chay stream (None = chay den khi dung)


@dataclass
class RoiConfig:
    # thu tu: trai-gan, phai-gan, phai-xa, trai-xa (pixel)
    points: list[list[float]] = field(default_factory=list)
    width_m: float = 3.5
    length_m: float = 12.0


@dataclass
class SpeedConfig:
    min_track_points: int = 5      # so diem toi thieu trong ROI de tinh hoi quy (v_B)
    max_kmh: float = 200.0         # loai bo ket qua phi ly
    min_kmh: float = 1.0


@dataclass
class OutputConfig:
    video: str = "results/output.mp4"
    draw_trails: bool = True


@dataclass
class Config:
    source: SourceConfig
    roi: RoiConfig
    model: str = "models/yolo11n.onnx"
    device: str | int = "auto"     # auto | cpu | 0
    classes: list[int] = field(default_factory=lambda: [2, 5, 7])
    conf: float = 0.35
    iou: float = 0.5
    imgsz: int = 640
    tracker: str = "bytetrack.yaml"
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self) -> "Config":
        """Kiểm tra tính hợp lệ của cấu hình.

        Input: self (Config đã dựng xong)
        Output: chính self nếu hợp lệ; raise ValueError nếu sai
        """
        if self.source.type not in ("video", "stream"):
            raise ValueError(f"source.type phai la 'video' hoac 'stream', nhan duoc: {self.source.type}")
        if self.source.type == "video" and not self.source.path:
            raise ValueError("source.path dang trong (che do video)")
        if self.source.type == "stream" and self.source.url in ("", None):
            raise ValueError("source.url dang trong (che do stream)")
        pts = self.roi.points
        if len(pts) != 4 or any(len(p) != 2 for p in pts):
            raise ValueError("roi.points phai gom dung 4 diem [x, y]")
        if self.roi.width_m <= 0 or self.roi.length_m <= 0:
            raise ValueError("roi.width_m va roi.length_m phai > 0")
        if not self.classes:
            raise ValueError("classes dang trong")
        return self


def _build(cls, data: dict[str, Any] | None):
    """Tạo một dataclass từ dict, báo lỗi nếu có khóa lạ.

    Input: cls: dataclass đích; data: dict các trường (hoặc None)
    Output: đối tượng cls; raise ValueError khi có khóa không hợp lệ
    """
    data = data or {}
    names = {f.name for f in fields(cls)}
    known = {k: v for k, v in data.items() if k in names}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"Khoa khong hop le trong {cls.__name__}: {sorted(unknown)}")
    return cls(**known)


def config_from_dict(d: dict[str, Any]) -> Config:
    """Dựng Config đầy đủ (kèm các cấu hình con) từ dict đọc từ YAML.

    Input: d: dict có các khóa source, roi, speed, output và các trường gốc
    Output: Config đã validate
    """
    d = dict(d)
    source = _build(SourceConfig, d.pop("source", None))
    roi = _build(RoiConfig, d.pop("roi", None))
    speed = _build(SpeedConfig, d.pop("speed", None))
    output = _build(OutputConfig, d.pop("output", None))
    cfg = _build(Config, {**d, "source": source, "roi": roi, "speed": speed, "output": output})
    return cfg.validate()


def load_config(path: str | Path, **overrides: Any) -> Config:
    """Đọc file YAML thành Config, cho phép ghi đè nhanh từng khóa.

    Input: path: đường dẫn YAML; **overrides: khóa dạng 'source.path' (hoặc 'source__path') -> giá trị mới
    Output: Config đã validate
    """
    with open(path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    for key, val in overrides.items():
        node = d
        parts = key.replace("__", ".").split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return config_from_dict(d)
