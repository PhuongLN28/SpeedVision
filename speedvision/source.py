"""Dau vao: file video hoac camera stream. Luon tra ve (frame, timestamp_giay)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np

from .config import SourceConfig


@dataclass
class SourceInfo:
    width: int
    height: int
    fps: float
    total_frames: int | None  # None voi stream


def as_capture_source(src: str | int) -> str | int:
    """Đổi chuỗi số ('0') thành chỉ số webcam, còn lại giữ nguyên.

    Input: src: đường dẫn, URL hoặc chuỗi số/số nguyên
    Output: int (webcam) hoặc giá trị gốc để truyền cho cv2.VideoCapture
    """
    return int(src) if isinstance(src, str) and src.isdigit() else src


class VideoSource:
    """Doc file video. Timestamp lay tu CAP_PROP_POS_MSEC (thoi gian that cua frame)."""

    def __init__(self, path: str):
        """Mở file video và đọc thông tin (kích thước, fps, số frame).

        Input: path: đường dẫn file video
        Output: None; raise FileNotFoundError nếu không mở được
        """
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Khong mo duoc video: {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        self.info = SourceInfo(
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            float(fps), n,
        )

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        """Đọc lần lượt các frame của file kèm thời gian thật (giây).

        Input: không có
        Output: iterator (frame BGR, t_giây)
        """
        idx = 0
        last_t = -1.0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            # Mot so backend khong co timestamp -> dung frame_index / fps
            if t <= last_t:
                t = idx / self.info.fps
            last_t = t
            idx += 1
            yield frame, t

    def release(self) -> None:
        """Giải phóng file video.

        Input: không có
        Output: None
        """
        self.cap.release()


class StreamSource:
    """Doc camera (RTSP/HTTP/webcam) trong luong rieng, chi giu frame moi nhat.

    Timestamp = time.monotonic() luc nhan frame. Neu xu ly cham hon camera,
    frame cu bi bo qua; vi the toc do phai tinh bang timestamp, KHONG dem frame.
    """

    def __init__(self, url: str | int, fps_hint: float = 25.0, max_seconds: float | None = None):
        """Kết nối camera và khởi động luồng nền đọc frame.

        Input: url: RTSP/HTTP hoặc số webcam; fps_hint: fps dự phòng; max_seconds: giới hạn thời gian chạy
        Output: None; raise ConnectionError nếu không kết nối được
        """
        url = as_capture_source(url)
        self.cap = cv2.VideoCapture(url)
        if not self.cap.isOpened():
            raise ConnectionError(f"Khong ket noi duoc stream: {url}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and 1 <= fps <= 120 else fps_hint
        self.info = SourceInfo(
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            float(fps), None,
        )
        self.max_seconds = max_seconds
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray, float] | None = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        """Luồng nền: đọc camera liên tục, chỉ giữ frame mới nhất.

        Input: không có
        Output: None (chạy đến khi dừng)
        """
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            t = time.monotonic()
            if not ok:
                self._stop.set()
                break
            with self._lock:
                self._latest = (frame, t)
                self._seq += 1

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        """Trả về frame mới nhất mỗi khi có frame mới (bỏ frame cũ nếu xử lý chậm).

        Input: không có
        Output: iterator (frame BGR, t_giây tính từ frame đầu)
        """
        t0 = None
        seen = 0
        while not (self._stop.is_set() and seen == self._seq):
            with self._lock:
                item, seq = self._latest, self._seq
            if item is None or seq == seen:
                time.sleep(0.002)
                continue
            seen = seq
            frame, t = item
            if t0 is None:
                t0 = t
            if self.max_seconds is not None and t - t0 > self.max_seconds:
                break
            yield frame, t - t0

    def release(self) -> None:
        """Dừng luồng đọc và đóng kết nối camera.

        Input: không có
        Output: None
        """
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()


def open_source(cfg: SourceConfig) -> VideoSource | StreamSource:
    """Tạo nguồn đầu vào theo source.type.

    Input: cfg: SourceConfig
    Output: VideoSource hoặc StreamSource
    """
    if cfg.type == "video":
        return VideoSource(cfg.path)
    return StreamSource(cfg.url, fps_hint=cfg.fps, max_seconds=cfg.max_seconds)
