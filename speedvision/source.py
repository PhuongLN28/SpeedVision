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


class VideoSource:
    """Doc file video. Timestamp lay tu CAP_PROP_POS_MSEC (thoi gian that cua frame)."""

    def __init__(self, path: str):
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
        idx = 0
        last_t = -1.0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            t = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            # Mot so backend khong co timestamp -> dung frame_index / fps
            if t <= last_t or (idx > 0 and t == 0.0):
                t = idx / self.info.fps
            last_t = t
            idx += 1
            yield frame, t

    def release(self) -> None:
        self.cap.release()


class StreamSource:
    """Doc camera (RTSP/HTTP/webcam) trong luong rieng, chi giu frame moi nhat.

    Timestamp = time.monotonic() luc nhan frame. Neu xu ly cham hon camera,
    frame cu bi bo qua; vi the toc do phai tinh bang timestamp, KHONG dem frame.
    """

    def __init__(self, url: str | int, fps_hint: float = 25.0, max_seconds: float | None = None):
        if isinstance(url, str) and url.isdigit():
            url = int(url)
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
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()


def open_source(cfg: SourceConfig) -> VideoSource | StreamSource:
    if cfg.type == "video":
        return VideoSource(cfg.path)
    return StreamSource(cfg.url, fps_hint=cfg.fps, max_seconds=cfg.max_seconds)
