"""Ve ROI, vach vao/ra, bbox, ID, loai xe va toc do len frame."""
from __future__ import annotations

import cv2
import numpy as np

from .detector import Detections
from .geometry import RoadPlane
from .speed import SpeedEstimator

CLASS_COLORS = {2: (255, 180, 0), 5: (0, 200, 255), 7: (180, 0, 255)}  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_roi(frame: np.ndarray, plane: RoadPlane, alpha: float = 0.18) -> None:
    """Vẽ vùng ROI (tô màu mờ), vạch vào (đỏ), vạch ra (xanh) và chiều dài L.

    Input: frame: ảnh BGR (sửa trực tiếp); plane: RoadPlane; alpha: độ đậm tô màu
    Output: None
    """
    overlay = frame.copy()
    cv2.fillPoly(overlay, [plane.polygon], (255, 200, 0))
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)
    cv2.polylines(frame, [plane.polygon], True, (255, 200, 0), 2, cv2.LINE_AA)
    a, b = plane.entry_line_px
    cv2.line(frame, a, b, (60, 60, 255), 3, cv2.LINE_AA)
    a2, b2 = plane.exit_line_px
    cv2.line(frame, a2, b2, (60, 255, 60), 3, cv2.LINE_AA)
    cv2.putText(frame, f"L = {plane.length_m:.1f} m", (a2[0], a2[1] - 10), FONT, 0.8,
                (60, 255, 60), 2, cv2.LINE_AA)


def _label(frame, text, x, y, color):
    """Vẽ nhãn chữ trên nền màu.

    Input: frame: ảnh BGR; text; x, y: góc dưới-trái nhãn (pixel); color: BGR
    Output: None
    """
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.7, 2)
    y = max(y, th + 6)
    cv2.rectangle(frame, (x, y - th - 8), (x + tw + 8, y), color, -1)
    cv2.putText(frame, text, (x + 4, y - 5), FONT, 0.7, (0, 0, 0), 2, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, dets: Detections, names: dict[int, str],
                    est: SpeedEstimator, plane: RoadPlane, trails: bool = True) -> None:
    """Vẽ bbox, ID, loại xe, tốc độ và vết di chuyển của từng xe.

    Input: frame: ảnh BGR; dets: Detections; names: id class -> tên; est: SpeedEstimator; plane: RoadPlane; trails: có vẽ vết hay không
    Output: None
    """
    for tid, c, box in zip(dets.ids, dets.classes, dets.boxes):
        color = CLASS_COLORS.get(int(c), (200, 200, 200))
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, ((x1 + x2) // 2, y2), 4, (0, 0, 255), -1)
        text = f"#{tid} {names.get(int(c), c)}"
        sp = est.display_speed(tid)
        if sp is not None:
            v, final = sp
            text += f" {v:.0f} km/h" if final else f" ~{v:.0f} km/h"
        _label(frame, text, x1, y1, color)
        if trails:
            pts_m = est.trail(tid)
            if len(pts_m) >= 2:
                pts = plane.to_pixel(np.array(pts_m)).astype(np.int32)
                cv2.polylines(frame, [pts], False, color, 2, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, t: float, n_done: int, fps_proc: float | None = None) -> None:
    """Vẽ thanh thông tin: thời gian, số xe đã đo, FPS xử lý.

    Input: frame: ảnh BGR; t: giây; n_done: số xe đã có kết quả; fps_proc: FPS xử lý (hoặc None)
    Output: None
    """
    text = f"t = {t:6.2f} s | da do: {n_done} xe"
    if fps_proc:
        text += f" | {fps_proc:.1f} FPS"
    cv2.rectangle(frame, (10, 60), (10 + 14 * len(text), 95), (0, 0, 0), -1)
    cv2.putText(frame, text, (18, 86), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
