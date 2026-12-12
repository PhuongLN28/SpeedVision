"""Homography: doi toa do pixel tren anh sang met tren mat duong."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import RoiConfig


@dataclass
class RoadPlane:
    """Mat phang duong.

    He toa do met: x theo chieu ngang (0 = canh trai ROI), y doc theo duong,
    y = 0 tai vach gan camera (diem 1-2), y = length_m tai vach xa (diem 3-4).
    """

    H: np.ndarray            # pixel -> met
    H_inv: np.ndarray        # met -> pixel
    polygon: np.ndarray      # 4 diem ROI (pixel), int32
    width_m: float
    length_m: float

    @classmethod
    def from_roi(cls, roi: RoiConfig) -> "RoadPlane":
        """Tính homography pixel -> mét từ 4 góc ROI và kích thước thật.

        Input: roi: RoiConfig (4 điểm pixel theo thứ tự trái-gần, phải-gần, phải-xa, trái-xa; width_m; length_m)
        Output: RoadPlane
        """
        src = np.array(roi.points, dtype=np.float32)
        W, L = float(roi.width_m), float(roi.length_m)
        # trai-gan, phai-gan, phai-xa, trai-xa
        dst = np.array([[0, 0], [W, 0], [W, L], [0, L]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        return cls(H, np.linalg.inv(H), src.astype(np.int32), W, L)

    @staticmethod
    def _apply(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
        """Áp ma trận homography 3x3 lên danh sách điểm 2D.

        Input: M: ma trận 3x3; pts: mảng (N, 2) hoặc rỗng
        Output: mảng (N, 2) float64 (rỗng -> (0, 2))
        """
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2))
        return cv2.perspectiveTransform(pts, M).reshape(-1, 2)

    def to_metric(self, pts_px: np.ndarray) -> np.ndarray:
        """Đổi tọa độ pixel trên ảnh sang mét trên mặt đường.

        Input: pts_px: mảng (N, 2) [x, y] pixel
        Output: mảng (N, 2) [x_m, y_m]
        """
        return self._apply(self.H, pts_px)

    def to_pixel(self, pts_m: np.ndarray) -> np.ndarray:
        """Đổi tọa độ mét trên mặt đường về pixel trên ảnh.

        Input: pts_m: mảng (N, 2) [x_m, y_m]
        Output: mảng (N, 2) [x, y] pixel
        """
        return self._apply(self.H_inv, pts_m)

    @property
    def entry_line_px(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Vạch vào (gần camera, y = 0) trên ảnh.

        Input: không có
        Output: (điểm trái, điểm phải) pixel
        """
        p = self.polygon
        return tuple(p[0]), tuple(p[1])

    @property
    def exit_line_px(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Vạch ra (xa camera, y = length_m) trên ảnh.

        Input: không có
        Output: (điểm trái, điểm phải) pixel
        """
        p = self.polygon
        return tuple(p[3]), tuple(p[2])


def ground_point(box_xyxy: np.ndarray) -> np.ndarray:
    """Lấy điểm chạm đất của xe = tâm cạnh dưới của bbox.

    Input: box_xyxy: mảng (N, 4) hoặc (4,) [x1, y1, x2, y2] pixel
    Output: mảng (N, 2) [x, y] pixel
    """
    b = np.atleast_2d(box_xyxy)
    return np.stack([(b[:, 0] + b[:, 2]) / 2.0, b[:, 3]], axis=1)
