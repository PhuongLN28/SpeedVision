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
        src = np.array(roi.points, dtype=np.float32)
        W, L = float(roi.width_m), float(roi.length_m)
        # trai-gan, phai-gan, phai-xa, trai-xa
        dst = np.array([[0, 0], [W, 0], [W, L], [0, L]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        return cls(H, np.linalg.inv(H), src.astype(np.int32), W, L)

    def to_metric(self, pts_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2))
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def to_pixel(self, pts_m: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_m, dtype=np.float64).reshape(-1, 1, 2)
        if len(pts) == 0:
            return np.zeros((0, 2))
        return cv2.perspectiveTransform(pts, self.H_inv).reshape(-1, 2)

    def contains_metric(self, xy_m: np.ndarray, margin_m: float = 0.0) -> np.ndarray:
        xy = np.atleast_2d(xy_m)
        return (
            (xy[:, 0] >= -margin_m) & (xy[:, 0] <= self.width_m + margin_m)
            & (xy[:, 1] >= -margin_m) & (xy[:, 1] <= self.length_m + margin_m)
        )

    @property
    def entry_line_px(self) -> tuple[tuple[int, int], tuple[int, int]]:
        p = self.polygon
        return tuple(p[0]), tuple(p[1])

    @property
    def exit_line_px(self) -> tuple[tuple[int, int], tuple[int, int]]:
        p = self.polygon
        return tuple(p[3]), tuple(p[2])


def ground_point(box_xyxy: np.ndarray) -> np.ndarray:
    """Diem dai dien cho xe: tam canh duoi bbox (gan cho banh xe cham dat)."""
    b = np.atleast_2d(box_xyxy)
    return np.stack([(b[:, 0] + b[:, 2]) / 2.0, b[:, 3]], axis=1)
