"""Kiem tra ROI: ve khung + luoi met len 1 frame.

Dung local:
    python -m speedvision.tools.preview_roi --config configs/camera1_demo.yaml --click
    -> click chuot len anh de in toa do pixel VA toa do met (dung de do net/khoang trong vach).
Dung Colab: goi preview(cfg) roi hien anh bang matplotlib.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from ..config import Config, load_config
from ..geometry import RoadPlane
from ..source import as_capture_source
from ..visualize import FONT, draw_roi


def read_frame(cfg: Config, at_sec: float = 0.0) -> np.ndarray:
    """Đọc một frame từ nguồn trong config.

    Input: cfg: Config; at_sec: giây cần lấy (chỉ với video)
    Output: ảnh BGR; raise RuntimeError nếu không đọc được
    """
    src = cfg.source.path if cfg.source.type == "video" else cfg.source.url
    cap = cv2.VideoCapture(as_capture_source(src))
    if cfg.source.type == "video" and at_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, at_sec * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Khong doc duoc frame tu nguon")
    return frame


def preview(cfg: Config, at_sec: float = 0.0, grid_step_m: float = 2.0,
            frame: np.ndarray | None = None) -> np.ndarray:
    """Vẽ ROI, lưới mét và nhãn khoảng cách lên một frame để kiểm tra hiệu chuẩn.

    Input: cfg: Config; at_sec: giây lấy frame; grid_step_m: bước lưới (m); frame: ảnh có sẵn (None -> đọc từ nguồn)
    Output: ảnh BGR đã vẽ
    """
    plane = RoadPlane.from_roi(cfg.roi)
    img = read_frame(cfg, at_sec) if frame is None else frame.copy()
    draw_roi(img, plane)
    W, L = plane.width_m, plane.length_m
    for y in np.arange(0, L + 1e-6, grid_step_m):
        a, b = plane.to_pixel(np.array([[0, y], [W, y]])).astype(int)
        cv2.line(img, tuple(a), tuple(b), (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"{y:.0f} m", (int(b[0]) + 6, int(b[1]) + 5), FONT,
                    0.55, (0, 255, 255), 2, cv2.LINE_AA)
    for x in np.linspace(0, W, 6):
        a, b = plane.to_pixel(np.array([[x, 0], [x, L]])).astype(int)
        cv2.line(img, tuple(a), tuple(b), (0, 255, 255), 1, cv2.LINE_AA)
    for i, (x, y) in enumerate(plane.polygon, 1):
        cv2.circle(img, (int(x), int(y)), 7, (0, 0, 255), -1)
        cv2.putText(img, str(i), (int(x) + 8, int(y) - 8), FONT, 0.9,
                    (0, 0, 255), 2, cv2.LINE_AA)
    return img


def _click_mode(cfg: Config, img: np.ndarray) -> None:
    """Mở cửa sổ, mỗi lần click in tọa độ pixel và mét của điểm đó.

    Input: cfg: Config; img: ảnh BGR để hiển thị
    Output: None (chạy đến khi bấm q hoặc Esc)
    """
    plane = RoadPlane.from_roi(cfg.roi)
    win = "preview_roi (click de in toa do, q de thoat)"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            xm, ym = plane.to_metric(np.array([[x, y]]))[0]
            print(f"pixel=({x}, {y})  ->  met=(x={xm:.2f}, y={ym:.2f})")

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, img)
        if cv2.waitKey(20) & 0xFF in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


def main() -> None:
    """Chạy công cụ kiểm tra ROI từ dòng lệnh.

    Input: argv: --config (bắt buộc), --at, --grid, --out, --click
    Output: None (lưu ảnh preview, tùy chọn mở cửa sổ click)
    """
    ap = argparse.ArgumentParser(description="Kiem tra ROI va luoi met")
    ap.add_argument("--config", required=True)
    ap.add_argument("--at", type=float, default=0.0, help="giay lay frame")
    ap.add_argument("--grid", type=float, default=2.0, help="khoang cach luoi (m)")
    ap.add_argument("--out", default="results/roi_preview.jpg")
    ap.add_argument("--click", action="store_true", help="mo cua so, click de in toa do")
    a = ap.parse_args()
    cfg = load_config(a.config)
    img = preview(cfg, a.at, a.grid)
    cv2.imwrite(a.out, img)
    print(f"Da luu {a.out}")
    if a.click:
        _click_mode(cfg, img)


if __name__ == "__main__":
    main()
