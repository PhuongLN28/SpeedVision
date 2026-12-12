"""Vong lap chinh: source -> detector -> geometry -> speed -> visualize -> video output."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .detector import Detector
from .geometry import RoadPlane, ground_point
from .source import open_source
from .speed import SpeedEstimator, SpeedResult
from .visualize import draw_detections, draw_hud, draw_roi


def run(cfg: Config, show: bool = False, max_frames: int | None = None,
        progress: bool = True) -> tuple[str, list[SpeedResult]]:
    """Chạy toàn bộ pipeline: đọc frame -> detect/track -> đo tốc độ -> vẽ -> ghi video.

    Input: cfg: Config; show: hiện cửa sổ xem trực tiếp; max_frames: dừng sau N frame; progress: hiện thanh tiến độ
    Output: (đường dẫn video output, list[SpeedResult])
    """
    plane = RoadPlane.from_roi(cfg.roi)
    est = SpeedEstimator(cfg.roi.length_m, cfg.roi.width_m, cfg.speed.min_track_points,
                         cfg.speed.min_kmh, cfg.speed.max_kmh)
    det = Detector(cfg.model, cfg.classes, cfg.conf, cfg.iou, cfg.imgsz, cfg.device, cfg.tracker)
    src = open_source(cfg.source)
    info = src.info

    out_path = Path(cfg.output.video)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps,
                             (info.width, info.height))

    total = info.total_frames if max_frames is None else min(max_frames, info.total_frames or max_frames)
    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=total, unit="frame")
        except ImportError:
            pass

    n = 0
    tick = time.perf_counter()
    fps_proc = None
    try:
        for frame, t in src:
            dets = det.track(frame)
            xy_m = plane.to_metric(ground_point(dets.boxes))
            # bbox cham mep duoi anh -> diem cham dat khong tin cay
            valid = dets.boxes[:, 3] < info.height - 2
            est.update(t, dets.ids, dets.classes, xy_m, valid)

            draw_roi(frame, plane)
            draw_detections(frame, dets, det.names, est, plane, cfg.output.draw_trails)
            n += 1
            if n % 10 == 0:
                now = time.perf_counter()
                fps_proc = 10 / (now - tick)
                tick = now
            draw_hud(frame, t, len(est.results), fps_proc)
            writer.write(frame)
            if bar is not None:
                bar.update(1)
            if show:
                cv2.imshow("SpeedVision", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if max_frames is not None and n >= max_frames:
                break
    finally:
        src.release()
        writer.release()
        if bar is not None:
            bar.close()
        if show:
            cv2.destroyAllWindows()

    print(f"[SpeedVision] {n} frame | {det.runtime_info()}")
    print_results(est.results, det.names)
    print(f"[SpeedVision] Video output: {out_path}")
    return str(out_path), est.results


def print_results(results: list[SpeedResult], names: dict[int, str]) -> None:
    """In bảng tốc độ từng xe và thống kê tổng hợp.

    Input: results: list[SpeedResult]; names: id class -> tên loại xe
    Output: None (in ra màn hình)
    """
    if not results:
        print("[SpeedVision] Chua co xe nao di het ROI.")
        return
    print(f"{'ID':>5} {'loai':>6} {'t_vao':>7} {'t_ra':>7} {'v_A':>7} {'v_B':>7}")
    for r in results:
        vb = f"{r.v_b_kmh:7.1f}" if r.v_b_kmh is not None else "      -"
        print(f"{r.track_id:>5} {names.get(r.cls, r.cls):>6} {r.t_enter:7.2f} {r.t_exit:7.2f} "
              f"{r.v_a_kmh:7.1f} {vb}")
    va = np.array([r.v_a_kmh for r in results])
    diffs = [abs(r.v_a_kmh - r.v_b_kmh) for r in results if r.v_b_kmh is not None]
    print(f"[SpeedVision] {len(results)} xe | v_A trung binh {va.mean():.1f} km/h"
          + (f" | |v_A - v_B| trung binh {np.mean(diffs):.1f} km/h" if diffs else ""))
