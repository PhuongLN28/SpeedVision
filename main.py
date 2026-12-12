"""Chay SpeedVision tren may local.

    python main.py --config configs/camera1_demo.yaml
    python main.py --config configs/camera1_demo.yaml --show            # xem truc tiep
    python main.py --config configs/default.yaml --source-type stream --url rtsp://...
"""
from __future__ import annotations

import argparse

from speedvision import load_config, run


def main() -> None:
    """Đọc tham số dòng lệnh, nạp config và chạy pipeline.

    Input: argv: --config (bắt buộc), --show, --max-frames, các cờ ghi đè (--video, --url, --model, --output, --device)
    Output: None (ghi video ra output.video và in bảng kết quả)
    """
    ap = argparse.ArgumentParser(description="SpeedVision - do toc do xe v = s/t")
    ap.add_argument("--config", required=True, help="file YAML")
    ap.add_argument("--show", action="store_true", help="hien cua so xem truc tiep")
    ap.add_argument("--max-frames", type=int, default=None, help="chi chay N frame dau (de thu)")
    ap.add_argument("--source-type", choices=["video", "stream"], help="ghi de source.type")
    ap.add_argument("--video", help="ghi de source.path")
    ap.add_argument("--url", help="ghi de source.url")
    ap.add_argument("--model", help="ghi de model")
    ap.add_argument("--output", help="ghi de output.video")
    ap.add_argument("--device", help="auto | cpu | 0")
    a = ap.parse_args()

    overrides = {}
    for key, val in [("source.type", a.source_type), ("source.path", a.video), ("source.url", a.url),
                     ("model", a.model), ("output.video", a.output), ("device", a.device)]:
        if val is not None:
            overrides[key] = int(val) if key == "device" and val.isdigit() else val
    cfg = load_config(a.config, **overrides)
    run(cfg, show=a.show, max_frames=a.max_frames)


if __name__ == "__main__":
    main()
