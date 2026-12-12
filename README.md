# SpeedVision

Hệ thống thị giác máy tính đo tốc độ xe (car, bus, truck) từ video hoặc camera stream theo **v = s / t**:

- **s**: lấy từ vạch kẻ đường. Người dùng chọn 4 góc vùng đo (ROI) trên ảnh, phép biến đổi phối cảnh (homography) đổi pixel sang mét.
- **t**: lấy từ timestamp thật của từng frame, có **nội suy thời điểm xe cắt vạch** giữa 2 frame, nên chính xác hơn đếm frame nguyên.
- Model: Ultralytics YOLO (COCO) export sang **ONNX** (đã thử yolo11n và yolo26s), tracking bằng ByteTrack.

Chi tiết phương pháp: [PLAN.md](PLAN.md). Cấu trúc code: [STRUCTURE.md](STRUCTURE.md).

## Chạy trên Google Colab (GPU)

1. Upload model ONNX và video lên `MyDrive/SpeedVision/`.
2. Mở `notebooks/speedvision_colab.ipynb` trên Colab (*File > Open notebook > GitHub*), chọn runtime **T4 GPU**.
3. Chạy lần lượt các ô. Video kết quả được lưu ở `MyDrive/SpeedVision/results/`.

## Chạy trên máy local

```bash
pip install -r requirements.txt
# đặt model vào models/ và video vào data/ (xem configs/camera1_demo.yaml)
python -m speedvision.tools.preview_roi --config configs/camera1_demo.yaml --at 10 --grid 6   # kiểm tra ROI
python main.py --config configs/camera1_demo.yaml                                            # chạy
python main.py --config configs/camera1_demo.yaml --source-type stream --url rtsp://...      # camera
```

Trong thư mục traffic_project (video và `yolo26s.onnx` nằm ngay ở thư mục gốc): `python main.py --config configs/traffic_project_local.yaml`

Chưa có file ONNX thì export bằng: `yolo export model=yolo11n.pt format=onnx imgsz=640`

## Cấu hình

Mọi thông số nằm trong file YAML (`configs/default.yaml` có chú thích từng dòng):

| Mục | Ý nghĩa |
|---|---|
| `source.type` | `video` (file) hoặc `stream` (RTSP/HTTP/webcam) |
| `classes` | `[2, 5, 7]` = car, bus, truck |
| `roi.points` | 4 góc vùng đo (pixel): trái-gần, phải-gần, phải-xa, trái-xa |
| `roi.length_m` | Chiều dài thật giữa vạch vào và vạch ra (= N chu kỳ vạch đứt) |
| `roi.width_m` | Bề rộng thật, chỉ ảnh hưởng trục ngang |

## Kết quả trên video demo

Video 1920×1080, 25 fps, 47,7 giây, ROI dài 34 m (vạch đứt 2 m + 4 m). Đo được 32 xe, tốc độ trung bình 34 km/h. Hai phương pháp (v_A cắt vạch, v_B hồi quy) lệch nhau trung bình 0,5 km/h. Hai xe buýt dừng đón khách trong ROI nên có tốc độ trung bình thấp (5–8 km/h), đúng với v = s/t.

## Test

```bash
pytest -q tests
```
