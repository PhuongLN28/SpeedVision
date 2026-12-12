# SpeedVision – Tổ chức thư mục và code

Tài liệu này đi kèm [PLAN.md](PLAN.md). Mục tiêu: code chạy được ở **2 nơi** mà không cần sửa:

- **Google Colab (GPU)**: chạy chính, thông qua notebook `notebooks/speedvision_colab.ipynb`.
- **Máy local (CPU)**: chạy bằng `python main.py --config ...`, dùng để thử nhanh hoặc khi có GPU sau này.

Nguyên tắc: **toàn bộ logic nằm trong package `speedvision/`**. Notebook và `main.py` chỉ là "vỏ" gọi vào package, nên sửa code ở một chỗ là cả hai đều dùng được.

## 1. Cây thư mục

```
SpeedVision/
├── README.md                  # Giới thiệu, cách chạy nhanh (Colab + local)
├── PLAN.md                    # Kế hoạch & phương pháp (v = s/t, homography, timestamp)
├── STRUCTURE.md               # File này
├── requirements.txt           # Thư viện cho máy local (CPU)
├── requirements-colab.txt     # Thư viện thêm cho Colab (onnxruntime-gpu)
├── .gitignore                 # Bỏ qua models/*.onnx, data/*, results/*
│
├── configs/
│   ├── default.yaml           # Config mẫu đầy đủ, có chú thích từng dòng
│   └── camera1_demo.yaml      # Config cho video demo (ROI đã đo sẵn)
│
├── speedvision/               # Package chính – toàn bộ logic ở đây
│   ├── __init__.py
│   ├── config.py              # Đọc & kiểm tra YAML -> dataclass Config
│   ├── source.py              # Đầu vào: VideoSource / StreamSource, trả về (frame, timestamp)
│   ├── geometry.py            # Homography: pixel <-> mét, điểm trong ROI, vạch vào/ra
│   ├── detector.py            # Bọc Ultralytics: load ONNX, track(), lọc classes [2,5,7]
│   ├── speed.py               # Lịch sử track, nội suy thời điểm cắt vạch, v_A và v_B
│   ├── visualize.py           # Vẽ ROI, vạch, bbox, ID, loại xe, km/h lên frame
│   ├── pipeline.py            # Ghép tất cả: run(config) -> ghi video output
│   └── tools/
│       └── preview_roi.py     # Vẽ ROI + lưới mét lên 1 frame, đo nét/khoảng trống vạch
│
├── main.py                    # CLI local: python main.py --config configs/camera1_demo.yaml
│
├── notebooks/
│   └── speedvision_colab.ipynb   # Notebook chạy trên Colab (xem mục 3)
│
├── tests/                     # Test nhanh, không cần GPU/video
│   ├── test_geometry.py       # Homography với hình chữ nhật đã biết
│   └── test_speed.py          # Track giả lập chạy đều 50 km/h -> kết quả ~50 km/h
│
├── models/                    # (không commit) yolo*.onnx
├── data/                      # (không commit) video đầu vào
└── results/                   # (không commit) video output
```

File ONNX và video **không đưa lên GitHub** (nặng). Trên Colab chúng được lấy từ Google Drive (mục 3).

## 2. Vai trò từng module

| Module | Nhiệm vụ | Hàm/lớp chính |
|---|---|---|
| `config.py` | Đọc YAML, kiểm tra ROI đủ 4 điểm, classes hợp lệ, đường dẫn tồn tại | `load_config(path) -> Config` |
| `source.py` | Mở video hoặc stream theo `source.type`; luôn trả **timestamp** cùng frame (video: `CAP_PROP_POS_MSEC`; stream: `time.monotonic()` trong luồng đọc riêng, giữ frame mới nhất) | `open_source(cfg) -> Iterator[(frame, t_sec)]` |
| `geometry.py` | Tính H từ 4 điểm + `width_m`, `length_m`; đổi điểm pixel -> mét; kiểm tra điểm trong ROI | `RoadPlane.from_roi(...)`, `.to_metric(pts)`, `.contains(pt)` |
| `detector.py` | `YOLO(path, task="detect")`, gọi `track(persist=True, tracker="bytetrack.yaml", classes=..., device=...)` | `Detector.track(frame) -> list[Detection(id, cls, box)]` |
| `speed.py` | Lưu (t, y_m) theo ID; phát hiện cắt vạch vào/ra có nội suy; tính v_A (2 vạch) và v_B (hồi quy); lọc kết quả phi lý | `SpeedEstimator.update(dets, t) -> dict[id, km/h]` |
| `visualize.py` | Vẽ mọi thứ lên frame | `draw(frame, plane, dets, speeds)` |
| `pipeline.py` | Vòng lặp chính: source -> detector -> geometry -> speed -> visualize -> `VideoWriter` | `run(cfg, show=False) -> output_path` |
| `tools/preview_roi.py` | Ảnh kiểm tra ROI; local thì click để in tọa độ, Colab thì hiện ảnh có lưới tọa độ để đọc số | `preview(cfg, frame_idx=0)` |

Luồng dữ liệu:

```
config.yaml ─► source ──(frame, t)──► detector ──(id, cls, box)──► geometry ──(id, x_m, y_m)──► speed ──(id, km/h)──► visualize ──► output.mp4
```

## 3. Notebook Colab (`notebooks/speedvision_colab.ipynb`)

Mỗi ô (cell) làm một việc, chạy từ trên xuống:

| # | Ô | Nội dung |
|---|---|---|
| 1 | Kiểm tra GPU | `!nvidia-smi`. Nhắc chọn *Runtime > Change runtime type > T4 GPU* |
| 2 | Lấy code | `!git clone https://github.com/PhuongLN28/SpeedVision.git` (hoặc `git pull` nếu đã có), `%cd SpeedVision` |
| 3 | Cài thư viện | `!pip install -q -r requirements-colab.txt` |
| 4 | Kết nối Drive | `drive.mount('/content/drive')`; khai báo `MODEL_PATH`, `VIDEO_PATH` trỏ vào thư mục trên Drive, ví dụ `MyDrive/SpeedVision/` |
| 5 | Load config | Đọc `configs/camera1_demo.yaml`, ghi đè `model`, `source.path`, `output.video` bằng đường dẫn Drive |
| 6 | Kiểm tra model | Load ONNX, in `model.names` và provider đang dùng (phải thấy `CUDAExecutionProvider`) |
| 7 | Xem ROI | Gọi `preview_roi` và hiện ảnh bằng matplotlib (có lưới tọa độ pixel để chỉnh 4 điểm nếu cần) |
| 8 | Chạy pipeline | `run(cfg)` có thanh tiến trình (tqdm) |
| 9 | Xem kết quả | Phát video output ngay trong notebook; lưu bản sao vào Drive |

Lưu ý riêng cho Colab:

- **GPU cho ONNX:** Ultralytics chạy ONNX qua `onnxruntime`. Muốn dùng GPU phải cài **`onnxruntime-gpu`** (không cài kèm bản `onnxruntime` CPU) và gọi với `device=0`. Ô 6 sẽ báo rõ đang chạy GPU hay CPU.
- **Không có `cv2.imshow` và không click chuột được:** vì vậy ROI nhập bằng số trong config (đúng như bạn muốn), còn ảnh xem trước hiện bằng matplotlib.
- **Video output:** OpenCV ghi `mp4v` thì trình duyệt có thể không phát được. Notebook sẽ chuyển sang H.264 bằng `ffmpeg` (Colab có sẵn) trước khi hiển thị.
- **Chế độ stream trên Colab:** Colab chạy trên máy chủ Google nên **không truy cập được camera trong mạng LAN nhà bạn**. Chỉ dùng được stream công khai trên internet. Với camera nội bộ thì chạy `main.py` trên máy local.
- Phiên Colab bị xóa khi ngắt kết nối, nên video output luôn được lưu vào Drive.

## 4. Config và thư viện

`configs/default.yaml` (theo PLAN.md mục 2.4):

```yaml
source:
  type: video                 # video | stream
  path: data/traffic.mp4      # video
  # url: rtsp://...           # stream (hoặc 0 cho webcam)
model: models/yolo11n.onnx
device: auto                  # auto | cpu | 0 (GPU)
classes: [2, 5, 7]            # car, bus, truck
conf: 0.35
roi:
  points: [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]   # trái-gần, phải-gần, phải-xa, trái-xa
  width_m: 3.5
  length_m: 12.0
speed:
  min_track_points: 5
  max_kmh: 200
output:
  video: results/output.mp4
```

`requirements.txt`: `ultralytics`, `onnxruntime`, `opencv-python`, `numpy`, `pyyaml`, `tqdm`.
`requirements-colab.txt`: như trên nhưng thay `onnxruntime` bằng `onnxruntime-gpu`. Colab đã có sẵn opencv và numpy.

## 5. Thứ tự viết code (khớp 4 bước trong PLAN.md)

1. **Bước 1:** khung thư mục, `config.py`, `source.py`, `geometry.py`, `tools/preview_roi.py`, `test_geometry.py`, notebook ô 1–7. Đo ROI cho video demo -> `camera1_demo.yaml`.
2. **Bước 2:** `detector.py`, `visualize.py` (bbox + ID), `pipeline.py` bản đầu, notebook ô 8–9.
3. **Bước 3:** `speed.py` + `test_speed.py`, gắn km/h lên video.
4. **Bước 4:** hoàn thiện `main.py`, README, đánh giá sai số.
