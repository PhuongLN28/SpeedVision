# SpeedVision – Kế hoạch dự án đo tốc độ xe

## 1. Mục tiêu

Mô phỏng đo tốc độ xe ô tô trong video giao thông theo công thức **v = s / t**:

- **s (quãng đường):** lấy từ vạch kẻ đường có kích thước thật đã biết.
- **t (thời gian):** thời gian xe đi hết quãng đường đó, tính từ video.
- Người dùng vẽ **một vùng (ROI)** trên video; chỉ đo tốc độ những xe chạy trong vùng này.
- Mô hình: **Ultralytics load file ONNX**, đo các class **car, bus, truck** (COCO 2, 5, 7), chọn trong config.

Kết quả: **chỉ một video output**, có gắn ID và tốc độ (km/h) trên từng xe. Toàn bộ thông số vùng đo (ROI) nằm trong file config.

## 1b. Video đầu vào (đã kiểm tra)

- File: `traffic_project/Sysvideo 4K 8 Megapixel  IP Camera Demo traffic car.mp4`
- 1920×1080, H.264, **25 fps cố định**, 47,7 giây (1192 frame).
- Camera IP **cố định**, đặt trên cao, nhìn dọc theo đường. Xe chạy **ra xa camera**. Có 4 làn cùng chiều và vạch đứt chia làn rõ ràng ở nửa dưới khung hình, rất phù hợp để làm ROI.
- **Lưu ý quan trọng:** đây là đường ở **Trung Quốc** (chữ Hán trên mặt đường và trên timestamp, năm 2016), không phải Việt Nam. Vì vậy kích thước vạch theo QCVN 41 **có thể không đúng**. Theo GB 5768.3-2009 của Trung Quốc, vạch phân chia làn cùng chiều là: đường có tốc độ thiết kế < 60 km/h thì **nét 2 m, khoảng trống 4 m** (chu kỳ 6 m, tỉ lệ 1:2); ≥ 60 km/h thì **nét 6 m, khoảng trống 9 m** (chu kỳ 15 m). Đây là đường đô thị có trạm xe buýt, nên khả năng cao là loại 2 m + 4 m. Cần kiểm chứng (xem 2.1c).
- Trong video có xe máy, xe tải và xe buýt. Đo cả car, bus, truck; bỏ qua xe máy và người.

## 2. Ý tưởng chính

### 2.1. Quãng đường s: dùng phép biến đổi phối cảnh (homography)

Camera nhìn xiên nên 1 pixel ở gần camera và ở xa camera không cùng độ dài thật. Nếu đo s bằng pixel rồi nhân một hệ số cố định thì sai số sẽ lớn.

Cách làm:

1. Người dùng click **4 điểm** trên video, là 4 góc của một hình chữ nhật thật trên mặt đường, dựa vào vạch kẻ đường. Ví dụ: chiều ngang là bề rộng làn (vạch làn bên trái tới vạch làn bên phải), chiều dọc là từ đầu một vạch đứt đến đầu vạch đứt thứ N tiếp theo.
2. Người dùng nhập kích thước thật của hình chữ nhật đó (ví dụ rộng 3,5 m, dài 12 m).
3. Dùng `cv2.getPerspectiveTransform` để tạo ma trận H, đổi tọa độ pixel sang tọa độ mét trên mặt đường (góc nhìn từ trên xuống).
4. Tứ giác 4 điểm này cũng chính là **ROI**. Hai cạnh ngang của nó là **vạch vào** và **vạch ra**.

Điểm đại diện cho xe là **tâm cạnh dưới của bounding box** (gần chỗ bánh xe chạm đất), vì homography chỉ đúng với các điểm nằm trên mặt đường.

### 2.1b. Tính s theo vạch 2.1 (QCVN 41:2024/BGTVT, Phụ lục G)

Vạch trắng đứt chia làn cùng chiều: nét sơn L1 = 1–3 m, khoảng trống L2 = 3–9 m, **tỉ lệ L1:L2 = 1:3**.

- Một chu kỳ (1 nét + 1 khoảng trống) = L1 + L2 = **4 × L1**.
- Nếu ROI dài N chu kỳ (từ đầu nét thứ 1 đến đầu nét thứ N+1): **s = N × 4 × L1**.

| L1 | L2 | 1 chu kỳ | 2 chu kỳ | 3 chu kỳ |
|---|---|---|---|---|
| 1 m | 3 m | 4 m | 8 m | 12 m |
| 2 m | 6 m | 8 m | 16 m | 24 m |
| 3 m | 9 m | 12 m | 24 m | 36 m |

Lưu ý: vì quy chuẩn cho phép L1 từ 1 đến 3 m và tỉ lệ luôn là 1:3, **chỉ nhìn video thì không biết được L1 thật** (tỉ lệ pixel giữa nét và khoảng trống luôn là 1:3). Vì vậy L1 là một **tham số nhập vào** trong file cấu hình:
- Tốt nhất là đo thật một nét sơn tại hiện trường, hoặc dựa vào loại đường/tốc độ thiết kế của đoạn đường.
- Nếu không đo được, chọn một giá trị và ghi rõ trong báo cáo. Sai L1 sẽ làm tốc độ sai **theo đúng tỉ lệ** (ví dụ L1 thật 2 m mà nhập 3 m thì tốc độ cao hơn 50%).
- Nên chọn ROI dài **ít nhất 2–3 chu kỳ** để t đủ lớn, giảm sai số thời gian. Đặt vạch vào/ra tại **đầu nét sơn**, vì mép đầu nét dễ click chính xác hơn mép cuối bị mòn.

Chiều ngang ROI lấy theo bề rộng làn (khoảng cách giữa tim hai vạch làn). Chiều này chỉ ảnh hưởng tới chuyển động ngang của xe nên sai số nhỏ; tốc độ được tính theo trục dọc đường.

### 2.1c. Kiểm chứng kích thước vạch ngay trên video

Không cần đoán L1. Sau khi click 4 góc ROI theo **bề rộng làn** (đường đô thị thường rộng 3,25–3,5 m) và một khoảng dọc đường, homography sẽ cho phép đo chiều dài nét sơn và khoảng trống bằng mét. So sánh với các chuẩn ứng viên (VN 1:3, TQ 2+4 m, TQ 6+9 m), chuẩn nào khớp thì dùng chuẩn đó. Các chuẩn này khác nhau rất nhiều (chu kỳ 4, 6, 8, 12 hay 15 m), nên dù bề rộng làn sai khoảng 10% vẫn phân biệt được. Bước này được làm trong `preview_roi.py` (Bước 1).

### 2.2. Thời gian t: đếm frame, có cải tiến

Cách cơ bản là đếm frame: `t = (frame_ra − frame_vào) / fps`. Cách này đúng hướng, nhưng có 3 chỗ dễ sai:

| Vấn đề | Cách khắc phục |
|---|---|
| Xe cắt vạch **giữa hai frame**, nên mỗi lần đếm sai tối đa 1 frame. Ở 30 fps, sai 1/30 s trên quãng 12 m là sai khoảng 5% khi xe chạy 60 km/h. | **Nội suy tuyến tính** thời điểm cắt vạch: nếu frame k xe còn cách vạch d1, frame k+1 đã vượt vạch d2, thì thời điểm cắt = t_k + (t_{k+1} − t_k) · d1 / (d1 + d2). Sai số giảm xuống còn một phần nhỏ của 1 frame. |
| fps danh nghĩa không đúng với video thật (video điện thoại thường có fps thay đổi). | Lấy thời gian của từng frame bằng `CAP_PROP_POS_MSEC` (timestamp thật) thay vì chia cho fps cố định. Nếu video không có timestamp thì mới dùng `frame_index / fps`. |
| Bounding box rung lắc nên vị trí bị nhiễu. | Dùng thêm **phương pháp B** (bên dưới) để đối chiếu. |

Có 2 phương pháp tính tốc độ, cùng chạy để so sánh:

- **Phương pháp A, hai vạch (chính):** v = L / (t_ra − t_vào), trong đó L là chiều dài thật giữa vạch vào và vạch ra, t lấy theo nội suy ở trên. Dễ giải thích, đúng tinh thần v = s/t.
- **Phương pháp B, hồi quy (kiểm tra chéo):** với mọi frame xe nằm trong ROI, lấy cặp (thời gian, vị trí y theo mét). Fit đường thẳng y = v·t + b bằng bình phương tối thiểu. Hệ số góc v là vận tốc. Dùng nhiều điểm nên ít bị ảnh hưởng bởi nhiễu bbox, và vẫn có kết quả khi xe không đi hết ROI (ví dụ bị che).

Đổi đơn vị: km/h = m/s × 3,6.

### 2.3. Phát hiện và theo dõi xe

- `model = YOLO("model.onnx", task="detect")`
- `model.track(frame, persist=True, tracker="bytetrack.yaml", classes=CLASSES, conf=...)`
- `CLASSES` lấy từ config: `[2, 5, 7]` = car, bus, truck (model COCO gốc của Ultralytics, đã xác nhận). Nhãn trên video ghi cả loại xe, ví dụ `#12 truck 47 km/h`. Cần tracker để biết frame này và frame sau là **cùng một xe** (cùng ID).

### 2.4. Chế độ đầu vào: video file hoặc camera stream (chọn bằng config)

File `config.yaml` có mục `source`:

```yaml
source:
  type: video          # video | stream
  path: "data/traffic.mp4"   # với video: đường dẫn file
  # url: "rtsp://user:pass@ip:554/stream1"  # với stream: RTSP/HTTP hoặc số webcam (0, 1...)
model: "models/yolo.onnx"
classes: [2, 5, 7]     # car, bus, truck (COCO)
roi:
  # 4 góc vùng đo trên ảnh (pixel), theo thứ tự: trái-gần, phải-gần, phải-xa, trái-xa
  points: [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
  width_m: 3.5         # bề rộng thật (m), ví dụ bề rộng làn
  length_m: 12.0       # chiều dài thật (m) giữa vạch vào và vạch ra, = N chu kỳ vạch đứt
output:
  video: "results/output.mp4"
```

Ma trận H được tính tự động từ `roi` mỗi lần chạy, không cần lưu file riêng.

Hai chế độ dùng chung toàn bộ pipeline (phát hiện, tracking, tính tốc độ), **chỉ khác cách lấy timestamp cho t**:

| | Video file | Camera stream |
|---|---|---|
| Timestamp của frame | `CAP_PROP_POS_MSEC` (hoặc frame_index / fps) | Thời điểm nhận frame, đo bằng `time.monotonic()` trong luồng đọc riêng |
| Nếu xử lý chậm hơn tốc độ camera | Không sao, video chờ được | Phải **bỏ bớt frame** (chỉ xử lý frame mới nhất). Vì vậy **không được đếm frame** để tính t, mà phải dùng timestamp thật của từng frame |
| Đầu ra | Video output | Video output (ghi lại từ stream), có thể kèm cửa sổ xem trực tiếp |

Đây là lý do pipeline luôn lưu **timestamp của từng frame** thay vì chỉ đếm frame: công thức t giữ nguyên cho cả hai chế độ. Mỗi camera cần calibration riêng (4 điểm ROI), vì góc quay khác nhau.

## 3. Các bước thực hiện

### Bước 1: Môi trường và hiệu chỉnh (calibration)
- Tạo cấu trúc dự án, `requirements.txt` (ultralytics, onnxruntime, opencv-python, numpy, pandas).
- Kiểm tra load file ONNX, in `model.names`, chạy thử trên 1 frame.
- Đọc `roi` từ `config.yaml`, tính ma trận H.
- Script phụ `preview_roi.py`: vẽ ROI và lưới mét lên 1 frame để kiểm tra bằng mắt homography có khớp mặt đường không, đồng thời đo chiều dài nét sơn/khoảng trống (mục 2.1c). Script này cũng in tọa độ pixel khi click chuột, để dễ lấy số điền vào config.
- **Kết quả:** config cho video mẫu và ảnh xem trước ROI.

### Bước 2: Phát hiện, theo dõi và đổi tọa độ
- Đọc video, chạy `track` với các class car, bus, truck.
- Mỗi xe: lấy tâm cạnh dưới bbox, đổi sang mét bằng H, kiểm tra có nằm trong ROI không.
- Lưu lịch sử theo ID: (frame, timestamp, x_m, y_m).
- **Kết quả:** video có bbox, ID và vệt di chuyển của xe trong ROI.

### Bước 3: Tính tốc độ
- Phát hiện thời điểm cắt vạch vào và vạch ra (có nội suy), tính v theo phương pháp A.
- Tính v theo phương pháp B.
- Lọc kết quả không tin cậy: track quá ngắn, ID bị đổi giữa chừng, tốc độ phi lý (ví dụ > 200 km/h).
- **Kết quả:** tốc độ hiển thị trên xe sau khi qua vạch ra (dùng v_A, còn v_B dùng để kiểm tra khi phát triển, in ra log).

### Bước 4: Đầu ra và đánh giá
- Xuất video output: vẽ ROI, vạch vào/ra, bbox, ID và tốc độ (km/h) của từng xe. Chạy bằng `python main.py --config config.yaml`; đổi `source.type` để chuyển giữa video và stream.
- Đánh giá độ chính xác:
  - So sánh A và B trên cùng xe.
  - Nếu có video biết trước tốc độ (xe tự chạy với tốc độ cố định, hoặc dữ liệu mẫu có ground truth) thì tính sai số.
  - Thử nghiệm độ nhạy: sai lệch khi click 4 điểm lệch vài pixel, khi đổi fps.
- Viết README hướng dẫn chạy và mô tả phương pháp.

## 4. Hạn chế đã biết
- Homography giả định mặt đường **phẳng**; đường dốc sẽ làm sai số tăng.
- Camera phải **cố định**. Nếu camera rung thì cần ổn định hình ảnh (ngoài phạm vi ban đầu).
- Độ chính xác phụ thuộc vào việc đo đúng kích thước vạch kẻ đường. Nên đo thật hoặc lấy theo quy chuẩn của loại đường trong video.
- Xe bị che khuất có thể bị mất hoặc đổi ID. Xe tải/xe buýt cao dễ che khuất xe con ở làn bên cạnh.
- Với xe cao (bus, truck), mép dưới bbox có thể không trùng điểm chạm đất khi camera nhìn xiên, gây lệch nhỏ. Vì tốc độ được tính từ **độ chênh vị trí**, sai lệch cố định này phần lớn tự triệt tiêu.

## 5. Câu hỏi cần anh/chị xác nhận
1. ~~Model~~: đã xác nhận là model COCO gốc của Ultralytics export sang ONNX, nên **car = class 2**. Kích thước input sẽ đọc tự động từ metadata của file ONNX.
2. ~~Video~~: đã có (xem mục 1b). Đo cả car, bus, truck.
3. ~~Kích thước vạch~~: đã có quy chuẩn vạch 2.1 (L1:L2 = 1:3). Còn cần: **L1 của đoạn đường trong video là 1, 2 hay 3 m?** (đo thật hoặc theo loại đường) và bề rộng làn xấp xỉ.
4. ~~Chế độ chạy~~: hỗ trợ cả video file và camera stream, chuyển bằng config (mục 2.4).
5. ~~Đầu ra~~: chỉ cần video output; thông số vùng đo để trong config.
