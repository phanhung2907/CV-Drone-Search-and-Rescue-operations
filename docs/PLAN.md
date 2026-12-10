# PLAN — DJI Matrice 4E: Object Detection + A4 Number Tag OCR + Floor + Corridor

> **Phiên bản:** 2.0 (hợp nhất) · **Ngày:** 05/11/2026 · **Trạng thái:** Kế hoạch triển khai đã chốt (MVP → tối ưu)
>
> **Quyết định kiến trúc:** **Object-first YOLO26n (PyTorch CPU-only) → ByteTrack nhẹ → cắt ROI từ frame gốc → xác minh thẻ → OCR 1–99 theo sự kiện → đồng thuận nhiều frame → gán tầng/hướng đã khóa theo đoạn bay.**
>
> **Nguyên tắc bất biến:** *Object không có thẻ số hợp lệ không được xuất thành detection cuối cùng; object có thẻ nhưng chưa đọc rõ phải ở trạng thái chờ, không được đoán.*

---

## 0. Hướng dẫn sử dụng PLAN này

**Đây là một file duy nhất, thay thế cả hai tài liệu cũ.** Tài liệu mô tả phạm vi, thiết kế, module, setup bằng **uv**, các lệnh **PyTorch CPU-only**, giả mã/reference code, thứ tự code/test và điểm dừng nghiệm thu. Phần A4 trước đây được nhập vào **mục 12**; không cần mở file khác.

**Thứ tự thực hiện bắt buộc để tiết kiệm công sức:**

1. Chuẩn bị project `uv` và xác minh `torch.cuda.is_available() == False` (**mục 13**).
2. Tạo schema dữ liệu + mock adapters để replay frame/telemetry (**mục 14, bước 1–2**).
3. Kiểm chứng giấy A4 và OCR **trên object crop được cắt thủ công** trước khi train YOLO (**mục 12 + bước 3**).
4. Thu dữ liệu/label `object`, train YOLO26n CPU, benchmark (**bước 4**).
5. Kết hợp tracking → OCR event-based → state machine → dedup (**bước 5–6**).
6. Gắn mission `N/E/S/W`, tầng 1–5 theo telemetry, test end-to-end (**bước 7–8**).

**Các giả định chưa được xác minh:** góc yaw của hành lang, mốc độ cao tầng, format/độ phân giải stream, độ trễ video/OSD và layout in số trên A4. Các giá trị tương ứng được để trống hoặc cần kiểm định; tuyệt đối không tự điền tùy tiện để ghi event.

**Không làm cho MVP:** train OCR từ đầu, SLAM, depth, camera-3D bearing, SAHI toàn frame, CUDA/TensorRT, điều khiển drone tự động.

---

## 1. Bối cảnh, phần cứng và phạm vi

### 1.1. Thiết bị

| Thành phần | Thông tin hiện có | Ý nghĩa triển khai |
|---|---|---|
| Drone | **DJI Matrice 4E** | Đã có luồng video và telemetry tới laptop qua hạ tầng kết nối hiện tại. |
| Máy nhận | **Huawei MateBook D14/D15, i5-12450H (8C/12T)** | Tối ưu inference cho CPU. |
| RAM | **16 GB** | Hạn chế hàng đợi frame, crop và nhiều model chạy song song. |
| GPU | **Intel UHD Graphics tích hợp**, không có NVIDIA CUDA | Không thiết kế bắt buộc TensorRT/CUDA. Có thể benchmark Intel GPU sau. |
| HĐH | **Windows 11 x64** | Pipeline Python + PyTorch CPU + OpenCV; OpenVINO chỉ tùy chọn. |
| Môi trường | **Giếng trời/hành lang dạng chữ nhật, object nằm dọc 4 phía** | Hướng object được gán bằng **vùng hành lang trong mission**, không tính bearing cho từng pixel. |
| Tầng | **1–5** | Mỗi tầng có dải độ cao drone cố định, bổ sung cấu hình sau. |
| Số thẻ | **Giá trị 1–99**, cách in có thể gồm 2–3 ký tự như `07`, `099` | OCR nhận chuỗi rồi chuẩn hóa sang số nguyên. |

### 1.2. Dữ liệu telemetry đã xác nhận có thể nhận

Ví dụ quan sát được (mẫu dữ liệu, **không phải** config cố định):

```json
{
  "type": "telemetry",
  "source": "osd_0_5hz",
  "t_device": null,
  "t_server": 1793272924572,
  "lat": 13.804344595802427,
  "lon": 109.21985830819783,
  "alt_rel": 88.9,
  "yaw": -116.5,
  "gimbal_pitch": -69.4,
  "gimbal_yaw": -115.7,
  "gimbal_roll": 0,
  "zoom_factor": 0.5678233438485805,
  "rtk_fixed": false
}
```

**Chú ý về telemetry:**

- `osd_0_5hz` nghĩa là kênh OSD có tần suất danh nghĩa **0,5 Hz (~2 giây/mẫu)**. Phù hợp để **kiểm tra hướng và khóa đoạn quét**, không phù hợp để nội suy hướng từng frame khi drone xoay nhanh mà chưa có đồng bộ/nguồn nhanh hơn.
- `t_device = null`; dùng `t_server` như thời điểm server nhận thông điệp cho việc lưu log. **Không được giả định `t_server` đồng bộ chính xác với timestamp camera**. Nếu cần gắn telemetry tức thời, đo độ trễ video/telemetry trước.
- `gimbal_yaw` **có thể** là góc tuyệt đối hoặc tương đối sau khi qua adapter. Phải kiểm tra bằng thử nghiệm trên mặt đất; **không mặc định cộng `yaw + gimbal_yaw`**.
- `alt_rel` là cao độ tương đối theo mốc của hệ thống tích hợp. Cần kiểm tra mốc sau mỗi lần cất cánh. `zoom_factor` chưa được coi là zoom quang học/cỡ FOV thực.
- Không đổi giao thức kết nối đang hoạt động chỉ vì ví dụ DJI Cloud API dùng MQTT/video stream. Cố định interface và đóng gói adapter quanh kết nối hiện tại.

### 1.3. Đầu ra cần đạt

Mỗi object **được xác nhận** tạo một record:

```json
{
  "event_id": "flight_001__north_f3__track_18",
  "flight_id": "flight_001",
  "segment_id": "NORTH_F3_SWEEP_01",
  "track_id": 18,
  "number_raw": "027",
  "number": 27,
  "floor": 3,
  "corridor": "NORTH",
  "direction_label": "NORTH",
  "status": "CONFIRMED",
  "number_confidence": 0.94,
  "bbox_xyxy": [100, 200, 190, 310],
  "frame_timestamp_ms": 0,
  "telemetry_timestamp_ms": 0,
  "evidence_image": "evidence/flight_001_27.jpg"
}
```

`0` ở timestamp và các giá trị bbox/confidence trong ví dụ chỉ là **placeholder minh họa**. `direction_label` là **hướng/vị trí hành lang theo quy ước bài thi**, không phải phương vị vật lý chính xác từ drone tới tâm từng vật thể.

### 1.4. Không thuộc phạm vi MVP

- Không làm SLAM, GPS world-positioning từng object, 3D reconstruction, monocular depth, tọa độ thực chính xác của từng object.
- Không train model dự đoán hướng/tầng.
- Không chạy OCR toàn màn hình 30 FPS.
- Không yêu cầu GPU NVIDIA, ReID hoặc nhiều YOLO toàn-frame.
- Không tự điều khiển drone bằng AI; phi công/mission kiểm soát vị trí, hướng quan sát, an toàn bay.

---

## 2. Chiến lược khai thác môi trường: hướng theo hành lang, tầng theo độ cao

### 2.1. Định nghĩa hướng

Bốn nhãn dùng trong hệ thống:

- `NORTH` — object ở hành lang phía Bắc.
- `EAST` — object ở hành lang phía Đông.
- `SOUTH` — object ở hành lang phía Nam.
- `WEST` — object ở hành lang phía Tây.

**Không đồng nhất** với hướng đầu drone đang chĩa tới nếu drone bay nhìn từ phía ngoài, hay khi camera vô tình hướng vào góc có 2 hành lang. Phải xác định một lần **hành lang đang được quan sát** và khóa nhãn trong một `segment`.

**Quan trọng:** Sơ đồ hình chữ nhật có thể xoay lệch so với Bắc địa lý. Cần đo/đánh dấu bốn hành lang thực tế rồi gán `N/E/S/W` theo **quy ước chấm điểm**. Không mặc định 4 bức tường song song chính xác với 0°/90°/180°/270°.

### 2.2. State machine của mission

```mermaid
flowchart TD
    A[TRANSITION / PAUSED] --> B[Chọn tầng và hành lang]
    B --> C[Kiểm tra cao độ ổn định và yaw phù hợp]
    C -->|Đạt| D[SWEEP_ACTIVE: khóa floor + corridor]
    C -->|Chưa đạt| C
    D --> E[Detect / OCR / Confirm trong đoạn quét]
    E --> D
    D -->|Đổi tầng, đổi hành lang, telemetry bất thường| A
```

**Quy tắc hoạt động:**

1. Chọn `floor = 1..5` và `corridor = NORTH/EAST/SOUTH/WEST` (manual selection hoặc preset mission).
2. Bay đến cao độ của tầng, ổn định vị trí; hướng camera **về bề mặt hành lang đó**.
3. Kiểm tra góc yaw vào khoảng được phép và dữ liệu telemetry không quá cũ.
4. Chuyển sang `SWEEP_ACTIVE`, đóng băng `active_floor` và `active_corridor`.
5. Bay ngang trái/phải để quét hành lang, có thể điều chỉnh **gimbal pitch** lên/xuống nhằm thấy cả bề rộng hành lang; hạn chế xoay **gimbal yaw** lệch khỏi hành lang.
6. Chỉ ghi nhận detection mới khi `SWEEP_ACTIVE` và object thuộc vùng quan sát hành lang đang khóa.
7. Trước khi đổi tầng/hành lang, kết thúc segment, xử lý hàng chờ và tắt nhận detection. Khi bay giữa tầng/hành lang dùng `TRANSITION`.
8. Các góc giao nhau giữa 2 hành lang: **vùng cấm xác nhận** (`corner_exclusion_mask`) hoặc tạm dừng nhận object ở các frame mơ hồ.

> **Đề xuất triển khai:** Điều khiển khóa segment bằng **nút thủ công có xác nhận điều kiện**, còn yaw telemetry là **giám sát/khóa an toàn**. Không bắt buộc tự phân loại hành lang mỗi frame. Đơn giản và ít lỗi nhất trong môi trường bay đã biết.

### 2.3. Cấu hình góc hành lang

```yaml
# configs/corridors.yaml — ĐIỀN SAU KHI KHẢO SÁT
corridors:
  NORTH: {center_yaw_deg: null, tolerance_deg: 20}
  EAST:  {center_yaw_deg: null, tolerance_deg: 20}
  SOUTH: {center_yaw_deg: null, tolerance_deg: 20}
  WEST:  {center_yaw_deg: null, tolerance_deg: 20}

heading_source: gimbal_yaw    # chỉ giữ nếu kiểm định xác nhận đây là hướng camera tuyệt đối
fallback_heading_source: yaw  # chỉ khi gimbal đã khóa cùng hướng thân drone
require_operator_confirmation: true
stable_telemetry_samples: 2
max_telemetry_age_sec: 3.0
pause_on_heading_mismatch: true
corner_exclusion_enabled: true
```

Góc so sánh phải tính trên vòng 360° để `179°` và `-179°` được coi là gần nhau:

```python
def angular_error_deg(a, b):
    return abs((a - b + 180) % 360 - 180)
```

**Các ngưỡng 20°, 2 mẫu, 3 giây là khởi tạo để thử nghiệm;** phải chỉnh theo tốc độ bay, độ trễ telemetry và luật thi. Nếu heading source không xác minh được, cho phép khóa **thủ công + bằng chứng video**, nhưng không trình bày nhãn này như heading đo độc lập từ cảm biến.

### 2.4. Tầng cố định từ `alt_rel`

```yaml
# configs/floors.yaml — CHƯA CÓ MỐC THẬT, KHÔNG ĐIỀN TÙY TIỆN
altitude_source: alt_rel
altitude_offset_m: 0.0
hysteresis_m: 0.5
stable_samples: 2
pause_while_transition: true
floors:
  1: {min_m: null, max_m: null}
  2: {min_m: null, max_m: null}
  3: {min_m: null, max_m: null}
  4: {min_m: null, max_m: null}
  5: {min_m: null, max_m: null}
```

- Khi `alt_rel` nằm trong dải của tầng **và ổn định** → có thể khóa tầng cho đoạn quét.
- Khi chuyển độ cao, ngoài dải hoặc sát vùng biên → `TRANSITION` / `FLOOR_UNKNOWN`, không xác nhận detection mới.
- Theo quy ước đã chọn, **tầng của object = tầng segment đang quét**. Đây là giả định vận hành cần được xác nhận với ban tổ chức, **không phải** suy ra từ cao độ object trong ảnh khi camera nhìn nghiêng.
- Cần ghi chính xác cao độ từng tầng theo **cùng mốc `alt_rel` tại chuyến thi**.

---

## 3. Kiến trúc phần mềm cuối cùng

```mermaid
flowchart TD
    DRONE[DJI Matrice 4E] --> VIDEO[Video adapter / Decode]
    DRONE --> TEL[Telemetry adapter]
    VIDEO --> BUF[Latest-frame buffer size=1]
    TEL --> SEG[Mission Segment Manager]
    BUF --> DET[YOLO26n PyTorch CPU 3–5 FPS]
    DET --> TRACK[ByteTrack no ReID]
    TRACK --> CROP[ROI crop từ frame gốc + quality check]
    CROP --> TAG[Number-tag localization/validation]
    TAG --> OCR[OCR event-based 1-99]
    OCR --> AGG[Temporal voting + track validation]
    SEG --> GATE[Final validation gate]
    AGG --> GATE
    GATE -->|CONFIRMED| STORE[Event store SQLite / JSONL + evidence]
    GATE -->|PENDING| RETRY[Chọn crop tốt hơn / quét lại]
    STORE --> UI[Live dashboard]
```

### 3.1. Detector (Object-first)

- **Model:** YOLO26n, **1 class** `object` cho tất cả vật thể cùng loại, kể cả có/không có số.
- **Không** train YOLO chỉ với class `numbered_object` rồi tin rằng nó đã xác minh sự tồn tại của thẻ.
- **Engine MVP:** PyTorch CPU (`device="cpu"`, không CUDA). **Nếu và chỉ nếu benchmark cho thấy cần:** export OpenVINO CPU để tăng tốc ở giai đoạn tối ưu; không thay đổi pipeline. Khởi đầu input **640×640**, thử **512** nếu không đạt FPS, chỉ tăng lên 768 nếu thật sự tăng recall sau benchmark.
- **Tần suất thử:** **3–5 FPS AI**, trong khi video hiển thị có thể 25–30 FPS nếu decoder/UI chịu được.
- **Detection confidence:** ban đầu ~0.20–0.30 để lấy candidate; ngưỡng **không quyết định accept cuối**.
- Nếu object quá nhỏ khi resize, ưu tiên cải thiện nguồn camera/zoom/vị trí bay hoặc ROI/tile có chọn lọc; không bật SAHI toàn frame mặc định vì tốn CPU.

### 3.2. Tracking + crop

- **ByteTrack** cấu hình nhẹ, **không ReID**, chỉ cập nhật trên các frame AI xử lý.
- Chi phí tracking thường nhỏ so với YOLO/OCR; vấn đề quan trọng là **mất ID khi drone/camera quay nhanh**. Với mỗi segment quét ngang ổn định, tracking khả thi hơn.
- Cắt ROI bằng NumPy/OpenCV từ **frame gốc chưa resize**, không cắt từ ảnh 640×640 của model.
- Tăng padding crop khoảng 5–15% (kiểm tra không chồng số của object bên cạnh).
- Giữ 3–5 crop chất lượng tốt/track (sắc nét, thẻ đủ lớn, ít lóa); dùng ring buffer, không giữ tất cả ảnh.
- Nếu tracker mất ID: không lập tức tạo event mới; đối chiếu `segment_id`, số OCR, vị trí tương đối trong hành lang và thời gian. **Không** gộp mù các object chỉ vì cùng số.

### 3.3. Xác minh thẻ (cổng bắt buộc)

Mục tiêu: tách rõ **"object không có số"** và **"object có số nhưng OCR chưa đọc được"**.

**MVP ưu tiên cách rẻ nhất trước:**

1. Trong object crop, thử tìm thẻ theo màu/kích thước/tỷ lệ/contour nếu tem thực tế có mẫu cố định.
2. Nếu thẻ có thể đổi màu, vị trí, bị nghiêng hoặc ánh sáng mạnh, train **detector `number_tag` nhỏ** chạy **chỉ trên object ROI**, không chạy một YOLO thứ hai toàn frame.
3. Xác minh bbox thẻ thuộc đúng object (kiểm tra vị trí tương đối, không ghép thẻ của object kề cạnh).
4. Nếu không đủ chứng cứ: `PENDING`. Chỉ `REJECTED` khi bằng chứng đủ mạnh rằng không có thẻ hợp lệ; không reject chỉ do 1 lần OCR thất bại.

**Quyết định kỹ thuật:** module `tag_validator` là **bắt buộc về chức năng**, nhưng implementation là **OpenCV trước, ROI-model chỉ nếu kết quả đo cho thấy cần**.

### 3.4. OCR nhận số từ 1–99

- OCR chỉ chạy với **ROI thẻ** và chỉ khi một track mới/chưa xác nhận có crop đủ tốt.
- **Baseline:** `en_PP-OCRv5_mobile_rec` (recognition-only); không chạy toàn pipeline text detection+recognition nếu đã crop được thẻ.
- Nếu font/kiểu tem rất ổn định, sau khi có dữ liệu thật có thể thay bằng **CRNN-CTC** gọn, bộ ký tự `0–9`, để giảm chi phí CPU và tăng tính chuyên biệt.
- Giữ `number_raw` và `number` đã chuẩn hóa; chấp nhận chữ số ASCII sau khi loại khoảng trắng/ký tự không hợp lệ; **không tự sửa số thiếu nét dựa vào whitelist**.

```python
def normalize_number(raw: str):
    s = raw.strip()
    if not s.isascii() or not s.isdecimal() or len(s) > 3:
        return None
    n = int(s)
    return n if 1 <= n <= 99 else None

# "07" -> 7, "099" -> 99, "000"/"123"/"7A" -> None
```

- Nếu đề thi **bắt buộc** 2–3 ký tự in trên thẻ, thêm điều kiện `len(s) in (2,3)` sau khi kiểm tra mẫu tem thật. Mặc định **không loại** `"7"` cho đến khi luật định dạng được xác nhận.

### 3.5. Voting nhiều frame và validation gate

Trạng thái của từng track:

| Trạng thái | Ý nghĩa | Có xuất event hợp lệ không? |
|---|---|---|
| `CANDIDATE` | YOLO thấy object; chưa kiểm tra thẻ. | **Không** |
| `PENDING` | Có dấu hiệu thẻ/khả năng đọc nhưng chưa đủ bằng chứng. | **Không** |
| `CONFIRMED` | Thẻ đúng object, OCR số 1–99 đủ tin cậy, segment hợp lệ. | **Có** |
| `REJECTED` | Xác minh được không có thẻ hợp lệ / object bị nhầm. | **Không** |

**Quy tắc khởi tạo (phải tune trên validation):**

- Cần ít nhất 2–3 kết quả OCR nhất quán ở các frame **đủ khác biệt**, ưu tiên crop từ các thời điểm/góc quan sát khác nhau.
- Có thể dùng tổng confidence đã hiệu chỉnh và weighted vote, nhưng **không** đếm các frame gần hệt nhau như bằng chứng độc lập tuyệt đối.
- Số hợp lệ là điều kiện **cần nhưng chưa đủ**: phải xác nhận tồn tại thẻ, thẻ gắn đúng object, trạng thái mission hợp lệ.
- Khi OCR cho kết quả xung đột (ví dụ 17 vs 71) → `PENDING` và lưu evidence, không chọn đại.
- `CONFIRMED` chỉ phát **một event duy nhất cho một object vật lý trong phạm vi quan sát**. Lưu `emitted_event_id`/flag và chống phát lại khi đổi track ID.
- Chỉ ghi `floor/direction` khi `segment` đang khóa hợp lệ; nếu telemetry/mission bất thường → tạm dừng xác nhận, không tự điền bằng giá trị đoán.

> Nếu tiêu chí chấm **phạt nặng false positive**, tăng độ nghiêm của gate và yêu cầu xác nhận ảnh tốt; đánh đổi sẽ là recall giảm. Dùng tập validation để chọn ngưỡng, không giả định một ngưỡng cố định tối ưu mọi cuộc bay.

---

## 4. Tối ưu vận hành trên CPU yếu

### 4.1. Nguyên tắc scheduling

1. **Video decode/UI** độc lập với **AI worker**.
2. `latest_frame_queue` kích thước **1**: AI bận thì bỏ frame cũ, lấy frame mới; không tích lũy latency.
3. Detector chạy không quá nhịp đặt trước và **chỉ khi `SWEEP_ACTIVE`** (tùy chọn vẫn hiển thị preview khi pause).
4. Tracker chỉ xử lý kết quả detector; không cần neural tracking mỗi frame.
5. OCR là job theo sự kiện, **priority cho track chưa confirm với crop tốt**, giới hạn lượt gọi/giây.
6. Không OCR lặp vô hạn những track đã `CONFIRMED`/`REJECTED`.
7. Tách tài nguyên: số worker OCR nhỏ (khởi đầu 1), kiểm soát PyTorch/OMP threads để tránh tranh CPU.
8. Nếu backlog hoặc CPU quá cao: giảm tốc YOLO từ 5 xuống 3 FPS, giảm input từ 640 xuống 512 nếu recall cho phép, hoặc giới hạn OCR chứ không giữ frame cũ.

### 4.2. Config inference khởi tạo

```yaml
# configs/inference.yaml — baseline cần benchmark thực tế
video:
  display_enabled: true
  frame_buffer_size: 1
  drop_stale_frames: true

detector:
  model: models/object_yolo26n.pt
  runtime: pytorch
  device: cpu
  imgsz: 640
  target_fps: 4
  conf_candidate: 0.25
  max_detections: 40

tracker:
  type: bytetrack
  reid: false
  reset_at_segment_change: true

roi:
  crop_from_original_frame: true
  bbox_padding_ratio: 0.08
  best_crops_per_track: 4
  reject_blurry_crop: true

ocr:
  model: en_PP-OCRv5_mobile_rec
  recognition_only: true
  max_jobs_per_second: 2
  workers: 1
  min_valid_value: 1
  max_valid_value: 99

final_gate:
  require_number_tag: true
  require_active_segment: true
  require_consistent_ocr: true
  min_consistent_reads: 3
  reject_on_single_ocr_failure: false
  allow_unknown_when_uncertain: true
```

Tất cả nhịp FPS, tỷ lệ padding, ngưỡng confidence và số lượt OCR ở trên là **mốc thử nghiệm, không cam kết hiệu năng**. Nếu hiệu năng thấp, chạy benchmark A/B giữa 512 và 640 và chọn theo **end-to-end recall + precision**, không chỉ FPS detector.

### 4.3. Pseudocode tổ chức luồng

```python
# Video thread:
while running:
    frame = video_adapter.read()
    latest_frame.replace(frame)  # queue size = 1; không giữ backlog

# Telemetry thread:
while running:
    msg = telemetry_adapter.read()
    telemetry_store.append(msg)
    segment_manager.update_guardrails(msg)

# AI thread:
while running:
    if not segment_manager.is_sweep_active():
        continue
    if not detector_rate_limiter.ready():
        continue
    frame = latest_frame.newest_unprocessed()
    if frame is None:
        continue
    detections = detector(frame)  # PyTorch CPU-only
    tracks = bytetrack.update(detections)
    for track in tracks:
        if track.state in ("CONFIRMED", "REJECTED"):
            continue
        crop = crop_original_frame(frame, track.bbox)
        if crop_quality_is_good(crop):
            ocr_queue.offer_best(track.id, frame, crop)

# OCR thread:
while running:
    job = ocr_queue.get_priority_job()
    tag = tag_validator.localize(job.crop)
    if tag is None:
        track_store.add_unverified_observation(job.track_id)
        continue
    result = ocr_recognizer(tag)
    track_store.add_evidence(job.track_id, result, job)
    if validation_gate.confirmed(job.track_id, segment_manager):
        event_store.emit_once(job.track_id)
```

Pseudocode thể hiện kiến trúc, **không phải đoạn code có thể chạy ngay**. `continue` trong vòng lặp thực tế cần có blocking/wait phù hợp để tránh busy-spin chiếm CPU 100%.

### 4.4. Kiểm chứng hiệu năng

Đo ít nhất các chỉ số, riêng cho từng camera mode và video resolution:

- Thời gian detect mỗi frame: trung vị / p95 (ms).
- Detector FPS thực đạt; tỷ lệ frame bỏ.
- OCR latency theo crop và số lần gọi/giây.
- End-to-end delay từ frame nhận đến event `CONFIRMED`.
- CPU%, RAM peak, nhiệt độ/throttling sau **15–20 phút chạy liên tục**.
- Video decode FPS và UI FPS, độ trễ hiển thị.
- Số ID switches và duplicate events khi drone trượt ngang/đổi góc.

**Mục tiêu khởi đầu để thử, không phải kết quả đo:** detector khoảng 3–5 FPS trong đoạn quét và hệ thống không tích lũy backlog AI. Nếu chưa đạt, ưu tiên ổn định/đúng trước khi cố tăng FPS.

---

## 5. Dataset: gán nhãn đúng trọng tâm, tránh false detection

### 5.1. Schema annotation

**Object detection** (`class: object`):
- Tất cả object cùng kiểu, có số **và** không số đều có bbox.
- Không biến object không số thành background hoàn toàn nếu detector cần phát hiện object để xác minh thẻ.

**Number-tag detection** (`class: number_tag`):
- Vùng thực sự là thẻ số gắn trên object (bbox/4 góc tùy hình học).
- Thẻ trắng, bảng số không thuộc object và chi tiết gây nhiễu là **hard negatives**.

**OCR recognition**:
- `raw_label`: chuỗi đúng trên thẻ, ví dụ `"07"`, `"099"`.
- `normalized_value`: 7, 99.
- Flag `readable`, `occluded`, `glare`, `motion_blur`, `view_angle` để phân tích lỗi.

**Session metadata**:
- `flight_id`, `frame_id`, timestamp, `segment_id`, tầng/hành lang ground truth, camera/lens/zoom, bounding box, nguồn video.

### 5.2. Phân bố dữ liệu cần ưu tiên

| Nhóm | Mục tiêu gợi ý ban đầu | Vì sao |
|---|---:|---|
| Video frames chứa object có thẻ | 1.000–2.000 ảnh | Học đa dạng góc và khoảng cách. |
| Video frames chứa object không thẻ | 500–1.000 ảnh | Đo và giảm false acceptance. |
| Thẻ crop cho OCR | 2.000–5.000 ảnh crop | Tăng exact-match 1–99. |
| Hard negatives đặc biệt | 300–800 mẫu | Thẻ trắng, tem phản sáng, vật giống thẻ, số của object bên cạnh. |

Đây chỉ là mục tiêu lấy mẫu đầu tiên; số lượng thật phụ thuộc số object khác nhau và chất lượng ảnh. **Ưu tiên sự đa dạng giữa chuyến bay/object/góc quan sát hơn hàng nghìn frame liên tiếp gần giống hệt nhau.**

### 5.3. Ma trận test bắt buộc

| Chiều thử nghiệm | Nhóm tình huống |
|---|---|
| Tầng | 1, 2, 3, 4, 5 |
| Hành lang | NORTH, EAST, SOUTH, WEST |
| Camera pitch | Nhìn xuống, nhìn chéo, thay đổi nhẹ lên/xuống |
| Góc và khoảng cách | Gần/xa; trái/phải; object sát mép ảnh |
| Ánh sáng | Nắng, bóng cây, phản sáng/lóa |
| Che khuất | Một phần thẻ bị cản, object bị che một phần |
| Negatives | Object không số, thẻ trống, ký tự không hợp lệ, số của object kế bên |
| Tracking | Bay ngang, đổi vận tốc, quay camera, mất/reacquire ID |
| Telemetry | Chậm 0,5 Hz, mất gói, yaw không hợp lệ, chuyển tầng/hành lang |

### 5.4. Chia tập dữ liệu

- Chia **theo chuyến bay/khu vực/object vật lý**, không chia random từng frame.
- Bảo đảm những frame gần nhau của một object không bị chia sang cả train và test.
- Tạo **holdout flight** khác ngày/góc/ánh sáng để đánh giá end-to-end.
- Theo dõi riêng **object không số**; đây là bộ test quyết định vì detection nhầm có thể không có điểm hoặc bị phạt theo luật.
- Nếu dùng synthetic data, chỉ để bổ sung; bắt buộc test trên ảnh Matrice 4E thực để phát hiện domain gap.

### 5.5. Cấu trúc dataset

```text
dataset/
├── object_detection/
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   └── data.yaml
├── number_tag/
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
├── ocr/
│   ├── crops/
│   └── labels.csv
├── sessions/
│   ├── flight_001/video.mp4
│   ├── flight_001/telemetry.jsonl
│   └── flight_001/manifest.json
└── splits/
    ├── train_flights.txt
    ├── val_flights.txt
    └── test_flights.txt
```

---

## 6. Hình học ảnh: chỉ dùng khi cần, không over-engineer hướng

**Không triển khai phép biến đổi `pixel → 3D → world` cho hướng trong MVP.**

- Camera nhìn xuống/nhìn chéo **không ảnh hưởng nhãn hành lang** nếu đang trong segment được khóa và không nhìn sang hành lang khác.
- `gimbal_pitch` được dùng **phục vụ thao tác quét và giám sát**; không phải để suy ra hướng vật thể.
- Trong vùng góc giữa hai hành lang, cấm xác nhận hoặc chuyển sang đoạn quét khác.
- Nếu object nằm ở vị trí bất thường (giữa giếng trời, mép bậc thang, hành lang vuông góc), không ép gán hướng; giữ `PENDING`/`UNKNOWN`.
- Có thể bổ sung ROI mask cố định hoặc vùng hình ảnh được điều chỉnh theo camera mode để loại những vùng dễ thấy nhầm hành lang bên cạnh.

**Phương án dự phòng tối giản:** nếu không chắc telemetry `gimbal_yaw` là absolute, dùng `corridor` chọn thủ công và có checklist xác nhận video. Khi đã hiệu chuẩn mới bật `yaw_guard`. Không cần SLAM/VO.

---

## 7. Cấu trúc source code

**Sử dụng cây `uv` chính thức tại mục 14.1 bên dưới.** Không duy trì `requirements.txt` hoặc cây code khác với `PLAN.md`, `pyproject.toml`, `uv.lock`.

---

## 8. Lộ trình triển khai có thể bắt tay vào làm

### Phase 0 — Xác minh input, luật thi và tính đọc được của thẻ (**làm trước training**)

**Việc làm**

- [ ] Record 3–5 video ngắn (nhiều khoảng cách/góc) kèm telemetry JSONL từ Matrice 4E.
- [ ] Ghi lại protocol thực tế đang nhận video và telemetry (ví dụ adapter MQTT/RTSP/RTMP/WebSocket nếu có); **không đoán** giao thức.
- [ ] Xác định camera/lens/zoom/độ phân giải video đang phát; đo độ lớn thẻ theo pixel trên ảnh gốc.
- [ ] Thử đọc thủ công số 1–99 từ crop tốt và xấu để xác định khoảng cách hoạt động có thể đạt.
- [ ] Xác nhận chính xác ý nghĩa “hướng” với luật thi: **phía hành lang** chứ không phải bearing liên tục.
- [ ] Xác minh `gimbal_yaw` absolute hay relative bằng quay drone/gimbal trên mặt đất và đối chiếu compass/ảnh.
- [ ] Đo độ trễ/cập nhật telemetry, cảnh báo khi timestamp cũ.
- [ ] Đo mốc `alt_rel` khi takeoff/hover để chuẩn bị đặt ngưỡng tầng.

**Deliverable:** `sessions/flight_001/*`, báo cáo kích thước thẻ theo pixel và bảng 4 hướng hành lang. **Chưa yêu cầu FPS AI.**

### Phase 1 — Detector + profiling CPU

- [ ] Label object có số và không số (cùng class `object`).
- [ ] Train YOLO26n ở máy có GPU (nếu có) hoặc môi trường training phù hợp; lưu `best.pt`.
- [ ] Benchmark PyTorch CPU ở `imgsz=640` và `512` trên chính i5-12450H; chỉ thử export OpenVINO nếu cần tăng tốc.
- [ ] Tách video receive / detector, sử dụng latest-frame queue size 1.
- [ ] Đo recall object và FPS thực ở điều kiện ánh sáng/góc khác nhau.

**Deliverable:** detector CPU hoạt động ổn, không giữ backlog frame, bảng FPS/p95 + recall.

### Phase 2 — Thẻ số + OCR + rejection gate (**ưu tiên chất lượng cao nhất**)

- [ ] Xây OpenCV tag validator; tạo hard negatives.
- [ ] Benchmark recognition-only PaddleOCR trên crop thẻ, không chạy full OCR trên frame.
- [ ] Chạy thử trên object không thẻ để đo false accept.
- [ ] Nếu OpenCV tìm thẻ không đủ ổn định, train ROI tag detector nhỏ.
- [ ] Tích hợp ByteTrack và best-crop buffer.
- [ ] Tích hợp vote nhiều frame + `CANDIDATE/PENDING/CONFIRMED/REJECTED`.
- [ ] Lưu evidence và chống phát trùng `event_id`.

**Deliverable:** trên video offline, chỉ xuất object xác minh có số 1–99.

### Phase 3 — Tầng/hướng theo mission (không AI)

- [ ] Khảo sát điền `floors.yaml` cho cả 5 tầng theo mốc `alt_rel` cùng chuyến bay.
- [ ] Khảo sát điền `corridors.yaml` theo bốn hướng và quy ước tổ chức.
- [ ] Làm UI nút `Choose Floor`, `Choose Corridor`, `Lock Segment`, `Pause/Transition`.
- [ ] Gắn `active_floor/active_corridor` vào track/event.
- [ ] Chặn xác nhận khi chuyển tầng, yaw ngoài tolerance, telemetry stale, quan sát góc giao nhau.
- [ ] Kiểm tra ít nhất một đoạn quét mỗi hướng/tầng (có thể ưu tiên cặp tầng/hướng dễ test trước).

**Deliverable:** event có đúng số/tầng/hành lang mà không cần direction model.

### Phase 4 — End-to-end field test + tối ưu CPU

- [ ] Bay quét ngang ở từng hành lang, pitch nghiêng lên/xuống trong phạm vi an toàn.
- [ ] Log mọi miss, false accept, đọc sai số, duplicate, nhãn tầng/hướng sai.
- [ ] Tune `OCR threshold`, `consensus`, `detector_fps`, `imgsz`, `tag threshold` trên validation.
- [ ] Nếu CPU nghẽn: giảm OCR frequency / crop candidates → detector FPS → resolution (theo kiểm chứng recall).
- [ ] Thử telemetry mất gói/stale và thay segment giữa lúc có pending track.
- [ ] Benchmark độ ổn định liên tục 15–20 phút.

**Deliverable:** báo cáo holdout E2E, config cuối cùng được cố định, checklist vận hành.

---

## 9. Metrics và tiêu chí nghiệm thu

### 9.1. Metrics bắt buộc

| Metric | Định nghĩa | Lý do |
|---|---|---|
| **False Acceptance on No-Tag** | Số object **không có số** bị xuất `CONFIRMED` / tổng object không có số | Trọng tâm luật chấm. |
| **Valid Object Recall** | Số object có số được nhận ra / tổng object có số | Tránh gate quá chặt làm mất hết điểm. |
| **Number Exact Match** | Đọc đúng nguyên số, có chuẩn hóa zero-padding theo luật | OCR. |
| **Floor Accuracy** | Gán đúng tầng 1–5 trên event confirmed | Độ ổn định alt/segment. |
| **Corridor Accuracy** | Gán đúng N/E/S/W theo vị trí hành lang ground truth | Hướng. |
| **End-to-End Exact Match** | Event đúng object + số + tầng + hành lang, không trùng | Chỉ số quyết định. |
| **Duplicates / 100 objects** | Event trùng cho cùng object vật lý | Tracking/merge. |
| **Unknown/Pending rate** | Object có số chưa thể chốt | Đo đánh đổi giữa an toàn và recall. |
| **p95 end-to-end latency, CPU, RAM** | Hiệu năng khi chạy thực | Kiểm soát lag. |

### 9.2. Tiêu chí đề xuất để nghiệm thu nội bộ

Chưa có bảng điểm chính thức, nên **không công bố ngưỡng phần trăm như cam kết**. Nghiệm thu theo hai vòng:

1. **Vòng chức năng (pass/fail):** object không thẻ không được xuất chỉ do detector thấy object; không xuất event khi `TRANSITION`; không tự đoán số; không phát trùng liên tiếp; logs có bằng chứng và segment.
2. **Vòng chất lượng (đo số liệu thực):** báo cáo false acceptance, recall, exact-match và E2E trên holdout; chọn threshold theo **điểm số thực tế của BTC** nếu có công thức chấm. Nếu không có, ưu tiên precision cao trên negative object đồng thời theo dõi recall.

### 9.3. Các trường hợp lỗi phải có quy tắc rõ

| Lỗi | Xử lý |
|---|---|
| Không có số | `REJECTED` nếu bằng chứng đủ; không phát event. |
| Có thẻ nhưng mờ | `PENDING`; chờ ảnh tốt/góc khác, không đoán. |
| OCR ra ngoài 1–99 | `PENDING`/invalid, không xuất event. |
| OCR 2 số xung đột | `PENDING`; giữ evidence. |
| Object sát góc 2 hành lang | Pause/ROI exclusion/`UNKNOWN`; không ép N/E/S/W. |
| Drone đang đổi tầng | `TRANSITION`, khóa xuất event. |
| Telemetry cũ/mất | Cảnh báo và khóa confirm mới; có thể tiếp tục preview. |
| ByteTrack mất ID | Track mới, đối chiếu evidence để tránh event trùng; không merge chỉ vì trùng số. |
| Nắng/lóa nặng | Thử camera/zoom/góc nhìn khác; không dựa hoàn toàn vào super-resolution. |
| CPU quá tải | Drop stale frames, giảm OCR jobs/FPS; không chặn video receiver. |

---

## 10. Checklist trước lúc bay thi

**Trước khi chạy:**

- [ ] Đúng máy, đúng môi trường `uv`/PyTorch CPU-only, model load thành công.
- [ ] Nhận video và telemetry liên tục; timestamp và tính mới của telemetry hiển thị rõ.
- [ ] Đã hiệu chuẩn nghĩa của `gimbal_yaw`, so sánh yaw với thực địa.
- [ ] Đã cấu hình 5 dải tầng cho mốc `alt_rel` của chuyến bay.
- [ ] Đã cấu hình 4 hành lang, bao gồm vùng góc tránh nhầm.
- [ ] OCR đã kiểm tra thử vài thẻ thật ở khoảng cách bay định dùng.
- [ ] Chế độ camera/lens/zoom rõ ràng; không tự ý thay đổi làm thẻ quá nhỏ.
- [ ] Đã chọn folder lưu evidence và có đủ dung lượng.
- [ ] Nút Pause/Transition/Resume hoạt động.

**Khi quét:**

- [ ] Chọn đúng `floor` + `corridor`.
- [ ] Hướng camera nhìn vào hành lang đã chọn; không nhìn sang hành lang bên cạnh.
- [ ] Tầng/yaw ổn định và telemetry không stale trước khi `Lock Segment`.
- [ ] Bay ngang trái/phải, pitch lên/xuống vừa đủ để phủ chiều rộng hành lang.
- [ ] Nếu object pending, ưu tiên quan sát lại ở khoảng cách/góc tốt **trong giới hạn an toàn bay**.
- [ ] `Transition` trước khi đổi tầng/hành lang; không xác nhận event ở vị trí góc.

**Sau khi quét:**

- [ ] Xuất JSON/CSV/SQLite và ảnh evidence.
- [ ] Kiểm tra số event confirmed/duplicate/pending.
- [ ] Đối chiếu danh sách với video replay trước khi tổng kết.

**An toàn vận hành:** hệ thống chỉ hỗ trợ quan sát/chấm điểm; không đưa lệnh điều khiển bay tự động từ module AI nếu chưa đánh giá an toàn. Tuân thủ quy định địa điểm, giới hạn bay, tránh người/vật cản.

---

## 11. Các quyết định đã chốt và điều kiện chỉ nâng cấp khi cần

| Vấn đề | Chốt hiện tại | Chỉ nâng cấp khi... |
|---|---|---|
| Object detector | **YOLO26n, PyTorch CPU-only, 640→512 khi quá tải** | Recall không đạt dù đã tối ưu khoảng cách/nguồn ảnh. |
| Object tracking | **ByteTrack không ReID** | ID swap gây trùng thực sự trên video bay. Khi đó xem xét camera motion compensation. |
| Cắt frame | **NumPy crop từ ảnh gốc, chọn crop tốt** | Không cần thay. |
| Tag detector | **OpenCV trước, detector ROI nhỏ nếu cần** | Template/color của thẻ quá đa dạng hoặc OpenCV bỏ sót. |
| OCR | **Mobile recognition-only, 1–99, event-based** | Benchmark cho thấy cần CRNN-CTC chuyên biệt. |
| Tầng | **Dải altitude cố định theo segment** | Luật thi yêu cầu tầng object độc lập với tầng bay. |
| Hướng | **N/E/S/W mission-based corridor lock + yaw guard** | Object nằm ngoài hành lang hoặc BTC yêu cầu bearing thật. |
| Telemetry | **Giữ kết nối hiện có, giám sát age** | Cần thông số nhanh hơn/camera timestamps để giảm lỗi. |
| GPU | **Không phụ thuộc** | Intel GPU được benchmark nhanh hơn và driver ổn định. |
| Lưu trữ | **Event store + ảnh bằng chứng** | Có yêu cầu tích hợp hệ thống chấm/API cụ thể. |

### Quyết định tổng kết

**Đầu tư thời gian vào 3 thứ trước:**

1. **Độ đọc được của thẻ trên video drone thực** (camera/zoom/độ lớn pixel/góc chiếu).
2. **Tỷ lệ false acceptance cực thấp trên object không có số** (tag verification + OCR + validation gate).
3. **Độ ổn định pipeline CPU** (PyTorch CPU, latest-frame buffer, OCR theo sự kiện, không xử lý lại object đã xác nhận).

**Không đầu tư sớm:** direction model, SLAM, 3D geometry, YOLO thứ hai toàn frame, DeepSORT/ReID, chạy AI 30 FPS.

---

---

## 12. Triển khai chi tiết: phát hiện giấy A4 trắng mang số trên object crop

**Giả định MVP:** thẻ là **một tờ giấy A4 trắng, có in số đen 1–99 (có thể viết `07`, `099`)**, dán lên object (ví dụ chiếc cặp có chữ `BACK TO SCHOOL`). Đây chỉ là giả định để viết bước đầu; giấy có thể bị gập, bóng, nghiêng, hoặc không hoàn toàn nằm trên một mặt phẳng. Không nhận bất kỳ chữ/số in sẵn trên cặp là tem hợp lệ.

### 12.0. Quy tắc không được bỏ

- `object bbox` **không** đồng nghĩa `tag bbox`. OCR toàn object là sai phạm vi.
- Nhận dạng số **chỉ chạy trên ảnh dòng số từ bên trong vùng giấy ứng viên** (A4 candidate); recognizer không có nhiệm vụ tìm vị trí chữ trên toàn frame.
- Tấm A4 **không thể được nhận dạng đáng tin cậy chỉ bằng màu trắng**: bề mặt cặp, tường, logo và phản sáng có thể giống giấy. Ghi bằng chứng `tag_candidate` và ưu tiên false-positive thấp.
- Phải kiểm tra giấy **thuộc đúng object** (tỷ lệ nằm trong bbox hoặc polygon, khoảng cách mép, tránh overlapping object). Crop padding không được ghép nhầm giấy ở object kế bên.
- Nếu không nhìn thấy cạnh giấy vì bị che, để `PENDING` chứ không tự coi `REJECTED`.
- Quy đổi tọa độ từ crop object về frame gốc bằng `(x_offset, y_offset)`; sau `warpPerspective`, giữ cả polygon gốc để hiển thị bằng chứng.
- `A4 210×297 mm` là kích thước vật lý, **không áp đặt tỷ lệ pixel 1:1.414** khi nhìn nghiêng hoặc giấy cong; kiểm tra tỷ lệ như soft feature.

**Chuỗi xử lý chi tiết:**

```text
Frame đầy đủ (giữ bản gốc) → YOLO26n detect object → ByteTrack.track_id
  → bbox + padding, crop object trên frame gốc
  → HSV gần trắng & nhánh CLAHE+Canny (nếu cần)
  → contour → polygon 4 góc → lọc và chấm điểm 1–3 ứng viên
  → xác minh thuộc object → warpPerspective → portrait/landscape
  → lấy vùng in số (layout config hoặc ink bounding box)
  → PaddleOCR TextRecognition(en_PP-OCRv5_mobile_rec) chạy CPU
  → fullmatch digit + 1..99 → track-level multi-frame voting
  → CONFIRMED hoặc PENDING; nếu giấy chắc chắn không hợp lệ → REJECTED
```

**Code OpenCV/PaddleOCR bên dưới là baseline thử trên dữ liệu thật, chưa được nghiệm thu chạy trên video Matrice 4E.**

### 12.1. Phát hiện giấy A4 bằng OpenCV: thực hiện thế nào?

#### 12.1.1. Lý do có thể dùng OpenCV

Một giấy A4 trắng mang số lớn thường có: nền sáng/ít bão hòa; biên tương đối thẳng; hình chữ nhật (có thể biến dạng thành tứ giác do phối cảnh); mảng ký tự tối nổi bật. Những đặc điểm này tạo ra **quy tắc hình học và màu sắc đơn giản**, không cần train CNN ngay.

**Tuy nhiên:** khổ A4 thật **không có nghĩa** trong ảnh luôn có tỷ lệ 210:297. Khi camera nghiêng, phối cảnh, giấy bị cong theo mặt cặp hoặc mép bị che thì hình trên ảnh có thể rất khác. Do đó aspect ratio chỉ là ưu tiên mềm, không phải luật loại cứng.

#### 12.1.2. Các bước cụ thể

1. **ROI:** bbox object từ YOLO, crop trên video frame đầy đủ độ phân giải. Lưu tọa độ offset để quy đổi bbox thẻ trở lại frame.
2. **Tiền xử lý:** chuyển HSV; thử mask vùng giấy sáng (`S` thấp, `V` cao); kết hợp morphology để đóng đứt gãy. Với giấy ở bóng râm thử nhánh grayscale → CLAHE → Canny.
3. **Contouring:** `cv2.findContours` → lọc diện tích/độ rộng tối thiểu → `cv2.approxPolyDP` → ưu tiên tứ giác lồi có cạnh tương đối thẳng. Giới hạn số candidate trước khi OCR.
4. **Kiểm tra mối quan hệ với object:** tâm phần lớn giấy phải nằm trong bbox object, không nhận mảng trắng ngoài object. Nếu hai object giao nhau, để `PENDING` thay vì gán ngẫu nhiên.
5. **Chấm điểm candidate:** kết hợp độ sáng, mật độ pixel trắng, hình học tứ giác, biên, độ sắc nét và vị trí trên object. Không dựa vào độ trắng đơn lẻ.
6. **Perspective correction:** sắp xếp 4 đỉnh, dùng `cv2.getPerspectiveTransform` + `cv2.warpPerspective`; thử portrait/landscape hoặc xoay 90° khi cần.
7. **Tìm dòng số:** nếu bố cục giấy cố định, chỉ crop vùng số được định nghĩa trong config (ví dụ vùng trung tâm, chừa lề). Nếu vùng số biến thiên, phát hiện nhóm nét tối trên giấy sau nhị phân hóa; tuyệt đối không lấy các chữ ngoài giấy.
8. **OCR:** chạy trên vùng số; chuẩn hóa chuỗi; kết hợp bằng chứng nhiều frame.

#### 12.1.3. Ngưỡng khởi tạo để thử nghiệm (KHÔNG phải thông số tối ưu sẵn)

| Kiểm tra | Giá trị khởi tạo | Lưu ý |
|---|---|---|
| HSV giấy gần trắng | `S < 70`, `V > 160` (OpenCV H:0–179, S/V:0–255) | Chỉnh theo sáng/bóng, không dùng duy nhất |
| Diện tích candidate | `> 0.5%` diện tích object ROI | Có thể thấp hơn khi giấy rất nhỏ |
| Số đỉnh contour | 4, convex | Giấy nhăn/bị che có thể không đủ 4 đỉnh |
| Kích thước candidate | Cạnh ngắn khoảng `>= 25–40 px` | Chỉ để thử tìm giấy; chưa bảo đảm OCR |
| OCR score | Bắt đầu khảo sát từ `0.80–0.90` | Confidence cần hiệu chuẩn theo dữ liệu thật |
| Voting | Thử `>= 3` lần đọc đồng thuận từ các frame đủ khác nhau | Không cho 3 crop của cùng một frame được tính thành 3 lần |
| OCR budget | 1–3 lượt/s tổng, giới hạn theo CPU | Ưu tiên track mới/chưa xác nhận |

Nếu ảnh giấy chỉ 15–30 px chiều ngang, **không nên kỳ vọng OCR giải được số**: cần tiếp cận gần hơn, chọn camera có tiêu cự dài hơn hoặc dùng video gốc rõ hơn. Resize ảnh lên bằng OpenCV không tạo ra những chi tiết chưa từng được cảm biến ghi nhận.

---

### 12.2. Code tham khảo: OpenCV phát hiện tứ giác giấy A4

Mẫu dưới đây là **baseline phát hiện candidate**, không phải detector A4 đáng tin cậy trên mọi ảnh. Cần benchmark trên video thật, thêm nhánh Canny/CLAHE và sửa ngưỡng. Đầu vào `object_crop_bgr` là object ROI đã lấy từ **frame gốc**.

```python
import cv2
import numpy as np


def order_corners(pts):
    """Đưa 4 góc về thứ tự tl, tr, br, bl bằng phép xếp theo x/y."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    # Dùng tổng và hiệu; phù hợp quadrilateral không quá suy biến.
    s = p.sum(axis=1)
    diff = p[:, 1] - p[:, 0]
    return np.array([
        p[np.argmin(s)],       # top-left
        p[np.argmin(diff)],    # top-right
        p[np.argmax(s)],       # bottom-right
        p[np.argmax(diff)],    # bottom-left
    ], dtype=np.float32)


def rectify_quad(img_bgr, quad, output_size=(420, 594)):
    """Làm phẳng giấy theo giả định A4 dọc; output_size=(width, height)."""
    w, h = output_size
    src = order_corners(quad)
    dst = np.array([
        [0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]
    ], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_bgr, matrix, (w, h))


def find_a4_candidates(object_crop_bgr, max_candidates=3):
    h, w = object_crop_bgr.shape[:2]
    if h < 25 or w < 25:
        return []

    hsv = cv2.cvtColor(object_crop_bgr, cv2.COLOR_BGR2HSV)
    # Chỉ là một nhánh ứng viên: giấy bóng râm có thể không qua ngưỡng này.
    white_mask = cv2.inRange(hsv, (0, 0, 160), (179, 70, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []
    area_roi = float(h * w)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.005 * area_roi:
            continue

        perimeter = cv2.arcLength(contour, True)
        quad = cv2.approxPolyDP(contour, 0.035 * perimeter, True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue

        x, y, cw, ch = cv2.boundingRect(quad)
        if min(cw, ch) < 25:
            continue

        # Bounding box nằm trong ROI object là điều kiện cần, chưa đủ.
        # Lọc thêm tương quan đường biên/hình chữ nhật ở bản production.
        mask_quad = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask_quad, quad.reshape(4, 2), 255)
        white_fraction = cv2.mean(white_mask, mask=mask_quad)[0] / 255.0
        rectangularity = area / max(float(cw * ch), 1.0)
        score = 0.65 * white_fraction + 0.35 * rectangularity
        candidates.append({
            "quad_roi": quad.reshape(4, 2).astype(np.float32),
            "bbox_roi": (x, y, cw, ch),
            "score": float(score),
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:max_candidates]


def extract_candidate_paper(object_crop_bgr):
    candidates = find_a4_candidates(object_crop_bgr)
    if not candidates:
        return None
    paper = rectify_quad(object_crop_bgr, candidates[0]["quad_roi"])
    return paper
```

**Không được tự coi `score` trong code là xác suất.** Trong thực tế cần chọn nhiều candidate khi điểm gần nhau, đồng thời kiểm tra các lỗi như 4 góc lặp khi contour bị méo, giấy ngang, hình chữ nhật bị che một cạnh hoặc nền trắng giống giấy.

### Một lỗi dễ gặp khi OCR

`TextRecognition` là **bộ nhận diện chuỗi trên ảnh dòng chữ**, không phải bộ tìm chữ ở một ảnh lớn. Vì vậy **không nhất thiết đưa toàn bộ ảnh A4 đã warp trực tiếp vào recognizer**. Nếu giấy in một dòng số lớn ở giữa, lấy riêng khu vực chứa số (qua bố cục cố định hoặc ảnh threshold của giấy), chuẩn hóa chiều/ngang rồi mới OCR.

Ví dụ nếu chắc chắn số được in gần trung tâm tờ A4, có thể thử crop khoảng `x: 10–90%, y: 25–75%`, sau đó tự động cắt thêm theo bounding box các pixel mực đen. Đây là một **giả định layout phải xác thực bằng mẫu giấy thật**.

---

### 12.3. Code tham khảo: OCR pretrained + xác minh số 1–99

Tài liệu PaddleOCR 3.x hỗ trợ `TextRecognition(model_name=...)`, `model.predict(input=<numpy.ndarray>)` và đọc `result.json["res"]["rec_text"]`, `rec_score`. Mẫu này chỉ chạy trên **crop dòng số nằm trong giấy A4**, không phải toàn object.

Cài đặt môi trường CPU theo hướng dẫn PaddleOCR/PaddlePaddle cho Python/Windows tương thích; tránh pin phiên bản một cách tùy tiện nếu Python quá mới.

```python
import re
from paddleocr import TextRecognition

recognizer = TextRecognition(
    model_name="en_PP-OCRv5_mobile_rec",
    device="cpu",
)


def parse_valid_number(text):
    text = text.strip()
    if not re.fullmatch(r"\d{1,3}", text):
        return None
    value = int(text)
    return value if 1 <= value <= 99 else None


def read_number_line(number_line_bgr):
    outputs = recognizer.predict(input=number_line_bgr, batch_size=1)
    if not outputs:
        return {"number": None, "text": "", "ocr_score": 0.0}

    data = outputs[0].json["res"]
    text = data.get("rec_text", "")
    score = float(data.get("rec_score", 0.0))
    return {
        "number": parse_valid_number(text),
        "text": text,
        "ocr_score": score,
    }
```

**Quy tắc kiểm tra:**

| Đầu ra OCR | Chuẩn hóa | Kết luận |
|---|---:|---|
| `27` | 27 | Hợp lệ nếu giấy A4 đã xác nhận |
| `007` | 7 | Hợp lệ nếu cho phép thêm số 0 đầu |
| `099` | 99 | Hợp lệ |
| `0`, `000`, `123` | — | Không hợp lệ |
| `BACK TO SCHOOL`, `B7`, `2O` | — | Không hợp lệ; không tự thay O→0 |
| `8` nhưng giấy trắng không được xác minh | — | **Không được confirm** |

Nếu giấy dùng chuẩn chỉ 1–2 ký tự (thay vì in `007`), nên siết regex theo đúng format để giảm false accept.

---

### 12.4. Chính sách track, voting và xác minh chặt

#### 12.4.1. Mỗi track có trạng thái

- `CANDIDATE`: object được YOLO phát hiện, chưa xác minh tờ A4.
- `PENDING`: có ứng viên thẻ A4 hoặc OCR chưa rõ; tiếp tục theo dõi.
- `CONFIRMED`: đủ bằng chứng thẻ gắn trên object và OCR số hợp lệ nhất quán.
- `REJECTED`: có đủ bằng chứng âm tính sau nhiều quan sát tốt hoặc hết cửa sổ theo dõi. Không coi một lần fail OCR là negative.

#### 12.4.2. Temporal voting

Lưu danh sách `(track_id, frame_id, number, rec_score, paper_score, sharpness, tag_bbox)`; giới hạn lịch sử tối đa. Chỉ chốt khi nhiều **frame đủ độc lập** xác nhận **cùng một số**, cùng vùng thẻ liên tục trên object. Tránh dùng 3 crop khác nhau của cùng frame như 3 bằng chứng độc lập.

Ví dụ:

```text
Track 12
  frame 120: giấy A4 OK → OCR "27" (0.92)
  frame 126: giấy A4 OK → OCR "27" (0.89)
  frame 133: giấy A4 OK → OCR "21" (0.62)
  frame 140: giấy A4 OK → OCR "27" (0.94)
  => CONFIRMED 27 nếu qua quy tắc đồng thuận + ngưỡng đã đánh giá
```

**Không khóa số chỉ vì số thuộc 1–99.** Nếu hai object cạnh nhau, cần xác nhận tờ A4 luôn di chuyển cùng object track. Khi association không rõ, giữ `PENDING`.

#### 12.4.3. Hành vi khi điều kiện không đủ

| Tình huống | Hành động |
|---|---|
| Thấy cặp và chữ `BACK TO SCHOOL`, không thấy giấy A4 | PENDING trong thời gian quan sát; sau đủ quan sát tốt có thể REJECT |
| Thấy giấy trắng nhưng OCR không có số | PENDING; kiểm tra thẻ trống/thẻ chói |
| Thấy `27` in trực tiếp lên cặp, không có A4 | Không accept |
| Thấy `27` trên giấy A4 ở hậu cảnh ngoài cặp | Không accept |
| Thẻ A4 gấp/che một phần | PENDING, ưu tiên frame khác |
| Object ở góc giao hai hành lang | Không chốt hướng cho tới khi mission segment rõ |

---

### 12.5. Tối ưu tốc độ trên i5-12450H / RAM 16 GB

1. **Không chạy OpenCV tìm A4 trên toàn frame**: chỉ chạy trên crop của YOLO detection.
2. **OpenCV A4 locator trước**: phần lớn thao tác là mask, contour, warp trên crop nhỏ; thường rẻ hơn thêm một mô hình deep learning, nhưng vẫn cần profile.
3. **OCR event-driven**: chỉ chạy với `PENDING` hoặc track mới; giới hạn tổng 1–3 lần/giây ban đầu và dùng hàng đợi ngắn.
4. **Lấy crop từ frame độ phân giải cao**, không crop từ ảnh đã resize YOLO 512/640 px.
5. **Chọn crop tốt**: dùng độ nét (variance of Laplacian), mức lóa và kích cỡ vùng giấy để ưu tiên ảnh.
6. **Cache kết quả**: track đã `CONFIRMED` không OCR liên tục.
7. **Đảm bảo latest-frame**: nếu máy chậm thì bỏ frame cũ, không đẩy latency tăng mãi.
8. **Đánh giá độ phân giải thực**: nếu A4 quá nhỏ trên frame thì chuyển camera tele hoặc tiếp cận gần, không giải quyết bằng upscale nội suy.

Mức khởi đầu để benchmark: YOLO ~3–5 Hz, OCR tổng ~1–3/s, top 1–3 candidates/track, queue 1 frame mới nhất. **Không cam kết FPS khi chưa benchmark trên laptop thật.**

---

### 12.6. Dataset và kiểm thử: OCR chưa cần train, nhưng nhất thiết cần mẫu thật

#### 12.6.1. Bộ dữ liệu cho MVP

| Nhóm | Khối lượng thử ban đầu | Mục tiêu |
|---|---:|---|
| Object có giấy A4 trắng mang số 1–99 | 300–500 crop/frame đại diện | Kiểm tra tìm giấy và OCR |
| Object có chữ/logo nhưng **không có** giấy A4 | 150–250 | Đo false positive quan trọng nhất |
| Object trắng / mảng trắng giống A4 | 100–150 | Stress test OpenCV |
| Giấy A4 bị nghiêng, bóng, mờ, che | 150–250 | Đo recall dưới điều kiện drone |
| Giấy A4 trống/không có số | 50–100 | Không được chấp nhận |

Mức mẫu chỉ là kế hoạch khởi đầu; thu thập theo các chuyến bay/góc/lens/độ cao, tách test theo chuyến bay hoặc vật thể để tránh leakage. Lưu ground truth **object bbox, A4 4 góc/bbox, chuỗi in, track_id, tầng, hướng**, cùng metadata camera.

#### 12.6.2. Các metric cần ghi riêng

- **A4 localization recall**: tỷ lệ giấy A4 thật được tìm đúng.
- **A4 false-positive rate**: tỷ lệ mảng trắng/patch/logo bị nhận nhầm giấy A4.
- **OCR exact match**: tỷ lệ đọc đúng toàn bộ giá trị số khi ROI giấy chính xác.
- **False accept trên object không số**: tiêu chí ưu tiên cao nhất.
- **End-to-end valid-object precision/recall**: tính trên kết quả cuối, không chỉ YOLO.
- **CPU time của từng bước** (p50/p95), độ trễ video, số OCR/s.

#### 12.6.3. Lịch kiểm tra rất ngắn

- **Bước 1:** chụp 20–50 ảnh từ góc bay thật; đặt A4 lên các cặp khác nhau, có cả cặp chữ `BACK TO SCHOOL` và cặp trắng.
- **Bước 2:** chạy riêng `find_a4_candidates()` trên object crop; vẽ polygon lên ảnh để đánh giá trước khi nối OCR.
- **Bước 3:** crop/warp từng candidate, thử `TextRecognition`; thống kê đúng/sai theo độ cao/zoom/góc.
- **Bước 4:** tích hợp YOLO + tracking + voting; test trên video liên tục, đo kết quả chốt.
- **Bước 5:** chỉ nâng cấp khi biết *lỗi chính* nằm ở đâu (detect giấy, OCR, chất lượng ảnh hay association).

---

### 12.7. Khi nào buộc phải thêm detector thẻ riêng?

**Chỉ làm nếu các lỗi do OpenCV chiếm phần lớn:**

- Object có rất nhiều phần trắng/hình chữ nhật giống A4; false positives cao.
- Giấy dán trên cặp trắng nên không rõ biên; tờ A4 bị cong/nhăn/che khuất.
- Camera nghiêng mạnh khiến tìm tứ giác 4 góc không ổn định.
- Giấy thay đổi độ sáng/đổ bóng khiến ngưỡng HSV bỏ sót thường xuyên.

Lúc đó train một YOLO26n nhỏ với class `a4_number_tag` trên **object crop** (không cần chạy trên tất cả full frames), hoặc nếu giấy dễ thấy từ xa và tài nguyên cho phép thì cân nhắc detector chung hai class `object`, `a4_number_tag`.

**Điều kiện chốt:** so sánh trên cùng validation set **recall giấy, false accepts, latency CPU p95**, không tự thêm model chỉ vì nghe phức tạp hơn.

---

### 12.8. Nếu được quyền thiết kế tờ A4 — cải tiến gần như miễn phí

- Dùng **A4 trắng mờ** (không cán bóng), chỉ in **một số đen lớn** (`1`–`99` hoặc theo quy ước `01`–`99`), font sans-serif đậm, căn giữa.
- Cố định giấy dọc/ngang và vị trí in. Tránh in thêm chữ/slogan/hoa văn lên giấy.
- Dán phẳng, tránh nhăn; không dán trên bề mặt cong hoặc mép cặp nếu có thể.
- Đảm bảo số có **nhiều pixel trên ảnh camera thực**, điều chỉnh khoảng cách/tele camera khi bay.
- Nếu luật thi cho phép, thêm **viền đen/màu đặc trưng** quanh giấy: cải thiện localization và giảm nhầm với mảng trắng. Nếu luật quy định giấy trắng trơn thì không thêm viền.

Thiết kế thẻ tốt thường đem lại hiệu quả lớn hơn fine-tune OCR khi môi trường quan sát khó.

---


---

## 13. Thiết lập môi trường Windows 11 bằng `uv` + PyTorch **CPU-only**

> **Yêu cầu:** Windows x64, Python **3.11**, uv bản hiện hành, i5-12450H / 16 GB RAM. Không cài driver CUDA, không dùng TensorRT. `uv.lock` phải được commit để môi trường có thể tái lập. Lệnh PowerShell, chạy tại thư mục làm việc mong muốn.

### 13.1. Tạo project

```powershell
# Cài uv nếu máy chưa có (hướng dẫn chính thức: https://docs.astral.sh/uv/)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv --version

uv init drone-vision --python 3.11
cd drone-vision
uv python pin 3.11
```

**Bước QUAN TRỌNG: cấu hình index CPU cho `torch` và `torchvision`**. Thêm vào cuối `pyproject.toml` vừa sinh (chỉ thêm mỗi bảng đúng một lần):

```toml
[tool.uv.sources]
torch = { index = "pytorch-cpu" }
torchvision = { index = "pytorch-cpu" }

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

Nếu file đã có `[tool.uv.sources]`, **gộp hai khóa vào bảng hiện có**, không lặp header. Nếu không cần package `torchvision` trực tiếp, vẫn nên cố định cùng index để tránh kéo build GPU gián tiếp.

```powershell
uv add torch torchvision
uv add ultralytics opencv-python numpy pyyaml paddlepaddle paddleocr psutil
uv add --dev pytest ruff
uv sync
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); assert not torch.cuda.is_available()"
uv run python -c "import cv2, paddle, ultralytics; print('All core packages import OK')"
```

**Yêu cầu đầu ra:** `torch.version.cuda` là `None`, `torch.cuda.is_available()` là `False`. Cần kiểm tra `torch.__version__` và hệ điều hành để chắc chắn build CPU; kiểm tra cả đường dẫn wheel/`uv.lock` nếu cần. Trong `pyproject.toml` đặt `requires-python = ">=3.11,<3.12"` để môi trường nhất quán. Việc cài PaddlePaddle trên Windows phụ thuộc wheel Python/kiến trúc được hỗ trợ: nếu `uv sync` lỗi, xem hướng dẫn chính thức và điều chỉnh phiên bản tương thích, **không đổi sang CUDA**. Không tự pin các bản chưa được kiểm chứng với nhau.

### 13.2. Cờ CPU và giới hạn thread

- Tất cả YOLO `.train()`, `.predict()`, `.track()` dùng `device="cpu"`.
- Không gọi `.cuda()`, `.to("cuda")`, `device=0`, không dùng `amp=True` cho CUDA.
- PyTorch: thử `torch.set_num_threads(4)` rồi benchmark 4/6/8; `torch.set_num_interop_threads(1)` đặt **một lần lúc khởi tạo** trước khi tính toán.
- OpenCV: thử `cv2.setNumThreads(1)` khi có nhiều worker để tránh oversubscription.
- PaddleOCR: khởi tạo `TextRecognition(..., device="cpu")`, benchmark `cpu_threads` nhỏ trong môi trường thật; **không load model mỗi crop**.
- Nếu CPU training trên MateBook quá lâu, thu nhỏ batch/imgsz/epoch, hoặc train trên một máy CPU mạnh hơn; runtime vẫn giữ CPU-only.

### 13.3. Baseline chạy YOLO26n ở CPU (chưa phải detector đã train cho object của bạn)

Tạo `scripts/smoke_detector.py`:

```python
from ultralytics import YOLO
import torch

if __name__ == "__main__":
    torch.set_num_threads(4)
    model = YOLO("yolo26n.pt")  # tự tải weights; CHƯA được train cho object cuộc thi
    result = model.predict(
        source="data/sample_frame.jpg",
        device="cpu", imgsz=640, conf=0.25,
        verbose=False,
    )[0]
    print("detections:", len(result.boxes))
```

Chạy `uv run python scripts/smoke_detector.py`. File `data/sample_frame.jpg` phải tồn tại. Đây chỉ để kiểm tra runtime; model COCO pretrained có thể **không có class trùng với object thật**. Cần train theo dataset riêng ở bước 14.4.

### 13.4. Huấn luyện YOLO26n trên CPU — có thể chạy nhưng sẽ chậm

Label YOLO của tất cả vật cùng loại cần phát hiện, **kể cả vật không có giấy A4**, là `0 object`. Ví dụ `dataset/object_detection/data.yaml`:

```yaml
path: dataset/object_detection
train: images/train
val: images/val
names:
  0: object
```

File `training/train_object.py`:

```python
from ultralytics import YOLO


def main():
    model = YOLO("yolo26n.pt")
    model.train(
        data="dataset/object_detection/data.yaml",
        device="cpu", imgsz=640, epochs=50,
        batch=4, workers=0, amp=False, cache=False,
        project="runs", name="object_cpu",
    )


if __name__ == "__main__":
    main()
```

Chạy `uv run python training/train_object.py`. Trọng số đầu ra thường ở `runs/object_cpu/weights/best.pt`; **xác nhận path thực** từ log Ultralytics. Nếu object gồm nhiều loại khác nhau, nhất quán taxonomy class ở dataset và mapping output; gate xác minh số vẫn độc lập. Đừng lấy `yolo26n.pt` pretrained làm kết quả chính thức khi chưa train/validate object của cuộc thi.

### 13.5. Tracking CPU: gọi `.track()` **thay vì** `.predict()` rồi gọi lại YOLO

Để code nhanh, dùng ByteTrack được tích hợp sẵn trong Ultralytics. Với mỗi frame được AI chọn xử lý, gọi **một lần**:

```python
from ultralytics import YOLO

model = YOLO("runs/object_cpu/weights/best.pt")

# Dùng cùng một model instance xuyên suốt segment; frame là numpy BGR gốc
result = model.track(
    source=frame,
    persist=True,
    tracker="bytetrack.yaml",
    device="cpu",
    imgsz=640,
    conf=0.15,
    verbose=False,
)[0]

if result.boxes is not None and result.boxes.id is not None:
    xyxy = result.boxes.xyxy.cpu().numpy()
    ids = result.boxes.id.int().cpu().tolist()
    # zip(ids, xyxy) → crop ngay trên FRAME GỐC
```

`model.track()` đã thực hiện detection + tracking; **không** gọi thêm `model.predict()` cho chính frame đó. Nếu frame chỉ được lấy ở 3–5 FPS, tracker có thể mất ID khi camera xoay nhanh: reset segment đúng lúc, dùng dedup ở tầng kết quả. `conf=0.15` là threshold candidate để thử, không phải ngưỡng xuất object.

### 13.6. OpenVINO là **tùy chọn sau benchmark**, không phải runtime bắt buộc

Chỉ khi PyTorch CPU chạy chưa đạt throughput, đo A/B trên cùng 1 video và weights `best.pt`:

```python
from ultralytics import YOLO
YOLO("runs/object_cpu/weights/best.pt").export(format="openvino", imgsz=640, device="cpu")
```

Cần cài dependency export tương ứng theo tài liệu Ultralytics trước khi export. Sau đó đo `YOLO(path_thu_muc_openvino).track(...)` trên Intel CPU (`device="intel:cpu"`) nếu tương thích với bản đang dùng; không dùng TensorRT. Chỉ đổi backend nếu metric và latency end-to-end tốt hơn, không vì benchmark quảng cáo.

---

## 14. Hướng dẫn code Python theo từng bước và contract module (implementation order)

### 14.1. Cấu trúc repo chuẩn (thay thế cây thư mục bản nháp ở mục 7)

```text
drone-vision/
├── PLAN.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── configs/
│   ├── inference.yaml
│   ├── floors.yaml
│   ├── corridors.yaml
│   ├── a4_tag.yaml
│   └── cameras.yaml
├── dataset/
│   ├── object_detection/{images,labels}/
│   ├── a4_tag_eval/
│   ├── ocr_eval/
│   └── flight_sessions/
├── models/                      # weights tải/training artifacts, không commit file lớn
├── src/drone_vision/
│   ├── __init__.py
│   ├── contracts.py
│   ├── adapters/{video.py,telemetry.py,replay.py}
│   ├── runtime/{latest_frame.py,scheduler.py,mission.py,pipeline.py}
│   ├── vision/{detector_tracker.py,roi_crop.py,a4_locator.py,number_crop.py,ocr.py}
│   ├── decision/{vote.py,states.py,dedup.py}
│   ├── fusion/{floor.py,corridor.py}
│   ├── storage/{events.py,evidence.py}
│   └── ui/preview.py
├── scripts/{smoke_detector.py,smoke_ocr.py,replay.py,benchmark.py}
├── training/{train_object.py,evaluate_object.py}
├── tests/{test_numbers.py,test_a4.py,test_floor.py,test_corridor.py,
│         test_mission.py,test_dedup.py,test_pipeline.py}
└── output/{events.jsonl,evidence/,metrics/}
```

### 14.2. Data contracts (viết trước mọi model)

Tạo `src/drone_vision/contracts.py` với các **kiểu dữ liệu tối thiểu** sau:

```python
from dataclasses import dataclass
from enum import Enum
from typing import Literal
import numpy as np

Corridor = Literal["NORTH", "EAST", "SOUTH", "WEST"]

class Status(str, Enum):
    CANDIDATE = "CANDIDATE"
    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"

@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    image_bgr: np.ndarray
    received_ts_ms: int
    camera_mode: str | None = None

@dataclass(frozen=True)
class TelemetryPacket:
    received_ts_ms: int
    alt_rel_m: float | None
    yaw_deg: float | None
    gimbal_yaw_deg: float | None
    gimbal_pitch_deg: float | None
    source: str | None

@dataclass(frozen=True)
class ObjectDetection:
    xyxy: tuple[int, int, int, int]  # coords trong FRAME GỐC
    confidence: float
    track_id: int | None

@dataclass(frozen=True)
class TagCandidate:
    quad_in_object: np.ndarray       # 4x2, float32
    bbox_in_frame: tuple[int, int, int, int]
    geometry_score: float           # heuristic, KHÔNG phải xác suất

@dataclass(frozen=True)
class OCRObservation:
    track_id: int
    frame_id: int
    raw_text: str
    number: int | None
    score: float
    tag_verified: bool
    received_ts_ms: int

@dataclass(frozen=True)
class MissionSnapshot:
    segment_id: str
    corridor: Corridor
    floor: int
    active: bool
    started_ts_ms: int
```

**Ownership:** `FramePacket.image_bgr` được coi là immutable sau khi publish. Nếu worker khác sửa image, `.copy()` vùng crop trước khi trả quyền quản lý buffer. `OCRObservation` phải mang **snapshot segment_id + floor + corridor tại thời điểm lấy frame** trong implementation production (thêm các field), không được lấy mission state mới nhất khi OCR async trả về muộn.

### 14.3. Bước 1 — adapters và replay trước live drone

**Code files:** `adapters/replay.py`, `adapters/telemetry.py`, `runtime/latest_frame.py`.

- Adapter video `read() -> FramePacket | None`, telemetry `read() -> TelemetryPacket | None`.
- Replay từ `video.mp4` và `telemetry.jsonl`, sau đó mới cắm adapter live của DJI hiện tại.
- `LatestFrameBuffer`: thread-safe, capacity=1, `offer(new)` thay frame cũ; `get_newer_than(last_id)` đợi bằng Condition/Event, không busy-spin.
- Gắn `received_ts_ms` theo monotonic clock cho scheduling (không dùng wall-clock làm timer). Lưu thêm timestamp nguồn nếu có; `t_server` không đồng nghĩa PTS video.
- **Gate:** replay chạy liên tục 10 phút, stream không backlog, số frame đọc và dropped count được log.

### 14.4. Bước 2 — A4 / OCR độc lập (trước YOLO training)

**Code files:** `vision/a4_locator.py`, `vision/number_crop.py`, `vision/ocr.py`, `scripts/smoke_ocr.py`.

1. Cắt thủ công 20–50 object crops, gồm cặp in chữ `BACK TO SCHOOL`, cặp **không giấy**, cặp có giấy A4 số 1–99, giấy nghiêng/chói/bóng.
2. Chạy hàm OpenCV mục 12.2, lưu mask trắng, contours, top-k quad dưới `output/debug/`.
3. Với mỗi ứng viên, warp góc để được `paper_bgr`; nếu giấy nằm ngang, thử xoay 0°/90°/180°/270° theo layout đã xác nhận.
4. `number_crop.py`: với giấy **in số duy nhất gần giữa**, thử crop tâm sau warp, chọn vùng nét tối; nếu không chắc layout, để `PENDING` và lưu debug, không OCR toàn object.
5. Khởi tạo `TextRecognition` **một lần** `device="cpu"`; OCR crop số, `fullmatch(r"[0-9]{1,3}")`, kiểm tra `1 <= n <= 99`.
6. Kiểm tra các case `"07" -> 7`, `"099" -> 99`, `"000" -> None`, `"123" -> None`, `"B8" -> None`.
7. Đo `tag_recall`, `tag_false_positive`, `number_exact_match` và OCR latency trên CPU.
8. **Gate:** nếu không thấy đủ giấy do ánh sáng/chéo, thử nhánh CLAHE/Canny; chỉ train detector A4 ROI khi lỗi lặp lại trên test riêng.

### 14.5. Bước 3 — Dataset & YOLO26n CPU

**Code files:** `training/train_object.py`, `training/evaluate_object.py`, `vision/detector_tracker.py`.

1. Ghi video nhiều tầng/hướng, trích frame **thưa theo thời gian và đa dạng chuyến bay**.
2. Label bbox `object` cho **cả object có A4 và không A4**; đây là candidate detector, không phải final detector.
3. Chia train/val/test theo `flight_id`/object thật; tránh data leakage.
4. Train YOLO26n `device="cpu"`, `workers=0`, `amp=False`, `batch=4` (giảm nếu thiếu RAM).
5. Validate candidate recall/latency trên các khoảng cách camera và pitch thực tế.
6. Chạy `.track(persist=True, tracker="bytetrack.yaml")` tối đa 4 FPS AI, lưu `bbox`, `track_id`, source frame id.
7. **Gate:** đủ candidate recall cho các object thấy rõ; chưa cần số đúng ở bước này.

### 14.6. Bước 4 — Crop, OCR event scheduling và state machine

**Code files:** `vision/roi_crop.py`, `runtime/scheduler.py`, `decision/states.py`, `decision/vote.py`.

1. Crop object **từ frame gốc**, padding 5–10%; kẹp bbox vào ranh giới ảnh.
2. Tính blur score (variance of Laplacian) và kích thước thẻ; chỉ xếp việc OCR khi crop có ích; không xem blur score như xác suất.
3. Mỗi track giữ top-3 crop chất lượng, thay thế crop cũ bằng crop tốt hơn; không giữ tất cả.
4. Một OCR worker/queue bounded, ưu tiên track `CANDIDATE/PENDING`; token bucket khoảng 1–2 job/s khởi đầu, không chạy OCR trên `CONFIRMED`.
5. Lưu `OCRObservation` có frame+segment snapshot; weighted vote số 1–99 sau 2–3 lần đọc nhất quán từ nhiều frame khác nhau.
6. `CANDIDATE → PENDING → CONFIRMED`; `REJECTED` chỉ khi đủ bằng chứng âm tính; OCR không đọc được không phải negative evidence.
7. **Gate:** 0 event cuối cho cặp `BACK TO SCHOOL` không giấy; giấy trắng không số; thẻ có chữ; số được in bên ngoài giấy A4.

### 14.7. Bước 5 — Gán tầng và hướng theo mission segment

**Code files:** `fusion/floor.py`, `fusion/corridor.py`, `runtime/mission.py`.

1. Đọc `floors.yaml`, `corridors.yaml`, **validate đủ 5 dải độ cao và 4 góc trước live**; config `null` → không cho `SWEEP_ACTIVE`.
2. Operator chọn corridor/tầng rồi bay vào vị trí phù hợp; telem `alt_rel` ổn định qua ít nhất 2 mẫu và yaw nằm trong khoảng hiệu chuẩn.
3. `MissionSnapshot` khóa `segment_id`, `floor`, `corridor` khi `SWEEP_ACTIVE`.
4. Gimbal chỉ đổi pitch trong đoạn quét; nếu yaw lệch hoặc mất telemetry, `PAUSED`. Vùng góc giao nhau 2 hành lang bị mask hoặc không xác nhận.
5. Kết quả từ OCR async chỉ được gắn segment **đúng thời điểm frame được ghi**, không gắn nhầm segment hiện tại.
6. Không chuyển tầng/hướng bằng cách nhận bất kỳ yaw camera nào nếu chưa hiệu chuẩn `gimbal_yaw` absolute hay relative.
7. **Gate:** replay các trạng thái chuyển tầng, sai yaw, telemetry stale, đổi segment trong lúc OCR bận đều không tạo event gán sai.

### 14.8. Bước 6 — Dedup, storage và giao diện quan sát

**Code files:** `decision/dedup.py`, `storage/events.py`, `storage/evidence.py`, `ui/preview.py`.

- Sự kiện chỉ ghi nếu `tag_verified && valid_number && vote_passed && mission_snapshot.active`.
- `emit_once(event_key)` ghi JSONL/SQLite theo khóa bền vững, không chỉ dựa vào tracker ID. Khóa chính có thể là `flight_id + segment_id + physical_track_uuid`, kèm cơ chế liên kết ID bị mất. **Không** dedup bừa theo `(floor,number)` khi số có thể lặp.
- Mỗi sự kiện lưu frame_id, time, source, crop A4, crop số, `raw_text`, normalized number, floor/corridor, mission segment, confidence, ảnh bằng chứng.
- Overlay video: object candidate màu trung tính, `PENDING`, `CONFIRMED` phân biệt; không tô object chưa có số là kết quả hợp lệ.
- Ghi log các số đo latency p50/p95, CPU%, RSS MB, dropped frames, OCR calls, False accepts trên test có ground truth.
- **Gate:** chạy replay dài, không tăng RAM theo thời gian và không phát nhiều event trên một object vật lý.

### 14.9. Bước 7 — Live test & profiling (Matrice 4E)

- Chạy ít nhất 15–20 phút, đo `decode_fps`, `ai_fps`, `detector_ms_p95`, `ocr_ms_p95`, `event_latency_ms_p95`, `cpu_pct`, `ram_mb`, `dropped_frames`.
- Tách test 5 tầng × 4 hành lang; nhiều pitch, các số gây nhầm, cặp có chữ in, giấy trắng, giấy số bị che/lóa.
- Điều chỉnh theo thứ tự: chất lượng frame/zoom/vị trí bay → crop/locator → confidence/voting → detector imgsz/target FPS → chỉ cuối cùng mới đổi runtime.
- Nếu detector dưới mục tiêu 3 FPS và ảnh 512 vẫn đủ recall, giảm `imgsz`; nếu giảm làm mất object/số, không đổi chỉ để lấy FPS đẹp.
- Không khẳng định đạt FPS nào trước khi đo trên laptop thực.

### 14.10. Config hợp nhất mẫu

`configs/inference.yaml`:

```yaml
runtime:
  engine: pytorch
  device: cpu
  torch_num_threads: 4
  cv2_num_threads: 1
video:
  latest_frame_capacity: 1
  prefer_fresh_frames: true
  ai_target_fps: 4
detection:
  weights: runs/object_cpu/weights/best.pt
  imgsz: 640
  conf_candidate: 0.20
  max_det: 40
tracking:
  tracker: bytetrack.yaml
  persist: true
  reset_on_segment_change: true
roi:
  padding_fraction: 0.08
  best_crops_per_track: 3
  min_roi_size_px: 32
a4_tag:
  white_hsv_sat_max: 70
  white_hsv_val_min: 160
  min_area_fraction_of_object: 0.005
  min_short_edge_px: 25
  max_candidates: 3
  require_inside_object: true
ocr:
  model: en_PP-OCRv5_mobile_rec
  device: cpu
  worker_count: 1
  max_jobs_per_second: 2
  min_value: 1
  max_value: 99
validation:
  min_consistent_reads: 3
  require_verified_tag: true
  require_active_segment: true
  allow_pending_on_uncertainty: true
  never_confirm_on_single_read: true
output:
  events: output/events.jsonl
  evidence_dir: output/evidence
```

**Giá trị chỉ là baseline để tune.** Trong `configs/floors.yaml`, `configs/corridors.yaml` của mục 2, giữ `null` đến khi khảo sát. Tạo `configs/a4_tag.yaml` để cấu hình vùng số trên giấy (ví dụ ROI giữa giấy) và chiều xoay hợp lệ sau khi có mẫu thật; không hard-code tùy ý.

---

## 15. Đầu ra, bài test bắt buộc, tiêu chí dừng và lỗi thường gặp

### 15.1. Output event chuẩn

```json
{
  "event_id": "flight_001-seg_03-object_0018",
  "flight_id": "flight_001",
  "segment_id": "seg_03",
  "track_id": 18,
  "number_raw": "027",
  "number": 27,
  "floor": 3,
  "corridor": "EAST",
  "status": "CONFIRMED",
  "tag_verified": true,
  "ocr_reads": 3,
  "ocr_confidence_aggregate": 0.92,
  "frame_id": 1284,
  "frame_received_ts_ms": 1790000000000,
  "telemetry_received_ts_ms": 1790000000000,
  "evidence_path": "output/evidence/seg03_27.jpg"
}
```

Dữ liệu trên **chỉ là ví dụ format**; timestamp, confidence, track_id không phải đo thật. Chỉ `CONFIRMED` được ghi vào bảng kết quả hợp lệ; `PENDING` chỉ lưu debug.

### 15.2. Các unit/integration tests nên viết theo thứ tự

```text
tests/test_numbers.py:
  07->7, 099->99, 0->None, 100->None, "BACK TO SCHOOL"->None,
  "B8"->None, "12a"->None, "１２"->None (nếu strict ASCII)

tests/test_a4.py:
  giấy A4 trắng in số góc nghiêng -> candidate + warp
  mảng trắng trên cặp không in số -> không CONFIRMED
  cặp in "BACK TO SCHOOL" nhưng không dán A4 -> không CONFIRMED
  giấy trắng từ object bên cạnh -> không được ghép nhầm

tests/test_floor.py:
  5 khoảng không chồng nhau, không được null khi active,
  độ cao ngoài khoảng -> FLOOR_UNKNOWN

tests/test_corridor.py:
  angular_error_deg(179,-179) == 2
  thiếu yaw/stale telemetry -> không active (khi bật guard)
  sai hướng/nhìn vào góc -> PAUSED hoặc no confirm

tests/test_mission.py:
  Active -> Transition -> Active; OCR muộn từ segment A
  không được phát dưới nhãn segment B

tests/test_dedup.py:
  2 ID ByteTrack nhưng cùng object vật lý -> 1 event
  2 object khác nhau cùng number -> không tự gộp

tests/test_pipeline.py:
  object có số -> Confirmed khi đủ evidence,
  object không giấy số -> không emit,
  OCR mờ -> Pending,
  Telemetry mất -> không gán tầng/hướng đoán
```

Chạy `uv run pytest -q`, `uv run ruff check .` sau mỗi module. **Quan trọng:** kiểm thử bao gồm ảnh/video của drone thực tế, không chỉ ảnh tổng hợp.

### 15.3. Tiêu chí hiệu năng và chất lượng

- **False Accept trên object không giấy số:** mục tiêu gần **0** trên tập hard-negative đại diện (không tuyên bố 0 ngoài đời).
- **Valid-number exact-match trên ảnh giấy rõ:** mục tiêu nội bộ ≥95% ở nhóm rõ, cần đo crop-level và track-level riêng.
- **AI throughput:** mục tiêu khởi tạo 3–5 FPS với không backlog, không bảo đảm trước benchmark.
- **Dedup:** một object vật lý không xuất trùng dù ByteTrack bị đổi ID.
- **Correctness tầng/hướng:** không emit ở `TRANSITION`, yaw không rõ, telemetry stale hoặc ở góc lẫn 2 hành lang.
- **Trạng thái:** không OCR thất bại một lần rồi kết luận không thẻ; không dựa riêng whitelist 1–99 để xác nhận giấy A4.

### 15.4. Troubleshooting ưu tiên

| Vấn đề | Xử lý đầu tiên | Chỉ nâng cấp nếu cần |
|---|---|---|
| YOLO chậm | target FPS 4→3, batch=1, imgsz 640→512, tune threads | OpenVINO CPU sau benchmark |
| OCR đọc chữ trên cặp | xác minh A4 trước; crop đúng dòng số | train detector `number_tag` ROI |
| OCR không đọc giấy | kiểm tra số pixel thực, blur, chọn camera/zoom/tiếp cận gần | fine-tune OCR số `0–9` |
| Giấy A4 màu xám do bóng | CLAHE+Canny, threshold thích nghi, dùng nhiều crop | detector tag riêng |
| Giấy trắng nhầm nền | lọc polygon nằm trong object, nội dung số, đa frame | detector tag ROI |
| Tracking đổi ID | giảm yaw động, per-segment reset, dedup evidence | re-association có kiểm chứng |
| Telemetry yaw sai | hiệu chuẩn `gimbal_yaw` / `yaw`; lock manual | không dùng SLAM ở MVP |
| Sai tầng | kiểm tra `alt_rel` offset/takeoff point, ngưỡng tầng | hiệu chỉnh theo sân thật |
| UI chậm khi OCR | OCR worker độc lập, bounded queue | dùng process riêng nếu cần |

---

## 16. Checklist bắt đầu code ngay (không bỏ bước)

- [ ] Chạy `uv sync`, `uv run python -c "import torch; assert not torch.cuda.is_available()"`.
- [ ] Chuẩn hóa `contracts.py`, có file replay video/telemetry và test timestamp.
- [ ] Chuẩn bị 20–50 object crop có cặp in chữ, thẻ số, thẻ trắng, bóng, lóa.
- [ ] Test OpenCV A4 candidate + warp, lưu debug ảnh từng bước.
- [ ] Test PaddleOCR `TextRecognition` CPU trên crop dòng số và validate 1–99.
- [ ] Thu/label data YOLO cho object có số và object không số, chia theo flight.
- [ ] Train `yolo26n.pt` trên CPU, kiểm tra `best.pt`, benchmark frame thật.
- [ ] Gắn `.track()` ByteTrack 3–5 FPS, crop từ frame gốc, OCR worker queue bounded.
- [ ] Làm `CANDIDATE/PENDING/CONFIRMED/REJECTED` và dedup event.
- [ ] Điền 5 dải `alt_rel`, 4 góc hành lang, kiểm thử yaw telemetry ngoài sân.
- [ ] Bật mission lock, pause khi chuyển tầng/hướng, chặn vùng góc giao nhau.
- [ ] Replay tích hợp ít nhất một chuyến rồi mới test live DJI.
- [ ] Đo CPU/RAM/FPS/latency 15–20 phút, chỉnh cấu hình theo kết quả.

## 17. Tài liệu kỹ thuật (đã kiểm tra 05/11/2026)

- uv + PyTorch CPU index: https://docs.astral.sh/uv/guides/integration/pytorch/
- Quản lý uv project/dependencies: https://docs.astral.sh/uv/concepts/projects/dependencies/
- Ultralytics YOLO26 detection: https://docs.ultralytics.com/tasks/detect/
- Ultralytics train CPU và lưu ý Windows: https://docs.ultralytics.com/modes/train/
- Ultralytics OpenVINO (tùy chọn): https://docs.ultralytics.com/integrations/openvino/
- PaddleOCR TextRecognition pretrained: https://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html
- PaddleOCR English pretrained model: https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec
- OpenCV contours/warpPerspective: https://docs.opencv.org/4.x/d9/d8b/tutorial_py_contours_hierarchy.html

**Chốt:** `uv` + `PyTorch CPU` là baseline bắt buộc; `OpenVINO` là tối ưu tùy chọn sau. Chỉ công nhận object khi **tờ A4 mang số thực sự thuộc object** và số 1–99 được xác minh nhất quán; tầng/hướng gán bằng mission lock theo 5 dải độ cao và 4 hành lang.
