# FINAL PIPELINE — Drone Object Detection, OCR, Floor/Direction & Submission

**Dự án:** Nhận diện object có giấy A4 trắng in số qua camera drone  
**Drone:** DJI Matrice 4E  
**Máy xử lý:** Huawei MateBook, Intel Core i5-12450H, RAM 16 GB, Intel UHD Graphics  
**Runtime mặc định:** Python 3.11 + `uv` + PyTorch **CPU-only** (không CUDA)  
**Thời gian nhiệm vụ:** 5 phút (300 giây)  
**Số mục tiêu:** 10 object; số dán trên object là duy nhất trong khoảng 1–99  
**Giới hạn gửi:** tối đa 30 output trong bất kỳ cửa sổ 60 giây (giả định an toàn cho tới khi xác minh quy tắc BTC)

> **Mục tiêu tối ưu:** Nhận diện đúng 10 object có số, suy ra số/loại object/tầng/hướng, **chỉ gửi kết quả có bằng chứng mạnh**, không phát hiện nhầm object không số, không gửi trùng và không vượt quota. Không cần tận dụng hết quota.

## 1. Quyết định kỹ thuật cuối cùng

| Thành phần | Phương án |
|---|---|
| Candidate object detection | YOLO26n custom-trained, PyTorch CPU |
| Multi-object tracking | ByteTrack đơn giản, không ReID |
| Chọn frame | Tích lũy các crop rõ nét, đa dạng theo thời gian/góc |
| Tìm giấy A4 trắng | OpenCV threshold màu/sáng + contour + quadrilateral + perspective transform |
| Fallback tìm giấy | Detector `number_tag` nhỏ **chỉ khi OpenCV không đạt** |
| OCR số | PaddleOCR `en_PP-OCRv5_mobile_rec` pretrained, recognition trên crop thẻ |
| Hợp nhất nhiều frame | Weighted voting + kiểm tra đồng thuận, không coi các frame gần nhau là độc lập |
| Tầng object | Ràng buộc tầng drone 3/4/5 và visual floor zone khi drone ở tầng 4 |
| Hướng object | Khóa hướng theo hành lang đang quét (NORTH/SOUTH/EAST/WEST) |
| Chống trùng | Global Object Registry + số duy nhất + xác minh quan hệ track/vị trí |
| Gửi BTC | Submission Scheduler + rolling-window limiter + SQLite ledger |
| Tối ưu CPU | Latest-frame buffer, giới hạn FPS AI, OCR theo sự kiện |

### Ngoại lệ quan trọng

- `alt_rel` cho biết tầng **drone**, **không phải tầng object** trong mọi frame.
- Object chỉ nằm ở **tầng 2 và 3**; các tầng còn lại không có object hợp lệ.
- Object không có giấy/tem số **không được xuất** thành detection cuối cùng.
- Mỗi object có số duy nhất 1–99. Nếu tracker mất ID, vẫn phải tránh tạo object mới cùng số khi đó thực ra là cùng một object.
- Một output có cùng nội dung với output đã gửi trước đó không có giá trị bổ sung.
- **Không tự tạo giả thuyết sai khác** chỉ để tiêu hao số lượt gửi; chỉ gửi biến thể thực sự có bằng chứng và chỉ khi BTC cho phép.

## 2. Pipeline tổng thể

```text
DJI Matrice 4E
 ├─ Video stream ──> Video Worker ─> Latest Frame Buffer ──────┐
 └─ Telemetry ────> Telemetry Worker ─> Time/Mission Sync ─────┤
                                                               │
                                            YOLO26n candidate detection
                                                               │
                                            ByteTrack (lightweight)
                                                               │
                                        Object-track evidence buffer
                                                               │
                                      Best 5–8 diverse frame crops
                                                               │
                                     OpenCV white A4 tag localization
                                      ├─ white/neutral region filter
                                      ├─ contours + quadrilateral
                                      └─ perspective rectification
                                                               │
                                         PaddleOCR recognition 1–99
                                                               │
                                         Multi-frame weighted fusion
                                               │
                            ┌──────────────────┴─────────────────┐
                            │                                    │
                Floor estimator                     Corridor direction lock
               drone 3/4/5 + zones                     N/S/E/W + telemetry
                            │                                    │
                            └──────────────────┬─────────────────┘
                                               │
                                     Global Object Registry
                                               │
                                       Submission Decision
                                               │
                                   Rolling 30 outputs / 60 sec
                                               │
                              SQLite ledger -> BTC API -> ACK/status
```

## 3. Input contracts: video, telemetry, mission

### 3.1. Video Worker

- Nhận/decode video đang truyền được từ drone.
- Mỗi frame có ít nhất `{frame_id, image_bgr, received_monotonic_ns, video_pts_if_available, lens_id}`.
- Luồng xem video và luồng inference độc lập.
- Queue nhận AI dài **1 frame**: frame mới ghi đè frame chưa xử lý, không xếp hàng hàng chục frame cũ.
- Lưu ảnh gốc đủ độ phân giải để crop; YOLO có thể chạy trên ảnh resize riêng.

### 3.2. Telemetry Worker

Các trường đang có: `alt_rel`, `yaw`, `gimbal_yaw`, `gimbal_pitch`, `gimbal_roll`, `lat`, `lon`, `zoom_factor`, `t_server`. Nguồn minh họa có `osd_0_5hz` (~2 giây/mẫu).

- Ghi timestamp và độ tuổi của mỗi mẫu telemetry.
- Không dùng mẫu yaw/gimbal quá cũ để khóa hoặc đổi hướng.
- Nếu thông tin thời gian camera không cùng đồng hồ với telemetry, phải đo/hiệu chỉnh delay.
- `gimbal_yaw` có thể là góc tuyệt đối hoặc tương đối tùy adapter: xác minh trước khi dùng.
- Không suy ra loại lens thực tế chỉ từ `zoom_factor` nếu chưa kiểm tra ý nghĩa.

### 3.3. Mission Manager

Quản lý các thuộc tính do người điều khiển đặt và telemetry xác minh:

```yaml
mission:
  drone_floor: 3
  active_corridor: EAST
  scan_state: ACTIVE   # IDLE | ALIGNING | ACTIVE | TRANSITION
  camera_profile: wide
```

- Đang chuyển tầng, chuyển hành lang hoặc góc giao nhau: đặt `TRANSITION`, chưa chốt tầng/hướng mới.
- Có thể nhận diện và lưu crop trong lúc chuyển, nhưng không gửi output thiếu metadata chắc chắn.

## 4. Object detection bằng YOLO26n

**Input:** frame camera.  
**Output:** `{bbox_xyxy, object_class, detection_confidence, frame_id}`.

Khuyến nghị khởi điểm để benchmark:

| Tham số | Cấu hình |
|---|---|
| Model | `models/object_best.pt` |
| Device | `cpu` |
| Input | `640` (thử 512 khi quá tải) |
| Batch | 1 |
| Detection FPS | mục tiêu 3–5 FPS, **phải đo trên laptop thật** |
| Candidate `conf` | 0.20–0.30, điều chỉnh sau đánh giá |
| Model size | nano trước, không mặc định dùng s/m/l |

Train YOLO theo **loại object cần phân biệt** nếu bài thi có class; nếu bài thi chỉ cần phát hiện vật có số, có thể dùng một class `object`.

**Quan trọng:** YOLO có thể phát hiện chiếc cặp *không dán số* như một candidate. Điều này được phép ở bước trung gian; final output chỉ đi qua gate `valid_A4_tag AND valid_number`.

## 5. ByteTrack + theo dõi object

**Input:** YOLO detections. **Output:** `track_id` tạm thời và lịch sử bbox.

- ByteTrack chạy trên kết quả detection; không dùng DeepSORT/ReID bản đầu.
- Chạy detector ở FPS giới hạn, tracker cập nhật theo số frame đã inference.
- Track lưu các ảnh crop kèm thời gian, bbox, confidence và trạng thái nhiệm vụ.
- **Track ID không phải identity toàn cục**. Drone đổi góc/zoom hoặc object khuất có thể tạo track mới.
- Không đưa track mới thẳng vào hệ thống gửi trước khi đối chiếu với Global Registry.

## 6. Best-frame selector (nhiều frame nhưng tiết kiệm CPU)

Cho mỗi track, giữ **tối đa 5–8 crop chất lượng và đa dạng**, không phải tất cả frame.

Các tiêu chí:

1. Sharpness (ví dụ variance of Laplacian đã chuẩn hóa).
2. Kích thước vùng object và vùng giấy A4 theo pixel.
3. Không quá sáng/lóa, không quá tối, ít motion blur.
4. Khác biệt thời gian hoặc góc quan sát với crop hiện có.
5. Frame còn đồng bộ được với lượt quét hiện tại.

```python
quality = w_sharp * sharpness + w_size * size_score \
        + w_exposure * exposure_score + w_diverse * diversity_score
```

Trọng số là heuristic ban đầu, phải chọn qua validation. **Không coi 8 crop liên tiếp giống hệt là 8 quan sát độc lập.**

## 7. A4 tag localization bằng OpenCV

**Input:** crop object từ frame gốc.  
**Output:** một hoặc nhiều candidate giấy trắng, tọa độ bốn góc và `rectified_tag`.

Pipeline cụ thể:

1. Bổ sung padding vừa phải quanh bbox object, giới hạn trong frame.
2. Chuyển BGR → HSV/Lab; lọc vùng sáng có độ bão hòa thấp (giấy trắng), không chỉ RGB threshold cứng.
3. Morphological opening/closing để loại nhiễu và nối vùng giấy.
4. `findContours`, lọc contour theo diện tích, tính lồi, gần tứ giác và tỷ lệ hình dạng sau ước lượng phối cảnh.
5. Kiểm tra candidate có nằm **trên vùng object** và có kích thước khả dĩ; bỏ logo/hoa văn trắng không phù hợp.
6. Ước lượng bốn đỉnh, `cv2.getPerspectiveTransform` + `cv2.warpPerspective` để làm phẳng.
7. Đưa crop đã làm phẳng sang recognizer; không chạy OCR trực tiếp trên toàn chiếc cặp có chữ như `BACK TO SCHOOL`.
8. Khi không phát hiện được giấy nhưng object có thể bị che/lóa: giữ `PENDING`, không vội `REJECTED`.

**Không nên mặc định contour nào trắng cũng là A4:** ánh sáng gắt, vật phản xạ, poster trắng hoặc đồ trang trí có thể gây false positive. Nếu OpenCV không đạt trên video thực, cân nhắc huấn luyện detector `number_tag` nhỏ **trên object crop**, chạy theo sự kiện.

## 8. OCR 1–99 — pretrained, CPU

**Model baseline:** `en_PP-OCRv5_mobile_rec` (TextRecognition của PaddleOCR), chỉ đọc ảnh giấy đã crop. Chưa cần train từ đầu.

Chuẩn hóa:

| Raw OCR | Số chuẩn hóa | Trạng thái |
|---|---:|---|
| `27` | 27 | Hợp lệ |
| `027` | 27 | Hợp lệ |
| `099` | 99 | Hợp lệ |
| `000` | — | Sai phạm vi |
| `123` | — | Sai phạm vi |
| `B27` | — | Có chữ cái, không hợp lệ |
| `BACK TO SCHOOL` | — | Không hợp lệ |

```python
import re

def normalize_number(raw: str) -> int | None:
    text = raw.strip()
    if not re.fullmatch(r"\d{1,3}", text):
        return None
    value = int(text)
    return value if 1 <= value <= 99 else None
```

- Không chuyển bừa `O→0`, `I→1` trên mọi text; có thể tạo ra số giả.
- Giới hạn OCR tối đa khoảng 2 lần/giây **toàn hệ thống** làm mốc thử, ưu tiên candidate thiếu thông tin.
- Thu dữ liệu crop A4 thật để đánh giá OCR trước khi fine-tune.

## 9. Temporal Evidence Fusion

Mục tiêu: một object được quan sát qua nhiều frame rồi **hợp nhất kết quả**, thay vì gửi 1 frame/1 prediction.

Ví dụ một track:

| Frame | OCR | Confidence | Chất lượng |
|---|---|---:|---:|
| 101 | 27 | 0.91 | 0.90 |
| 105 | 27 | 0.94 | 0.92 |
| 109 | 21 | 0.63 | 0.60 |
| 113 | 27 | 0.96 | 0.95 |
| 117 | 27 | 0.89 | 0.88 |

Điểm bằng chứng cho số `n`:

\[
S(n)=\sum_{i:\hat n_i=n}c_i\,q_i\,d_i
\]

- `c_i`: confidence OCR.
- `q_i`: chất lượng crop.
- `d_i`: hệ số giảm tương quan với frame/crop đã chọn (không được xem là xác suất độc lập).

**Chỉ chốt** khi:

- Có giấy A4 phù hợp thuộc object.
- OCR trả số hợp lệ từ 1 đến 99.
- Đủ số quan sát tin cậy và có khác biệt thời gian/góc.
- Số dẫn đầu có đủ tỷ lệ đồng thuận và chênh lệch với số thứ hai.
- Loại object (nếu cần) cũng đã được fusion, không chỉ số.

Ngưỡng thử nghiệm ban đầu: ít nhất 3 lần đọc hợp lệ, weighted agreement ≥ 0.70, margin top-2 ≥ 0.20; **đây chỉ là heuristic để kiểm thử, không phải bảo đảm độ chính xác**.

State machine:

```text
CANDIDATE -> COLLECTING -> PENDING -> VERIFIED -> READY -> SUBMITTING
                                 \             |             |
                                  -> CONFLICT   |             -> SUBMITTED/UNCERTAIN
                                               -> NEEDS_REOBSERVATION
```

Nếu bằng chứng số có xung đột, không phát output ngẫu nhiên. Quay lại chụp góc tốt hơn nếu thời gian cho phép.

## 10. Floor Estimation — ràng buộc đã test thực tế

**Object chỉ ở tầng 2 và tầng 3.**

| Drone floor | Các tầng camera nhìn thấy | Tầng có object | Quyết định |
|---|---|---|---|
| 3 | 1, 2 | 2 | Gán 2 nếu profile/lượt quét hợp lệ |
| 4 | 2, 3 | 2 hoặc 3 | Cần vùng ảnh tầng 2/3 hoặc đối chiếu |
| 5 | 3, 4 | 3 | Gán 3 nếu profile/lượt quét hợp lệ |

**Điều kiện:** Drone ở đúng độ cao và camera đang ở góc/quy trình bay đã khảo sát. `alt_rel` tự nó không suy ra tầng của object.

### Drone ở tầng 3 hoặc 5

- Drone tầng 3: candidate hợp lệ tại hành lang được nhìn thấy chỉ có thể ở tầng 2.
- Drone tầng 5: candidate hợp lệ tại hành lang được nhìn thấy chỉ có thể ở tầng 3.
- Các quan sát này đóng vai trò **anchor** để đối chiếu cùng object khi drone ở tầng 4.

### Drone ở tầng 4

Thứ tự ưu tiên:

1. **Cross-view matching:** số đã xác minh (duy nhất) + cùng hành lang/vị trí phù hợp + dữ liệu track. Nếu đã xác nhận ở drone tầng 3 → tầng 2; ở tầng 5 → tầng 3.
2. **Calibrated visual zones:** vùng tầng 2 và tầng 3 trên ảnh tham chiếu theo hành lang, drone altitude, gimbal pitch, lens/zoom. Dùng lan can/mép sàn làm ranh giới; cập nhật và kiểm tra alignment khi bay ngang.
3. Nếu zone không đủ tin cậy, bị che hoặc camera thay đổi quá mạnh → `floor=UNKNOWN`, không tự đoán theo thứ tự lan can hiện thấy.

**Không suy ra** “không nhìn thấy ở tầng 5” ⇒ “thuộc tầng 2”; object tầng 3 có thể bị bỏ sót. Hoa văn tầng 1 là landmark bổ trợ, **không phải bằng chứng trực tiếp** để phân tầng object 2/3.

```python
def floor_from_mission(drone_floor: int) -> int | None:
    if drone_floor == 3:
        return 2
    if drone_floor == 5:
        return 3
    return None  # drone floor 4: cần cross-view/visual boundary
```

## 11. Hướng object — Mission-based Corridor Lock

- Bốn hướng hành lang: `NORTH`, `SOUTH`, `EAST`, `WEST`.
- Khi bay quét một hành lang, operator/mission khóa `active_corridor`.
- Dùng yaw/gimbal để **kiểm tra** orientation; không tính góc riêng cho từng bbox.
- Có thể di chuyển ngang và chỉnh gimbal pitch để quét bề rộng hành lang.
- Khi xoay sang hành lang khác, vào `TRANSITION` rồi kích hoạt corridor mới sau khi góc ổn định.
- Không chốt output ở góc giao nhau hoặc khi có thể cùng lúc thấy hai hành lang.

Đây là **nhãn hành lang đặt object**, không nhất thiết là góc bearing chính xác giữa drone và object.

## 12. Global Object Registry — số duy nhất và dedup

Mục tiêu: nhiều track/frame của cùng object phải hợp nhất thành **một hồ sơ object**.

Một record gồm:

```json
{
  "registry_id": "obj_0007",
  "number": 27,
  "object_class": "backpack",
  "floor": 3,
  "corridor": "EAST",
  "source_track_ids": [12, 31],
  "number_evidence_count": 5,
  "status": "READY",
  "first_seen_ms": 120000,
  "last_seen_ms": 129000
}
```

Quy tắc:

1. Số 1–99 là **duy nhất trong nhiệm vụ**, nhưng chỉ dùng làm khóa sau khi OCR đủ tin cậy.
2. Nếu hai track cùng số nhưng cùng vị trí/hành lang và khác thời điểm: có thể hợp nhất.
3. Nếu hai track khác vị trí cùng nhận một số: đặt `CONFLICT`, kiểm tra lại; không ghi đè tự động.
4. Nếu tracker mất ID, ledger và registry vẫn nhớ object đã thấy/đã gửi.
5. Tách `candidate_track_id`, `physical_object_id`, `number`, `payload_hash` để tránh nhầm khái niệm.
6. Khi cùng số đã gửi thành công, không gửi lại cùng payload chỉ vì xuất hiện track ID mới.

## 13. Submission Scheduler — 30 output/phút

### 13.1. Cách hiểu quota

- Nhiệm vụ 5 phút, 10 object.
- BTC cho tối đa **30 output trong 1 phút**; nếu gửi dồn 30 output rồi tiếp tục gửi trong phút đó có thể bị từ chối.
- **Giải pháp an toàn:** Rolling/sliding window **30 requests trong mọi khoảng 60 giây**. Xác minh sau xem BTC dùng fixed window, sliding window hay quy tắc khác.
- 5 output/object là **trần dự phòng do nhóm tự đề xuất**, không phải định lý xác suất và **không phải mục tiêu**.
- Mục tiêu ưu tiên: **1 kết quả tốt nhất/object**. Chỉ cân nhắc các alternative khi BTC thực sự cho phép và có bằng chứng hỗ trợ.

### 13.2. Khi nào tạo submission?

Một object được xem là `READY` nếu:

- Object + tag + number đã `VERIFIED`.
- Class cần thiết đã xác minh.
- Tầng là 2 hoặc 3 (không `UNKNOWN`).
- Hướng hành lang đã khóa hợp lệ.
- Không xung đột identity với object khác.
- Payload chưa từng được gửi và ledger không có lần gửi chưa xác định trạng thái.

### 13.3. Chính sách output thay thế

| Tình huống | Hành động |
|---|---|
| Số 27, tầng 3, EAST, backpack: bằng chứng mạnh | Gửi 1 lần |
| Frame mới cũng trả y hệt payload | **Không gửi lại** |
| OCR phụ đề xuất 21 nhưng bằng chứng rất yếu | Không gửi |
| Có hai giả thuyết số/tầng tương đối mạnh, BTC cho phép nhiều output | Có thể cân nhắc output khác nếu có lợi ích kỳ vọng và còn quota |
| Thay đổi số/tầng một cách tùy ý để khác payload | **Không được làm** |
| Request timeout không rõ BTC nhận hay chưa | Không retry mù; kiểm tra status/idempotency nếu có |

Không đồng nhất “output khác nhau” với “object khác nhau”. Nếu BTC định danh object theo số, gửi một số OCR sai có thể làm phát sinh **một object giả**.

### 13.4. Rolling-window limiter minh họa

```python
from collections import deque
from time import monotonic

class RateLimiter:
    def __init__(self, limit: int = 30, window: float = 60.0):
        self.limit = limit
        self.window = window
        self.sent_times = deque()

    def can_send(self) -> bool:
        now = monotonic()
        while self.sent_times and now - self.sent_times[0] >= self.window:
            self.sent_times.popleft()
        return len(self.sent_times) < self.limit

    def reserve_send(self) -> bool:
        if not self.can_send():
            return False
        self.sent_times.append(monotonic())
        return True
```

Đây chỉ là lõi trong một process; production cần atomic reservation, lưu state bền vững, đếm request đã/đang gửi và logic retry. Dùng SQLite để lưu payload + hash + thời điểm + trạng thái trước khi thực hiện HTTP call.

### 13.5. Khuyến nghị ưu tiên hàng đợi

1. `READY` có bằng chứng mạnh nhất và chưa gửi.
2. Object mới được xác minh, để tăng coverage 10 object.
3. Object sắp mất khỏi tầm nhìn hoặc gần hết thời gian bay.
4. Alternative hypotheses chỉ khi được BTC cho phép, có evidence đáng kể và không chiếm quota của object mới.

Không cần gửi đủ 5 output cho mỗi object. Không gửi hết 30 output quá sớm.

## 14. Chiến lược bay 300 giây

**Ưu tiên theo khả năng neo tầng:**

1. Drone ở tầng 3: quét object tầng 2 (4 hành lang nếu cần).
2. Drone ở tầng 4: tìm object mới từ tầng 2/3, dùng visual zones/cross-view cho tầng.
3. Drone ở tầng 5: quét object tầng 3, xác minh lại candidate từ tầng 4.
4. Thời gian còn lại: quay lại object bị che/mờ, còn `PENDING`, OCR conflict hoặc chưa xác định tầng/hướng.

Không chia thời gian cứng mỗi tầng nếu chưa đo tốc độ bay thật; ưu tiên coverage và giới hạn an toàn bay do BTC đặt ra.

## 15. CPU performance & worker scheduling

| Worker | Quy tắc |
|---|---|
| Video receive | Luôn ưu tiên stream mới, tránh backlog |
| Detector | 3–5 FPS là **mục tiêu benchmark**, không cam kết |
| Tracker | Nhẹ, chạy theo mỗi detection batch |
| Crop selector | Chỉ lưu tối đa 5–8 crop đa dạng/track |
| OpenCV A4 | Chỉ chạy với các candidate chưa `VERIFIED` |
| OCR | Chạy theo sự kiện, khoảng 2 call/s toàn hệ thống để thử |
| Telemetry | Cập nhật độc lập, kiểm tra độ cũ |
| Registry + scheduler | Xử lý bất đồng bộ, không block video |

**Khi CPU quá tải:** hạ YOLO input 640→512, giảm detection FPS, giảm số candidate OCR đồng thời. Không giảm độ phân giải ảnh gốc dùng crop OCR nếu còn khả năng lưu/giải mã.

## 16. Project skeleton (Python + uv)

```text
drone_vision/
├── README.md
├── PLAN_FINAL_DRONE_PIPELINE.md
├── pyproject.toml
├── uv.lock
├── configs/
│   ├── inference.yaml
│   ├── mission.yaml
│   ├── floors.yaml
│   ├── camera_profiles.yaml
│   └── submission.yaml
├── models/
│   ├── object_best.pt
│   └── ocr_cache/
├── src/drone_vision/
│   ├── input/
│   │   ├── video_receiver.py
│   │   ├── telemetry_receiver.py
│   │   └── synchronizer.py
│   ├── mission/
│   │   ├── mission_manager.py
│   │   └── corridor_lock.py
│   ├── vision/
│   │   ├── detector.py
│   │   ├── tracker.py
│   │   ├── frame_selector.py
│   │   ├── a4_locator.py
│   │   └── ocr.py
│   ├── fusion/
│   │   ├── temporal_fusion.py
│   │   ├── floor_estimator.py
│   │   └── floor_zone_matcher.py
│   ├── registry/
│   │   ├── object_registry.py
│   │   └── conflict_resolver.py
│   ├── submission/
│   │   ├── scheduler.py
│   │   ├── rate_limiter.py
│   │   ├── btc_client.py
│   │   └── ledger.py
│   ├── schemas.py
│   └── main.py
├── scripts/
│   ├── replay_video.py
│   ├── benchmark_detector.py
│   ├── benchmark_ocr.py
│   └── evaluate_end_to_end.py
├── data/
│   ├── raw_flights/
│   ├── object_crops/
│   ├── a4_tag_crops/
│   └── annotations/
└── tests/
    ├── test_floor_rules.py
    ├── test_a4_locator.py
    ├── test_ocr_normalization.py
    ├── test_temporal_voting.py
    ├── test_global_dedup.py
    └── test_submission_limiter.py
```

### 16.1. Setup `uv` + PyTorch CPU

```powershell
uv init drone_vision --python 3.11
cd drone_vision
uv venv --python 3.11
uv add ultralytics opencv-python numpy pyyaml pydantic pillow
uv add paddleocr paddlepaddle
uv add --dev pytest ruff
```

**Đảm bảo PyTorch CPU-only** bằng `pyproject.toml`:

```toml
[tool.uv.sources]
torch = { index = "pytorch-cpu" }
torchvision = { index = "pytorch-cpu" }

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
```

Sau khi thiết lập source/index, chạy `uv lock` và `uv sync`. Nếu môi trường đã cài Torch phiên bản khác, kiểm tra và khóa đúng build CPU. Cú pháp/cặp phiên bản phụ thuộc môi trường Windows và thời điểm cài đặt.

```powershell
uv run python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
# Mong đợi: False
```

Không dùng `.to("cuda")`, `device=0` hay tùy chọn `cuda=True`.

## 17. YAML cấu hình baseline

```yaml
runtime:
  python: "3.11"
  package_manager: uv
  device: cpu
  cuda: false

detection:
  model: models/object_best.pt
  imgsz: 640
  target_fps: 4
  conf: 0.25
  tracker: bytetrack.yaml

frame_selection:
  max_crops_per_object: 8
  min_time_gap_ms: 200
  prefer_sharp_frames: true
  require_view_diversity: true

tag_detection:
  method: opencv_white_a4
  perspective_rectification: true
  fallback_detector: false

ocr:
  model: en_PP-OCRv5_mobile_rec
  valid_min: 1
  valid_max: 99
  max_calls_per_second: 2

fusion:
  min_distinct_valid_reads: 3
  min_weighted_agreement: 0.70
  min_top2_margin: 0.20
  max_stored_crops: 8

floors:
  object_floors: [2, 3]
  scans:
    3: [1, 2]
    4: [2, 3]
    5: [3, 4]
  visual_boundary_required_at_drone_floor_4: true
  unknown_when_ambiguous: true

direction:
  mode: mission_lock
  corridors: [NORTH, SOUTH, EAST, WEST]
  yaw_validation: true
  avoid_corner_overlap: true

submission:
  mission_duration_seconds: 300
  expected_unique_objects: 10
  max_outputs_per_60_seconds: 30
  max_outputs_per_object: 5
  duplicate_payloads_allowed: false
  primary_submission_target: 1
  speculative_variants_allowed: false
  persistent_ledger: sqlite
```

**Lưu ý:** các ngưỡng OCR/fusion và khoảng tầng phải đo trên video bay thật. `max_outputs_per_object: 5` là trần chiến lược; hệ thống mặc định 1 output/object.

## 18. Thứ tự triển khai code Python

| Thứ tự | Module | Kết quả nghiệm thu |
|---:|---|---|
| 1 | `schemas.py`, config + logging | Input/output contracts thống nhất |
| 2 | `video_receiver.py`, `telemetry_receiver.py` | Replay được frame + telemetry đã ghi |
| 3 | `mission_manager.py`, `corridor_lock.py` | Khóa hành lang, tầng drone, trạng thái scan |
| 4 | `detector.py` | YOLO trả bbox/class, đo FPS CPU |
| 5 | `tracker.py`, `frame_selector.py` | Track + crop 5–8 ảnh tốt |
| 6 | `a4_locator.py` | Tìm giấy A4, trả crop chỉnh phối cảnh |
| 7 | `ocr.py` + normalization | Nhận số 1–99 từ crop thẻ |
| 8 | `temporal_fusion.py` | Multi-frame voting, trạng thái confidence |
| 9 | `floor_estimator.py` + zone matcher | Tầng 2/3/UNKNOWN đúng constraint |
| 10 | `object_registry.py` | Nhiều track thành 1 physical object |
| 11 | `scheduler.py`, `rate_limiter.py`, `ledger.py` | Chống trùng, tối đa 30/60s |
| 12 | `btc_client.py`, `main.py` | Mock API trước, tích hợp live sau |
| 13 | `replay_video.py`, E2E evaluation | Pass test nhiều frame, 10 object, 5 phút |

## 19. Kiểm thử quan trọng trước khi thi

### 19.1. Vision

- [ ] Object không dán giấy, nhưng có dòng `BACK TO SCHOOL`: **không gửi**.
- [ ] Có giấy trắng không số: **không gửi**.
- [ ] Có tờ giấy A4 số `027`: đọc thành `27`.
- [ ] Các số dễ nhầm (`1/7`, `3/8`, `5/6`, `21/27`) phải được đo bằng exact match.
- [ ] Che một phần hoặc lóa: giữ `PENDING`, không kết luận bừa.
- [ ] Cùng object qua nhiều frame: fused number ổn định, không gửi mỗi frame.

### 19.2. Floor & direction

- [ ] Drone floor 3 nhìn tầng 1/2 → object hợp lệ ở tầng 2.
- [ ] Drone floor 5 nhìn tầng 3/4 → object hợp lệ ở tầng 3.
- [ ] Drone floor 4 nhìn tầng 2/3 → xác định từ zone/cross-view, không dựa vào `alt_rel` trực tiếp.
- [ ] Mất/che lan can hoặc đổi pitch/zoom ngoài profile → `UNKNOWN`.
- [ ] Camera ở góc giao hai hành lang hoặc đang chuyển scan → không chốt hướng.

### 19.3. Registry & submission

- [ ] Track ID thay đổi nhưng OCR số và vị trí khớp → chỉ một physical object.
- [ ] Hai object khác nhau tạm đọc cùng số → `CONFLICT`, không merge sai.
- [ ] Gửi payload giống hệt lần thứ hai → bị chặn.
- [ ] Trong mọi cửa sổ 60 giây đều không quá 30 lượt gửi.
- [ ] 30 request trong 30 giây đầu → không gửi thêm cho đến khi quota có chỗ.
- [ ] Request timeout không rõ ACK → ledger ở trạng thái `UNCERTAIN`, không retry mù.
- [ ] Sau restart ứng dụng, registry/ledger vẫn ngăn gửi trùng.
- [ ] Object đã được xác nhận đầy đủ → ưu tiên 1 output, không tự tạo 5 biến thể.

### 19.4. Metrics cần ghi

- Object candidate precision/recall.
- False acceptance rate của object không số.
- A4 tag localization recall.
- OCR exact match từng crop và theo track.
- End-to-end correctness của `(number, class, floor, corridor)`.
- Số object duy nhất tìm thấy trên 10.
- Duplicate physical objects, duplicate payload attempts.
- Số outputs/rolling 60s, số bị BTC từ chối.
- Detector FPS, OCR latency, end-to-end latency p50/p95, RAM, CPU.

## 20. Những giả định cần xác minh với BTC/flight test

1. Quy tắc quota **30 output/phút** chính xác là rolling window hay fixed window? Bộ limiter rolling 60s được chọn vì bảo thủ.
2. BTC có cho phép nhiều submission cho cùng object để lấy điểm cao nhất hay không? Nếu có, object được định danh theo trường nào? Có idempotency key hoặc API xem trạng thái không?
3. Các loại object cần output chính xác là gì? YOLO cần train class nào?
4. Giấy A4 có cùng font, kích thước, màu mực, vị trí dán không? Chỉ có số hay thêm chữ khác?
5. Độ cao thực tế tương ứng drone floor 3/4/5 theo `alt_rel` là bao nhiêu, có thay đổi điểm cất cánh không?
6. Góc nhìn, lens/zoom tại mỗi lượt quét có đủ ổn định để dùng zone tầng 2/3 khi drone ở floor 4 không?
7. Độ trễ video và telemetry có đo được, yaw gimbal là tuyệt đối hay tương đối?

## 21. Tiêu chí hoàn thành MVP

MVP được coi là sẵn sàng cho test bay khi:

- Pipeline video + telemetry + YOLO + ByteTrack + A4 + OCR hoạt động trên CPU laptop.
- Một object xuất hiện nhiều frame chỉ tạo một record hợp nhất.
- Object không có A4 số không được đẩy sang sender.
- Floor 3/4/5 tuân theo constraint; floor 4 không đoán khi thiếu evidence.
- Corridor lock không bị thay đổi do camera lia ngắn khi quét.
- Submission queue và SQLite ledger hoạt động ngay cả khi mất kết nối và restart.
- Replay test 300 giây không vượt 30 output trên bất kỳ 60 giây nào; không gửi payload lặp.

---

**Kết luận:** Tập trung tài nguyên vào nhận diện giấy A4, OCR nhiều frame và quản lý identity/đầu ra. Tầng và hướng tận dụng quy luật môi trường đã khảo sát, tránh thêm model không cần thiết. Mặc định gửi **một kết quả tốt nhất cho mỗi object**; quota 30/phút và 5/object là **giới hạn**, không phải chỉ tiêu phải dùng hết.
