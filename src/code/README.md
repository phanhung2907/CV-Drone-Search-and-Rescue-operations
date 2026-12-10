# Indoor M4E — bài nộp chung kết

**Tên đội:** điền tên đăng ký trước khi nộp.

## Mô hình và yêu cầu trước khi chạy

- Đặt YOLO26n custom đã train vào `models/best_detector.pt`. Các class cần có tên `chair_orange`, `chair_white`, `chair_gray`, `backpack`, `fire_extinguisher` tương ứng với các loại đội hỗ trợ. Nếu tên trong model khác, điền `custom-classes.json` ánh xạ ID lớp sang đúng tên BTC. Model COCO có sẵn không đủ để phân loại các mục tiêu này.
- Đặt thư mục inference PaddleOCR `en_PP-OCRv5_mobile_rec` đầy đủ vào `models/en_PP-OCRv5_mobile_rec/`. Mô hình đọc số chạy CPU và nạp từ đĩa. Hướng dẫn starter kit liệt kê Tesseract/RapidOCR, còn giải pháp này dùng PaddleOCR theo pipeline của đội. Xác nhận BTC cho phép backend này và cài PaddleOCR/PaddlePaddle trong môi trường chạy chung trước khi chốt bài.
- Thư mục `venue.yaml` là cấu hình riêng của giải pháp. File hiện tại để trống profile và để trạng thái TRANSITION. Cần hiệu chuẩn trước khi dùng live. Thư mục `models/` hiện chưa có weights.

## Hiệu chuẩn

Trong `venue.yaml`, điền `north_offset` và `yaw_sign` theo thử nghiệm yaw. EAST nhìn về Trống đồng, WEST về Thư viện, NORTH về Thang máy, SOUTH về Nhà vệ sinh. Mỗi khóa trong `profiles` là tên một góc quét đã khảo sát. Cấu trúc mỗi profile:

| Khóa | Giá trị |
|---|---|
| `drone_floor`, `direction` | Tầng drone 3/4/5 và hướng hợp lệ |
| `alt_rel`, `gimbal_pitch`, `zoom_factor` | Tùy chọn, cặp min/max đã đo. Nếu cấu hình thì telemetry phải có trường tương ứng |
| `railing` | Polygon quanh đường lan can tham chiếu, mỗi đỉnh là [x,y] chuẩn hóa 0–1 |
| `railing_angle_deg` | Góc lan can đo trên ảnh resize 480×270, trục y hướng xuống |
| `zones` | Object chứa hai khóa tầng nhìn thấy, ví dụ "2", "3" cho drone tầng 4 |
| `zones.<tầng>.polygon` | Polygon mặt sàn chuẩn hóa, dùng để kiểm tra phần đáy bbox |
| `zones.<tầng>.sample_polygon` | Tùy chọn, polygon lấy mẫu sàn để xác minh màu |
| `zones.<tầng>.hs_histogram` | Bắt buộc nếu có sample_polygon. 48 giá trị histogram OpenCV H/S theo 12×4 bins, dải H 0–180, S 0–256, chuẩn hóa tổng bằng 1 |
| `zones.<tầng>.max_color_distance` | Bắt buộc nếu có sample_polygon. Ngưỡng Bhattacharyya đã đo |
| `zones.<tầng>.texture_range` | Tùy chọn khi có sample_polygon. Khoảng phương sai Laplacian trên vùng sàn đã hiệu chuẩn |

Mỗi đoạn quét đặt `mission` với bốn trường `state`, `drone_floor`, `direction`, `profile`. Đặt TRANSITION trước khi drone đổi góc/tầng và ACTIVE sau khi ổn định. Có thể dùng `--mission <file.json>` để đọc một file điều khiển riêng, cập nhật bằng cách ghi file tạm và thay thế nguyên tử. Lệnh mặc định đọc lại mission từ venue. Profile và ngưỡng nhận dạng nạp lúc khởi động.

Live đọc telemetry từ `GET /api/indoor/{session}/status`, giả định trường `telemetry` chứa `yaw` hoặc `attitude_head` và timestamp Unix ms `t_server`. Starter kit xác nhận endpoint có telemetry, cần xác minh cấu trúc và đồng bộ giờ trên máy BTC. Khi thiếu mẫu, chỉ được chạy thủ công nếu đội chủ động bật `manual_lock_only` và người vận hành khóa đúng đoạn quét. Replay đọc mẫu mới nhất theo `time_offset_s` từ video và chỉ ghi kết quả ra màn hình.

## Chạy thử bằng uv

Trong thư mục bài làm, dùng Python 3.11 làm phiên bản mục tiêu:

```powershell
uv sync --python 3.11
uv run python -m unittest -v test_pipeline
uv run solution.py --smoke
uv run solution.py --offline --source ..\starter-kit-indoor\sample_data\sample_flight_atrium.mp4 --telemetry ..\starter-kit-indoor\sample_data\sample_telemetry.json
```

Nếu starter kit chỉ có JSON telemetry, cần tạo MP4 từ bản ghi tương ứng theo tài liệu BTC. Dữ liệu test để ngoài thư mục bài nộp.

## Chạy tại BTC

BTC cấp session và thiết lập biến môi trường `DRONE_TEAM_TOKEN` trước khi khởi chạy. Kiểm tra trước rằng Python của BTC đã có các thư viện trong `pyproject.toml`.

```powershell
uv run --no-project --python C:\Workspace\thi-dau\.venv-indoor\Scripts\python.exe solution.py --server http://127.0.0.1:20201 --session <session_id> --source "rtsp://127.0.0.1:8554/m4e" --weights models/best_detector.pt --calibration venue.yaml
```

Code giữ một kết quả có đồng thuận cho mỗi số trong phiên. Dùng giới hạn trượt 30 bản tin NEW trong 61 giây (có 1 giây đệm). Client kit retry lỗi kết nối bằng đúng ID và nội dung. SQLite và gói outbox nằm ở `../drone-runtime`. Khi kết quả gửi chưa rõ, code giữ gói để đối chiếu và không phát lại với ID mới. Đồng hồ BTC quyết định hạn nhận. Bài làm không gọi endpoint kết thúc lượt.

## Đóng gói

Sau khi chạy smoke và replay đạt, kiểm tra `models/` không quá 150 MB. Giữ các module Python, client BTC, README, cấu hình, dự án uv và weights. Để `.venv`, cache, token, log/outbox, dữ liệu mẫu và bản ghi ở ngoài ZIP. Không kèm `sample_data/`, installer, `.exe` hoặc `.bat`. Theo cây thư mục của BTC, dùng tên `<ten_doi>_submission` cho thư mục gốc bên trong ZIP và `<ten_doi>_submission.zip` cho tên tệp. Tải lên thư mục Drive BTC cấp trước giờ thi ít nhất 30 phút.

## Test bằng camera điện thoại qua USB

Cắm cáp USB-C **có truyền dữ liệu** và chọn **Webcam** trong tùy chọn USB trên điện thoại nếu máy hỗ trợ. Kiểm tra Windows Camera đã thấy hình từ điện thoại, rồi đóng Windows Camera để giải phóng thiết bị. Script cần điện thoại được Windows nhận như webcam. [Ví dụ cách bật Webcam trên Google Pixel](https://support.google.com/pixelcamera/answer/14274129).

Từ thư mục `code`, mở thử camera trước khi nạp model:

```powershell
uv run phone_camera.py --camera 1 --preview-only
```

Nếu đang mở nhầm camera laptop hoặc không thấy hình, thử `--camera 0`, `--camera 2` hoặc thêm `--backend msmf`.

Chạy đủ ba bước với trọng số YOLO26n custom đã đặt ở `models/best_detector.pt` và thư mục trọng số OCR đã nêu ở trên:

```powershell
uv run phone_camera.py --camera 1
```

Nếu chỉ có trọng số YOLO26n COCO và muốn thử với lớp ghế/balo tổng quát, đặt file tại `models/yolo26n.pt` và chạy:

```powershell
uv run phone_camera.py --camera 1 --weights models/yolo26n.pt --all-classes
```

Detection mặc định chạy ở `imgsz=640`; bước tìm A4 dùng crop ở độ phân giải camera. Cửa sổ chính hiển thị bbox, lớp, trạng thái A4 và kết quả OCR gần nhất theo track. Cửa sổ phụ hiển thị crop A4 vừa đưa vào OCR. OCR xử lý tối đa khoảng 2 crop/giây và kết quả hiển thị là kết quả từng crop để debug. Chế độ này không gán tầng/hướng, không cần `venue.yaml`, không đọc telemetry và không gửi server. Nhấn **Q** hoặc **Esc** để thoát.

### Cấu hình chung

Hai luồng dùng `venue.yaml`. Mục `detector` chỉnh `weights`, `ocr_model`, `class_map` và `imgsz` (mặc định 640). Các đường dẫn trong JSON tính từ thư mục chứa file JSON. Tham số CLI ghi đè cấu hình. Để chọn file khác, dùng `--calibration` cho `solution.py` và `--config` cho `phone_camera.py`. Các trường `mission`, `profiles`, `north_offset` và `yaw_sign` điều khiển tầng/hướng của luồng thi đấu. Luồng USB chỉ dùng mục `detector`.

Checkpoint `../model/best_roboflow_fast.pt` là YOLO26n với `train_args.imgsz=1280`, gồm 10 lớp SAR như `person` và `rescue_backpack`. Checkpoint này thiếu các lớp ghế và bình chữa cháy. Giữ trọng số detector Indoor riêng cho bài nộp.
## Replay video chuyến bay

```powershell
uv run flight_replay.py ../video-bay/dinh
```

Dùng tương tự với thư mục `dan`. Replay đọc trực tiếp các đoạn TS theo segments.csv, đồng bộ OSD của drone theo clock.t0 trong manifest và dùng elevation làm độ cao tương đối. Q/Esc để thoát. Replay chạy cục bộ, không gửi BTC. Bbox có lớp, số OCR thô hoặc đã bỏ phiếu, tầng object và hướng. Dòng trên cùng hiển thị tầng drone và các tầng có thể nhìn thấy.

Hai MP4 có track hình. Để đọc độ cao/yaw theo thời gian, cung cấp JSON từ đúng chuyến bằng `--telemetry <file.json>`, gồm các mẫu có `time_offset_s`, `alt_rel` và `yaw` (hoặc `attitude_head`). Có thể chỉnh `--telemetry-offset` theo công thức thời gian đọc log = thời gian video + offset. Với đoạn đã biết tư thế, dùng `--start`, `--duration`, `--altitude` và `--yaw` để test. Khi không có dữ liệu, hiện UNKNOWN.

### Cấu hình sân

`venue.yaml` dùng tầng nội bộ 0 = G. Các ngưỡng tầng drone lần lượt là 5 m, 8,5 m, 12,5 m và 15 m. Drone tầng 2 quan sát G/1. Mặc định kế thừa quy tắc nhìn hai tầng dưới cho tầng 3 (1/2) và tầng 4 (2/3), cần đối chiếu sân. Tầng object lấy từ polygon và kiểm tra lan can theo profile, độc lập với tầng drone. Dùng tên profile dạng `2_WEST` hoặc truyền `--profile`. Để trống profile thì vẫn detect/OCR nhưng tầng object hiện UNKNOWN. Polygon của G đặt dưới khóa `"0"`.

Tâm hướng Bắc 348,75° được lấy bằng cách quy bốn mốc đo về tâm Bắc rồi lấy trung bình. Các cung lấy đầu, bỏ cuối:

| Hướng | Mốc | Khoảng yaw |
|---|---|---|
| NORTH | Thang máy | [303,75°, 360°) và [0°, 33,75°) |
| EAST | Cửa ra vào | [33,75°, 123,75°) |
| SOUTH | Nhà vệ sinh | [123,75°, 213,75°) |
| WEST | Sân khấu | [213,75°, 303,75°) |

Điền `api_floor_map` bằng mã tầng BTC xác nhận trước khi chạy live, đặc biệt cho tầng G. Replay dùng nhãn tầng vật lý và không cần ánh xạ này.

Video → chọn frame theo timestamp → YOLO26n 640 và ByteTrack → crop object từ ảnh gốc → kiểm tra A4 và OCR → ghép hướng yaw và tầng object từ polygon → bỏ phiếu nhiều frame → hiển thị. Ở luồng thi, kết quả đủ bằng chứng đi qua dedup, quota và outbox trước khi gửi.
