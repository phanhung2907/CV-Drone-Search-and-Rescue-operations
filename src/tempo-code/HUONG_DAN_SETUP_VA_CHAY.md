# Hướng dẫn setup và chạy gói kiểm thử Indoor M4E

## 1. Mở project và cài môi trường

Giải nén gói, mở thư mục chứa `solution.py` trong VS Code và mở terminal PowerShell tại đó. Kiểm tra máy đã có `uv`, rồi cài môi trường từ lockfile:

```powershell
uv --version
uv sync --locked
```

Gói ghim Python 3.12.14 và dùng PyTorch CPU. Lần cài đầu cần mạng nếu máy chưa có Python hoặc các thư viện trong cache. Gói đã kèm YOLO và PaddleOCR trong `models/`. Nếu BTC dùng môi trường Python chung, xem lệnh cài từ `requirements.txt` trong README.

## 2. Kiểm tra model trước khi kết nối BTC

```powershell
uv run --locked solution.py --smoke
uv run --locked python -m unittest -q test_pipeline
```

Smoke test khởi tạo YOLO và OCR với ảnh thử. Khi chạy thành công, terminal hiện `Detector and OCR warmup OK`.

Nếu có bản ghi chuyến bay ở ngoài gói, có thể mở replay. Ví dụ khi `video-bay` nằm cạnh thư mục gói:

```powershell
uv run --locked flight_replay.py ../video-bay/dan --start 60 --duration 20
```

Nhấn Q hoặc Esc để thoát. Replay chỉ hiển thị kết quả tại chỗ.

## 3. Kiểm tra phiên BTC và nguồn video

Dùng token và mã phiên BTC cấp. Các giá trị trong dấu nháy dưới đây là chỗ cần thay:

```powershell
$env:DRONE_TEAM_TOKEN = '<token_BTC_cap>'
$session = '<session_id>'
uv run --locked solution.py --check-btc --session $session --server http://127.0.0.1:20201 --source 'rtsp://127.0.0.1:8554/m4e'
```

Lệnh in trạng thái phiên, thời gian còn lại, tình trạng telemetry và kích thước frame đã giải mã. Lệnh chỉ đọc trạng thái và video, không gửi payload chấm điểm. Nếu RTSP chưa có hình, kiểm tra BTC đã bật luồng camera. Nếu HTTP trả 401 hoặc 403, kiểm tra token và quyền của phiên.

## 4. Cấu hình trước khi gửi chấm điểm

Mở `venue.yaml` và điền các mục sau:

- `profiles` chứa polygon sàn và vùng kiểm tra lan can cho góc nhìn đã hiệu chuẩn. Dùng khóa `"0"` cho tầng G trong polygon. Drone tầng 2 có thể nhìn G và tầng 1.
- `api_floor_map` ánh xạ tầng vật lý sang mã tầng BTC xác nhận. Đặc biệt kiểm tra mã tầng G. Gói tạm để mục này trống.
- `mission` chọn `drone_floor`, `direction` và `profile` khớp đoạn quét. Đặt `state: ACTIVE` khi drone vào đúng tư thế và `TRANSITION` trước khi đổi góc hoặc đổi tầng. Nếu sửa trong lúc chạy, thay file bằng một bản ghi hoàn chỉnh để chương trình không đọc trúng cấu hình đang ghi dở.
- Xác nhận với BTC tên lớp ghế trắng. Gói hiện dùng `chair_white` theo hướng dẫn nộp bài.

## 5. Chạy phiên thử chấm điểm

Khi BTC đã chuyển phiên sang RUNNING, chạy:

```powershell
uv run --locked solution.py --server http://127.0.0.1:20201 --session $session --source 'rtsp://127.0.0.1:8554/m4e' --weights models/best.pt --calibration venue.yaml
```

ACK `pending_review` cho biết server đã nhận gói để chờ duyệt. SQLite và outbox lưu tại `../drone-runtime`. Chương trình dừng phát kết quả khi hết thời gian phiên. Có thể dùng Ctrl+C để dừng từ terminal.

Khi gửi gói tạm, giữ mã nguồn, cấu hình, model và file dependencies. Để token, `.venv`, cache, outbox và dữ liệu bay bên ngoài ZIP.
