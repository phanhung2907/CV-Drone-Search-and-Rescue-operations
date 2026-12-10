# Indoor M4E — gói kiểm thử tạm cho BTC

**Tên đội:** Điền theo tên đăng ký khi gửi gói.

## Cài và kiểm thử

```powershell
uv sync --locked
uv run --locked solution.py --smoke
uv run --locked python -m unittest -q test_pipeline
```

`pyproject.toml`, `uv.lock` và `.python-version` khóa môi trường kiểm thử Python 3.12.14 với PyTorch CPU. `requirements.txt` và `requirement.txt` là hai tên của cùng bản xuất từ lockfile. Nếu BTC cài vào venv chung bằng danh sách requirements, chỉ định thêm index PyTorch CPU:

```powershell
uv pip install --python C:\Workspace\thi-dau\.venv-indoor\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

Dùng `uv sync --locked` nếu BTC muốn tạo môi trường riêng cho gói.

## Kiểm tra kết nối BTC

Đặt biến môi trường `DRONE_TEAM_TOKEN` theo token BTC cấp và thay `<session_id>` bằng phiên test:

```powershell
uv run --locked solution.py --check-btc --server http://127.0.0.1:20201 --session "<session_id>" --source "rtsp://127.0.0.1:8554/m4e"
```

Lệnh này chỉ gọi status và đọc một frame. Để kiểm thử offline với dữ liệu bay có sẵn bên ngoài gói, chạy `uv run --locked flight_replay.py <thu_muc_ban_ghi>`. Cửa sổ hiển thị bbox, nhãn, OCR, tầng và hướng. Có thể thêm `--start 60 --duration 20`.

## Chạy phiên thử chấm điểm

Trước khi chạy live, điền `profiles` và `api_floor_map` trong `venue.yaml`, rồi chọn mission ACTIVE cho profile đã hiệu chuẩn. Hai phần này đang để trống chờ hiệu chuẩn sân và mã tầng BTC xác nhận. Kiểm tra tên lớp ghế trắng với BTC vì hướng dẫn nộp ghi `chair_white` còn README giao thức cũ ghi `chair_blue`. Gói hiện giữ `chair_white` theo hướng dẫn nộp.

```powershell
uv run --locked solution.py --server http://127.0.0.1:20201 --session "<session_id>" --source "rtsp://127.0.0.1:8554/m4e" --weights models/best.pt --calibration venue.yaml
```

Nếu BTC dùng venv chung đã cài dependencies, thay `uv run --locked` bằng `uv run --no-project --python C:\Workspace\thi-dau\.venv-indoor\Scripts\python.exe`.

Pipeline dùng YOLO26n 640, ByteTrack, crop ảnh gốc, OpenCV kiểm tra giấy A4 và lan can, PaddleOCR, yaw chia bốn cung 90°, tầng drone theo độ cao và tầng vật theo polygon sàn. Drone tầng 2 có thể nhìn G và 1. Chỉ gửi khi đủ phiếu từ nhiều frame và đủ thông tin tầng/hướng. Mỗi số gửi một gói mới mặc định, quota cục bộ 30 gói mới trong 61 giây. SQLite và outbox lưu ngoài thư mục gói tại `../drone-runtime`. Client BTC gốc gửi JPEG nguyên khung cùng metadata và năm trường chấm, dùng đúng ID cho retry. Luồng thi dùng đồng hồ từ status, không tự đóng lượt.

## Đóng gói

Đổi tên thư mục gốc thành `<ten_doi>_submission` và nén thành `<ten_doi>_submission.zip`. Gói chứa weights detector và OCR. Nếu đã chạy thử, loại `.venv`, cache và log khỏi ZIP. Dữ liệu bay thật và `sample_data` để bên ngoài gói.
