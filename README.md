# Final Drone — Indoor M4E

Dự án nhận diện vật thể và đọc số trong video drone bay trong nhà. Pipeline dùng YOLO để phát hiện đối tượng, OCR để đọc số, kết hợp telemetry và cấu hình khu vực để xác định tầng, hướng và gửi kết quả tới API của ban tổ chức. Dự án cũng có công cụ huấn luyện và các phiên bản bài nộp thử nghiệm.

## Cấu trúc

- `src/code/`: pipeline Python, thử camera, xử lý video và cấu hình `venue.yaml`.
- `src/pa2-local/`: máy chủ mô phỏng API và kiểm thử.
- `src/starter-kit-indoor/`: starter kit, tài liệu và ví dụ.
- `src/offline-flight/`, `src/tempo-code/`, `src/Drone/`: công cụ và các phiên bản phát triển trước đây. `src/Drone/` là bản lưu lịch sử gồm nhiều loại nội dung, đường dẫn cũ có thể cần chỉnh.
- `models/code-train-model/`: mã và cấu hình huấn luyện YOLO; `models/train-model/` chứa kết quả huấn luyện cục bộ.
- `submissions/`: các phiên bản bài nộp, giữ riêng để không ghi đè.
- `data/`: dữ liệu, video, ảnh và file nén cục bộ; không được đưa vào Git.
- `docs/`: tài liệu, kế hoạch và báo cáo.

Các thư mục con vẫn có thể chứa dữ liệu và weights phục vụ riêng từng phiên bản. Những tệp này được giữ trên máy nhưng bị Git bỏ qua. Đường dẫn trong tài liệu cũ có thể chưa được cập nhật sau khi gom thư mục.

## Chuẩn bị môi trường

Cần Windows, Python 3.11 và [uv](https://docs.astral.sh/uv/). Lệnh dưới đây chạy từ thư mục gốc của dự án trong PowerShell:

```powershell
cd src/code
uv sync --python 3.11
uv run python -m unittest -v test_pipeline
```

Nếu môi trường `.venv` cũ không chạy sau khi chuyển thư mục, đổi tên hoặc xóa riêng `.venv` trong `src/code/` rồi chạy lại `uv sync --python 3.11`. Cài đặt các thư viện lần đầu cần kết nối mạng. Các môi trường ảo và cache không nằm trong Git.

## Chạy thử camera

Từ `src/code/`, thử kết nối camera trước:

```powershell
uv run python phone_camera.py --camera 0 --preview-only
```

Đổi `--camera 0` thành `1` hoặc chỉ số khác nếu dùng điện thoại/webcam. Nhấn Q hoặc Esc để thoát. Để chạy nhận diện và OCR:

```powershell
uv run python phone_camera.py --camera 0
```

Theo `venue.yaml` hiện tại, cần đặt trọng số detector tại `src/code/models/best.pt` và mô hình PaddleOCR tại `src/code/models/en_PP-OCRv5_mobile_rec/`. Khi cần ánh xạ ID lớp, cung cấp `src/code/custom-classes.json` phù hợp với model. Các model và JSON được giữ cục bộ, không nằm trong Git; sau khi clone phải tự chuẩn bị lại. Model phải có các lớp phù hợp bài toán.

## Chạy pipeline thi đấu

Cần API và session hợp lệ, nguồn RTSP, trọng số, mô hình OCR và cấu hình `venue.yaml` đã hiệu chuẩn. Thiết lập token trong phiên terminal, không ghi token vào mã nguồn:

```powershell
$env:DRONE_TEAM_TOKEN = '<token-do-ban-to-chuc-cap>'
uv run python solution.py --server http://127.0.0.1:20201 --session <session_id> --source 'rtsp://127.0.0.1:8554/m4e' --calibration venue.yaml
```

Thay các giá trị mẫu bằng thông tin thực tế. Cấu hình hiện tại có `profiles: {}` và cần hiệu chuẩn trước khi chạy live. Xem thêm `src/code/README.md` về telemetry, hiệu chuẩn và các tham số. Một số ví dụ đường dẫn trong tài liệu đó thuộc cấu trúc cũ.

## Huấn luyện YOLO

```powershell
cd models/code-train-model
uv sync
uv run python train.py --check
uv run python train.py
```

Cần GPU NVIDIA, CUDA phù hợp và dataset YOLO có tập train/validation. Cấu hình trong `train.toml` trỏ tới `../../data/datav1/data.yaml`; kiểm tra đường dẫn dataset và các tham số trước khi chạy. Kết quả được lưu dưới `models/train-model/model/`. Dataset và weights không được theo dõi bởi Git.

## Git local

Repository chỉ được khởi tạo trên máy, chưa cấu hình remote. `.gitignore` loại dữ liệu, trọng số, ảnh, video, JSON, file nén, môi trường ảo, cache và các file nhạy cảm thường gặp. Vì JSON bị bỏ qua theo yêu cầu, các bản sao cần tự cung cấp lại JSON cấu hình và telemetry; đừng đưa token hoặc thông tin riêng vào các file được theo dõi.
