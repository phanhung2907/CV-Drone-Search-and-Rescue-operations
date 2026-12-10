# Bài nộp Chung kết Indoor M4E, AI Drone Challenge FA26

**Tên đội:** `<TEN_DOI>`

## Lệnh chạy

Lệnh chuẩn của BTC, không cần tham số thêm. Token lấy từ biến môi trường `DRONE_TEAM_TOKEN`.

```powershell
uv run --no-project --python C:\Workspace\thi-dau\.venv-indoor\Scripts\python.exe `
   solution.py --server http://127.0.0.1:20201 `
               --session <session_id_cua_doi> `
               --source "rtsp://127.0.0.1:8554/m4e" `
               --weights models/best_detector.pt `
               --calibration venue.json
```

Chạy thử 1 ảnh, không cần server: `solution.py --source frame.jpg`

## Mô hình

| Tệp | Vai trò |
|---|---|
| `models/best_detector.pt` | YOLO26n, ảnh vào 640: 5 loại mục tiêu và tờ số A4 |
| `models/ocr/tagnet.pt`, `models/ocr/tagnet99.pt` | Hai mạng đọc số 1–99 từ ảnh cắt tờ số, lấy trung bình (PyTorch CPU) |

Chỉ cần `requirements.txt` và `requirements-baseline.txt` của kit. Không tải gì khi chạy, mọi đường dẫn đều tương đối. `lap.py` thay thế gói `lap` để ByteTrack chạy không cần cài thêm.

## Cách hoạt động

Frame mới nhất → YOLO → ByteTrack → gắn tờ số vào vật (vật không có số là bẫy, không nộp) → đọc số trên các ảnh cắt nét nhất và bỏ phiếu → tầng từ laser, nền sàn và kích thước vật theo telemetry → hướng từ `attitude_head` (Bắc = thang máy) → nộp qua `indoor_client.py`, không sửa đổi. Outbox được lưu trước khi gửi và có xử lý `429 Retry-After`.

Chương trình không tự bấm kết thúc sớm. Tệp `outbox/status_first.json` lưu phản hồi `/status` đầu tiên để đối chiếu.

## Telemetry live từ PA2

Khi chạy với `--server`, chương trình lấy mẫu từ trường `telemetry` trong
`GET /api/indoor/{session_id}/status`. Mốc thời gian của mẫu là `t_server`
(mili giây), dùng chung đồng hồ với máy chạy để ghép với frame RTSP.
Chương trình đọc `lat`, `lon`, `alt_rel`, `yaw`, `gimbal_pitch` và
`zoom_factor` theo tên trường BTC công bố. Nguồn có thể là `drc_10hz`
hoặc `osd_0.5hz`. Telemetry JSON qua `--telemetry` dành cho replay offline.

## Chọn chiến thuật xác định tầng và hướng

Mặc định cả hai chọn `old`. Đổi từng tùy chọn bằng CLI hoặc trong `scan_strategy` của `venue.json`. CLI ưu tiên hơn JSON.

| Tùy chọn | `old` | `new` |
|---|---|---|
| `--floor-strategy` | Laser, terrazzo và hình học camera | Độ cao drone, kiểm tra lan can, ba điểm đáy bbox trong polygon sàn |
| `--direction-strategy` | Heading kết hợp vị trí tương đối ở tầng thấp hoặc góc sảnh | Bốn cung yaw 90°, tâm Bắc 348,75° |

Replay video với cả hai chiến thuật mới:

```powershell
python solution.py --source flight.mp4 --telemetry sample_telemetry.json --calibration venue.json --floor-strategy new --direction-strategy new --show
```

Với tầng mới, điền `scan_strategy.profiles` theo từng tư thế quét. Mỗi profile có `drone_floor`, `direction`, `railing` (polygon vùng tìm lan can), `railing_angle_deg` (góc trên ảnh 480×270) và `zones` (theo mã tầng vật lý, mỗi vùng có `polygon`). Tọa độ polygon chuẩn hóa từ 0 đến 1. Có thể thêm khoảng `alt_rel`, `gimbal_pitch`, `zoom_factor` cho profile. Mỗi zone có thể dùng thêm `sample_polygon`, `hs_histogram` (12×4), `max_color_distance` và `texture_range` tùy chọn để kiểm tra mẫu sàn.

Điền `api_floor_map` để ánh xạ tầng vật lý sang mã nộp từ 1 đến 5. Mã vật lý `0` là G. Cấu hình kèm theo để trống polygon và ánh xạ vì cần đo tại sân. Nếu chưa đủ bằng chứng, màn hình `--show` đánh dấu `UNKNOWN` và mục tiêu chờ khung hình hợp lệ.

Đặt mission thành `ACTIVE` với `drone_floor`, `direction` và tên `profile` khớp telemetry. Khi đổi tư thế quét, chuyển mission sang `TRANSITION`. Dùng `--scan-mission mission.json` nếu muốn cập nhật mission trong lúc chạy. Tệp này được đọc lại mỗi frame và ưu tiên hơn mission trong `venue.json`. Live dùng `telemetry.t_server` từ phản hồi trạng thái, offline dùng thời điểm mẫu trong tệp telemetry. Mẫu quá 4 giây bị loại theo mặc định. Tùy chọn chỉ đổi hướng sang `new` dùng yaw với cùng giới hạn tuổi mẫu.
