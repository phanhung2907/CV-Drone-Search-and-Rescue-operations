# Chạy hai chiến thuật xác định tầng

Các lệnh bên dưới chạy trong PowerShell. Cả hai chiến thuật đều dùng cách xác định hướng của bản ZIP backup. Tùy chọn `--floor-strategy` ưu tiên hơn `scan_strategy.floor` trong `venue.json`.

## Chuẩn bị

Chạy khối này một lần trong cửa sổ PowerShell. Đổi `$telemetry` thành đường dẫn tệp telemetry JSON đã đồng bộ với video. Tệp phải chứa một mảng mẫu có `time_offset_s` tính từ đầu video. Các tệp `telemetry.jsonl` ghi trực tiếp từ drone cần chuyển sang định dạng đó trước khi dùng.

```powershell
Set-Location 'E:\final-drone\drone-submission-build'
$python = 'E:\final-drone\code\.venv\Scripts\python.exe'
$video = 'E:\final-drone\video-bay\dan.mp4'
$telemetry = 'C:\duong-dan\sample_telemetry.json'
```

## Chiến thuật tầng cũ

Dùng laser, nền terrazzo và hình học camera.

```powershell
& $python solution.py --source $video --telemetry $telemetry `
    --weights models/best_detector.pt --calibration venue.json `
    --floor-strategy old --outbox outbox-old --show
```

## Chiến thuật tầng mới

Dùng độ cao drone, lan can và polygon sàn. Trước khi chạy, điền `scan_strategy.profiles` và `scan_strategy.api_floor_map` trong `venue.json`, rồi đặt `scan_strategy.mission` thành `ACTIVE` với tầng drone, hướng quét và tên profile khớp với đoạn video. Nếu cần đổi mission trong lúc chạy, thêm `--scan-mission "C:\duong-dan\mission.json"`. Xem [README](README.md#chọn-chiến-thuật-xác-định-tầng) để biết các trường cần hiệu chuẩn.

```powershell
& $python solution.py --source $video --telemetry $telemetry `
    --weights models/best_detector.pt --calibration venue.json `
    --floor-strategy new --outbox outbox-new --show
```

Nếu thiếu hiệu chuẩn hoặc telemetry không khớp với mission, màn hình hiển thị `UNKNOWN`. Sau mỗi lượt, xem `outbox-old/targets.json` hoặc `outbox-new/targets.json` để đối chiếu.

## Chạy live

Đặt biến môi trường `DRONE_TEAM_TOKEN` cho cửa sổ PowerShell hiện tại và thay `<session_id>` bằng mã phiên thật. Hai dòng dưới đây là hai lệnh riêng, chọn một lệnh cho lượt chạy. Với tầng mới, chuẩn bị profile, ánh xạ tầng và mission như phần trên.

```powershell
# Tầng cũ
& $python solution.py --server http://127.0.0.1:20201 --session '<session_id>' `
    --source 'rtsp://127.0.0.1:8554/m4e' --weights models/best_detector.pt `
    --calibration venue.json --floor-strategy old --outbox outbox-live-old

# Tầng mới
& $python solution.py --server http://127.0.0.1:20201 --session '<session_id>' `
    --source 'rtsp://127.0.0.1:8554/m4e' --weights models/best_detector.pt `
    --calibration venue.json --floor-strategy new --outbox outbox-live-new
```
