# Giả lập PA2 và kiểm tra gói nộp Indoor M4E

Server chạy trên máy cục bộ, mô phỏng hợp đồng API trong starter kit và định dạng telemetry PA2 của BTC. Nó kiểm tra payload, lưu ảnh và trả ACK `pending_review`. ACK xác nhận đã nhận gói. Việc chấm đúng vật, số, tầng và hướng thuộc hệ thống BTC.

## Chạy thử nhanh API

Dùng Python CPU đã có. Lệnh này tự mở server tạm, dùng đúng HTTP client của `submission_2` để gửi một gói JPEG mẫu, rồi kiểm tra ACK, ảnh đã lưu và các lỗi HTTP. Không cần camera.

```powershell
$python = 'E:\final-drone\offline-flight\.venv\Scripts\python.exe'
& $python -B 'D:\server\smoke_test.py'
```

## Chạy với solution.py và RTSP

Mở PowerShell thứ nhất và chạy server. Cổng 20201 là cổng mẫu trong starter kit. Nếu cổng đã có dịch vụ khác, đổi `--port` và URL bên client cho khớp.

```powershell
$python = 'E:\final-drone\offline-flight\.venv\Scripts\python.exe'
$env:DRONE_TEAM_TOKEN = 'test-token'
& $python -B 'D:\server\pa2_server.py' --port 20201 --session test-session
```

Mở PowerShell thứ hai, đặt cùng token và trỏ tới nguồn RTSP đã có. Server giả lập chỉ cung cấp API và telemetry. Camera hoặc dịch vụ phát RTSP cần chạy riêng. Lượt mặc định dài 300 giây tính từ lần gọi `/status` hợp lệ đầu tiên. Khởi động lại server để bắt đầu lượt mới.

```powershell
Set-Location 'D:\submission_2'
$python = 'E:\final-drone\offline-flight\.venv\Scripts\python.exe'
$env:DRONE_TEAM_TOKEN = 'test-token'
& $python -B solution.py --server 'http://127.0.0.1:20201' --session test-session `
    --source 'rtsp://127.0.0.1:8554/m4e' --weights models/best_detector.pt `
    --calibration venue.json --device cpu --outbox outbox-local
```

Mặc định server phát giá trị telemetry mô phỏng với timestamp hiện tại. Để thử với dữ liệu bay đã chuyển đổi, thêm `--telemetry 'D:\Drone\replay\dan\offline-output\sample_telemetry.json'` vào lệnh **server**. Phát video RTSP tương ứng cùng mốc đầu với lần gọi `/status` đầu tiên để ghép gần đúng theo thời gian. Mẫu replay cũ giữ nguyên thời điểm và sẽ hết hạn nếu không còn mẫu mới.

Xem số gói server đã nhận bằng `Invoke-RestMethod 'http://127.0.0.1:20201/stats'`. Server in đường dẫn thư mục kết quả lúc khởi động. Trong `D:\server\received\<lượt>\`, mở `received.jsonl` và các ảnh JPEG. Bên client, xem `outbox-local\sent.jsonl` và đối chiếu `submission_id` giữa hai log.

## Điều kiện để có gói và cách chẩn đoán

| Dấu hiệu | Nguyên nhân và cách kiểm tra |
|---|---|
| Chương trình không chạy hoặc không có frame | Máy BTC gọi `solution.py`. Kiểm tra thư mục làm việc, trọng số, thư viện, URL RTSP, quyền truy cập và nguồn hình. Dùng `--show` khi thử tại máy có giao diện. |
| Có frame, có telemetry, nhưng bản cũ luôn báo `0 targets, 0 sent` | Lỗi đã tái hiện. Tầng mới bật trong khi `profiles` và `api_floor_map` trống, mission ở `TRANSITION`. Bản cũ bỏ vật trước khi tạo track. `submission_2` vẫn theo dõi vật, dùng hình học khi có pose hợp lệ và ưu tiên polygon khi xác nhận được tầng. |
| Có vật nhưng không có cặp tag | Kiểm tra detector có thấy tờ A4, confidence, ID của ByteTrack và vị trí tag so với bbox vật. Vật không ghép được tag sẽ chưa được nộp. Nếu OCR chưa đủ chắc, policy còn đợi đủ lượt thấy tag và đủ thời gian trước khi dùng số dự phòng. |
| Có cặp tag nhưng bản cũ không có ảnh minh chứng | Bản cũ lưu ảnh cùng bước OCR, nên tag quá nhỏ hoặc hàng đợi OCR đầy có thể chặn ảnh đầu tiên. `submission_2` lưu ảnh toàn frame ngay khi ghép được tag. |
| Có mục tiêu, thiếu tầng hoặc hướng | Kiểm tra `telemetry.t_server` theo mili giây, đồng hồ máy chạy, trường `alt_rel`, `yaw` và `gimbal_pitch`. Với tầng mới, kiểm tra mission `ACTIVE`, profile đúng tầng và hướng, lan can, polygon và `api_floor_map`. Nếu cả hai cách chưa có tầng hợp lệ hoặc thiếu hướng, pipeline chờ thêm bằng chứng. |
| Có mục tiêu nhưng chưa tạo gói | Kiểm tra JPEG, bbox nguyên khung, chính sách chống gửi trùng, giới hạn số lần gửi mỗi vật và thời hạn phiên. Kiểm tra quyền ghi và dung lượng ổ đĩa cho outbox. |
| Có JSON outbox nhưng không có ACK | Mở `sent.jsonl`. `401` thường do token, `404` do URL hoặc mã phiên, `400` do trường payload, bbox hoặc JPEG, `413` do body quá lớn. Kiểm tra timeout, mạng và cổng nếu không có phản hồi. Tài liệu starter kit có chỗ liệt kê `chair_blue`, chỗ khác dùng `chair_white`. Server giả lập chấp nhận cả hai để thử tương thích. |
| `409`, `410` hoặc `429` | Trên bản giả lập, `409` là dùng lại ID với nội dung khác, `410` là phiên chưa bắt đầu hoặc đã đóng, `429` là vượt hạn mức. Retry gói cũ phải giữ nguyên ID và payload. Mô hình hạn mức mặc định là 30 gói mới, sau đó chờ `Retry-After` 15 giây. |
| Có HTTP 200 nhưng `sent` vẫn bằng 0 | Client chỉ tăng bộ đếm nếu ACK có đúng `submission_id`, trạng thái `pending_review` và `received_at_ms` kiểu số nguyên. Đối chiếu log server để biết server đã lưu gói hay chưa. |

Payload chuẩn gồm `session_id`, `submission_id`, `target_id`, `frame_id`, `captured_at_ms`, loại vật, số 1–99, tầng 1–5, một trong bốn hướng, bbox nguyên khung, kích thước ảnh và JPEG Base64. Gói thành công có thể xem ở cả outbox và log server.
