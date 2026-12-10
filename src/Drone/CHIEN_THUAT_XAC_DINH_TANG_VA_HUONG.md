# Chiến thuật xác định tầng và hướng — Indoor M4E

## 1. Dùng độ cao để xác định tầng drone

Replay ghép thời gian từng đoạn video với OSD của drone theo đồng hồ trong manifest. Dùng `elevation` từ bản ghi làm `alt_rel`. Khi chạy live, lấy `alt_rel` từ telemetry của phiên. Các ngưỡng dưới đây áp dụng với mốc độ cao tương đối đã đo tại sân.

| Độ cao drone | Tầng drone | Tầng object có thể quan sát |
|---|---|---|
| Dưới 5 m | G | Chưa cấu hình |
| Từ 5 đến dưới 8,5 m | 1 | Chỉ G |
| Từ 8,5 đến dưới 12,5 m | 2 | G và 1 |
| Từ 12,5 đến dưới 15 m | 3 | 1 và 2 |
| Từ 15 m trở lên | 4 | 2 và 3 |

G được biểu diễn bằng 0 trong cấu hình nội bộ. Drone tầng 1 chỉ nhìn được G, còn drone tầng 2 nhìn được cả G và tầng 1. Bản YAML hiện dùng ở cuối file chưa khai báo cặp nhìn từ tầng 1. Cặp tầng của drone tầng 3 và 4 kế thừa quy tắc nhìn hai tầng bên dưới. Các cặp này chỉnh được trong `visible_floors`.

## 2. Dùng lan can và vùng sàn để xác định tầng object

1. Chọn profile đã hiệu chuẩn cho tầng drone và hướng quét. Profile chứa vùng tìm lan can và polygon sàn cho các tầng có thể nhìn thấy.
2. OpenCV dùng Canny và Hough để kiểm tra đường lan can trong vùng tham chiếu. Profile có thể thêm histogram màu HSV và khoảng phương sai Laplacian của mẫu sàn để kiểm tra vùng sàn.
3. Với mỗi bbox, lấy ba điểm ở phần đáy. Gán tầng khi cả ba nằm trong đúng một polygon. Ví dụ ở drone tầng 2, bbox có thể nhận G hoặc 1 ngay trong cùng một frame.
4. Khi chưa có profile phù hợp, lan can lệch hoặc các điểm đáy không thuộc duy nhất một vùng sàn, replay hiển thị `UNKNOWN`. Luồng chấm điểm chờ thêm bằng chứng.

## 3. Chuẩn hóa yaw thành bốn hướng

Các mốc đo gồm thang máy 350°, cửa ra vào 78°, nhà vệ sinh 170° và sân khấu 257°. Quy về tâm Bắc lần lượt được 350°, 348°, 350° và 347°. Trung bình là 348,75°. Dùng tâm này để chia vòng tròn thành bốn cung 90°. Yaw âm được quy về vòng 0–360°.

| Hướng gửi | Mốc sân | Tâm sau hiệu chỉnh | Khoảng yaw lấy đầu, bỏ cuối |
|---|---|---|---|
| NORTH | Thang máy | 348,75° | [303,75°, 360°) và [0°, 33,75°) |
| EAST | Cửa ra vào | 78,75° | [33,75°, 123,75°) |
| SOUTH | Nhà vệ sinh | 168,75° | [123,75°, 213,75°) |
| WEST | Sân khấu | 258,75° | [213,75°, 303,75°) |

Với `yaw_sign: 1`, công thức tính góc theo tâm Bắc là `a = (yaw - 348.75) mod 360`. Chỉ số hướng là `floor((a + 45) / 90) mod 4`, tra theo thứ tự NORTH, EAST, SOUTH, WEST. Cấu hình hiện đặt `yaw_deadband_deg: 0`, nên mỗi góc có đúng một hướng. Ví dụ yaw 257° thuộc WEST.

## 4. Áp dụng trong lượt quét

Luồng live yêu cầu mission ACTIVE, tầng và hướng từ telemetry khớp mission, cùng profile đã hiệu chuẩn. Mẫu telemetry quá 4 giây không được dùng để xác nhận. Chuyển mission sang TRANSITION khi đổi tư thế quét. Các frame hợp lệ được dùng để bỏ phiếu theo bộ loại vật, số OCR, tầng vật và hướng.

`profiles` và `api_floor_map` hiện còn trống. Cần hiệu chuẩn polygon trước khi replay hiển thị tầng của từng vật. Trước khi gửi BTC, cần điền thêm ánh xạ từ tầng vật lý sang mã tầng chấm, đặc biệt với tầng G.

## 5. Bản sao cấu hình hiện dùng

```yaml
detector:
  weights: models/best.pt
  ocr_model: models/en_PP-OCRv5_mobile_rec
  class_map: custom-classes.json
  imgsz: 640
mission:
  state: TRANSITION
  drone_floor: null
  direction: null
  profile: null
north_offset: 348.75
yaw_sign: 1
manual_lock_only: false
telemetry_max_age_s: 4
profiles: {}
yaw_deadband_deg: 0
drone_floor_min_m:
  '1': 5
  '2': 8.5
  '3': 12.5
  '4': 15
visible_floors:
  '2':
  - 0
  - 1
  '3':
  - 1
  - 2
  '4':
  - 2
  - 3
direction_landmarks:
  NORTH: Thang may
  EAST: Cua ra vao
  SOUTH: Nha ve sinh
  WEST: San khau
api_floor_map: {}
```
