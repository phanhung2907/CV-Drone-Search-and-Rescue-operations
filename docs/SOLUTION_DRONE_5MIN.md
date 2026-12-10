# Giải pháp nhận dạng 10 object trong chuyến bay 5 phút

## Sơ đồ pipeline

### Khóa đoạn quét

```mermaid
flowchart TD
    A["TRANSITION / PAUSED"] --> B["Chọn cứng tầng drone và tra cặp tầng quan sát"]
    B --> C{"Drone ổn định, yaw và góc camera hợp lệ?"}
    C -->|Chưa| A
    C -->|Có| D["SWEEP_ACTIVE: khóa hướng và cặp tầng quan sát"]
    D --> E["Gắn ngữ cảnh đoạn quét vào frame và thu bằng chứng"]
    E --> D
    D -->|Đổi tư thế ngoài dải hoặc telemetry quá cũ| A
```

Tầng drone giới hạn các tầng có thể xuất hiện trong ảnh. Tầng của từng object được xác định riêng từ hình ảnh. Frame đã thu giữ nguyên ngữ cảnh đoạn quét khi OCR trả kết quả muộn.

### Từ video đến payload BTC

```mermaid
flowchart TD
    DJI["DJI Matrice 4E"] --> VIDEO["Decode video và giữ frame mới nhất"]
    DJI --> TEL["Telemetry yaw"]
    TEL --> SEG["Ngữ cảnh SWEEP_ACTIVE"]
    VIDEO --> FRAME["Frame được lấy mẫu kèm ngữ cảnh đoạn quét"]
    SEG --> FRAME
    FRAME --> DET["YOLO26n CPU + ByteTrack"]
    FRAME --> CV["OpenCV: đường lan can, màu và hoa văn sàn"]
    CV --> POLY["Polygon các tầng nhìn thấy"]
    DET --> CROP["Cắt nhiều ROI từ frame gốc theo track"]
    CROP --> OCR["Xác minh thẻ A4 và OCR số 1–99"]
    DET --> FLOOR["Gán tầng từ đáy bbox và polygon"]
    POLY --> FLOOR
    FLOOR -->|Tầng 2 hoặc 3| VOTE["Bỏ phiếu theo loại, số, tầng và hướng của frame"]
    FLOOR -->|Tầng 1 hoặc 4| DROP["Loại khỏi đầu ra"]
    FLOOR -->|Chưa rõ| PENDING["Thu thêm frame hoặc quét lại"]
    OCR -->|Số hợp lệ| VOTE
    OCR -->|Thiếu bằng chứng| PENDING
    VOTE -->|Chưa đủ đồng thuận| PENDING
    PENDING --> FRAME
    VOTE -->|Đủ bằng chứng| REG["Nối object qua các track và xếp hạng ứng viên"]
    REG --> Q["SQLite: hàng chờ ưu tiên bản chính"]
    Q --> LIMIT{"Chữ ký mới, dưới 5 lượt/object, dưới 30 lượt/60 giây và còn giờ?"}
    LIMIT -->|Trùng, hết lượt object hoặc hết giờ| SKIP["Bỏ ứng viên và lưu lý do"]
    LIMIT -->|Đầy cửa sổ 60 giây, còn giờ| Q
    LIMIT -->|Đủ điều kiện| SEND["Giữ chỗ và gửi payload 5 trường"]
    SEND --> LOG["Ghi trạng thái HTTP và bằng chứng"]
```


## 1. Phạm vi

DJI Matrice 4E truyền video và telemetry về laptop Huawei Windows 11, i5-12450H (8 nhân/12 luồng), RAM 16 GB, Intel UHD. Giữ pipeline YOLO26n CPU → ByteTrack → xác minh giấy A4 → OCR từ PLAN.md. Giải pháp này thay cách gán tầng và cách gửi kết quả. Mỗi chuyến có 10 object, mỗi object mang một số duy nhất trong 1–99. Chỉ tầng 2 và 3 có object hợp lệ.

| Tầng drone được chọn | Tầng nhìn xuống cần phân biệt | Tầng được phép gửi |
|---|---|---|
| 3 | 1, 2 | 2 |
| 4 | 2, 3 | 2, 3 |
| 5 | 3, 4 | 3 |

Nếu camera thấy thêm tầng ngoài bảng, đánh dấu ngoài vùng quét. Tầng 1 và 4 vẫn được nhận dạng để phân vùng ảnh và loại ứng viên. Ưu tiên thử quét từ tầng 4 vì thấy cả hai tầng có object. Dùng tầng 3 hoặc 5 để lấy góc khác khi lan can che object hoặc thẻ số quá nhỏ. Hiệu quả của lộ trình này cần xác nhận bằng video sân thật.

## 2. Tách tầng bằng OpenCV

1. Mỗi đoạn bay chọn cứng tầng drone và lưu cấu hình theo vị trí quét, dải gimbal pitch và zoom đã hiệu chuẩn. Nếu có cao độ tương đối đáng tin, dùng nó để kiểm tra drone đã ổn định trong dải đã đo. Khi đổi tầng, xoay, đổi zoom ngoài dải hoặc bay qua góc, tạm dừng thu bằng chứng mới.
2. Trên ảnh giảm kích thước, dùng vùng tìm kiếm định trước cho từng hướng. Dùng grayscale, Canny và HoughLinesP để lấy đoạn lan can. Lọc theo độ dài, góc phối cảnh, vị trí và cấu trúc thanh song song. Ghép đường bị đứt, lấy trung vị qua vài frame trong cùng tư thế. Lưu các đường và polygon tầng để kiểm tra trực quan.
3. Từ các mốc lan can và ảnh hiệu chuẩn, tạo polygon mặt sàn cho từng tầng nhìn thấy. Gán nhãn theo thứ tự phối cảnh đã đo tại từng vị trí. Nếu thiếu đường phân cách, chỉ dùng polygon mẫu khi các mốc còn lại khớp và tư thế nằm trong dải hiệu chuẩn.
4. So sánh các vùng sàn lộ ra cạnh object với mẫu từng tầng bằng histogram HSV cho màu và LBP hoặc template đã chỉnh phối cảnh cho hoa văn. Lấy mẫu dưới nhiều điều kiện sáng. Bỏ vùng bị object, bóng nặng hoặc lan can che. Nếu màu gần giống nhau, ưu tiên bằng chứng hoa văn và hình học. Nếu các tín hiệu mạnh xung đột, đánh dấu chưa rõ tầng.
5. Gán từng object theo điểm tiếp xúc sàn ước lượng từ đáy bbox và mức chồng của phần đáy bbox với polygon. Bbox bắc qua hai tầng hoặc chân bị che thì giữ ứng viên chờ thêm góc nhìn. Khi chuyển polygon về hệ tọa độ frame gốc, dùng đúng phép scale/crop đã áp dụng. Với replay tầng 4 phải chứng minh hai object trong cùng frame có thể nhận hai nhãn tầng khác nhau.

Hiệu chuẩn trước bay bằng frame có nhãn tầng, lan can và điểm đặt object. Lưu ảnh overlay cho trường hợp đứt lan can, ánh sáng đổi, nhìn góc và đáy bbox bị che. Đo ma trận nhầm tầng riêng cho từng tầng drone. Chốt ngưỡng trên tập video khác đoạn dùng để hiệu chuẩn.

## 3. Hướng từ yaw

Dùng bốn cung 90° bằng nhau. Sau khi kiểm tra dấu và mốc yaw tại sân, tính a = ((sign × yaw − north_offset) + 360) mod 360. Chọn offset sao cho Bắc có tâm 0° và yaw đã hiệu chỉnh tăng theo chiều kim đồng hồ.

| Hướng | Khoảng a |
|---|---|
| NORTH | [315°, 360°) hoặc [0°, 45°) |
| EAST | [45°, 135°) |
| SOUTH | [135°, 225°) |
| WEST | [225°, 315°) |

Xác nhận hướng đầu drone ứng với hướng hành lang BTC chấm bằng bốn lượt quay thử. Khóa hướng theo đoạn bay khi camera đang nhìn đúng hành lang. Với telemetry cũ trong PLAN.md khoảng 0,5 Hz, đo độ lệch video/OSD và chỉ thu bằng chứng khi yaw ổn định qua các mẫu liên tiếp. Dùng vùng chờ thử nghiệm ±5° quanh biên để tránh đổi nhãn do dao động. Khi telemetry quá cũ, gimbal lệch ngang hoặc ảnh có hai hành lang ở góc, chờ đến đoạn quét hợp lệ. Mỗi frame giữ nhãn hướng của đoạn lúc thu, kể cả khi OCR hoàn tất muộn.

## 4. Cắt nhiều frame và chọn giả thuyết

- Decode liên tục với bộ đệm chỉ giữ frame mới nhất. Lấy mẫu AI ban đầu khoảng 4 frame/giây. Detect loại object trên ảnh resize, track qua các frame, rồi cắt từng bbox từ frame gốc. Xác minh tờ A4 nằm trên object, chỉnh phối cảnh và OCR vùng số. Chuẩn hóa 07 thành 7, chỉ chấp nhận chuỗi số có giá trị 1–99 theo quy cách thẻ đã kiểm tra.
- Bắt đầu với tối đa 8 crop tốt mỗi track trong cửa sổ khoảng 3 giây. Chọn các frame cách nhau ít nhất khoảng 250 ms, ưu tiên thẻ rõ, đủ pixel, ít lóa và góc nhìn khác nhau. Các bản tăng tương phản hoặc xoay từ cùng một frame chỉ tạo một phiếu. Nếu thiếu ảnh tốt thì giữ chờ hoặc quan sát lại.
- Mỗi frame hợp lệ bỏ một phiếu cho bộ (object_type, number, floor, direction). Đếm theo cả bộ để tránh ghép số từ một frame với tầng hoặc loại từ một object khác. Xếp theo số frame ủng hộ, rồi theo chất lượng bằng chứng đã kiểm tra trên replay. Mốc thử nghiệm cho bản chính là ít nhất 3 frame độc lập, ít nhất 60% phiếu hợp lệ và hơn phương án thứ hai ít nhất 1 phiếu. Thử lại ngưỡng với dữ liệu sân. Đồng thuận là thước đo độ lặp giữa frame, còn xác suất đúng cần được đo bằng dữ liệu có nhãn.
- Giữ bbox từ frame sắc nét nhất thực sự ủng hộ từng phương án. Không lấy trung bình bbox khi drone di chuyển. Lưu kèm frame gốc, timestamp, phiếu và điểm chất lượng nội bộ để truy vết.
- Ví dụ 7 frame cho cùng một object có 5 phiếu (chair_orange, 17, 3, EAST) và 2 phiếu (chair_orange, 17, 2, EAST). Bản tầng 3 đứng đầu. Bản tầng 2 chỉ đủ điều kiện dự phòng nếu đoạn bay thực sự quan sát được tầng 2 và có bằng chứng hình học hợp lệ. Một phương án dự phòng nên có ít nhất 2 frame độc lập và qua ngưỡng chất lượng riêng đo trên replay. Nếu chỉ có một phương án hợp lệ thì gửi đúng một output.

## 5. Chống gửi trùng và quản lý phiên bay

Dùng ID object nội bộ và sổ đăng ký số chuẩn hóa theo phiên. ByteTrack ID chỉ dùng để nối frame trong đoạn. Khi mất track hoặc đổi đoạn, một track có số đã đồng thuận sẽ tra sổ phiên để nối lại. Nếu hai track tách biệt cùng nhận một số, đưa vào trạng thái xung đột và thu thêm bằng chứng trước khi gửi. Hai số OCR nghi vấn trên cùng track là các giả thuyết của cùng object. Chúng dùng chung hạn mức và một số nghi vấn đã gửi không tự động khóa một object khác có số đó được xác minh độc lập. Nếu hai track có khả năng là cùng object nhưng chưa nối được chắc chắn, giữ chờ thay vì mở thêm hạn mức gửi.

Khóa chống trùng toàn phiên là bộ (object_type, number, floor, direction). Thay bbox hoặc thời điểm chỉ cải thiện bằng chứng nội bộ. Chỉ gửi biến thể khi ít nhất một trong bốn trường thay đổi và có bằng chứng riêng. Tối đa 5 lượt gửi cho một object trong cả chuyến, tính chung qua mọi track, đoạn và lần nhận lại. Chọn bản chính trước, gửi dự phòng theo thứ tự bằng chứng khi còn ngân sách. Không cần lấp đủ 5 lượt.

Dùng SQLite cục bộ lưu registry, hàng chờ, chữ ký, lượt gửi và trạng thái HTTP. Một dispatcher duy nhất kiểm tra và giữ chỗ cho chữ ký cùng hai hạn mức trong một giao dịch trước khi phát request. Mỗi request chỉ chứa một output. Sau restart, phục hồi trạng thái và thời điểm giữ chỗ. Khi timeout hoặc mất kết nối sau khi đã giữ chỗ, coi lượt đó đã tiêu và kết quả chưa rõ. Chỉ cho phép cơ chế thử lại nếu BTC xác nhận hỗ trợ idempotency và cách tính quota. Tắt retry tự động của HTTP client. Dừng phát request mới khi kết thúc 300 giây.

## 6. Giới hạn 30 output trong 60 giây

Dùng cửa sổ trượt 60 giây cho cả chuyến. Sáu object nhân năm lượt bằng 30, nhưng tốc độ phát hiện thực tế có thể cao hơn, nên vẫn cần bộ giới hạn toàn cục.

- Trước khi gửi, đếm tất cả lần đã giữ chỗ trong 60 giây vừa qua, gồm cả lần lỗi và chưa rõ kết quả. Nếu đủ 30, chờ qua mốc lần cũ nhất + 60 giây + biên an toàn nhỏ. Dùng đồng hồ monotonic khi đang chạy và lưu thời gian UTC để khôi phục cửa sổ. Nếu không khôi phục thời điểm đáng tin, chờ đủ cửa sổ từ khi khởi động lại. Dùng biên an toàn cấu hình theo jitter đo được vì BTC đếm theo thời điểm nhận. Với HTTP 429, tạm dừng theo Retry-After nếu có và vẫn giữ lượt đã tiêu.
- Ưu tiên bản chính của object chưa có lượt gửi, sau đó mới đến bản dự phòng có bằng chứng tốt. Mốc khởi tạo cho dự phòng là dừng khi cửa sổ có 24 lượt, chừa 6 chỗ cho bản chính. Bản chính được dùng đến 30. Ví dụ 7 object xuất hiện trong cùng phút thì có thể phát cả 7 bản chính trước, sau đó dùng phần còn lại cho dự phòng. Nếu đã có 30 lượt trong 30 giây đầu, object mới phải chờ khi lượt cũ nhất ra khỏi cửa sổ.
- Trước mỗi lượt, đọc lại ứng viên mới nhất, kiểm tra còn thuộc object hợp lệ, còn khác biệt, còn lượt cho object và còn thời gian bay. Nếu thời điểm được phép gửi nằm sau hạn chuyến, lưu trạng thái hết hạn. Phát bản chính ngay khi đủ bằng chứng để tránh dồn vào cuối chuyến.

## 7. Payload BTC

```json
{
  "object_type": "chair_orange",
  "number": 17,
  "floor": 3,
  "direction": "EAST",
  "bbox": [720, 300, 1080, 820]
}
```

Dùng đúng danh mục object_type của BTC. Bbox dự kiến là bốn số nguyên [xmin, ymin, xmax, ymax] theo pixel frame gốc, đã đảo phép letterbox và giới hạn trong ảnh. Cần xác nhận quy ước tọa độ biên, endpoint, xác thực, deadline và quy tắc quota với BTC trước chạy thật. Log và ảnh bằng chứng lưu riêng, payload chỉ có năm trường trên.

## 8. Runtime Windows với uv

Dùng Python 3.11 x64 làm baseline thử nghiệm. Khai báo OpenCV, Ultralytics, PyTorch và backend OCR CPU tương thích trong pyproject.toml. Cấu hình nguồn PyTorch CPU theo phần uv của PLAN.md, chốt phiên bản sau smoke test trên laptop và lưu uv.lock. Tải sẵn weights YOLO, weights OCR và mẫu sàn trước ngày thi. Dùng môi trường CPU, batch 1, YOLO imgsz 640, thử 4 luồng PyTorch và 1 luồng OpenCV. Tách worker OCR, khởi điểm tối đa 2 crop/giây toàn hệ thống rồi đo xem có đủ phiếu khi nhiều object xuất hiện cùng lúc. Tính lan can trên ảnh thu nhỏ và dùng lại kết quả trong vài frame khi tư thế ổn định. Giới hạn hàng chờ và crop theo track, ưu tiên crop sắc nét của object chưa có bản chính. Nếu hụt hiệu năng, so sánh imgsz 512 hoặc OpenVINO CPU trên cùng replay và giữ cấu hình đáp ứng cả chất lượng lẫn độ trễ.

```powershell
uv python install 3.11
uv sync --locked
uv run python -c "import cv2, torch; print(cv2.__version__); assert torch.version.cuda is None"
uv run pytest -q
```

Các lệnh sync và test áp dụng sau khi đã tạo cấu hình, lockfile và bộ test. Đo trên laptop thực với stream DJI. Ghi FPS decode và AI, độ trễ p95 từ thấy thẻ rõ tới bản chính, số crop bị bỏ, CPU/RAM và số object xác nhận được trước mốc 5 phút. Thử thêm một lượt chạy dài để phát hiện backlog và giảm xung do nhiệt.

## 9. Thứ tự triển khai và nghiệm thu

1. Thu clip có ground truth cho ba tầng drone và bốn hướng. Hiệu chuẩn polygon lan can, mẫu màu/hoa văn, yaw và độ lệch video/OSD. Thử tầng 3 thấy cả tầng 1 và 2, tầng 4 thấy cả tầng 2 và 3, tầng 5 thấy cả tầng 3 và 4. Chặn mọi payload tầng 1 hoặc 4.
2. Replay detector/tracker/OCR. So cùng tập clip giữa baseline một frame và đồng thuận nhiều frame. Đo tỷ lệ đúng cả bộ, tỷ lệ object có ít nhất một kết quả đúng và thời gian phát bản chính. Chạy ca chữ trên object, thẻ trắng, thẻ mờ, số dễ nhầm, đổi track và hai track nhận nhầm cùng số.
3. Chạy mock server và đồng hồ giả lập. Thử biến thể chỉ đổi bbox, nhiều track cùng object, lượt thứ sáu, lượt thứ 31 ở giây 30 và sát mốc 60, bảy object trong một phút, HTTP 429, timeout và restart lúc gửi. Kiểm tra toàn bộ lịch sử request bằng cửa sổ trượt, đồng thời kiểm tra mỗi object không vượt 5 lượt.
4. Chạy replay đủ 300 giây với 10 object, rồi bay thử với laptop thật. Đối chiếu payload với ground truth theo từng object và ghi lý do của từng object bỏ sót. Mục tiêu nghiệm thu là đủ 10 object có ít nhất một payload đúng trong chuyến, không trùng bộ trường, không vượt quota và bbox khớp frame bằng chứng. Các ngưỡng nhận dạng và thông số tốc độ trong tài liệu là điểm khởi tạo để đo và chỉnh.
