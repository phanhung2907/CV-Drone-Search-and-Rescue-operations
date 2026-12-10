# Bàn giao: AI Drone Challenge FA26, Chung kết Indoor M4E

Cập nhật: 07/11/2026, 01:10. Thi sáng 07/11, phải nộp trước giờ thi 30 phút.

## 0. Nội dung gói `Drone_lam_tiep.zip`

Giải nén rồi đổi tên thành `F:\Drone` thì các đường dẫn trong file này đúng ngay. Nếu đặt chỗ khác, cần sửa các đường dẫn tuyệt đối trong các công cụ ở `.tmp\flights`.

**Có:** bài nộp, tài liệu BTC, starter kit (không có `sample_data`), công cụ, nhãn tay, các frame đã gán nhãn, tag thật, model, telemetry 2 chuyến bay, code train.

**Không có, vì quá nặng:**
- **2 video bay** (`dan.mp4`, `dinh.mp4`) và thư mục `.ts` gốc. Cần chúng để diễn tập và chạy `replay.py`. Xin bản ghi từ người bàn giao hoặc BTC, rồi ghép `.ts` thành 2 file trên bằng ffmpeg và đặt vào `.tmp\flights\`.
- **Môi trường Python** (`.venv`, `.venv-btc`). Tạo lại: `uv venv .venv-btc --python 3.12`, rồi `uv pip install --python .venv-btc/Scripts/python.exe -r requirements-baseline.txt --torch-backend cpu` (file requirements trong starter kit). Muốn train cần thêm môi trường có GPU.
- **Dữ liệu train gốc** (v3, `datav1`, tag giả lập `ocr/s2_*.npy`). Bộ v3, `datav1` và frame thật có trên Kaggle của người bàn giao. Tag giả lập tạo lại bằng `gen_synth2.py`.
- **Tài khoản Kaggle và token BTC.** Người nhận dùng tài khoản riêng; token BTC do BTC cấp.

**Bộ đọc số trong gói:** `models/ocr/tagnet.pt` là bản `t2_dan`, học tag thật của một chuyến. `.tmp\flights\ocr\t2_both.pt` học cả 2 chuyến nhưng còn vài nhãn 93 ghi nhầm thành 23. Bản `t2_final.pt` đang train trên máy người bàn giao, không có trong gói nếu chưa được gửi thêm.

## 1. Tình trạng hiện tại

Bài nộp nằm ở `F:\Drone\submission\build`, **chạy được từ đầu đến cuối nhưng chưa đóng zip**.

**Còn phải làm, theo thứ tự:**

1. Chờ bộ đọc số train xong (`ocr/t2_final.pt`, mục 7), rồi chép đè thành `models/ocr/tagnet.pt`.
2. Diễn tập lại với bản cuối (mục 8). Bản sửa "gửi số đoán tốt nhất" **chưa được chạy kiểm tra**.
3. Điền tên đội vào `README.md`, đóng zip (mục 9), tải lên Drive của đội.
4. Đưa kịch bản bay (mục 4) cho phi công.

**Cần hỏi hoặc lấy từ người khác:**

| Việc | Vì sao quan trọng |
|---|---|
| **Tên đội** (một trong: CaHaTa-DTH, 5ML, KTN, newbies, 4BiA, Finn0.3no, Mimeo, TECH DRONE) | Bắt buộc để đặt tên zip |
| **Drone có được xoay yaw không?** | Kịch bản bay cần xoay 90° ở mỗi góc. Nếu cấm thì phải làm lại kịch bản |
| **Vật nằm đúng góc thì BTC tính hướng nào?** | Chưa có quy tắc và chưa có đáp án hướng theo từng vật |
| **Phi công có đồng ý bay 5 m ở tầng 1 không?** | Bên dưới có bàn và người. Bay cao hơn thì tag nhỏ, số khó đọc hơn |
| **Có được chạy thử trên laptop BTC không?** | RTSP thật và `/status` thật chưa từng được kiểm tra |
| **File in hoặc ảnh rõ của tag thật** (không bắt buộc) | Giúp tag giả lập giống hệt phông chữ |
| **Video bay có bàn cam, ảnh ghế xám và trắng cạnh nhau** (không bắt buộc) | Hiện bàn cam trong dữ liệu chỉ là hình vẽ giả |

## 2. Luật thi cần nhớ

Nguồn: `261103-de-thi-chung-ket-indoor-m4e-1.1.pdf`, các file `.md` trong `starter-kit-indoor-*`, và **các đính chính của đội (ưu tiên hơn đề)**.

- **Thời gian:** 300 giây từ T0. Thứ tự của BTC: drone cất cánh → trọng tài bấm T0 → kỹ thuật viên mới chạy `solution.py`.
- **Mục tiêu:** 10 vật. Chỉ vật có tờ A4 số 01–99 mới tính điểm (số 6 có gạch dưới). Vật không có số là mồi nhử, 0 điểm.
- **Loại vật (đề ghi sai, đây là bản đúng):** ghế cam, ghế trắng, ghế xám, ba lô, bình cứu hỏa. Giá trị gửi: `chair_orange`, `chair_white`, `chair_gray`, `backpack`, `fire_extinguisher`.
- **Điểm mỗi vật:** bbox là điều kiện bắt buộc (trọng tài xem bằng mắt), loại 3, số 3, tầng 2, hướng 2. Lấy gói điểm cao nhất của mỗi vật, không ghép trường. Sai số không bị trừ thêm.
- **Quota:** 30 gói mới, gói thứ 31 bị từ chối và khóa 15 giây, hết khóa mới reset bộ đếm. Vì vậy tự nghỉ giữa chừng là vô ích.
- **Hòa điểm:** xét lần lượt kết thúc sớm, số vật đúng cả hướng và số, độ khít bbox.
- **Tầng:** tầng trệt (sàn đá giếng trời) là **tầng 1**. Chương trình chỉ xét tầng 1–3 theo lời thầy và 2 video bay thử, dù đề ghi 1–2 và kit ghi 1–5. Đổi được ở `floors` trong `venue.json`.
- **Hướng:** N = thang máy, E = phía trước (cửa vào), S = nhà vệ sinh, W = sân khấu. Tâm `attitude_head` khoảng 349°, 79°, 169°, 259°.
- **Được phép khi bay:** di chuyển qua lại, lên xuống, chỉnh gimbal. Chỉ bay trong giếng trời, không vào hành lang, cách lan can ít nhất 2,5 m. **Cấm zoom.**
- **Nộp bài:**
  - File `<ten_doi>_submission.zip`, tải lên Drive của đội trước giờ thi 30 phút.
  - Không kèm `sample_data`, `models/` tối đa 150 MB, không có `.exe` hay `.bat`.
  - Không sửa `indoor_client.py`. Chỉ dùng được thư viện trong requirements của kit.
- **Lệnh BTC chạy:**
  ```powershell
  uv run --no-project --python C:\Workspace\thi-dau\.venv-indoor\Scripts\python.exe solution.py --server http://127.0.0.1:20201 --session <id> --source "rtsp://127.0.0.1:8554/m4e" --weights models/best_detector.pt --calibration venue.json
  ```
  Token lấy từ biến môi trường `DRONE_TEAM_TOKEN`.

## 3. Pipeline

```
Frame RTSP mới nhất (1280x720)
  → YOLO26n 640: 5 loại vật + number_tag
  → ByteTrack + ghép lại ID ngắn hạn
  → Gắn tag vào vật (tag trên vật hoặc sát bên). Tag nằm riêng trên sàn: bỏ
  → Lọc: vật phải có tag ở ít nhất 2 frame; loại bàn cam theo hình dạng và kích thước
  → Cắt tag từ ảnh gốc 1280, chọn các crop nét nhất, đọc số trong luồng riêng
  → Bỏ phiếu: số, loại, tầng, hướng
  → Các track cùng số được gom thành một vật
  → Gói qua indoor_client.py (lưu outbox trước, xử lý 429 Retry-After)
```

**Đọc số:** trung bình 2 mạng, ảnh vào 64×64 xám, chỉ dùng torch và OpenCV.
- `tagnet.pt`: nắn phẳng tờ giấy, tìm chiều đúng trong 4 hướng, đọc riêng chữ số hàng chục và đơn vị.
- `tagnet99.pt`: phân loại 1–99, trung bình 4 hướng xoay.
- Chốt số khi có ít nhất 2 lần đọc với xác suất từ 0,5 và số thắng chiếm từ 60% phiếu.
- Chưa chốt được thì gửi **số đoán tốt nhất**. Đọc chắc sau đó thì gửi lại, tối đa 5 gói mỗi vật.

**Tầng:** mức sàn 0 / 4,2 / 8 m, đo từ cụm điểm laser của 2 chuyến bay. Mỗi frame cho một phiếu theo thứ tự:
1. Laser, nếu vật gần tâm ảnh. Phiếu nặng nhất.
2. Nền quanh vật: đá hoa văn thì tầng 1, không phải đá thì loại tầng 1. Nền có màu sặc sỡ (cây, banner) không tính là đá.
3. So kích thước thực tế với kích thước dự đoán ở từng tầng. Ghế 0,78 m, ba lô 0,55 m, bình 0,5 m, tag 0,297 m.

Khung nhìn gần có phiếu nặng hơn nhiều.

**Hướng:**
- Hành lang, camera nhìn thẳng: theo `attitude_head`.
- Tầng 1 và khi nhìn chéo vào góc: theo vị trí vật so với tâm giếng trời.
- GPS lệch 3–5 m giữa các chuyến, nên tâm lấy từ chính chuyến đó khi drone đã bay đủ rộng. Trước đó dùng giá trị mặc định.
- Vật gần giữa khung và to có phiếu nặng hơn.

**Hai quyết định đã thử và bỏ:**
- Cắt vùng vật để tìm tag lần 2: không tăng được tag nào.
- RapidOCR: chỉ đúng 27% theo track, nên không dùng.

## 4. Kịch bản bay đề xuất (chưa bay thử)

Trước T0: cất cánh lên 5 m, gimbal −50°, cách lan can phía Bắc 3–4 m, mũi hướng Bắc. Sau T0 giữ yên khoảng 15 giây để chương trình khởi động.

**Mỗi vòng:** chỉ gạt cần sang phải (trượt ngang khoảng 1 m/s, camera nhìn ra lan can) → dừng ở góc → xoay phải 90° trong khoảng 6 giây. Lặp lại Bắc → Đông → Nam → Tây.

| Giai đoạn | Độ cao | Thời gian |
|---|---|---|
| Chờ chương trình | 5 m | 15 giây |
| Tầng 1: 1 vòng + 1 đường qua giữa sàn | 5 m | 84 giây |
| Lên | 5 → 9 m | 5 giây |
| Tầng 2: 1 vòng | 9 m | 72 giây |
| Lên | 9 → 12,5 m | 5 giây |
| Tầng 3: 1 vòng | 12,5–13 m | 72 giây |
| **Tổng** | | **khoảng 253 giây, dư 47 giây để bay lại chỗ sót** |

**Lý do:** tag rộng 36–44 px đọc đúng 91%, 24–36 px chỉ 49–63% (mẫu nhóm 36–44 px còn ít). Muốn tag từ 36 px phải cách vật khoảng 6–7 m. Thầy gợi ý cao hơn (tầng 1 khoảng 10 m, tầng 2 khoảng 15 m), khi đó tag chỉ khoảng 18 px. Đội có một phương án bay từ trên xuống chưa được so sánh.

## 5. Kết quả đã đo

Tất cả đều trên 2 chuyến bay thử 06/11, cùng sân và cùng tòa nhà. **Layout ngày thi và bàn cam thật chưa từng được test.**

**Model nhận diện, 16 frame test không đưa vào train, `conf` 0,25:**

| Lớp | Model v3 cũ (960) | r2 (640) | **r3 (640, đang dùng)** |
|---|---|---|---|
| `number_tag` | 0/33 | 26/33 | **29/33** |
| Ghế cam | 2/13 | 10/13 | **11/13** |
| Ghế xám | 4/11 | 10/12 | **10/12** |
| Ghế trắng | 1/7 | 4/6 | **4/6** |
| Ba lô | 2/9 | 9/9 | **9/9** |
| Bình | 1/3 | 3/3 | **3/3** |

Số mẫu ít, và các frame test gần về thời gian với frame train, nên số thực tế có thể thấp hơn. Bộ test cũng đã được dùng để chọn model. Model v3 có 11 ghế xám và 7 ghế trắng vì đo trước khi sửa một nhãn.

**Đọc số, trên chuyến 170532, chuyến mà bộ đọc từng chữ số chưa học:**

| Bộ đọc | Đúng theo track | Khi tin cậy ≥ 0,5 |
|---|---|---|
| Từng chữ số | 33/55 (60%) | đúng 77% |
| TagNet99 | 34/55 (62%) | đúng 80% |
| **Kết hợp** | **36/55 (65%)** | **đúng 93%** |

**Tầng trên từng frame đơn:** đúng 124/137 (90%), khung do model thật phát hiện. Số hơi lạc quan vì đã sửa lỗi dựa trên chính bộ này. Đổi mốc sàn hoặc cỡ ghế không cải thiện. Có thể còn lỗi tầng 3 ghi thành tầng 2 mà số liệu này chưa thấy rõ, người xem video đã báo.

**Hướng:** **chưa có đáp án theo từng vật**, nên chưa đo được độ đúng.

**Diễn tập trọn 300 giây, chuyến 170532, bản r5 (trước r3, trước bản số đoán tốt nhất):** trong 12 vật có đáp án tự đọc, 8 đúng số, 7 đúng số và loại, 7 đúng cả tầng. Có 48/74 gói mang số tạm. Tốc độ khoảng 9,8 fps, RAM đỉnh khoảng 1,6 GB trên CPU máy dev. Không có gói sai định dạng, xử lý khóa 429 đúng. Đáp án là đọc bằng mắt và có thể sai (đã từng sai 23/93). Chuyến 175743 cho kết quả cao hơn nhưng bị nhiễm vì bộ đọc đã học tag của chuyến đó, đừng dùng làm thước đo.

## 6. Chưa kiểm chứng

- RTSP thật: chỉ test bằng HTTP stream cục bộ.
- Cấu trúc thật của `/status`: chỉ giả lập từ log bay. Chương trình lưu phản hồi đầu tiên vào `outbox/status_first.json`.
- Server thật có nhận `chair_white` không: đề và README ghi `chair_blue`, nhưng hướng dẫn 06/11 và `baseline.py` của BTC dùng `chair_white`, và đội đã xác nhận.
- Tốc độ trên laptop BTC (i5-12450H). Báo cáo của BTC đo pipeline tương tự được 8,37 fps.
- Không còn bản OpenVINO. Bản cũ là của model v3 nên đã chuyển đi để khỏi bị nạp nhầm. Chương trình dùng `.pt` trên CPU. Nếu muốn nhanh hơn, xuất lại từ model cuối rồi đặt đúng tên `models/best_detector_openvino_model/`.

## 7. Bản đồ file

**Bài nộp, `F:\Drone\submission\build\`:**

| File | Nội dung |
|---|---|
| `solution.py` | Chương trình chính: đọc frame, gửi gói, poll `/status` |
| `team/pipeline.py` | Engine: detect, track, gắn tag, tầng, hướng, gom theo số |
| `team/core.py` | Target và Policy, quyết định gửi gói nào |
| `team/ocr_torch.py` | Bộ đọc số |
| `team/telemetry.py` | Đọc telemetry |
| `venue.json` | Cấu hình: `imgsz`, `conf`, mức sàn, tầng, policy |
| `models/best_detector.pt` | YOLO26n r3 |
| `models/ocr/tagnet.pt`, `tagnet99.pt` | 2 mạng đọc số |
| `lap.py` | Thay gói `lap` cho ByteTrack |
| `indoor_client.py` | Của BTC, **không sửa** (đã so giống hệt kit) |

**Công cụ và dữ liệu, `F:\Drone\.tmp\flights\`:**

| File | Dùng để |
|---|---|
| `rehearse.py`, `rehearsal_server.py` | Diễn tập với server giả (mục 8) |
| `replay.py` | Chạy lại chuyến bay, xuất video có khung |
| `eval_test.py` | Đo model trên 16 frame test |
| `score2.py`, `run_report.py` | Chấm gói theo đáp án tự đọc, liệt kê gói |
| `floor_diag.py`, `ens_test.py`, `size_test.py` | Đo tầng, bộ đọc số, độ đúng theo cỡ tag |
| `train_tagnet2.py`, `gen_synth2.py` | Train bộ đọc số (RTX 4050 máy này) |
| `build_real.py` | Dựng bộ frame thật có bàn cam giả cho YOLO |
| `lab/labels1.txt`, `lab/test1.txt` | Nhãn tay train (68 frame) và test (16 frame) |
| `tagcrops/`, `tag_labels.py` | Tag thật theo track và số đọc bằng mắt |
| `dan.mp4`, `dinh.mp4` | 2 chuyến bay đã ghép |

**Khác:**
- Kết quả và video: `F:\Drone\replay_output\`. Bản `v2_*` có số thật nhưng là bản cũ hơn bản đang dùng.
- Model: `.tmp\kg_r3\out\r3_640_last.pt`, `.tmp\kg_ocr\out\tagnet_best.pt`.
- Kaggle (tài khoản đã đăng nhập trên máy): kernel `indoor-finetune-r3`; dataset `indoor-data`, `indoor-real`, `indoor-datav1`. Khi đổi dữ liệu, tăng `ROUND` trong kernel và dataset để tránh chạy nhầm bản cũ.
- Môi trường: `F:\Drone\.venv-btc` giống requirements BTC, dùng để test bài nộp. `F:\Drone\.venv` có GPU, dùng để dev.

## 8. Lệnh thường dùng

Chạy trong `F:\Drone\.tmp\flights`, đặt `TMP` và `TEMP` về `F:\Drone\.tmp` trước.

```powershell
# Diễn tập trọn 300 giây trên chuyến 170532 (đổi r6 thành tên chưa dùng)
F:\Drone\.venv\Scripts\python.exe rehearse.py dinh 130 300 r6
F:\Drone\.venv-btc\Scripts\python.exe score2.py dinh F:\Drone\.tmp\rehearse\r6\server\server_log.jsonl

# Đo model trên 16 frame test
F:\Drone\.venv\Scripts\python.exe eval_test.py F:/Drone/submission/build/models/best_detector.pt 640

# Xem trực tiếp theo tốc độ bay (q để thoát, dùng --ocr none nếu chỉ xem nhận diện)
F:\Drone\.venv-btc\Scripts\python.exe replay.py dan F:/Drone/submission/build/models/best_detector.pt F:/Drone/replay_output/live --imgsz 640 --ocr F:/Drone/submission/build/models/ocr/tagnet.pt --show
```

Lưu ý: `replay.py` chưa đọc `tagnet99.pt`. Khi cần đo đúng 2 mạng, dùng `rehearse.py`.

## 9. Đóng gói

Zip phải có thư mục gốc `<ten_doi>_submission/` chứa `models/`, `team/`, `venue.json`, `custom-classes.json`, `solution.py`, `indoor_client.py`, `lap.py`, `README.md`. Không kèm `__pycache__`, `outbox` hay `sample_data`. Hiện `models/` khoảng 24 MB.

Trước khi tải lên, giải nén vào thư mục trống và chạy thử một ảnh trong `.venv-btc` (BTC cũng smoke test như vậy):

```powershell
F:\Drone\.venv-btc\Scripts\python.exe solution.py --source frame.jpg
```

Thay `<TEN_DOI>` trong `README.md` trước khi đóng.

## 10. Bẫy cần tránh

- **Ổ C: đã đầy.** Không xóa gì trên C:. Luôn đặt `TMP` và `TEMP` về `F:\Drone\.tmp`.
- **Train YOLO ở máy từng lỗi thiếu bộ nhớ ảo.** Train YOLO trên Kaggle. Bộ đọc số train ở máy được vì đã render sẵn ảnh giả lập.
- **Kaggle:** tối đa 2 GPU cùng lúc, không xem được log khi đang chạy, và có thể mount dataset cũ. Luôn tải về so sánh trước khi chạy.
- **Đừng tin số đo trên ảnh ghép.** OCR cũ đạt 79% trên ảnh ghép nhưng 2/57 trên tag thật. Chỉ đo trên frame thật.
- **Nhãn tay từng sai:** ghế xám dưới đèn mạnh bị ghi thành trắng, số 93 đọc thành 23. Xem kỹ khi sửa đáp án.
- Sửa `venue.json` cẩn thận: chương trình chỉ đọc cấu hình khi `team_solution` là `true`.
