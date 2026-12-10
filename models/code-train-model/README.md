# Train YOLO26n bằng CUDA

1. Điền đường dẫn tới `data.yaml` trong `train.toml`. Đường dẫn tương đối tính từ thư mục chứa config. Dataset phải có cả train và val, với tên lớp theo mục tiêu của bài Indoor. Bản Drone Label hiện có chỉ thấy thư mục train, nên chưa chọn làm mặc định.
2. Mở thư mục code-train-model trong VS Code và chạy từ terminal PowerShell của project:

```powershell
uv sync
uv run train.py --check
uv run train.py
```

Script dùng YOLO26n pretrained ở imgsz 640, CUDA GPU 0, AdamW và augmentation mặc định của Ultralytics. Lần đầu cần mạng để tải thư viện và trọng số pretrained nếu chưa có file. `--check` kiểm tra đường dẫn YAML và chạy một phép tính nhỏ trên CUDA. Các giá trị batch, epoch, learning rate, weight decay và early stopping chỉnh trong `train.toml`. Nếu GPU báo hết VRAM, giảm batch từ 8 xuống 4.

Checkpoint tốt nhất nằm ở `E:\final-drone\train-model\model\yolo26n-640\weights\best.pt`. Các lượt chạy tiếp theo được Ultralytics đặt tên riêng để giữ kết quả trước.
