# Neural Atmosphere Operator

Mã nguồn có bốn lệnh, chạy từ thư mục này:

| Tệp | Công việc |
|---|---|
| `download.py` | Tải ERA5 theo batch, regrid 0.25° → 0.5°, ghi Zarr và tiếp tục khi bị gián đoạn |
| `preprocess.py` | Tính mean, std, climatology và std của chênh lệch 6 giờ, chỉ từ tập train |
| `train.py` | Huấn luyện SFNO một bước 6 giờ; lưu `best.pt`, `last.pt` và lịch sử loss |
| `test.py` | Đánh giá streaming, rollout đến 168 giờ; xuất CSV theo biến và hạn dự báo |

```text
submission/
├── download.py
├── preprocess.py
├── train.py
├── test.py
├── configs/          cấu hình dữ liệu và model
├── src/              thư viện dùng chung
├── data/stats/       thống kê train đi kèm checkpoint
├── checkpoints/      checkpoint đã huấn luyện
├── results/stage1/   kết quả tám tháng đã chạy
├── requirements.txt
└── README.md
```

Bản nộp tiểu luận chuyên ngành về Neural Operator và dự báo trạng thái khí quyển. Mô hình nhận một trạng thái gồm 71 kênh, dự báo sau 6 giờ và có thể lặp đến 7 ngày. Repo giữ mã tải dữ liệu, tiền xử lý, huấn luyện và kiểm thử; kết quả đã lưu gồm 96 lần dự báo trong tám tháng của năm 2020 và 2022.

## Checkpoint và climatology

Hai tệp lớn được lưu tại [GitHub Release submission-2026-2027](https://github.com/Hung0Toy2810/neural-atmosphere-operator/releases/tag/submission-2026-2027). Từ thư mục gốc repo, dùng GitHub CLI để tải về đúng vị trí:

```bash
mkdir -p checkpoints data/stats
gh release download submission-2026-2027 --repo Hung0Toy2810/neural-atmosphere-operator --pattern best.pt --dir checkpoints
gh release download submission-2026-2027 --repo Hung0Toy2810/neural-atmosphere-operator --pattern time_means.npy --dir data/stats
shasum -a 256 -c ARTIFACTS.sha256
```

Các thống kê còn lại nằm sẵn trong `data/stats/`. Giữ đúng cặp checkpoint và thống kê khi chạy lại kết quả đã lưu.

## Cài đặt và chạy

Cài môi trường:

```bash
python -m pip install -r requirements.txt
```

Tải hai phân đoạn dữ liệu để train lại:

```bash
python download.py --start-date 1983-01-01 --end-date 1994-12-31 --output data/dataset/era5_1983_1994_0p5deg_71ch.zarr
python download.py --start-date 1995-01-01 --end-date 2020-12-31 --output data/dataset/era5_1995_2020_0p5deg_71ch.zarr
```

Train dùng 1983–2018; validation dùng 2019. Download đã thực hiện regrid và sắp xếp 71 kênh. Bước sau tính thống kê chuẩn hóa bằng cách đọc lần lượt từng thời điểm trong RAM:

```bash
python preprocess.py --output-dir data/stats_new
python train.py --stats-dir data/stats_new --epochs 50 --device cuda
```

`data/stats/` đã chứa thống kê của checkpoint nộp kèm. Khi tính lại, dùng thư mục mới để giữ đúng cặp checkpoint–statistics. Training mặc định dùng batch size 7, AdamW, learning rate 0.0005, warmup 3 epoch và cosine decay. Số epoch là cấu hình cho lần train mới; checkpoint nộp kèm được chọn tại epoch 25 của lần train trước.

Tiếp tục một run do bộ mã này tạo, giữ nguyên số epoch tổng và các tham số ban đầu:

```bash
python train.py --stats-dir data/stats_new --epochs 50 --device cuda --resume runs/stage1/last.pt
```

Test checkpoint nộp kèm trên tám tháng đã thống nhất:

```bash
python test.py --device mps
```

Test đọc dữ liệu từ nguồn vào RAM, không tải dataset xuống đĩa. Chỉ lưu CSV, metadata và các tổng tích lũy nhỏ để tiếp tục khi gián đoạn. Chạy lại cùng lệnh để tiếp tục tại thời điểm đã hoàn tất gần nhất. Có thể dùng `--device cuda` hoặc `--device cpu`.

Mặc định: tháng 1, 4, 7, 10 của năm 2020 và 2022; 12 thời điểm khởi tạo mỗi tháng; các hạn 6, 12, 24, 72, 120, 168 giờ. Thời điểm khởi tạo giữ đúng quy ước của kết quả đã lưu. So sánh với persistence và training climatology trên cùng tập xác minh. Kết quả mới ghi vào `results/rerun_stage1/`; kết quả cũ nằm trong `results/stage1/`.

Test một checkpoint vừa train với đúng thống kê của nó:

```bash
python test.py --checkpoint runs/stage1/best.pt --stats-dir data/stats_new --output-dir results/new_training --device cuda
```

Môi trường đánh giá cũ dùng PyTorch 2.8.0 và torch-harmonics 0.7.4. Chạy trên môi trường hoặc thiết bị khác có thể cho sai khác số học; runtime được ghi trong kết quả. Bộ mã đã dọn giữ nguyên kiến trúc và trọng số của mô hình, nhưng không tái hiện nguyên trạng toàn bộ script điều khiển của lần train cũ. Resume kiểm tra chặt môi trường và cấu hình; checkpoint nộp kèm dùng trực tiếp cho test.
