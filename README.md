# DiffDodge-RGB

Học chính sách né vật cản tốc độ cao (3 m/s) cho quadrotor chỉ từ **một camera RGB**.

Ảnh RGB đi qua **Depth Anything V2** (tinh chỉnh trên ảnh Gazebo) để ra bản đồ độ sâu. Một mạng CNN nhỏ biến độ sâu thành lệnh gia tốc. Mạng được huấn luyện theo hai cách để so sánh:

- **BPTT:** lan truyền ngược qua một mô phỏng vật lý khả vi tự viết (`diffdodge/sim.py`).
- **PPO:** học tăng cường, cùng loss/reward và cùng ngân sách thời gian.

Chính sách được kiểm tra trong vòng kín **PX4 SITL v1.15.4 + Gazebo Harmonic + ROS 2 Jazzy**.

```
RGB 320×240 ─► DA2 (518×700, fp16, ~35 ms) ─► lưới độ sâu 12×16 ─┐
                                                                  ├─► Actor CNN ─► a_cmd (15 Hz) ─► PX4 offboard
trạng thái: v, hướng đích, khoảng cách, z, 3 lệnh trước ─────────┘
```

## Demo

Quỹ đạo bay SITL nhìn từ trên (vật cản đậm = cao) và độ cao theo x; vòng tròn nét đứt là đích.

**test2_0017** — BPTT-RGB, PPOv2-RGB, baseline B2 (follow-the-gap), B1 (trường thế):

![test2_0017](demo/demo_test2_0017.gif)

**test_0003** — oracle (độ sâu GT), RGB-clean, RGB-PPO v1, B1:

![test_0003](demo/demo_test1_test_0003.gif)

Video gốc: [`demo/demo_test2_0017.mp4`](demo/demo_test2_0017.mp4), [`demo/demo_test1_test_0003.mp4`](demo/demo_test1_test_0003.mp4).

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `diffdodge/` | Mô phỏng khả vi, sinh world, policy, loss, huấn luyện BPTT/PPO, đánh giá sim, DA2 (suy luận + tinh chỉnh), DAgger |
| `diffdodge/gz/models/` | Model Gazebo: x500 gắn camera RGB-D, rig chụp ảnh |
| `diffdodge/tests/` | Unit test (`pytest`) |
| `diffdodge_ros/` | Node ROS 2 điều khiển PX4 offboard, bộ chạy đánh giá SITL, script bật/tắt SITL |
| `scripts/` | Chạy đánh giá, khoá protocol test, phân tích ghép cặp (McNemar), các chuỗi thí nghiệm |
| `demo/` | Video demo bay SITL |

## Cài đặt

- Python 3.12, PyTorch (CUDA), `transformers`, `numpy`, `opencv-python`, `pytest`.
- Cho SITL: PX4-Autopilot v1.15.4, Gazebo Harmonic, ROS 2 Jazzy, `ros_gz_bridge`, Micro XRCE-DDS Agent.
- Đường dẫn dữ liệu mặc định là `/home/sup/data/diffdodge` (world, checkpoint, trọng số DA2); sửa trong script nếu đặt nơi khác.

## Sử dụng

```bash
# Sinh world
python -m diffdodge.worlds --split dev --n 100 --out $DATA/worlds

# Huấn luyện BPTT (60 phút trên GPU)
python -m diffdodge.train_bptt --device cuda --budget-min 60 --seed 0 --out $DATA/ckpt/bptt_s0 \
  --dev-pool $DATA/worlds/dev_pool.pt --main-pools $DATA/worlds/train_medium_pool.pt

# Đánh giá trong sim
python -m diffdodge.eval_sim --policy $DATA/ckpt/bptt_s0 --pool $DATA/worlds/dev_pool.pt \
  --split dev --system bptt_clean --train-seed 0 --device cuda --out runs/sim

# Đánh giá SITL (PX4 + Gazebo), so sánh ghép cặp nhiều hệ trong cùng batch
bash scripts/v3/sitl_dev.sh runs/sitl 60 oracle=$DATA/ckpt/bptt_s0 rgb_clean=$DATA/ckpt/bptt_s0
python scripts/v3/paired_filtered.py runs/sitl oracle rgb_clean

# Unit test
python -m pytest -q diffdodge/tests
```

Tuỳ chọn khi bay (chỉ cho split dev/train): `--depth-xform-for SYSTEM=A,DELTA` cho policy thấy độ sâu `A·d − DELTA`.

## Kết quả

**Test niêm phong (test3, 60 world, SITL):**

| Hệ | Thành công |
|---|---|
| Oracle (độ sâu GT) | 40/60 (66,7 %) |
| RGB (DA2 + BPTT) | 25/60 (41,7 %) |
| RGB (DA2 + PPO) | 22/60 (36,7 %) |
| Baseline follow-the-gap | 20/60 (33,3 %) |

BPTT đạt 80 % thành công trên dev sim nhanh hơn PPO (trung bình 2.115 s so với 2.863 s; 3/3 so với 2/3 seed).

**Thăm dò sau test3 (180 world dev mới, SITL, ghép cặp):**

| Cấu hình | Thành công |
|---|---|
| RGB gốc | ≈ 45 % |
| RGB + lệch độ sâu 0,1 m khi bay | ≈ 54–56 % |
| Oracle (cùng policy) | ≈ 67–72 % |

Nút thắt chính của hệ RGB là độ sâu đơn mắt ước lượng xa vật cản ở cự ly gần; trần của policy với độ sâu hoàn hảo khoảng 70 % trên SITL.
