# 复现指南（REPRODUCE）

本文档说明如何从零搭建运行环境、恢复数据集与相机标定参数，并完整复现本项目的精度、低内存表现以及 `1920×1080` 函数看板演示视频。

---

## 1. 测试软硬件环境与物理参数

### 软件依赖
- **操作系统**：Ubuntu 22.04.5 LTS（x86_64，纯 CPU 推理与解算，不依赖 GPU）
- **编译器与构建工具**：GCC/G++ 11+（C++17）、CMake `>= 3.16`
- **OpenCV**：`4.5.4`（仅需 `core imgproc calib3d`；若编译带回放/GUI 的 `plate_test`，额外需要 `imgcodecs highgui videoio`；**无需 `opencv_dnn` 与 `protobuf`**）
- **海康工业相机 SDK**：Hikrobot MVS（默认路径 `/opt/MVS`）

Ubuntu 下安装构建依赖：
```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libopencv-dev curl
```
海康 MVS SDK 需从海康机器人官网下载 Linux x86_64 `.deb` 安装至 `/opt/MVS`（或在配置 CMake 时通过 `-DMVS_ROOT=<自定义路径>` 指定）。

### 相机与装甲板物理参数（已固化于 `config/blue_plate4.yaml`）
- **相机型号**：海康 `MV-CS016-10UC`，分辨率 `1440×1080`，`6 mm` 定焦镜头
- **实测内参（经 18 张高清晰棋盘格标定，`RMS = 0.175 px`）**：
  - `fx = 1748.6161`, `fy = 1748.5958`, `cx = 705.5535`, `cy = 553.4645`
  - `dist = [-0.081666, 0.112369, 0.000572, -0.001226, 0.0]`
- **蓝色 `#4` 小装甲板实测几何**：
  - 左右灯条外沿间距 `14.0 cm`（中心距 `13.5 cm`，配置文件 `small_light_width: 0.135`, `small_light_height: 0.055`）
  - 数字 `"4"` 贴纸外沿尺寸 `7.7 cm（宽）× 10.0 cm（高）`（对应 `digit_bar_height_ratio: 0.55`, `digit_armor_width_ratio: 1.753`）

---

## 2. 下载数据与编译

```bash
git clone https://github.com/Kisketch/rm_vision_aim.git
cd rm_vision_aim

# 1) Release 编译（开启 -O3 -march=native 与 -Wl,--as-needed）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT=/opt/MVS
cmake --build build -j"$(nproc)"

# 2) 下载 Release v1.0.0 数据集与成品演示视频（含 SHA256 校验）
./scripts/download_dataset.sh
```

下载完成后目录状态：
- `data/calibration/`：23 张相机内参标定棋盘格原图（`snap_*.png`）
- `data/videos/`：12 段实测录制视频（`rec_*.avi`）
- `outputs/demo_20261206_160645_dashboard.avi`：`1920×1080` 函数看板演示视频（`250 MB`）

---

## 3. 复现重点成果

### A. 复现实时函数看板视频（`outputs/demo_20261206_160645_dashboard.avi`）

```bash
./build/plate_test --config config/blue_plate4.yaml \
  --video data/videos/rec_20261206_160645.avi \
  --record outputs/repro_dashboard.avi \
  --dashboard --no-gui
```

输出窗口/视频包含：
- 左侧 `1280×960` 画面：识别四边框、`[1L]`/`[0L]` 融合标注、EKF 20 帧轨迹尾迹、红十字 `150 ms` 超前预测点与全片模式进度条；
- 右侧 `640×1024` 遥测面板：4 张 KPI 卡 + 时间延迟函数 $L(t)$ + EKF 3D 深度拟合（$R^2$）+ `150 ms` 延迟补偿轨迹 + 拟合残差/置信度。

### B. 复现超低内存无界面部署（`~28 MB` RSS）

```bash
/usr/bin/time -v ./build/plate_headless --config config/blue_plate4.yaml --self-test
```

可重点核对输出中的两项指标：
- `Empty full-scan avg` 约 `0.03~0.04 ms`（`fp=0`）
- `Maximum resident set size (kbytes)` 约 `28,000 KB`（`~27.5 MB`）

### C. 相机内参标定复现（可选）

使用交互模式连接相机后按 `s` 键可采集标定图至 `data/calibration/`，也可直接对 `data/calibration/snap_*.png` 用 OpenCV `cv::calibrateCamera`（固定 `CALIB_FIX_K3`）重新拟合 `K` 与畸变系数，并更新 `config/blue_plate4.yaml` 的 `camera` 字段。

---

## 4. 切换高帧率相机（如 `165 Hz`）配置建议

当相机改为 `165 Hz`（帧周期 `6.06 ms`）运行时，内存仍保持 `~28–35 MB` 常数级，仅需在 `config/blue_plate4.yaml` 同步调整时间敏感门限：
1. `camera.frame_rate: 165.0`，保证 `exposure_us <= 5000.`（当前 `2500.` 已满足）。
2. `tracker` 状态机门限按时间控制（避免 2 帧仅 `12 ms` 就切换状态）：
   - 开启 `tracking_thres_time: 0.04`（约 40 ms）或将 `tracking_thres` 从 `2` 提高到 `6`
   - 将 `lost_grace_frames` 从 `4` 调整为 `14`（保持 ~85 ms 滑行缓冲）
3. `detector.digit_only_max_streak` 可从 `15` 调整到 `45`（保持 ~0.27 s 纯数字滑行上限）。
4. 若驱动偶尔丢帧，可在 `src/mvs_camera.cpp` 中将 `MV_CC_SetImageNodeNum` 由 `2` 微调为 `3`（仅增加约 `1.5~4.7 MB`）。
5. 兜底搜索（单灯条 / 数字融合）默认按 `detector.fallback_threads: 0` 使用 OpenCV 线程池并行评估候选、按原顺序提交结果，输出与串行完全一致，只降低难帧的尾延迟。若车载电脑核数少或需要给其他进程让出 CPU，可设为 `2`~`4` 限制并发，或设为 `1` 恢复严格串行。
