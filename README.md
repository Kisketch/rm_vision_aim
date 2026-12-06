# rm_vision_aim

面向 **RoboMaster** 的极简高性能视觉识别与预测库：**三监测点（左灯条 + 右灯条 + 数字）联合拟合 + 原生 `TinyOnnxMlp` + 13 维整车 EKF 预测 + `1920×1080` 实时遥测函数看板**。

![1920x1080 实时延迟与拟合函数看板效果预览](docs/assets/dashboard_opt_preview.jpg)

---

## 核心特性

1. **三监测点 4 级联合拟合（大俯仰 / 侧倾 / 遮挡鲁棒 + 0 误检）**：
   - **Tier 1 (`2L`)**：标准双灯条配对 + PCA 亚像素角点细化 + MLP 分类。
   - **Tier 2 (`2L+D`)**：75° 大俯仰双灯条被压缩时，利用数字外接框反推高度并 Cross-Fit 重建四角点。
   - **Tier 3 (`1L` / `1L+D`)**：遮挡或出画仅剩单灯条时，结合先验偏航、透视剪切及 3 项平面不变量反推完整装甲板；大俯仰 `1L+D` 保留 2D IPPE 深度避免距离虚高。
   - **Tier 4 (`0L+D`)**：跟踪态短时（`digit_only_max_streak = 15`）无灯条纯数字定位（带暗背景环对比度与高置信门限，实测灭灯 / 纯背景严格 `0` 误检）。
2. **零 `opencv_dnn`、零 `protobuf` 与鸽笼极速扫描**：
   - 手写轻量 `TinyOnnxMlp` 直接解析并执行 `model/mlp.onnx`（`784 → 120 → 84 → 8`），首层转置稀疏累加 + 栈上预处理。
   - **偶行鸽笼预扫描 + 紧致 `active_roi` 位与腐蚀 + 成员级缓存复用**：`1440×1080` 空背景全帧扫描均耗 **`0.03~0.09 ms`**（较传统流水线提速 **`25×`**），正常跟踪均耗 **`0.27~0.94 ms`**。
   - 提供纯核心实车版 `plate_headless`（仅链接 `opencv_core/imgproc/calib3d` + 海康 MVS SDK），实测峰值常驻内存仅 **`~27.5 MB`（`28,136 KB`）**，切至 `165 Hz` 仍保持常数级内存占用。
3. **13 维整车 EKF + `1920×1080` 函数看板（`--dashboard`）**：
   - 含 Z-对称垂直法向机动自适应 Singer 阻尼与单板冻结机制。
   - `--dashboard` 实时同屏绘制时间延迟函数 $L(t)$、3D PnP-vs-EKF 拟合曲线与 $R^2$、`150 ms` 延迟补偿实际/预测轨迹曲线、拟合残差与置信度。

---

## 目录结构

```text
rm_vision_aim/
├── CMakeLists.txt
├── LICENSE
├── README.md
├── docs/
│   ├── REPRODUCE.md                      # 完整复现、硬件参数、标定与高帧率调参指南
│   ├── TESTING.md                        # 全套测试、基准压测与 12 段视频验收标准
│   └── assets/dashboard_opt_preview.jpg  # 1920x1080 实时函数看板效果截图
├── scripts/
│   ├── download_dataset.sh               # 一键从 GitHub Release v1.0.0 拉取大视频与标定数据
│   └── run_video_regression.sh           # 一键顺序回归全部实测录像
├── config/
│   └── blue_plate4.yaml                  # 6 mm 镜头标定参数与蓝 4 号小装甲板配置
├── include/autoaim/                      # 核心头文件 (detector, pose, tracker, mvs_camera, dashboard)
├── src/                                  # 核心源码 + plate_headless (headless_main.cpp) + plate_test (main.cpp)
├── model/                                # mlp.onnx (420 KB) + label.txt
├── data/
│   ├── images/                           # 静态测试样图 (plate4_blue_on.jpg, plate4_off.jpg)
│   ├── calibration/                      # 23 张棋盘格相机标定原图 (Release 提供)
│   └── videos/                           # 12 段实测录像 (Release 提供)
└── outputs/                              # 1920x1080 最终函数看板演示视频 (Release 提供)
```

> 为保持 Git 仓库轻量（`~1 MB`，秒级 `clone`），体积较大的 **12 段原始录像（`540 MB`）**、**23 张棋盘格标定图（`48 MB`）** 与 **高清函数看板成品视频（`250 MB`）** 托管于本仓库 [GitHub Release v1.0.0](https://github.com/Kisketch/rm_vision_aim/releases/tag/v1.0.0)，通过 `./scripts/download_dataset.sh` 一键拉取校验。

---

## 快速开始

### 1. 克隆代码与编译

```bash
git clone https://github.com/Kisketch/rm_vision_aim.git
cd rm_vision_aim

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT=/opt/MVS
cmake --build build -j"$(nproc)"
```

### 2. 立即验证（无需下载大视频）

```bash
# 实车无界面版：1440x1080 空扫描 + 检出 + 内存占用自检 (~28 MB RSS)
./build/plate_headless --config config/blue_plate4.yaml --self-test

# 静态亮灯 / 灭灯样图验证
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_blue_on.jpg --no-gui
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_off.jpg --no-gui

# 13 项合成极端视角/俯仰/遮挡/白墙干扰与 150ms EKF 基准测试
./build/plate_test --config config/blue_plate4.yaml --benchmark
```

### 3. 下载录像、标定集与看板演示视频

```bash
# 下载全部 (演示视频 250MB + 12段原始录像 540MB + 23张标定图 48MB + SHA256校验)
./scripts/download_dataset.sh

# 或按需仅下载高清函数看板视频 / 原始录像：
./scripts/download_dataset.sh --demo
./scripts/download_dataset.sh --videos
```

### 4. 跑完整 12 段录像回归或上车运行

```bash
# 批量回放 data/videos/ 下全部 12 段录像
./scripts/run_video_regression.sh

# 上车无界面部署（推荐，仅 ~27.5 MB 内存）
./build/plate_headless --config config/blue_plate4.yaml

# 实机带窗口调试（支持录像/截图/看板）
./build/plate_test --config config/blue_plate4.yaml
```

---

## 核心实测性能摘要

- **内存占用（1440×1080 Release）**：`plate_headless` 峰值 `27.5 MB`（`28,136 KB`），较带图形/DNN 原版（`99.5 MB`）减少 `72.4%`；升至 `165 Hz` 仅增约 `~3 KB` 历史队列。
- **单帧速度**：`rec_20261206_042352.avi`（1379 帧无目标）全帧扫描均耗 **`0.09~0.10 ms`**（`0` 误检）；`rec_20261206_160645.avi`（1190 帧近中距离高速机动）全流程均耗 **`0.48 ms`**、峰值 `4.82 ms`，检出率 `99.08%`、追踪率 `99.50%`。
- **详细教程与完整数据**：
  - 完整复现、硬件尺寸、标定与 `165 Hz` 调参指南 -> [docs/REPRODUCE.md](docs/REPRODUCE.md)
  - 完整测试指南、基准与 12 段录像基线表 -> [docs/TESTING.md](docs/TESTING.md)
