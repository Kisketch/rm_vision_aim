<p align="center">
  <img src="docs/assets/logo.svg" width="160" alt="rm_vision_aim logo">
</p>

<h1 align="center">rm_vision_aim</h1>

<p align="center">
  <strong>模糊、大俯仰与遮挡下仍锁得住装甲板；无界面实车核心内存不到 30 MB。</strong><br>
  C++17 视觉自瞄与预测核心：三监测点 4 级联合拟合 → 原生零 DNN 推理 → IPPE 3D 解算 → 13 维 EKF → 1920×1080 遥测看板。<br>
  纯 OpenCV 4（不依赖 <code>opencv_dnn</code>、<code>protobuf</code>、ROS 或 Eigen），适配海康工业相机 47.5–165 Hz。
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17-3b82f6" alt="C++17">
  <img src="https://img.shields.io/badge/OpenCV-4%20(no%20DNN)-14b8a6" alt="OpenCV 4 without DNN">
  <img src="https://img.shields.io/badge/TinyOnnxMlp-784%E2%86%928-8b5cf6" alt="Native TinyOnnxMlp">
  <img src="https://img.shields.io/badge/Headless%20RSS-~28.6%20MB-10b981" alt="Headless Peak RSS 28.6 MB">
  <img src="https://img.shields.io/badge/p99%20latency-1.28%20ms-10b981" alt="p99 frame latency 1.28 ms">
  <a href="https://github.com/Kisketch/rm_vision_aim/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/release-v1.0.0-0ea5e9" alt="Release v1.0.0"></a>
  <img src="https://img.shields.io/badge/license-MIT-f59e0b" alt="MIT license">
</p>

<p align="center">
  Languages: <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/assets/dashboard_opt_preview.jpg" width="780" alt="实测录像上的 1920x1080 实时遥测函数看板"><br>
  <sub>真实录像画面（<code>demo_20261206_160645_dashboard.avi</code> 第 350 帧，左侧 <code>1440×1080</code> 源画面，整体 <code>1920×1080</code> HUD）。展示 <code>1L</code> 单灯条融合标注、时间延迟函数 <code>L(t)</code>（<code>0.70 ms</code> / <code>1377 FPS</code>）、PnP-vs-EKF 3D 深度拟合（<code>R² = 0.930</code>）与 <code>150 ms</code> 延后核对预测轨迹。可通过 <code>--video ... --record ... --dashboard</code> 一键复现。</sub>
</p>

---

## 一览

- **它做什么。** 在每一帧通过左灯条、右灯条、数字 `"4"` 三个监测点检测装甲板，结合 6 mm 实测内参求解 3D 位姿，用 13 维自适应 EKF 完成整车跟踪与 `150 ms` 超前预测，并可选输出 `1920×1080` 实时函数看板。
- **为什么大俯仰与遮挡还能跟住。** 传统双灯条匹配只要缺一根灯条或遇到 75° 大俯仰就会掉框。本检测器按 `2L → 2L+D → 1L/1L+D → 0L+D` 四级无缝退化，在侧倾/遮挡实测片段上额外挽回 **+35.8 ~ +67.6 个百分点**检出率，同时在 1,379 帧灭灯纯背景负样本中保持严格 **0 误检**。
- **为什么能压到 ~28 MB 与亚毫秒延迟。** 用手写 220 行纯 C++ ONNX `Gemm+Relu` 引擎（`TinyOnnxMlp`）替换 `opencv_dnn` 与 `libprotobuf`，配合偶行鸽笼预扫描与成员级缓存复用，使空背景全帧扫描提速 **25×**（`2.28 → 0.09 ms`，`plate_headless` 自检低至 `0.035 ms`），实车版峰值常驻内存（RSS）骤降 **72.4%**（`101.9 → 27.5 MB`）。
- **为什么每项指标都可复验。** 静态样图与 13 项极端合成用例随仓即跑；全套 12 段原始录像（`540 MB`）、23 张标定原图（`48 MB`）及 `1920×1080` 演示成品视频（`250 MB`）托管于 [Release `v1.0.0`](https://github.com/Kisketch/rm_vision_aim/releases/tag/v1.0.0)，脚本自带 SHA-256 校验。

- **本版新增（13 段录像，对本轮起点）。** **150 ms 超前预测的方向误差 RMS `74.3 → 55.1 mrad`（−26%）、p90 `129.9 → 91.5 mrad`（−30%）**：目标消失时速度衰减、单灯条帧改为测量看见的那根灯条、单板转动角速度回落、往返（躲闪）运动按折返点做谐振外推；手持来回晃动的三段录像中位误差减半。**双灯条重投影误差 `2.46 → 1.54 px`**（模型灯条长度按实测发光长度标定为 52 mm）。**检测 p99 延迟 `1.96 → 1.28 ms`（−35%）、平均 `0.41 → 0.30 ms`**，所有输出逐帧不变（其中 `INTER_AREA` 缩图按 OpenCV 逐位重写）。另有：每项改动的实测记录见 [docs/IMPROVEMENT_LOG.md](docs/IMPROVEMENT_LOG.md)，一条命令评测全部录像的 [`scripts/eval_suite.py`](scripts/eval_suite.py)，回归闸门增加方向误差门限，相机内参必填、代码默认值与配置文件对齐，CI 编译与测试。**跟踪器号码多帧投票**：误读不再打断跟踪，号码错误的跟踪帧 `16 → 0`。
- **上一版。** 难帧兜底搜索改为"并行推测评估、按原顺序提交"，并去掉 ROI 未命中后的重复计算：12 段录像全部帧的 p99 延迟 **`3.73 → 1.89 ms`**、最坏帧 **`10.74 → 4.78 ms`**（落入 `165 Hz` 的 `6.06 ms` 预算），检测结果逐帧不变。相机支持**拔插自动重连**，曝光时间戳改用**设备时钟**，补上约 `5.4 ms` 的读出与 USB 传输延迟。`plate_test` 与 `plate_headless` 共用同一 `Pipeline`，`ctest` 一键跑单元测试与录像回归闸门。

![优化效果：单帧延迟与峰值常驻内存对比](docs/charts/latency_memory.svg)

![上一版尾延迟对比：全部帧延迟分位数与逐段 p99，v1.0.0 vs 上一版（本版数字见"实测数据"）](docs/charts/tail_latency.svg)

整套代码围绕实车视觉节点最关键的三件事设计：**几何约束**——将左右灯条与数字贴纸视为耦合平面特征，而非要求双灯条时刻完整；**轻量驻留**——剥离冗余 DNN/GUI 动态库并消除热路径堆分配，让 `165 Hz` 下单帧仍留有 `5 ms` 以上余量且常驻 `< 30 MB`；**数据闭环**——所有标定、极端合成角例与 13 段真实录像均有脚本和冻结基准对照。完整图表与数据见 [实测数据](#实测数据)。

## 快速上手

Ubuntu 22.04+（Linux）、CMake ≥ 3.16、C++17 编译器、OpenCV 4 与海康 MVS SDK（`/opt/MVS`，仅实时相机需要：未安装时自动关闭相机模式，录像/图片/基准/自检照常可用）。克隆编译后可先离线秒测，再拉取 Release `v1.0.0` 视频包：

```bash
git clone https://github.com/Kisketch/rm_vision_aim.git
cd rm_vision_aim

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT=/opt/MVS
cmake --build build -j"$(nproc)"

./build/plate_headless --config config/blue_plate4.yaml --self-test
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_blue_on.jpg --no-gui
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_off.jpg --no-gui
./build/plate_test --config config/blue_plate4.yaml --benchmark
(cd build && ctest --output-on-failure)   # 单元测试 + 自检（有录像时附带录像回归闸门）

./scripts/download_dataset.sh
./scripts/run_video_regression.sh
```

若只想下载最终成品看板视频：执行 `./scripts/download_dataset.sh --demo`。若希望基于原始录像自行重绘看板：

```bash
./build/plate_test --config config/blue_plate4.yaml \
  --video data/videos/rec_20261206_160645.avi \
  --record outputs/repro_dashboard.avi \
  --dashboard --no-gui
```

**Release `v1.0.0` 数据资产**（由 `scripts/download_dataset.sh` 自动完成 SHA-256 校验）：

| 资产文件 | 体积 | 内容 | 用途 |
|---|---:|---|---|
| `demo_20261206_160645_dashboard.avi` | 250 MB | `1920×1080` MJPG，1,190 帧（`47.49 fps`） | 最终优化版实时函数看板演示视频（`L(t)`、`R²`、150 ms 轨迹） |
| `rm_vision_aim_raw_videos.tar` | 540 MB | 12 段 `rec_*.avi` 原始录像（共 `16,985` 帧） | 海康工业相机全量回归验证集 |
| `rm_vision_aim_calibration_snaps.tar` | 48 MB | 23 张 `snap_*.png` 棋盘格原图 | `6 mm` 镜头相机内参标定数据（`RMS = 0.175 px`） |
| `SHA256SUMS.txt` | 298 B | SHA-256 校验清单 | 下载完整性核验 |

## 目录

- [一览](#一览) · [快速上手](#快速上手)
- [设计理据](#设计理据) — 各阶段工作原理、实测翻车案例与对应修复
- [实测数据](#实测数据) — 相机标定、内存与延迟对比、本版精度与延迟、13 段录像及 13 项合成基准
- [仓库结构](#仓库结构)
- [构建、运行与 165 Hz 部署](#构建运行与-165-hz-部署)
- [局限与开放问题](#局限与开放问题)
- [文档](#文档) · [许可证](#许可证)

## 设计理据

![流水线：一帧 1440×1080 图像到 150 ms 3D 预测全流程](docs/diagrams/pipeline.svg)

各阶段在压低耗时与内存的同时，重点封堵真实赛场录像暴露出的边界故障。

### 三监测点 4 级联合拟合（`2L → 2L+D → 1L/1L+D → 0L+D`）

常规画面下算法通过双灯条配对与 `28×28` 数字分类确定目标（`2L`）。但高速机动、边界出画或 `75°` 大俯仰下，灯条常被压缩或局部遮挡，而反光 `"4"` 贴纸仍清晰可见。`ArmorDetector` 按四级退化拟合完整四角点：

1. **Tier 1 (`2L`)**：标准双灯条几何配对 + PCA 轴亚像素角点细化（`refine_corners: 1`）+ 过曝断裂灯条合并（`merge_split_lights: 1`）。
2. **Tier 2 (`2L+D`)**：`75°` 大俯仰双灯条纵向压扁时，利用数字框垂向尺寸反推真实高度并 Cross-Fit 重建装甲板角点（`75°` 合成用例置信度 `1.0000`）。
3. **Tier 3 (`1L` / `1L+D`)**：仅剩单侧灯条时，`inferArmorFromSingleBar` 结合**先验偏航角**（`last_yaw`）、**透视剪切**（`single_light_shear_enable`）与**灯条锚定滚转角**重建另一半装甲板。
4. **Tier 4 (`0L+D`)**：跟踪态允许短时无灯条纯数字续跟（`digit_only_max_streak = 15`，叠加 `0.90` 高置信度与暗背景环对比度校验）。

**由真实缺陷录像驱动的针对性修复：**

- **大俯仰 `1L+D` 测距虚高修复。** 早期把数字框延展角点直接送入 PnP 会导致大俯仰俯视时距离外推偏大。启用 `clipped_bar_depth_guard: 1` 约束回 2D IPPE 深度后，消除距离跳变并在 `75° pitch 1L+D` 用例稳定保持 `0.9899` 置信度。
- **`042304` 录像误融合抑制。** `042304` 原始存在 `f810/f1001` 误触发单灯条融合的问题（整段检出率一度卡在 `80.35%`）。加入三项平面透视不变量约束——`(1)` 暗背景环正向对比度、`(2)` 数字与灯条高比约束（`0.55`）、`(3)` 装甲宽高比门控（`digit_armor_width_ratio = 1.753`）——将 `rec_20261206_042304.avi` 检出率由 **80.35% 提升至 87.04%**（追踪率 `83.22% → 87.38%`，`150 ms` 误差 `5.45 → 5.39 cm`），同时保持负样本零误检。
- **ROI 内重复回退剔除。** 在局部 ROI 已有稳健 `2L` 命中时阻止冗余 `1L` 计算，减少不必要分类开销。

### 零 `opencv_dnn` 原生 `TinyOnnxMlp` 与鸽笼极速扫描

实测表明，`cv::dnn::readNetFromONNX` + `libprotobuf` 导致常驻内存偏高（`~101.9 MB`），且未加筛选的 `1440×1080` 逐像素颜色阈值+形态学在无目标帧也要耗去 `~2.28 ms`。

- **纯 C++17 原生引擎 `TinyOnnxMlp`。** `model/mlp.onnx`（`420 KB`）结构为标准 `784 → 120 → 84 → 8` 的 `Gemm + Relu` 网络。`TinyOnnxMlp` 直接解析权重并做 `W1` 转置，只针对二值图 `{0, 255}` 非零像素在栈上完成稀疏累加。`plate4_blue_on.jpg` 置信度与 OpenCV DNN **逐位一致（`0.999979`）**，12 段录像全部检出统计零偏差。
- **偶行鸽笼预扫描与持久缓存复用。** 按 `min_light_length` 抽屉原理先顺序扫偶行跳过空白行，锁定紧凑 `active_roi` 后直接在 `uint8_t*` 行指针上手写位与 `1×3` 腐蚀，并通过成员级缓存（`mask_vec_`、`morph_vec1_`、`morph_vec2_`）及按需掩码标志 `DetectorDebug::want_mask` 消灭热路径 `malloc/free`。
- **实车无界面版 `plate_headless`。** 仅链接 `opencv_core`、`opencv_imgproc`、`opencv_calib3d` 与海康 `libMvCameraControl`，开启 `-O3 -march=native -Wl,--as-needed` 后峰值 RSS 从 `101.9 MB` 降至 **27.5 MB**（`28,136–28,484 KB`）。

### 3D 位姿解算与 13 维整车 EKF

`PoseEstimator` 基于 `6 mm` 实测内参（`fx ≈ 1748.6 px`，`RMS = 0.175 px`）调用 `SOLVEPNP_IPPE`，结合正深度与合理俯仰角筛选候选解，再配合先验连续性（`yaw_prior_weight: 0.15`）作由粗到细偏航角搜索。

**装甲板模型含滚转（`pose.estimate_roll: 1`）。** 旧模型只有偏航与固定俯仰，板子在画面里一倾斜就拟合不上，倾斜会被误算成偏航（约每 1° 倾斜带出 1.5° 假偏航）：13 段录像中只有 27% 的帧倾斜小于 2°，重投影误差随倾斜线性增大（相关系数 0.90，倾斜 10–15° 时达 27 px）。现在滚转从 IPPE 解取初值，在偏航搜索后细化，再回头细化一次偏航：重投影误差中位数 **`13.0 → 2.7 px`** 且不再随倾斜变化，双灯条偏航逐帧噪声降低 **36%**，测距不受影响。设为 `0` 时逐帧还原旧结果。可用 `scripts/pose_report.py` 复核。

`WholeRobotTracker` 维护 13 维状态量并包含两项核心稳定性机制：
- **各向异性观测噪声**：横向角度噪声紧凑（`pixel_noise = 1.0 px`），径向深度分配较大方差。
- **Z 对称垂向法向机动自适应 Singer 阻尼**：急停折返时通过 `nis_manoeuvre_thres: 7.5` 与 `manoeuvre_damp_gain: 0.8` 收敛速度过冲；`150 ms` 匀速测试 3D 预测误差降低 **`57.0%`**。
- **双模式切换**：单板台架测试采用 `armors_num: 1`、`obs_freeze_scale: 0.05`；实车 4 板小陀螺切为 `armors_num: 4`、`obs_freeze_scale: 1.0`（四板陀螺合成用例 3D 误差下降 **`21.7%`**）。

### 150 ms 超前预测：滑行、单灯条与往返运动

逐项归因 150 ms 预测误差后（[docs/IMPROVEMENT_LOG.md](docs/IMPROVEMENT_LOG.md) 阶段 1），做了四处改动，都可在配置里关掉：
- **滑行时速度衰减（`tracker.coast_tau: 0.1`）。** 目标短暂丢失（最长 0.4 s）时原来按最后速度一直外推，曾把预测点推出 1.5 m。现在无匹配的帧里中心速度按 0.1 s 时间常数回落；整车自旋角速度不衰减。
- **单灯条帧测量看见的那根灯条（`tracker.single_bar_measurement: 1`）。** 只看见一根灯条时，另一半按宽度假设补全，数字分类器对一段宽度都给出高置信度，补全结果逐帧在两个宽度间跳，中心随之摆动、跟踪器把它当成运动。检测时记下哪一侧是真灯条，跟踪器改为测量这根灯条的位置（偏航进入雅可比）：050359 方向误差 RMS `22.3 → 8.9 mrad`、125250 `13.0 → 6.4 mrad`。
- **单板转动角速度回落（`tracker.yaw_rate_tau: 0.5`，仅 `armors_num: 1`）。** 手转或底盘转动的单块装甲板会停，原来的转速估计却一直保持、偏航过冲约 12°。
- **往返运动的谐振外推（`tracker.reciprocation_enable: 1`）。** 机器人会刻意左右变向躲弹，直线外推在每次折返都冲过头。某个轴最近三次折返的半周期、摆幅稳定（且摆幅 ≥ 3 cm）时，该轴的超前预测改为以最近两个折返点中点为中心的谐振子外推，否则维持原预测；只改输出预测、不改滤波状态。三段手持来回晃动录像中位误差 `84 / 84 / 68 → 43 / 39 / 35 mrad`，非往返录像几乎不触发。
- **跟踪器号码多帧投票（`tracker.label_vote: 1`）。** 极端俯仰或侧转把"4"压扁时，约 0.5% 的检出会读成 outpost / 2 / 3。原来这样的一帧对跟踪器就是漏帧，跟丢后若恰好从误读帧重新起跟，号码就一直是错的。现在：预测位置附近（0.18 m 且马氏距离² ≤ 9）的同色装甲板无论读成几号都更新航迹；每次读数按分类置信度的对数几率加权投票（置信度 0.999 计 1 帧，0.5 计 0），票数随时间半衰（2 s）并封顶（0.6 s）；另一个号码领先超过 0.04 s 才换号；跟丢后 1 s 内在原处重新起跟的航迹继承旧航迹的票。13 段录像中号码错误的跟踪帧 `16 → 0`，跟踪中断 `36 → 31`。

**灯条有效长度（`pose.small_light_height: 0.052`）。** 把拟合出的装甲板投影回图像：板宽完全吻合，但检测到的灯条比 55 mm 的模型短 3–5%（角点细化的边缘落在光晕内侧）。按重投影误差最小标定为 52 mm：双灯条重投影中位数 `2.46 → 1.54 px`，偏航帧间噪声 −8%，距离噪声 −3%。

### 相机：拔插自动重连与设备时钟曝光时间戳

`MvsCamera`（[src/mvs_camera.cpp](src/mvs_camera.cpp)）的两项改进均在海康 `MV-CS016-10UC` 上实测（详见 [PR #1](https://github.com/Kisketch/rm_vision_aim/pull/1)）：
- **拔插自动重连。** SDK 断开事件、`MV_CC_IsDeviceConnected`、连续取帧错误或 `2 s` 无帧，任一触发即判定掉线；随后关闭句柄，按 `0.25 → 0.5 → 1 → 2 s` 退避重新枚举，只接受同一序列号，重开后恢复曝光、增益、帧率、白平衡等全部设置（运行中调过的值也会恢复）。实测拔线后 `0.2 s` 内检测到，插回约 `1 s` 恢复满帧率；重连等待中 `SIGINT` 约 `130 ms` 退出。`grab()` 返回 false 只表示"暂时没有帧"，主循环不会因掉线退出。
- **设备时钟时间戳。** 旧时间戳取的是帧到达主机的时刻，漏掉了曝光结束到整帧到达之间的读出与 USB 传输（整帧约 `5.4 ms`），还混入了主机调度抖动（有并行负载时单帧最多晚 `37 ms`）。现在由设备时钟（`10 ns` 计数，自动跟踪 `+50…70 ppm` 漂移，见 [device_clock.hpp](include/autoaim/device_clock.hpp)）推算曝光中点，不受主机负载影响。传输延迟默认按载荷估算，可用 `camera.transfer_latency_us` 覆盖；设 `AUTOAIM_CAMERA_TS_STATS=<秒>` 可周期打印新旧时间戳差值分布与时钟漂移。
- **默认 165 fps。** `camera.frame_rate` 默认 `165`（原 `47.5`）。在同一段 165 fps 录像上和模拟的 47.5 fps 对比，按每 1 ms 一次瞄准（超前时间计入最新帧已过去的时间）计算：方向误差 RMS `24.9 → 22.3 mrad`（−10%），小装甲板命中 `92.2 → 93.1%`；约 7 成来自"瞄准时手上的帧更新"，3 成来自估计更准。原来按帧数计的确认/宽限改为按时间（`tracking_thres_time: 0.042`、`lost_grace_time: 0.095`），在 47.5 fps 录像上逐帧不变。虚拟机内实测帧间隔 `6.07 ms`、0 迟到帧、处理最大 `1.29 ms`。原始录像改为自写的 Motion-JPEG AVI（`imencode` 约 `2.5 ms`/帧，`cv::VideoWriter` 跟不上 165 fps），并写 `rec_*.stamps.csv` 记录每帧曝光时间；回放按它计时，`--emulate-fps 47.5` 可在同一段 165 fps 录像上模拟低帧率相机做对比。见 [docs/TESTING.md](docs/TESTING.md) 5.7。

### 实时 `1920×1080` 遥测函数看板（`--dashboard`）

由 `include/autoaim/dashboard.hpp` 与 `src/dashboard.cpp` 实现双栏实时同屏渲染，无需事后导表即可直观看懂收敛与耗时分布：
- **左栏 `1280×960`**：装甲四角框、`[1L]`/`[0L]` 融合标签、20 帧 EKF 轨迹尾迹、`150 ms` 超前红十字预测点与进度条。
- **右栏 `640×1024`**：4 张核心 KPI 卡、时间延迟函数 $L(t)$（含 `165 Hz = 6.06 ms` 预算线）、PnP-vs-EKF 3D 深度曲线与滑窗拟合度 $R^2$、`150 ms` 延后核对真实/预测对比曲线及残差序列。

## 实测数据

### 相机内参与物理几何参数（`config/blue_plate4.yaml`）

从 `data/calibration/` 中 `23` 张原始棋盘格内筛选 `18` 张高清晰图像用 `cv::calibrateCamera`（固定 `CALIB_FIX_K3`）实测：

| 项目 | 实测数值 | 说明 |
|---|---|---|
| 工业相机 | 海康 `MV-CS016-10UC` | `1440×1080` BGR，`exposure_us: 2500`，`gain_db: 14.0`，录像 `47.5 Hz`（支持 `165 Hz`） |
| 镜头与内参 | `6 mm`（`fx = 1748.6161`, `fy = 1748.5958`, `cx = 705.5535`, `cy = 553.4645`） | `18/23` 张棋盘格，`RMS = 0.175 px` |
| 畸变系数 (`k1, k2, p1, p2, k3`) | `[-0.081666, 0.112369, 0.000572, -0.001226, 0.0]` | `CALIB_FIX_K3` 拟合结果 |
| 小装甲板几何（蓝 `#4`） | 灯条中心距 `13.5 × 5.5 cm`（外沿 `14.0 cm`） | `small_light_width: 0.135`, `small_light_height: 0.052`（角点细化测到的有效发光长度，见上文） |
| 数字 `"4"` 贴纸外形 | `7.7 cm（宽）× 10.0 cm（高）` | `digit_bar_height_ratio: 0.55`, `digit_armor_width_ratio: 1.753` |

### 精简优化前后对比与 `165 Hz` 资源开销（v1.0.0 与上一版）

Ubuntu 22.04.5 LTS（Intel Core Ultra 9 275HX 单线程 Release `-O3 -march=native`）下通过 `/usr/bin/time -v` 与内置计时实测：

| 测试负载 | 优化前（`opencv_dnn`） | `plate_test`（优化后） | `plate_headless`（优化后） | 变化幅度 |
|---|---:|---:|---:|---|
| 空背景全帧扫描（`042352.avi`，1,379 帧） | `2.28 ms`（系统总耗时 `3.00s`） | `0.09–0.10 ms`（系统 `0.29s`） | `0.032–0.038 ms`（`--self-test`） | **提速 `25×`**（`0 FP`） |
| 实测高速机动录像（`160645.avi`，1,190 帧） | `0.91 ms`（系统总耗时 `0.89s`） | `0.48 ms`（峰值 `4.82 ms`，系统 `0.42s`） | — | **提速 `1.9×`** |
| 中距合成基准 Full / ROI（`--benchmark`） | `1.55 ms` Full | `0.21–0.27 ms` Full / `0.15–0.18 ms` ROI | `0.178 ms` 全流程（`200/200`） | **提速 `5.7×–7.4×`** |
| 峰值常驻内存（`VmHWM`） | `97.6–101.9 MB` | `86.5–90.5 MB` | **`27.5–27.8 MB`**（`28,136–28,484 KB`） | **内存降 `72.4%`** |
| `165 Hz` 高帧率扩展（帧周期 `6.06 ms`） | — | — | **恒定内存（`match_hist_` 仅增 `~3 KB`）** | 算力余量 `6.4×–60×` |

**上一版：兜底链路尾延迟优化（检测结果逐帧不变）。** 平均耗时早已够低，真正威胁 `165 Hz` 预算的是难帧：每帧耗时约等于 `0.3 ms + ~50 µs × 数字分类次数`，单灯条/数字融合兜底一帧最多要分类 160 次。对此做了三件事，且**全部保持输出逐位一致**：
- ROI 未命中、转全帧重扫时，不再重复评估 ROI 那一遍已经失败的灯条和灯条对；
- 兜底候选彼此独立，改为"并行推测评估、按原顺序提交"（`detector.fallback_threads`，`0` 为自动，`1` 为严格串行）；
- 热点微优化：分位数用直方图代替 4 次 `nth_element`，角点 PCA 跳过权重恰为 0 的背景像素，分类器缓冲区改为线程局部。

全部 12 段录像（16,985 帧）上交替运行 3 轮、逐帧取中位数的 A/B 结果：

| 指标 | 优化前 | 优化后 | 变化 |
|---|---:|---:|---|
| 平均 / p50 | `0.456 / 0.336 ms` | `0.370 / 0.330 ms` | 平均 `−19%` |
| p95 / p99 | `1.20 / 3.73 ms` | `0.67 / 1.89 ms` | `−44% / −49%` |
| p99.9 / 最坏帧 | `6.06 / 10.74 ms` | `3.13 / 4.78 ms` | 最坏帧落入 `165 Hz` 的 `6.06 ms` 预算 |
| 单帧 > 2 ms 的帧数 | `680` | `129` | `−81%` |
| 检出 / 追踪 / 150 ms 误差 | — | 与优化前**逐帧完全相同** | `0` 帧差异 |

最重的 `042304` 录像上，总 CPU 时间也没有因并行而增加（user `6.24 → 5.45 s`）：精确微优化省下的计算量超过了推测评估的额外开销。复现方法见 [docs/TESTING.md](docs/TESTING.md) 第 4 节。

### 本版：精度、拟合与延迟（13 段录像，本轮起点 → 现在）

本机（VMware 虚拟机，12 vCPU，Intel Core Ultra 9 275HX，Release `-O3 -march=native`）用 [`scripts/eval_suite.py`](scripts/eval_suite.py) 测量；精度在 12 段正样本上合计（18,307 帧），延迟为串行回放三轮、逐帧取中位数。

| 指标 | 本轮起点 | 现在 | 变化 |
|---|---:|---:|---:|
| 检出率 / 追踪率 | `95.23% / 95.26%` | `95.24% / 95.33%` | 持平 |
| **150 ms 方向误差 RMS / p50 / p90（mrad）** | `74.3 / 15.8 / 129.9` | **`55.1 / 13.1 / 91.5`** | **`−26% / −17% / −30%`** |
| 150 ms 位置误差 RMS（cm） | `14.03` | `9.31` | `−34%`（部分来自灯条长度标定改变了深度，不同模型间不完全可比） |
| 双灯条重投影中位数（px） | `2.46` | **`1.54`** | `−38%` |
| 双灯条帧间噪声：距离 / 偏航 / 横向 | `8.0 mm / 2.69° / 3.2 mm` | `7.8 mm / 2.47° / 3.1 mm` | `−3% / −8% / −2%` |
| 检测延迟 平均 / p99 / p99.9 / 最坏（ms） | `0.41 / 1.96 / 3.17 / 4.86` | **`0.30 / 1.28 / 2.45 / 4.00`** | **`−27% / −35% / −23% / −18%`** |
| 单帧 > 2 ms 的帧数 | `159` | `36` | `−77%` |
| `plate_headless` 峰值内存 | — | `28.6 MB` | |

方向误差是瞄准真正关心的量：预测点与 150 ms 后实测点从相机看过去的夹角，不受深度噪声影响。延迟优化（[docs/IMPROVEMENT_LOG.md](docs/IMPROVEMENT_LOG.md) 阶段 4）全部逐帧不变：13 段录像的所有输出列与改动前相同，含 SIMD 关闭时的标量实现与不带 `-march=native` 的可移植构建（后者浮点末位最多差 `1e-5 m`，检出、模式、号码、跟踪状态全部相同）。代价是合成的全空帧（`--self-test`）`0.024 → 0.052 ms`，有目标的帧 `0.172 → 0.103 ms`。

### 全量 13 段实测录像回归结果（`1440×1080 @ 47.49 Hz`，`150 ms` 超前预测）

![12 段实测录像：检出挽回比例与单帧延迟（上一版数据）](docs/charts/video_regression.svg)

图为上一版的 12 段数据；下表为本版。`rec_20261209_055806` 是 2026-12-09 新录的旋转压力测试（不在 Release `v1.0.0` 中），调参时一律不看，只做留出验证；它的漏检几乎都是手转约 90° 或侧面对着相机的装甲板（[逐段归因](docs/IMPROVEMENT_LOG.md)）。延迟列为串行三轮逐帧中位数：

| 录像文件 | 帧数 | 检出率 (`2L / 1L / 0L`) | 追踪率 | 测距范围 (m) | 150 ms 角误差 RMS（阶段 0 → 现在, mrad） | 150 ms 误差 (cm) | 算法均耗 / p99 / 最坏 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rec_20261206_134758.avi` | 1515 | `98.81% (1436/61/0)` | `99.60%` | `0.47 ~ 1.13` | `120.0 → 82.7` | `8.15` | `0.28 / 1.39 / 3.05` |
| `rec_20261206_134844.avi` | 1813 | `100.00% (1805/8/0)` | `99.89%` | `0.85 ~ 1.53` | `100.6 → 63.1` | `9.77` | `0.19 / 0.25 / 3.60` |
| `rec_20261206_134933.avi` | 2959 | `95.78% (2762/72/0)` | `96.49%` | `1.03 ~ 2.37` | `102.5 → 67.2` | `18.82` | `0.17 / 0.81 / 1.92` |
| `rec_20261206_125250.avi` | 1239 | `96.61% (754/443/0)` | `97.42%` | `0.63 ~ 0.86` | `13.0 → 6.3` | `1.30` | `0.31 / 1.39 / 1.98` |
| `rec_20261206_050359.avi` | 1179 | `97.12% (348/797/0)` | `97.12%` | `0.56 ~ 0.69` | `22.3 → 9.1` | `1.07` | `0.40 / 1.16 / 3.02` |
| `rec_20261206_050426.avi` | 520 | `100.00% (335/184/1)` | `99.62%` | `0.76 ~ 1.03` | `9.0 → 8.5` | `2.25` | `0.31 / 2.10 / 2.70` |
| `rec_20261206_050328.avi` | 1342 | `91.36% (1217/9/0)` | `91.28%` | `0.36 ~ 0.86` | `6.9 → 6.8` | `0.87` | `0.40 / 1.42 / 4.00` |
| `rec_20261206_042156.avi` | 1392 | `99.21% (813/567/1)` | `99.57%` | `0.76 ~ 0.99` | `17.9 → 16.1` | `4.54` | `0.29 / 1.02 / 3.56` |
| `rec_20261206_042235.avi` | 991 | `100.00% (989/2/0)` | `99.80%` | `0.43 ~ 1.43` | `16.9 → 15.2` | `1.32` | `0.25 / 0.46 / 3.25` |
| `rec_20261206_042304.avi` | 1466 | `87.11% (722/554/1)` | `88.81%` | `0.64 ~ 1.03` | `23.7 → 18.9` | `3.54` | `0.40 / 1.29 / 2.98` |
| **`rec_20261206_042352.avi` (灭灯负样本)** | 1379 | **`0.00% (0/0/0)`** | **`0.00%`** | N/A | **`0 FP`** | — | `0.08 / 0.09 / 0.99` |
| `rec_20261206_160645.avi` | 1190 | `99.08% (1034/145/0)` | `99.50%` | `0.49 ~ 0.91` | `76.5 → 71.0` | `7.10` | `0.31 / 1.10 / 1.79` |
| `rec_20261209_055806.avi`（留出） | 2701 | `88.26% (2117/266/1)` | `89.12%` | `0.27 ~ 1.02` | `84.3 → 79.2` | `6.84` | `0.39 / 1.37 / 3.25` |

### 静态基准图与 13 项极端合成测试（`--benchmark`）

| 测试项 | 结论 | 关键指标 |
|---|---|---|
| `data/images/plate4_blue_on.jpg` | 通过（`#4 small`） | `lights=2 armors=1`，`conf=0.999979`，`dist=0.297 m` |
| `data/images/plate4_off.jpg` | 通过（零误检） | `lights=0 armors=0`（严格 `0 FP`） |
| `--benchmark` 13 项合成检测 | `13 / 13` 通过 | `75° 2L+D` (`1.0000`)、`75° 1L+D` (`0.9899`)、`0L+D` (`0.9977`)、白墙干扰 (`0 FP`) |
| `--benchmark` 150 ms EKF 机动 | 通过 | 匀速运动 `-57.0%`、静止抖动 `-17.1%`、四板陀螺 `-21.7%` 3D 误差下降 |

## 仓库结构

```text
rm_vision_aim/
├── CMakeLists.txt                       # Release 优化 (-O3 -march=native -Wl,--as-needed)、可选 MVS、ctest
├── LICENSE                              # MIT 许可证
├── README.md · README.zh-CN.md          # 中英文工程说明与实测基准
│
├── include/autoaim/                     # 核心头文件 (config, detector, pose, tracker, pipeline, mvs_camera, device_clock, dashboard, area_resize, simd, recording)
├── src/                                 # 核心源码 + main.cpp (plate_test) + headless_main.cpp (plate_headless)
│                                        #   pipeline.cpp：两个程序共用的单帧处理链（检测→PnP→救回→EKF）
│                                        #   area_resize.cpp：与 OpenCV INTER_AREA 逐位一致、约快 2 倍的缩图
│                                        #   recording.cpp：原始录像（Motion-JPEG AVI + 逐帧时间戳）与回放帧率模拟
├── tests/                               # ctest：autoaim_tests（并行兜底与串行逐位一致、缩图逐位一致、预测与跟踪等）、device_clock_tests
├── tools/camera/camera_ts_probe.cpp     # 相机实测：打戳时机与传输延迟测量（需 SDK 与相机）
├── tools/video/frame_sheet.cpp          # 离线：把指定帧拼成带帧号的缩略图（看漏检、误读）
├── .github/workflows/ci.yml             # CI：无相机 SDK 编译、ctest、合成基准
├── config/
│   └── blue_plate4.yaml                 # 6 mm 镜头标定参数、蓝 #4 尺寸与单板 EKF 参数
├── model/
│   ├── mlp.onnx                         # 420 KB 数字分类模型 (784→120→84→8)，由 TinyOnnxMlp 直读
│   └── label.txt                        # 8 类标签表
│
├── scripts/
│   ├── download_dataset.sh              # 从 Release v1.0.0 自动拉取并校验视频与标定集
│   ├── eval_suite.py                    # 一条命令评测全部录像：检出/追踪、150 ms 方向误差、位姿噪声、重投影、延迟（--serial --repeat N）
│   ├── run_video_regression.sh          # 顺序回放全部录像（可导出逐帧 CSV）
│   ├── regression_report.py             # 汇总 / 两次运行逐帧对比 / 对照冻结基准判定
│   ├── pose_report.py                   # 位姿精度与输出稳定性（偏航噪声、重投影、切换跳变）
│   ├── regression_golden.csv            # 13 段录像冻结基准（检出率、追踪率、150 ms 位置与方向误差）
│   ├── check_video_regression.sh        # ctest 录像回归闸门入口
│   └── camera_unplug_test.sh            # 相机实测：拔插重连与重连中 Ctrl-C 的自动判定
├── docs/
│   ├── REPRODUCE.md                     # 完整复现、标定流程与 165 Hz 调参指南
│   ├── TESTING.md                       # 全套测试验收与基线对照表
│   ├── IMPROVEMENT_PLAN.md              # 本轮提升的计划书
│   ├── IMPROVEMENT_LOG.md               # 本轮每项改动的实测记录（含试过并回退的方案）
│   ├── assets/                          # logo.svg、dashboard_opt_preview.jpg
│   ├── diagrams/                        # pipeline.svg
│   └── charts/                          # latency_memory.svg、video_regression.svg、tail_latency.svg
│
├── data/
│   ├── images/                          # 静态回归基线图 (plate4_blue_on.jpg, plate4_off.jpg)
│   ├── calibration/                     # 23 张棋盘格标定图（download_dataset.sh 下载）
│   └── videos/                          # 实测录像（Release 中的 12 段由 download_dataset.sh 下载）
└── outputs/                             # 1920x1080 实时函数看板成品演示视频
```

## 构建、运行与 165 Hz 部署

依赖环境：Ubuntu 22.04+、CMake ≥ 3.16、C++17、OpenCV 4（`plate_headless` 仅需 `core/imgproc/calib3d`；`plate_test` 额外需要 `imgcodecs/videoio/highgui`）及海康 MVS SDK（可选）。

CMake 选项：`-DAUTOAIM_WITH_MVS=OFF` 不编译实时相机；`-DAUTOAIM_NATIVE_ARCH=OFF` 去掉 `-march=native`（在 A 机编译、拿到 CPU 不同的 B 机运行时必须关闭）；`-DAUTOAIM_BUILD_TESTS=OFF` 不编译测试；`-DAUTOAIM_DISABLE_SIMD=ON` 在 x86 上也走标量实现（ARM 车载电脑走的就是这条路径，用于核对它与 SIMD 版逐帧相同）。

改完代码后用一条命令评测全部录像，并与改动前的结果对比：

```bash
VIDEO_DIR=data/videos python3 scripts/eval_suite.py --bin build/plate_test --json outputs/before.json      # 改动前
VIDEO_DIR=data/videos python3 scripts/eval_suite.py --bin build/plate_test --baseline outputs/before.json  # 改动后
VIDEO_DIR=data/videos python3 scripts/eval_suite.py --bin build/plate_test --serial --repeat 3            # 延迟（需空闲机器）
```

```bash
# Release 编译
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT=/opt/MVS
cmake --build build -j"$(nproc)"

# 检查无冗余动态库与约 28.6 MB 内存占用
ldd ./build/plate_headless
/usr/bin/time -v ./build/plate_headless --config config/blue_plate4.yaml --self-test

# 实车无界面运行（推荐）
./build/plate_headless --config config/blue_plate4.yaml

# 实机带界面联调（快捷键：v 录像 / s 抓拍 / m 掩码 / o ROI / [ ] 阈值±5 / r 重置 / q 退出）
./build/plate_test --config config/blue_plate4.yaml
```

**从 `47.5 Hz` 切换至 `165 Hz`（帧周期 `6.06 ms`）部署要点：**

内存占用维持在 **~28–35 MB** 常数级（`match_hist_` 仅增加 `~3 KB`），只需修改四项与帧周期相关的配置：
1. 在 [config/blue_plate4.yaml](config/blue_plate4.yaml) 将 `camera.frame_rate` 设为 `165.0`（当前 `exposure_us: 2500.` 已满足 `<= 5000 us`）。
2. 把按帧数计数的状态机门限换算到时间尺度（避免 2 帧仅 `12 ms` 就触发切换）：开启 `tracking_thres_time: 0.04`（或将 `tracking_thres` 由 `2` 升到 `6`），将 `lost_grace_frames` 由 `4` 调高到 `14`（约 `85 ms` 滑行宽限）。
3. 将 `detector.digit_only_max_streak` 由 `15` 调至 `45`（保持约 `0.27 s` 纯数字滑行上限）。
4. 若高负载下驱动偶发丢帧，可在 `src/mvs_camera.cpp` 中将 `MV_CC_SetImageNodeNum` 从 `2` 微调至 `3`（仅增约 `1.5–4.7 MB`）。
5. 兜底搜索默认用 OpenCV 线程池并行推测评估（`detector.fallback_threads: 0`），每帧平均多做约 1.7 次分类（约 40 µs CPU）换取更低的尾延迟；车载电脑核数少、需要给其他进程让出 CPU 时可设为 `2`~`4`，设为 `1` 即恢复严格串行、CPU 最省，检测结果不变。
6. 实时调度：授权后以 `./build/plate_headless --rt --stats 10` 运行（`SCHED_FIFO`，CPU 被占满时唤醒延迟 p99 从约 3 ms 降到约 0.1 ms；兜底搜索用到的 OpenCV 工作线程也一并提到同一实时优先级，相机 SDK 的线程保持普通优先级）；若已用 `isolcpus=` 隔离出空闲核，再加 `--cpus 2,3` 绑核。权限、实测与注意事项见 [docs/TESTING.md](docs/TESTING.md) 5.6 节；也可写进配置文件的 `runtime:` 段。
7. 更换车载电脑或 USB 控制器后，运行 `./build/camera_ts_probe` 重测传输延迟并写入 `camera.transfer_latency_us`（默认 `-1` 按载荷估算，系数测于 VMware USB3 直通）；拔插重连可用 `./scripts/camera_unplug_test.sh reconnect` 验收，详见 [docs/TESTING.md](docs/TESTING.md) 第 5 节。

## 局限与开放问题

- **165 fps 只在虚拟机里、用手持单板验证过。** 13 段基准录像是 `47.49 Hz`；165 fps 的两段对比录像（共 22 s）是手持板子，没有真实机器人。车载电脑上切到 165 fps 前，先用 `plate_headless --stats 5` 确认没有迟到帧（USB 带宽、CPU）。
- **往返预测只用手持晃动验证过。** 真实机器人的变向躲避周期可能不规则；不规则时门限不满足、自动退回原预测，不会更差，但收益可能小于录像上的结果。
- **数字误读约 0.4%。** 极端俯仰或侧转把"4"压扁时会读成 outpost / 2 / 3（都是真装甲板，不是背景误检）。跟踪器的号码投票已让跟踪号码在全部录像上不再出错，但没有正在跟踪的目标时，单帧检出的号码仍可能是错的；根治需要用压扁、滚转的数字重新训练分类器。投票的参数只在一台机器人的录像上验证过，多台同色机器人贴身时的表现未实测。
- **实时优先级的效果未在本仓库的测试机上实测。** 把工作线程提到 `SCHED_FIFO` 的机制已用不需权限的 `SCHED_BATCH` 做单元测试，`SCHED_FIFO` 本身需要在授权的车载电脑上按 [docs/TESTING.md](docs/TESTING.md) 5.6 复测。
- **当前仓库专注纯视觉与状态估计核心。** 覆盖灯条/数字检测、`TinyOnnxMlp` 推理、IPPE 3D 解算、13 维 EKF 与看板可视化；串口下发协议、IMU 曝光对齐 SLERP 与空气阻力弹道解算暂未并入本仓库。
- **相机时间戳的传输延迟系数取自虚拟机 USB3 直通。** `3.5 ns/B`（整帧约 `5.4 ms`）在原生 USB3 主机上可能更小（约 `4.1 ms`）；与载荷无关的固定开销没有时钟锁存无法测量，未计入。`plate_test` 仍没有 `SIGINT` 处理器，Ctrl-C 直接终止进程（`plate_headless` 会正常退出）。
- **录像仅验证蓝 `#4` 小装甲板。** 当前 13 段素材与标定参数针对蓝色 `4` 号小装甲板及 `armors_num: 1` 台架稳定模式；切换到 4 板整车陀螺（`armors_num: 4`, `obs_freeze_scale: 1.0`）、英雄大装甲板或红方目标（`enemy_color: "red"`）时需同步切换对应配置项。

## 文档

- [`docs/REPRODUCE.md`](docs/REPRODUCE.md) — 环境搭建、相机内参、数据集恢复、函数看板视频重绘与 `165 Hz` 参数迁移详述。
- [`docs/TESTING.md`](docs/TESTING.md) — 一键测试命令、静态样图门槛、13 项合成基准、内存与 `ldd` 检查、12 段录像完整基线表，以及相机拔插重连、时间戳与传输延迟的实测方法。
- [`scripts/download_dataset.sh`](scripts/download_dataset.sh) 与 [`scripts/run_video_regression.sh`](scripts/run_video_regression.sh) — Release `v1.0.0` 资源自动下载校验及批量录像回归脚本。
- [`scripts/regression_report.py`](scripts/regression_report.py) — 逐帧 CSV 汇总（含 p50/p95/p99 与每帧分类调用次数）、两次运行逐帧对比、对照 [`scripts/regression_golden.csv`](scripts/regression_golden.csv) 的回归闸门（检出、追踪、150 ms 位置与方向误差）。
- [`scripts/eval_suite.py`](scripts/eval_suite.py) — 一条命令评测全部录像（精度、位姿噪声、重投影、延迟），可与之前的结果逐项对比。
- [`docs/IMPROVEMENT_LOG.md`](docs/IMPROVEMENT_LOG.md) — 本轮每项改动的归因、实测数字与取舍，包括试过但回退的方案。

## 许可证

基于 [MIT License](LICENSE) 开源（Copyright © 2026 Kisketch）。
