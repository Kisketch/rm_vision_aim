# 测试与验收指南（TESTING）

本文档提供离线与实机全链路测试流程及各模块通过标准。建议每次修改算法或配置后按顺序完成 0~4 步回归；接上相机后再做第 5 节的实机测试。

---

## 快速命令一览

以下命令都在**仓库根目录**下执行，可直接复制运行（编译方法见 [README](../README.zh-CN.md#快速上手)）。

```bash
# 一键全部测试：单元测试 + 时钟同步 + 无界面自检 + 录像回归闸门（约 40 秒）
cd build && ctest --output-on-failure; cd ..
```

```bash
# 只跑快速测试（跳过录像回归，约 0.2 秒）
cd build && ctest -E video_regression --output-on-failure; cd ..
```

```bash
# 只跑录像回归闸门（对照冻结基准判定是否退步）
cd build && ctest -L video --output-on-failure; cd ..
```

```bash
# 录像回归逐段详细表格（检出/追踪率、预测误差、p95/p99），逐帧结果导出到 outputs/run_new
./scripts/run_video_regression.sh ./build/plate_test config/blue_plate4.yaml outputs/run_new && python3 scripts/regression_report.py outputs/run_new --golden scripts/regression_golden.csv
```

```bash
# 改代码前后逐帧对比：改前导出到 outputs/run_old，改后导出到 outputs/run_new，再执行
python3 scripts/regression_report.py outputs/run_old outputs/run_new
```

```bash
# 全部录像的精度、位姿噪声、重投影与延迟一览；改前存 base.json，改后对比（第 4.1 节）
VIDEO_DIR=data/videos python3 scripts/eval_suite.py --bin build/plate_test --json outputs/base.json
VIDEO_DIR=data/videos python3 scripts/eval_suite.py --bin build/plate_test --baseline outputs/base.json
```

```bash
# 延迟：串行回放三轮、逐帧取中位数（机器需空闲）
VIDEO_DIR=data/videos python3 scripts/eval_suite.py --bin build/plate_test --serial --repeat 3 --out outputs/lat
```

```bash
# 纯性能改动必须逐帧不变：两次运行的逐帧 CSV 除耗时列外逐字符相同（第 4.2 节）
python3 scripts/compare_dumps.py outputs/run_old outputs/run_new --ignore cls
```

```bash
# 把指定帧拼成带帧号的缩略图，看漏检 / 误读
./build/frame_sheet data/videos/rec_20261206_042304.avi outputs/sheet.jpg --cols 3 506 530 560
```

```bash
# 单元测试（逐项 PASS/FAIL）与相机时钟同步离线测试
./build/autoaim_tests && ./build/device_clock_tests
```

```bash
# 无界面自检 + 峰值内存
/usr/bin/time -v ./build/plate_headless --config config/blue_plate4.yaml --self-test
```

```bash
# 13 项极端合成用例 + EKF 预测基准
./build/plate_test --config config/blue_plate4.yaml --benchmark
```

```bash
# 两张静态样图（亮灯图应检出 #4，灭灯图应 0 检出）
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_blue_on.jpg --no-gui
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_off.jpg --no-gui
```

**需要接上相机**（第 5 节）：

```bash
# 拔插重连测试（按提示拔线、插回）
./scripts/camera_unplug_test.sh reconnect
```

```bash
# 重连过程中 Ctrl-C 能否 1 秒内正常退出（按提示拔线，测完再插回）
./scripts/camera_unplug_test.sh sigint
```

```bash
# 时间戳探针：确认打戳时机，重测 camera.transfer_latency_us（约 30 秒，结束后恢复相机设置）
./build/camera_ts_probe
```

```bash
# 实机运行并每 10 秒打印一次时间戳统计
AUTOAIM_CAMERA_TS_STATS=10 ./build/plate_headless --config config/blue_plate4.yaml
```

```bash
# 实时调度模式实车运行（SCHED_FIFO，需先授权），每 10 秒打印延迟与帧间隔统计（第 5.6 节）
./build/plate_headless --config config/blue_plate4.yaml --rt --stats 10
```

---

## 0. 单元测试与一键验收（ctest）

```bash
cmake --build build -j"$(nproc)"
(cd build && ctest --output-on-failure)            # unit + device_clock + headless_self_test (+ video_regression)
(cd build && ctest -L video --output-on-failure)   # 只跑录像回归闸门
```

| ctest 名称 | 内容 | 通过标准 |
| :--- | :--- | :--- |
| `unit` | `tests/autoaim_tests.cpp`：正负样图、倒置装甲板、空帧/非法帧、**并行兜底与串行逐位一致**、分类器多线程一致性、ONNX 加载器拒绝不支持/损坏的模型、**`INTER_AREA` 缩图与 OpenCV 逐位一致（含按行分带）**、`Pipeline` 进入 TRACKING 并启用 ROI、滑行时预测点不失控、单灯条宽度翻转时预测点不抖、往返运动预测、**原始录像往返**（165 fps 录 59 帧含 1 帧缺失：读回帧数、帧率、画面误差 < 3 灰度、时间戳逐帧一致，损坏的时间戳文件报错）、**帧率模拟**（165 → 47.5 Hz 帧数与间隔、跨空档不突发）、**跟踪器号码投票**（偶发误读不改号且不丢帧、跟丢后在原地以误读号码重新起跟仍保持原号（中间有别处的杂散航迹也一样）、从误读起跟几帧内纠正、0.6 m 外的同色他号机器人不合并、真正换号 < 1 s 内跟上）、配置未知键告警/内参必填/校验、实时辅助函数（绑核、SCHED_FIFO 无权限时的降级、其他线程调度策略设置）、位姿求解恢复偏航与滚转 | 17/17 通过 |
| `device_clock` | `tests/device_clock_tests.cpp`：模拟相机（±150 ppm 时钟漂移 × 30 µs / 3 ms 主机抖动、+20 ms 时钟跳变、learn=false、非 10 的幂计数频率、全零时间戳）检验设备时钟到 `steady_clock` 的映射；不需要相机与 SDK | 曝光起点误差空闲 `< 0.2 ms`、重负载 `< 1.5 ms`，跳变后 `4 s` 内重新锚定 |
| `headless_self_test` | `plate_headless --self-test` | `fp=0` 且有检出 |
| `video_regression` | 回放 `data/videos/rec_*.avi`（或 `VIDEO_DIR=...`）并对照 `scripts/regression_golden.csv` | 见第 4 节；无录像时自动跳过 |

---

## 1. 静态基准样图测试（零误检与精度核对）

```bash
# 1) 亮灯近距离基准图
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_blue_on.jpg --no-gui

# 2) 灭灯负样本图（必须 0 误检）
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_off.jpg --no-gui
```

通过标准：
- `plate4_blue_on.jpg`：`lights=2 armors=1`，`#4 type=small conf=0.999979`，`dist ≈ 0.297m`。
- `plate4_off.jpg`：`lights=0 armors=0`（严格零误检）。

---

## 2. 13 项极端视角 / 遮挡 / EKF 合成回归基准

```bash
./build/plate_test --config config/blue_plate4.yaml --benchmark
```

包含三个部分的自动化回归：
1. **CPU 单帧扫描与 ROI 加速基准**（`1440×1080`）：Close Full `~0.9 ms`、Mid Full `~0.2 ms`、Mid ROI `~0.15 ms`。
2. **150 ms EKF 预测 5 种机动工况**：验证静止抖动、匀速运动（3D 误差下降 ~57%）、急停折返、正弦摆动及四板陀螺。
3. **13 项合成极端识别用例**：
   - `45°` / `60°` 大偏航、低照度 `0.15×`、`45°` 大滚转、`1-bar + 75 deg yaw shear`、`1-bar + 40% occluded`、`1-bar + frame-edge` 全部稳定检出 `#4`；
   - `75 deg steep pitch (2L+D)`、`75 deg pitch 1-bar (1L+D)`、`0-bar digit-only (0L+D)` 均检出 `#4`（置信度 `>= 0.98`）；
   - **`1-bar + white wall (neg)` 必须 `armors=0`（严格零误检）**。

---

## 3. 无界面实车内存与动态库检查

```bash
# 1) 检查无臃肿依赖（plate_headless 不得出现 opencv_dnn/protobuf/gdal/gtk/avcodec）
ldd ./build/plate_headless

# 2) 运行内存与空扫描/检出自检
/usr/bin/time -v ./build/plate_headless --config config/blue_plate4.yaml --self-test
```

通过标准：
- `Empty full-scan avg < 0.10 ms`（`fp=0`）；
- `Active detect+PnP+EKF avg < 0.30 ms`（`detected=200/200`）；
- `Maximum resident set size`（`VmHWM`）`< 35 MB`（实测 `~27.8 MB`）。

---

## 4. 全量实测录像回归（13 段，本机另有 3 段 165 fps 录像）

需先下载原始录像：`./scripts/download_dataset.sh --videos`（Release 中为 12 段；`rec_20261209_055806` 只在原作者本机，缺少时闸门自动跳过该段），然后运行：

```bash
# 每段录像打印汇总（检出/追踪率、150 ms 预测误差、耗时 avg/max/p50/p95/p99、每帧分类调用次数）
./scripts/run_video_regression.sh

# 额外导出逐帧 CSV（第 3 个参数为输出目录），并对照冻结基准判定
./scripts/run_video_regression.sh ./build/plate_test config/blue_plate4.yaml outputs/run_new
python3 scripts/regression_report.py outputs/run_new --golden scripts/regression_golden.csv

# 两次运行逐帧对比（改算法前后各跑一次）：列出丢检/新增检出/编号变化/位置偏移 >1 cm 的帧
python3 scripts/regression_report.py outputs/run_old outputs/run_new
```

判定规则（`regression_report.py`）：任一录像的检出率或追踪率下降超过 `0.5` 个百分点、灭灯负样本 `042352` 出现任何检出、150 ms 预测误差上升超过 `max(0.3 cm, 5%)`、或 150 ms 方向误差（基准文件的 `ang_mrad` 列）上升超过 `max(0.5 mrad, 5%)`，即判失败。基准里有、本次运行里没有的录像跳过并注明；一段都对不上则失败。耗时只报告不设闸门（与机器相关）。录像放在其他目录时用 `VIDEO_DIR=/path/to/videos` 指定。

单帧耗时统计建议看 **p95/p99** 而不是 max：max 常被操作系统调度抖动主导（同一份二进制重复运行，max 会落在不同帧上）。比较两版耗时时，应交替多轮运行并逐帧取中位数。

### 上一版：兜底尾延迟优化前后 A/B（交替 3 轮、逐帧中位数，单位 ms）

| 录像文件 | p95 前→后 | p99 前→后 | 最坏帧 前→后 | 检测结果差异 |
| :--- | :---: | :---: | :---: | :---: |
| `rec_20261206_042156.avi` | `0.82 → 0.55` | `3.24 → 1.60` | `7.76 → 4.53` | 0 帧 |
| `rec_20261206_042235.avi` | `0.61 → 0.57` | `0.71 → 0.74` | `3.06 → 3.04` | 0 帧 |
| `rec_20261206_042304.avi` | `3.15 → 1.62` | `3.91 → 2.28` | `4.31 → 2.69` | 0 帧 |
| `rec_20261206_042352.avi`（灭灯） | `0.12 → 0.12` | `0.15 → 0.17` | `2.38 → 2.36` | 0 帧 |
| `rec_20261206_050328.avi` | `2.79 → 1.79` | `4.58 → 2.11` | `5.96 → 4.78` | 0 帧 |
| `rec_20261206_050359.avi` | `0.69 → 0.57` | `3.95 → 2.08` | `7.18 → 3.68` | 0 帧 |
| `rec_20261206_050426.avi` | `0.71 → 0.69` | `6.18 → 3.00` | `6.48 → 3.44` | 0 帧 |
| `rec_20261206_125250.avi` | `0.93 → 0.54` | `4.05 → 1.87` | `5.48 → 3.41` | 0 帧 |
| `rec_20261206_134758.avi` | `0.57 → 0.53` | `3.34 → 1.97` | `10.74 → 4.18` | 0 帧 |
| `rec_20261206_134844.avi` | `0.36 → 0.35` | `0.44 → 0.42` | `5.48 → 2.81` | 0 帧 |
| `rec_20261206_134933.avi` | `0.31 → 0.32` | `2.70 → 1.28` | `3.83 → 2.87` | 0 帧 |
| `rec_20261206_160645.avi` | `0.64 → 0.58` | `3.34 → 1.78` | `4.86 → 3.17` | 0 帧 |
| **全部 16,985 帧** | **`1.20 → 0.67`** | **`3.73 → 1.89`** | **`10.74 → 4.78`** | **0 帧** |

上表的"检测结果差异"按逐帧 CSV 的全部输出列严格比较：ROI/全帧路径、灯条数、配对数、检出数、2L/1L/0L 模式、编号、置信度、3D 位置、距离、偏航、重投影误差、跟踪状态与 150 ms 预测点（CSV 为 6 位有效数字）。测试机为 Intel Core Ultra 9 275HX、OpenCV 4.5.4。

### 4.1 一条命令评测（`scripts/eval_suite.py`）

并行回放全部录像（约 20 秒），每段一行、外加 12 段正样本合计：检出/追踪率、跟踪中断次数、150 ms 位置误差（cm）与**方向误差**（mrad，RMS / p50 / p90，瞄准真正关心的量，不受深度噪声影响）、双灯条帧间噪声（距离 / 偏航 / 横向）、2L / 1L 重投影中位数、耗时、每帧分类次数；`--baseline` 对比之前的 JSON 并列出单段退化。检测是确定性的，所以并行跑出的精度数字是精确的；**并行跑出的耗时是噪声**，延迟只认 `--serial --repeat 3`（串行回放三轮、逐帧取中位数）在空闲机器上的结果。

### 4.2 性能改动的逐帧核对

纯性能改动要求逐帧不变：改动前后各跑一次（`eval_suite.py --out DIR`），再用 `scripts/compare_dumps.py OLD NEW --ignore cls` 比较除耗时列外的所有列。另用两种构建核对标量实现：

```bash
cmake -S . -B build_nosimd -DCMAKE_BUILD_TYPE=Release -DAUTOAIM_DISABLE_SIMD=ON   # x86 上也走标量实现（ARM 走的路径）
cmake -S . -B build_portable -DCMAKE_BUILD_TYPE=Release -DAUTOAIM_NATIVE_ARCH=OFF # 不带 -march=native（CI 的构建）
```

本轮结果：SIMD 关闭的构建与 SIMD 构建逐帧完全相同；可移植构建的检出、模式、号码、跟踪状态完全相同，浮点列最多差 `1e-5 m` / 置信度 `0.0014`（既有代码在有无 FMA 时的舍入差别）。

### 已验证基线参考表（本版，`1440×1080 @ 47.49 Hz`，`150 ms` 超前预测）

方向误差列为"本轮起点 → 现在"；延迟列为串行三轮逐帧中位数（12 vCPU VMware 虚拟机，Core Ultra 9 275HX）。逐项改动与取舍见 [IMPROVEMENT_LOG.md](IMPROVEMENT_LOG.md)。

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

---

### 位姿精度与输出稳定性（`scripts/pose_report.py`）

用第 4 节导出的逐帧 CSV 统计"精"和"稳"：距离、偏航、横向位置的逐帧噪声（相对前后 5 帧均值的残差，平滑运动不计入）、重投影误差中位数、同一模式内与双/单灯条切换时的距离跳变、每分钟跟踪中断次数，以及按估计滚转分组的重投影误差。可同时给多个导出目录对比：

```bash
python3 scripts/pose_report.py outputs/run_old outputs/run_new
```

参考实测（2026-12-09，13 段录像，噪声为全部录像合并统计）：

| | `estimate_roll: 0`（旧模型） | `estimate_roll: 1`（当前默认） |
| :--- | :---: | :---: |
| 双灯条重投影误差 p50 | `12.01 px` | `2.43 px` |
| 双灯条偏航逐帧噪声 | `4.33°` | `2.70°` |
| 双灯条距离 / 横向逐帧噪声 | `8.7 / 3.3 mm` | `8.0 / 3.2 mm` |
| 双↔单灯条切换时的距离跳变 p50 / p95 | `29.8 / 118.1 mm` | `29.7 / 108.5 mm` |
| 跟踪中断 | `5.0 次/分钟` | `5.0 次/分钟` |

切换跳变基本没变：它来自单灯条测距与双灯条测距不一致，是下一项要解决的问题。

---

## 5. 实机相机联调测试

需要连接海康工业相机（当前在 `MV-CS016-10UC`、序列号 `DA5116152` 上验证）。相机同一时刻只能被一个程序独占打开：运行下面任一项之前，先退出其他正在使用相机的 `plate_test` / `plate_headless` / `camera_ts_probe`。

### 5.1 联调运行

```bash
# 带界面调试（显示目标框、28x28 二值数字、EKF 预测箭头）
./build/plate_test --config config/blue_plate4.yaml

# 无界面实车运行时（纯命令行输出；Ctrl-C 正常退出）
./build/plate_headless --config config/blue_plate4.yaml
```

GUI 快捷键：
- `v`：开始/停止录制原始视频（保存至 `data/videos/rec_*.avi`，同时写 `rec_*.stamps.csv` 记录每帧的采集时间；见 5.7）
- `s`：抓拍当前帧（保存至 `data/calibration/snap_*.png`）
- `m`：开关二值掩码调试窗口
- `o`：开关动态 ROI 预测搜索
- `[` / `]`：步进调整蓝/红通道差阈值 `±5`
- `-` / `=`：曝光 `∓500 µs`；`,` / `.`：增益 `∓2 dB`（相机重连后会自动恢复调过的值）
- `c`：切换敌方颜色（红/蓝）；`u`：开关"未分类兜底"模式
- `r`：重置 EKF 状态与膨胀系数
- `q` / `ESC`：安全退出（相机掉线重连期间同样有效）

### 5.2 拔插重连测试（`scripts/camera_unplug_test.sh`）

脚本在后台启动 `plate_headless`，读取它的日志，提示你拔线、插回，并自动判定结果：

```bash
# A. 掉线检测 + 自动重连 + 恢复取流
./scripts/camera_unplug_test.sh reconnect

# B. 重连等待期间 SIGINT：必须 1 秒内以退出码 0 结束（测完再把线插回）
./scripts/camera_unplug_test.sh sigint
```

通过标准（脚本最后打印 `PASS` 并返回 0）：
- 拔线后日志出现 `[MvsCamera] camera <序列号> lost: ...`；
- `reconnect`：插回后出现 `reconnected to <序列号> after ...`，且随后的 `[MvsCamera ts]` 统计行帧数大于 0（确实恢复取流），最后 Ctrl-C 退出码为 `0`；
- `sigint`：拔线 `SIGINT_AFTER` 秒（默认 3 秒）后发送 SIGINT，`1 s` 内退出且退出码为 `0`。

可调环境变量：`WAIT_TIMEOUT`（每次等待拔线/插回的秒数，默认 120）、`SIGINT_AFTER`、`AUTOAIM_CAMERA_TS_STATS`（默认 10）。第 2、3 个参数可指定程序和配置文件：`./scripts/camera_unplug_test.sh reconnect ./build/plate_headless config/blue_plate4.yaml`。完整日志路径在结束时打印。

参考实测（2026-12-09）：拔线后 `0.2 s` 内检测到；按 `0.25 → 0.5 → 1 → 2 s` 退避重试，离线 `32 s`、第 18 次尝试重连成功，插回约 `1 s` 恢复 `47.5 fps` 满帧率；重连等待中 SIGINT `130 ms` 退出。`plate_test` 没有 SIGINT 处理器，所以此测试针对 `plate_headless`。

### 5.3 曝光时间戳统计（`AUTOAIM_CAMERA_TS_STATS`）

```bash
AUTOAIM_CAMERA_TS_STATS=10 ./build/plate_headless --config config/blue_plate4.yaml
```

每 10 秒在标准错误输出一行，退出时再打印全程汇总：

```text
[MvsCamera ts] 10.0 s, 476 frames | old-new ms: min 5.443 p10 5.443 p50 5.468 p90 5.530 p99 5.719 max 6.484 | host jitter ms: p50 0.024 p99 0.276 max 1.041 | transfer 5.443 ms | floor drift +57.7 ppm | tick 10 ns | reanchors 0
```

判读：
- `old-new`：旧时间戳（主机到达时刻 − 曝光/2）比新时间戳晚多少。最小值应等于 `transfer`（传输延迟），其余部分是主机侧抖动；
- `host jitter`：帧在主机侧的额外延迟，空闲时 p50 约 `0.02 ms`，有编译等并行负载时单帧可到数十毫秒，新时间戳不受其影响；
- `floor drift`：设备时钟相对 `steady_clock` 的漂移，本相机约 `+50…70 ppm`；
- `tick` 应为 `10 ns`；`reanchors` 正常为 `0`（时钟跳变时才会增加）。

### 5.4 传输延迟测量（`camera_ts_probe`）

更换车载电脑、USB 控制器或相机后运行，结果写入 `camera.transfer_latency_us`：

```bash
./build/camera_ts_probe              # 默认第 0 台相机、每档 160 帧
./build/camera_ts_probe --device 1 --frames 240
```

原理：(主机到达时刻 − 设备时间) 的下包络 = 常数 + 曝光（若在曝光开始打戳）+ 与载荷成正比的读出和传输时间。探针依次改变曝光（2.5 → 20 → 2.5 ms）和画面高度（全高 → 1/2 → 1/4 → 全高），由包络的跳变得出打戳时机与每字节耗时。它还会列出相机的时间戳相关节点（计数频率、时钟锁存命令是否支持）。探针会临时修改高度、曝光、帧率、触发和自动曝光，**退出前全部恢复为原值**；只有 SDK 可用时才编译这个程序。

参考实测（2026-12-09，`MV-CS016-10UC`，VMware USB3 直通）：

```text
[3] Results
  exposure +17.5 ms moved the envelope by +17.54 ms -> timestamp latched at EXPOSURE START
  readout + transfer: 3.65 ns/B -> 5.68 ms for a full 1555200 B frame
  MvsCamera default estimate (3.5 ns/B): 5.44 ms
  -> config: camera.transfer_latency_us: 5678
```

判读：第一行必须是 `EXPOSURE START`（`MvsCamera` 的曝光中点推算依赖这一点）；若显示 `unclear`，在相机静止、主机空闲时重测。与载荷无关的固定开销在没有时钟锁存（本相机 `TimestampLatch` 不支持）的情况下无法测出，未计入。`camera.transfer_latency_us` 默认 `-1` 表示按载荷 × `3.5 ns/B` 估算；需要更准时填入探针给出的值。

### 5.5 时钟同步离线测试（不需要相机）

```bash
./build/device_clock_tests        # 或 (cd build && ctest -R device_clock)
```

用模拟相机检验 `DeviceClockSync`（[include/autoaim/device_clock.hpp](../include/autoaim/device_clock.hpp)）。参考输出：曝光起点最大误差空闲 `0.02~0.06 ms`、重负载 `0.19~0.51 ms`，`+20 ms` 时钟跳变后 `3.00 s` 重新锚定，最后一行 `ALL OK`。

### 5.6 实时调度模式与抖动测量

操作系统调度会让个别帧多等 10 ms 以上，与算法本身无关；`165 Hz` 下一次就会掉帧。`plate_headless` 的实时模式用三项相互独立的设置压住这类尖峰，任何一项没有权限时只打印 `[RT] WARNING` 并照常运行：

| 设置（YAML `runtime:` / 命令行） | 作用 | 需要的权限 |
| :--- | :--- | :--- |
| `cpu_affinity: [2, 3]` / `--cpus 2,3` | 整个进程绑定到这些 CPU；OpenCV 线程池随之缩到同样数量，避免超额并行 | 无 |
| `realtime: 1` / `--rt`（`rt_priority` / `--rt-priority`，默认 50） | 处理线程使用 `SCHED_FIFO`，CPU 被占满时直接抢占其他进程 | `CAP_SYS_NICE` 或 `rtprio` 限额 |
| `lock_memory: 1` / `--lock-memory` | 预热后 `mlockall`，避免换页；会让线程栈和库全部常驻，实测常驻内存 `29 → 49 MB` | `CAP_IPC_LOCK` 或足够的 `memlock` 限额 |

授予权限（二选一；**每次重新编译后 `setcap` 都要重做**，因为可执行文件被替换了）：

```bash
sudo setcap cap_sys_nice,cap_ipc_lock=ep build/plate_headless
```

```bash
# 或者给用户 rtprio 限额：在 /etc/security/limits.conf 末尾加一行（用户名换成自己的），然后重新登录
echo "$USER - rtprio 90" | sudo tee -a /etc/security/limits.conf
```

车载电脑上的推荐做法（依据见下方实测）：

- **一定要开 `--rt`**：CPU 被占满时，它把唤醒延迟从约 3 ms 压到约 0.1 ms。
- **绑核要配合隔离**：只有先用内核参数 `isolcpus=2,3`（或 systemd 的 `CPUAffinity=`）把其他进程挡在这两个核之外，再加 `--cpus 2,3` 才有收益；如果绑到的核仍和其他进程共用，OpenCV 线程池被限制在少数核上，效果反而略差。

**线程池也提到实时优先级。** 兜底搜索要等 OpenCV（本机为 TBB）的工作线程，它们在预热时以普通优先级创建。`--rt` 时，预热末尾先让线程池把工作线程都建好，再把本进程其余线程提到与处理线程相同的 `SCHED_FIFO` 优先级；相机 SDK 的线程在那之后创建，保持普通优先级。在授权的车载电脑上可以这样确认：

```bash
ps -T -o tid,policy,rtprio,comm -p "$(pidof plate_headless)"   # 处理线程与 OpenCV 工作线程应为 FF / 50，相机线程为 TS
```

没有权限时会打印"N 个工作线程，Operation not permitted"。这一机制用不需权限的 `SCHED_BATCH` 做了单元测试；`SCHED_FIFO` 下的抖动效果需在授权的机器上，用下面的 `--self-test --pace 165 --rt` 及含兜底的录像难帧复测。

启动时会打印每一项是否生效：

```text
[RT] CPU affinity: pinned to CPUs 2,3
[RT] OpenCV threads: 2
[RT] SCHED_FIFO priority 50 on the processing thread
```

**测量抖动。** 实机运行加 `--stats 10`，每 10 秒在标准错误输出一行，退出时再打印全程汇总：

```text
[STATS] 2.0 s, 96 frames | algo ms p50 0.11 p99 0.25 p99.9 0.25 max 0.25 | frame interval ms p50 21.06 p99 21.26 p99.9 21.26 max 21.26 | late frames 0
[STATS] total, 300 frames | algo ms p50 0.06 p99 0.16 p99.9 0.25 max 0.25 | frame interval ms p50 21.06 p99 21.25 p99.9 21.37 max 21.37 | late frames 0
```

（上面是 2026-12-09 在 `MV-CS016-10UC` 上以 `--stats 2 --max-frames 300` 实测的输出，画面里没有装甲板，所以处理耗时很低。）

`algo` 是每帧处理耗时；`frame interval` 是相邻两帧的取帧间隔；`late frames` 是间隔超过 1.5 个帧周期的次数（即漏了一帧）。实时模式生效时，`late frames` 应为 0，`algo` 的 max 应留在帧周期以内。

**不接相机时的对比测试。** 必须加 `--pace`，让自检像相机循环一样按帧率处理、帧间空闲：

```bash
./build/plate_headless --self-test --iters 3000 --pace 165          # 普通优先级
./build/plate_headless --self-test --iters 3000 --pace 165 --rt     # SCHED_FIFO
```

多出的一行 `Wake-up delay` 是线程到点后实际被唤醒的延迟，`overruns` 是错过 165 Hz 节拍的次数。**不要用不加 `--pace` 的自检测 `--rt`**：循环从不空闲，会耗尽内核给实时线程的预算（`sched_rt_runtime_us`，每秒 0.95 s），每秒被冻结约 50 ms，测出来的最慢一帧固定在约 50 ms，这是测试方法的问题，不是实时模式的问题（程序会打印提示）。真实相机循环每帧处理约 0.3 ms 后就在等下一帧，只占约 1.5% 的时间，不会触发这个限制。

参考实测（2026-12-09，VMware 虚拟机 12 核，`--iters 3000 --pace 165`，两轮；用 12 个 Python 死循环进程占满全部 CPU，模拟车上其他程序抢 CPU）：

| 条件 | 唤醒延迟 p99 | 最慢唤醒 | 最慢一帧处理 | 错过节拍 |
| :--- | :---: | :---: | :---: | :---: |
| 空闲，普通优先级 | `0.14~0.17` | `0.35~5.28`* | `0.68~2.14` | 0 |
| **CPU 占满，普通优先级** | **`2.95~3.25`** | **`4.55~6.49`** | **`3.21~4.13`** | **1~2** |
| **CPU 占满，`--rt`** | **`0.10~0.14`** | **`0.46~0.53`** | **`0.70~1.08`** | **0** |
| CPU 占满，`--rt --cpus 10,11`（绑到的核仍与死循环共用） | `0.21~0.25` | `0.67~0.95` | `1.24~1.48` | 0 |

\* 空闲时偶发的约 5 ms 来自宿主机对虚拟机的调度，虚拟机内部无法消除。实际效果以车载电脑上 `--stats` 的输出为准。

### 5.7 高帧率录像（165 fps）与帧率对比

相机帧率由 `camera.frame_rate` 决定，**默认 `165`**（2026-12-12 起，原 `47.5`；依据见下面"帧率对比"）。本机虚拟机实测（2026-12-12，空画面）：

| 帧率 | 帧间隔 p50 / 最大 | 丢帧 / 迟到 | 处理 p50 / 最大 |
|---|---:|---:|---:|
| 47.5 fps（480 帧） | 21.06 / 22.94 ms | 0 | 0.21 / 0.52 ms |
| 100 fps（500 帧） | 10.01 / 10.51 ms | 0 | 0.21 / 0.54 ms |
| 165 fps（825 帧） | 6.07 / 6.91 ms | 0 | 0.20 / 1.29 ms |

**录像格式。** `cv::VideoWriter` 的 MJPG 编码在 1440×1080 上只有 135–177 fps，跟不上 165 fps（队列满后丢帧，而旧的回放按"帧号 ÷ 帧率"计时，丢一帧后面全部错位）。现在录像由 [src/recording.cpp](../src/recording.cpp) 完成：`cv::imencode` 质量 90（约 2.5 ms/帧）写入标准 Motion-JPEG AVI，同时写 `<名字>.stamps.csv`（`frame,stamp`，每个实际保存帧的曝光时间，秒）。相机或录像器丢的帧在时间戳里留下真实的空档，回放时间不会错位。AVI 上限 1 GB（165 fps 下约 75 s），结束时打印保存帧数、录像器丢帧数和时间戳空档。带界面时窗口最多每秒刷新 30 次，处理和录像仍是每帧。

**回放。** `plate_test --video` 发现同名 `.stamps.csv` 就按其中的时间戳回放；没有则照旧按帧率（旧录像逐帧不变）。`--emulate-fps HZ` 只保留一台 HZ 相机会拍到的帧（每个网格点取最近的源帧，误差不超过半个源帧间隔；跳过源中的空档时网格相位不变，不会一次放出一串帧）。`scripts/eval_suite.py --emulate-fps HZ` 对全部录像这样回放。

```bash
# 带界面录（默认配置即 165 fps）：开窗后按 v 开始/停止，文件在 data/videos/
./build/plate_test
# 或从第一帧起直接录，按 q 结束（不开窗最干净：加 --no-gui --max-frames N）
./build/plate_test --record data/videos/rec_165_test.avi

# 同一段运动：165 fps 全帧 vs 模拟 47.5 fps
mkdir -p outputs/rec165 && cp data/videos/rec_165_*.{avi,stamps.csv} outputs/rec165/
VIDEO_DIR=outputs/rec165 python3 scripts/eval_suite.py --json outputs/r165.json
VIDEO_DIR=outputs/rec165 python3 scripts/eval_suite.py --emulate-fps 47.5 --json outputs/r47.json --baseline outputs/r165.json
```

实测（空画面，验证录像链路本身）：不开窗 165 fps 录 10 s，1650 帧、录像器丢帧 0、相机丢 1 帧（虚拟机调度卡顿约 15 ms，时间戳里是一个 12.1 ms 的空档）、132.6 MB；按时间戳回放 1650 帧时间完全一致，`--emulate-fps 47.5` 保留 476 帧、平均 47.51 Hz（间隔为 3 或 4 个源帧：18.2 / 24.3 ms）。开窗录时还有窗口创建时的一次约 70 ms 空档（第一帧），以及虚拟机调度造成的偶发 1–2 帧空档（两次 6 s 测试分别为 0 次和 7 次）。相机采用"只取最新帧、2 个缓冲"，主循环卡顿时直接跳到最新帧（瞄准不能用旧帧），所以卡顿表现为丢帧而不是延迟累积。

**帧率对比（2026-12-12，两段手持 165 fps 录像 `rec_165_sweep` / `rec_165_cart`，共 22.4 s 可比时间）。** 每 1 ms 模拟一次瞄准：用当时最新的已处理帧，超前时间 = 150 ms + 该帧已过去的时间（47.5 fps 平均 10.7 ms，165 fps 平均 3.1 ms），预测在 150–180 ms 的回放结果之间插值；真值取 165 fps 全帧的双灯条位置插值。脱靶距离 = 方向误差 × 距离，命中按小 / 大装甲板半宽 67.5 / 115 mm。

| | 方向误差 RMS | 脱靶 RMS / p90 | 小板命中 | 大板命中 |
|---|---:|---:|---:|---:|
| 47.5 fps（同一录像抽帧模拟） | 24.9 mrad | 46.9 / 56.0 mm | 92.2% | 96.3% |
| 165 fps | **22.3 mrad** | **41.7 / 49.4 mm** | **93.1%** | **97.2%** |
| 去掉帧龄后：47.5 / 165 | 22.3 / 21.5 mrad | | | |

脱靶集中在手以约 1.9 m/s 快速来回甩的 2 秒（两种帧率脱靶率都在 58–76%）；原地转板（偏航 ±50° 内）几乎全中；转到侧面/背面时看不到灯条，无法检出（物理限制）。把按帧数计的参数换成等效时间、NIS 自适应系数换成等效值，结果不变。脚本：`outputs/r165/aimsim.py`（本机）。

**测距核对（`rec_range`，板子固定、卷尺从镜头前端量到板面）。** 1.0 / 1.5 / 2.0 / 2.5 / 3.0 m 测得 0.930 / 1.482 / 1.994 / 2.497 / 3.043 m：1.5–3.0 m 误差在 ±1.5% 内，只拟合比例为 1.0005；1.0 m 偏短 7%（摆放中途有挪动，或近距离灯条光晕的偏差，未定）。测距误差沿视线方向，不改变瞄准方向，只影响飞行时间与下坠补偿（1 m 处 7 cm 约合 2.8 ms 飞行时间）。

本机的 `rec_165_cart`、`rec_165_sweep`、`rec_range` 已加入 `scripts/regression_golden.csv`（Release 中没有，别的机器上自动跳过）。

### 相机实测代码清单

| 文件 | 作用 | 是否需要相机 |
| :--- | :--- | :---: |
| [`scripts/camera_unplug_test.sh`](../scripts/camera_unplug_test.sh) | 拔插重连、重连中 SIGINT 的自动判定（5.2） | 需要 |
| [`tools/camera/camera_ts_probe.cpp`](../tools/camera/camera_ts_probe.cpp) | 打戳时机与传输延迟测量（5.4），编译为 `build/camera_ts_probe` | 需要 |
| [`src/mvs_camera.cpp`](../src/mvs_camera.cpp) 中的 `AUTOAIM_CAMERA_TS_STATS` | 运行时时间戳统计（5.3） | 需要 |
| [`tests/device_clock_tests.cpp`](../tests/device_clock_tests.cpp) | 设备时钟映射的离线模拟测试（5.5，ctest `device_clock`） | 不需要 |
