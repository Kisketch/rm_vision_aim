# 测试与验收指南（TESTING）

本文档提供离线与实机全链路测试流程及各模块通过标准。建议每次修改算法或配置后按顺序完成 0~4 步回归。

---

## 0. 单元测试与一键验收（ctest）

```bash
cmake --build build -j"$(nproc)"
(cd build && ctest --output-on-failure)            # unit + headless_self_test (+ video_regression)
(cd build && ctest -L video --output-on-failure)   # 只跑录像回归闸门
```

| ctest 名称 | 内容 | 通过标准 |
| :--- | :--- | :--- |
| `unit` | `tests/autoaim_tests.cpp`：正负样图、空帧/非法帧、**并行兜底与串行逐位一致**、分类器多线程一致性、`Pipeline` 进入 TRACKING 并启用 ROI、配置未知键告警与校验 | 6/6 通过 |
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

## 4. 全量 12 段实测录像回归

需先下载原始录像：`./scripts/download_dataset.sh --videos`，然后运行：

```bash
# 每段录像打印汇总（检出/追踪率、150 ms 预测误差、耗时 avg/max/p50/p95/p99、每帧分类调用次数）
./scripts/run_video_regression.sh

# 额外导出逐帧 CSV（第 3 个参数为输出目录），并对照冻结基准判定
./scripts/run_video_regression.sh ./build/plate_test config/blue_plate4.yaml outputs/run_new
python3 scripts/regression_report.py outputs/run_new --golden scripts/regression_golden.csv

# 两次运行逐帧对比（改算法前后各跑一次）：列出丢检/新增检出/编号变化/位置偏移 >1 cm 的帧
python3 scripts/regression_report.py outputs/run_old outputs/run_new
```

判定规则（`regression_report.py`）：任一录像的检出率或追踪率下降超过 `0.5` 个百分点、灭灯负样本 `042352` 出现任何检出、或 150 ms 预测误差上升超过 `max(0.3 cm, 5%)`，即判失败。耗时只报告不设闸门（与机器相关）。录像放在其他目录时用 `VIDEO_DIR=/path/to/videos` 指定。

单帧耗时统计建议看 **p95/p99** 而不是 max：max 常被操作系统调度抖动主导（同一份二进制重复运行，max 会落在不同帧上）。比较两版耗时时，应交替多轮运行并逐帧取中位数。

### 兜底尾延迟优化前后 A/B（交替 3 轮、逐帧中位数，单位 ms）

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

### 已验证基线参考表（`1440×1080 @ 47.49 Hz`，`150 ms` 超前预测）

| 录像文件 | 帧数 | 检出率 (`2L / 1L / 0L`) | 追踪率 | 测距范围 (m) | 150ms 预测误差 | 算法均耗 / 峰值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rec_20261206_134758.avi` | 1515 | `99.08% (1440/61/0)` | `99.60%` | `0.47 ~ 1.16` | `11.26cm / 215.44px` | `0.50ms / 10.38ms` |
| `rec_20261206_134844.avi` | 1813 | `100.00% (1805/8/0)` | `99.89%` | `0.86 ~ 1.56` | `14.64cm / 180.58px` | `0.30ms / 6.09ms` |
| `rec_20261206_134933.avi` | 2959 | `95.78% (2762/72/0)` | `96.08%` | `1.05 ~ 2.49` | `29.52cm / 191.42px` | `0.27ms / 3.85ms` |
| `rec_20261206_125250.avi` | 1239 | `96.61% (754/443/0)` | `95.40%` | `0.63 ~ 0.91` | `1.71cm / 21.54px` | `0.49ms / 5.49ms` |
| `rec_20261206_050359.avi` | 1179 | `97.12% (348/797/0)` | `97.12%` | `0.56 ~ 0.73` | `1.96cm / 44.01px` | `0.56ms / 7.43ms` |
| `rec_20261206_050426.avi` | 520 | `100.00% (334/184/2)` | `99.62%` | `0.75 ~ 1.09` | `2.77cm / 16.78px` | `0.55ms / 6.36ms` |
| `rec_20261206_050328.avi` | 1342 | `90.69% (1208/9/0)` | `88.38%` | `0.36 ~ 0.86` | `0.86cm / 12.11px` | `0.75ms / 5.94ms` |
| `rec_20261206_042156.avi` | 1392 | `99.21% (813/567/1)` | `99.57%` | `0.81 ~ 1.04` | `7.18cm / 34.23px` | `0.44ms / 7.24ms` |
| `rec_20261206_042235.avi` | 991 | `100.00% (989/2/0)` | `99.80%` | `0.43 ~ 1.43` | `1.40cm / 29.89px` | `0.37ms / 3.71ms` |
| `rec_20261206_042304.avi` | 1466 | `87.04% (722/554/0)` | `87.38%` | `0.64 ~ 1.09` | `5.39cm / 41.90px` | `0.94ms / 4.45ms` |
| **`rec_20261206_042352.avi` (灭灯负样本)** | **1379** | **`0.00% (0/0/0)`** | **`0.00%`** | `N/A` | **`0 FP`** | **`0.10ms / 2.61ms`** |
| `rec_20261206_160645.avi` | 1190 | `99.08% (1034/145/0)` | `99.50%` | `0.49 ~ 0.92` | `8.90cm / 135.56px` | `0.48ms / 4.82ms` |

---

## 5. 实机相机联调测试

连接海康工业相机后执行：

```bash
# 带界面调试（显示目标框、28x28 二值数字、EKF 预测箭头）
./build/plate_test --config config/blue_plate4.yaml

# 无界面实车运行时（纯命令行输出）
./build/plate_headless --config config/blue_plate4.yaml
```

GUI 快捷键：
- `v`：开始/停止录制原始视频（保存至 `data/videos/rec_*.avi`）
- `s`：抓拍当前帧（保存至 `data/calibration/snap_*.png`）
- `m`：开关二值掩码调试窗口
- `o`：开关动态 ROI 预测搜索
- `[` / `]`：步进调整蓝/红通道差阈值 `±5`
- `r`：重置 EKF 状态与膨胀系数
- `q` / `ESC`：安全退出
