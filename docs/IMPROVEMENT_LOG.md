# 改进实测记录

## 阶段 0（2026-12-10）

从 `claude/code-review-fe7b36` 的 `9e8c52e` 取基线。在 VMware 虚拟机上构建 Release，使用 12 个 vCPU（Intel Core Ultra 9 275HX）、GCC 11.4、OpenCV 4.5.4 和 `-O3 -march=native`。前后各执行一次 `ctest`，均为 4/4 通过，含录像回归。合成基准前后的检测结果和误差相同。四板用例为 3.55 cm、10.2 px、100% 跟踪。

### 改动与合计指标

`eval_suite.py --repeat N` 在 `N > 1` 时串行回放 N 轮。每轮原始 CSV 与日志存入 `round_N` 目录。按帧号和时间戳对齐后，对每帧的 `algo_ms` 取中位数，再算整段与合计的延迟统计。精度计算读取第一轮。用 `--reuse --repeat N` 可以复算。

| 指标 | 原版并行评测 | 三轮串行评测 |
|---|---:|---:|
| 正样本帧数 | 18,307 | 18,307 |
| det / trk | 95.23% / 95.26% | 95.23% / 95.26% |
| 跟踪中断 | 36 | 36 |
| 150 ms 预测 RMSE（cm） | 14.03 | 14.03 |
| ang RMS / p50 / p90（mrad） | 74.3 / 15.8 / 129.9 | 74.3 / 15.8 / 129.9 |
| 2L 距离 / 偏航 / 横向噪声（mm / ° / mm） | 8.0 / 2.69 / 3.2 | 8.0 / 2.69 / 3.2 |
| 2L / 1L 重投影中位数（px） | 2.46 / 11.12 | 2.46 / 11.12 |
| 分类次数 / 帧 | 5.4 | 5.4 |
| 042352 灭灯误检 | 0 / 1,379 | 0 / 1,379 |

每轮 19,686 帧，三轮原始 dump 的非耗时字段均与原版并行 dump 逐字节一致。两个 JSON 都能从原始 dump 逐字节复算，另用独立计算核对了逐段与合计的延迟。`055806` 留出集为 2,383 / 2,701 帧检出（88.23%），ang RMS / p50 / p90 为 84.3 / 29.2 / 152.9 mrad。

除留出集后的 11 段正样本共 15,606 帧，det / trk 为 96.44% / 96.33%，跟踪中断 27 次，ang RMS / p50 / p90 为 72.6 / 14.7 / 126.3 mrad。后续调参对照 `outputs/base_tune.json`，阶段报告单列 `055806`。

### 延迟基线

| 范围 | 串行第 1 轮 avg / p99 / max（ms） | 串行三轮逐帧中位数 avg / p99 / max（ms） |
|---|---:|---:|
| 12 段正样本（`eval_suite` 合计） | 0.443 / 2.107 / 12.690 | 0.433 / 2.066 / 5.459 |
| 13 段全部录像（含灭灯） | 0.419 / 2.086 / 12.690 | 0.410 / 2.038 / 5.459 |
| 12 段 Release 录像 | 0.391 / 1.926 / 12.690 | 0.382 / 1.856 / 5.459 |
| 055806 留出集 | 0.597 / 2.359 / 4.510 | 0.587 / 2.247 / 4.510 |

复测前 `vmstat` 的单秒 CPU 空闲率为 88–96%，回放期间每 5 秒采样为空闲 77–84%、steal 0%。13 段的单轮最坏耗时为 12.690、4.925、6.121 ms。三轮逐帧中位数后的最坏值落在 `050328`，低于 6.06 ms。单轮仍出现超时，本阶段数值差异来自重复采样和统计口径。

150 ms 误差以未来的 PnP 观测为参照，包含该观测的噪声。录像以外的实时相机和端到端延迟留待实时测试，旧 README 数据与 `regression_golden.csv` 留到阶段 5 更新。

### 复现

```bash
export VIDEO_DIR=/home/lgnatius/rm_vision_aim/data/videos
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
./build/plate_test --config config/blue_plate4.yaml --benchmark
python3 scripts/eval_suite.py --bin build/plate_test \
    --out outputs/eval_run/baseline --json outputs/base.json

tuning_videos=outputs/eval_run/tuning-videos
mkdir -p "$tuning_videos"
for video in "$VIDEO_DIR"/rec_*.avi; do
    if [[ ${video##*/} != rec_20261209_055806.avi ]]; then
        ln -sfn -- "$(realpath -- "$video")" "$tuning_videos/${video##*/}"
    fi
done
VIDEO_DIR="$tuning_videos" python3 scripts/eval_suite.py --reuse \
    --out outputs/eval_run/baseline --json outputs/base_tune.json

python3 scripts/eval_suite.py --bin build/plate_test --serial --repeat 3 \
    --out outputs/eval_run/latency --json outputs/base_lat.json
```

待其他任务结束后执行最后一条。三份 JSON 保存在当前工作树的 `outputs/`，逐帧复算与对照结果保存在 `outputs/eval_run/verify-baseline.log`。

## 阶段 1：预测（2026-12-10）

调参只看不含 055806 的 11 段（`outputs/base_tune.json`，15,606 帧）；055806 只在每步最后报告。

### 1.1 离群归因

按"发出预测那一帧的模式 → 150 ms 后参照帧的模式"拆分调参集的角误差平方和：

| 来源 | 样本 | 占平方误差 | RMS（mrad） |
|---|---:|---:|---:|
| 2L → 2L（以三段来回晃动录像为主） | 11,564 | 80.7% | 73.9 |
| 无检出帧发出的预测（滑行）→ 2L | 67 | 9.6% | 335.0 |
| 2L → 1L / 1L → 2L（模式切换） | 869 | 8.1% | 81–89 |
| 1L → 1L | 2,276 | 1.4% | 22.0 |

- **滑行外推失控。** 跟踪器在 TEMP_LOST 期间（最长 0.4 s）按最后速度一直外推。例：134933 第 1371 帧预测 y = −1.17 m，实际 +0.36 m，误差 919 mrad。
- **050359 / 125250 的离群来自 1L。** 050359 第 1035–1050 帧、125250 第 406–422 / 626–646 帧全部是 1L：装甲板几乎静止，单灯条补全的另一半在两个离散宽度假设之间逐帧来回跳（偏航 37°↔46°、−48.5°↔−55.8°、44°↔33°），中心横向跳约 8 mm，跟踪器把它当成运动，150 ms 预测逐帧摆动约 ±5 cm。恢复 2L 后（050359 第 1053 帧起）重投影降到 4–5 px，预测立即稳定。050359 的 1L → 2L 切换样本 RMS 76 mrad。
- 2L ↔ 1L 切换处的距离跳变中位数 29.7 mm、p95 108.5 mm（`pose_report.py`）：1L 拟合相对 2L 有系统偏差，留到 1.3 与阶段 2 处理。

### 1.2 滑行时速度衰减（`tracker.coast_tau`）

无匹配的帧里，中心速度（及加速度）按 `exp(−dt / coast_tau)` 衰减；自旋角速度 W 不衰减（四板陀螺被挡住时仍在转）。按时间而不是帧数衰减，165 Hz 下单帧漏检只损失约 6% 速度。

| coast_tau（调参集） | ang RMS | ang p50 | pred cm |
|---|---:|---:|---:|
| 0（基线） | 72.6 | 14.66 | 14.75 |
| 0.05 s | 68.4 | 14.40 | 13.00 |
| **0.1 s（采用）** | **68.9** | **14.44** | **13.20** |
| 0.2 s | 69.7 | 14.47 | 13.52 |
| 0.1 s，仅 TEMP_LOST 后才衰减 | 70.3 | 14.54 | 13.79 |

取 0.1 s 而不是最优的 0.05 s：它与手持/底盘驱动目标的速度去相关时间同量级（一次折返约 0.2 s），不追逐本数据集的最优点。"仅 TEMP_LOST 后衰减"的变体保住了合成匀速用例，但录像收益减半，未采用。

全部 13 段（对 `outputs/base.json`）：det 不变（95.23%），trk 95.26 → 95.32%，中断 36 → 36，pred 14.03 → 12.62 cm（−10.0%），ang RMS 74.3 → 71.0 mrad（−4.5%），p50 15.83 → 15.67，p90 129.9 → 129.6。逐段无退化，134933 ang RMS 102.5 → 89.7。留出集 055806：ang RMS 84.3 → 82.7，pred 8.02 → 7.96 cm，检出不变。

代价：合成基准"匀速 1.5 m/s（3% 随机丢帧）"由 3.76 cm / 6.3 px 变为 3.93 cm / 9.2 px（47.5 Hz 下一次丢帧损失 19% 速度）；"急停折返"由 18.14 改善到 16.04 cm；静止、正弦、四板陀螺不变。新增单元测试 `tracker coasting stays bounded`（1 m/s 目标消失 0.3 s：不衰减时超前点漂移 0.47 m，衰减后 0.11 m）。
