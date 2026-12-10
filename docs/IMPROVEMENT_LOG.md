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
