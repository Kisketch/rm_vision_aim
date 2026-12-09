<p align="center">
  <img src="docs/assets/logo.svg" width="160" alt="rm_vision_aim logo">
</p>

<h1 align="center">rm_vision_aim</h1>

<p align="center">
  <strong>See the plate through blur, pitch and occlusion; run it headless in under 28 MB.</strong><br>
  A C++17 vision auto-aim core: 3-landmark 4-tier detection → zero-DNN TinyOnnxMlp → IPPE 3D pose → 13-state EKF → 1920×1080 telemetry HUD.<br>
  OpenCV 4 only (no <code>opencv_dnn</code>, no <code>protobuf</code>, no ROS, no Eigen). Built for Hikrobot MVS at 47.5–165 Hz.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/C%2B%2B-17-3b82f6" alt="C++17">
  <img src="https://img.shields.io/badge/OpenCV-4%20(no%20DNN)-14b8a6" alt="OpenCV 4 without DNN">
  <img src="https://img.shields.io/badge/TinyOnnxMlp-784%E2%86%928-8b5cf6" alt="Native TinyOnnxMlp">
  <img src="https://img.shields.io/badge/Headless%20RSS-~27.5%20MB-10b981" alt="Headless Peak RSS 27.5 MB">
  <img src="https://img.shields.io/badge/p99%20latency-1.89%20ms-10b981" alt="p99 frame latency 1.89 ms">
  <a href="https://github.com/Kisketch/rm_vision_aim/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/release-v1.0.0-0ea5e9" alt="Release v1.0.0"></a>
  <img src="https://img.shields.io/badge/license-MIT-f59e0b" alt="MIT license">
</p>

<p align="center">
  Languages: <a href="README.md">English</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <img src="docs/assets/dashboard_opt_preview.jpg" width="780" alt="1920x1080 real-time telemetry HUD on real video"><br>
  <sub>Real footage (<code>demo_20261206_160645_dashboard.avi</code>, frame 350, <code>1440×1080</code> source in a <code>1920×1080</code> HUD). Shows live <code>1L</code> landmark fusion, latency function <code>L(t)</code> (<code>0.70 ms</code> / <code>1377 FPS</code>), 3D PnP-vs-EKF depth fit (<code>R² = 0.930</code>), and <code>150 ms</code> ahead trajectory verification. Regenerate with <code>--video ... --record ... --dashboard</code>.</sub>
</p>

---

## At a glance

- **What it does.** Detects enemy armor plates in every frame via three landmarks (left bar, right bar, digit), solves each plate's 3-D pose against measured 6 mm intrinsics, tracks the whole robot with a 13-state adaptive EKF, and renders an optional `1920×1080` real-time diagnostic dashboard.
- **Why it holds under steep pitch, motion blur, and partial occlusion.** Classical two-bar detectors drop whenever one bar is occluded or squashed at 75° pitch. This detector degrades gracefully across four tiers (`2L → 2L+D → 1L/1L+D → 0L+D`), recovering **+35.8 to +67.6 pp** on hard oblique recordings while keeping **0 false positives** on all 1,379 frames of the lights-off negative clip.
- **Why it fits in ~28 MB at sub-millisecond latency.** Replacing `opencv_dnn` + `libprotobuf` with a native 220-line ONNX `Gemm+Relu` engine (`TinyOnnxMlp`), paired with even-row pigeonhole scanning and persistent member scratch buffers, cuts empty-frame full scan by **25×** (`2.28 → 0.09 ms`, `0.035 ms` headless self-test) and lowers `plate_headless` Peak RSS by **72.4%** (`101.9 → 27.5 MB`).
- **Why every number is reproducible.** Offline unit/synthetic benchmarks run straight from the cloned repository; all 12 real camera recordings (`540 MB`), 23 calibration images (`48 MB`), and the rendered `1920×1080` telemetry demo video (`250 MB`) ship in [Release `v1.0.0`](https://github.com/Kisketch/rm_vision_aim/releases/tag/v1.0.0) with SHA-256 verification.

- **What this release adds.** Hard-frame fallback search is now evaluated speculatively in parallel and committed in its original order, and the ROI-miss rescan no longer repeats rejected work: across all 12 recordings p99 latency drops **`3.73 → 1.89 ms`** and the worst frame **`10.74 → 4.78 ms`** (inside the `6.06 ms` `165 Hz` budget), with detections unchanged on every frame. The camera now **reconnects automatically after an unplug**, and exposure stamps come from the **device clock**, adding back the ~`5.4 ms` readout + USB transfer the old stamps missed. `plate_test` and `plate_headless` share one `Pipeline`; `ctest` runs unit tests and the video regression gate.

![Optimization impact: latency and peak RSS memory](docs/charts/latency_memory.svg)

![This release vs v1.0.0: latency percentiles over all frames and p99 per recording](docs/charts/tail_latency.svg)

The system is organized around three constraints that matter on a real turret host: **geometry** — treating left bar, right bar, and sticker `"4"` as coupled planar landmarks rather than requiring both bars to be pristine; **footprint** — shedding heavy DNN/GUI runtime links and heap allocations so 165 Hz leaves over `5 ms` of per-frame margin in `< 30 MB` RSS; and **evidence** — freezing calibration, synthetic corner cases, and all 12 recordings into repeatable scripts. Full tables sit beside their charts in [Measured data](#measured-data).

## Quick start

Ubuntu 22.04+ (or Linux), CMake ≥ 3.16, a C++17 compiler, OpenCV 4, and Hikrobot MVS SDK (`/opt/MVS`; only needed for the live camera: without it the camera mode is disabled and video / image / benchmark / self-test still build). Clone, build Release binaries, run offline verification immediately, then fetch the `v1.0.0` media bundle:

```bash
git clone https://github.com/Kisketch/rm_vision_aim.git
cd rm_vision_aim

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT=/opt/MVS
cmake --build build -j"$(nproc)"

./build/plate_headless --config config/blue_plate4.yaml --self-test
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_blue_on.jpg --no-gui
./build/plate_test --config config/blue_plate4.yaml --image data/images/plate4_off.jpg --no-gui
./build/plate_test --config config/blue_plate4.yaml --benchmark
(cd build && ctest --output-on-failure)   # unit tests + self-test (+ video regression gate when videos exist)

./scripts/download_dataset.sh
./scripts/run_video_regression.sh
```

To inspect the `1920×1080` HUD video locally without downloading all raw clips: `./scripts/download_dataset.sh --demo`. To re-render it from the raw recording:

```bash
./build/plate_test --config config/blue_plate4.yaml \
  --video data/videos/rec_20261206_160645.avi \
  --record outputs/repro_dashboard.avi \
  --dashboard --no-gui
```

**Release `v1.0.0` assets** (SHA-256 verified by `scripts/download_dataset.sh`):

| Asset | Size | Contents | Role |
|---|---:|---|---|
| `demo_20261206_160645_dashboard.avi` | 250 MB | `1920×1080` MJPG, 1,190 frames (`47.49 fps`) | Final optimized HUD showcase (`L(t)`, `R²`, 150 ms trace) |
| `rm_vision_aim_raw_videos.tar` | 540 MB | 12 `rec_*.avi` clips (`16,985` frames total) | Full real-camera regression benchmark (`MV-CS016-10UC`) |
| `rm_vision_aim_calibration_snaps.tar` | 48 MB | 23 `snap_*.png` chessboard captures | 6 mm lens intrinsic calibration dataset (`RMS = 0.175 px`) |
| `SHA256SUMS.txt` | 298 B | SHA-256 digests | Automated integrity check |

## Contents

- [At a glance](#at-a-glance) · [Quick start](#quick-start)
- [Design rationale](#design-rationale) — what each stage does, what failed in field clips, and the fixes
- [Measured data](#measured-data) — calibration, memory/latency tables, 12 real videos, and 13-case synthetic benchmark
- [Repository layout](#repository-layout)
- [Build, run and 165 Hz deployment](#build-run-and-165-hz-deployment)
- [Limitations and open problems](#limitations-and-open-problems)
- [Documentation](#documentation) · [License](#license)

## Design rationale

![Pipeline: one 1440×1080 frame, from MVS sensor to 150 ms 3D prediction](docs/diagrams/pipeline.svg)

Each subsystem keeps the hot path lean while guarding against silent field failure modes.

### Three-landmark 4-tier cascade (`2L → 2L+D → 1L/1L+D → 0L+D`)

A normal frame pairs two blue light bars and classifies the warped `28×28` digit (`2L`). On fast maneuvers, partial occlusion, or extreme pitch, one or both light bars disappear while the reflective `"4"` sticker remains sharp. Rather than dropping the target, `ArmorDetector` cascades cleanly through four tiers:

1. **Tier 1 (`2L`)**: Geometric two-bar pairing + PCA axis sub-pixel corner refinement (`refine_corners: 1`) + saturated-core fragment stitching (`merge_split_lights: 1`).
2. **Tier 2 (`2L+D`)**: Under steep `~75°` pitch, light bars squash toward dots and two-bar height collapses. Fusing the digit box vertical span restores armor height and cross-fits the four corners (`1.0000` confidence in synthetic `75°` benchmark).
3. **Tier 3 (`1L` / `1L+D`)**: When one bar is occluded or clipped at the frame edge, `inferArmorFromSingleBar` reconstructs the missing side using three tracked invariants — **prior yaw** (`last_yaw`), **perspective shear** (`single_light_shear_enable`), and **landmark-anchored roll**.
4. **Tier 4 (`0L+D`)**: Short-horizon tracking-only continuation (`digit_only_max_streak = 15`, strict `0.90` confidence and dark-border ring contrast check) when both bars blink out briefly.

**Fixes decided by real failure frames:**

- **Steep-pitch `1L+D` depth inflation.** Extending `1L` with digit fusion originally fed inflated synthetic bar corners directly into PnP, pushing reported distance upward on steep downward angles. Clamping depth back to the 2D `IPPE` estimate (`clipped_bar_depth_guard: 1`) stopped depth runaway while preserving `0.9899` confidence at `75°` pitch.
- **False background fusion on `042304`.** Frames `810` and `1001` originally triggered false `1L+D` locks (`042304` hovered at `80.35%`). Enforcing three planar projective invariants — `(1)` positive digit contrast relative to its dark border ring, `(2)` consistent digit-to-bar height ratio (`0.55`), and `(3)` aspect consistency (`digit_armor_width_ratio = 1.753`) — raised `rec_20261206_042304.avi` detection from **80.35% → 87.04%** (tracking **83.22% → 87.38%**, 150 ms pred error `5.45 → 5.39 cm`) with `0 FP` on empty background clips.
- **Duplicate fallback in tracking ROI.** Guarding `1L` reconstruction against overlapping `2L` candidates eliminated redundant MLP evaluations per ROI frame.

### Zero-DNN `TinyOnnxMlp` and Pigeonhole fast scan

Profiles showed `cv::dnn::readNetFromONNX` + `libprotobuf` inflated binary link footprint and Peak RSS (`~101.9 MB`), while dense full-frame `BGR` thresholding + morphology spent `~2.28 ms` on completely empty frames.

- **Pure C++17 ONNX MLP (`TinyOnnxMlp`).** `model/mlp.onnx` (`420 KB`) is a pure `784 → 120 → 84 → 8` `Gemm + Relu` network. `TinyOnnxMlp` parses its protobuf weights directly, stores `W1` transposed, and accumulates `W1ᵀ·x` only across nonzero `{0, 255}` mask pixels into stack arrays. Result: bit-exact `0.999979` confidence on `plate4_blue_on.jpg` and **bit-identical** frame-by-frame detections across all 12 videos, with zero `opencv_dnn` or `libprotobuf` dependency.
- **Even-row Pigeonhole pre-scan & persistent scratch buffers.** Before allocating a full `1440×1080` mask, `ArmorDetector` scans even rows in memory-contiguous stride (skipping `50%` of empty background pixels via `min_light_length` pigeonhole bounds), extracts a tight `active_roi`, runs a manual bitwise `1×3` horizontal erosion directly on `uint8_t*` rows, and reuses persistent member vectors (`mask_vec_`, `morph_vec1_`, `morph_vec2_`) plus opt-in `DetectorDebug::want_mask`.
- **Headless runtime split (`plate_headless`).** Links only `opencv_core`, `opencv_imgproc`, `opencv_calib3d`, and `libMvCameraControl` with `-O3 -march=native -Wl,--as-needed`. Linux `VmHWM` Peak RSS drops from `101.9 MB` to **27.5 MB** (`28,136–28,484 KB`).

### 3D pose and 13-state whole-robot EKF

`PoseEstimator` solves planar `SOLVEPNP_IPPE` using measured 6 mm intrinsics (`fx ≈ 1748.6 px`, `RMS = 0.175 px`), screens physical invariants (positive depth, finite matrix, plausible pitch), and refines yaw via coarse-to-fine reprojection search weighted by prior continuity (`yaw_prior_weight: 0.15`).

**The armor model includes roll (`pose.estimate_roll: 1`).** The old yaw/fixed-pitch model could not fit a plate tilted in the image, so the tilt leaked into yaw (~1.5 deg of false yaw per degree of tilt): only 27% of the frames in the 13 recordings are tilted under 2 deg, and the reprojection error grew linearly with tilt (correlation 0.90, 27 px at 10–15 deg). Roll now starts from the IPPE solution, is refined after the yaw search, and yaw is refined once more: median reprojection error **`13.0 → 2.7 px`**, flat across tilt, two-bar yaw frame-to-frame noise **−36%**, distance unchanged. `0` reproduces the old results frame for frame. Check it with `scripts/pose_report.py`.

`WholeRobotTracker` maintains a 13-dimensional state vector `[xc, vxc, yc, vyc, zc, vzc, yaw, v_yaw, r1, r2, dz, ...]` with:
- **Anisotropic measurement covariance**: tight transverse sigma (`pixel_noise = 1.0 px`) vs coarser radial depth noise along the ray.
- **Z-symmetric perpendicular-acceleration Singer damping**: adapts to sharp lateral reverses (`manoeuvre_damp_gain: 0.8`, `nis_manoeuvre_thres: 7.5`) without blowing up straight-line velocity leads (`-57.0%` 150 ms 3D error vs raw observations on constant-velocity tests).
- **Dual mode support**: single-plate bench stabilization (`armors_num: 1`, `obs_freeze_scale: 0.05` in `config/blue_plate4.yaml`) or 4-plate whole-robot spinning mode (`armors_num: 4`, `obs_freeze_scale: 1.0`, `-21.7%` 150 ms 3D error in synthetic spin tests).

### Camera: unplug recovery and device-clock exposure stamps

Both `MvsCamera` ([src/mvs_camera.cpp](src/mvs_camera.cpp)) improvements were measured on the Hikrobot `MV-CS016-10UC` (details in [PR #1](https://github.com/Kisketch/rm_vision_aim/pull/1)):
- **Automatic reconnect.** An SDK disconnect event, `MV_CC_IsDeviceConnected`, repeated grab errors or `2 s` without a frame marks the camera lost; the handle is closed and the device re-enumerated with `0.25 → 0.5 → 1 → 2 s` back-off, accepting only the same serial number, and every setting (exposure, gain, frame rate, white balance, values changed at run time) is re-applied. Measured: unplug detected within `0.2 s`, full frame rate back about `1 s` after re-plugging, `SIGINT` honoured within `130 ms` while reconnecting. `grab()` returning false now only means "no frame right now"; the main loops no longer exit on a dropout.
- **Device-clock stamps.** The old stamp was the host arrival time, which missed the readout + USB transfer after the exposure (~`5.4 ms` per full frame) and picked up host scheduling jitter (up to `37 ms` late on a loaded host). The exposure midpoint now comes from the device clock (`10 ns` ticks, `+50…70 ppm` drift tracked, see [device_clock.hpp](include/autoaim/device_clock.hpp)) and is independent of host load. The transfer latency is estimated from the payload by default and can be overridden with `camera.transfer_latency_us`; `AUTOAIM_CAMERA_TS_STATS=<seconds>` prints the old-vs-new stamp distribution and clock drift.

### Real-time `1920×1080` telemetry dashboard (`--dashboard`)

For quantitative tuning on bench clips without external plotting scripts, `include/autoaim/dashboard.hpp` and `src/dashboard.cpp` compose a live `1920×1080` dual-pane frame:
- **Left `1280×960` view**: live detection polygon, `[1L]`/`[0L]` tier tag, 20-frame EKF trail, `150 ms` ahead red reticle, and timeline scrubber.
- **Right `640×1024` telemetry HUD**: 4 KPI cards, live processing latency curve $L(t)$ with `6.06 ms (165 Hz)` ceiling reference, PnP-vs-EKF 3D depth curve with sliding $R^2$, delayed-verification `150 ms` actual vs predicted trajectory, and fit residual / MLP confidence history.

## Measured data

### Calibration and physical geometry (`config/blue_plate4.yaml`)

Measured from 18 sharp chessboard frames selected out of 23 captures in `data/calibration/` (`cv::calibrateCamera` with `CALIB_FIX_K3`):

| Parameter | Measured Value | Notes |
|---|---|---|
| Camera sensor | Hikrobot `MV-CS016-10UC` | `1440×1080` BGR, `exposure_us: 2500`, `gain_db: 14.0`, `47.5 Hz` recorded (`165 Hz` capable) |
| Lens & intrinsics | `6 mm` (`fx = 1748.6161`, `fy = 1748.5958`, `cx = 705.5535`, `cy = 553.4645`) | `18/23` chessboard views, `RMS = 0.175 px` |
| Distortion (`k1, k2, p1, p2, k3`) | `[-0.081666, 0.112369, 0.000572, -0.001226, 0.0]` | Fitted directly with `CALIB_FIX_K3` |
| Small armor plate (Blue `#4`) | `13.5 × 5.5 cm` light-bar center (`14.0 cm` outer span) | `small_light_width: 0.135`, `small_light_height: 0.055` |
| Sticker `"4"` outer dimensions | `7.7 cm (W) × 10.0 cm (H)` | Encoded via `digit_bar_height_ratio: 0.55`, `digit_armor_width_ratio: 1.753` |

### Optimization impact: latency, memory and 165 Hz scaling

Single-thread Release (`-O3 -march=native` on Ubuntu 22.04.5 LTS, Intel Core Ultra 9 275HX, measured with `/usr/bin/time -v` and built-in millisecond timers):

| Workload | Before (`opencv_dnn`) | `plate_test` (After) | `plate_headless` (After) | Delta |
|---|---:|---:|---:|---|
| Empty full scan (`042352.avi`, 1,379f) | `2.28 ms` avg (`3.00s` total) | `0.09–0.10 ms` avg (`0.29s` total) | `0.032–0.038 ms` (`--self-test`) | **25× faster** (`0 FP`) |
| Active video (`160645.avi`, 1,190f) | `0.91 ms` avg (`0.89s` total) | `0.48 ms` avg (`0.42s` total, max `4.82 ms`) | — | **1.9× faster** |
| Mid-range Full / ROI (`--benchmark`) | `1.55 ms` Full | `0.21–0.27 ms` Full / `0.15–0.18 ms` ROI | `0.178 ms` full pipeline (`200/200`) | **5.7×–7.4× faster** |
| Peak RSS (`VmHWM`) | `97.6–101.9 MB` | `86.5–90.5 MB` | **`27.5–27.8 MB`** (`28,136–28,484 KB`) | **−72.4% RAM** |
| Memory growth at `165 Hz` (`6.06 ms` budget) | — | — | **Constant (`+~3 KB` for `match_hist_`)** | `6.4×–60×` compute headroom |

**Fallback tail latency (detections unchanged frame for frame).** Average latency was already low; what threatens a `165 Hz` budget is the hard frames, where time ≈ `0.3 ms + ~50 µs × digit classifications` and the single-bar / digit-fusion fallbacks could spend up to 160 classifications on one frame. Three changes, all keeping the output bit-identical:
- when the ROI pass misses and the full frame is rescanned, bars and bar pairs the ROI pass already rejected are not evaluated again;
- independent fallback hypotheses are evaluated speculatively in parallel and committed in their original order (`detector.fallback_threads`: `0` = auto, `1` = strictly sequential);
- hot-path micro-optimizations: histogram order statistics instead of four `nth_element` calls, the corner PCA skips background pixels whose weight is exactly zero, per-thread classifier scratch buffers.

A/B over all 12 recordings (16,985 frames), interleaved 3 runs, per-frame median:

| Metric | Before | After | Change |
|---|---:|---:|---|
| Mean / p50 | `0.456 / 0.336 ms` | `0.370 / 0.330 ms` | mean `−19%` |
| p95 / p99 | `1.20 / 3.73 ms` | `0.67 / 1.89 ms` | `−44% / −49%` |
| p99.9 / worst frame | `6.06 / 10.74 ms` | `3.13 / 4.78 ms` | worst frame now inside the `6.06 ms` `165 Hz` budget |
| Frames > 2 ms | `680` | `129` | `−81%` |
| Detection / tracking / 150 ms error | — | **identical on every frame** | `0` frames differ |

On the heaviest clip (`042304`) total CPU time did not grow either (user `6.24 → 5.45 s`): the exact micro-optimizations save more work than speculation wastes. Reproduce with [docs/TESTING.md](docs/TESTING.md) section 4.

### 12 real recordings (`1440×1080 @ 47.49 Hz`, `150 ms` prediction)

![12 real recordings: detection recovery and per-frame latency](docs/charts/video_regression.svg)

This release averages **0.37 ms/frame** over all **16,985 frames** (v1.0.0: `0.46 ms/frame`) with a p99 of **1.89 ms**. Detection, tracking and prediction error stayed identical through every optimization; the latency column below is this release (3 interleaved runs, per-frame median):

| Recording | Frames | Detected (`2L / 1L / 0L`) | Tracking | Range (m) | 150 ms Pred Error | Avg / p99 Latency |
|---|---:|---:|---:|---:|---:|---:|
| `rec_20261206_134758.avi` | 1515 | `99.08% (1440/61/0)` | `99.60%` | `0.47 ~ 1.16` | `11.26 cm / 215.44 px` | `0.42 ms / 1.97 ms` |
| `rec_20261206_134844.avi` | 1813 | `100.00% (1805/8/0)` | `99.89%` | `0.86 ~ 1.56` | `14.64 cm / 180.58 px` | `0.28 ms / 0.42 ms` |
| `rec_20261206_134933.avi` | 2959 | `95.78% (2762/72/0)` | `96.08%` | `1.05 ~ 2.49` | `29.52 cm / 191.42 px` | `0.22 ms / 1.28 ms` |
| `rec_20261206_125250.avi` | 1239 | `96.61% (754/443/0)` | `95.40%` | `0.63 ~ 0.91` | `1.71 cm / 21.54 px` | `0.41 ms / 1.87 ms` |
| `rec_20261206_050359.avi` | 1179 | `97.12% (348/797/0)` | `97.12%` | `0.56 ~ 0.73` | `1.96 cm / 44.01 px` | `0.47 ms / 2.08 ms` |
| `rec_20261206_050426.avi` | 520 | `100.00% (334/184/2)` | `99.62%` | `0.75 ~ 1.09` | `2.77 cm / 16.78 px` | `0.42 ms / 3.00 ms` |
| `rec_20261206_050328.avi` | 1342 | `90.69% (1208/9/0)` | `88.38%` | `0.36 ~ 0.86` | `0.86 cm / 12.11 px` | `0.57 ms / 2.11 ms` |
| `rec_20261206_042156.avi` | 1392 | `99.21% (813/567/1)` | `99.57%` | `0.81 ~ 1.04` | `7.18 cm / 34.23 px` | `0.41 ms / 1.60 ms` |
| `rec_20261206_042235.avi` | 991 | `100.00% (989/2/0)` | `99.80%` | `0.43 ~ 1.43` | `1.40 cm / 29.89 px` | `0.36 ms / 0.74 ms` |
| `rec_20261206_042304.avi` | 1466 | `87.04% (722/554/0)` | `87.38%` | `0.64 ~ 1.09` | `5.39 cm / 41.90 px` | `0.60 ms / 2.28 ms` |
| **`rec_20261206_042352.avi` (lights-off neg)** | **1379** | **`0.00% (0/0/0)`** | **`0.00%`** | `N/A` | **`0 FP`** | **`0.10 ms / 0.17 ms`** |
| `rec_20261206_160645.avi` | 1190 | `99.08% (1034/145/0)` | `99.50%` | `0.49 ~ 0.92` | `8.90 cm / 135.56 px` | `0.44 ms / 1.78 ms` |

### Offline images & 13-case synthetic benchmark (`--benchmark`)

| Check | Outcome | Key Reading |
|---|---|---|
| `data/images/plate4_blue_on.jpg` | Pass (`#4 small`) | `lights=2 armors=1`, `conf=0.999979`, `dist=0.297 m` |
| `data/images/plate4_off.jpg` | Pass (`0 FP`) | `lights=0 armors=0` (strictly zero false positives) |
| Synthetic 13-case `--benchmark` (detector) | `13 / 13` Pass | `75° 2L+D` (`1.0000`), `75° 1L+D` (`0.9899`), `0L+D` (`0.9977`), `1-bar + white wall neg` (`0 FP`) |
| Synthetic `--benchmark` (150 ms EKF) | Pass | Const vel `-57.0%`, stationary `-17.1%`, 4-plate spin `-21.7%` 3D error reduction |

## Repository layout

```text
rm_vision_aim/
├── CMakeLists.txt                       # Release flags (-O3 -march=native -Wl,--as-needed), optional MVS, ctest
├── LICENSE                              # MIT License
├── README.md · README.zh-CN.md          # Bilingual project guide & measured benchmarks
│
├── include/autoaim/                     # Public headers (config, detector, pose, tracker, pipeline, mvs_camera, device_clock, dashboard)
├── src/                                 # Core implementations + main.cpp (plate_test) + headless_main.cpp (plate_headless)
│                                        #   pipeline.cpp: the one-frame chain both binaries share (detect → PnP → rescue → EKF)
├── tests/                               # ctest: autoaim_tests (incl. parallel-vs-sequential fallback equivalence), device_clock_tests
├── tools/camera/camera_ts_probe.cpp     # Live camera: timestamp latch point and transfer-latency measurement (needs SDK)
├── config/
│   └── blue_plate4.yaml                 # Measured 6 mm intrinsics, Blue #4 geometry, single-plate EKF tuning
├── model/
│   ├── mlp.onnx                         # 420 KB digit classifier (784→120→84→8), parsed directly by TinyOnnxMlp
│   └── label.txt                        # 8 class labels
│
├── scripts/
│   ├── download_dataset.sh              # Fetches demo video, 12 raw clips & 23 calibration PNGs from Release v1.0.0
│   ├── run_video_regression.sh          # Batch regression runner across all rec_*.avi clips (optional per-frame CSV)
│   ├── regression_report.py             # Summaries, frame-by-frame run diffs, gate against the golden file
│   ├── pose_report.py                   # Pose precision and output stability (yaw noise, reprojection, switch steps)
│   ├── regression_golden.csv            # Frozen per-video detection / tracking / 150 ms error baseline
│   ├── check_video_regression.sh        # ctest entry for the video regression gate
│   └── camera_unplug_test.sh            # Live camera: unplug / reconnect and Ctrl-C-while-reconnecting checks
├── docs/
│   ├── REPRODUCE.md                     # End-to-end reproduction, calibration & 165 Hz migration guide
│   ├── TESTING.md                       # Acceptance gates, memory audit & full baseline table
│   ├── assets/                          # logo.svg, dashboard_opt_preview.jpg
│   ├── diagrams/                        # pipeline.svg
│   └── charts/                          # latency_memory.svg, video_regression.svg, tail_latency.svg
│
├── data/
│   ├── images/                          # Tracked offline baseline images (plate4_blue_on.jpg, plate4_off.jpg)
│   ├── calibration/                     # 23 chessboard snaps (populated by download_dataset.sh)
│   └── videos/                          # 12 real MVS recordings (populated by download_dataset.sh)
└── outputs/                             # Rendered 1920x1080 telemetry HUD demo video
```

## Build, run and 165 Hz deployment

Requirements: Ubuntu 22.04+, CMake ≥ 3.16, C++17, OpenCV 4 (`core`, `imgproc`, `calib3d` for `plate_headless`; add `imgcodecs`, `videoio`, `highgui` for `plate_test`), and (optionally) Hikrobot MVS SDK.

CMake options: `-DAUTOAIM_WITH_MVS=OFF` skips the live camera; `-DAUTOAIM_NATIVE_ARCH=OFF` drops `-march=native` (required when the binary runs on a different CPU than the build machine); `-DAUTOAIM_BUILD_TESTS=OFF` skips the tests.

```bash
# Release build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT=/opt/MVS
cmake --build build -j"$(nproc)"

# Verify plate_headless pulls zero DNN/GUI shared libraries and stays ~27.8 MB RSS
ldd ./build/plate_headless
/usr/bin/time -v ./build/plate_headless --config config/blue_plate4.yaml --self-test

# On-robot headless deployment
./build/plate_headless --config config/blue_plate4.yaml

# Live GUI bench mode (keys: v=record, s=snap, m=mask, o=ROI, [/]=thresh ±5, r=reset, q=quit)
./build/plate_test --config config/blue_plate4.yaml
```

**Switching camera rate from `47.5 Hz` to `165 Hz` (`6.06 ms` frame period):**

Memory stays constant at **~28–35 MB** (`match_hist_` adds ~3 KB). Update four fields before running at 165 Hz:
1. `camera.frame_rate: 165.0` in [config/blue_plate4.yaml](config/blue_plate4.yaml) (current `exposure_us: 2500.` already fits inside `<= 5000 us`).
2. Scale frame-count tracker hysteresis so 2 frames no longer equal `12 ms`: enable time-based gating (`tracking_thres_time: 0.04` or raise `tracking_thres: 2 → 6`) and raise `lost_grace_frames: 4 → 14` (~85 ms coasting).
3. Raise `detector.digit_only_max_streak: 15 → 45` (~0.27 s `0L+D` coast cap).
4. Optional USB/driver safety margin: bump `MV_CC_SetImageNodeNum` from `2` to `3` in `src/mvs_camera.cpp` (+1.5–4.7 MB).
5. The fallback search uses the OpenCV thread pool by default (`detector.fallback_threads: 0`); on a small robot PC, or to leave CPU for other processes, set `2`–`4`, or `1` for strictly sequential search. Detections are the same either way.
6. Real-time scheduling: once permitted, run `./build/plate_headless --rt --stats 10` (`SCHED_FIFO`; with every CPU saturated it cut the wake-up delay p99 from ~3 ms to ~0.1 ms). Add `--cpus 2,3` only for cores kept free with `isolcpus=`. Permissions, measurements and caveats are in [docs/TESTING.md](docs/TESTING.md) section 5.6; the `runtime:` config section does the same.
7. After changing the robot PC or USB controller, re-measure the transfer latency with `./build/camera_ts_probe` and set `camera.transfer_latency_us` (default `-1` estimates it from the payload, with a coefficient measured under VMware USB3 passthrough); check unplug recovery with `./scripts/camera_unplug_test.sh reconnect`. See [docs/TESTING.md](docs/TESTING.md) section 5.

## Limitations and open problems

- **Recorded field data is 47.49 Hz.** All 12 videos were captured on the Hikrobot `MV-CS016-10UC` at `47.49 Hz`. Mean `0.37 ms`, p99 `1.89 ms`, a `4.78 ms` worst frame and constant memory all fit the `6.06 ms` `165 Hz` budget, but live `165 Hz` footage from the robot turret is still pending.
- **Vision & state-estimation core only.** This repository focuses on detection, `TinyOnnxMlp` classification, IPPE pose estimation, 13-state EKF prediction, and live HUD telemetry. Gimbal serial protocols, MCU timestamp SLERP, and aerodynamic bullet-drop solvers are outside its current scope.
- **Camera transfer-latency coefficient comes from a VM USB3 passthrough.** `3.5 ns/B` (~`5.4 ms` per full frame) may be lower on a native USB3 host (~`4.1 ms`); the payload-independent fixed part cannot be measured without a clock latch and is not included. `plate_test` still has no `SIGINT` handler, so Ctrl-C kills it outright (`plate_headless` exits cleanly).
- **Single class & plate configuration validated on video.** All offline recordings test Blue `#4` small armor plates (with `armors_num: 1` tuned in `config/blue_plate4.yaml`); switching to full-robot 4-plate spinning (`armors_num: 4`, `obs_freeze_scale: 1.0`), large Hero plates, or Red enemies (`enemy_color: "red"`) requires toggling the config keys noted in `config/blue_plate4.yaml`.

## Documentation

- [`docs/REPRODUCE.md`](docs/REPRODUCE.md) — step-by-step environment setup, measured calibration parameters, dataset recovery, HUD regeneration, and `165 Hz` migration details.
- [`docs/TESTING.md`](docs/TESTING.md) (Chinese) — one-line test commands, static image gates, 13-case synthetic `--benchmark` expectations, `ldd` / `VmHWM` memory audit commands, the complete 12-video reference table, and live-camera procedures for unplug recovery, exposure stamps and transfer latency.
- [`scripts/download_dataset.sh`](scripts/download_dataset.sh) & [`scripts/run_video_regression.sh`](scripts/run_video_regression.sh) — automated Release `v1.0.0` asset fetcher (with SHA-256 checks) and sequential 12-clip regression harness.
- [`scripts/regression_report.py`](scripts/regression_report.py) — per-video summaries from per-frame CSVs (incl. p50/p95/p99 and classifier calls per frame), frame-by-frame comparison of two runs, and the regression gate against [`scripts/regression_golden.csv`](scripts/regression_golden.csv).

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Kisketch.
