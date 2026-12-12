<p align="center">
  <img src="docs/assets/logo.svg" width="160" alt="rm_vision_aim logo">
</p>

<h1 align="center">rm_vision_aim</h1>

<p align="center">
  <strong>See the plate through blur, pitch and occlusion; run it headless in under 30 MB.</strong><br>
  A C++17 vision auto-aim core: 3-landmark 4-tier detection → zero-DNN TinyOnnxMlp → IPPE 3D pose → 13-state EKF → 1920×1080 telemetry HUD.<br>
  OpenCV 4 only (no <code>opencv_dnn</code>, no <code>protobuf</code>, no ROS, no Eigen). Built for Hikrobot MVS at 47.5–165 Hz.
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
  <img src="docs/assets/dashboard_opt_preview.jpg" width="780" alt="1920x1080 real-time telemetry HUD on real video"><br>
  <sub>Real footage (<code>demo_20261206_160645_dashboard.avi</code>, frame 350, <code>1440×1080</code> source in a <code>1920×1080</code> HUD). Shows live <code>1L</code> landmark fusion, latency function <code>L(t)</code> (<code>0.70 ms</code> / <code>1377 FPS</code>), 3D PnP-vs-EKF depth fit (<code>R² = 0.930</code>), and <code>150 ms</code> ahead trajectory verification. Regenerate with <code>--video ... --record ... --dashboard</code>.</sub>
</p>

---

## At a glance

- **What it does.** Detects enemy armor plates in every frame via three landmarks (left bar, right bar, digit), solves each plate's 3-D pose against measured 6 mm intrinsics, tracks the whole robot with a 13-state adaptive EKF, and renders an optional `1920×1080` real-time diagnostic dashboard.
- **Why it holds under steep pitch, motion blur, and partial occlusion.** Classical two-bar detectors drop whenever one bar is occluded or squashed at 75° pitch. This detector degrades gracefully across four tiers (`2L → 2L+D → 1L/1L+D → 0L+D`), recovering **+35.8 to +67.6 pp** on hard oblique recordings while keeping **0 false positives** on all 1,379 frames of the lights-off negative clip.
- **Why it fits in ~28 MB at sub-millisecond latency.** Replacing `opencv_dnn` + `libprotobuf` with a native 220-line ONNX `Gemm+Relu` engine (`TinyOnnxMlp`), paired with even-row pigeonhole scanning and persistent member scratch buffers, cuts empty-frame full scan by **25×** (`2.28 → 0.09 ms`, `0.035 ms` headless self-test) and lowers `plate_headless` Peak RSS by **72.4%** (`101.9 → 27.5 MB`).
- **Why every number is reproducible.** Offline unit/synthetic benchmarks run straight from the cloned repository; all 12 real camera recordings (`540 MB`), 23 calibration images (`48 MB`), and the rendered `1920×1080` telemetry demo video (`250 MB`) ship in [Release `v1.0.0`](https://github.com/Kisketch/rm_vision_aim/releases/tag/v1.0.0) with SHA-256 verification.

- **What this release adds (13 recordings, vs. the start of this round).** **150 ms prediction direction error RMS `74.3 → 55.1 mrad` (−26%), p90 `129.9 → 91.5 mrad` (−30%)**: velocity decays while the target is lost, single-bar frames measure the bar that was seen, a single plate's rate of turn relaxes, and reciprocating (dodging) motion is extrapolated as a harmonic oscillator from its turning points; the median error halves on the three hand-swept clips. **Two-bar reprojection error `2.46 → 1.54 px`** (the model bar is calibrated to its measured 52 mm lit length). **Detection p99 latency `1.96 → 1.28 ms` (−35%), mean `0.41 → 0.30 ms`**, with every output unchanged on every frame (including a bit-exact rewrite of OpenCV's `INTER_AREA` shrink). Also: a measured record of every change in [docs/IMPROVEMENT_LOG.md](docs/IMPROVEMENT_LOG.md), one-command evaluation of all recordings with [`scripts/eval_suite.py`](scripts/eval_suite.py), an angular-error regression gate, required camera intrinsics with code defaults equal to the shipped config, and CI. **Multi-frame vote on the tracked number**: misreads no longer break the track, and tracked frames with a wrong number go `16 → 0`.
- **Previous release.** Hard-frame fallback search is now evaluated speculatively in parallel and committed in its original order, and the ROI-miss rescan no longer repeats rejected work: across all 12 recordings p99 latency drops **`3.73 → 1.89 ms`** and the worst frame **`10.74 → 4.78 ms`** (inside the `6.06 ms` `165 Hz` budget), with detections unchanged on every frame. The camera now **reconnects automatically after an unplug**, and exposure stamps come from the **device clock**, adding back the ~`5.4 ms` readout + USB transfer the old stamps missed. `plate_test` and `plate_headless` share one `Pipeline`; `ctest` runs unit tests and the video regression gate.

![Optimization impact: latency and peak RSS memory](docs/charts/latency_memory.svg)

![Previous release vs v1.0.0: latency percentiles over all frames and p99 per recording (this release: see Measured data)](docs/charts/tail_latency.svg)

The system is organized around three constraints that matter on a real turret host: **geometry** — treating left bar, right bar, and sticker `"4"` as coupled planar landmarks rather than requiring both bars to be pristine; **footprint** — shedding heavy DNN/GUI runtime links and heap allocations so 165 Hz leaves over `5 ms` of per-frame margin in `< 30 MB` RSS; and **evidence** — freezing calibration, synthetic corner cases, and all 13 recordings into repeatable scripts. Full tables sit beside their charts in [Measured data](#measured-data).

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
- [Measured data](#measured-data) — calibration, memory/latency tables, this release's accuracy and latency, 13 real videos, and 13-case synthetic benchmark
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

### 150 ms lead prediction: coasting, single bars and reciprocating motion

After attributing the 150 ms prediction error ([docs/IMPROVEMENT_LOG.md](docs/IMPROVEMENT_LOG.md), stage 1), four changes, each switchable in the config:
- **Velocity decay while coasting (`tracker.coast_tau: 0.1`).** While the target was briefly lost (up to 0.4 s) the tracker kept extrapolating at the last velocity, once pushing the lead point 1.5 m off. Unmatched frames now relax the centre velocity with a 0.1 s time constant; a whole robot's spin rate is kept.
- **Single-bar frames measure the bar that was seen (`tracker.single_bar_measurement: 1`).** With one bar visible the other half is completed from a width hypothesis; the digit reads equally well over a range of widths, so the completion flips between two widths frame to frame and the inferred centre swings, which the tracker took for motion. Detections now record which bar is real and the tracker measures that bar (yaw enters the Jacobian): angular RMS `22.3 → 8.9 mrad` on 050359, `13.0 → 6.4 mrad` on 125250.
- **A single plate's rate of turn relaxes (`tracker.yaw_rate_tau: 0.5`, `armors_num: 1` only).** A plate turned by hand or a chassis stops turning; the estimated rate used to persist and yaw overshot by ~12°.
- **Harmonic lead for reciprocating motion (`tracker.reciprocation_enable: 1`).** Robots strafe back and forth to dodge, and a straight-line lead overshoots every reversal. When an axis's last three reversals show a steady half-period and swing (≥ 3 cm), that axis is extrapolated as a harmonic oscillator about the midpoint of the last two turning points; otherwise the old prediction stands. Only the output prediction changes, never the filter state. Median error on the three hand-swept clips `84 / 84 / 68 → 43 / 39 / 35 mrad`; clips without reciprocation barely trigger it.
- **Multi-frame vote on the tracked number (`tracker.label_vote: 1`).** A "4" squashed by extreme pitch or yaw reads as outpost / 2 / 3 on ~0.5% of detections. Such a frame used to be a dropout for the tracker, and a track that restarted on a misread kept the wrong number. Now a same-colour plate near the prediction (0.18 m and Mahalanobis² ≤ 9) updates the track whatever it reads; every read votes with the classifier's log-odds (1 frame at confidence 0.999, 0 at 0.5); votes halve every 2 s and are capped at 0.6 s; another number must lead by 0.04 s to take over; and a track restarted within 1 s where the last one was lost inherits its votes. Across the 13 recordings, tracked frames with a wrong number `16 → 0`, track breaks `36 → 31`.

**Effective bar length (`pose.small_light_height: 0.052`).** Projecting fitted plates back onto their detections, the plate width matched exactly but the detected bars were 3–5% shorter than the 55 mm model (the corner refiner's edge lands inside the glow). Calibrating to the lowest reprojection error gives 52 mm: two-bar reprojection median `2.46 → 1.54 px`, yaw noise −8%, distance noise −3%.

### Camera: unplug recovery and device-clock exposure stamps

Both `MvsCamera` ([src/mvs_camera.cpp](src/mvs_camera.cpp)) improvements were measured on the Hikrobot `MV-CS016-10UC` (details in [PR #1](https://github.com/Kisketch/rm_vision_aim/pull/1)):
- **Automatic reconnect.** An SDK disconnect event, `MV_CC_IsDeviceConnected`, repeated grab errors or `2 s` without a frame marks the camera lost; the handle is closed and the device re-enumerated with `0.25 → 0.5 → 1 → 2 s` back-off, accepting only the same serial number, and every setting (exposure, gain, frame rate, white balance, values changed at run time) is re-applied. Measured: unplug detected within `0.2 s`, full frame rate back about `1 s` after re-plugging, `SIGINT` honoured within `130 ms` while reconnecting. `grab()` returning false now only means "no frame right now"; the main loops no longer exit on a dropout.
- **Device-clock stamps.** The old stamp was the host arrival time, which missed the readout + USB transfer after the exposure (~`5.4 ms` per full frame) and picked up host scheduling jitter (up to `37 ms` late on a loaded host). The exposure midpoint now comes from the device clock (`10 ns` ticks, `+50…70 ppm` drift tracked, see [device_clock.hpp](include/autoaim/device_clock.hpp)) and is independent of host load. The transfer latency is estimated from the payload by default and can be overridden with `camera.transfer_latency_us`; `AUTOAIM_CAMERA_TS_STATS=<seconds>` prints the old-vs-new stamp distribution and clock drift.
- **165 fps by default.** `camera.frame_rate` now defaults to `165` (was `47.5`). On the same 165 fps footage against an emulated 47.5 fps camera, with an aim command every 1 ms whose lead includes the age of the newest frame: direction error RMS `24.9 → 22.3 mrad` (−10%), small-plate hits `92.2 → 93.1%`; about 70% of the gain is the fresher frame, 30% the better estimate. The confirmation and grace periods that counted frames now count seconds (`tracking_thres_time: 0.042`, `lost_grace_time: 0.095`), identical frame for frame on the 47.5 fps recordings. In the VM: `6.07 ms` frame interval, no late frames, `1.29 ms` worst processing time. Raw recordings are now a Motion-JPEG AVI written by our own writer (`imencode` takes ~`2.5 ms` a frame; `cv::VideoWriter` cannot keep up with 165 fps) plus `rec_*.stamps.csv` with each frame's exposure time; replays follow those stamps, and `--emulate-fps 47.5` replays the same 165 fps footage as a slower camera for comparison. See [docs/TESTING.md](docs/TESTING.md) 5.7.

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
| Small armor plate (Blue `#4`) | `13.5 × 5.5 cm` light-bar center (`14.0 cm` outer span) | `small_light_width: 0.135`, `small_light_height: 0.052` (effective lit length as the corner refiner measures it, see above) |
| Sticker `"4"` outer dimensions | `7.7 cm (W) × 10.0 cm (H)` | Encoded via `digit_bar_height_ratio: 0.55`, `digit_armor_width_ratio: 1.753` |

### Optimization impact: latency, memory and 165 Hz scaling (v1.0.0 and previous release)

Single-thread Release (`-O3 -march=native` on Ubuntu 22.04.5 LTS, Intel Core Ultra 9 275HX, measured with `/usr/bin/time -v` and built-in millisecond timers):

| Workload | Before (`opencv_dnn`) | `plate_test` (After) | `plate_headless` (After) | Delta |
|---|---:|---:|---:|---|
| Empty full scan (`042352.avi`, 1,379f) | `2.28 ms` avg (`3.00s` total) | `0.09–0.10 ms` avg (`0.29s` total) | `0.032–0.038 ms` (`--self-test`) | **25× faster** (`0 FP`) |
| Active video (`160645.avi`, 1,190f) | `0.91 ms` avg (`0.89s` total) | `0.48 ms` avg (`0.42s` total, max `4.82 ms`) | — | **1.9× faster** |
| Mid-range Full / ROI (`--benchmark`) | `1.55 ms` Full | `0.21–0.27 ms` Full / `0.15–0.18 ms` ROI | `0.178 ms` full pipeline (`200/200`) | **5.7×–7.4× faster** |
| Peak RSS (`VmHWM`) | `97.6–101.9 MB` | `86.5–90.5 MB` | **`27.5–27.8 MB`** (`28,136–28,484 KB`) | **−72.4% RAM** |
| Memory growth at `165 Hz` (`6.06 ms` budget) | — | — | **Constant (`+~3 KB` for `match_hist_`)** | `6.4×–60×` compute headroom |

**Previous release: fallback tail latency (detections unchanged frame for frame).** Average latency was already low; what threatens a `165 Hz` budget is the hard frames, where time ≈ `0.3 ms + ~50 µs × digit classifications` and the single-bar / digit-fusion fallbacks could spend up to 160 classifications on one frame. Three changes, all keeping the output bit-identical:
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

### This release: accuracy, fit and latency (13 recordings, start of round → now)

Measured on this machine (VMware VM, 12 vCPU, Intel Core Ultra 9 275HX, Release `-O3 -march=native`) with [`scripts/eval_suite.py`](scripts/eval_suite.py); accuracy over the 12 positive recordings (18,307 frames), latency as the per-frame median of three serial replays.

| Metric | Start | Now | Change |
|---|---:|---:|---:|
| Detection / tracking | `95.23% / 95.26%` | `95.24% / 95.33%` | unchanged |
| **150 ms direction error RMS / p50 / p90 (mrad)** | `74.3 / 15.8 / 129.9` | **`55.1 / 13.1 / 91.5`** | **`−26% / −17% / −30%`** |
| 150 ms position error RMS (cm) | `14.03` | `9.31` | `−34%` (partly because the bar-length calibration moved depths; not fully comparable across models) |
| Two-bar reprojection median (px) | `2.46` | **`1.54`** | `−38%` |
| Two-bar frame-to-frame noise: distance / yaw / lateral | `8.0 mm / 2.69° / 3.2 mm` | `7.8 mm / 2.47° / 3.1 mm` | `−3% / −8% / −2%` |
| Detection latency mean / p99 / p99.9 / worst (ms) | `0.41 / 1.96 / 3.17 / 4.86` | **`0.30 / 1.28 / 2.45 / 4.00`** | **`−27% / −35% / −23% / −18%`** |
| Frames > 2 ms | `159` | `36` | `−77%` |
| `plate_headless` peak RSS | — | `28.6 MB` | |

The direction error is what aiming needs: the angle between the predicted point and the point measured 150 ms later, as seen from the camera, free of depth noise. The latency work ([docs/IMPROVEMENT_LOG.md](docs/IMPROVEMENT_LOG.md), stage 4) changes no output on any frame: every output column of all 13 recordings is unchanged, also with the scalar fallbacks (SIMD disabled) and in a portable build without `-march=native` (whose floating-point columns differ by at most `1e-5 m`; detections, modes, numbers and track states are identical). The trade-off: synthetic all-empty frames (`--self-test`) take `0.024 → 0.052 ms`; frames with a plate `0.172 → 0.103 ms`.

### 13 real recordings (`1440×1080 @ 47.49 Hz`, `150 ms` prediction)

![12 real recordings: detection recovery and per-frame latency (previous release)](docs/charts/video_regression.svg)

The chart shows the previous release on 12 clips; the table below is this release. `rec_20261209_055806` is a rotation stress test recorded on 2026-12-09 (not in Release `v1.0.0`), never looked at while tuning, used only as a held-out check; its misses are almost all plates turned ~90° by hand or seen edge-on ([attribution](docs/IMPROVEMENT_LOG.md)). Latency columns are the per-frame median of three serial replays:

| Recording | Frames | Detected (`2L / 1L / 0L`) | Tracking | Range (m) | 150 ms angular RMS (start → now, mrad) | 150 ms error (cm) | Avg / p99 / worst (ms) |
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
| **`rec_20261206_042352.avi` (lights-off negative)** | 1379 | **`0.00% (0/0/0)`** | **`0.00%`** | N/A | **`0 FP`** | — | `0.08 / 0.09 / 0.99` |
| `rec_20261206_160645.avi` | 1190 | `99.08% (1034/145/0)` | `99.50%` | `0.49 ~ 0.91` | `76.5 → 71.0` | `7.10` | `0.31 / 1.10 / 1.79` |
| `rec_20261209_055806.avi` (held out) | 2701 | `88.26% (2117/266/1)` | `89.12%` | `0.27 ~ 1.02` | `84.3 → 79.2` | `6.84` | `0.39 / 1.37 / 3.25` |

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
├── include/autoaim/                     # Public headers (config, detector, pose, tracker, pipeline, mvs_camera, device_clock, dashboard, area_resize, simd, recording)
├── src/                                 # Core implementations + main.cpp (plate_test) + headless_main.cpp (plate_headless)
│                                        #   pipeline.cpp: the one-frame chain both binaries share (detect → PnP → rescue → EKF)
│                                        #   area_resize.cpp: bit-exact, ~2x faster OpenCV INTER_AREA shrink
│                                        #   recording.cpp: raw recording (Motion-JPEG AVI + per-frame stamps), replay frame-rate emulation
├── tests/                               # ctest: autoaim_tests (fallback and resize bit-exactness, prediction, tracking, ...), device_clock_tests
├── tools/camera/camera_ts_probe.cpp     # Live camera: timestamp latch point and transfer-latency measurement (needs SDK)
├── tools/video/frame_sheet.cpp          # Offline: tile chosen frames, labelled, to inspect misses and misreads
├── .github/workflows/ci.yml             # CI: build without the camera SDK, ctest, synthetic benchmark
├── config/
│   └── blue_plate4.yaml                 # Measured 6 mm intrinsics, Blue #4 geometry, single-plate EKF tuning
├── model/
│   ├── mlp.onnx                         # 420 KB digit classifier (784→120→84→8), parsed directly by TinyOnnxMlp
│   └── label.txt                        # 8 class labels
│
├── scripts/
│   ├── download_dataset.sh              # Fetches demo video, 12 raw clips & 23 calibration PNGs from Release v1.0.0
│   ├── eval_suite.py                    # One-command evaluation of all clips: detection/tracking, 150 ms direction error, pose noise, reprojection, latency
│   ├── run_video_regression.sh          # Batch regression runner across all rec_*.avi clips (optional per-frame CSV)
│   ├── regression_report.py             # Summaries, frame-by-frame run diffs, gate against the golden file
│   ├── pose_report.py                   # Pose precision and output stability (yaw noise, reprojection, switch steps)
│   ├── regression_golden.csv            # Frozen per-video detection / tracking / 150 ms position and direction error baseline (13 clips)
│   ├── check_video_regression.sh        # ctest entry for the video regression gate
│   └── camera_unplug_test.sh            # Live camera: unplug / reconnect and Ctrl-C-while-reconnecting checks
├── docs/
│   ├── REPRODUCE.md                     # End-to-end reproduction, calibration & 165 Hz migration guide
│   ├── TESTING.md                       # Acceptance gates, memory audit & full baseline table
│   ├── IMPROVEMENT_PLAN.md              # Plan of this improvement round
│   ├── IMPROVEMENT_LOG.md               # Measured record of every change, incl. approaches tried and reverted
│   ├── assets/                          # logo.svg, dashboard_opt_preview.jpg
│   ├── diagrams/                        # pipeline.svg
│   └── charts/                          # latency_memory.svg, video_regression.svg, tail_latency.svg
│
├── data/
│   ├── images/                          # Tracked offline baseline images (plate4_blue_on.jpg, plate4_off.jpg)
│   ├── calibration/                     # 23 chessboard snaps (populated by download_dataset.sh)
│   └── videos/                          # Real MVS recordings (the 12 in the Release via download_dataset.sh)
└── outputs/                             # Rendered 1920x1080 telemetry HUD demo video
```

## Build, run and 165 Hz deployment

Requirements: Ubuntu 22.04+, CMake ≥ 3.16, C++17, OpenCV 4 (`core`, `imgproc`, `calib3d` for `plate_headless`; add `imgcodecs`, `videoio`, `highgui` for `plate_test`), and (optionally) Hikrobot MVS SDK.

CMake options: `-DAUTOAIM_WITH_MVS=OFF` skips the live camera; `-DAUTOAIM_NATIVE_ARCH=OFF` drops `-march=native` (required when the binary runs on a different CPU than the build machine); `-DAUTOAIM_BUILD_TESTS=OFF` skips the tests; `-DAUTOAIM_DISABLE_SIMD=ON` uses the scalar fallbacks on x86 too (the path an ARM robot PC runs; to check it matches the SIMD build).

After a change, evaluate every recording with one command and compare with the result before it:

```bash
VIDEO_DIR=data/videos python3 scripts/eval_suite.py --bin build/plate_test --json outputs/before.json      # before
VIDEO_DIR=data/videos python3 scripts/eval_suite.py --bin build/plate_test --baseline outputs/before.json  # after
VIDEO_DIR=data/videos python3 scripts/eval_suite.py --bin build/plate_test --serial --repeat 3            # latency (idle machine)
```

```bash
# Release build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMVS_ROOT=/opt/MVS
cmake --build build -j"$(nproc)"

# Verify plate_headless pulls zero DNN/GUI shared libraries and stays ~28.6 MB RSS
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
5. The fallback search evaluates speculatively on the OpenCV thread pool by default (`detector.fallback_threads: 0`), spending ~1.7 extra classifications per frame (~40 us CPU) for a shorter tail; on a small robot PC, or to leave CPU for other processes, set `2`–`4`, or `1` for strictly sequential search with the least CPU. Detections are the same either way.
6. Real-time scheduling: once permitted, run `./build/plate_headless --rt --stats 10` (`SCHED_FIFO`; with every CPU saturated it cut the wake-up delay p99 from ~3 ms to ~0.1 ms; the OpenCV workers used by the fallback search are promoted to the same real-time priority, the camera SDK's threads keep normal priority). Add `--cpus 2,3` only for cores kept free with `isolcpus=`. Permissions, measurements and caveats are in [docs/TESTING.md](docs/TESTING.md) section 5.6; the `runtime:` config section does the same.
7. After changing the robot PC or USB controller, re-measure the transfer latency with `./build/camera_ts_probe` and set `camera.transfer_latency_us` (default `-1` estimates it from the payload, with a coefficient measured under VMware USB3 passthrough); check unplug recovery with `./scripts/camera_unplug_test.sh reconnect`. See [docs/TESTING.md](docs/TESTING.md) section 5.

## Limitations and open problems

- **165 fps is checked only in the VM with a hand-held plate.** The 13 baseline recordings are `47.49 Hz`; the two 165 fps comparison clips (22 s together) are a hand-held plate, no real robot. Before running 165 fps on the robot computer, confirm `plate_headless --stats 5` reports no late frames (USB bandwidth, CPU).
- **Reciprocation prediction is validated on hand-swept plates only.** A real robot's dodging may be less regular; irregular motion fails the gates and falls back to the old prediction (never worse), but the gain may be smaller than on the recordings.
- **~0.4% of detections misread the number.** A "4" squashed by extreme pitch or yaw reads as outpost / 2 / 3 (all real plates, not background). The tracker's number vote keeps the tracked number right on every recording, but with no track the number of a single detection can still be wrong; the real fix is retraining the classifier on squashed and rolled digits. The vote's settings were checked on recordings of one robot only; several same-colour robots in contact are untested.
- **Real-time promotion is not measured on this repository's test machine.** Promoting the workers to `SCHED_FIFO` is unit-tested with the unprivileged `SCHED_BATCH`; `SCHED_FIFO` itself needs a re-test on a permitted robot PC per [docs/TESTING.md](docs/TESTING.md) section 5.6.
- **Vision & state-estimation core only.** This repository focuses on detection, `TinyOnnxMlp` classification, IPPE pose estimation, 13-state EKF prediction, and live HUD telemetry. Gimbal serial protocols, MCU timestamp SLERP, and aerodynamic bullet-drop solvers are outside its current scope.
- **Camera transfer-latency coefficient comes from a VM USB3 passthrough.** `3.5 ns/B` (~`5.4 ms` per full frame) may be lower on a native USB3 host (~`4.1 ms`); the payload-independent fixed part cannot be measured without a clock latch and is not included. `plate_test` still has no `SIGINT` handler, so Ctrl-C kills it outright (`plate_headless` exits cleanly).
- **Single class & plate configuration validated on video.** All offline recordings test Blue `#4` small armor plates (with `armors_num: 1` tuned in `config/blue_plate4.yaml`); switching to full-robot 4-plate spinning (`armors_num: 4`, `obs_freeze_scale: 1.0`), large Hero plates, or Red enemies (`enemy_color: "red"`) requires toggling the config keys noted in `config/blue_plate4.yaml`.

## Documentation

- [`docs/REPRODUCE.md`](docs/REPRODUCE.md) — step-by-step environment setup, measured calibration parameters, dataset recovery, HUD regeneration, and `165 Hz` migration details.
- [`docs/TESTING.md`](docs/TESTING.md) (Chinese) — one-line test commands, static image gates, 13-case synthetic `--benchmark` expectations, `ldd` / `VmHWM` memory audit commands, the complete 12-video reference table, and live-camera procedures for unplug recovery, exposure stamps and transfer latency.
- [`scripts/download_dataset.sh`](scripts/download_dataset.sh) & [`scripts/run_video_regression.sh`](scripts/run_video_regression.sh) — automated Release `v1.0.0` asset fetcher (with SHA-256 checks) and sequential 12-clip regression harness.
- [`scripts/regression_report.py`](scripts/regression_report.py) — per-video summaries from per-frame CSVs (incl. p50/p95/p99 and classifier calls per frame), frame-by-frame comparison of two runs, and the regression gate against [`scripts/regression_golden.csv`](scripts/regression_golden.csv) (detection, tracking, 150 ms position and direction error).
- [`scripts/eval_suite.py`](scripts/eval_suite.py) — one-command evaluation of all recordings (accuracy, pose noise, reprojection, latency) with item-by-item comparison against an earlier result.
- [`docs/IMPROVEMENT_LOG.md`](docs/IMPROVEMENT_LOG.md) (Chinese) — attribution, measured numbers and trade-offs of every change in this round, including approaches tried and reverted.

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Kisketch.
