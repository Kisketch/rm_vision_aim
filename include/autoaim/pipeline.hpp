// One-frame auto-aim pipeline shared by every entry point (GUI tool, video regression,
// headless robot runtime): ROI + yaw prior from the tracker -> detection -> PnP ->
// tracked-geometry rescue -> bar bloom calibration -> 13-state EKF update.
#pragma once

#include <opencv2/core.hpp>

#include "autoaim/config.hpp"
#include "autoaim/detector.hpp"
#include "autoaim/pose.hpp"
#include "autoaim/tracker.hpp"
#include "autoaim/types.hpp"

namespace autoaim {

struct FrameTiming {
    double det_ms = 0.0;
    double pnp_ms = 0.0;
    double ekf_ms = 0.0;
    double total_ms() const { return det_ms + pnp_ms + ekf_ms; }
};

class Pipeline {
public:
    explicit Pipeline(const Config& cfg);
    // pose_ and tracker_ keep references to camera_, so the pipeline never moves.
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // Runs the full chain on one frame and updates the tracker. `debug` is optional; when it
    // is null an internal scratch is used so the tracked-geometry rescue still sees the
    // classifier's rejected candidates (the rescue needs them in every build).
    FrameTiming process(const cv::Mat& frame, int frame_idx, double stamp,
                        FrameObservations& obs, DetectorDebug* debug = nullptr);

    // Forget the target and the bloom calibration.
    void reset();
    void setUseRoi(bool on) { use_roi_ = on; }
    bool useRoi() const { return use_roi_; }
    double barBloomScale() const { return bar_bloom_scale_; }

    Detector& detector() { return detector_; }
    const Detector& detector() const { return detector_; }
    const CameraModel& camera() const { return camera_; }
    const PoseSolver& pose() const { return pose_; }
    RobotTracker& tracker() { return tracker_; }
    const RobotTracker& tracker() const { return tracker_; }
    const Config& config() const { return cfg_; }

private:
    void rescueRejected(const DetectorDebug& dbg, std::optional<double> prior_yaw, double stamp,
                        std::vector<ArmorObservation>& solved) const;
    void updateBloomScale(const std::vector<ArmorObservation>& solved);

    Config cfg_;
    Detector detector_;
    CameraModel camera_;
    PoseSolver pose_;
    RobotTracker tracker_;
    DetectorDebug scratch_debug_;
    bool use_roi_ = true;
    double bar_bloom_scale_ = 1.0;
};

}  // namespace autoaim
