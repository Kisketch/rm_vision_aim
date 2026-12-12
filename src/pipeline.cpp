#include "autoaim/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace autoaim {
namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

Pipeline::Pipeline(const Config& cfg)
    : cfg_(cfg),
      detector_(cfg.detector),
      camera_(cfg.camera),
      pose_(camera_, cfg.pose),
      tracker_(cfg.tracker, camera_),
      use_roi_(cfg.detector.roi_enable) {}

void Pipeline::reset() {
    tracker_.reset();
    bar_bloom_scale_ = 1.0;
}

FrameTiming Pipeline::process(const cv::Mat& frame, int frame_idx, double stamp,
                              FrameObservations& obs, DetectorDebug* debug) {
    DetectorDebug& dbg = debug ? *debug : scratch_debug_;
    const cv::Rect roi_hint =
        use_roi_ ? tracker_.predictRoi(stamp, frame.size(), detector_.config(), pose_) : cv::Rect();
    const auto prior_yaw = tracker_.predictYawPrior(stamp);

    const auto t0 = Clock::now();
    auto dets = detector_.detect(frame, roi_hint, &dbg, prior_yaw, tracker_.active(),
                                 tracker_.label());
    const auto t1 = Clock::now();
    auto solved = pose_.solveAll(dets, prior_yaw, bar_bloom_scale_);
    rescueRejected(dbg, prior_yaw, stamp, solved);
    updateBloomScale(solved);
    const auto t2 = Clock::now();

    obs = FrameObservations{frame_idx, stamp, std::move(solved)};
    tracker_.update(obs);
    const auto t3 = Clock::now();
    return {elapsedMs(t0, t1), elapsedMs(t1, t2), elapsedMs(t2, t3)};
}

// While a target is being tracked, a pair the classifier rejected (blur, glare) is accepted
// as the tracked plate when its PnP pose lands where the EKF predicts it.
void Pipeline::rescueRejected(const DetectorDebug& dbg, std::optional<double> prior_yaw,
                              double stamp, std::vector<ArmorObservation>& solved) const {
    if (!cfg_.tracker.tracking_geom_rescue || tracker_.state() != TrackState::TRACKING ||
        !solved.empty() || dbg.rejected.empty() || !prior_yaw.has_value()) {
        return;
    }
    const auto xp_now = tracker_.predict(stamp);
    const cv::Vec3d pred_pos = tracker_.armorPosition(xp_now, tracker_.bestArmorIndex(xp_now));
    for (const auto& r : dbg.rejected) {
        ArmorDetection cand = r.det;
        cand.number = tracker_.label();
        cand.type = tracker_.armor_type;
        // The number is the tracker's own, not a classification: 0.5 casts no label vote.
        cand.confidence = 0.50f;
        ArmorObservation cand_obs;
        if (pose_.solve(cand, cand_obs, prior_yaw, bar_bloom_scale_)) {
            const double dp = cv::norm(cand_obs.position - pred_pos);
            const double dy = std::abs(wrapAngle(cand_obs.yaw - *prior_yaw));
            if (dp < 0.18 && dy < 0.7) {
                solved.push_back(std::move(cand_obs));
                return;
            }
        }
    }
}

// Bar bloom calibration: on clean, head-on two-bar plates compare the PnP distance with the
// distance implied by the bar height; single-bar depth later uses the smoothed ratio.
void Pipeline::updateBloomScale(const std::vector<ArmorObservation>& solved) {
    for (const auto& ao : solved) {
        if (ao.det.single_light || ao.det.digit_only) continue;
        const double min_h =
            std::max(4.0, static_cast<double>(std::min(ao.det.left.length, ao.det.right.length)));
        const double max_h =
            std::max(4.0, static_cast<double>(std::max(ao.det.left.length, ao.det.right.length)));
        const double los = std::atan2(ao.position[1], ao.position[0]);
        if ((min_h / max_h) > 0.85 && std::abs(wrapAngle(ao.yaw - los)) < 35.0 * kPi / 180.0) {
            const auto g = pose_.geometryFor(ao.det.type);
            const double ideal_d =
                camera_.fy() * g.light_height * std::cos(pose_.armorPitchRad()) / max_h;
            if (ideal_d > 0.1) {
                const double ratio = std::clamp(ao.distance / ideal_d, 0.75, 1.35);
                bar_bloom_scale_ = 0.80 * bar_bloom_scale_ + 0.20 * ratio;
            }
            break;
        }
    }
}

}  // namespace autoaim
