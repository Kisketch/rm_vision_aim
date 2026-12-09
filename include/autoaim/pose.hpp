// Fixed-camera model and armor PnP pose estimation (IPPE + 1D yaw refinement).
#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <optional>
#include <vector>

#include "autoaim/config.hpp"
#include "autoaim/types.hpp"

namespace autoaim {

class CameraModel {
public:
    explicit CameraModel(const CameraConfig& cfg);
    const cv::Matx33d& K() const { return K_; }
    const cv::Mat& dist() const { return dist_; }
    const cv::Matx33d& R_world_cam() const { return R_wc_; }
    cv::Vec3d cameraToWorld(const cv::Vec3d& p_cam) const { return R_wc_ * p_cam; }
    cv::Vec3d worldToCamera(const cv::Vec3d& p_world) const { return R_wc_.t() * p_world; }
    cv::Point2d project(const cv::Vec3d& world) const;
    bool inFront(const cv::Vec3d& world) const { return worldToCamera(world)[2] > 0.05; }
    double fx() const { return fx_; }
    double fy() const { return fy_; }

private:
    cv::Matx33d K_;
    cv::Mat dist_;
    double fx_ = 0, fy_ = 0, cx_ = 0, cy_ = 0;
    double dc_[5] = {0, 0, 0, 0, 0};
    bool fast_projection_ = false;
    cv::Matx33d R_wc_;
};

// World-from-armor rotation: yaw about z, then pitch about y, then roll about the plate normal (x).
cv::Matx33d armorRotation(double yaw, double pitch, double roll = 0.0);

class PoseSolver {
public:
    PoseSolver(const CameraModel& camera, const PoseConfig& cfg);
    bool solve(const ArmorDetection& det, ArmorObservation& out,
               std::optional<double> prior_yaw = std::nullopt,
               double bar_bloom_scale = 1.0) const;
    std::vector<ArmorObservation> solveAll(const std::vector<ArmorDetection>& dets,
                                           std::optional<double> prior_yaw = std::nullopt,
                                           double bar_bloom_scale = 1.0) const;
    const CameraModel& camera() const { return camera_; }
    ArmorGeometry geometryFor(ArmorType type) const;
    std::array<cv::Vec3d, 4> armorCornersFor(const cv::Vec3d& center, double yaw, double pitch,
                                             ArmorType type, double roll = 0.0) const;
    double armorPitchRad() const { return cfg_.armor_pitch_deg * kPi / 180.0; }

private:
    double reprojectionError(const ArmorDetection& det, const cv::Vec3d& center, double yaw, double pitch,
                             double roll) const;
    const CameraModel& camera_;
    PoseConfig cfg_;
};

}  // namespace autoaim
