// Minimal Hikrobot MVS camera wrapper (single camera, configurable FPS & exposure).
#pragma once

#include <opencv2/core.hpp>

#include <memory>

#include "autoaim/config.hpp"

namespace autoaim {

class MvsCamera {
public:
    explicit MvsCamera(const CameraConfig& cfg);
    ~MvsCamera();
    MvsCamera(const MvsCamera&) = delete;
    MvsCamera& operator=(const MvsCamera&) = delete;

    bool grab(cv::Mat& bgr, double& exposure_stamp);
    double actualFps() const { return actual_fps_; }
    double exposureUs() const { return exposure_us_actual_; }
    double gainDb() const { return gain_db_actual_; }
    double setExposureUs(double exposure_us);
    double setGainDb(double gain_db);
    static double steadyNow();

private:
    double exposure_us_actual_ = 2500.0;
    double gain_db_actual_ = 0.0;
    double actual_fps_ = 47.5;
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace autoaim
