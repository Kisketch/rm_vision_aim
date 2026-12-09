// Minimal Hikrobot MVS camera wrapper (single camera, configurable FPS & exposure).
//
// The camera survives cable unplugs: when the device disappears (SDK disconnect event, stream
// errors, or no frame for ~2 s) the handle is closed and grab() keeps re-enumerating with
// back-off until the same device (matched by serial number) is back, then re-applies the
// exposure / gain / frame-rate / white-balance settings and resumes streaming.
//
// Frame stamps come from the device clock (latched at exposure start), mapped onto steady_clock
// by DeviceClockSync, minus the readout/transfer latency (camera.transfer_latency_us). Set
// AUTOAIM_CAMERA_TS_STATS=<seconds> to print, every interval, the distribution of
// (old host-arrival stamp - new stamp), host-side jitter and the device clock drift.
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

    // Returns true with a new BGR frame and the steady_clock time (seconds, same epoch as
    // steadyNow()) of the middle of its exposure, derived from the device timestamp. Returns
    // false when no frame is available right now: a short timeout, or the camera is lost and
    // being reconnected. It never fails permanently and returns within a few hundred ms, so
    // callers simply check their own stop condition and call grab() again.
    bool grab(cv::Mat& bgr, double& exposure_stamp);
    double actualFps() const { return actual_fps_; }
    double exposureUs() const { return exposure_us_actual_; }
    double gainDb() const { return gain_db_actual_; }
    // Both remember the requested value so that it is re-applied after a reconnect.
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
