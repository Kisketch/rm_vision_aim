// Stand-in for builds without the Hikrobot MVS SDK: video / image / benchmark modes keep
// working, opening the live camera fails with a clear message.
#include <chrono>
#include <stdexcept>

#include "autoaim/mvs_camera.hpp"

namespace autoaim {

class MvsCamera::Impl {};

double MvsCamera::steadyNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

MvsCamera::MvsCamera(const CameraConfig&) {
    throw std::runtime_error(
        "built without the Hikrobot MVS SDK: reconfigure with -DMVS_ROOT=<sdk> to use a live camera");
}

MvsCamera::~MvsCamera() = default;

bool MvsCamera::grab(cv::Mat&, double&) { return false; }
double MvsCamera::setExposureUs(double) { return exposure_us_actual_; }
double MvsCamera::setGainDb(double) { return gain_db_actual_; }

}  // namespace autoaim
