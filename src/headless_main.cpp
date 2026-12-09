// Ultra-lean headless auto-aim runtime for real-robot deployment (zero GUI/videoio/dnn deps).
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include "autoaim/config.hpp"
#include "autoaim/detector.hpp"
#include "autoaim/mvs_camera.hpp"
#include "autoaim/pose.hpp"
#include "autoaim/tracker.hpp"

namespace {

std::atomic<bool> g_stop{false};
void onSigInt(int) { g_stop = true; }

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void printMemStatus() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmRSS:", 0) == 0 || line.rfind("VmHWM:", 0) == 0) {
            std::cout << "  " << line << "\n";
        }
    }
}

void updateBloomScale(const autoaim::CameraModel& camera, const autoaim::PoseSolver& pose,
                      const std::vector<autoaim::ArmorObservation>& solved, double& scale) {
    for (const auto& ao : solved) {
        if (ao.det.single_light || ao.det.digit_only) continue;
        const double min_h =
            std::max(4.0, static_cast<double>(std::min(ao.det.left.length, ao.det.right.length)));
        const double max_h =
            std::max(4.0, static_cast<double>(std::max(ao.det.left.length, ao.det.right.length)));
        const double los = std::atan2(ao.position[1], ao.position[0]);
        if ((min_h / max_h) > 0.85 &&
            std::abs(autoaim::wrapAngle(ao.yaw - los)) < 35.0 * autoaim::kPi / 180.0) {
            const auto g = pose.geometryFor(ao.det.type);
            const double ideal_d =
                camera.fy() * g.light_height * std::cos(pose.armorPitchRad()) / max_h;
            if (ideal_d > 0.1) {
                scale = 0.80 * scale + 0.20 * std::clamp(ao.distance / ideal_d, 0.75, 1.35);
            }
            break;
        }
    }
}

int runSelfTest(const autoaim::Config& cfg, autoaim::Detector& detector,
                const autoaim::CameraModel& camera, const autoaim::PoseSolver& pose,
                autoaim::RobotTracker& tracker, double predict_sec) {
    cv::Mat empty_frame(1080, 1440, CV_8UC3, cv::Scalar(15, 15, 20));
    cv::Mat plate_frame = empty_frame.clone();
    // Synthetic blue #4 small armor plate (~1.0 m at 6mm 1440x1080).
    cv::rectangle(plate_frame, cv::Rect(600, 420, 240, 224), cv::Scalar(18, 18, 22), cv::FILLED);
    cv::rectangle(plate_frame, cv::Rect(604, 488, 12, 96), cv::Scalar(255, 70, 10), cv::FILLED);
    cv::rectangle(plate_frame, cv::Rect(824, 488, 12, 96), cv::Scalar(255, 70, 10), cv::FILLED);
    cv::line(plate_frame, {744, 456}, {664, 568}, cv::Scalar(245, 245, 245), 22, cv::LINE_AA);
    cv::line(plate_frame, {656, 568}, {784, 568}, cv::Scalar(245, 245, 245), 22, cv::LINE_AA);
    cv::line(plate_frame, {744, 456}, {744, 616}, cv::Scalar(245, 245, 245), 24, cv::LINE_AA);

    constexpr int kIters = 200;
    double empty_ms = 0.0;
    int empty_fp = 0;
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = Clock::now();
        auto d = detector.detect(empty_frame);
        empty_ms += elapsedMs(t0, Clock::now());
        if (!d.empty()) ++empty_fp;
    }

    double bloom = 1.0, active_ms = 0.0;
    int detected = 0;
    for (int i = 0; i < kIters; ++i) {
        const double stamp = i * (1.0 / 47.5);
        const cv::Rect roi =
            cfg.detector.roi_enable
                ? tracker.predictRoi(stamp, plate_frame.size(), detector.config(), pose)
                : cv::Rect();
        const auto pyaw = tracker.predictYawPrior(stamp);
        const auto t0 = Clock::now();
        auto d = detector.detect(plate_frame, roi, nullptr, pyaw, tracker.active(),
                                 tracker.label());
        auto solved = pose.solveAll(d, pyaw, bloom);
        updateBloomScale(camera, pose, solved, bloom);
        if (!solved.empty()) ++detected;
        tracker.update({i, stamp, std::move(solved)});
        active_ms += elapsedMs(t0, Clock::now());
        (void)predict_sec;
    }

    std::cout << std::fixed << std::setprecision(3)
              << "[HEADLESS SELF-TEST] 1440x1080 x " << kIters << " frames\n"
              << "  Empty full-scan avg: " << (empty_ms / kIters) << " ms (fp=" << empty_fp << ")\n"
              << "  Active detect+PnP+EKF avg: " << (active_ms / kIters)
              << " ms (detected=" << detected << "/" << kIters << ")\n";
    printMemStatus();
    return (empty_fp == 0 && detected > 0) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, onSigInt);
    std::signal(SIGTERM, onSigInt);

    std::string config_path = std::string(AUTOAIM_ROOT) + "/config/blue_plate4.yaml";
    double predict_ms = 150.0;
    int max_frames = 0;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--config" && i + 1 < argc) config_path = argv[++i];
        else if (k == "--predict-ms" && i + 1 < argc) predict_ms = std::atof(argv[++i]);
        else if (k == "--max-frames" && i + 1 < argc) max_frames = std::atoi(argv[++i]);
        else if (k == "--self-test") self_test = true;
    }

    autoaim::Config cfg = autoaim::Config::load(config_path);
    if (cfg.detector.model_path.empty())
        cfg.detector.model_path = std::string(AUTOAIM_ROOT) + "/model/mlp.onnx";
    if (cfg.detector.label_path.empty())
        cfg.detector.label_path = std::string(AUTOAIM_ROOT) + "/model/label.txt";

    autoaim::Detector detector(cfg.detector);
    autoaim::CameraModel camera(cfg.camera);
    autoaim::PoseSolver pose(camera, cfg.pose);
    autoaim::RobotTracker tracker(cfg.tracker, camera);
    const double predict_sec = predict_ms * 1e-3;

    if (self_test) return runSelfTest(cfg, detector, camera, pose, tracker, predict_sec);

    autoaim::MvsCamera cam(cfg.camera);
    cv::Mat frame;
    double stamp = 0.0, bloom = 1.0;
    int count = 0;
    while (!g_stop) {
        // false = timeout or reconnect in progress (logged by MvsCamera); keep polling g_stop.
        if (!cam.grab(frame, stamp)) continue;
        const cv::Rect roi =
            cfg.detector.roi_enable
                ? tracker.predictRoi(stamp, frame.size(), detector.config(), pose)
                : cv::Rect();
        const auto pyaw = tracker.predictYawPrior(stamp);
        const auto t0 = Clock::now();
        auto dets = detector.detect(frame, roi, nullptr, pyaw, tracker.active(), tracker.label());
        auto solved = pose.solveAll(dets, pyaw, bloom);
        updateBloomScale(camera, pose, solved, bloom);
        const bool has_armors = !solved.empty();
        tracker.update({count, stamp, std::move(solved)});
        const double algo_ms = elapsedMs(t0, Clock::now());

        if ((count % 48 == 0) || has_armors) {
            const double lead =
                std::clamp(autoaim::MvsCamera::steadyNow() - stamp, 0.0, 0.1) + predict_sec;
            std::cout << "[F" << count << "] state=" << autoaim::toString(tracker.state())
                      << std::fixed << std::setprecision(2) << " algo=" << algo_ms << "ms";
            if (tracker.active()) {
                const auto xp = tracker.predict(tracker.stamp() + lead);
                const cv::Vec3d pp = tracker.armorPosition(xp, tracker.bestArmorIndex(xp));
                std::cout << " pred=(" << pp[0] << "," << pp[1] << "," << pp[2] << ")";
            }
            std::cout << "\n";
        }
        ++count;
        if (max_frames > 0 && count >= max_frames) break;
    }
    return 0;
}
