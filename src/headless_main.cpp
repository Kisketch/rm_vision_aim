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
#include <memory>
#include <string>

#include "autoaim/config.hpp"
#include "autoaim/detector.hpp"
#include "autoaim/mvs_camera.hpp"
#include "autoaim/pipeline.hpp"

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

int runSelfTest(autoaim::Pipeline& pipe) {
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
        auto d = pipe.detector().detect(empty_frame);
        empty_ms += elapsedMs(t0, Clock::now());
        if (!d.empty()) ++empty_fp;
    }

    double active_ms = 0.0;
    int detected = 0;
    for (int i = 0; i < kIters; ++i) {
        const double stamp = i * (1.0 / 47.5);
        autoaim::FrameObservations obs;
        active_ms += pipe.process(plate_frame, i, stamp, obs).total_ms();
        if (!obs.armors.empty()) ++detected;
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

    autoaim::Pipeline pipe(cfg);
    const autoaim::RobotTracker& tracker = pipe.tracker();
    const double predict_sec = predict_ms * 1e-3;

    if (self_test) return runSelfTest(pipe);

    std::unique_ptr<autoaim::MvsCamera> cam_ptr;
    try {
        cam_ptr = std::make_unique<autoaim::MvsCamera>(cfg.camera);
    } catch (const std::exception& e) {
        std::cerr << "[CAMERA] " << e.what() << "\n";
        return 1;
    }
    autoaim::MvsCamera& cam = *cam_ptr;
    cv::Mat frame;
    double stamp = 0.0;
    int count = 0;
    while (!g_stop) {
        // false = timeout or reconnect in progress (logged by MvsCamera); keep polling g_stop.
        if (!cam.grab(frame, stamp)) continue;
        autoaim::FrameObservations obs;
        const double algo_ms = pipe.process(frame, count, stamp, obs).total_ms();
        const bool has_armors = !obs.armors.empty();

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
