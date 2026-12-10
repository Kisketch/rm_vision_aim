// Ultra-lean headless auto-aim runtime for real-robot deployment (zero GUI/videoio/dnn deps).
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <sched.h>
#include <time.h>

#include "autoaim/config.hpp"
#include "autoaim/detector.hpp"
#include "autoaim/mvs_camera.hpp"
#include "autoaim/pipeline.hpp"
#include "autoaim/realtime.hpp"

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

// Millisecond latencies in fixed 0.01 ms bins up to 100 ms: constant memory for runs of any
// length, percentiles exact to the bin width (the maximum is kept exactly).
class LatencyHistogram {
public:
    void add(double ms) {
        const auto b = static_cast<std::size_t>(std::clamp(ms, 0.0, kMaxMs) * kBinsPerMs);
        ++bins_[std::min(b, bins_.size() - 1)];
        ++n_;
        max_ = std::max(max_, ms);
    }
    std::size_t count() const { return n_; }
    double max() const { return max_; }
    double percentile(double q) const {
        if (n_ == 0) return 0.0;
        const auto target = static_cast<std::size_t>(std::ceil(q * static_cast<double>(n_)));
        std::size_t acc = 0;
        for (std::size_t b = 0; b < bins_.size(); ++b) {
            acc += bins_[b];
            if (acc >= target) return std::min(max_, (b + 1) / kBinsPerMs);
        }
        return max_;
    }
    void clear() {
        std::fill(bins_.begin(), bins_.end(), 0u);
        n_ = 0;
        max_ = 0.0;
    }

private:
    static constexpr double kMaxMs = 100.0;
    static constexpr double kBinsPerMs = 100.0;
    std::vector<std::uint32_t> bins_ = std::vector<std::uint32_t>(static_cast<std::size_t>(kMaxMs * kBinsPerMs) + 1);
    std::size_t n_ = 0;
    double max_ = 0.0;
};

std::string latencyLine(const char* what, const LatencyHistogram& h) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%s ms p50 %.2f p99 %.2f p99.9 %.2f max %.2f", what, h.percentile(0.50),
                  h.percentile(0.99), h.percentile(0.999), h.max());
    return buf;
}

// Per-frame processing time and grab-to-grab interval of the camera loop.
struct FrameStats {
    LatencyHistogram algo, interval;
    std::size_t late = 0;  // grab-to-grab interval above 1.5 frame periods (a frame was missed)

    void print(const std::string& head) const {
        std::cerr << "[STATS] " << head << ", " << algo.count() << " frames | " << latencyLine("algo", algo) << " | "
                  << latencyLine("frame interval", interval) << " | late frames " << late << "\n";
    }
    void clear() {
        algo.clear();
        interval.clear();
        late = 0;
    }
};

// Synthetic blue #4 small armor plate (~1.0 m at 6mm 1440x1080) on a dark background.
cv::Mat syntheticPlateFrame() {
    cv::Mat f(1080, 1440, CV_8UC3, cv::Scalar(15, 15, 20));
    cv::rectangle(f, cv::Rect(600, 420, 240, 224), cv::Scalar(18, 18, 22), cv::FILLED);
    cv::rectangle(f, cv::Rect(604, 488, 12, 96), cv::Scalar(255, 70, 10), cv::FILLED);
    cv::rectangle(f, cv::Rect(824, 488, 12, 96), cv::Scalar(255, 70, 10), cv::FILLED);
    cv::line(f, {744, 456}, {664, 568}, cv::Scalar(245, 245, 245), 22, cv::LINE_AA);
    cv::line(f, {656, 568}, {784, 568}, cv::Scalar(245, 245, 245), 22, cv::LINE_AA);
    cv::line(f, {744, 456}, {744, 616}, cv::Scalar(245, 245, 245), 24, cv::LINE_AA);
    return f;
}

// Allocates the detector's scratch buffers and starts the OpenCV thread pool before the
// processing thread becomes real-time and memory is locked.
void warmUp(autoaim::Pipeline& pipe) {
    const cv::Mat plate = syntheticPlateFrame();
    const cv::Mat empty(plate.size(), plate.type(), cv::Scalar(15, 15, 20));
    for (int i = 0; i < 3; ++i) {
        (void)pipe.detector().detect(plate);
        (void)pipe.detector().detect(empty);
    }
    // Make the parallel backend start all its workers now (they are created lazily), so that
    // real-time mode can find and promote them before the camera SDK adds its own threads.
    for (int k = 0; k < 4; ++k) {
        cv::parallel_for_(cv::Range(0, 4 * cv::getNumThreads()), [](const cv::Range& r) {
            volatile double x = 0.0;
            for (int i = 0; i < 20000 * (r.end - r.start); ++i) x = x + i;
        });
    }
}

// Sleeps until `t` seconds on CLOCK_MONOTONIC (the clock behind steady_clock on Linux).
void sleepUntil(double t) {
    timespec ts{};
    ts.tv_sec = static_cast<time_t>(t);
    ts.tv_nsec = static_cast<long>((t - static_cast<double>(ts.tv_sec)) * 1e9);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
    }
}

double monotonicNow() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + ts.tv_nsec * 1e-9;
}

// pace_hz > 0 processes the active frames at that rate, idling between them like the camera
// loop does. A loop that never idles is the wrong test for SCHED_FIFO: it exhausts the kernel's
// real-time budget (sched_rt_runtime_us, 0.95 s per second) and is frozen for ~50 ms per second.
int runSelfTest(autoaim::Pipeline& pipe, int iters, double pace_hz) {
    const cv::Mat plate_frame = syntheticPlateFrame();
    const cv::Mat empty_frame(plate_frame.size(), plate_frame.type(), cv::Scalar(15, 15, 20));

    LatencyHistogram empty_h, active_h;
    double empty_ms = 0.0;
    int empty_fp = 0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = Clock::now();
        auto d = pipe.detector().detect(empty_frame);
        const double ms = elapsedMs(t0, Clock::now());
        empty_ms += ms;
        empty_h.add(ms);
        if (!d.empty()) ++empty_fp;
    }

    double active_ms = 0.0;
    int detected = 0;
    LatencyHistogram wake_h;
    int overruns = 0;
    const double period = pace_hz > 0.0 ? 1.0 / pace_hz : 0.0;
    double next_tick = monotonicNow() + period;
    for (int i = 0; i < iters; ++i) {
        if (pace_hz > 0.0) {
            sleepUntil(next_tick);
            wake_h.add((monotonicNow() - next_tick) * 1e3);  // scheduling (wake-up) delay
        }
        const double stamp = i * (1.0 / 47.5);
        autoaim::FrameObservations obs;
        const double ms = pipe.process(plate_frame, i, stamp, obs).total_ms();
        active_ms += ms;
        active_h.add(ms);
        if (!obs.armors.empty()) ++detected;
        if (pace_hz > 0.0) {
            next_tick += period;
            const double now = monotonicNow();
            if (now > next_tick) {  // missed a tick: resynchronise
                ++overruns;
                next_tick = now + period;
            }
        }
    }

    std::cout << std::fixed << std::setprecision(3)
              << "[HEADLESS SELF-TEST] 1440x1080 x " << iters << " frames\n"
              << "  Empty full-scan avg: " << (empty_ms / iters) << " ms (fp=" << empty_fp << ")\n"
              << "  Active detect+PnP+EKF avg: " << (active_ms / iters)
              << " ms (detected=" << detected << "/" << iters << ")\n"
              << "  " << latencyLine("Empty", empty_h) << "\n"
              << "  " << latencyLine("Active", active_h) << "\n";
    if (pace_hz > 0.0) {
        std::cout << "  " << latencyLine("Wake-up delay", wake_h) << " (paced at " << pace_hz
                  << " Hz, overruns " << overruns << ")\n";
    }
    printMemStatus();
    return (empty_fp == 0 && detected > 0) ? 0 : 1;
}

void printUsage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --config <yaml>       configuration (default config/blue_plate4.yaml)\n"
              << "  --self-test           synthetic benchmark, no camera (exit code 0 = pass)\n"
              << "  --iters N             self-test frames per phase (default 200)\n"
              << "  --pace HZ             self-test: process frames at HZ, idling in between like the camera\n"
              << "  --predict-ms MS       prediction lead printed per frame (default 150)\n"
              << "  --max-frames N        stop after N camera frames\n"
              << "  --stats S             print latency / frame-interval statistics every S seconds\n"
              << "  --rt                  SCHED_FIFO for the processing thread (runtime.realtime)\n"
              << "  --rt-priority N       its priority, 1-99 (runtime.rt_priority, default 50)\n"
              << "  --cpus LIST           pin to CPUs, e.g. 2,3 or 2-3 (runtime.cpu_affinity)\n"
              << "  --lock-memory         mlockall after warm-up (runtime.lock_memory)\n"
              << "  --quiet               no per-frame lines (terminal output can block a real-time loop)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, onSigInt);
    std::signal(SIGTERM, onSigInt);

    std::string config_path = std::string(AUTOAIM_ROOT) + "/config/blue_plate4.yaml";
    double predict_ms = 150.0;
    double stats_interval_s = 0.0;
    int max_frames = 0;
    int iters = 200;
    double pace_hz = 0.0;
    bool self_test = false;
    bool rt_flag = false, lock_flag = false, quiet = false;
    int rt_priority_arg = 0;
    std::string cpus_arg;

    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--config" && i + 1 < argc) config_path = argv[++i];
        else if (k == "--predict-ms" && i + 1 < argc) predict_ms = std::atof(argv[++i]);
        else if (k == "--max-frames" && i + 1 < argc) max_frames = std::atoi(argv[++i]);
        else if (k == "--iters" && i + 1 < argc) iters = std::max(1, std::atoi(argv[++i]));
        else if (k == "--stats" && i + 1 < argc) stats_interval_s = std::atof(argv[++i]);
        else if (k == "--pace" && i + 1 < argc) pace_hz = std::atof(argv[++i]);
        else if (k == "--self-test") self_test = true;
        else if (k == "--rt") rt_flag = true;
        else if (k == "--rt-priority" && i + 1 < argc) rt_priority_arg = std::atoi(argv[++i]);
        else if (k == "--cpus" && i + 1 < argc) cpus_arg = argv[++i];
        else if (k == "--lock-memory") lock_flag = true;
        else if (k == "--quiet") quiet = true;
        else if (k == "-h" || k == "--help") {
            printUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown or incomplete option: " << k << "\n";
            printUsage(argv[0]);
            return 2;
        }
    }

    autoaim::Config cfg = autoaim::Config::load(config_path);
    if (cfg.detector.model_path.empty())
        cfg.detector.model_path = std::string(AUTOAIM_ROOT) + "/model/mlp.onnx";
    if (cfg.detector.label_path.empty())
        cfg.detector.label_path = std::string(AUTOAIM_ROOT) + "/model/label.txt";

    autoaim::RuntimeConfig& rt = cfg.runtime;
    if (rt_flag) rt.realtime = true;
    if (lock_flag) rt.lock_memory = true;
    if (rt_priority_arg != 0) {
        if (rt_priority_arg < 1 || rt_priority_arg > 99) {
            std::cerr << "--rt-priority must be in [1, 99]\n";
            return 2;
        }
        rt.rt_priority = rt_priority_arg;
    }
    if (!cpus_arg.empty() && !autoaim::parseCpuList(cpus_arg, rt.cpu_affinity)) {
        std::cerr << "--cpus: cannot parse '" << cpus_arg << "' (examples: 2,3 or 2-3)\n";
        return 2;
    }
    const auto report = [](const autoaim::RealtimeStatus& s) {
        std::cerr << "[RT] " << (s.ok ? "" : "WARNING: ") << s.message << "\n";
    };

    // 1. CPU affinity first: every thread created from here on (OpenCV pool, camera SDK) inherits it.
    //    Size the OpenCV pool to the pinned CPUs so parallel work does not oversubscribe them.
    if (!rt.cpu_affinity.empty()) {
        const autoaim::RealtimeStatus pinned = autoaim::pinToCpus(rt.cpu_affinity);
        report(pinned);
        if (pinned.ok) {
            cv::setNumThreads(static_cast<int>(rt.cpu_affinity.size()));
            std::cerr << "[RT] OpenCV threads: " << cv::getNumThreads() << "\n";
        }
    }

    autoaim::Pipeline pipe(cfg);
    const autoaim::RobotTracker& tracker = pipe.tracker();
    const double predict_sec = predict_ms * 1e-3;
    warmUp(pipe);

    // The fallback search waits on the OpenCV (TBB) worker pool, started by the warm-up at normal
    // priority. In real-time mode the workers are promoted to the processing thread's priority
    // now, before the camera SDK starts its own threads (which stay at normal priority).
    if (rt.realtime) report(autoaim::setOtherThreadsPolicy(SCHED_FIFO, rt.rt_priority));

    // 2./3. Real-time priority and memory locking once the working set exists.
    const auto enterRealtime = [&]() {
        if (rt.realtime) report(autoaim::setRealtimePriority(rt.rt_priority));
        if (rt.lock_memory) report(autoaim::lockMemory());
    };

    if (self_test) {
        if (rt.realtime && pace_hz <= 0.0)
            std::cerr << "[RT] note: an unpaced self-test never idles, so SCHED_FIFO runs into the kernel's "
                         "real-time budget (~50 ms stall per second); add --pace 165 to measure it like the "
                         "camera loop\n";
        enterRealtime();
        return runSelfTest(pipe, iters, pace_hz);
    }

    std::unique_ptr<autoaim::MvsCamera> cam_ptr;
    try {
        cam_ptr = std::make_unique<autoaim::MvsCamera>(cfg.camera);
    } catch (const std::exception& e) {
        std::cerr << "[CAMERA] " << e.what() << "\n";
        return 1;
    }
    autoaim::MvsCamera& cam = *cam_ptr;
    enterRealtime();  // after the camera SDK started its own threads, which stay at normal priority

    const double period_ms = 1000.0 / std::max(1.0, cam.actualFps());
    FrameStats window, total;
    double window_start = autoaim::MvsCamera::steadyNow();
    double last_grab = -1.0;
    cv::Mat frame;
    double stamp = 0.0;
    int count = 0;
    while (!g_stop) {
        // false = timeout or reconnect in progress (logged by MvsCamera); keep polling g_stop.
        if (!cam.grab(frame, stamp)) {
            last_grab = -1.0;  // a camera gap is not a scheduling interval
            continue;
        }
        const double now = autoaim::MvsCamera::steadyNow();
        if (last_grab > 0.0) {
            const double interval_ms = (now - last_grab) * 1e3;
            const bool late = interval_ms > 1.5 * period_ms;
            for (FrameStats* s : {&window, &total}) {
                s->interval.add(interval_ms);
                s->late += late ? 1 : 0;
            }
        }
        last_grab = now;

        autoaim::FrameObservations obs;
        const double algo_ms = pipe.process(frame, count, stamp, obs).total_ms();
        window.algo.add(algo_ms);
        total.algo.add(algo_ms);
        const bool has_armors = !obs.armors.empty();

        if (!quiet && ((count % 48 == 0) || has_armors)) {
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
        if (stats_interval_s > 0.0 && now - window_start >= stats_interval_s) {
            char head[32];
            std::snprintf(head, sizeof head, "%.1f s", now - window_start);
            window.print(head);
            window.clear();
            window_start = now;
        }
        ++count;
        if (max_frames > 0 && count >= max_frames) break;
    }
    total.print("total");
    return 0;
}
