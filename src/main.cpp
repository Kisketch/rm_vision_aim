// Pure recognition + 3D PnP + 13-state EKF prediction entry point (default: 47.5 Hz MVS camera).
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "autoaim/config.hpp"
#include "autoaim/dashboard.hpp"
#include "autoaim/detector.hpp"
#include "autoaim/mvs_camera.hpp"
#include "autoaim/pipeline.hpp"
#include "autoaim/pose.hpp"
#include "autoaim/tracker.hpp"

namespace {

using Clock = std::chrono::steady_clock;

double elapsedMs(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::string timestampTag() {
    const std::time_t now = std::time(nullptr);
    std::tm tm_now{};
    localtime_r(&now, &tm_now);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_now);
    return buf;
}

class AsyncVideoRecorder {
public:
    ~AsyncVideoRecorder() { stop(); }

    bool start(const std::string& path, cv::Size size, double fps) {
        stop();
        if (size.width <= 0 || size.height <= 0) return false;
        std::error_code ec;
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);

        const int fourccs[] = {cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                               cv::VideoWriter::fourcc('X', 'V', 'I', 'D'),
                               cv::VideoWriter::fourcc('m', 'p', '4', 'v')};
        const double use_fps = (fps > 1.0) ? fps : 47.5;
        for (int fc : fourccs) {
            if (writer_.open(path, fc, use_fps, size, true)) break;
        }
        if (!writer_.isOpened()) {
            std::cerr << "[REC] Failed to open VideoWriter: " << path << "\n";
            return false;
        }
        path_ = path;
        written_ = 0;
        dropped_ = 0;
        stopping_ = false;
        running_ = true;
        worker_ = std::thread(&AsyncVideoRecorder::run, this);
        std::cout << "[REC] Started -> " << path_ << " (" << size.width << "x" << size.height
                  << " @ " << std::fixed << std::setprecision(2) << use_fps << " Hz)\n";
        return true;
    }

    void push(const cv::Mat& raw_frame) {
        if (!running_ || raw_frame.empty()) return;
        cv::Mat copy = raw_frame.clone();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_ || stopping_) return;
            if (queue_.size() >= 16) {
                queue_.pop_front();
                ++dropped_;
            }
            queue_.push_back(std::move(copy));
        }
        cv_.notify_one();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!running_) return;
            stopping_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        writer_.release();
        running_ = false;
        std::cout << "[REC] Saved " << path_ << " (" << written_.load() << " frames, dropped=" << dropped_.load()
                  << ")\n";
    }

    bool active() const { return running_; }
    std::size_t writtenFrames() const { return written_; }

private:
    void run() {
        for (;;) {
            cv::Mat item;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stopping_ || !queue_.empty(); });
                if (queue_.empty() && stopping_) break;
                item = std::move(queue_.front());
                queue_.pop_front();
            }
            if (!item.empty()) {
                writer_.write(item);
                ++written_;
            }
        }
    }

    cv::VideoWriter writer_;
    std::string path_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<cv::Mat> queue_;
    std::thread worker_;
    // running_/written_/dropped_ are read by the capture thread while the writer thread
    // updates them; stopping_ is only touched under mu_.
    std::atomic<bool> running_{false};
    bool stopping_ = false;
    std::atomic<std::size_t> written_{0};
    std::atomic<std::size_t> dropped_{0};
};

struct PredRecord {
    double target_stamp;
    cv::Vec3d pos;
    cv::Point2d px;
};

struct PredErrorStats {
    std::deque<PredRecord> pending;
    std::deque<std::pair<double, double>> history;  // (err_m^2, err_px^2)
    double total_e2_m = 0.0;
    double total_e2_px = 0.0;
    std::size_t total_samples = 0;
    bool last_matched = false;
    cv::Vec3d last_pred_pos{0.0, 0.0, 0.0};
    cv::Point2d last_pred_px{0.0, 0.0};
    double last_err_cm = 0.0;
    double last_err_px = 0.0;
    static constexpr std::size_t kMaxHistory = 50;

    void beginFrame() { last_matched = false; }

    void record(double target_stamp, const cv::Vec3d& pos, const cv::Point2d& px) {
        if (!std::isfinite(pos[0]) || !std::isfinite(px.x)) return;
        pending.push_back({target_stamp, pos, px});
        while (pending.size() > 64) pending.pop_front();
    }

    void match(double obs_stamp, const cv::Vec3d& obs_pos, const cv::Point2d& obs_px) {
        while (!pending.empty() && pending.front().target_stamp < obs_stamp - 0.015) {
            pending.pop_front();
        }
        if (!pending.empty() && std::abs(pending.front().target_stamp - obs_stamp) <= 0.015) {
            const auto& r = pending.front();
            const double em = cv::norm(r.pos - obs_pos);
            const double ep = cv::norm(r.px - obs_px);
            if (std::isfinite(em) && std::isfinite(ep)) {
                history.emplace_back(em * em, ep * ep);
                if (history.size() > kMaxHistory) history.pop_front();
                total_e2_m += em * em;
                total_e2_px += ep * ep;
                ++total_samples;
                last_matched = true;
                last_pred_pos = r.pos;
                last_pred_px = r.px;
                last_err_cm = 100.0 * em;
                last_err_px = ep;
            }
            pending.pop_front();
        }
    }

    double rmseCm() const {
        if (history.empty()) return 0.0;
        double s = 0.0;
        for (const auto& h : history) s += h.first;
        return 100.0 * std::sqrt(s / history.size());
    }

    double rmsePx() const {
        if (history.empty()) return 0.0;
        double s = 0.0;
        for (const auto& h : history) s += h.second;
        return std::sqrt(s / history.size());
    }

    double totalRmseCm() const {
        return total_samples > 0 ? 100.0 * std::sqrt(total_e2_m / total_samples) : 0.0;
    }

    double totalRmsePx() const {
        return total_samples > 0 ? std::sqrt(total_e2_px / total_samples) : 0.0;
    }
};

struct DiagHud {
    double fps = 0.0;
    double det_ms = 0.0;
    double pnp_ms = 0.0;
    double ekf_ms = 0.0;
    double lat_ms = 0.0;
    double thr = 45.0;
    double lead_ms = 150.0;
    double exp_us = 2500.0;
    double gain_db = 0.0;
    autoaim::Color enemy_color = autoaim::Color::BLUE;
    bool fallback_mode = false;
    bool roi_enabled = true;
    bool recording = false;
    std::size_t rec_frames = 0;
    double pred_rmse_cm = 0.0;
    double pred_rmse_px = 0.0;
    std::size_t pred_samples = 0;
};

void drawOverlay(cv::Mat& vis, const autoaim::DetectorDebug& dbg,
                 const autoaim::FrameObservations& obs, const autoaim::RobotTracker& tracker,
                 const autoaim::CameraModel& camera, double total_lead_sec, const DiagHud& hud) {
    if (dbg.used_roi && dbg.roi.area() > 0) {
        cv::rectangle(vis, dbg.roi, cv::Scalar(255, 255, 0), 2);
    }

    for (const auto& l : dbg.lights)
        cv::line(vis, l.top, l.bottom, cv::Scalar(0, 255, 255), 2);

    for (const auto& r : dbg.rejected) {
        for (int i = 0; i < 4; ++i)
            cv::line(vis, r.corners[i], r.corners[(i + 1) % 4], cv::Scalar(0, 165, 255), 1);
        char rbuf[96];
        std::snprintf(rbuf, sizeof(rbuf), "rej:%s(%.2f) %s", r.number.c_str(), r.confidence,
                      r.reason.c_str());
        cv::putText(vis, rbuf, r.corners[1] + cv::Point2f(0, -6), cv::FONT_HERSHEY_SIMPLEX, 0.48,
                    cv::Scalar(0, 165, 255), 1);
    }

    for (const auto& ao : obs.armors) {
        const auto& d = ao.det;
        const cv::Scalar box_color =
            (d.single_light || d.digit_only) ? cv::Scalar(255, 255, 0) : cv::Scalar(0, 255, 0);
        for (int i = 0; i < 4; ++i) {
            cv::line(vis, d.corners[i], d.corners[(i + 1) % 4], box_color, 3);
            cv::circle(vis, d.corners[i], 4, cv::Scalar(255, 255, 0), -1);
        }
        cv::line(vis, d.corners[0], d.corners[2], box_color, 1);
        cv::line(vis, d.corners[1], d.corners[3], box_color, 1);
        const char* tag = d.digit_only ? " [0L]" : (d.single_light ? " [1L]" : "");
        char buf[128];
        std::snprintf(buf, sizeof(buf), "#%s (%s %.2f) d=%.2fm yaw=%.1f roll=%.1f%s", d.number.c_str(),
                      autoaim::toString(d.type), d.confidence, ao.distance,
                      ao.yaw * 180.0 / autoaim::kPi, ao.roll * 180.0 / autoaim::kPi, tag);
        cv::putText(vis, buf, d.corners[1] + cv::Point2f(0, -10), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                    box_color, 2);
    }

    // Bottom-left 112x112 inset showing the binary 28x28 number ROI seen by the MLP.
    cv::Mat num_src;
    if (!obs.armors.empty() && !obs.armors[0].det.number_img.empty()) {
        num_src = obs.armors[0].det.number_img;
    } else if (!dbg.rejected.empty() && !dbg.rejected[0].number_img.empty()) {
        num_src = dbg.rejected[0].number_img;
    }
    if (!num_src.empty() && vis.rows >= 132 && vis.cols >= 132) {
        cv::Mat big_num, big_bgr;
        cv::resize(num_src, big_num, cv::Size(112, 112), 0, 0, cv::INTER_NEAREST);
        cv::cvtColor(big_num, big_bgr, cv::COLOR_GRAY2BGR);
        const cv::Rect inset(12, vis.rows - 124, 112, 112);
        big_bgr.copyTo(vis(inset));
        cv::rectangle(vis, inset,
                      obs.armors.empty() ? cv::Scalar(0, 165, 255) : cv::Scalar(0, 255, 0), 2);
    }

    if (tracker.active()) {
        const auto x_now = tracker.x();
        const auto x_pred = tracker.predict(tracker.stamp() + total_lead_sec);
        const cv::Vec3d c_now(x_now[autoaim::RobotTracker::XC], x_now[autoaim::RobotTracker::YC],
                              x_now[autoaim::RobotTracker::ZC]);
        if (camera.inFront(c_now))
            cv::drawMarker(vis, camera.project(c_now), cv::Scalar(255, 255, 0), cv::MARKER_DIAMOND,
                           14, 2);

        for (int k = 0; k < tracker.armorsNum(); ++k) {
            const cv::Vec3d p = tracker.armorPosition(x_now, k);
            if (camera.inFront(p)) cv::circle(vis, camera.project(p), 5, cv::Scalar(255, 0, 255), 2);
        }
        const int best_k = tracker.bestArmorIndex(x_pred);
        const cv::Vec3d pf = tracker.armorPosition(x_now, tracker.bestArmorIndex(x_now));
        const cv::Vec3d pp = tracker.armorPosition(x_pred, best_k);
        if (camera.inFront(pf) && camera.inFront(pp)) {
            const cv::Point2d uf = camera.project(pf), up = camera.project(pp);
            cv::arrowedLine(vis, uf, up, cv::Scalar(0, 0, 255), 2, cv::LINE_AA, 0, 0.25);
            cv::drawMarker(vis, up, cv::Scalar(0, 0, 255), cv::MARKER_CROSS, 18, 2);
        }
    }

    const double algo_ms = hud.det_ms + hud.pnp_ms + hud.ekf_ms;
    char line1[220], line2[220];
    std::snprintf(line1, sizeof(line1),
                  "FPS: %.1f | Algo: %.2fms (D %.2f/P %.2f/E %.2f) | Lat: %.1fms | ROI: %s | Exp: %.0fus Gain: %.1fdB",
                  hud.fps, algo_ms, hud.det_ms, hud.pnp_ms, hud.ekf_ms, hud.lat_ms,
                  hud.roi_enabled ? (dbg.used_roi ? "HIT" : "SCAN") : "OFF", hud.exp_us, hud.gain_db);
    std::snprintf(line2, sizeof(line2),
                  "State: %s | Color: %s | L=%zu P=%d A=%zu | Thr: %.0f | Lead: %.0fms | PredErr(%zu): %.2fcm/%.1fpx%s",
                  autoaim::toString(tracker.state()),
                  hud.enemy_color == autoaim::Color::RED ? "R" : "B", dbg.lights.size(),
                  dbg.pairs_before_classify, obs.armors.size(), hud.thr, hud.lead_ms,
                  hud.pred_samples, hud.pred_rmse_cm, hud.pred_rmse_px,
                  hud.fallback_mode ? " [FB]" : "");
    cv::putText(vis, line1, {12, 26}, cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(0, 255, 255), 2);
    cv::putText(vis, line2, {12, 52}, cv::FONT_HERSHEY_SIMPLEX, 0.52, cv::Scalar(0, 255, 255), 2);

    if (hud.recording && vis.cols > 180) {
        cv::circle(vis, {vis.cols - 135, 24}, 8, cv::Scalar(0, 0, 255), -1);
        char rtxt[48];
        std::snprintf(rtxt, sizeof(rtxt), "REC %zuf", hud.rec_frames);
        cv::putText(vis, rtxt, {vis.cols - 120, 31}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                    cv::Scalar(0, 0, 255), 2);
    }
}

// One frame through the shared pipeline, plus the 150 ms prediction-error bookkeeping that
// only the evaluation tool needs.
autoaim::FrameTiming processFrame(autoaim::Pipeline& pipe, const cv::Mat& frame, int frame_idx,
                                  double stamp, PredErrorStats& err_stats,
                                  autoaim::DetectorDebug& dbg, autoaim::FrameObservations& obs) {
    err_stats.beginFrame();
    const autoaim::FrameTiming tm = pipe.process(frame, frame_idx, stamp, obs, &dbg);
    if (!obs.armors.empty()) {
        const autoaim::ArmorObservation* best_obs = &obs.armors[0];
        for (const auto& ao : obs.armors) {
            if (ao.image_center_dist < best_obs->image_center_dist) best_obs = &ao;
        }
        err_stats.match(stamp, best_obs->position, pipe.camera().project(best_obs->position));
    }
    return tm;
}

enum class Scenario { STATIONARY, CONST_VEL, SHARP_REVERSAL, SINE_WEAVE, SPIN_4PLATE };

struct EvalMetrics {
    double rmse_3d_cm = 0.0;
    double rmse_2d_px = 0.0;
    double retention_pct = 0.0;
};

EvalMetrics runTrackerScenario(Scenario sc, const autoaim::TrackerConfig& tcfg,
                               const autoaim::CameraModel& camera, const autoaim::PoseSolver& pose,
                               double predict_sec) {
    constexpr double kFps = 47.5;
    constexpr double kDt = 1.0 / kFps;
    const int kFrames = (sc == Scenario::CONST_VEL) ? 150 : 300;
    constexpr int kWarmup = 25;

    std::mt19937 rng(42);
    std::normal_distribution<double> px_noise(0.0, 1.0);
    std::normal_distribution<double> yaw_noise(0.0, 0.03);
    std::uniform_real_distribution<double> drop_dist(0.0, 1.0);

    autoaim::RobotTracker tracker(tcfg, camera);

    auto gtRobot = [&](double t, cv::Vec3d& c, double& yaw, double& r1, double& r2, double& dz) {
        r1 = 0.24;
        r2 = 0.28;
        dz = 0.04;
        switch (sc) {
            case Scenario::STATIONARY:
                c = {2.5 + 0.004 * std::sin(5.0 * t), 0.004 * std::cos(4.0 * t), 0.05};
                yaw = 0.15;
                break;
            case Scenario::CONST_VEL:
                c = {2.5, -2.5 + 1.5 * t, 0.05};
                yaw = 0.10;
                break;
            case Scenario::SHARP_REVERSAL: {
                const double phase = std::fmod(t, 4.0);
                const double y = (phase < 2.0) ? (-1.8 + 2.0 * phase) : (2.2 - 2.0 * (phase - 2.0));
                c = {2.5, y, 0.05};
                yaw = 0.10;
                break;
            }
            case Scenario::SINE_WEAVE:
                c = {2.5, 0.45 * std::sin(2.0 * autoaim::kPi * 1.2 * t), 0.05};
                yaw = 0.25 * std::sin(2.0 * autoaim::kPi * 0.8 * t);
                break;
            case Scenario::SPIN_4PLATE:
                c = {2.6, -0.8 + 0.8 * std::sin(0.8 * t), 0.05};
                yaw = 6.0 * t;
                break;
        }
    };

    auto makeArmorObs = [&](const cv::Vec3d& p_world, double a_yaw, double& out_px_err) {
        autoaim::ArmorObservation obs;
        obs.det.number = "4";
        obs.det.color = autoaim::Color::BLUE;
        obs.det.type = autoaim::ArmorType::SMALL;
        obs.det.confidence = 0.99f;
        obs.det.left.length = 48.f;
        obs.det.right.length = 48.f;
        // Inject realistic anisotropic pixel-projected depth + lateral noise.
        const double d = std::max(0.5, cv::norm(p_world));
        const double s_lat = d * 1.0 / camera.fx();
        const double s_dep = d * 1.0 / 48.0;
        const cv::Vec3d u = p_world / d;
        const cv::Vec3d lat1(-u[1], u[0], 0.0);
        const cv::Vec3d lat1n = cv::norm(lat1) > 1e-6 ? lat1 / cv::norm(lat1) : cv::Vec3d(0, 1, 0);
        const cv::Vec3d lat2 = u.cross(lat1n);
        obs.position = p_world + u * (s_dep * px_noise(rng)) +
                       lat1n * (s_lat * px_noise(rng)) + lat2 * (s_lat * px_noise(rng));
        obs.distance = cv::norm(obs.position);
        obs.yaw = autoaim::wrapAngle(a_yaw + yaw_noise(rng));
        out_px_err = 0.0;
        return obs;
    };

    double sum_e2_m = 0.0, sum_e2_px = 0.0;
    int eval_cnt = 0, track_cnt = 0;

    for (int f = 0; f < kFrames; ++f) {
        const double t = f * kDt;
        cv::Vec3d c;
        double yaw = 0.0, r1 = 0.0, r2 = 0.0, dz = 0.0;
        gtRobot(t, c, yaw, r1, r2, dz);

        autoaim::FrameObservations frame;
        frame.frame = f;
        frame.stamp = t;

        const bool dropped = (f > 5 && drop_dist(rng) < 0.03);
        if (!dropped) {
            if (sc == Scenario::SPIN_4PLATE) {
                for (int k = 0; k < 4; ++k) {
                    const double phi = yaw + 2.0 * autoaim::kPi * k / 4.0;
                    const double r = (k % 2) ? r2 : r1;
                    const double z = c[2] + ((k % 2) ? dz : 0.0);
                    const cv::Vec3d ap(c[0] - r * std::cos(phi), c[1] - r * std::sin(phi), z);
                    const double los = std::atan2(ap[1], ap[0]);
                    if (std::abs(autoaim::wrapAngle(phi - los)) < 65.0 * autoaim::kPi / 180.0) {
                        double dummy = 0;
                        frame.armors.push_back(makeArmorObs(ap, phi, dummy));
                    }
                }
            } else {
                const cv::Vec3d ap(c[0] - r1 * std::cos(yaw), c[1] - r1 * std::sin(yaw), c[2]);
                double dummy = 0;
                frame.armors.push_back(makeArmorObs(ap, yaw, dummy));
            }
        }
        (void)pose;

        tracker.update(frame);

        if (f >= kWarmup) {
            if (tracker.active()) {
                ++track_cnt;
                const double tp = t + predict_sec;
                const auto xp = tracker.predict(tp);
                const int bk = tracker.bestArmorIndex(xp);
                const cv::Vec3d pred_p = tracker.armorPosition(xp, bk);

                cv::Vec3d gc;
                double gyaw = 0.0, gr1 = 0.0, gr2 = 0.0, gdz = 0.0;
                gtRobot(tp, gc, gyaw, gr1, gr2, gdz);

                cv::Vec3d gt_p;
                if (sc == Scenario::SPIN_4PLATE) {
                    double best_d = 1e18;
                    for (int k = 0; k < 4; ++k) {
                        const double phi = gyaw + 2.0 * autoaim::kPi * k / 4.0;
                        const double r = (k % 2) ? gr2 : gr1;
                        const double z = gc[2] + ((k % 2) ? gdz : 0.0);
                        const cv::Vec3d ap(gc[0] - r * std::cos(phi), gc[1] - r * std::sin(phi), z);
                        const double los = std::atan2(ap[1], ap[0]);
                        if (std::abs(autoaim::wrapAngle(phi - los)) < 75.0 * autoaim::kPi / 180.0) {
                            const double dd = cv::norm(ap - pred_p);
                            if (dd < best_d) { best_d = dd; gt_p = ap; }
                        }
                    }
                } else {
                    gt_p = {gc[0] - gr1 * std::cos(gyaw), gc[1] - gr1 * std::sin(gyaw), gc[2]};
                }

                const double em = cv::norm(pred_p - gt_p);
                const double ep = cv::norm(camera.project(pred_p) - camera.project(gt_p));
                if (std::isfinite(em) && std::isfinite(ep)) {
                    sum_e2_m += em * em;
                    sum_e2_px += ep * ep;
                    ++eval_cnt;
                }
            }
        }
    }

    const int total_eval = kFrames - kWarmup;
    EvalMetrics m;
    m.retention_pct = 100.0 * track_cnt / std::max(1, total_eval);
    if (eval_cnt > 0) {
        m.rmse_3d_cm = 100.0 * std::sqrt(sum_e2_m / eval_cnt);
        m.rmse_2d_px = std::sqrt(sum_e2_px / eval_cnt);
    }
    return m;
}

int runBenchmark(const autoaim::Config& cfg, double predict_sec) {
    autoaim::Detector detector(cfg.detector);
    autoaim::CameraModel camera(cfg.camera);
    autoaim::PoseSolver pose(camera, cfg.pose);

    std::cout << "=== 1. Vision Detection Benchmark (1440x1080 CPU) ===\n";
    const std::string sample_path = std::string(AUTOAIM_ROOT) + "/data/images/plate4_blue_on.jpg";
    cv::Mat sample = cv::imread(sample_path);
    if (sample.empty()) {
        std::cerr << "Failed to load benchmark sample: " << sample_path << "\n";
        return 1;
    }
    cv::Mat canvas(1080, 1440, CV_8UC3, cv::Scalar(15, 15, 25));
    const int ox = (1440 - sample.cols) / 2;
    const int oy = (1080 - sample.rows) / 2;
    sample.copyTo(canvas(cv::Rect(ox, oy, sample.cols, sample.rows)));

    // Warm up DNN & OpenCV
    autoaim::DetectorDebug dbg;
    auto warm_dets = detector.detect(canvas, &dbg);
    if (warm_dets.empty()) {
        std::cerr << "Benchmark failed: no armor detected on canvas.\n";
        return 1;
    }
    const auto warm_obs = pose.solveAll(warm_dets);
    autoaim::RobotTracker roi_tracker(cfg.tracker, camera);
    for (int i = 0; i < 4; ++i) roi_tracker.update({i, i * (1.0 / 47.5), warm_obs});
    const cv::Rect roi_hint = roi_tracker.predictRoi(4 * (1.0 / 47.5), canvas.size(), cfg.detector, pose);

    constexpr int kIters = 50;
    double full_ms = 0.0, roi_ms = 0.0;
    float full_conf = 0.f, roi_conf = 0.f;
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = Clock::now();
        auto d = detector.detect(canvas, cv::Rect(), &dbg);
        const auto o = pose.solveAll(d);
        const auto t1 = Clock::now();
        full_ms += elapsedMs(t0, t1);
        if (!o.empty()) full_conf = o[0].det.confidence;
    }
    for (int i = 0; i < kIters; ++i) {
        const auto t0 = Clock::now();
        auto d = detector.detect(canvas, roi_hint, &dbg);
        const auto o = pose.solveAll(d, warm_obs.empty() ? std::nullopt : std::optional<double>(warm_obs[0].yaw));
        const auto t1 = Clock::now();
        roi_ms += elapsedMs(t0, t1);
        if (!o.empty()) roi_conf = o[0].det.confidence;
    }
    full_ms /= kIters;
    roi_ms /= kIters;
    std::cout << std::fixed << std::setprecision(2)
              << "  Close-range 1440x1080 Full: " << full_ms << " ms (conf=" << std::setprecision(6)
              << full_conf << ")\n"
              << std::setprecision(2) << "  Close-range ROI (" << roi_hint.width << "x"
              << roi_hint.height << "): " << roi_ms << " ms (speedup="
              << (full_ms / std::max(0.01, roi_ms)) << "x, conf=" << std::setprecision(6)
              << roi_conf << ")\n";

    // Normal combat distance (~1.3m, 0.25x scaled plate inside 1440x1080 frame)
    cv::Mat scaled_plate;
    cv::resize(sample, scaled_plate, cv::Size(), 0.25, 0.25, cv::INTER_AREA);
    cv::Mat mid_canvas(1080, 1440, CV_8UC3, cv::Scalar(15, 15, 25));
    const int mx = (1440 - scaled_plate.cols) / 2;
    const int my = (1080 - scaled_plate.rows) / 2;
    scaled_plate.copyTo(mid_canvas(cv::Rect(mx, my, scaled_plate.cols, scaled_plate.rows)));
    auto mid_dets = detector.detect(mid_canvas, &dbg);
    if (!mid_dets.empty()) {
        const auto mid_obs = pose.solveAll(mid_dets);
        autoaim::RobotTracker mid_tracker(cfg.tracker, camera);
        for (int i = 0; i < 4; ++i) mid_tracker.update({i, i * (1.0 / 47.5), mid_obs});
        const cv::Rect mid_roi =
            mid_tracker.predictRoi(4 * (1.0 / 47.5), mid_canvas.size(), cfg.detector, pose);
        double mid_full_ms = 0.0, mid_roi_ms = 0.0;
        float mid_full_conf = 0.f, mid_roi_conf = 0.f;
        for (int i = 0; i < kIters; ++i) {
            const auto t0 = Clock::now();
            auto d = detector.detect(mid_canvas, cv::Rect(), &dbg);
            const auto o = pose.solveAll(d);
            const auto t1 = Clock::now();
            mid_full_ms += elapsedMs(t0, t1);
            if (!o.empty()) mid_full_conf = o[0].det.confidence;
        }
        for (int i = 0; i < kIters; ++i) {
            const auto t0 = Clock::now();
            auto d = detector.detect(mid_canvas, mid_roi, &dbg);
            const auto o = pose.solveAll(
                d, mid_obs.empty() ? std::nullopt : std::optional<double>(mid_obs[0].yaw));
            const auto t1 = Clock::now();
            mid_roi_ms += elapsedMs(t0, t1);
            if (!o.empty()) mid_roi_conf = o[0].det.confidence;
        }
        mid_full_ms /= kIters;
        mid_roi_ms /= kIters;
        std::cout << std::setprecision(2) << "  Mid-range (~1.3m) Full:     " << mid_full_ms
                  << " ms (conf=" << std::setprecision(6) << mid_full_conf << ")\n"
                  << std::setprecision(2) << "  Mid-range ROI (" << mid_roi.width << "x"
                  << mid_roi.height << "):     " << mid_roi_ms << " ms (speedup="
                  << (mid_full_ms / std::max(0.01, mid_roi_ms))
                  << "x, conf=" << std::setprecision(6) << mid_roi_conf << ")\n\n";
    } else {
        std::cout << "  Mid-range (~1.3m): skipped (no armor detected)\n\n";
    }

    std::cout << "=== 2. EKF " << static_cast<int>(predict_sec * 1000.0)
              << "ms Prediction Benchmark (47.5 Hz, 1.0px noise, 3% drop) ===\n";
    autoaim::TrackerConfig old_cfg = cfg.tracker;
    old_cfg.armors_num = 4;
    old_cfg.tracking_thres = 3;
    old_cfg.lost_grace_frames = 0;
    old_cfg.q_xyz = 1.0;
    old_cfg.singer_tau = 0.3;
    old_cfg.ca_model = 0.0;
    old_cfg.nis_rise_alpha = old_cfg.nis_ema_alpha;
    old_cfg.nis_manoeuvre_thres = 0.0;
    old_cfg.manoeuvre_damp_gain = 0.0;
    old_cfg.q_z_ratio = 0.25;

    autoaim::TrackerConfig new_single = cfg.tracker;
    new_single.armors_num = 1;

    autoaim::TrackerConfig new_4plate = cfg.tracker;
    new_4plate.armors_num = 4;

    const struct {
        Scenario sc;
        const char* name;
        bool use_4plate;
    } cases[] = {
        {Scenario::STATIONARY, "Stationary jitter", false},
        {Scenario::CONST_VEL, "Const vel (1.5 m/s)", false},
        {Scenario::SHARP_REVERSAL, "Sharp reversal", false},
        {Scenario::SINE_WEAVE, "1.2 Hz Sine weave", false},
        {Scenario::SPIN_4PLATE, "4-plate Spin (6 rad/s)", true},
    };

    std::cout << std::left << std::setw(24) << "Scenario" << std::setw(22)
              << "Old (cm / px / %)" << std::setw(24) << "New (cm / px / %)"
              << "3D Error Reduction\n";
    std::cout << std::string(86, '-') << "\n";
    for (const auto& c : cases) {
        const auto m_old = runTrackerScenario(c.sc, old_cfg, camera, pose, predict_sec);
        const auto m_new =
            runTrackerScenario(c.sc, c.use_4plate ? new_4plate : new_single, camera, pose, predict_sec);
        const double red = m_old.rmse_3d_cm > 1e-6
                               ? 100.0 * (m_old.rmse_3d_cm - m_new.rmse_3d_cm) / m_old.rmse_3d_cm
                               : 0.0;
        char b_old[64], b_new[64];
        std::snprintf(b_old, sizeof(b_old), "%.2f / %.1f / %.0f%%", m_old.rmse_3d_cm,
                      m_old.rmse_2d_px, m_old.retention_pct);
        std::snprintf(b_new, sizeof(b_new), "%.2f / %.1f / %.0f%%", m_new.rmse_3d_cm,
                      m_new.rmse_2d_px, m_new.retention_pct);
        std::cout << std::left << std::setw(24) << c.name << std::setw(22) << b_old
                  << std::setw(24) << b_new << std::showpos << std::setprecision(1) << red
                  << std::noshowpos << "%\n";
    }

    std::cout << "\n=== 3. Oblique Angle & Low-Light Detection Regression ===\n";
    const auto runSyntheticCase = [&](const char* label, const cv::Mat& img) {
        autoaim::DetectorDebug sdbg;
        const auto t0 = Clock::now();
        auto sdets = detector.detect(img, &sdbg);
        const auto ssolved = pose.solveAll(sdets);
        const double ms = elapsedMs(t0, Clock::now());
        std::cout << std::left << std::setw(28) << label << "lights=" << sdbg.lights.size()
                  << " pairs=" << sdbg.pairs_before_classify << " armors=" << ssolved.size();
        if (!ssolved.empty()) {
            std::cout << " #" << ssolved[0].det.number << " conf=" << std::fixed
                      << std::setprecision(4) << ssolved[0].det.confidence;
        } else if (!sdbg.rejected.empty()) {
            std::cout << " rej=" << sdbg.rejected[0].number << "(" << std::fixed
                      << std::setprecision(4) << sdbg.rejected[0].confidence << ","
                      << sdbg.rejected[0].reason << ")";
        }
        std::cout << std::fixed << std::setprecision(2) << " algo=" << ms << "ms\n";
    };

    cv::Mat base_plate;
    cv::resize(sample, base_plate, cv::Size(240, 206), 0, 0, cv::INTER_AREA);
    auto placeWarped = [&](const std::array<cv::Point2f, 4>& dst_pts) {
        cv::Mat out(720, 960, CV_8UC3, cv::Scalar(15, 15, 20));
        const cv::Point2f src_pts[4] = {{0.f, 0.f},
                                        {static_cast<float>(base_plate.cols), 0.f},
                                        {static_cast<float>(base_plate.cols), static_cast<float>(base_plate.rows)},
                                        {0.f, static_cast<float>(base_plate.rows)}};
        cv::Mat H = cv::getPerspectiveTransform(src_pts, dst_pts.data());
        cv::warpPerspective(base_plate, out, H, out.size(), cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
        return out;
    };

    // 1) 45 deg yaw compression
    runSyntheticCase("45 deg oblique yaw",
                     placeWarped({{{395.f, 257.f}, {565.f, 257.f}, {565.f, 463.f}, {395.f, 463.f}}}));
    // 2) 60 deg large yaw + foreshortening trapezoid
    runSyntheticCase("60 deg oblique + trapezoid",
                     placeWarped({{{415.f, 248.f}, {535.f, 276.f}, {535.f, 444.f}, {415.f, 472.f}}}));
    // 3) 25 deg roll + 45 deg yaw
    runSyntheticCase("25 deg roll + 45 deg yaw",
                     placeWarped({{{435.f, 232.f}, {590.f, 304.f}, {505.f, 490.f}, {350.f, 418.f}}}));
    // 4) Low-light dim interior (0.15x plate face brightness, glowing blue side bars kept)
    {
        cv::Mat dim_plate = base_plate.clone();
        cv::Mat interior = dim_plate(cv::Rect(36, 5, dim_plate.cols - 72, dim_plate.rows - 10));
        interior.convertTo(interior, -1, 0.15, 0);
        cv::Mat dim_canvas(720, 960, CV_8UC3, cv::Scalar(8, 8, 12));
        dim_plate.copyTo(dim_canvas(cv::Rect(360, 257, dim_plate.cols, dim_plate.rows)));
        runSyntheticCase("Low-light 0.15x plate face", dim_canvas);
    }
    // 5) Steep pitch compression + keystone non-parallel bars
    runSyntheticCase("60 deg pitch + keystone",
                     placeWarped({{{375.f, 320.f}, {585.f, 320.f}, {625.f, 405.f}, {335.f, 405.f}}}));
    // 6) Single bar + 75 deg yaw + strong vertical pinhole shear below optical axis
    {
        cv::Mat shear_plate =
            placeWarped({{{455.f, 390.f}, {525.f, 430.f}, {525.f, 595.f}, {455.f, 605.f}}});
        shear_plate(cv::Rect(445, 375, 22, 240)) = cv::Scalar(15, 15, 20);  // hide left bar
        runSyntheticCase("1-bar + 75 deg yaw shear", shear_plate);
    }
    // 7) Single bar + 40% occluded #4 (tracked partial-template recovery) & 8) White wall negative guard
    {
        autoaim::Detector pdet(cfg.detector);
        cv::Mat clean_canvas(720, 960, CV_8UC3, cv::Scalar(15, 15, 20));
        base_plate.copyTo(clean_canvas(cv::Rect(360, 257, base_plate.cols, base_plate.rows)));
        for (int i = 0; i < 3; ++i) (void)pdet.detect(clean_canvas);

        auto runTrackedCase = [&](const char* label, const cv::Mat& img) {
            autoaim::DetectorDebug tdbg;
            const auto t0 = Clock::now();
            auto tdets = pdet.detect(img, cv::Rect(), &tdbg, -0.9, true, "4");
            const auto tsolved = pose.solveAll(tdets, -0.9);
            const double ms = elapsedMs(t0, Clock::now());
            std::cout << std::left << std::setw(28) << label << "lights=" << tdbg.lights.size()
                      << " pairs=" << tdbg.pairs_before_classify << " armors=" << tsolved.size();
            if (!tsolved.empty()) {
                std::cout << " #" << tsolved[0].det.number << " conf=" << std::fixed
                          << std::setprecision(4) << tsolved[0].det.confidence;
            }
            std::cout << std::fixed << std::setprecision(2) << " algo=" << ms << "ms\n";
        };

        cv::Mat occ_canvas = clean_canvas.clone();
        occ_canvas(cv::Rect(340, 230, 120, 260)) = cv::Scalar(15, 15, 20);
        runTrackedCase("1-bar + 40% occluded #4", occ_canvas);

        cv::Mat wall_canvas = clean_canvas.clone();
        wall_canvas(cv::Rect(250, 200, 325, 320)) = cv::Scalar(200, 200, 200);
        runTrackedCase("1-bar + white wall (neg)", wall_canvas);
    }
    // 9) 45 deg rolled small plate (roll-consistent 2L pairing)
    runSyntheticCase("45 deg rolled small plate",
                     placeWarped({{{471.8f, 252.8f}, {587.2f, 368.2f}, {488.2f, 467.2f}, {372.8f, 351.8f}}}));
    // 10) Frame-edge 1L + #4 (right bar clipped off right edge of 1440x1080)
    {
        cv::Mat edge_plate;
        cv::resize(sample, edge_plate, cv::Size(), 0.35, 0.35, cv::INTER_AREA);
        cv::Mat edge_canvas(1080, 1440, CV_8UC3, cv::Scalar(15, 15, 20));
        const int x0 = 1150;
        const int y0 = (edge_canvas.rows - edge_plate.rows) / 2;
        const int vis_w = edge_canvas.cols - x0;
        edge_plate.colRange(0, vis_w).copyTo(
            edge_canvas(cv::Rect(x0, y0, vis_w, edge_plate.rows)));
        runSyntheticCase("1-bar + frame-edge #4", edge_canvas);
    }
    // 11) 75 deg steep pitch (2L+D) & 12) 75 deg pitch 1-bar (1L+D)
    {
        cv::Mat pitch75 = placeWarped(
            {{{360.f, 332.f}, {600.f, 344.f}, {615.f, 400.f}, {345.f, 388.f}}});
        runSyntheticCase("75 deg steep pitch (2L+D)", pitch75);
        cv::Mat pitch75_1l = pitch75.clone();
        pitch75_1l(cv::Rect(330, 320, 85, 100)) = cv::Scalar(15, 15, 20);
        runSyntheticCase("75 deg pitch 1-bar (1L+D)", pitch75_1l);
    }
    // 13) 0-bar digit-only tracked fallback (0L+D)
    {
        autoaim::Detector zdet(cfg.detector);
        cv::Mat zcanvas(720, 960, CV_8UC3, cv::Scalar(15, 15, 20));
        base_plate.copyTo(zcanvas(cv::Rect(360, 257, base_plate.cols, base_plate.rows)));
        zcanvas(cv::Rect(360, 257, 42, base_plate.rows)) = cv::Scalar(15, 15, 20);
        zcanvas(cv::Rect(360 + base_plate.cols - 42, 257, 42, base_plate.rows)) =
            cv::Scalar(15, 15, 20);
        autoaim::DetectorDebug zdbg;
        const auto t0 = Clock::now();
        auto zdets = zdet.detect(zcanvas, cv::Rect(300, 200, 360, 320), &zdbg, 0.0, true, "4");
        const auto zsolved = pose.solveAll(zdets, 0.0);
        const double ms = elapsedMs(t0, Clock::now());
        std::cout << std::left << std::setw(28) << "0-bar digit-only (0L+D)"
                  << "lights=" << zdbg.lights.size() << " pairs=" << zdbg.pairs_before_classify
                  << " armors=" << zsolved.size();
        if (!zsolved.empty()) {
            std::cout << " #" << zsolved[0].det.number << " conf=" << std::fixed
                      << std::setprecision(4) << zsolved[0].det.confidence;
        }
        std::cout << std::fixed << std::setprecision(2) << " algo=" << ms << "ms\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = std::string(AUTOAIM_ROOT) + "/config/blue_plate4.yaml";
    std::string image_path;
    std::string video_path;
    std::string record_path;
    std::string dump_path;
    double predict_ms = 150.0;
    double display_scale = 0.75;
    int max_frames = 0;
    bool no_gui = false;
    bool benchmark = false;
    bool dashboard = false;

    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--config" && i + 1 < argc) config_path = argv[++i];
        else if (k == "--image" && i + 1 < argc) image_path = argv[++i];
        else if (k == "--video" && i + 1 < argc) video_path = argv[++i];
        else if (k == "--record" && i + 1 < argc) record_path = argv[++i];
        else if (k == "--dump" && i + 1 < argc) dump_path = argv[++i];
        else if (k == "--predict-ms" && i + 1 < argc) predict_ms = std::atof(argv[++i]);
        else if (k == "--display-scale" && i + 1 < argc) display_scale = std::atof(argv[++i]);
        else if (k == "--max-frames" && i + 1 < argc) max_frames = std::atoi(argv[++i]);
        else if (k == "--no-gui") no_gui = true;
        else if (k == "--benchmark") benchmark = true;
        else if (k == "--dashboard") dashboard = true;
        else if (k == "-h" || k == "--help") {
            std::cout << "Usage: " << argv[0]
                      << " [--config <yaml>] [--image <path>] [--video <path>] [--record <path>]"
                         " [--dump <per-frame.csv>] [--predict-ms 150] [--display-scale 0.75] [--max-frames N] [--no-gui]"
                         " [--dashboard] [--benchmark]\n";
            return 0;
        } else {
            std::cerr << "Unknown or incomplete option: " << k << " (see --help)\n";
            return 2;
        }
    }

    autoaim::Config cfg = autoaim::Config::load(config_path);
    if (cfg.detector.model_path.empty())
        cfg.detector.model_path = std::string(AUTOAIM_ROOT) + "/model/mlp.onnx";
    if (cfg.detector.label_path.empty())
        cfg.detector.label_path = std::string(AUTOAIM_ROOT) + "/model/label.txt";

    const double predict_sec = predict_ms * 1e-3;
    if (benchmark) return runBenchmark(cfg, predict_sec);

    autoaim::Pipeline pipe(cfg);
    autoaim::Detector& detector = pipe.detector();
    const autoaim::CameraModel& camera = pipe.camera();
    const autoaim::PoseSolver& pose = pipe.pose();
    autoaim::RobotTracker& tracker = pipe.tracker();

    if (!image_path.empty()) {
        cv::Mat img = cv::imread(image_path);
        if (img.empty()) {
            std::cerr << "Failed to load: " << image_path << "\n";
            return 1;
        }
        autoaim::DetectorDebug dbg;
        const auto t0 = Clock::now();
        auto dets = detector.detect(img, &dbg);
        const auto t1 = Clock::now();
        auto solved = pose.solveAll(dets);
        const auto t2 = Clock::now();
        autoaim::FrameObservations obs{0, 0.0, std::move(solved)};
        tracker.update(obs);
        const auto t3 = Clock::now();

        const double det_ms = elapsedMs(t0, t1);
        const double pnp_ms = elapsedMs(t1, t2);
        const double ekf_ms = elapsedMs(t2, t3);

        std::cout << "[IMAGE] " << image_path << " (" << img.cols << "x" << img.rows
                  << ") lights=" << dbg.lights.size() << " armors=" << obs.armors.size()
                  << std::fixed << std::setprecision(2) << " algo_ms=" << (det_ms + pnp_ms + ekf_ms)
                  << " (det=" << det_ms << " pnp=" << pnp_ms << " ekf=" << ekf_ms << ")\n";
        for (const auto& ao : obs.armors)
            std::cout << "  #" << ao.det.number << " type=" << autoaim::toString(ao.det.type)
                      << " conf=" << std::setprecision(6) << ao.det.confidence
                      << " dist=" << ao.distance << "m yaw="
                      << (ao.yaw * 180.0 / autoaim::kPi) << "deg\n";
        if (!no_gui) {
            cv::Mat vis = img.clone();
            DiagHud hud;
            hud.det_ms = det_ms;
            hud.pnp_ms = pnp_ms;
            hud.ekf_ms = ekf_ms;
            hud.thr = detector.config().channel_diff_threshold;
            hud.lead_ms = predict_ms;
            hud.exp_us = cfg.camera.exposure_us;
            hud.gain_db = cfg.camera.gain_db;
            hud.enemy_color = detector.config().enemy_color;
            hud.fallback_mode = detector.config().allow_unclassified_fallback;
            hud.roi_enabled = detector.config().roi_enable;
            drawOverlay(vis, dbg, obs, tracker, camera, predict_sec, hud);
            cv::imshow("plate_test", vis);
            cv::waitKey(0);
        }
        return 0;
    }

    if (!video_path.empty()) {
        cv::VideoCapture cap(video_path);
        if (!cap.isOpened()) {
            std::cerr << "Failed to open video: " << video_path << "\n";
            return 1;
        }
        double fps = cap.get(cv::CAP_PROP_FPS);
        if (fps <= 1.0) fps = cfg.camera.frame_rate;
        const double dt = 1.0 / fps;
        bool use_roi = detector.config().roi_enable;
        bool show_mask = false;
        bool paused = false;
        double thr = detector.config().channel_diff_threshold;
        PredErrorStats err_stats;

        int total = 0, detected = 0, det_2l = 0, det_1l = 0, det_0l = 0, tracking_cnt = 0;
        double sum_algo_ms = 0.0, max_algo_ms = 0.0;
        double min_d = 1e9, max_d = 0.0;
        const int total_video_frames = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT));
        std::unique_ptr<autoaim::TelemetryDashboard> dash;
        if (dashboard) {
            dash = std::make_unique<autoaim::TelemetryDashboard>(total_video_frames, fps, predict_ms);
        }
        cv::VideoWriter demo_writer;
        int saved_frames = 0;
        cv::Mat frame, vis;
        std::ofstream dump;
        if (!dump_path.empty()) {
            dump.open(dump_path);
            if (!dump) {
                std::cerr << "Failed to open dump file: " << dump_path << "\n";
                return 1;
            }
            dump << "frame,stamp,path,lights,pairs,armors,mode,number,conf,x,y,z,dist,yaw,roll,reproj,state,"
                    "det_ms,pnp_ms,ekf_ms,algo_ms,cls,pred_x,pred_y,pred_z,ekf_x,ekf_y,ekf_z,ekf_yaw,nis\n";
        }
        std::vector<double> algo_hist;
        std::vector<int> cls_hist;
        if (total_video_frames > 0) {
            algo_hist.reserve(static_cast<std::size_t>(total_video_frames));
            cls_hist.reserve(static_cast<std::size_t>(total_video_frames));
        }
        while (cap.read(frame)) {
            if (frame.empty()) break;
            const double stamp = total * dt;
            autoaim::DetectorDebug dbg;
            dbg.want_mask = show_mask;
            autoaim::FrameObservations obs;
            pipe.setUseRoi(use_roi);
            const autoaim::FrameTiming tm = processFrame(pipe, frame, total, stamp, err_stats, dbg, obs);
            const double algo_ms = tm.total_ms();
            sum_algo_ms += algo_ms;
            max_algo_ms = std::max(max_algo_ms, algo_ms);
            algo_hist.push_back(algo_ms);
            cls_hist.push_back(dbg.classify_calls);
            if (!obs.armors.empty()) {
                ++detected;
                if (obs.armors[0].det.digit_only) ++det_0l;
                else if (obs.armors[0].det.single_light) ++det_1l;
                else ++det_2l;
                min_d = std::min(min_d, obs.armors[0].distance);
                max_d = std::max(max_d, obs.armors[0].distance);
            }
            if (tracker.state() == autoaim::TrackState::TRACKING) ++tracking_cnt;
            bool has_pred = false;
            cv::Vec3d pred_pp;
            if (tracker.active()) {
                const auto xp = tracker.predict(tracker.stamp() + predict_sec);
                pred_pp = tracker.armorPosition(xp, tracker.bestArmorIndex(xp));
                if (camera.inFront(pred_pp)) {
                    has_pred = true;
                    err_stats.record(stamp + predict_sec, pred_pp, camera.project(pred_pp));
                }
            }
            if (dump.is_open()) {
                dump << total << ',' << std::setprecision(9) << stamp << ',' << (dbg.used_roi ? "ROI" : "FULL") << ',' << dbg.lights.size()
                     << ',' << dbg.pairs_before_classify << ',' << obs.armors.size() << ',';
                if (!obs.armors.empty()) {
                    const auto& a = obs.armors[0];
                    dump << (a.det.digit_only ? "0L" : (a.det.single_light ? "1L" : "2L")) << ','
                         << a.det.number << ',' << std::setprecision(6) << a.det.confidence << ','
                         << a.position[0] << ',' << a.position[1] << ',' << a.position[2] << ','
                         << a.distance << ',' << a.yaw << ',' << a.roll << ',' << a.reproj_error << ',';
                } else {
                    dump << "-,,,,,,,,,,";
                }
                dump << autoaim::toString(tracker.state()) << ',' << std::setprecision(4)
                     << tm.det_ms << ',' << tm.pnp_ms << ',' << tm.ekf_ms << ',' << algo_ms << ','
                     << dbg.classify_calls << ',';
                if (has_pred) {
                    dump << std::setprecision(6) << pred_pp[0] << ',' << pred_pp[1] << ','
                         << pred_pp[2];
                } else {
                    dump << ",,";
                }
                // Filter state at this frame (the plate the tracker would aim at, no lead).
                if (tracker.active()) {
                    const auto& xs = tracker.x();
                    const int k = tracker.bestArmorIndex(xs);
                    const cv::Vec3d ep = tracker.armorPosition(xs, k);
                    dump << ',' << std::setprecision(6) << ep[0] << ',' << ep[1] << ',' << ep[2] << ','
                         << tracker.armorYaw(xs, k);
                } else {
                    dump << ",,,,";
                }
                // Normalised innovation squared of this frame's update (4 dof: position + yaw),
                // empty when nothing was matched: its mean should be ~4 if the noise model is right.
                dump << ',';
                if (tracker.matched_count > 0) dump << std::setprecision(4) << tracker.last_nis;
                dump << '\n';
            }
            if (no_gui || (total % 25 == 0) || !obs.armors.empty()) {
                std::cout << "[V" << total << "] lights=" << dbg.lights.size()
                          << " pairs=" << dbg.pairs_before_classify
                          << " armors=" << obs.armors.size()
                          << " state=" << autoaim::toString(tracker.state()) << std::fixed
                          << std::setprecision(2) << " algo=" << algo_ms << "ms"
                          << (dbg.used_roi ? " [ROI]" : " [FULL]");
                if (!obs.armors.empty())
                    std::cout << " #" << obs.armors[0].det.number << "("
                              << obs.armors[0].det.confidence << ") d=" << obs.armors[0].distance
                              << "m";
                std::cout << "\n";
            }
            if (!no_gui || !record_path.empty()) {
                frame.copyTo(vis);
                DiagHud hud;
                hud.fps = fps;
                hud.det_ms = tm.det_ms;
                hud.pnp_ms = tm.pnp_ms;
                hud.ekf_ms = tm.ekf_ms;
                hud.thr = thr;
                hud.lead_ms = predict_ms;
                hud.exp_us = cfg.camera.exposure_us;
                hud.gain_db = cfg.camera.gain_db;
                hud.enemy_color = detector.config().enemy_color;
                hud.fallback_mode = detector.config().allow_unclassified_fallback;
                hud.roi_enabled = use_roi;
                hud.pred_rmse_cm = err_stats.rmseCm();
                hud.pred_rmse_px = err_stats.rmsePx();
                hud.pred_samples = err_stats.history.size();
                drawOverlay(vis, dbg, obs, tracker, camera, predict_sec, hud);
                if (dash) {
                    autoaim::DashboardSample ds;
                    ds.frame_idx = total;
                    ds.stamp = stamp;
                    ds.det_ms = tm.det_ms;
                    ds.pnp_ms = tm.pnp_ms;
                    ds.ekf_ms = tm.ekf_ms;
                    ds.algo_ms = algo_ms;
                    if (!obs.armors.empty()) {
                        const autoaim::ArmorObservation* best_obs = &obs.armors[0];
                        for (const auto& ao : obs.armors) {
                            if (ao.image_center_dist < best_obs->image_center_dist) best_obs = &ao;
                        }
                        ds.has_obs = true;
                        ds.mode = best_obs->det.digit_only
                                      ? 4
                                      : (best_obs->det.single_light ? 3 : 2);
                        ds.conf = best_obs->det.confidence;
                        ds.reproj_px = best_obs->reproj_error;
                        ds.obs_dist = best_obs->distance;
                        ds.obs_pos = best_obs->position;
                        ds.obs_px = camera.project(best_obs->position);
                    } else {
                        ds.mode = tracker.active() ? 1 : 0;
                    }
                    if (tracker.active()) {
                        const auto& x_now = tracker.x();
                        const cv::Vec3d ep =
                            tracker.armorPosition(x_now, tracker.bestArmorIndex(x_now));
                        if (camera.inFront(ep)) {
                            ds.has_ekf = true;
                            ds.ekf_pos = ep;
                            ds.ekf_dist = cv::norm(ep);
                            ds.ekf_px = camera.project(ep);
                            if (ds.has_obs) {
                                ds.fit_res_cm = 100.0 * cv::norm(ds.obs_pos - ds.ekf_pos);
                            }
                        }
                    }
                    if (err_stats.last_matched) {
                        ds.has_lead_match = true;
                        ds.pred_pos_150ms = err_stats.last_pred_pos;
                        ds.pred_px_150ms = err_stats.last_pred_px;
                        ds.lead_err_cm = err_stats.last_err_cm;
                        ds.lead_err_px = err_stats.last_err_px;
                    }
                    ds.lead_rmse_cm = err_stats.rmseCm();
                    ds.lead_rmse_px = err_stats.rmsePx();
                    const int done_so_far = total + 1;
                    ds.detect_rate_pct = 100.0 * detected / done_so_far;
                    ds.track_rate_pct = 100.0 * tracking_cnt / done_so_far;
                    vis = dash->render(vis, ds);
                }
                if (!record_path.empty()) {
                    if (!demo_writer.isOpened()) {
                        const bool is_mp4 =
                            record_path.size() >= 4 &&
                            record_path.compare(record_path.size() - 4, 4, ".mp4") == 0;
                        const int fourcc = is_mp4 ? cv::VideoWriter::fourcc('m', 'p', '4', 'v')
                                                  : cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
                        if (!demo_writer.open(record_path, fourcc, fps, vis.size(), true)) {
                            std::cerr << "Failed to open output video writer: " << record_path
                                      << "\n";
                        }
                    }
                    if (demo_writer.isOpened()) {
                        demo_writer.write(vis);
                        ++saved_frames;
                    }
                }
                if (!no_gui) {
                    if (display_scale > 0.1 && std::abs(display_scale - 1.0) > 1e-2) {
                        cv::Mat scaled;
                        cv::resize(vis, scaled, cv::Size(), display_scale, display_scale,
                                   cv::INTER_LINEAR);
                        cv::imshow("plate_test", scaled);
                    } else {
                        cv::imshow("plate_test", vis);
                    }
                    if (show_mask && !dbg.mask.empty()) cv::imshow("mask", dbg.mask);
                    for (;;) {
                        const int key =
                            cv::waitKey(paused ? 30 : std::max(1, cvRound(dt * 1000.0))) & 0xff;
                        if (key == 'q' || key == 27) { paused = false; total = -1; break; }
                        if (key == ' ') paused = !paused;
                        else if (key == 'o') use_roi = !use_roi;
                        else if (key == 'm') {
                            show_mask = !show_mask;
                            if (!show_mask) cv::destroyWindow("mask");
                        } else if (key == '[' || key == ']') {
                            thr = std::clamp(thr + (key == ']' ? 5.0 : -5.0), 5.0, 240.0);
                            auto dc = detector.config();
                            dc.channel_diff_threshold = thr;
                            detector.setConfig(dc);
                        }
                        if (!paused || key == 'n') break;
                    }
                    if (total < 0) break;
                }
            }
            ++total;
            if (max_frames > 0 && total >= max_frames) break;
        }
        if (demo_writer.isOpened()) {
            demo_writer.release();
            std::cout << "[VIDEO SAVED] " << record_path << " (" << saved_frames << " frames)\n";
        }
        const int done_frames = std::max(1, total);
        std::cout << "[VIDEO SUMMARY] " << video_path << "\n"
                  << "  Frames:   " << std::max(0, total) << " (fps=" << std::fixed
                  << std::setprecision(2) << fps << ")\n"
                  << "  Detected: " << detected << " (" << (100.0 * detected / done_frames)
                  << "%, 2L=" << det_2l << ", 1L=" << det_1l << ", 0L=" << det_0l << ")\n"
                  << "  Tracking: " << tracking_cnt << " (" << (100.0 * tracking_cnt / done_frames)
                  << "%)\n";
        if (detected > 0) {
            std::cout << "  Dist m:   min=" << min_d << ", max=" << max_d << "\n";
        } else {
            std::cout << "  Dist m:   N/A\n";
        }
        std::cout << "  Algo ms:  avg=" << (sum_algo_ms / done_frames)
                  << "ms, max=" << max_algo_ms << "ms\n"
                  << "  PredErr:  " << err_stats.totalRmseCm() << "cm / "
                  << err_stats.totalRmsePx() << "px (samples=" << err_stats.total_samples << ")\n";
        if (!algo_hist.empty()) {
            std::vector<double> sorted = algo_hist;
            std::sort(sorted.begin(), sorted.end());
            const auto pct = [&sorted](double q) {
                const std::size_t idx = std::min(
                    sorted.size() - 1, static_cast<std::size_t>(q * static_cast<double>(sorted.size())));
                return sorted[idx];
            };
            const auto slow = std::count_if(sorted.begin(), sorted.end(),
                                            [](double v) { return v > 2.0; });
            long cls_sum = 0;
            int cls_max = 0;
            for (int c : cls_hist) {
                cls_sum += c;
                cls_max = std::max(cls_max, c);
            }
            std::cout << "  Algo pct: p50=" << pct(0.50) << "ms, p95=" << pct(0.95)
                      << "ms, p99=" << pct(0.99) << "ms (frames>2ms=" << slow << ")\n"
                      << "  Classify: avg=" << (static_cast<double>(cls_sum) / cls_hist.size())
                      << " calls/frame, max=" << cls_max << "\n";
        }
        return 0;
    }

    std::unique_ptr<autoaim::MvsCamera> cam_ptr;
    try {
        cam_ptr = std::make_unique<autoaim::MvsCamera>(cfg.camera);
    } catch (const std::exception& e) {
        std::cerr << "[CAMERA] " << e.what() << "\n";
        return 1;
    }
    autoaim::MvsCamera& cam = *cam_ptr;
    cv::Mat frame, vis;
    double stamp = 0.0, thr = detector.config().channel_diff_threshold, fps_ema = 0.0;
    bool show_mask = false;
    bool use_roi = detector.config().roi_enable;
    int count = 0;
    auto t_last = Clock::now();
    PredErrorStats err_stats;
    AsyncVideoRecorder recorder;

    for (;;) {
        if (!cam.grab(frame, stamp)) {
            // Timeout or reconnect in progress (logged by MvsCamera): keep the window alive and
            // let q / Esc quit while the camera is away.
            if (!no_gui) {
                const int key = cv::waitKey(1) & 0xff;
                if (key == 'q' || key == 27) break;
            }
            continue;
        }
        if (!record_path.empty() && count == 0 && !recorder.active()) {
            recorder.start(record_path, frame.size(), cam.actualFps());
        }
        if (recorder.active()) recorder.push(frame);

        autoaim::DetectorDebug dbg;
        dbg.want_mask = show_mask;
        autoaim::FrameObservations obs;
        pipe.setUseRoi(use_roi);
        const autoaim::FrameTiming tm = processFrame(pipe, frame, count, stamp, err_stats, dbg, obs);
        const double det_ms = tm.det_ms;
        const double pnp_ms = tm.pnp_ms;
        const double ekf_ms = tm.ekf_ms;
        const double algo_ms = tm.total_ms();

        const double now_s = autoaim::MvsCamera::steadyNow();
        const double pipeline_latency = std::clamp(now_s - stamp, 0.0, 0.1);
        const double total_lead = pipeline_latency + predict_sec;

        if (tracker.active()) {
            const auto xp = tracker.predict(tracker.stamp() + total_lead);
            const cv::Vec3d pp = tracker.armorPosition(xp, tracker.bestArmorIndex(xp));
            if (camera.inFront(pp)) {
                err_stats.record(stamp + total_lead, pp, camera.project(pp));
            }
        }

        const auto t_now = Clock::now();
        const double dt = std::chrono::duration<double>(t_now - t_last).count();
        t_last = t_now;
        if (count > 0 && dt > 1e-6) {
            fps_ema = (fps_ema <= 0.0) ? (1.0 / dt) : (0.9 * fps_ema + 0.1 / dt);
        }

        if (no_gui || (count % 20 == 0) || !obs.armors.empty()) {
            std::cout << "[F" << count << "] " << frame.cols << "x" << frame.rows
                      << " lights=" << dbg.lights.size() << " armors=" << obs.armors.size()
                      << " state=" << autoaim::toString(tracker.state()) << std::fixed
                      << std::setprecision(1) << " fps=" << fps_ema << std::setprecision(2)
                      << " algo=" << algo_ms << "ms(d=" << det_ms << ",p=" << pnp_ms
                      << ",e=" << ekf_ms << ") lat=" << (pipeline_latency * 1000.0) << "ms"
                      << (dbg.used_roi ? " [ROI]" : " [FULL]");
            if (!obs.armors.empty())
                std::cout << " #" << obs.armors[0].det.number << "(" << obs.armors[0].det.confidence
                          << ") d=" << obs.armors[0].distance << "m";
            if (tracker.active()) {
                const auto xp = tracker.predict(tracker.stamp() + total_lead);
                const cv::Vec3d pp = tracker.armorPosition(xp, tracker.bestArmorIndex(xp));
                std::cout << " pred=(" << pp[0] << "," << pp[1] << "," << pp[2] << ")";
            }
            if (!err_stats.history.empty()) {
                std::cout << " err=" << err_stats.rmseCm() << "cm/" << err_stats.rmsePx() << "px";
            }
            std::cout << "\n";
        }

        if (!no_gui) {
            frame.copyTo(vis);
            DiagHud hud;
            hud.fps = fps_ema;
            hud.det_ms = det_ms;
            hud.pnp_ms = pnp_ms;
            hud.ekf_ms = ekf_ms;
            hud.lat_ms = pipeline_latency * 1000.0;
            hud.thr = thr;
            hud.lead_ms = total_lead * 1000.0;
            hud.exp_us = cam.exposureUs();
            hud.gain_db = cam.gainDb();
            hud.enemy_color = detector.config().enemy_color;
            hud.fallback_mode = detector.config().allow_unclassified_fallback;
            hud.roi_enabled = use_roi;
            hud.recording = recorder.active();
            hud.rec_frames = recorder.writtenFrames();
            hud.pred_rmse_cm = err_stats.rmseCm();
            hud.pred_rmse_px = err_stats.rmsePx();
            hud.pred_samples = err_stats.history.size();
            drawOverlay(vis, dbg, obs, tracker, camera, total_lead, hud);

            if (display_scale > 0.1 && std::abs(display_scale - 1.0) > 1e-2) {
                cv::Mat scaled;
                cv::resize(vis, scaled, cv::Size(), display_scale, display_scale, cv::INTER_LINEAR);
                cv::imshow("plate_test", scaled);
            } else {
                cv::imshow("plate_test", vis);
            }
            if (show_mask && !dbg.mask.empty()) cv::imshow("mask", dbg.mask);
            const int key = cv::waitKey(1) & 0xff;
            if (key == 'q' || key == 27) break;
            if (key == 'm') {
                show_mask = !show_mask;
                if (!show_mask) cv::destroyWindow("mask");
            } else if (key == 'o') {
                use_roi = !use_roi;
            } else if (key == '[' || key == ']') {
                thr = std::clamp(thr + (key == ']' ? 5.0 : -5.0), 5.0, 240.0);
                auto dc = detector.config();
                dc.channel_diff_threshold = thr;
                detector.setConfig(dc);
            } else if (key == '-' || key == '=') {
                cam.setExposureUs(cam.exposureUs() + (key == '=' ? 500.0 : -500.0));
            } else if (key == ',' || key == '.') {
                cam.setGainDb(cam.gainDb() + (key == '.' ? 2.0 : -2.0));
            } else if (key == 'c') {
                auto dc = detector.config();
                dc.enemy_color = (dc.enemy_color == autoaim::Color::BLUE) ? autoaim::Color::RED
                                                                          : autoaim::Color::BLUE;
                detector.setConfig(dc);
                tracker.reset();
            } else if (key == 'u') {
                auto dc = detector.config();
                dc.allow_unclassified_fallback = !dc.allow_unclassified_fallback;
                detector.setConfig(dc);
            } else if (key == 'v') {
                if (recorder.active()) {
                    recorder.stop();
                } else {
                    const std::string out_path = std::string(AUTOAIM_ROOT) +
                                                 "/data/videos/rec_" + timestampTag() +
                                                 ".avi";
                    recorder.start(out_path, frame.size(), cam.actualFps());
                }
            } else if (key == 's') {
                const std::string dir = std::string(AUTOAIM_ROOT) + "/data/calibration";
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
                const std::string snap_path = dir + "/snap_" + timestampTag() + ".png";
                if (cv::imwrite(snap_path, frame)) {
                    std::cout << "[SNAP] Saved " << snap_path << "\n";
                }
            } else if (key == 'r') {
                pipe.reset();
                err_stats.pending.clear();
                err_stats.history.clear();
            }
        }
        if (max_frames > 0 && ++count >= max_frames) break;
        else if (max_frames == 0) ++count;
    }
    recorder.stop();
    std::cout << "Processed " << count << " frames.\n";
    return 0;
}
