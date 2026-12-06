// Full-HD 1920x1080 real-time telemetry dashboard for speed ("fast") & fitting ("accurate") demo.
#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <deque>
#include <vector>

namespace autoaim {

struct DashboardSample {
    int frame_idx = 0;
    double stamp = 0.0;
    double det_ms = 0.0;
    double pnp_ms = 0.0;
    double ekf_ms = 0.0;
    double algo_ms = 0.0;
    bool has_obs = false;
    int mode = 0;  // 0=LOST/MISS, 1=COAST(TEMP_LOST), 2=2L, 3=1L, 4=0L
    double conf = 0.0;
    double reproj_px = 0.0;
    double obs_dist = 0.0;
    cv::Vec3d obs_pos{0.0, 0.0, 0.0};
    cv::Point2d obs_px{0.0, 0.0};
    bool has_ekf = false;
    double ekf_dist = 0.0;
    cv::Vec3d ekf_pos{0.0, 0.0, 0.0};
    cv::Point2d ekf_px{0.0, 0.0};
    double fit_res_cm = 0.0;  // ||obs_pos - ekf_pos|| * 100 when has_obs && has_ekf
    bool has_lead_match = false;
    cv::Vec3d pred_pos_150ms{0.0, 0.0, 0.0};
    cv::Point2d pred_px_150ms{0.0, 0.0};
    double lead_err_cm = 0.0;
    double lead_err_px = 0.0;
    double lead_rmse_cm = 0.0;
    double lead_rmse_px = 0.0;
    double detect_rate_pct = 0.0;
    double track_rate_pct = 0.0;
};

class TelemetryDashboard {
public:
    TelemetryDashboard(int total_frames, double fps, double lead_ms, int window_frames = 190);

    cv::Mat render(const cv::Mat& cam_vis, const DashboardSample& sample);

private:
    struct Welford3D {
        int n = 0;
        cv::Vec3d mean{0.0, 0.0, 0.0};
        double m2 = 0.0;
        double ss_res = 0.0;

        void push(const cv::Vec3d& obs, const cv::Vec3d& pred) {
            ++n;
            const cv::Vec3d d1 = obs - mean;
            mean += d1 * (1.0 / n);
            const cv::Vec3d d2 = obs - mean;
            m2 += d1.dot(d2);
            const cv::Vec3d e = obs - pred;
            ss_res += e.dot(e);
        }

        double r2() const {
            if (n < 5 || m2 <= 1e-4) return 0.0;
            return std::clamp(1.0 - ss_res / m2, 0.0, 0.9999);
        }
    };

    struct Welford1D {
        int n = 0;
        double mean = 0.0;
        double m2 = 0.0;
        double ss_res = 0.0;

        void push(double obs, double pred) {
            ++n;
            const double d1 = obs - mean;
            mean += d1 / n;
            const double d2 = obs - mean;
            m2 += d1 * d2;
            const double e = obs - pred;
            ss_res += e * e;
        }

        double r2() const {
            if (n < 5 || m2 <= 1.0) return 0.0;
            return std::clamp(1.0 - ss_res / m2, 0.0, 0.9999);
        }
    };

    struct WelfordCorr1D {
        int n = 0;
        double mx = 0.0, my = 0.0;
        double sxx = 0.0, syy = 0.0, sxy = 0.0;

        void push(double x, double y) {
            ++n;
            const double dx = x - mx;
            const double dy = y - my;
            mx += dx / n;
            my += dy / n;
            sxx += dx * (x - mx);
            syy += dy * (y - my);
            sxy += dx * (y - my);
        }

        double r() const {
            if (n < 5 || sxx <= 1.0 || syy <= 1.0) return 0.0;
            return std::clamp(sxy / std::sqrt(sxx * syy), 0.0, 0.999);
        }
    };

    int total_frames_;
    double fps_;
    double lead_ms_;
    int window_frames_;

    std::deque<DashboardSample> hist_;
    std::vector<uint8_t> timeline_;
    double sum_algo_ms_ = 0.0;
    int frame_count_ = 0;
    double algo_ema_ms_ = 0.0;
    double last_fit_res_cm_ = 0.0;
    double last_lead_err_cm_ = 0.0;
    double last_reproj_px_ = 0.0;
    double last_conf_ = 0.0;
    Welford3D cum_ekf_3d_;
    WelfordCorr1D cum_lead_corr_u_;
};

}  // namespace autoaim
