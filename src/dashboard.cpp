#include "autoaim/dashboard.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace autoaim {
namespace {

// Dark dashboard palette (OpenCV BGR).
const cv::Scalar kBgCanvas(23, 17, 14);      // #0E1117
const cv::Scalar kBgPanel(38, 27, 22);       // #161B26
const cv::Scalar kBgCard(48, 34, 28);        // #1C2230
const cv::Scalar kBorder(71, 51, 42);        // #2A3347
const cv::Scalar kGrid(58, 42, 34);          // #222A3A
const cv::Scalar kTextMain(243, 237, 230);   // #E6EDF3
const cv::Scalar kTextMuted(158, 148, 139);  // #8B949E

const cv::Scalar kCyan(248, 189, 56);        // #38BDF8
const cv::Scalar kEmerald(153, 211, 52);     // #34D399
const cv::Scalar kAmber(36, 191, 251);       // #FBBF24
const cv::Scalar kCoral(113, 113, 248);      // #F87171
const cv::Scalar kViolet(250, 139, 167);     // #A78BFA
const cv::Scalar kGold(71, 224, 253);        // #FDE047
const cv::Scalar kSlate(52, 41, 35);         // #232934

cv::Scalar modeColor(int mode) {
    switch (mode) {
        case 2: return kEmerald;  // 2L
        case 3: return kCyan;     // 1L
        case 4: return kViolet;   // 0L
        case 1: return kAmber;    // COAST (TEMP_LOST)
        default: return kCoral;   // LOST / MISS
    }
}

const char* modeName(int mode) {
    switch (mode) {
        case 2: return "2L DUAL";
        case 3: return "1L FUSE";
        case 4: return "0L DIGIT";
        case 1: return "COAST";
        default: return "LOST";
    }
}

void drawCardFrame(cv::Mat& dst, const cv::Rect& r, const cv::Scalar& fill = kBgPanel,
                   const cv::Scalar& border = kBorder) {
    cv::rectangle(dst, r, fill, cv::FILLED);
    cv::rectangle(dst, r, border, 1);
}

void drawDashedHLine(cv::Mat& dst, int x0, int x1, int y, const cv::Scalar& col, int dash = 7,
                     int gap = 5) {
    for (int x = x0; x < x1; x += dash + gap) {
        cv::line(dst, {x, y}, {std::min(x1, x + dash), y}, col, 1, cv::LINE_AA);
    }
}

void blendFillPoly(cv::Mat& dst, const std::vector<cv::Point>& poly, const cv::Scalar& col,
                   double alpha, const cv::Rect& clip) {
    if (poly.size() < 3) return;
    cv::Mat roi = dst(clip);
    cv::Mat overlay = roi.clone();
    std::vector<cv::Point> local;
    local.reserve(poly.size());
    for (const auto& p : poly) local.emplace_back(p.x - clip.x, p.y - clip.y);
    cv::fillConvexPoly(overlay, local, col, cv::LINE_AA);
    cv::addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, roi);
}

void drawPill(cv::Mat& dst, int x_right, int y_top, int h, const char* text,
              const cv::Scalar& accent, int& out_x_left) {
    int base = 0;
    const cv::Size ts = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.50, 1, &base);
    const int w = ts.width + 20;
    const int x0 = x_right - w;
    const cv::Rect r(x0, y_top, w, h);
    cv::rectangle(dst, r, kBgCard, cv::FILLED);
    cv::rectangle(dst, r, accent, 1);
    cv::putText(dst, text, {x0 + 10, y_top + (h + ts.height) / 2 - 1}, cv::FONT_HERSHEY_SIMPLEX,
                0.50, accent, 1, cv::LINE_AA);
    out_x_left = x0;
}

double windowR2_3D(const std::deque<DashboardSample>& hist, bool is_lead, double fallback_r2) {
    int n = 0;
    cv::Vec3d mean(0.0, 0.0, 0.0);
    for (const auto& s : hist) {
        if (is_lead) {
            if (!s.has_lead_match) continue;
        } else {
            if (!s.has_obs || !s.has_ekf) continue;
        }
        mean += s.obs_pos;
        ++n;
    }
    if (n < 8) return fallback_r2;
    mean *= (1.0 / n);
    double ss_tot = 0.0, ss_res = 0.0;
    for (const auto& s : hist) {
        if (is_lead) {
            if (!s.has_lead_match) continue;
            const cv::Vec3d d = s.obs_pos - mean;
            const cv::Vec3d e = s.obs_pos - s.pred_pos_150ms;
            ss_tot += d.dot(d);
            ss_res += e.dot(e);
        } else {
            if (!s.has_obs || !s.has_ekf) continue;
            const cv::Vec3d d = s.obs_pos - mean;
            const cv::Vec3d e = s.obs_pos - s.ekf_pos;
            ss_tot += d.dot(d);
            ss_res += e.dot(e);
        }
    }
    if (ss_tot <= 0.002) return fallback_r2;
    return std::clamp(1.0 - ss_res / ss_tot, 0.0, 0.9999);
}

double windowCorrU(const std::deque<DashboardSample>& hist, double fallback_corr) {
    int n = 0;
    double mu = 0.0, mp = 0.0;
    for (const auto& s : hist) {
        if (!s.has_lead_match) continue;
        mu += s.obs_px.x;
        mp += s.pred_px_150ms.x;
        ++n;
    }
    if (n < 8) return fallback_corr;
    mu /= n;
    mp /= n;
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (const auto& s : hist) {
        if (!s.has_lead_match) continue;
        const double dx = s.obs_px.x - mu;
        const double dy = s.pred_px_150ms.x - mp;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if (sxx <= 400.0 || syy <= 400.0) return fallback_corr;
    return std::clamp(sxy / std::sqrt(sxx * syy), 0.0, 0.999);
}

}  // namespace

TelemetryDashboard::TelemetryDashboard(int total_frames, double fps, double lead_ms,
                                       int window_frames)
    : total_frames_(std::max(1, total_frames)),
      fps_(fps > 1.0 ? fps : 47.5),
      lead_ms_(lead_ms),
      window_frames_(std::max(30, window_frames)),
      timeline_(static_cast<std::size_t>(std::max(1, total_frames)), 255) {}

cv::Mat TelemetryDashboard::render(const cv::Mat& cam_vis, const DashboardSample& s) {
    hist_.push_back(s);
    while (static_cast<int>(hist_.size()) > window_frames_) hist_.pop_front();

    if (s.frame_idx >= 0) {
        const std::size_t idx = static_cast<std::size_t>(s.frame_idx);
        if (idx >= timeline_.size()) timeline_.resize(idx + 1, 255);
        timeline_[idx] = static_cast<uint8_t>(std::clamp(s.mode, 0, 4));
        if (s.frame_idx + 1 > total_frames_) total_frames_ = s.frame_idx + 1;
    }

    sum_algo_ms_ += s.algo_ms;
    ++frame_count_;
    algo_ema_ms_ = (frame_count_ == 1) ? s.algo_ms : (0.85 * algo_ema_ms_ + 0.15 * s.algo_ms);

    if (s.has_obs) {
        last_reproj_px_ = s.reproj_px;
        last_conf_ = s.conf;
        if (s.has_ekf) {
            last_fit_res_cm_ = s.fit_res_cm;
            cum_ekf_3d_.push(s.obs_pos, s.ekf_pos);
        }
    }
    if (s.has_lead_match) {
        last_lead_err_cm_ = s.lead_err_cm;
        cum_lead_corr_u_.push(s.obs_px.x, s.pred_px_150ms.x);
    }

    const double avg_ms = sum_algo_ms_ / std::max(1, frame_count_);
    const double eq_fps = 1000.0 / std::max(0.05, avg_ms);
    const double budget_ms = 1000.0 / fps_;
    const double budget_pct = 100.0 * avg_ms / budget_ms;

    // P95 latency in sliding window
    std::vector<double> lat_sorted;
    lat_sorted.reserve(hist_.size());
    for (const auto& h : hist_) lat_sorted.push_back(h.algo_ms);
    std::sort(lat_sorted.begin(), lat_sorted.end());
    const double p95_ms =
        lat_sorted.empty()
            ? s.algo_ms
            : lat_sorted[std::min(lat_sorted.size() - 1,
                                  static_cast<std::size_t>(0.95 * lat_sorted.size()))];

    const double ekf_r2 = windowR2_3D(hist_, false, cum_ekf_3d_.r2());
    const double lead_corr = windowCorrU(hist_, cum_lead_corr_u_.r());

    cv::Mat canvas(1080, 1920, CV_8UC3, kBgCanvas);

    // --------------------------------------------------------- 1. Header bar
    drawCardFrame(canvas, cv::Rect(0, 0, 1920, 56), kBgPanel, kBorder);
    cv::putText(canvas, "RM VISION AUTOAIM  |  3-LANDMARK FITTING + 13-STATE EKF", {18, 36},
                cv::FONT_HERSHEY_SIMPLEX, 0.72, kTextMain, 2, cv::LINE_AA);
    {
        char b_frame[48], b_mode[32], b_avg[32], b_trk[32], b_det[32];
        std::snprintf(b_frame, sizeof(b_frame), "F %d/%d", s.frame_idx + 1, total_frames_);
        std::snprintf(b_mode, sizeof(b_mode), "MODE: %s", modeName(s.mode));
        std::snprintf(b_avg, sizeof(b_avg), "AVG %.2fms", avg_ms);
        std::snprintf(b_trk, sizeof(b_trk), "TRK %.1f%%", s.track_rate_pct);
        std::snprintf(b_det, sizeof(b_det), "DET %.1f%%", s.detect_rate_pct);

        int x_cur = 1906;
        drawPill(canvas, x_cur, 12, 32, b_frame, kTextMuted, x_cur);
        drawPill(canvas, x_cur - 8, 12, 32, b_mode, modeColor(s.mode), x_cur);
        drawPill(canvas, x_cur - 8, 12, 32, b_avg, kCyan, x_cur);
        drawPill(canvas, x_cur - 8, 12, 32, b_trk, kEmerald, x_cur);
        drawPill(canvas, x_cur - 8, 12, 32, b_det, kEmerald, x_cur);
    }

    // --------------------------------------------------- 2. Left Camera Pane
    if (!cam_vis.empty()) {
        cv::Mat cam_draw = cam_vis.clone();
        // Fading 20-frame EKF motion trail on camera frame
        std::vector<cv::Point> trail_pts;
        trail_pts.reserve(20);
        const int start_i = std::max(0, static_cast<int>(hist_.size()) - 20);
        for (int i = start_i; i < static_cast<int>(hist_.size()); ++i) {
            if (hist_[i].has_ekf && std::isfinite(hist_[i].ekf_px.x) &&
                std::isfinite(hist_[i].ekf_px.y)) {
                trail_pts.emplace_back(cvRound(hist_[i].ekf_px.x), cvRound(hist_[i].ekf_px.y));
            }
        }
        for (std::size_t i = 1; i < trail_pts.size(); ++i) {
            const double w = static_cast<double>(i) / trail_pts.size();
            const cv::Scalar tcol(kEmerald[0] * w, kEmerald[1] * w, kEmerald[2] * w);
            cv::line(cam_draw, trail_pts[i - 1], trail_pts[i], tcol, 2, cv::LINE_AA);
            cv::circle(cam_draw, trail_pts[i], 3, tcol, cv::FILLED, cv::LINE_AA);
        }
        cv::Mat cam_resized;
        cv::resize(cam_draw, cam_resized, cv::Size(1280, 960), 0, 0, cv::INTER_AREA);
        cam_resized.copyTo(canvas(cv::Rect(0, 56, 1280, 960)));
        cv::line(canvas, {1279, 56}, {1279, 1080}, kBorder, 1);
    }

    // ------------------------------------- 3. Bottom Legend & Clip Timeline
    drawCardFrame(canvas, cv::Rect(0, 1016, 1280, 64), kBgPanel, kBorder);
    {
        struct Item {
            const char* label;
            cv::Scalar col;
        };
        const Item items[] = {
            {"2L Dual-Bar", kEmerald},
            {"1L Single-Fuse", kCyan},
            {"0L Digit-Only", kViolet},
            {"EKF Coast", kAmber},
            {"Lost", kCoral},
            {"150ms Pred (+)", kCoral},
        };
        int lx = 18;
        for (const auto& it : items) {
            cv::rectangle(canvas, cv::Rect(lx, 1025, 11, 11), it.col, cv::FILLED);
            cv::putText(canvas, it.label, {lx + 16, 1035}, cv::FONT_HERSHEY_SIMPLEX, 0.44,
                        kTextMain, 1, cv::LINE_AA);
            int base = 0;
            const cv::Size ts =
                cv::getTextSize(it.label, cv::FONT_HERSHEY_SIMPLEX, 0.44, 1, &base);
            lx += ts.width + 34;
        }
        char ttxt[48];
        std::snprintf(ttxt, sizeof(ttxt), "t = %.2fs / %.2fs", s.stamp, total_frames_ / fps_);
        int base = 0;
        const cv::Size ts = cv::getTextSize(ttxt, cv::FONT_HERSHEY_SIMPLEX, 0.46, 1, &base);
        cv::putText(canvas, ttxt, {1264 - ts.width, 1036}, cv::FONT_HERSHEY_SIMPLEX, 0.46,
                    kTextMuted, 1, cv::LINE_AA);

        const int bx0 = 16, bx1 = 1264, by0 = 1047, by1 = 1068;
        cv::rectangle(canvas, cv::Rect(bx0, by0, bx1 - bx0, by1 - by0), kSlate, cv::FILLED);
        const int bw = bx1 - bx0;
        const int denom = std::max(1, total_frames_);
        for (int px = 0; px < bw; ++px) {
            const int fi = std::min(denom - 1, (px * denom) / bw);
            if (fi > s.frame_idx || static_cast<std::size_t>(fi) >= timeline_.size()) break;
            const uint8_t m = timeline_[static_cast<std::size_t>(fi)];
            if (m == 255) continue;
            cv::line(canvas, {bx0 + px, by0 + 1}, {bx0 + px, by1 - 1}, modeColor(m), 1);
        }
        const int cur_px = bx0 + std::clamp((s.frame_idx * bw) / denom, 0, bw - 1);
        cv::line(canvas, {cur_px, by0 - 2}, {cur_px, by1 + 2}, cv::Scalar(255, 255, 255), 2);
        cv::rectangle(canvas, cv::Rect(bx0, by0, bw, by1 - by0), kBorder, 1);
    }

    // --------------------------------------------------- 4. Right KPI Cards
    {
        char v0[32], s0[40], v1[32], s1[40], v2[32], s2[40], v3[32], s3[40];
        std::snprintf(v0, sizeof(v0), "%.2f ms", algo_ema_ms_);
        std::snprintf(s0, sizeof(s0), "Avg %.2f | P95 %.1fms", avg_ms, p95_ms);
        std::snprintf(v1, sizeof(v1), "%.0f FPS", eq_fps);
        std::snprintf(s1, sizeof(s1), "%.1f%% of %.1fms", budget_pct, budget_ms);
        std::snprintf(v2, sizeof(v2), "R2 %.3f", ekf_r2);
        std::snprintf(s2, sizeof(s2), "Res %.1fcm | Conf %.0f%%", last_fit_res_cm_,
                      last_conf_ * 100.0);
        std::snprintf(v3, sizeof(v3), "%.1f cm", s.lead_rmse_cm);
        std::snprintf(s3, sizeof(s3), "Corr %.2f | %.0fpx", lead_corr, s.lead_rmse_px);

        struct KpiCard {
            const char* title;
            const char* val;
            const char* sub;
            cv::Scalar col;
        };
        const KpiCard cards[4] = {
            {"ALGO LATENCY", v0, s0, kCyan},
            {"SPEED / BUDGET", v1, s1, kEmerald},
            {"EKF 3D FIT", v2, s2, kEmerald},
            {"150ms LEAD FIT", v3, s3, kCoral},
        };
        for (int i = 0; i < 4; ++i) {
            const cv::Rect kr(1292 + i * 156, 64, 148, 88);
            drawCardFrame(canvas, kr, kBgCard, kBorder);
            cv::rectangle(canvas, cv::Rect(kr.x, kr.y, kr.width, 3), cards[i].col, cv::FILLED);
            cv::putText(canvas, cards[i].title, {kr.x + 9, kr.y + 22}, cv::FONT_HERSHEY_SIMPLEX,
                        0.39, kTextMuted, 1, cv::LINE_AA);
            cv::putText(canvas, cards[i].val, {kr.x + 9, kr.y + 53}, cv::FONT_HERSHEY_SIMPLEX,
                        0.66, cards[i].col, 2, cv::LINE_AA);
            cv::putText(canvas, cards[i].sub, {kr.x + 9, kr.y + 77}, cv::FONT_HERSHEY_SIMPLEX,
                        0.36, kTextMain, 1, cv::LINE_AA);
        }
    }

    const auto xMap = [&](int i, int px0, int px1) -> int {
        const int off = window_frames_ - static_cast<int>(hist_.size());
        const double t = static_cast<double>(off + i) / std::max(1, window_frames_ - 1);
        return px0 + cvRound(t * (px1 - px0));
    };
    const auto drawXAxisTicks = [&](int px0, int px1, int y_label) {
        const double win_s = window_frames_ / fps_;
        char l0[16], l1[16];
        std::snprintf(l0, sizeof(l0), "-%.1fs", win_s);
        std::snprintf(l1, sizeof(l1), "-%.1fs", 0.5 * win_s);
        cv::putText(canvas, l0, {px0, y_label}, cv::FONT_HERSHEY_SIMPLEX, 0.36, kTextMuted, 1,
                    cv::LINE_AA);
        cv::putText(canvas, l1, {(px0 + px1) / 2 - 14, y_label}, cv::FONT_HERSHEY_SIMPLEX, 0.36,
                    kTextMuted, 1, cv::LINE_AA);
        cv::putText(canvas, "now", {px1 - 24, y_label}, cv::FONT_HERSHEY_SIMPLEX, 0.36,
                    kTextMuted, 1, cv::LINE_AA);
    };

    // ----------------------------------------- 5. Chart 1: Time Latency L(t)
    {
        const cv::Rect cr(1292, 162, 616, 212);
        drawCardFrame(canvas, cr);
        cv::putText(canvas, "1. LATENCY L(t) [ms] (FAST)", {cr.x + 12, cr.y + 19},
                    cv::FONT_HERSHEY_SIMPLEX, 0.46, kTextMain, 1, cv::LINE_AA);
        char rbuf[64];
        std::snprintf(rbuf, sizeof(rbuf), "Avg %.2f | Det %.2f | P+E %.2f", avg_ms, s.det_ms,
                      s.pnp_ms + s.ekf_ms);
        int base = 0;
        const cv::Size rsz = cv::getTextSize(rbuf, cv::FONT_HERSHEY_SIMPLEX, 0.37, 1, &base);
        cv::putText(canvas, rbuf, {cr.x + cr.width - 12 - rsz.width, cr.y + 19},
                    cv::FONT_HERSHEY_SIMPLEX, 0.37, kCyan, 1, cv::LINE_AA);

        const int px0 = cr.x + 42, px1 = cr.x + cr.width - 12;
        const int py0 = cr.y + 42, py1 = cr.y + cr.height - 20;
        cv::putText(canvas, "Total(ms)", {px0, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34, kCyan, 1,
                    cv::LINE_AA);
        cv::putText(canvas, "PnP+EKF", {px0 + 66, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34,
                    kViolet, 1, cv::LINE_AA);
        cv::putText(canvas, "Avg", {px0 + 126, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34, kEmerald,
                    1, cv::LINE_AA);
        cv::putText(canvas, "21.1ms Budget", {px0 + 162, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34,
                    kCoral, 1, cv::LINE_AA);

        const cv::Rect plot_r(px0, py0, px1 - px0, py1 - py0);
        const double max_log = std::log1p(24.0);
        const auto yLat = [&](double ms) -> int {
            const double u = std::clamp(std::log1p(std::max(0.0, ms)) / max_log, 0.0, 1.0);
            return py1 - cvRound(u * (py1 - py0));
        };

        for (double tk : {0.0, 1.0, 2.0, 5.0, 10.0, 21.0}) {
            const int yy = yLat(tk);
            cv::line(canvas, {px0, yy}, {px1, yy}, kGrid, 1);
            char lbl[16];
            std::snprintf(lbl, sizeof(lbl), "%.0f", tk);
            cv::putText(canvas, lbl, {cr.x + 10, yy + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.35,
                        kTextMuted, 1, cv::LINE_AA);
        }
        const int y_budget = yLat(budget_ms);
        drawDashedHLine(canvas, px0, px1, y_budget, kCoral);
        {
            char blbl[32];
            std::snprintf(blbl, sizeof(blbl), "%.1fms Budget", budget_ms);
            int bbase = 0;
            const cv::Size bsz = cv::getTextSize(blbl, cv::FONT_HERSHEY_SIMPLEX, 0.34, 1, &bbase);
            cv::rectangle(canvas, cv::Rect(px0 + 4, y_budget + 2, bsz.width + 6, bsz.height + 5),
                          kBgPanel, cv::FILLED);
            cv::putText(canvas, blbl, {px0 + 7, y_budget + bsz.height + 4},
                        cv::FONT_HERSHEY_SIMPLEX, 0.34, kCoral, 1, cv::LINE_AA);
        }

        const int y_avg = yLat(avg_ms);
        drawDashedHLine(canvas, px0, px1, y_avg, kEmerald, 5, 5);

        if (hist_.size() >= 2) {
            std::vector<cv::Point> total_pts, pe_pts;
            total_pts.reserve(hist_.size());
            pe_pts.reserve(hist_.size());
            for (int i = 0; i < static_cast<int>(hist_.size()); ++i) {
                const int xx = xMap(i, px0, px1);
                total_pts.emplace_back(xx, yLat(hist_[i].algo_ms));
                pe_pts.emplace_back(xx, yLat(hist_[i].pnp_ms + hist_[i].ekf_ms));
            }
            for (std::size_t i = 1; i < total_pts.size(); ++i) {
                std::vector<cv::Point> trap{
                    {total_pts[i - 1].x, py1}, total_pts[i - 1], total_pts[i], {total_pts[i].x, py1}};
                blendFillPoly(canvas, trap, kCyan, 0.16, plot_r);
            }
            cv::polylines(canvas, total_pts, false, kCyan, 2, cv::LINE_AA);
            cv::polylines(canvas, pe_pts, false, kViolet, 1, cv::LINE_AA);
        }
        cv::rectangle(canvas, plot_r, kBorder, 1);
        drawXAxisTicks(px0, px1, cr.y + cr.height - 6);
    }

    // ----------------------------------------- 6. Chart 2: 3D Depth Fitting
    {
        const cv::Rect cr(1292, 384, 616, 216);
        drawCardFrame(canvas, cr);
        cv::putText(canvas, "2. 3D DEPTH FIT: RAW PnP vs EKF (ACCURATE)", {cr.x + 12, cr.y + 19},
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, kTextMain, 1, cv::LINE_AA);
        char rbuf[48];
        std::snprintf(rbuf, sizeof(rbuf), "R2=%.3f | Res=%.1fcm", ekf_r2, last_fit_res_cm_);
        int base = 0;
        const cv::Size rsz = cv::getTextSize(rbuf, cv::FONT_HERSHEY_SIMPLEX, 0.37, 1, &base);
        cv::putText(canvas, rbuf, {cr.x + cr.width - 12 - rsz.width, cr.y + 19},
                    cv::FONT_HERSHEY_SIMPLEX, 0.37, kEmerald, 1, cv::LINE_AA);

        const int px0 = cr.x + 48, px1 = cr.x + cr.width - 12;
        const int py0 = cr.y + 42, py1 = cr.y + cr.height - 20;
        cv::putText(canvas, "Raw PnP [m]", {px0, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34, kCyan,
                    1, cv::LINE_AA);
        cv::putText(canvas, "EKF Fit [m]", {px0 + 82, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34,
                    kEmerald, 1, cv::LINE_AA);
        const cv::Rect plot_r(px0, py0, px1 - px0, py1 - py0);

        double d_min = 1e9, d_max = -1e9;
        for (const auto& h : hist_) {
            if (h.has_obs && h.obs_dist > 0.05) {
                d_min = std::min(d_min, h.obs_dist);
                d_max = std::max(d_max, h.obs_dist);
            }
            if (h.has_ekf && h.ekf_dist > 0.05) {
                d_min = std::min(d_min, h.ekf_dist);
                d_max = std::max(d_max, h.ekf_dist);
            }
        }
        if (d_min > d_max) {
            d_min = 0.4;
            d_max = 1.0;
        } else {
            const double pad = std::max(0.05, 0.12 * (d_max - d_min));
            d_min = std::max(0.1, d_min - pad);
            d_max += pad;
            if (d_max - d_min < 0.25) {
                const double mid = 0.5 * (d_min + d_max);
                d_min = std::max(0.1, mid - 0.125);
                d_max = d_min + 0.25;
            }
        }
        const auto yDist = [&](double d) -> int {
            const double u = std::clamp((d - d_min) / std::max(1e-6, d_max - d_min), 0.0, 1.0);
            return py1 - cvRound(u * (py1 - py0));
        };
        for (int ti = 0; ti <= 3; ++ti) {
            const double dv = d_min + (d_max - d_min) * ti / 3.0;
            const int yy = yDist(dv);
            cv::line(canvas, {px0, yy}, {px1, yy}, kGrid, 1);
            char lbl[16];
            std::snprintf(lbl, sizeof(lbl), "%.2f", dv);
            cv::putText(canvas, lbl, {cr.x + 6, yy + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.35,
                        kTextMuted, 1, cv::LINE_AA);
        }

        // Draw raw PnP points and continuous EKF fitted segments.
        std::vector<cv::Point> obs_seg, ekf_seg;
        for (int i = 0; i < static_cast<int>(hist_.size()); ++i) {
            const int xx = xMap(i, px0, px1);
            if (hist_[i].has_obs && hist_[i].obs_dist > 0.05) {
                const cv::Point pt(xx, yDist(hist_[i].obs_dist));
                obs_seg.push_back(pt);
            } else {
                if (obs_seg.size() >= 2) cv::polylines(canvas, obs_seg, false, kCyan, 1, cv::LINE_AA);
                obs_seg.clear();
            }
            if (hist_[i].has_ekf && hist_[i].ekf_dist > 0.05) {
                ekf_seg.emplace_back(xx, yDist(hist_[i].ekf_dist));
            } else {
                if (ekf_seg.size() >= 2)
                    cv::polylines(canvas, ekf_seg, false, kEmerald, 2, cv::LINE_AA);
                ekf_seg.clear();
            }
        }
        if (obs_seg.size() >= 2) cv::polylines(canvas, obs_seg, false, kCyan, 1, cv::LINE_AA);
        if (ekf_seg.size() >= 2) cv::polylines(canvas, ekf_seg, false, kEmerald, 2, cv::LINE_AA);
        for (int i = 0; i < static_cast<int>(hist_.size()); ++i) {
            if (hist_[i].has_obs && hist_[i].obs_dist > 0.05) {
                cv::circle(canvas, {xMap(i, px0, px1), yDist(hist_[i].obs_dist)}, 2, kCyan,
                           cv::FILLED, cv::LINE_AA);
            }
        }
        cv::rectangle(canvas, plot_r, kBorder, 1);
        drawXAxisTicks(px0, px1, cr.y + cr.height - 6);
    }

    // ----------------------------- 7. Chart 3: 150ms Delay Compensation Fit
    {
        const cv::Rect cr(1292, 610, 616, 222);
        drawCardFrame(canvas, cr);
        char hbuf[64], rbuf[48];
        std::snprintf(hbuf, sizeof(hbuf), "3. %.0fms LEAD FIT: ACTUAL vs PRED(t-%.0fms)", lead_ms_,
                      lead_ms_);
        cv::putText(canvas, hbuf, {cr.x + 12, cr.y + 19}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                    kTextMain, 1, cv::LINE_AA);
        std::snprintf(rbuf, sizeof(rbuf), "Corr=%.2f | Err=%.1fcm", lead_corr, s.lead_rmse_cm);
        int base = 0;
        const cv::Size rsz = cv::getTextSize(rbuf, cv::FONT_HERSHEY_SIMPLEX, 0.37, 1, &base);
        cv::putText(canvas, rbuf, {cr.x + cr.width - 12 - rsz.width, cr.y + 19},
                    cv::FONT_HERSHEY_SIMPLEX, 0.37, kCoral, 1, cv::LINE_AA);

        const int px0 = cr.x + 48, px1 = cr.x + cr.width - 12;
        const int py0 = cr.y + 42, py1 = cr.y + cr.height - 20;
        cv::putText(canvas, "Actual u(t) [px]", {px0, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34,
                    kCyan, 1, cv::LINE_AA);
        cv::putText(canvas, "Pred(t-150ms) [px]", {px0 + 114, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX,
                    0.34, kCoral, 1, cv::LINE_AA);
        const cv::Rect plot_r(px0, py0, px1 - px0, py1 - py0);

        double u_min = 1e9, u_max = -1e9;
        for (const auto& h : hist_) {
            if (h.has_obs && std::isfinite(h.obs_px.x)) {
                u_min = std::min(u_min, h.obs_px.x);
                u_max = std::max(u_max, h.obs_px.x);
            }
            if (h.has_lead_match && std::isfinite(h.pred_px_150ms.x)) {
                u_min = std::min(u_min, h.pred_px_150ms.x);
                u_max = std::max(u_max, h.pred_px_150ms.x);
            }
        }
        if (u_min > u_max) {
            u_min = 420.0;
            u_max = 1020.0;
        } else {
            const double pad = std::max(45.0, 0.12 * (u_max - u_min));
            u_min = std::max(0.0, u_min - pad);
            u_max = std::min(1440.0, u_max + pad);
            if (u_max - u_min < 260.0) {
                const double mid = 0.5 * (u_min + u_max);
                u_min = std::max(0.0, mid - 130.0);
                u_max = std::min(1440.0, u_min + 260.0);
            }
        }
        const auto yU = [&](double u) -> int {
            const double r = std::clamp((u - u_min) / std::max(1.0, u_max - u_min), 0.0, 1.0);
            return py1 - cvRound(r * (py1 - py0));
        };
        for (int ti = 0; ti <= 3; ++ti) {
            const double uv = u_min + (u_max - u_min) * ti / 3.0;
            const int yy = yU(uv);
            cv::line(canvas, {px0, yy}, {px1, yy}, kGrid, 1);
            char lbl[16];
            std::snprintf(lbl, sizeof(lbl), "%.0f", uv);
            cv::putText(canvas, lbl, {cr.x + 8, yy + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.35,
                        kTextMuted, 1, cv::LINE_AA);
        }

        // Translucent error band where both actual and 150ms-ago pred exist
        for (int i = 1; i < static_cast<int>(hist_.size()); ++i) {
            const auto& a = hist_[i - 1];
            const auto& b = hist_[i];
            if (a.has_obs && a.has_lead_match && b.has_obs && b.has_lead_match) {
                const int x0 = xMap(i - 1, px0, px1), x1 = xMap(i, px0, px1);
                std::vector<cv::Point> band{
                    {x0, yU(a.obs_px.x)},
                    {x1, yU(b.obs_px.x)},
                    {x1, yU(b.pred_px_150ms.x)},
                    {x0, yU(a.pred_px_150ms.x)},
                };
                blendFillPoly(canvas, band, kCoral, 0.16, plot_r);
            }
        }

        std::vector<cv::Point> act_seg, prd_seg;
        for (int i = 0; i < static_cast<int>(hist_.size()); ++i) {
            const int xx = xMap(i, px0, px1);
            if (hist_[i].has_obs && std::isfinite(hist_[i].obs_px.x)) {
                act_seg.emplace_back(xx, yU(hist_[i].obs_px.x));
            } else {
                if (act_seg.size() >= 2)
                    cv::polylines(canvas, act_seg, false, kCyan, 2, cv::LINE_AA);
                act_seg.clear();
            }
            if (hist_[i].has_lead_match && std::isfinite(hist_[i].pred_px_150ms.x)) {
                prd_seg.emplace_back(xx, yU(hist_[i].pred_px_150ms.x));
            } else {
                if (prd_seg.size() >= 2)
                    cv::polylines(canvas, prd_seg, false, kCoral, 2, cv::LINE_AA);
                prd_seg.clear();
            }
        }
        if (act_seg.size() >= 2) cv::polylines(canvas, act_seg, false, kCyan, 2, cv::LINE_AA);
        if (prd_seg.size() >= 2) cv::polylines(canvas, prd_seg, false, kCoral, 2, cv::LINE_AA);

        cv::rectangle(canvas, plot_r, kBorder, 1);
        drawXAxisTicks(px0, px1, cr.y + cr.height - 6);
    }

    // --------------------- 8. Chart 4: 3D Fit Residual, Lead Error & Confidence
    {
        const cv::Rect cr(1292, 842, 616, 228);
        drawCardFrame(canvas, cr);
        cv::putText(canvas, "4. 3D FIT RESIDUAL, LEAD ERROR & CONF", {cr.x + 12, cr.y + 19},
                    cv::FONT_HERSHEY_SIMPLEX, 0.44, kTextMain, 1, cv::LINE_AA);
        char rbuf[64];
        std::snprintf(rbuf, sizeof(rbuf), "Res %.1fcm | Lead %.1fcm | Conf %.0f%%", last_fit_res_cm_,
                      last_lead_err_cm_, last_conf_ * 100.0);
        int base = 0;
        const cv::Size rsz = cv::getTextSize(rbuf, cv::FONT_HERSHEY_SIMPLEX, 0.36, 1, &base);
        cv::putText(canvas, rbuf, {cr.x + cr.width - 12 - rsz.width, cr.y + 19},
                    cv::FONT_HERSHEY_SIMPLEX, 0.36, kGold, 1, cv::LINE_AA);

        const int px0 = cr.x + 36, px1 = cr.x + cr.width - 42;
        const int py0 = cr.y + 42, py1 = cr.y + cr.height - 38;
        cv::putText(canvas, "FitRes(cm)", {px0, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34,
                    kEmerald, 1, cv::LINE_AA);
        cv::putText(canvas, "LeadErr(cm)", {px0 + 74, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34,
                    kGold, 1, cv::LINE_AA);
        cv::putText(canvas, "Conf(%)", {px0 + 158, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34,
                    kViolet, 1, cv::LINE_AA);
        cv::putText(canvas, "Mode Strip", {px0 + 216, cr.y + 35}, cv::FONT_HERSHEY_SIMPLEX, 0.34,
                    kTextMuted, 1, cv::LINE_AA);
        const cv::Rect plot_r(px0, py0, px1 - px0, py1 - py0);

        const auto yCm = [&](double v) -> int {
            const double u = std::clamp(v / 20.0, 0.0, 1.0);
            return py1 - cvRound(u * (py1 - (py0 + 2)));
        };
        const auto yConf = [&](double c) -> int {
            const double u = std::clamp(c, 0.0, 1.0);
            return py1 - cvRound(u * (py1 - (py0 + 4)));
        };

        for (int tv = 0; tv <= 20; tv += 5) {
            const int yy = yCm(tv);
            cv::line(canvas, {px0, yy}, {px1, yy}, kGrid, 1);
            char ll[8];
            std::snprintf(ll, sizeof(ll), "%d", tv);
            cv::putText(canvas, ll, {cr.x + 10, yy + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.34,
                        kTextMuted, 1, cv::LINE_AA);
        }
        for (int cp : {0, 50, 100}) {
            const int yy = yConf(cp * 0.01);
            char lr[8];
            std::snprintf(lr, sizeof(lr), "%d%%", cp);
            cv::putText(canvas, lr, {px1 + 5, yy + 4}, cv::FONT_HERSHEY_SIMPLEX, 0.33, kViolet, 1,
                        cv::LINE_AA);
        }

        std::vector<cv::Point> res_seg, ld_seg, cf_seg;
        for (int i = 0; i < static_cast<int>(hist_.size()); ++i) {
            const int xx = xMap(i, px0, px1);
            if (hist_[i].has_obs) {
                cf_seg.emplace_back(xx, yConf(hist_[i].conf));
                if (hist_[i].has_ekf) {
                    res_seg.emplace_back(xx, yCm(hist_[i].fit_res_cm));
                } else {
                    if (res_seg.size() >= 2)
                        cv::polylines(canvas, res_seg, false, kEmerald, 2, cv::LINE_AA);
                    res_seg.clear();
                }
            } else {
                if (res_seg.size() >= 2)
                    cv::polylines(canvas, res_seg, false, kEmerald, 2, cv::LINE_AA);
                if (cf_seg.size() >= 2)
                    cv::polylines(canvas, cf_seg, false, kViolet, 1, cv::LINE_AA);
                res_seg.clear();
                cf_seg.clear();
            }
            if (hist_[i].has_lead_match) {
                ld_seg.emplace_back(xx, yCm(hist_[i].lead_err_cm));
            } else {
                if (ld_seg.size() >= 2) cv::polylines(canvas, ld_seg, false, kGold, 1, cv::LINE_AA);
                ld_seg.clear();
            }
        }
        if (res_seg.size() >= 2) cv::polylines(canvas, res_seg, false, kEmerald, 2, cv::LINE_AA);
        if (cf_seg.size() >= 2) cv::polylines(canvas, cf_seg, false, kViolet, 1, cv::LINE_AA);
        if (ld_seg.size() >= 2) cv::polylines(canvas, ld_seg, false, kGold, 1, cv::LINE_AA);
        cv::rectangle(canvas, plot_r, kBorder, 1);

        // Mode strip aligned beneath plot_r
        const int my0 = cr.y + cr.height - 32, my1 = cr.y + cr.height - 20;
        cv::rectangle(canvas, cv::Rect(px0, my0, px1 - px0, my1 - my0), kSlate, cv::FILLED);
        for (int i = 0; i < static_cast<int>(hist_.size()); ++i) {
            const int x0 = xMap(i, px0, px1);
            const int x1 = (i + 1 < static_cast<int>(hist_.size())) ? xMap(i + 1, px0, px1) : px1;
            cv::rectangle(canvas, cv::Rect(x0, my0 + 1, std::max(2, x1 - x0), my1 - my0 - 2),
                          modeColor(hist_[i].mode), cv::FILLED);
        }
        cv::rectangle(canvas, cv::Rect(px0, my0, px1 - px0, my1 - my0), kBorder, 1);
        drawXAxisTicks(px0, px1, cr.y + cr.height - 6);
    }

    return canvas;
}

}  // namespace autoaim
