#include "autoaim/pose.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace autoaim {
namespace {

// camera optical (X right, Y down, Z forward) -> fixed world (x forward, y left, z up)
const cv::Matx33d kWorldFromOptical(0, 0, 1, -1, 0, 0, 0, -1, 0);

cv::Matx33d rotZ(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return {c, -s, 0, s, c, 0, 0, 0, 1};
}
cv::Matx33d rotY(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return {c, 0, s, 0, 1, 0, -s, 0, c};
}
cv::Matx33d rotX(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return {1, 0, 0, 0, c, -s, 0, s, c};
}

// Golden-section minimum of f on [a, b].
template <class F>
double goldenMin(const F& f, double a, double b, int iters) {
    const double gr = 0.6180339887498949;
    double c = b - gr * (b - a), d = a + gr * (b - a);
    double fc = f(c), fd = f(d);
    for (int it = 0; it < iters; ++it) {
        if (fc < fd) {
            b = d, d = c, fd = fc;
            c = b - gr * (b - a);
            fc = f(c);
        } else {
            a = c, c = d, fc = fd;
            d = a + gr * (b - a);
            fd = f(d);
        }
    }
    return 0.5 * (a + b);
}

}  // namespace

CameraModel::CameraModel(const CameraConfig& cfg) : R_wc_(kWorldFromOptical) {
    K_ = cfg.K();
    dist_ = cv::Mat(cfg.dist, true).reshape(1, 1);
    fx_ = K_(0, 0), fy_ = K_(1, 1), cx_ = K_(0, 2), cy_ = K_(1, 2);
    fast_projection_ = dist_.total() <= 5;
    if (fast_projection_) {
        for (int i = 0; i < static_cast<int>(dist_.total()); ++i) dc_[i] = dist_.at<double>(0, i);
    }
}

cv::Point2d CameraModel::project(const cv::Vec3d& world) const {
    const cv::Vec3d c = worldToCamera(world);
    if (fast_projection_) {
        const double X = c[0], Y = c[1], Z = c[2];
        if (std::abs(Z) < 1e-12) return {-1e9, -1e9};
        const double x = X / Z, y = Y / Z;
        const double r2 = x * x + y * y, r4 = r2 * r2, r6 = r4 * r2;
        const double radial = 1.0 + dc_[0] * r2 + dc_[1] * r4 + dc_[4] * r6;
        const double xp = x * radial + 2.0 * dc_[2] * x * y + dc_[3] * (r2 + 2.0 * x * x);
        const double yp = y * radial + dc_[2] * (r2 + 2.0 * y * y) + 2.0 * dc_[3] * x * y;
        return {fx_ * xp + cx_, fy_ * yp + cy_};
    }
    std::vector<cv::Point3d> obj{{c[0], c[1], c[2]}};
    std::vector<cv::Point2d> img;
    cv::projectPoints(obj, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), K_, dist_, img);
    return img[0];
}

cv::Matx33d armorRotation(double yaw, double pitch, double roll) {
    // roll == 0 keeps the exact yaw/pitch-only arithmetic of the original model.
    return roll == 0.0 ? rotZ(yaw) * rotY(pitch) : rotZ(yaw) * rotY(pitch) * rotX(roll);
}

PoseSolver::PoseSolver(const CameraModel& camera, const PoseConfig& cfg)
    : camera_(camera), cfg_(cfg) {
    if (!std::isfinite(cfg.max_reproj_error_px) || cfg.max_reproj_error_px < 0)
        throw std::invalid_argument("pose.max_reproj_error_px must be finite and >= 0");
}

ArmorGeometry PoseSolver::geometryFor(ArmorType type) const {
    if (type == ArmorType::LARGE) {
        return {cfg_.large_light_width, cfg_.large_light_height,
                kLargeArmor.panel_width, kLargeArmor.panel_height};
    }
    return {cfg_.small_light_width, cfg_.small_light_height,
            kSmallArmor.panel_width, kSmallArmor.panel_height};
}

std::array<cv::Vec3d, 4> PoseSolver::armorCornersFor(const cv::Vec3d& center, double yaw,
                                                     double pitch, ArmorType type, double roll) const {
    const ArmorGeometry g = geometryFor(type);
    const double hw = g.light_width / 2, hh = g.light_height / 2;
    const cv::Vec3d local[4] = {{0, hw, -hh}, {0, hw, hh}, {0, -hw, hh}, {0, -hw, -hh}};
    const cv::Matx33d R = armorRotation(yaw, pitch, roll);
    std::array<cv::Vec3d, 4> out;
    for (int i = 0; i < 4; ++i) out[i] = center + R * local[i];
    return out;
}

double PoseSolver::reprojectionError(const ArmorDetection& det, const cv::Vec3d& center, double yaw,
                                     double pitch, double roll) const {
    const auto corners = armorCornersFor(center, yaw, pitch, det.type, roll);
    double err = 0;
    for (int i = 0; i < 4; ++i) {
        const cv::Point2d p = camera_.project(corners[i]);
        const cv::Point2d d = p - cv::Point2d(det.corners[i]);
        err += std::hypot(d.x, d.y);
    }
    return err / 4.0;
}

bool PoseSolver::solve(const ArmorDetection& det, ArmorObservation& out,
                       std::optional<double> prior_yaw, double bar_bloom_scale) const {
    out = ArmorObservation{};
    const std::vector<cv::Point2f> quad(det.corners.begin(), det.corners.end());
    for (const auto& p : quad)
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    if (!cv::isContourConvex(quad) || std::abs(cv::contourArea(quad)) < 1.0) return false;

    const ArmorGeometry g = geometryFor(det.type);
    const double hw = g.light_width / 2, hh = g.light_height / 2;
    const std::vector<cv::Point3d> obj{{0, hw, -hh}, {0, hw, hh}, {0, -hw, hh}, {0, -hw, -hh}};
    const std::vector<cv::Point2d> img{cv::Point2d(det.corners[0]), cv::Point2d(det.corners[1]),
                                       cv::Point2d(det.corners[2]), cv::Point2d(det.corners[3])};

    std::vector<cv::Mat> rvecs, tvecs;
    std::vector<double> errs;
    cv::Mat rv, tv;
    int n = 0;
    try {
        n = cv::solvePnPGeneric(obj, img, camera_.K(), camera_.dist(), rvecs, tvecs, false,
                                cv::SOLVEPNP_IPPE, rv, tv, errs);
    } catch (const cv::Exception&) {
        return false;
    }
    if (n <= 0) return false;

    const double expected_pitch = cfg_.armor_pitch_deg * kPi / 180.0;
    int best = -1;
    double best_cost = 1e18;
    double best_yaw = 0;
    double best_roll = 0;
    double best_pitch = expected_pitch;
    double best_err = 1e9;
    cv::Vec3d best_t;
    for (int i = 0; i < n; ++i) {
        cv::Matx33d R_ca;
        cv::Rodrigues(rvecs[i], R_ca);
        const cv::Matx33d R_wa = camera_.R_world_cam() * R_ca;
        const double yaw = std::atan2(R_wa(1, 0), R_wa(0, 0));
        const double pitch = std::asin(std::clamp(-R_wa(2, 0), -1.0, 1.0));
        const cv::Vec3d t_c(tvecs[i].at<double>(0), tvecs[i].at<double>(1), tvecs[i].at<double>(2));
        double err = errs.size() > static_cast<std::size_t>(i) ? errs[i] : -1.0;
        if (err < 0) {
            std::vector<cv::Point2d> proj;
            cv::projectPoints(obj, rvecs[i], tvecs[i], camera_.K(), camera_.dist(), proj);
            double ss = 0;
            for (std::size_t j = 0; j < proj.size(); ++j)
                ss += cv::norm(proj[j] - img[j]) * cv::norm(proj[j] - img[j]);
            err = std::sqrt(ss / proj.size());
        }
        bool physical = std::isfinite(yaw) && std::isfinite(pitch) && std::isfinite(err);
        for (const auto& p : obj) {
            const cv::Vec3d c = R_ca * cv::Vec3d(p.x, p.y, p.z) + t_c;
            for (double v : c.val) physical = physical && std::isfinite(v);
            physical = physical && c[2] > 0;
        }
        if (!physical) continue;
        const cv::Vec3d t_w = camera_.cameraToWorld(t_c);
        double cost = err + 2.0 * std::abs(pitch - expected_pitch);
        if (det.single_light) {
            const int expected_sign = (det.left.length >= det.right.length) ? +1 : -1;
            const double los_c = std::atan2(t_w[1], t_w[0]);
            if (expected_sign * wrapAngle(yaw - los_c) < -0.05) cost += 10.0;
        }
        if (prior_yaw.has_value() && cfg_.yaw_prior_weight > 0.0) {
            cost += cfg_.yaw_prior_weight * std::abs(wrapAngle(yaw - *prior_yaw));
        }
        if (cost < best_cost) {
            best_cost = cost;
            best = i;
            best_yaw = yaw;
            best_roll = std::atan2(R_wa(2, 1), R_wa(2, 2));  // in-plane tilt of this IPPE solution
            best_pitch = pitch;
            best_err = err;
            best_t = t_w;
        }
    }
    if (best < 0) return false;

    if (det.single_light) {
        // Single-light depth comes from the physically observed near light bar
        // height + 2L-calibrated bloom scale, EXCEPT on steep-pitch 1L+D plates
        // (plate_ratio > 3.2) where bar height is pitch-foreshortened while
        // horizontal width is preserved so IPPE 2D depth is accurate.
        const double real_h = std::max<double>(det.left.length, det.right.length);
        const double sep = cv::norm(det.right.center - det.left.center);
        const double plate_ratio = sep / std::max(1.0, real_h);
        const double bar_dist = std::clamp(
            camera_.fy() * g.light_height * std::cos(expected_pitch) * bar_bloom_scale /
                std::max(4.0, real_h),
            0.15, 25.0);
        const double cur_d = cv::norm(best_t);
        if (cur_d > 1e-3 && !(plate_ratio > 3.2 && cur_d < 0.85 * bar_dist)) {
            best_t *= (bar_dist / cur_d);
        }
    } else if (cfg_.clipped_bar_depth_guard && !det.digit_only) {
        // If one bar is partially clipped or occluded, max_h/min_h exceeds the
        // physically possible foreshortening ratio and IPPE pushes depth away.
        const double max_h = std::max<double>(det.left.length, det.right.length);
        const double min_h = std::min<double>(det.left.length, det.right.length);
        const double avg_h = 0.5 * (max_h + min_h);
        const double plate_ratio =
            (cv::norm(det.right.center - det.left.center) +
             0.5 * (det.left.width + det.right.width)) /
            std::max(1.0, avg_h);
        const double d_bar = std::clamp(
            camera_.fy() * g.light_height * std::cos(expected_pitch) * bar_bloom_scale /
                std::max(4.0, max_h),
            0.15, 25.0);
        const double phys_r =
            (d_bar + 0.5 * g.light_width) / std::max(0.2, d_bar - 0.5 * g.light_width);
        const double cur_d = cv::norm(best_t);
        if (plate_ratio < 3.0 && min_h > 1.0 && (max_h / min_h) > 1.08 * phys_r &&
            cur_d > 1.12 * d_bar && cur_d > 1e-3) {
            best_t *= (d_bar / cur_d);
        }
    }

    out.det = det;
    out.position = best_t;
    out.distance = cv::norm(best_t);
    out.yaw = best_yaw;

    const double sl_plate_ratio =
        cv::norm(det.right.center - det.left.center) /
        std::max<double>(1.0, std::max(det.left.length, det.right.length));
    const double solve_pitch =
        ((!det.single_light || sl_plate_ratio > 3.2) && best_err < 6.0 &&
         std::abs(best_pitch - expected_pitch) > 20.0 * kPi / 180.0)
            ? best_pitch
            : expected_pitch;

    // Roll starts from the IPPE solution (the in-plane angle is the best-observed one) and is
    // refined after the yaw search; with estimate_roll off the model stays yaw/pitch-only.
    double roll = (cfg_.estimate_roll && std::isfinite(best_roll)) ? best_roll : 0.0;
    if (cfg_.optimize_yaw) {
        const double los = std::atan2(best_t[1], best_t[0]);
        const double range = cfg_.yaw_search_range_deg * kPi / 180.0;
        const double step = 2.0 * kPi / 180.0;
        const auto evalYaw = [&](double y) {
            double e = reprojectionError(det, best_t, y, solve_pitch, roll);
            if (prior_yaw.has_value() && cfg_.yaw_prior_weight > 0.0) {
                const double dy = wrapAngle(y - *prior_yaw);
                e += cfg_.yaw_prior_weight * dy * dy;
            }
            return e;
        };
        const int expected_sign = (det.left.length >= det.right.length) ? +1 : -1;
        const double lo_dy = det.single_light ? ((expected_sign > 0) ? 0.0 : -range) : -range;
        const double hi_dy = det.single_light ? ((expected_sign > 0) ? range : 0.0) : range;
        double y_best = los + std::clamp(wrapAngle(best_yaw - los), lo_dy, hi_dy), e_best = 1e18;
        for (double dy = lo_dy; dy <= hi_dy + 1e-9; dy += step) {
            const double e = evalYaw(los + dy);
            if (e < e_best) e_best = e, y_best = los + dy;
        }
        const double y_lo = los + lo_dy, y_hi = los + hi_dy;
        double yaw = goldenMin(evalYaw, std::max(y_lo, y_best - step), std::min(y_hi, y_best + step), 16);
        if (cfg_.estimate_roll) {
            // Refine roll within +/-11.5 deg with yaw fixed, then yaw once more with that roll.
            const auto evalRoll = [&](double r) { return reprojectionError(det, best_t, yaw, solve_pitch, r); };
            roll = goldenMin(evalRoll, roll - 0.2, roll + 0.2, 20);
            yaw = goldenMin(evalYaw, std::max(y_lo, yaw - step), std::min(y_hi, yaw + step), 16);
        }
        out.yaw = wrapAngle(yaw);
    }

    if (cfg_.yaw_gain != 1.0) {
        const double los = std::atan2(best_t[1], best_t[0]);
        out.yaw = wrapAngle(los + cfg_.yaw_gain * wrapAngle(out.yaw - los));
    }

    out.roll = wrapAngle(roll);
    out.reproj_error = reprojectionError(det, best_t, out.yaw, solve_pitch, roll);
    for (double v : out.position.val)
        if (!std::isfinite(v)) return false;
    if (!std::isfinite(out.yaw) || !std::isfinite(out.reproj_error) || !std::isfinite(out.distance))
        return false;
    for (const auto& p : armorCornersFor(best_t, out.yaw, solve_pitch, det.type, roll))
        if (!(camera_.worldToCamera(p)[2] > 0)) return false;
    if (!(out.distance > 0.10 && out.distance < 30.0)) return false;
    if (cfg_.max_reproj_error_px > 0 && out.reproj_error > cfg_.max_reproj_error_px) return false;

    const cv::Point2d center_px(camera_.K()(0, 2), camera_.K()(1, 2));
    out.image_center_dist = cv::norm(cv::Point2d(det.center) - center_px);
    return true;
}

std::vector<ArmorObservation> PoseSolver::solveAll(const std::vector<ArmorDetection>& dets,
                                                   std::optional<double> prior_yaw,
                                                   double bar_bloom_scale) const {
    std::vector<ArmorObservation> solved(dets.size());
    std::vector<char> ok(dets.size(), 0);
    cv::parallel_for_(cv::Range(0, static_cast<int>(dets.size())), [&](const cv::Range& range) {
        for (int i = range.start; i < range.end; ++i) {
            if (solve(dets[i], solved[i], prior_yaw, bar_bloom_scale)) ok[i] = 1;
        }
    });
    std::vector<ArmorObservation> out;
    out.reserve(dets.size());
    for (std::size_t i = 0; i < dets.size(); ++i)
        if (ok[i]) out.push_back(solved[i]);
    return out;
}

}  // namespace autoaim
