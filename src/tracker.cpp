#include "autoaim/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace autoaim {

const char* toString(TrackState s) {
    switch (s) {
        case TrackState::LOST: return "LOST";
        case TrackState::DETECTING: return "DETECTING";
        case TrackState::TRACKING: return "TRACKING";
        case TrackState::TEMP_LOST: return "TEMP_LOST";
    }
    return "?";
}

namespace {

int chooseInitialTarget(const std::vector<ArmorObservation>& armors) {
    int best = -1;
    double best_d = std::numeric_limits<double>::max();
    for (int i = 0; i < static_cast<int>(armors.size()); ++i)
        if (armors[i].image_center_dist < best_d) best_d = armors[i].image_center_dist, best = i;
    return best;
}

// Anisotropic position covariance: tight across the viewing ray, loose along it.
cv::Matx33d positionNoise(const ArmorObservation& obs, double fx, double px) {
    const double d = std::max(obs.distance, 0.3);
    const cv::Vec3d u = obs.position / d;
    const double bar_px = std::max(4.0, 0.5 * (obs.det.left.length + obs.det.right.length));
    const double s_lat = std::max(d * px / fx, 0.002 * d);
    const double s_dep = d * px / bar_px;
    cv::Matx33d R = cv::Matx33d::eye() * (s_lat * s_lat);
    const double extra = std::max(0.0, s_dep * s_dep - s_lat * s_lat);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) R(i, j) += extra * u[i] * u[j];
    return R;
}

template <int M>
void addWhiteNoiseAccel(cv::Matx<double, M, M>& Q, int i, double q, double dt) {
    Q(i, i) += q * dt * dt * dt / 3.0;
    Q(i, i + 1) += q * dt * dt / 2.0;
    Q(i + 1, i) += q * dt * dt / 2.0;
    Q(i + 1, i + 1) += q * dt;
}

// Singer exponentially-correlated acceleration factors for [pos, vel, acc].
void singerFactors(double dt, double tau, double& f_xa, double& f_va, double& f_aa) {
    if (dt <= 0.0) {
        f_xa = f_va = 0.0;
        f_aa = 1.0;
        return;
    }
    if (tau <= 0.0) {
        f_xa = 0.5 * dt * dt;
        f_va = dt;
        f_aa = 1.0;
        return;
    }
    const double u = dt / tau;
    if (u < 1e-3) {
        f_aa = 1.0 - u + 0.5 * u * u;
        f_va = dt * (1.0 - 0.5 * u + u * u / 6.0);
        f_xa = 0.5 * dt * dt * (1.0 - u / 3.0 + u * u / 12.0);
    } else {
        f_aa = std::exp(-u);
        f_va = tau * (1.0 - f_aa);
        f_xa = tau * tau * (u - 1.0 + f_aa);
    }
}

template <int M>
void addSingerAccelNoise(cv::Matx<double, M, M>& Q, int ip, int iv, int ia, double q_acc,
                         double dt, double tau) {
    if (dt <= 0.0 || q_acc <= 0.0) return;
    // 3-point Simpson integration of G(s) * G(s)^T * q_acc over [0, dt].
    // Positive quadrature weights ensure symmetric positive semi-definiteness.
    const double s_pts[3] = {0.0, 0.5 * dt, dt};
    const double w_pts[3] = {dt / 6.0, 4.0 * dt / 6.0, dt / 6.0};
    const int idx[3] = {ip, iv, ia};
    for (int m = 0; m < 3; ++m) {
        double g[3];
        singerFactors(s_pts[m], tau, g[0], g[1], g[2]);
        const double wq = w_pts[m] * q_acc;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) Q(idx[r], idx[c]) += wq * g[r] * g[c];
    }
}

}  // namespace

// ============================================================ RobotTracker

RobotTracker::RobotTracker(const TrackerConfig& cfg, const CameraModel& camera)
    : cfg_(cfg), camera_(camera) {}

double RobotTracker::armorRadius(const Vec& x, int k) const {
    if (cfg_.armors_num == 1) return 0.0;
    if (cfg_.armors_num == 4 && (k % 2) != 0) return x[R2];
    return x[R1];
}

double RobotTracker::armorYaw(const Vec& x, int k) const {
    return x[YAW] + 2.0 * kPi * k / cfg_.armors_num;
}

cv::Vec3d RobotTracker::armorPosition(const Vec& x, int k) const {
    const double phi = armorYaw(x, k), r = armorRadius(x, k);
    const double dz = (cfg_.armors_num == 4 && (k % 2) != 0) ? x[DZ] : 0.0;
    return {x[XC] - r * std::cos(phi), x[YC] - r * std::sin(phi), x[ZC] + dz};
}

int RobotTracker::bestArmorIndex(const Vec& x) const {
    if (cfg_.armors_num <= 1) return 0;
    int best_k = 0;
    double best_ang = 1e9;
    for (int k = 0; k < cfg_.armors_num; ++k) {
        const cv::Vec3d p = armorPosition(x, k);
        const double los = std::atan2(p[1], p[0]);
        const double ang = std::abs(wrapAngle(armorYaw(x, k) - los));
        if (ang < best_ang) {
            best_ang = ang;
            best_k = k;
        }
    }
    return best_k;
}

std::optional<double> RobotTracker::predictYawPrior(double t) const {
    if (!active()) return std::nullopt;
    const Vec xp = predict(t);
    return wrapAngle(armorYaw(xp, bestArmorIndex(xp)));
}

cv::Rect RobotTracker::predictRoi(double t, const cv::Size& frame_size,
                                  const DetectorConfig& det_cfg, const PoseSolver& pose) const {
    if (!det_cfg.roi_enable || state_ != TrackState::TRACKING || unmatched_run_ > 0 ||
        frame_size.width <= 0 || frame_size.height <= 0) {
        return {};
    }
    const Vec xp = predict(t);
    const int k = bestArmorIndex(xp);
    const cv::Vec3d center = armorPosition(xp, k);
    if (!camera_.inFront(center)) return {};

    const auto corners =
        pose.armorCornersFor(center, armorYaw(xp, k), pose.armorPitchRad(), armor_type);
    double minx = 1e18, miny = 1e18, maxx = -1e18, maxy = -1e18;
    for (const auto& c : corners) {
        if (!camera_.inFront(c)) return {};
        const cv::Point2d uv = camera_.project(c);
        if (!std::isfinite(uv.x) || !std::isfinite(uv.y)) return {};
        minx = std::min(minx, uv.x);
        miny = std::min(miny, uv.y);
        maxx = std::max(maxx, uv.x);
        maxy = std::max(maxy, uv.y);
    }
    const cv::Point2d uc = camera_.project(center);
    if (!std::isfinite(uc.x) || !std::isfinite(uc.y)) return {};

    const auto g = pose.geometryFor(armor_type);
    const double dist = std::max(0.5, cv::norm(center));
    const double min_plate_w = 0.75 * camera_.fx() * g.light_width / dist;
    const double w = std::max({12.0, maxx - minx, min_plate_w});
    const double h = std::max(12.0, maxy - miny);
    const double speed_px_s = std::hypot(xp[VXC], xp[VYC]) * camera_.fx() / dist;
    const int vpad = std::min(det_cfg.roi_vel_pad_px,
                              static_cast<int>(std::ceil(speed_px_s * 0.05)));

    const double rw = std::max<double>(det_cfg.roi_min_size, w * det_cfg.roi_scale_w) + 2.0 * vpad;
    const double rh = std::max<double>(det_cfg.roi_min_size, h * det_cfg.roi_scale_h) + 2.0 * vpad;

    const cv::Rect raw(cvRound(uc.x - 0.5 * rw), cvRound(uc.y - 0.5 * rh),
                       cvRound(rw), cvRound(rh));
    const cv::Rect clipped = raw & cv::Rect(0, 0, frame_size.width, frame_size.height);
    if (clipped.width < 64 || clipped.height < 64) return {};
    return clipped;
}

// Output prediction (lead aiming, ROI and yaw prior). Unlike transition(), which propagates
// the filter itself with an undamped constant-velocity model, the CV branch here damps the
// velocity while the perpendicular-acceleration EMA says the target is manoeuvring, so the
// aim point does not overshoot on stop-and-reverse; the filter state is never damped.
RobotTracker::Vec RobotTracker::predict(double t) const {
    Vec x = x_;
    const double dt = t - stamp_;
    if (dt <= 0.0) return x;
    if (cfg_.singer_tau > 0) {
        const double a = std::exp(-dt / cfg_.singer_tau);
        const double b = cfg_.singer_tau * (1.0 - a);
        x[XC] += x[VXC] * b;
        x[YC] += x[VYC] * b;
        x[ZC] += x[VZC] * b;
        x[VXC] *= a;
        x[VYC] *= a;
        x[VZC] *= a;
    } else if (cfg_.ca_model <= 0 && cfg_.manoeuvre_damp_gain > 0) {
        const double tau_inv = std::min(
            cfg_.manoeuvre_max_tau_inv,
            cfg_.manoeuvre_damp_gain *
                std::max(0.0, accel_perp_ema_ - cfg_.manoeuvre_accel_deadzone));
        if (tau_inv > 1e-3) {
            const double a = std::exp(-dt * tau_inv);
            const double b = (1.0 - a) / tau_inv;
            x[XC] += x[VXC] * b;
            x[YC] += x[VYC] * b;
            x[ZC] += x[VZC] * b;
            x[VXC] *= a;
            x[VYC] *= a;
            x[VZC] *= a;
        } else {
            x[XC] += x[VXC] * dt;
            x[YC] += x[VYC] * dt;
            x[ZC] += x[VZC] * dt;
        }
    } else {
        x[XC] += x[VXC] * dt;
        x[YC] += x[VYC] * dt;
        x[ZC] += x[VZC] * dt;
    }
    if (cfg_.ca_model > 0) {
        double f_xa = 0.0, f_va = 0.0, f_aa = 1.0;
        singerFactors(dt, cfg_.acc_tau, f_xa, f_va, f_aa);
        x[XC] += f_xa * x[AXC];
        x[YC] += f_xa * x[AY];
        x[VXC] += f_va * x[AXC];
        x[VYC] += f_va * x[AY];
        x[AXC] *= f_aa;
        x[AY] *= f_aa;
    }
    if (cfg_.armors_num == 1 && cfg_.yaw_rate_tau > 0.0) {
        const double a = std::exp(-dt / cfg_.yaw_rate_tau);
        x[YAW] += x[W] * cfg_.yaw_rate_tau * (1.0 - a);
        x[W] *= a;
    } else {
        x[YAW] += x[W] * dt;
    }
    if (cfg_.reciprocation_enable) {
        // Reciprocating motion: once an axis has reversed with a steady half-period and
        // amplitude, extrapolate it as a harmonic oscillator about the midpoint of the last two
        // turning points instead of straight ahead (a straight line overshoots every reversal).
        static constexpr int kPos[3] = {XC, YC, ZC}, kVel[3] = {VXC, VYC, VZC};
        for (int a = 0; a < 3; ++a) {
            double c = 0.0, w = 0.0;
            if (!oscillation(a, t, c, w)) continue;
            const double p = x_[kPos[a]] - c, v = x_[kVel[a]];
            const double cw = std::cos(w * dt), sw = std::sin(w * dt);
            x[kPos[a]] = c + p * cw + (v / w) * sw;
            x[kVel[a]] = -p * w * sw + v * cw;
        }
    }
    return x;
}

namespace {
// Evidence of one reading for its number: the classifier's log-odds, scaled so a read at
// confidence >= 0.999 counts 1 and one at 0.5 (a coin flip, or a number the tracker assigned
// itself) counts 0. Misreads are mostly unsure (median 0.94 against >= 0.997 for 9 in 10
// correct reads), so a run of them weighs about half as much as the same run of clean reads.
double readWeight(float confidence) {
    const double c = std::clamp(static_cast<double>(confidence), 0.5, 0.999);
    return std::log(c / (1.0 - c)) / std::log(0.999 / 0.001);
}
}  // namespace

// Label votes are seconds of reads: each matched reading adds the frame period it covers,
// weighted by readWeight().
void RobotTracker::fadeVotes(double stamp) {
    const double fade = std::pow(0.5, std::max(0.0, stamp - vote_stamp_) / cfg_.label_vote_half_life);
    vote_stamp_ = std::max(vote_stamp_, stamp);
    for (LabelVote& v : votes_) v.weight *= fade;
    votes_.erase(std::remove_if(votes_.begin(), votes_.end(), [](const LabelVote& v) { return v.weight < 1e-4; }),
                 votes_.end());
}

void RobotTracker::addVote(const ArmorDetection& det, double seconds) {
    if (!(seconds > 0.0)) return;
    const std::string id = deviceId(det);
    auto it = std::find_if(votes_.begin(), votes_.end(), [&id](const LabelVote& v) { return v.id == id; });
    if (it == votes_.end()) {
        votes_.push_back(LabelVote{id, det.number, det.type, 0.0});
        it = votes_.end() - 1;
    }
    it->weight = std::min(it->weight + seconds, cfg_.label_vote_cap);
}

// The track changes number only when another one leads the current one by label_switch_margin:
// a single misread changes nothing, and a track that started on a misread is corrected after a
// few clean reads (or at once when it inherited the votes of the track it continues).
void RobotTracker::electLabel() {
    const auto best = std::max_element(votes_.begin(), votes_.end(),
                                       [](const LabelVote& a, const LabelVote& b) { return a.weight < b.weight; });
    if (best == votes_.end() || best->id == id_) return;
    const auto cur = std::find_if(votes_.begin(), votes_.end(), [this](const LabelVote& v) { return v.id == id_; });
    const double cur_w = cur == votes_.end() ? 0.0 : cur->weight;
    if (best->weight > cur_w + cfg_.label_switch_margin) {
        id_ = best->id;
        label_ = best->number;
        armor_type = best->type;
    }
}

void RobotTracker::voteLabels(const std::vector<const ArmorDetection*>& matched, double stamp, double frame_dt) {
    fadeVotes(stamp);
    const double seconds = std::clamp(frame_dt, 0.002, 0.05);
    for (const ArmorDetection* det : matched) addVote(*det, seconds * readWeight(det->confidence));
    electLabel();
}

// Called after every matched update: a reversal is a change of the confident sign of an axis's
// filtered velocity (|v| > 5 cm/s hysteresis, so a still target does not register any).
void RobotTracker::recordReversals(double stamp) {
    constexpr double kMinSpeed = 0.05;
    static constexpr int kPos[3] = {XC, YC, ZC}, kVel[3] = {VXC, VYC, VZC};
    for (int a = 0; a < 3; ++a) {
        Reversals& r = reversals_[a];
        const double v = x_[kVel[a]];
        const int sg = v > kMinSpeed ? 1 : (v < -kMinSpeed ? -1 : 0);
        if (sg == 0) continue;
        if (r.sign != 0 && sg != r.sign) {
            if (r.n == 4) {
                std::rotate(r.t.begin(), r.t.begin() + 1, r.t.end());
                std::rotate(r.p.begin(), r.p.begin() + 1, r.p.end());
                --r.n;
            }
            r.t[r.n] = stamp;
            r.p[r.n] = x_[kPos[a]];
            ++r.n;
        }
        r.sign = sg;
    }
}

// Evidence for an ongoing oscillation on one axis at time t: three reversals whose two
// half-periods agree within 35 % and whose two swings agree within 40 %, a swing of at least
// reciprocation_min_amp, a half-period of 0.15-1.0 s, and the last reversal recent enough
// (< 1.3 half-periods ago) that the target is still reciprocating.
bool RobotTracker::oscillation(int axis, double t, double& centre, double& omega) const {
    const Reversals& r = reversals_[axis];
    if (r.n < 3) return false;
    const int k = r.n - 1;
    const double h1 = r.t[k] - r.t[k - 1], h0 = r.t[k - 1] - r.t[k - 2];
    const double a1 = std::abs(r.p[k] - r.p[k - 1]), a0 = std::abs(r.p[k - 1] - r.p[k - 2]);
    if (h0 <= 0.0 || h1 <= 0.0) return false;
    if (std::max(h0, h1) > 1.35 * std::min(h0, h1)) return false;
    if (std::min(a0, a1) < 0.6 * std::max(a0, a1) || std::min(a0, a1) < cfg_.reciprocation_min_amp)
        return false;
    const double half = 0.5 * (h0 + h1);
    if (half < 0.15 || half > 1.0 || t - r.t[k] > 1.3 * half) return false;
    centre = 0.5 * (r.p[k] + r.p[k - 1]);
    omega = kPi / half;
    return true;
}

void RobotTracker::init(const ArmorObservation& obs, double stamp) {
    const double r = (cfg_.armors_num == 1) ? 0.0 : cfg_.init_radius;
    const Vec prev = x_;
    const double gap = stamp - stamp_;
    const bool carry = cfg_.carry_velocity && gap > 0.0 && gap < 0.25 &&
                       (std::abs(prev[VXC]) + std::abs(prev[VYC]) + std::abs(prev[W]) > 1e-6);
    x_ = Vec::all(0);
    x_[XC] = obs.position[0] + r * std::cos(obs.yaw);
    x_[YC] = obs.position[1] + r * std::sin(obs.yaw);
    x_[ZC] = obs.position[2];
    x_[YAW] = obs.yaw;
    x_[R1] = r;
    x_[R2] = r;
    x_[DZ] = 0;
    if (carry) {
        x_[VXC] = 0.5 * prev[VXC];
        x_[VYC] = 0.5 * prev[VYC];
        x_[VZC] = 0.5 * prev[VZC];
        x_[W] = 0.5 * prev[W];
        if (cfg_.ca_model > 0) {
            x_[AXC] = 0.5 * prev[AXC];
            x_[AY] = 0.5 * prev[AY];
        }
    }
    const double d = obs.distance;
    const double r_p0 = (cfg_.armors_num == 1) ? 1e-3 : 0.08;
    const double dz_p0 = (cfg_.armors_num == 1) ? 1e-3 : 0.05;
    const double p0[N] = {0.05 * d, 1.0, 0.05 * d, 1.0, 0.05 * d, 1.0, 0.3, 3.0,
                          r_p0,     r_p0, dz_p0,   1.0, 1.0};
    P_ = Mat::zeros();
    for (int i = 0; i < N; ++i) P_(i, i) = p0[i] * p0[i];
    stamp_ = stamp;
    last_match_stamp_ = stamp;
    id_ = deviceId(obs.det);
    label_ = obs.det.number;
    armor_type = obs.det.type;
    color_ = obs.det.color;
    last_obs_pos_ = obs.position;
    votes_.clear();
    vote_stamp_ = stamp;
    if (cfg_.label_vote) {
        // Re-acquired where the last track was lost: same robot, so carry its votes over.
        if (!lost_votes_.empty() && obs.det.color == lost_color_ && stamp >= lost_stamp_ &&
            stamp - lost_stamp_ <= cfg_.label_memory_time &&
            cv::norm(obs.position - lost_pos_) <= cfg_.max_match_distance) {
            votes_ = lost_votes_;
            vote_stamp_ = lost_vote_stamp_;
            fadeVotes(stamp);
        }
        addVote(obs.det, 0.02 * readWeight(obs.det.confidence));  // one frame at ~50 fps
        electLabel();
    }
    state_ = TrackState::DETECTING;
    detect_count_ = 0;
    detect_since_ = stamp;
    unmatched_with_target_ = 0;
    unmatched_run_ = 0;
    nis_ema_ = 3.0;
    nis_yaw_ema_ = 1.0;
    q_scale_ = 1.0;
    q_yaw_scale_ = 1.0;
    match_hist_.clear();
    obs_scale_cur_ = 1.0;
    accel_perp_ema_ = 0.0;
    prev_v_ = {0.0, 0.0, 0.0};
    prev_v_stamp_ = -1.0;
    reversals_ = {};
}

void RobotTracker::transition(double dt, Mat& F, Mat& Q) const {
    F = Mat::eye();
    if (cfg_.singer_tau > 0) {
        // Singer: velocity decays with tau instead of holding constant.
        const double a = std::exp(-dt / cfg_.singer_tau);
        const double b = cfg_.singer_tau * (1.0 - a);
        F(XC, VXC) = F(YC, VYC) = F(ZC, VZC) = b;
        F(VXC, VXC) = F(VYC, VYC) = F(VZC, VZC) = a;
    } else {
        F(XC, VXC) = F(YC, VYC) = F(ZC, VZC) = dt;
    }
    if (cfg_.armors_num == 1 && cfg_.yaw_rate_tau > 0.0) {
        // The single plate's rate of turn is mean-reverting (a hand or chassis turning it), not a
        // spin that persists: W relaxes with yaw_rate_tau so yaw stops where the plate stops.
        // The whole-robot model (armors_num > 1) keeps W: a spinning robot keeps spinning.
        const double a = std::exp(-dt / cfg_.yaw_rate_tau);
        F(W, W) = a;
        F(YAW, W) = cfg_.yaw_rate_tau * (1.0 - a);
    } else {
        F(YAW, W) = dt;
    }
    if (cfg_.ca_model > 0) {
        double f_xa = 0.0, f_va = 0.0, f_aa = 1.0;
        singerFactors(dt, cfg_.acc_tau, f_xa, f_va, f_aa);
        F(XC, AXC) = f_xa;
        F(VXC, AXC) = f_va;
        F(AXC, AXC) = f_aa;
        F(YC, AY) = f_xa;
        F(VYC, AY) = f_va;
        F(AY, AY) = f_aa;
    }
    Q = Mat::zeros();
    // Single-plate freeze scale, maintained by update() (1 = no freeze).
    const double oscale = obs_scale_cur_;
    const double qxyz = cfg_.q_xyz * q_scale_;
    if (cfg_.ca_model > 0) {
        const double q_acc_eff = cfg_.q_acc * q_scale_ * q_scale_;
        addSingerAccelNoise(Q, XC, VXC, AXC, q_acc_eff, dt, cfg_.acc_tau);
        addSingerAccelNoise(Q, YC, VYC, AY, q_acc_eff, dt, cfg_.acc_tau);
        addWhiteNoiseAccel(Q, XC, qxyz * 0.08, dt);
        addWhiteNoiseAccel(Q, YC, qxyz * 0.08, dt);
        addWhiteNoiseAccel(Q, ZC, qxyz * cfg_.q_z_ratio, dt);
    } else {
        const double man_q =
            1.0 + 0.35 * std::max(0.0, accel_perp_ema_ - cfg_.manoeuvre_accel_deadzone);
        const double q_mult = std::max(q_scale_ * q_scale_, man_q * man_q);
        const double qxyz_eff = std::min(cfg_.q_quad_cap, cfg_.q_xyz * q_mult);
        addWhiteNoiseAccel(Q, XC, qxyz_eff, dt);
        addWhiteNoiseAccel(Q, YC, qxyz_eff, dt);
        addWhiteNoiseAccel(Q, ZC, qxyz_eff * cfg_.q_z_ratio, dt);
    }
    addWhiteNoiseAccel(Q, YAW, cfg_.q_yaw * (cfg_.q_yaw_adapt ? q_yaw_scale_ : 1.0) * oscale, dt);
    Q(YAW, YAW) += cfg_.q_yaw_walk * oscale * dt;
    if (cfg_.armors_num > 1) {
        Q(R1, R1) += cfg_.q_r * oscale * dt;
        Q(R2, R2) += cfg_.q_r * oscale * dt;
        Q(DZ, DZ) += cfg_.q_dz * oscale * dt;
    }
}

void RobotTracker::predictTo(double t) {
    const double dt = t - stamp_;
    if (dt <= 0) return;
    Mat F, Q;
    transition(dt, F, Q);
    x_ = F * x_;
    P_ = F * P_ * F.t() + Q;
    stamp_ = t;
}

RobotTracker::Mat RobotTracker::predictCovariance(double t, bool with_process_noise) const {
    const double dt = t - stamp_;
    if (dt <= 0) return P_;
    Mat F, Q;
    transition(dt, F, Q);
    return with_process_noise ? Mat(F * P_ * F.t() + Q) : Mat(F * P_ * F.t());
}

cv::Matx<double, 3, RobotTracker::N> RobotTracker::armorJacobian(const Vec& x, int k) const {
    cv::Matx<double, 3, N> H = cv::Matx<double, 3, N>::zeros();
    H(0, XC) = 1;
    H(1, YC) = 1;
    H(2, ZC) = 1;
    if (cfg_.armors_num == 1) return H;
    const double phi = armorYaw(x, k), r = armorRadius(x, k);
    const bool second = cfg_.armors_num == 4 && (k % 2) != 0;
    const int ri = second ? R2 : R1;
    H(0, YAW) = r * std::sin(phi), H(0, ri) = -std::cos(phi);
    H(1, YAW) = -r * std::cos(phi), H(1, ri) = -std::sin(phi);
    if (second) H(2, DZ) = 1;
    return H;
}

cv::Matx<double, 4, 4> RobotTracker::measurementNoise(const ArmorObservation& obs) const {
    cv::Matx<double, 4, 4> R = cv::Matx<double, 4, 4>::zeros();
    const double px_noise =
        (obs.det.single_light || obs.det.digit_only) ? cfg_.pixel_noise * 2.0 : cfg_.pixel_noise;
    cv::Matx33d Rp = positionNoise(obs, camera_.fx(), px_noise);
    const double d = std::max(obs.distance, 0.3);
    const cv::Vec3d u = obs.position / d;
    const double los = std::atan2(obs.position[1], obs.position[0]);
    const double c_los = std::max(0.0, std::cos(wrapAngle(obs.yaw - los)));
    const double bar_px = std::max(4.0, 0.5 * (obs.det.left.length + obs.det.right.length));
    const double s_dep_old = d * px_noise / bar_px;
    double s_dep_target = s_dep_old;
    if (obs.det.digit_only) {
        s_dep_target = std::max(0.10 * d, d * 3.0 / bar_px);
    } else if (obs.det.single_light) {
        s_dep_target = std::max(0.08 * d, d * 2.5 / bar_px);
    } else {
        const double min_h = std::max(4.0, static_cast<double>(
            std::min(obs.det.left.length, obs.det.right.length)));
        const double max_h = std::max(4.0, static_cast<double>(
            std::max(obs.det.left.length, obs.det.right.length)));
        const double len_asym = max_h / min_h;
        if (c_los < 0.75 || len_asym > 1.12) {
            const double scale = std::clamp(
                std::max(0.75 / std::max(0.25, c_los), 1.0 + 3.0 * (len_asym - 1.0)),
                1.0, 5.0);
            s_dep_target = std::max(s_dep_old * scale, 0.04 * d * (scale - 1.0));
        }
    }
    if (s_dep_target > s_dep_old) {
        const double add = s_dep_target * s_dep_target - s_dep_old * s_dep_old;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Rp(i, j) += add * u[i] * u[j];
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) R(i, j) = Rp(i, j);
    const double yaw_var = cfg_.r_yaw + cfg_.r_yaw_head_on * std::pow(c_los, 6);
    R(3, 3) = obs.det.digit_only ? yaw_var * 6.0
                                 : (obs.det.single_light ? yaw_var * 5.0 : yaw_var);
    return R;
}

bool RobotTracker::updateWith(const ArmorObservation& obs, int k, double& nis_pos) {
    const double phi = armorYaw(x_, k), r = armorRadius(x_, k);
    const bool second_pair = cfg_.armors_num == 4 && (k % 2) != 0;
    const int ri = second_pair ? R2 : R1;

    cv::Matx<double, 4, N> H = cv::Matx<double, 4, N>::zeros();
    H(0, XC) = 1;
    H(1, YC) = 1;
    H(2, ZC) = 1;
    if (cfg_.armors_num > 1) {
        H(0, YAW) = r * std::sin(phi);
        H(0, ri) = -std::cos(phi);
        H(1, YAW) = -r * std::cos(phi);
        H(1, ri) = -std::sin(phi);
        if (second_pair) H(2, DZ) = 1;
    }
    H(3, YAW) = 1;

    cv::Vec3d pa = armorPosition(x_, k);
    cv::Vec3d z = obs.position;
    if (cfg_.single_bar_measurement && obs.det.single_light && obs.det.real_bar != 0) {
        // One bar seen: the plate centre is that bar plus half a plate width along the plate,
        // where the width is a hypothesis that can flip between frames. Measure the bar itself:
        // z = bar centre (from the fitted pose), h(x) = centre + s * hw * u(phi), with
        // u(phi) = (-sin phi, cos phi, 0) the plate's horizontal axis (+hw = the left bar).
        const double hw = 0.5 * geometryOf(obs.det.type).light_width;
        const double s = static_cast<double>(obs.det.real_bar);
        z += s * hw * cv::Vec3d(-std::sin(obs.yaw), std::cos(obs.yaw), 0.0);
        pa += s * hw * cv::Vec3d(-std::sin(phi), std::cos(phi), 0.0);
        H(0, YAW) += -s * hw * std::cos(phi);
        H(1, YAW) += -s * hw * std::sin(phi);
    }
    cv::Vec4d y(z[0] - pa[0], z[1] - pa[1], z[2] - pa[2], wrapAngle(obs.yaw - phi));
    const cv::Matx<double, 4, 4> R = measurementNoise(obs);
    const cv::Matx<double, 4, 4> S = H * P_ * H.t() + R;
    bool s_ok = false;
    const cv::Matx<double, 4, 4> Si = S.inv(cv::DECOMP_CHOLESKY, &s_ok);
    // A non positive-definite innovation covariance (numerical breakdown) makes inv() return
    // zeros; applying that would silently skip the update and report NIS = 0. Refuse instead.
    if (!s_ok) return false;
    last_nis = (y.t() * Si * y)(0);
    // Yaw part of the innovation, normalised by its own variance (1 dof).
    last_nis_yaw = S(3, 3) > 1e-12 ? y[3] * y[3] / S(3, 3) : 1.0;
    {
        cv::Matx33d S3;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) S3(a, b) = S(a, b);
        const cv::Vec3d y3(y[0], y[1], y[2]);
        bool ok3 = false;
        const cv::Matx33d S3i = S3.inv(cv::DECOMP_CHOLESKY, &ok3);
        nis_pos = ok3 ? (y3.t() * S3i * y3)(0) : last_nis;
    }
    const cv::Matx<double, N, 4> K = P_ * H.t() * Si;
    x_ += K * y;
    const Mat IKH = Mat::eye() - K * H;
    P_ = IKH * P_ * IKH.t() + K * R * K.t();  // Joseph form
    clampState();
    return true;
}

void RobotTracker::clampState() {
    if (cfg_.armors_num == 1) {
        x_[R1] = 0.0;
        x_[R2] = 0.0;
        x_[DZ] = 0.0;
    } else {
        x_[R1] = std::clamp(x_[R1], cfg_.min_radius, cfg_.max_radius);
        x_[R2] = std::clamp(x_[R2], cfg_.min_radius, cfg_.max_radius);
        x_[DZ] = std::clamp(x_[DZ], -0.15, 0.15);
    }
    x_[VXC] = std::clamp(x_[VXC], -6.0, 6.0);
    x_[VYC] = std::clamp(x_[VYC], -6.0, 6.0);
    x_[VZC] = std::clamp(x_[VZC], -4.0, 4.0);
    x_[W] = std::clamp(x_[W], -20.0, 20.0);
    x_[AXC] = std::clamp(x_[AXC], -15.0, 15.0);
    x_[AY] = std::clamp(x_[AY], -15.0, 15.0);
    // keep yaw bounded; every comparison uses wrapped differences
    x_[YAW] = wrapAngle(x_[YAW]);
}

void RobotTracker::update(const FrameObservations& frame) {
    matched_count = 0;

    if (state_ == TrackState::LOST) {
        const int idx = chooseInitialTarget(frame.armors);
        if (idx >= 0) {
            init(frame.armors[idx], frame.stamp);
        }

        return;
    }

    // Reject stale or duplicate observations: predictTo() no-ops for
    // dt <= 0, and applying an old measurement to the current state would
    // silently corrupt it (camera clock reset, buffer reorder, reconnect
    // replay).  Out-of-sequence data would need a fixed-lag smoother, not
    // a direct update.
    if (frame.stamp <= stamp_) {
        return;
    }

    const double frame_dt = frame.stamp - stamp_;
    match_dt_scale_ = std::clamp(frame_dt / 0.04, 1.0, 3.0);
    predictTo(frame.stamp);

    // Associate every same-id observation with one of the N predicted armors. With label_vote, a
    // same-colour plate that read another number is also a candidate, inside a tighter gate and
    // ranked after every same-number pair: one robot carries one number, so a plate exactly where
    // the target is predicted is the target with a misread digit.
    struct Pair {
        int obs, k;
        double score;
        double d2;
        double dist;
    };
    std::vector<Pair> pairs;
    bool target_seen = false;
    for (int i = 0; i < static_cast<int>(frame.armors.size()); ++i) {
        const auto& o = frame.armors[i];
        const bool same_id = deviceId(o.det) == id_;
        if (!same_id && !(cfg_.label_vote && o.det.color == color_)) continue;
        if (same_id) target_seen = true;
        double distance_gate = match_dt_scale_ * cfg_.max_match_distance * std::max(1.0, o.distance / 3.0);
        if (!same_id) distance_gate = std::min(distance_gate, cfg_.label_vote_gate);
        const double yaw_gate = (o.det.single_light || o.det.digit_only || cfg_.armors_num == 1)
                                    ? kPi
                                    : (match_dt_scale_ * cfg_.max_match_yaw_diff);

        const cv::Matx<double, 4, 4> R = measurementNoise(o);
        for (int k = 0; k < cfg_.armors_num; ++k) {
            const cv::Vec3d pa = armorPosition(x_, k);
            const cv::Vec3d dp = o.position - pa;
            const double dyaw = std::abs(wrapAngle(o.yaw - armorYaw(x_, k)));
            const double distance = cv::norm(dp);

            if (distance > distance_gate) continue;

            if (dyaw > yaw_gate) continue;

            // position-only Mahalanobis distance
            cv::Matx<double, 3, N> H = armorJacobian(x_, k);
            cv::Matx33d S = H * P_ * H.t();
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) S(a, b) += R(a, b);
            bool s_ok = false;
            const cv::Matx33d Si = S.inv(cv::DECOMP_CHOLESKY, &s_ok);
            if (!s_ok) continue;
            const double d2 = (dp.t() * Si * dp)(0);
            if (!same_id && !(d2 <= 9.0)) continue;
            const double score = d2 + 4.0 * dyaw * dyaw + (same_id ? 0.0 : 1e3);
            if (!std::isfinite(score)) continue;

            pairs.push_back({i, k, score, d2, distance});
        }
    }

    std::sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) { return a.score < b.score; });
    std::vector<bool> used_obs(frame.armors.size(), false), used_k(cfg_.armors_num, false);
    double nis_sum = 0;
    double nis_yaw_sum = 0;
    std::vector<const ArmorDetection*> voters;
    for (const auto& p : pairs) {
        if (used_obs[p.obs] || used_k[p.k]) continue;
        if (p.d2 > 40.0 && p.dist > 0.5 * cfg_.max_match_distance) continue;  // gate
        used_obs[p.obs] = used_k[p.k] = true;
        if (p.d2 > 25.0 && !frame.armors[p.obs].det.single_light &&
            !frame.armors[p.obs].det.digit_only) {
            if (cfg_.ca_model > 0) {
                x_[AXC] *= 0.25;
                x_[AY] *= 0.25;
            }
            P_(VXC, VXC) += 4.0;
            P_(VYC, VYC) += 4.0;
            P_(VZC, VZC) += 4.0;
            if (cfg_.ca_model > 0) {
                P_(AXC, AXC) += 16.0;
                P_(AY, AY) += 16.0;
            }
        }
        double nis_pos = 0;
        if (!updateWith(frame.armors[p.obs], p.k, nis_pos)) continue;
        if (cfg_.obs_freeze_scale < 1.0) match_hist_.emplace_back(frame.stamp, p.k);
        nis_sum += nis_pos;
        nis_yaw_sum += last_nis_yaw;  // written by updateWith for this match
        ++matched_count;
        voters.push_back(&frame.armors[p.obs].det);
        last_obs_pos_ = frame.armors[p.obs].position;

    }
    const bool matched = matched_count > 0;
    if (matched && cfg_.label_vote) voteLabels(voters, frame.stamp, frame_dt);
    if (!matched && cfg_.coast_tau > 0.0) {
        // Coasting (no measurement this frame): the last velocity is evidence about the past,
        // not a promise about the future. Let the centre's velocity (and acceleration) relax
        // towards zero with correlation time coast_tau, so a target that vanished mid-motion is
        // extrapolated by at most ~v * coast_tau instead of v * (time lost). The spin rate W is
        // kept: a spinning robot keeps spinning while its plates are hidden.
        const double a = std::exp(-frame_dt / cfg_.coast_tau);
        x_[VXC] *= a;
        x_[VYC] *= a;
        x_[VZC] *= a;
        x_[AXC] *= a;
        x_[AY] *= a;
    }
    if (matched) {
        last_match_stamp_ = frame.stamp;
        // Deadzoned asymmetric NIS EMA: steady-state noise stays at q_scale=1.0,
        // genuine manoeuvre (> nis_manoeuvre_thres) ramps rapidly.
        const double nis_cur = nis_sum / matched_count;
        const double alpha_pos = (nis_cur > cfg_.nis_manoeuvre_thres)
                                     ? std::max(cfg_.nis_ema_alpha, cfg_.nis_rise_alpha)
                                     : cfg_.nis_ema_alpha;
        nis_ema_ = (1.0 - alpha_pos) * nis_ema_ + alpha_pos * nis_cur;
        q_scale_ = (nis_ema_ > 4.0)
                       ? std::clamp((nis_ema_ - 1.0) / 3.0, 1.0, std::max(1.0, cfg_.q_adapt_max))
                       : 1.0;

        const double nis_yaw_cur = nis_yaw_sum / matched_count;
        const double yaw_thres = std::max(1.0, 0.5 * cfg_.nis_manoeuvre_thres);
        const double alpha_yaw = (nis_yaw_cur > yaw_thres)
                                     ? std::max(cfg_.nis_ema_alpha, cfg_.nis_rise_alpha)
                                     : cfg_.nis_ema_alpha;
        nis_yaw_ema_ = (1.0 - alpha_yaw) * nis_yaw_ema_ + alpha_yaw * nis_yaw_cur;
        q_yaw_scale_ = (nis_yaw_ema_ > 2.0)
                           ? std::clamp(nis_yaw_ema_, 1.0, std::max(1.0, cfg_.q_adapt_max))
                           : 1.0;

        const cv::Vec3d cur_v(x_[VXC], x_[VYC], x_[VZC]);
        const cv::Vec3d pos(x_[XC], x_[YC], x_[ZC]);
        const double dn = cv::norm(pos);
        if (prev_v_stamp_ >= 0.0 && frame.stamp > prev_v_stamp_ && dn > 0.1) {
            const cv::Vec3d u = pos / dn;
            const cv::Vec3d dv = cur_v - prev_v_;
            const cv::Vec3d dv_perp = dv - u * dv.dot(u);
            const double inst_a = std::min(
                30.0, cv::norm(dv_perp) / std::max(0.01, frame.stamp - prev_v_stamp_));
            const double alpha_a = (inst_a > accel_perp_ema_) ? 0.35 : 0.10;
            accel_perp_ema_ = (1.0 - alpha_a) * accel_perp_ema_ + alpha_a * inst_a;
        }
        prev_v_ = cur_v;
        prev_v_stamp_ = frame.stamp;
        recordReversals(frame.stamp);
    }

    // State machine (rm_auto_aim)
    switch (state_) {
        case TrackState::DETECTING:
            if (matched) {
                // Frame count AND (optionally) elapsed time: at 165 Hz the
                // frame count alone is only a few milliseconds of evidence.
                if (++detect_count_ >= cfg_.tracking_thres &&
                    (cfg_.tracking_thres_time <= 0 || frame.stamp - detect_since_ >= cfg_.tracking_thres_time))
                    state_ = TrackState::TRACKING;
            } else {
                state_ = TrackState::LOST;
            }
            break;
        case TrackState::TRACKING:
            if (!matched) {
                // One or two frames without a match is a detection dropout, not a
                // lost target: demoting the track also stops firing and resets
                // every warm-up counter. lost_grace_frames = 0 keeps the old rule.
                // lost_grace_time > 0 measures the dropout in seconds instead
                // of frames (the same grace at any camera rate).
                ++unmatched_run_;
                const bool grace_over = cfg_.lost_grace_time > 0
                                            ? frame.stamp - last_match_stamp_ > cfg_.lost_grace_time
                                            : unmatched_run_ > std::max(0, cfg_.lost_grace_frames);
                if (grace_over) state_ = TrackState::TEMP_LOST;
            } else {
                unmatched_run_ = 0;
            }
            break;
        case TrackState::TEMP_LOST:
            if (matched) {
                state_ = TrackState::TRACKING;
                unmatched_run_ = 0;
            } else if (frame.stamp - last_match_stamp_ > cfg_.lost_time_thres)
                state_ = TrackState::LOST;
            break;
        case TrackState::LOST: break;
    }
    if (state_ == TrackState::TRACKING && tracking_frames_ == 0) tracking_since_ = frame.stamp;
    tracking_frames_ = (state_ == TrackState::TRACKING) ? tracking_frames_ + 1 : 0;

    // Single-plate freeze trigger: engage only on a full window of
    // single-slot evidence -- the track is at least one window old, exactly
    // one armor slot was matched inside the window, and the last match is
    // recent. Any second slot in the window (a spinning target) keeps the
    // freeze off.
    if (cfg_.armors_num == 1) {
        obs_scale_cur_ = 1.0;
    } else if (cfg_.obs_freeze_scale < 1.0) {
        while (!match_hist_.empty() && frame.stamp - match_hist_.front().first > cfg_.obs_freeze_window)
            match_hist_.pop_front();
        bool seen[8] = {};
        for (const auto& m : match_hist_) if (m.second >= 0 && m.second < 8) seen[m.second] = true;
        int distinct = 0;
        for (bool b : seen) distinct += b ? 1 : 0;
        const bool single_plate = distinct == 1 && !match_hist_.empty() &&
                                  frame.stamp - last_match_stamp_ <= cfg_.obs_freeze_window &&
                                  frame.stamp - detect_since_ >= cfg_.obs_freeze_window;
        obs_scale_cur_ = (state_ == TrackState::TRACKING && single_plate)
                             ? cfg_.obs_freeze_scale
                             : 1.0;
    }

    // Divergence guard: the target is visible but nothing matches for a while.
    if (!matched && target_seen) {
        if (++unmatched_with_target_ > 3) state_ = TrackState::LOST;
    } else {
        unmatched_with_target_ = 0;
    }
    if (state_ == TrackState::LOST) {
        // Remember the lost track's votes, unless a still-valid memory holds more evidence: a
        // one-frame track on a stray detection elsewhere must not erase the target's number.
        if (cfg_.label_vote) {
            auto total = [](const std::vector<LabelVote>& votes) {
                double s = 0.0;
                for (const LabelVote& v : votes) s += v.weight;
                return s;
            };
            const bool memory_valid =
                !lost_votes_.empty() && last_match_stamp_ - lost_stamp_ <= cfg_.label_memory_time;
            const double memory_w =
                memory_valid ? total(lost_votes_) * std::pow(0.5, std::max(0.0, vote_stamp_ - lost_vote_stamp_) /
                                                                      cfg_.label_vote_half_life)
                             : 0.0;
            if (total(votes_) >= memory_w) {
                lost_votes_ = votes_;
                lost_vote_stamp_ = vote_stamp_;
                lost_stamp_ = last_match_stamp_;
                lost_pos_ = last_obs_pos_;
                lost_color_ = color_;
            }
        }
        const int idx = chooseInitialTarget(frame.armors);
        if (idx >= 0) {
            init(frame.armors[idx], frame.stamp);
        }
    }
}

}  // namespace autoaim
