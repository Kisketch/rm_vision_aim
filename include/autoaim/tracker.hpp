// 13-state whole-robot EKF predictor:
//   x = [xc, vxc, yc, vyc, zc, vzc, yaw, w, r1, r2, dz, axc, ay]
#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "autoaim/config.hpp"
#include "autoaim/pose.hpp"
#include "autoaim/types.hpp"

namespace autoaim {

class RobotTracker {
public:
    static constexpr int N = 13;
    enum Idx { XC = 0, VXC, YC, VYC, ZC, VZC, YAW, W, R1, R2, DZ, AXC, AY };
    using Vec = cv::Vec<double, N>;
    using Mat = cv::Matx<double, N, N>;

    RobotTracker(const TrackerConfig& cfg, const CameraModel& camera);

    void update(const FrameObservations& frame);
    // Forget the target completely: the next init() must not carry the old target's velocity.
    void reset() {
        state_ = TrackState::LOST;
        x_ = Vec::all(0);
        tracking_frames_ = 0;
        reversals_ = {};
        votes_.clear();
        lost_votes_.clear();
    }

    TrackState state() const { return state_; }
    bool active() const { return state_ == TrackState::TRACKING || state_ == TrackState::TEMP_LOST; }
    const Vec& x() const { return x_; }
    const Mat& P() const { return P_; }
    double stamp() const { return stamp_; }
    const std::string& id() const { return id_; }
    const std::string& label() const { return label_; }
    int armorsNum() const { return cfg_.armors_num; }
    int trackingFrames() const { return tracking_frames_; }
    double trackingTime() const { return state_ == TrackState::TRACKING ? stamp_ - tracking_since_ : 0.0; }

    Vec predict(double t) const;
    Mat predictCovariance(double t, bool with_process_noise = true) const;
    cv::Matx<double, 3, N> armorJacobian(const Vec& x, int k) const;
    double qScale() const { return q_scale_; }
    double qYawScale() const { return q_yaw_scale_; }
    cv::Vec3d armorPosition(const Vec& x, int k) const;
    double armorYaw(const Vec& x, int k) const;
    double armorRadius(const Vec& x, int k) const;
    int bestArmorIndex(const Vec& x) const;
    std::optional<double> predictYawPrior(double t) const;
    cv::Rect predictRoi(double t, const cv::Size& frame_size, const DetectorConfig& det_cfg,
                        const PoseSolver& pose) const;
    const TrackerConfig& config() const { return cfg_; }

    int matched_count = 0;
    double last_nis = 0;
    double last_nis_yaw = 1.0;
    ArmorType armor_type = ArmorType::SMALL;

private:
    void init(const ArmorObservation& obs, double stamp);
    void transition(double dt, Mat& F, Mat& Q) const;
    void predictTo(double t);
    bool updateWith(const ArmorObservation& obs, int k, double& nis_pos);
    cv::Matx<double, 4, 4> measurementNoise(const ArmorObservation& obs) const;
    void clampState();
    void recordReversals(double stamp);
    void voteLabels(const std::vector<const ArmorDetection*>& matched, double stamp, double frame_dt);
    void fadeVotes(double stamp);
    void addVote(const ArmorDetection& det, double seconds);
    void electLabel();

    // One candidate number of the tracked robot (deviceId: colour, number, plate size).
    struct LabelVote {
        std::string id;
        std::string number;
        ArmorType type = ArmorType::SMALL;
        double weight = 0.0;
    };
    bool oscillation(int axis, double t, double& centre, double& omega) const;

    // Velocity sign changes of one centre axis: (time, position) of the last few reversals, used
    // to recognise reciprocating ("dodging") motion for the lead prediction.
    struct Reversals {
        std::array<double, 4> t{};
        std::array<double, 4> p{};
        int n = 0;     // stored entries (<= 4), newest last
        int sign = 0;  // last confident velocity sign
    };

    TrackerConfig cfg_;
    const CameraModel& camera_;
    TrackState state_ = TrackState::LOST;
    Vec x_;
    Mat P_;
    double stamp_ = 0;
    double last_match_stamp_ = 0;
    std::string id_;
    std::string label_;
    int detect_count_ = 0;
    int unmatched_with_target_ = 0;
    int unmatched_run_ = 0;
    double detect_since_ = 0;
    double tracking_since_ = 0;
    std::deque<std::pair<double, int>> match_hist_;
    double obs_scale_cur_ = 1.0;
    double nis_ema_ = 3.0;
    int tracking_frames_ = 0;
    double q_scale_ = 1.0;
    double nis_yaw_ema_ = 1.0;
    double q_yaw_scale_ = 1.0;
    double match_dt_scale_ = 1.0;
    double accel_perp_ema_ = 0.0;
    cv::Vec3d prev_v_{0.0, 0.0, 0.0};
    double prev_v_stamp_ = -1.0;
    std::array<Reversals, 3> reversals_{};
    Color color_ = Color::BLUE;
    std::vector<LabelVote> votes_;
    double vote_stamp_ = 0.0;
    cv::Vec3d last_obs_pos_{0.0, 0.0, 0.0};
    // Votes of the last track that was lost, with when and where it was last matched.
    std::vector<LabelVote> lost_votes_;
    double lost_vote_stamp_ = 0.0;
    double lost_stamp_ = 0.0;
    cv::Vec3d lost_pos_{0.0, 0.0, 0.0};
    Color lost_color_ = Color::BLUE;
};

}  // namespace autoaim
