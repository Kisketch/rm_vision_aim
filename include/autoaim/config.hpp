// Minimal configuration structs: Camera, Detector, Pose, Tracker (13-state EKF).
//
// Every default below equals the validated value in config/blue_plate4.yaml, so a YAML file that
// leaves a key out gets the tested tuning rather than an untested mix. The camera intrinsics are
// the exception: they belong to one camera, so Config::load() requires them explicitly.
#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

#include "autoaim/types.hpp"

namespace autoaim {

struct CameraConfig {
    double fx = 2400.0, fy = 2400.0, cx = 720.0, cy = 540.0;
    std::vector<double> dist{0, 0, 0, 0, 0};
    int device_index = 0;
    double exposure_us = 2500.0;
    double gain_db = 14.0;
    std::string balance_white_auto = "Off";
    double frame_rate = 165.0;
    // End of exposure -> frame complete on the host (sensor readout + USB transfer), used to
    // place the exposure midpoint from the device timestamp. < 0: estimate from PayloadSize.
    double transfer_latency_us = -1.0;

    cv::Matx33d K() const { return {fx, 0, cx, 0, fy, cy, 0, 0, 1}; }
};

struct DetectorConfig {
    Color enemy_color = Color::BLUE;
    double channel_diff_threshold = 45.0;
    bool channel_diff_adaptive = false;
    double channel_diff_k = 2.0;
    double channel_diff_min = 35.0;
    double channel_diff_max = 120.0;
    float min_light_length = 8.f;
    float min_light_aspect = 1.15f, max_light_aspect = 40.f;
    float min_fill_ratio = 0.30f;
    float max_light_tilt_deg = 58.f;
    bool reject_horizontal_lights = false;
    bool merge_split_lights = true;
    float merge_max_gap_ratio = 0.5f;
    float max_pair_angle_diff_deg = 22.f;
    float pitch_pair_angle_diff_deg = 65.f;
    float max_length_ratio = 2.4f;
    float max_center_y_diff = 1.1f;
    float max_pair_roll_ratio = 0.70f;
    float min_gap_ratio = 0.08f, max_gap_ratio = 10.5f;
    float min_plate_ratio = 0.65f, max_plate_ratio = 12.0f;
    float large_plate_ratio = 3.2f;
    bool reject_contained_lights = true;
    bool refine_corners = true;
    std::string model_path, label_path;
    double classify_threshold = 0.55;
    // A plate turned past 90 deg about its normal keeps its bar layout (the bar rectangle is
    // symmetric under a half turn) but its digit reads upside down: a rejected bar pair is read
    // once more through the half-turned warp and kept when that reading reaches this confidence.
    bool upside_down_enable = true;
    double upside_down_min_conf = 0.9;
    std::vector<std::string> ignore_classes = {"negative"};
    bool saturated_core_merge = true;
    double saturated_core_gray = 220.0;
    bool roi_enable = true;
    float roi_scale_w = 2.6f;
    float roi_scale_h = 2.6f;
    int roi_min_size = 160;
    int roi_vel_pad_px = 80;
    bool lowlight_number_enhance = true;
    bool allow_unclassified_fallback = false;
    bool single_light_enable = true;
    bool single_light_track_only = false;
    float single_light_min_len = 16.f;
    double single_light_conf_cold = 0.94;
    double single_light_conf_track = 0.70;
    bool single_light_shear_enable = true;
    float single_light_bezel_shift = 0.55f;
    bool partial_template_enable = true;
    double partial_template_min_dice = 0.76;
    double partial_template_min_cov = 0.52;
    double partial_template_max_leak = 0.25;
    bool digit_fusion_enable = true;
    float digit_bar_height_ratio = 0.55f;
    float digit_armor_width_ratio = 1.753f;
    double digit_fit_min_conf = 0.75;
    bool digit_only_enable = true;
    double digit_only_min_conf = 0.90;
    int digit_only_max_streak = 15;
    // Fallback hypotheses evaluated in parallel per batch: 0 = cv::getNumThreads(),
    // 1 = strictly sequential. Results are identical either way; only latency changes.
    int fallback_threads = 0;
};

struct PoseConfig {
    double max_reproj_error_px = 0.0;
    bool optimize_yaw = true;
    double armor_pitch_deg = 15.0;
    double yaw_search_range_deg = 85.0;
    double yaw_gain = 1.0;
    // Bar centre spacing (width) and bar length (height) of the plate model. The height is the
    // EFFECTIVE lit length as the corner refiner measures it, which is shorter than the physical
    // 55 mm bar: fitted two-bar plates reproduced the width exactly but the bars 3-5 % short, and
    // the median corner reprojection error is lowest at 52 mm (2.22 px at 55 mm -> 1.37 px).
    double small_light_width = 0.135;
    double small_light_height = 0.052;
    double large_light_width = 0.225;
    double large_light_height = 0.052;
    double yaw_prior_weight = 0.15;
    bool clipped_bar_depth_guard = true;
    // Model the plate's roll (in-plane tilt). Without it, a tilted plate cannot fit the
    // yaw/pitch-only model and the tilt leaks into the yaw estimate (~1.5 deg yaw per deg tilt).
    bool estimate_roll = true;
};

struct TrackerConfig {
    int armors_num = 1;  // 1 = single-plate bench mode, 4 = whole robot (spinning top)
    double max_match_distance = 0.35;
    double max_match_yaw_diff = 1.2;
    int tracking_thres = 2;
    // Seconds, not frames, so the confirmation and grace periods do not shrink at 165 Hz. These
    // reproduce the frame counts above exactly at 47.5 Hz (42.1 ms; the 5th missed frame).
    double tracking_thres_time = 0.042;
    double lost_time_thres = 0.4;
    // While no plate is matched, the centre velocity decays with this correlation time (s);
    // 0 = keep extrapolating at the last velocity until the track is dropped. 0.1 s is about the
    // velocity decorrelation time of a hand- or chassis-driven plate (a reversal takes ~0.2 s).
    double coast_tau = 0.1;
    // Single-bar (1L) detections update the tracker with the position of the bar that was seen
    // instead of the plate centre inferred from a width hypothesis.
    bool single_bar_measurement = true;
    // Single-plate mode only (armors_num: 1): correlation time (s) of the plate's rate of turn W,
    // 0 = W persists. A hand- or chassis-turned plate stops turning; without the decay W from a
    // fast turn carried on and yaw overshot by ~12 deg on 042156. Ignored for armors_num > 1,
    // where W is the spin of the whole robot and must persist.
    double yaw_rate_tau = 0.5;
    // Lead prediction of reciprocating (dodging) motion: an axis whose recent reversals show a
    // steady half-period and swing (>= reciprocation_min_amp, m) is extrapolated as a harmonic
    // oscillator instead of a straight line.
    bool reciprocation_enable = true;
    double reciprocation_min_amp = 0.03;
    int lost_grace_frames = 4;  // used only when lost_grace_time is 0
    double lost_grace_time = 0.095;
    double q_xyz = 0.25;
    double q_yaw = 3.0;
    double q_yaw_walk = 0.05;
    bool q_yaw_adapt = true;
    double q_acc = 2.0;
    double q_r = 3e-3;
    double q_dz = 1e-4;
    double obs_freeze_scale = 0.05;
    double obs_freeze_window = 1.5;
    double pixel_noise = 1.0;
    double r_yaw = 0.01;
    double r_yaw_head_on = 0.02;
    double init_radius = 0.25;
    double min_radius = 0.12;
    double max_radius = 0.40;
    double q_adapt_max = 20.0;
    double nis_ema_alpha = 0.2;
    double nis_rise_alpha = 0.55;
    double nis_manoeuvre_thres = 7.5;
    double singer_tau = 0.0;
    double acc_tau = 0.18;
    double ca_model = 0.0;
    bool carry_velocity = true;
    bool tracking_geom_rescue = true;
    // Number of the tracked robot by vote. A digit squashed by extreme pitch or yaw is misread
    // ("4" as outpost / 2 / 3) on ~0.5 % of detections; without the vote such a frame is a
    // dropout for the track, and a track started on a misread keeps the wrong number. With it:
    //  - a plate of the same colour at the predicted position (within label_vote_gate metres and
    //    a Mahalanobis distance^2 of 9) updates the track whatever number it read;
    //  - every matched reading votes for its number with the frame period it covers, times the
    //    classifier's log-odds (1 at confidence 0.999, 0 at 0.5), so votes are seconds of sure
    //    reads and behave the same at any camera rate. Votes fade with a
    //    half-life of label_vote_half_life s and stop growing at label_vote_cap s;
    //  - the track takes another number only when that one leads by label_switch_margin s;
    //  - a track that starts within label_memory_time s of the last one's last match, within
    //    max_match_distance of where it was last seen, inherits the lost track's votes: the
    //    detector loses a plate at the same steep angles that make it misread the digit, so a
    //    re-acquisition at the same spot is the same robot and keeps its number.
    bool label_vote = true;
    double label_vote_gate = 0.18;
    double label_vote_half_life = 2.0;
    double label_vote_cap = 0.6;
    double label_switch_margin = 0.04;
    double label_memory_time = 1.0;
    double q_z_ratio = 0.85;
    double manoeuvre_damp_gain = 0.8;
    double manoeuvre_accel_deadzone = 1.5;
    double manoeuvre_max_tau_inv = 4.5;
    double q_quad_cap = 35.0;
};

// Scheduling of the headless runtime (plate_headless); see autoaim/realtime.hpp. The three
// settings are independent; each one that is not permitted only prints a warning.
struct RuntimeConfig {
    bool realtime = false;          // SCHED_FIFO for the processing thread (also --rt)
    int rt_priority = 50;           // its SCHED_FIFO priority, 1-99
    std::vector<int> cpu_affinity;  // pin the whole process to these CPUs; empty = unpinned
    bool lock_memory = false;       // mlockall(MCL_CURRENT) after warm-up (grows the resident set)
};

struct Config {
    CameraConfig camera;
    DetectorConfig detector;
    PoseConfig pose;
    TrackerConfig tracker;
    RuntimeConfig runtime;

    // Loads and validates; unknown keys are printed to stderr as warnings.
    static Config load(const std::string& path);
    // Same, but returns unknown keys ("section.key") to the caller instead of printing them.
    static Config load(const std::string& path, std::vector<std::string>* unknown_keys);
    std::vector<std::string> validate() const;
};

}  // namespace autoaim
