#include "autoaim/config.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>

namespace autoaim {
namespace {

// One top-level YAML section that remembers which keys the loader asked for, so that keys
// nobody reads (typos such as "q_xzy") are reported instead of silently using the default.
class Section {
public:
    Section(const cv::FileStorage& fs, const char* name) : name_(name), node_(fs[name]) {}
    cv::FileNode operator[](const char* key) {
        read_.insert(key);
        return node_[key];
    }
    void collectUnknown(std::vector<std::string>& out) const {
        if (!node_.isMap()) return;
        for (const auto& child : node_) {
            const std::string key = child.name();
            if (!read_.count(key)) out.push_back(name_ + "." + key);
        }
    }

private:
    std::string name_;
    cv::FileNode node_;
    std::set<std::string> read_;
};

template <typename T>
void get(Section& n, const char* key, T& v) {
    const cv::FileNode child = n[key];
    if (!child.empty()) child >> v;
}
void get(Section& n, const char* key, float& v) {
    const cv::FileNode child = n[key];
    if (!child.empty()) v = static_cast<float>(static_cast<double>(child));
}
void get(Section& n, const char* key, bool& v) {
    const cv::FileNode child = n[key];
    if (!child.empty()) v = static_cast<int>(child) != 0;
}
void getStrings(Section& n, const char* key, std::vector<std::string>& v) {
    const cv::FileNode child = n[key];
    if (child.empty()) return;
    v.clear();
    for (const auto& item : child) v.push_back(static_cast<std::string>(item));
}
void getInts(Section& n, const char* key, std::vector<int>& v) {
    const cv::FileNode child = n[key];
    if (child.empty()) return;
    v.clear();
    for (const auto& item : child) v.push_back(static_cast<int>(item));
}
void getDoubles(Section& n, const char* key, std::vector<double>& v) {
    const cv::FileNode child = n[key];
    if (child.empty()) return;
    v.clear();
    for (const auto& item : child) v.push_back(static_cast<double>(item));
}

}  // namespace

Config Config::load(const std::string& path) {
    std::vector<std::string> unknown;
    Config c = load(path, &unknown);
    for (const auto& k : unknown)
        std::cerr << "[CONFIG] warning: unknown key '" << k << "' in " << path
                  << " is ignored (typo?)\n";
    return c;
}

Config Config::load(const std::string& path, std::vector<std::string>* unknown_keys) {
    Config c;
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened()) throw std::runtime_error("cannot open config: " + path);

    Section cam(fs, "camera");
    // Intrinsics belong to one physical camera: a missing value must not silently fall back to
    // a built-in guess (every distance would be scaled by the wrong focal length).
    for (const char* k : {"fx", "fy", "cx", "cy"})
        if (fs["camera"][k].empty())
            throw std::invalid_argument("invalid config " + path + ": camera." + k +
                                        " is required (calibrate the camera, see docs/REPRODUCE.md)");
    get(cam, "fx", c.camera.fx);
    get(cam, "fy", c.camera.fy);
    get(cam, "cx", c.camera.cx);
    get(cam, "cy", c.camera.cy);
    getDoubles(cam, "dist", c.camera.dist);
    get(cam, "device_index", c.camera.device_index);
    get(cam, "exposure_us", c.camera.exposure_us);
    get(cam, "gain_db", c.camera.gain_db);
    get(cam, "balance_white_auto", c.camera.balance_white_auto);
    get(cam, "frame_rate", c.camera.frame_rate);
    get(cam, "transfer_latency_us", c.camera.transfer_latency_us);

    Section d(fs, "detector");
    std::string color = "blue";
    get(d, "enemy_color", color);
    c.detector.enemy_color = (color == "red") ? Color::RED : Color::BLUE;
    get(d, "channel_diff_threshold", c.detector.channel_diff_threshold);
    get(d, "channel_diff_adaptive", c.detector.channel_diff_adaptive);
    get(d, "channel_diff_k", c.detector.channel_diff_k);
    get(d, "channel_diff_min", c.detector.channel_diff_min);
    get(d, "channel_diff_max", c.detector.channel_diff_max);
    get(d, "min_light_length", c.detector.min_light_length);
    get(d, "min_light_aspect", c.detector.min_light_aspect);
    get(d, "max_light_aspect", c.detector.max_light_aspect);
    get(d, "min_fill_ratio", c.detector.min_fill_ratio);
    get(d, "max_light_tilt_deg", c.detector.max_light_tilt_deg);
    get(d, "reject_horizontal_lights", c.detector.reject_horizontal_lights);
    get(d, "merge_split_lights", c.detector.merge_split_lights);
    get(d, "merge_max_gap_ratio", c.detector.merge_max_gap_ratio);
    get(d, "max_pair_angle_diff_deg", c.detector.max_pair_angle_diff_deg);
    get(d, "pitch_pair_angle_diff_deg", c.detector.pitch_pair_angle_diff_deg);
    get(d, "max_length_ratio", c.detector.max_length_ratio);
    get(d, "max_center_y_diff", c.detector.max_center_y_diff);
    get(d, "max_pair_roll_ratio", c.detector.max_pair_roll_ratio);
    get(d, "min_gap_ratio", c.detector.min_gap_ratio);
    get(d, "max_gap_ratio", c.detector.max_gap_ratio);
    get(d, "min_plate_ratio", c.detector.min_plate_ratio);
    get(d, "max_plate_ratio", c.detector.max_plate_ratio);
    get(d, "large_plate_ratio", c.detector.large_plate_ratio);
    get(d, "reject_contained_lights", c.detector.reject_contained_lights);
    get(d, "refine_corners", c.detector.refine_corners);
    get(d, "model_path", c.detector.model_path);
    get(d, "label_path", c.detector.label_path);
    get(d, "classify_threshold", c.detector.classify_threshold);
    get(d, "upside_down_enable", c.detector.upside_down_enable);
    get(d, "upside_down_min_conf", c.detector.upside_down_min_conf);
    getStrings(d, "ignore_classes", c.detector.ignore_classes);
    get(d, "saturated_core_merge", c.detector.saturated_core_merge);
    get(d, "saturated_core_gray", c.detector.saturated_core_gray);
    get(d, "roi_enable", c.detector.roi_enable);
    get(d, "roi_scale_w", c.detector.roi_scale_w);
    get(d, "roi_scale_h", c.detector.roi_scale_h);
    get(d, "roi_min_size", c.detector.roi_min_size);
    get(d, "roi_vel_pad_px", c.detector.roi_vel_pad_px);
    get(d, "lowlight_number_enhance", c.detector.lowlight_number_enhance);
    get(d, "allow_unclassified_fallback", c.detector.allow_unclassified_fallback);
    get(d, "single_light_enable", c.detector.single_light_enable);
    get(d, "single_light_track_only", c.detector.single_light_track_only);
    get(d, "single_light_min_len", c.detector.single_light_min_len);
    get(d, "single_light_conf_cold", c.detector.single_light_conf_cold);
    get(d, "single_light_conf_track", c.detector.single_light_conf_track);
    get(d, "single_light_shear_enable", c.detector.single_light_shear_enable);
    get(d, "single_light_bezel_shift", c.detector.single_light_bezel_shift);
    get(d, "partial_template_enable", c.detector.partial_template_enable);
    get(d, "partial_template_min_dice", c.detector.partial_template_min_dice);
    get(d, "partial_template_min_cov", c.detector.partial_template_min_cov);
    get(d, "partial_template_max_leak", c.detector.partial_template_max_leak);
    get(d, "digit_fusion_enable", c.detector.digit_fusion_enable);
    get(d, "digit_bar_height_ratio", c.detector.digit_bar_height_ratio);
    get(d, "digit_armor_width_ratio", c.detector.digit_armor_width_ratio);
    get(d, "digit_fit_min_conf", c.detector.digit_fit_min_conf);
    get(d, "digit_only_enable", c.detector.digit_only_enable);
    get(d, "digit_only_min_conf", c.detector.digit_only_min_conf);
    get(d, "digit_only_max_streak", c.detector.digit_only_max_streak);
    get(d, "fallback_threads", c.detector.fallback_threads);

    Section p(fs, "pose");
    get(p, "max_reproj_error_px", c.pose.max_reproj_error_px);
    get(p, "optimize_yaw", c.pose.optimize_yaw);
    get(p, "armor_pitch_deg", c.pose.armor_pitch_deg);
    get(p, "yaw_search_range_deg", c.pose.yaw_search_range_deg);
    get(p, "yaw_gain", c.pose.yaw_gain);
    get(p, "small_light_width", c.pose.small_light_width);
    get(p, "small_light_height", c.pose.small_light_height);
    get(p, "large_light_width", c.pose.large_light_width);
    get(p, "large_light_height", c.pose.large_light_height);
    get(p, "yaw_prior_weight", c.pose.yaw_prior_weight);
    get(p, "clipped_bar_depth_guard", c.pose.clipped_bar_depth_guard);
    get(p, "estimate_roll", c.pose.estimate_roll);

    Section t(fs, "tracker");
    get(t, "armors_num", c.tracker.armors_num);
    get(t, "max_match_distance", c.tracker.max_match_distance);
    get(t, "max_match_yaw_diff", c.tracker.max_match_yaw_diff);
    get(t, "tracking_thres", c.tracker.tracking_thres);
    get(t, "tracking_thres_time", c.tracker.tracking_thres_time);
    get(t, "lost_time_thres", c.tracker.lost_time_thres);
    get(t, "coast_tau", c.tracker.coast_tau);
    get(t, "single_bar_measurement", c.tracker.single_bar_measurement);
    get(t, "reciprocation_enable", c.tracker.reciprocation_enable);
    get(t, "reciprocation_min_amp", c.tracker.reciprocation_min_amp);
    get(t, "yaw_rate_tau", c.tracker.yaw_rate_tau);
    get(t, "lost_grace_frames", c.tracker.lost_grace_frames);
    get(t, "lost_grace_time", c.tracker.lost_grace_time);
    get(t, "q_xyz", c.tracker.q_xyz);
    get(t, "q_yaw", c.tracker.q_yaw);
    get(t, "q_yaw_walk", c.tracker.q_yaw_walk);
    get(t, "q_yaw_adapt", c.tracker.q_yaw_adapt);
    get(t, "q_acc", c.tracker.q_acc);
    get(t, "q_r", c.tracker.q_r);
    get(t, "q_dz", c.tracker.q_dz);
    get(t, "obs_freeze_scale", c.tracker.obs_freeze_scale);
    get(t, "obs_freeze_window", c.tracker.obs_freeze_window);
    get(t, "pixel_noise", c.tracker.pixel_noise);
    get(t, "r_yaw", c.tracker.r_yaw);
    get(t, "r_yaw_head_on", c.tracker.r_yaw_head_on);
    get(t, "init_radius", c.tracker.init_radius);
    get(t, "min_radius", c.tracker.min_radius);
    get(t, "max_radius", c.tracker.max_radius);
    get(t, "q_adapt_max", c.tracker.q_adapt_max);
    get(t, "nis_ema_alpha", c.tracker.nis_ema_alpha);
    get(t, "nis_rise_alpha", c.tracker.nis_rise_alpha);
    get(t, "nis_manoeuvre_thres", c.tracker.nis_manoeuvre_thres);
    get(t, "singer_tau", c.tracker.singer_tau);
    get(t, "acc_tau", c.tracker.acc_tau);
    get(t, "ca_model", c.tracker.ca_model);
    get(t, "carry_velocity", c.tracker.carry_velocity);
    get(t, "tracking_geom_rescue", c.tracker.tracking_geom_rescue);
    get(t, "label_vote", c.tracker.label_vote);
    get(t, "label_vote_gate", c.tracker.label_vote_gate);
    get(t, "label_vote_half_life", c.tracker.label_vote_half_life);
    get(t, "label_vote_cap", c.tracker.label_vote_cap);
    get(t, "label_switch_margin", c.tracker.label_switch_margin);
    get(t, "label_memory_time", c.tracker.label_memory_time);
    get(t, "q_z_ratio", c.tracker.q_z_ratio);
    get(t, "manoeuvre_damp_gain", c.tracker.manoeuvre_damp_gain);
    get(t, "manoeuvre_accel_deadzone", c.tracker.manoeuvre_accel_deadzone);
    get(t, "manoeuvre_max_tau_inv", c.tracker.manoeuvre_max_tau_inv);
    get(t, "q_quad_cap", c.tracker.q_quad_cap);

    Section rt(fs, "runtime");
    get(rt, "realtime", c.runtime.realtime);
    getInts(rt, "cpu_affinity", c.runtime.cpu_affinity);
    get(rt, "rt_priority", c.runtime.rt_priority);
    get(rt, "lock_memory", c.runtime.lock_memory);

    if (unknown_keys) {
        unknown_keys->clear();
        const cv::FileNode root = fs.root();
        if (root.isMap()) {
            for (const auto& section : root) {
                const std::string name = section.name();
                if (name != "camera" && name != "detector" && name != "pose" && name != "tracker" &&
                    name != "runtime")
                    unknown_keys->push_back(name);
            }
        }
        for (const Section* sec : {&cam, &d, &p, &t, &rt}) sec->collectUnknown(*unknown_keys);
    }

    const auto problems = c.validate();
    if (!problems.empty()) {
        std::string msg = "invalid config " + path + ":";
        for (const auto& prob : problems) msg += "\n  - " + prob;
        throw std::invalid_argument(msg);
    }
    return c;
}

std::vector<std::string> Config::validate() const {
    std::vector<std::string> e;
    auto need = [&e](bool ok, const std::string& what) {
        if (!ok) e.push_back(what);
    };
    need(camera.fx > 0 && camera.fy > 0, "camera.fx/fy must be > 0");
    need(camera.dist.size() <= 14, "camera.dist has more than 14 coefficients");
    need(camera.exposure_us > 0, "camera.exposure_us must be > 0");
    need(camera.gain_db >= 0.0 && camera.gain_db <= 24.0, "camera.gain_db must be in [0, 24]");
    need(camera.frame_rate > 0, "camera.frame_rate must be > 0");
    need(camera.transfer_latency_us < 100000.0,
         "camera.transfer_latency_us must be < 100000 (negative = estimate)");
    need(detector.channel_diff_threshold >= 0 && detector.channel_diff_threshold < 255,
         "detector.channel_diff_threshold must be in [0, 255)");
    need(detector.classify_threshold >= 0 && detector.classify_threshold <= 1,
         "detector.classify_threshold must be in [0, 1]");
    need(detector.upside_down_min_conf >= detector.classify_threshold &&
             detector.upside_down_min_conf <= 1,
         "detector.upside_down_min_conf must be in [classify_threshold, 1]");
    need(detector.min_light_aspect > 0.f && detector.max_light_tilt_deg > 0.f &&
             detector.max_light_tilt_deg <= 90.f,
         "detector.min_light_aspect must be > 0 and max_light_tilt_deg in (0, 90]");
    need(detector.pitch_pair_angle_diff_deg >= 0.f && detector.max_pair_roll_ratio >= 0.f,
         "detector.pitch_pair_angle_diff_deg and max_pair_roll_ratio must be >= 0");
    need(detector.single_light_min_len >= 8.f, "detector.single_light_min_len must be >= 8");
    need(detector.single_light_conf_cold >= 0 && detector.single_light_conf_cold <= 1 &&
             detector.single_light_conf_track >= 0 && detector.single_light_conf_track <= 1,
         "detector.single_light_conf_cold/track must be in [0, 1]");
    need(detector.single_light_bezel_shift >= 0.f && detector.single_light_bezel_shift <= 2.f,
         "detector.single_light_bezel_shift must be in [0, 2]");
    need(detector.partial_template_min_dice > 0.0 && detector.partial_template_min_dice <= 1.0 &&
             detector.partial_template_min_cov > 0.0 && detector.partial_template_min_cov <= 1.0 &&
             detector.partial_template_max_leak >= 0.0 && detector.partial_template_max_leak <= 1.0,
         "detector.partial_template thresholds must be in valid (0, 1] / [0, 1] ranges");
    need(detector.digit_bar_height_ratio > 0.2f && detector.digit_bar_height_ratio <= 1.2f,
         "detector.digit_bar_height_ratio must be in (0.2, 1.2]");
    need(detector.digit_armor_width_ratio >= 1.0f && detector.digit_armor_width_ratio <= 3.5f,
         "detector.digit_armor_width_ratio must be in [1.0, 3.5]");
    need(detector.digit_fit_min_conf >= 0.0 && detector.digit_fit_min_conf <= 1.0 &&
             detector.digit_only_min_conf >= 0.0 && detector.digit_only_min_conf <= 1.0,
         "detector.digit_fit_min_conf and digit_only_min_conf must be in [0, 1]");
    need(detector.digit_only_max_streak >= 0 && detector.digit_only_max_streak <= 120,
         "detector.digit_only_max_streak must be in [0, 120]");
    need(detector.fallback_threads >= 0 && detector.fallback_threads <= 64,
         "detector.fallback_threads must be in [0, 64] (0 = auto)");
    need(detector.saturated_core_gray >= 0.0 && detector.saturated_core_gray <= 255.0,
         "detector.saturated_core_gray must be in [0, 255]");
    need(detector.roi_scale_w >= 1.0f && detector.roi_scale_h >= 1.0f,
         "detector.roi_scale_w/h must be >= 1.0");
    need(detector.roi_min_size >= 64 && detector.roi_vel_pad_px >= 0,
         "detector.roi_min_size must be >= 64 and roi_vel_pad_px >= 0");
    need(std::isfinite(pose.max_reproj_error_px) && pose.max_reproj_error_px >= 0,
         "pose.max_reproj_error_px must be finite and >= 0");
    need(pose.small_light_width > 0 && pose.small_light_height > 0 &&
             pose.large_light_width > 0 && pose.large_light_height > 0,
         "pose light dimensions must be > 0");
    need(pose.yaw_prior_weight >= 0, "pose.yaw_prior_weight must be >= 0");
    need(tracker.armors_num >= 1 && tracker.armors_num <= 4, "tracker.armors_num must be 1, 2, 3 or 4");
    need(tracker.min_radius > 0 && tracker.min_radius <= tracker.max_radius,
         "tracker.min_radius must be > 0 and <= max_radius");
    need(tracker.init_radius >= tracker.min_radius && tracker.init_radius <= tracker.max_radius,
         "tracker.init_radius must lie in [min_radius, max_radius]");
    need(tracker.tracking_thres >= 1, "tracker.tracking_thres must be >= 1");
    need(tracker.lost_time_thres > 0, "tracker.lost_time_thres must be > 0");
    need(tracker.coast_tau >= 0.0 && tracker.coast_tau <= 2.0, "tracker.coast_tau must be in [0, 2] s");
    need(tracker.label_vote_gate > 0.0 && tracker.label_vote_gate <= tracker.max_match_distance,
         "tracker.label_vote_gate must be in (0, max_match_distance] m");
    need(tracker.label_vote_half_life > 0.0 && tracker.label_vote_half_life <= 60.0,
         "tracker.label_vote_half_life must be in (0, 60] s");
    need(tracker.label_vote_cap > 0.0, "tracker.label_vote_cap must be > 0 s");
    need(tracker.label_switch_margin >= 0.0 && tracker.label_switch_margin < tracker.label_vote_cap,
         "tracker.label_switch_margin must be in [0, label_vote_cap) s");
    need(tracker.label_memory_time >= 0.0 && tracker.label_memory_time <= 10.0,
         "tracker.label_memory_time must be in [0, 10] s");
    need(tracker.yaw_rate_tau >= 0.0 && tracker.yaw_rate_tau <= 10.0, "tracker.yaw_rate_tau must be in [0, 10] s");
    need(tracker.reciprocation_min_amp > 0.0 && tracker.reciprocation_min_amp <= 1.0,
         "tracker.reciprocation_min_amp must be in (0, 1] m");
    need(tracker.singer_tau >= 0 && tracker.acc_tau >= 0, "tracker.singer_tau and acc_tau must be >= 0");
    need(tracker.nis_ema_alpha >= 0 && tracker.nis_ema_alpha <= 1 &&
             tracker.nis_rise_alpha >= 0 && tracker.nis_rise_alpha <= 1,
         "tracker.nis_ema_alpha and nis_rise_alpha must be in [0, 1]");
    need(tracker.nis_manoeuvre_thres >= 0.0, "tracker.nis_manoeuvre_thres must be >= 0");
    need(tracker.pixel_noise > 0 && tracker.r_yaw > 0, "tracker.pixel_noise and r_yaw must be > 0");
    need(tracker.obs_freeze_scale > 0 && tracker.obs_freeze_scale <= 1 && tracker.obs_freeze_window > 0,
         "tracker.obs_freeze_scale must be in (0, 1] and obs_freeze_window > 0");
    need(tracker.q_z_ratio > 0.0 && tracker.q_z_ratio <= 4.0,
         "tracker.q_z_ratio must be in (0, 4]");
    need(tracker.manoeuvre_damp_gain >= 0.0 && tracker.manoeuvre_damp_gain <= 10.0,
         "tracker.manoeuvre_damp_gain must be in [0, 10]");
    need(tracker.manoeuvre_accel_deadzone >= 0.0 && tracker.manoeuvre_accel_deadzone <= 20.0,
         "tracker.manoeuvre_accel_deadzone must be in [0, 20]");
    need(tracker.manoeuvre_max_tau_inv >= 0.0 && tracker.manoeuvre_max_tau_inv <= 20.0,
         "tracker.manoeuvre_max_tau_inv must be in [0, 20]");
    need(tracker.q_quad_cap > 0.0, "tracker.q_quad_cap must be > 0");
    need(runtime.rt_priority >= 1 && runtime.rt_priority <= 99, "runtime.rt_priority must be in [1, 99]");
    need(std::all_of(runtime.cpu_affinity.begin(), runtime.cpu_affinity.end(), [](int c) { return c >= 0; }),
         "runtime.cpu_affinity entries must be >= 0");
    return e;
}

}  // namespace autoaim
