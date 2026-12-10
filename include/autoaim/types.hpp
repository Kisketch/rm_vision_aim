// Core data types for armor recognition, 3D pose, and 13-state EKF tracking.
// Fixed-camera world frame: x forward, y left, z up (metres).
#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace autoaim {

constexpr double kPi = 3.14159265358979323846;

enum class Color { RED = 0, BLUE = 1 };
enum class ArmorType { SMALL = 0, LARGE = 1 };

inline const char* toString(ArmorType t) {
    return t == ArmorType::LARGE ? "large" : "small";
}

struct ArmorGeometry {
    double light_width;
    double light_height;
    double panel_width;
    double panel_height;
};

constexpr ArmorGeometry kSmallArmor{0.135, 0.055, 0.135, 0.125};
constexpr ArmorGeometry kLargeArmor{0.225, 0.055, 0.230, 0.125};

inline const ArmorGeometry& geometryOf(ArmorType t) {
    return t == ArmorType::LARGE ? kLargeArmor : kSmallArmor;
}

struct Light {
    cv::RotatedRect rect;
    cv::Point2f top, bottom, center;
    float length = 0.f;
    float width = 0.f;
    float tilt_deg = 0.f;
    Color color = Color::BLUE;
};

struct ArmorDetection {
    Light left, right;
    ArmorType type = ArmorType::SMALL;
    // 0 = left bottom, 1 = left top, 2 = right top, 3 = right bottom
    std::array<cv::Point2f, 4> corners;
    cv::Point2f center;
    std::string number;
    float confidence = 0.f;
    cv::Mat number_img;
    Color color = Color::BLUE;
    bool single_light = false;
    // single_light only: which bar was actually seen. +1 = the left bar is real and the right one
    // was inferred, -1 = the right bar is real. The inferred half depends on a width hypothesis,
    // so the tracker measures the real bar rather than the plate centre (0 = unknown).
    int real_bar = 0;
    bool digit_only = false;
};

inline std::string deviceId(const ArmorDetection& det) {
    return std::string(det.color == Color::RED ? "R" : "B") + det.number +
           (det.type == ArmorType::LARGE ? ":large" : ":small");
}

struct ArmorObservation {
    ArmorDetection det;
    cv::Vec3d position;
    double yaw = 0.0;
    double roll = 0.0;  // in-plane rotation about the plate normal (0 when pose.estimate_roll is off)
    double distance = 0.0;
    double reproj_error = 0.0;
    double image_center_dist = 0.0;
};

struct FrameObservations {
    int frame = 0;
    double stamp = 0.0;
    std::vector<ArmorObservation> armors;
};

enum class TrackState { LOST, DETECTING, TRACKING, TEMP_LOST };
const char* toString(TrackState s);

inline double wrapAngle(double a) {
    if (!std::isfinite(a)) return a;
    a = std::remainder(a, 2 * kPi);
    return a <= -kPi ? a + 2 * kPi : a;
}

}  // namespace autoaim
