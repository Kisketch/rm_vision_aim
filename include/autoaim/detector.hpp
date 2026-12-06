// Armor detection: light bars -> light pairs -> PCA corner refinement -> native TinyOnnxMlp digit classification.
#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "autoaim/config.hpp"
#include "autoaim/types.hpp"

namespace autoaim {

struct RejectedArmor {
    ArmorDetection det;
    std::array<cv::Point2f, 4> corners;
    std::string number;
    float confidence = 0.f;
    cv::Mat number_img;
    std::string reason;
};

class TinyOnnxMlp {
public:
    bool load(const std::string& onnx_path);
    bool ok() const { return !layers_.empty() && layers_[0].in_dim == 784; }
    bool forward(const cv::Mat& u8_28x28, int& best_idx, float& best_conf) const;

private:
    struct Layer {
        int in_dim = 0;
        int out_dim = 0;
        std::vector<float> w;
        std::vector<float> b;
        bool relu = false;
    };
    std::vector<Layer> layers_;
    std::vector<float> w0_col_;  // Layer 0 transposed to [784 x out0] for sparse binary forward
    mutable std::vector<float> h0_;
    mutable std::vector<float> h1_;
};

class NumberClassifier {
public:
    NumberClassifier(const std::string& model_path, const std::string& label_path,
                     double threshold, std::vector<std::string> ignore_classes,
                     bool lowlight_enhance = true, bool allow_fallback = false);
    void classify(const cv::Mat& bgr, std::vector<ArmorDetection>& armors,
                  std::vector<RejectedArmor>* rejected = nullptr);
    bool classifyOne(const cv::Mat& bgr, ArmorDetection& armor, int light_len = 12);
    void setThreshold(double threshold) { threshold_ = threshold; }
    void setIgnoreClasses(std::vector<std::string> ignore_classes) {
        ignore_ = std::move(ignore_classes);
    }
    void setLowlightEnhance(bool en) { lowlight_enhance_ = en; }
    void setAllowFallback(bool en) { allow_fallback_ = en; }
    bool ok() const { return mlp_.ok(); }

private:
    cv::Mat extractNumber(const cv::Mat& bgr, const ArmorDetection& armor, int light_len = 12) const;
    TinyOnnxMlp mlp_;
    std::vector<std::string> labels_;
    double threshold_;
    std::vector<std::string> ignore_;
    bool lowlight_enhance_ = true;
    bool allow_fallback_ = false;
    mutable cv::Mat warp_buf_;
    mutable cv::Mat roi_buf_;
};

struct DetectorDebug {
    bool want_mask = false;
    cv::Mat mask;
    std::vector<Light> lights;
    int pairs_before_classify = 0;
    bool used_roi = false;
    cv::Rect roi;
    std::vector<RejectedArmor> rejected;
};

class Detector {
public:
    explicit Detector(const DetectorConfig& cfg);
    std::vector<ArmorDetection> detect(const cv::Mat& bgr, DetectorDebug* debug = nullptr);
    std::vector<ArmorDetection> detect(const cv::Mat& bgr, const cv::Rect& roi_hint,
                                       DetectorDebug* debug = nullptr,
                                       std::optional<double> prior_yaw = std::nullopt,
                                       bool is_tracking = false,
                                       const std::string& target_label = "");

    void setEnemyColor(Color c) { cfg_.enemy_color = c; }
    void setConfig(const DetectorConfig& cfg);
    void resetTemplate();
    const DetectorConfig& config() const { return cfg_; }

private:
    bool normalizeFrame(const cv::Mat& bgr, cv::Mat& frame) const;
    std::vector<Light> findLights(const cv::Mat& bgr, cv::Mat& mask, bool want_mask) const;
    std::vector<ArmorDetection> finishDetect(const cv::Mat& frame, std::vector<Light> lights,
                                             const cv::Mat& mask, DetectorDebug* debug,
                                             std::optional<double> prior_yaw, bool is_tracking,
                                             const std::string& target_label,
                                             const cv::Rect& search_roi = cv::Rect());
    bool inferFromSingleLight(const cv::Mat& frame, const std::vector<Light>& lights,
                              std::optional<double> prior_yaw, bool is_tracking,
                              const std::string& target_label, ArmorDetection& out);
    bool inferFromTwoLightsDigit(const cv::Mat& frame, const std::vector<Light>& lights,
                                 bool is_tracking, const std::string& target_label,
                                 ArmorDetection& out);
    bool inferFromSingleLightDigit(const cv::Mat& frame, const std::vector<Light>& lights,
                                   std::optional<double> prior_yaw, bool is_tracking,
                                   const std::string& target_label, ArmorDetection& out);
    bool inferFromDigitOnly(const cv::Mat& frame, const cv::Rect& search_roi,
                            const std::string& target_label, ArmorDetection& out);
    std::vector<ArmorDetection> matchLights(const std::vector<Light>& lights) const;
    bool containsOtherLight(const Light& a, const Light& b, const std::vector<Light>& lights) const;
    void refineCorners(const cv::Mat& bgr, Light& light) const;

    DetectorConfig cfg_;
    NumberClassifier classifier_;
    cv::Mat target_tmpl_acc_;
    cv::Mat target_tmpl_bin_;
    cv::Mat target_tmpl_dil_;
    std::string target_tmpl_label_;
    int target_tmpl_count_ = 0;
    int digit_only_streak_ = 0;

    mutable std::vector<uint8_t> mask_vec_;
    mutable std::vector<uint8_t> morph_vec1_;
    mutable std::vector<uint8_t> morph_vec2_;
    mutable std::vector<uint8_t> even_hit_;
    mutable std::vector<uint8_t> row_has_fg_;
    mutable std::vector<std::vector<cv::Point>> contours_buf_;
};

Light makeLight(const cv::RotatedRect& rect, Color color);

}  // namespace autoaim
