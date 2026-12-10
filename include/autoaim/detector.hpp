// Armor detection: light bars -> light pairs -> PCA corner refinement -> native TinyOnnxMlp digit classification.
#pragma once

#include <opencv2/core.hpp>

#include <atomic>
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

// Copyable relaxed atomic counter: keeps NumberClassifier movable while classifyOne() may be
// called from several threads during parallel fallback evaluation.
struct RelaxedCounter {
    std::atomic<int> v{0};
    RelaxedCounter() = default;
    RelaxedCounter(const RelaxedCounter& o) : v(o.get()) {}
    RelaxedCounter& operator=(const RelaxedCounter& o) {
        v.store(o.get(), std::memory_order_relaxed);
        return *this;
    }
    void inc() { v.fetch_add(1, std::memory_order_relaxed); }
    int get() const { return v.load(std::memory_order_relaxed); }
    void reset() { v.store(0, std::memory_order_relaxed); }
};

// forward() is thread-safe: activations live in per-thread scratch, weights are read-only.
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
    int max_dim_ = 0;
};

// classifyOne() is thread-safe (per-thread scratch buffers); the setters are not.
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
    // classify(): read a rejected pair once more through the half-turned warp (upside-down plate).
    void setUpsideDown(bool en, double min_conf) {
        upside_down_ = en;
        upside_down_min_conf_ = min_conf;
    }
    bool ok() const { return mlp_.ok(); }
    // Number of classifyOne() calls since the last reset (per-frame cost driver).
    int callCount() const { return calls_.get(); }
    void resetCallCount() { calls_.reset(); }

private:
    cv::Mat extractNumber(const cv::Mat& bgr, const ArmorDetection& armor, int light_len = 12) const;
    TinyOnnxMlp mlp_;
    std::vector<std::string> labels_;
    double threshold_;
    std::vector<std::string> ignore_;
    bool lowlight_enhance_ = true;
    bool allow_fallback_ = false;
    bool upside_down_ = false;
    double upside_down_min_conf_ = 1.0;
    RelaxedCounter calls_;
};

struct DetectorDebug {
    bool want_mask = false;
    cv::Mat mask;
    std::vector<Light> lights;
    int pairs_before_classify = 0;
    bool used_roi = false;
    cv::Rect roi;
    std::vector<RejectedArmor> rejected;
    int classify_calls = 0;  // 28x28 MLP classifications spent on this frame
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
    std::vector<ArmorDetection> detectImpl(const cv::Mat& bgr, const cv::Rect& roi_hint,
                                           DetectorDebug* debug, std::optional<double> prior_yaw,
                                           bool is_tracking, const std::string& target_label);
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
    // How many fallback hypotheses are evaluated speculatively at once (1 = sequential).
    std::size_t fallbackChunk() const;

    // Fallback hypotheses that already failed during the current detect() call. When the
    // ROI pass misses and the full frame is rescanned, bars and bar pairs that the ROI pass
    // already evaluated (same geometry, same frame, same prior) are not evaluated again:
    // identical inputs can only fail again. Cleared at the start of every detect().
    struct FallbackMemo {
        struct SingleBar {
            Light bar;
            bool stage2_done = false;
        };
        std::vector<SingleBar> single;
        std::vector<Light> single_digit;
        std::vector<std::pair<Light, Light>> pair_digit;
        void clear() {
            single.clear();
            single_digit.clear();
            pair_digit.clear();
        }
    };

    DetectorConfig cfg_;
    NumberClassifier classifier_;
    FallbackMemo memo_;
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
    mutable std::vector<int> row_x0_, row_x1_;  // first / last foreground column per row
    mutable std::vector<std::vector<cv::Point>> contours_buf_;
};

Light makeLight(const cv::RotatedRect& rect, Color color);

}  // namespace autoaim
