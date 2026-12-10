#include "autoaim/detector.hpp"

#include "autoaim/area_resize.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_map>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#if defined(__SSSE3__)
#include <tmmintrin.h>
#endif

namespace autoaim {
namespace {

// Channel-difference test of 16 BGR pixels at once: 0xFF where p[hi] - p[lo] > t, else 0 --
// exactly the scalar `int(p[hi]) - p[lo] > t` (t >= 0), via a 3-way deinterleave and a
// saturating subtraction (hi < lo saturates to 0, which is never > t).
#if defined(__SSSE3__)
struct ChannelDiff16 {
    __m128i hi_m[3], lo_m[3], t;
    ChannelDiff16(int hi, int lo, int thr) : t(_mm_set1_epi8(static_cast<char>(thr))) {
        alignas(16) uint8_t m[3][16];
        for (int c : {hi, lo}) {
            for (int b = 0; b < 3; ++b)
                for (int i = 0; i < 16; ++i) {
                    const int idx = 3 * i + c - 16 * b;
                    m[b][i] = (idx >= 0 && idx < 16) ? static_cast<uint8_t>(idx) : 0x80;
                }
            __m128i* dst = (c == hi) ? hi_m : lo_m;
            for (int b = 0; b < 3; ++b) dst[b] = _mm_load_si128(reinterpret_cast<const __m128i*>(m[b]));
        }
    }
    __m128i mask(const uint8_t* p) const {
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
        const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32));
        const __m128i h = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(b0, hi_m[0]), _mm_shuffle_epi8(b1, hi_m[1])),
                                       _mm_shuffle_epi8(b2, hi_m[2]));
        const __m128i l = _mm_or_si128(_mm_or_si128(_mm_shuffle_epi8(b0, lo_m[0]), _mm_shuffle_epi8(b1, lo_m[1])),
                                       _mm_shuffle_epi8(b2, lo_m[2]));
        const __m128i over = _mm_subs_epu8(_mm_subs_epu8(h, l), t);  // > 0 iff h - l > t
        return _mm_xor_si128(_mm_cmpeq_epi8(over, _mm_setzero_si128()), _mm_set1_epi8(-1));
    }
};

// Whether any pixel of a BGR row has p[hi] - p[lo] > t (the pre-scan only needs yes / no). The
// row is read twice, the second time 2 bytes further, which puts each pixel's B and R in the
// same lane (every third lane, starting at a pixel); a saturating subtraction then gives the
// channel difference in place without deinterleaving.
bool rowHasChannelDiff(const uint8_t* row, int cols, int hi, int lo, int t) {
    static const __m128i kLane[3] = {
        _mm_setr_epi8(-1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1),
        _mm_setr_epi8(0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0),
        _mm_setr_epi8(0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0, 0)};
    const __m128i tv = _mm_set1_epi8(static_cast<char>(t));
    const bool blue = hi == 0;  // B - R, else R - B (hi = 2, lo = 0)
    const int bytes = 3 * cols;
    int b = 0;
    // Each 48-byte block = 16 pixels; the shifted load reads 2 bytes past it, so stop one block
    // early when the row ends there.
    for (; b + 50 <= bytes; b += 48) {
        __m128i any = _mm_setzero_si128();
        for (int k = 0; k < 3; ++k) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + b + 16 * k));
            const __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + b + 16 * k + 2));
            const __m128i d = blue ? _mm_subs_epu8(v, w) : _mm_subs_epu8(w, v);
            any = _mm_or_si128(any, _mm_and_si128(_mm_subs_epu8(d, tv), kLane[k]));
        }
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(any, _mm_setzero_si128())) != 0xFFFF) return true;
    }
    for (int x = b / 3; x < cols; ++x)
        if (static_cast<int>(row[3 * x + hi]) - row[3 * x + lo] > t) return true;
    return false;
}
#endif

float longAxisTiltDeg(const cv::Point2f& top, const cv::Point2f& bottom) {
    return static_cast<float>(std::atan2(std::abs(top.x - bottom.x), std::abs(top.y - bottom.y)) *
                              180.0 / kPi);
}

// Same physical light bar found by two findLights() passes (ROI vs full frame). Every field
// a fallback hypothesis reads (rect for corner refinement, endpoints, length, width, colour)
// must agree; the tolerance only absorbs float rounding of the ROI offset.
bool sameLight(const Light& a, const Light& b) {
    constexpr float kTol = 1e-3f;
    const auto near = [](float x, float y) { return std::abs(x - y) <= kTol; };
    const auto nearPt = [&near](const cv::Point2f& p, const cv::Point2f& q) {
        return near(p.x, q.x) && near(p.y, q.y);
    };
    return a.color == b.color && nearPt(a.top, b.top) && nearPt(a.bottom, b.bottom) &&
           nearPt(a.center, b.center) && near(a.length, b.length) && near(a.width, b.width) &&
           nearPt(a.rect.center, b.rect.center) && near(a.rect.size.width, b.rect.size.width) &&
           near(a.rect.size.height, b.rect.size.height) && near(a.rect.angle, b.rect.angle);
}

// Labels a fallback (digit-fit / single-bar) hypothesis must never lock onto.
bool isRejectedLabel(const std::string& num, const std::vector<std::string>& ignore_classes) {
    for (const auto& ig : ignore_classes)
        if (num == ig) return true;
    return num == "negative" || num == "1" || num == "base" || num == "unknown";
}

// Which side of the visible bar to try the missing half of the plate on first, from the yaw
// prior: +1 = right first, -1 = left first, 0 = no prior / near head-on (left first).
int preferredSide(std::optional<double> prior_yaw) {
    if (!prior_yaw.has_value()) return 0;
    const double ydeg = wrapAngle(*prior_yaw) * 180.0 / kPi;
    if (ydeg > 8.0) return +1;
    if (ydeg < -8.0) return -1;
    return 0;
}

// Evaluate independent hypotheses [0, n) speculatively, `chunk` at a time in parallel, then
// commit them strictly in index order; commit(i) returning false stops the search. Every
// decision (best-so-far, early exits) happens in commit(), so the outcome is identical to the
// plain sequential loop -- chunk == 1 *is* that loop. Larger chunks trade some wasted
// evaluations after an early exit for much lower latency on frames that search everything.
template <class Eval, class Commit>
void speculateInOrder(std::size_t n, std::size_t chunk, const Eval& eval, const Commit& commit) {
    chunk = std::max<std::size_t>(1, chunk);
    for (std::size_t i0 = 0; i0 < n; i0 += chunk) {
        const std::size_t i1 = std::min(n, i0 + chunk);
        if (i1 - i0 > 1) {
            cv::parallel_for_(
                cv::Range(static_cast<int>(i0), static_cast<int>(i1)),
                [&eval](const cv::Range& r) {
                    for (int i = r.start; i < r.end; ++i) eval(static_cast<std::size_t>(i));
                },
                static_cast<double>(i1 - i0));
        } else {
            eval(i0);
        }
        for (std::size_t i = i0; i < i1; ++i)
            if (!commit(i)) return;
    }
}

// Evaluate masked Dice overlap + outside leakage for partially occluded/clipped digits.
double evalPartialTemplate(const cv::Mat& cand_bin, const cv::Mat& tmpl_bin, const cv::Mat& tmpl_dil,
                           const std::array<cv::Point2f, 4>& corners, cv::Size frame_sz, int side,
                           double min_cov, double max_leak, double min_dice) {
    if (cand_bin.rows != 28 || cand_bin.cols != 28 || tmpl_bin.rows != 28 || tmpl_bin.cols != 28 ||
        tmpl_dil.rows != 28 || tmpl_dil.cols != 28) {
        return 0.0;
    }
    const cv::Point2f src[4] = {corners[0], corners[1], corners[2], corners[3]};
    const cv::Point2f dst[4] = {{0.f, 19.f}, {0.f, 7.f}, {31.f, 7.f}, {31.f, 19.f}};
    cv::Mat Hinv = cv::getPerspectiveTransform(dst, src);
    const double* h = Hinv.ptr<double>(0);

    int col_nz[28] = {};
    bool col_in[28] = {};
    for (int x = 3; x < 25; ++x) {
        int in_cnt = 0;
        const double wx = x + 2.0;  // roi_bgr starts at x=2 inside 32x28 strip
        for (int y = 2; y < 26; ++y) {
            const double d = h[6] * wx + h[7] * y + h[8];
            if (std::abs(d) > 1e-6) {
                const double ix = (h[0] * wx + h[1] * y + h[2]) / d;
                const double iy = (h[3] * wx + h[4] * y + h[5]) / d;
                if (ix >= 1.0 && ix < frame_sz.width - 1.0 && iy >= 1.0 &&
                    iy < frame_sz.height - 1.0) {
                    ++in_cnt;
                    if (cand_bin.at<uchar>(y, x) > 128) ++col_nz[x];
                }
            }
        }
        col_in[x] = (in_cnt >= 16);
    }

    int x_lo = 3, x_hi = 24;
    if (side < 0) {
        while (x_lo < x_hi && (!col_in[x_lo] || col_nz[x_lo] <= 1)) ++x_lo;
    } else {
        while (x_hi > x_lo && (!col_in[x_hi] || col_nz[x_hi] <= 1)) --x_hi;
    }
    if (x_hi - x_lo + 1 < 10) return 0.0;

    double total_tmpl = 0.0, vis_tmpl = 0.0, vis_cand = 0.0, inter = 0.0, leak_fg = 0.0;
    for (int y = 2; y < 26; ++y) {
        const uchar* tb = tmpl_bin.ptr<uchar>(y);
        const uchar* td = tmpl_dil.ptr<uchar>(y);
        const uchar* cb = cand_bin.ptr<uchar>(y);
        for (int x = 3; x < 25; ++x) {
            const bool t = tb[x] > 128;
            if (t) total_tmpl += 1.0;
            if (x < x_lo || x > x_hi) continue;
            const bool c = cb[x] > 128;
            if (t) vis_tmpl += 1.0;
            if (c) {
                vis_cand += 1.0;
                if (t) inter += 1.0;
                if (td[x] <= 128) leak_fg += 1.0;
            }
        }
    }
    if (total_tmpl < 50.0 || vis_tmpl < 45.0 || vis_cand < 40.0) return 0.0;
    const double cov = vis_tmpl / total_tmpl;
    const double leak = leak_fg / std::max(1.0, vis_cand);
    if (cov < min_cov || leak > max_leak) return 0.0;
    const double dice = 2.0 * inter / (vis_tmpl + vis_cand);
    return dice >= min_dice ? dice : 0.0;
}

struct DigitBox {
    cv::Rect rect;
    double score = 0.0;
};

// The digit search works on its crop shrunk to <= 240 px wide. Shrinking is the slowest step of
// the search, so it is split out: the crops of several searches can be shrunk together in row
// bands on all threads (fillDigitCrops) before the searches themselves run in parallel.
struct DigitCrop {
    cv::Rect sr;          // clipped search rectangle; empty = too small to search
    double s_down = 1.0;  // shrink factor
    cv::Mat small;        // the shrunk crop (a view of the frame when not shrunk)
    bool banded = false;  // small is allocated and filled by fillDigitCropRows
};

DigitCrop makeDigitCrop(const cv::Mat& bgr, const cv::Rect& search_raw) {
    DigitCrop c;
    c.sr = search_raw & cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (c.sr.width < 16 || c.sr.height < 12) {
        c.sr = cv::Rect();
        return c;
    }
    c.s_down = (c.sr.width > 240) ? (240.0 / c.sr.width) : 1.0;
    const cv::Mat sub = bgr(c.sr);
    if (c.s_down < 0.99) {
        // Same pixels as cv::resize(INTER_AREA), about twice as fast; OpenCV's own integer-ratio
        // fast path is used where the exact re-implementation does not apply.
        c.small.create(resizeAreaSize(sub.size(), c.s_down), CV_8UC3);
        c.banded = resizeAreaExactRows(sub, c.small, c.s_down, 0, 0);
        if (!c.banded) cv::resize(sub, c.small, cv::Size(), c.s_down, c.s_down, cv::INTER_AREA);
    } else {
        c.small = sub;
    }
    return c;
}

void fillDigitCropRows(const cv::Mat& bgr, DigitCrop& c, int row0, int row1) {
    if (c.banded) resizeAreaExactRows(bgr(c.sr), c.small, c.s_down, row0, row1);
}

// Shrinks every crop, splitting each into row bands so that all threads take part.
void fillDigitCrops(const cv::Mat& bgr, std::vector<DigitCrop*>& crops) {
    struct Band {
        DigitCrop* c;
        int r0, r1;
    };
    std::vector<Band> bands;
    for (DigitCrop* c : crops) {
        if (!c->banded) continue;
        const int rows = c->small.rows, step = std::max(16, rows / 6);
        for (int r = 0; r < rows; r += step) bands.push_back({c, r, std::min(rows, r + step)});
    }
    if (bands.size() <= 1) {
        for (const Band& b : bands) fillDigitCropRows(bgr, *b.c, b.r0, b.r1);
        return;
    }
    cv::parallel_for_(cv::Range(0, static_cast<int>(bands.size())), [&](const cv::Range& r) {
        for (int i = r.start; i < r.end; ++i) fillDigitCropRows(bgr, *bands[i].c, bands[i].r0, bands[i].r1);
    }, static_cast<double>(bands.size()));
}

// Locate high-local-contrast achromatic white digits surrounded by dark armor plastic, in a crop
// prepared (and filled) by makeDigitCrop / fillDigitCrop*.
bool findDigitBoxesIn(const DigitCrop& crop, double min_w, double max_w, double min_h, double max_h,
                      std::vector<DigitBox>& out) {
    out.clear();
    if (crop.sr.empty()) return false;
    const cv::Rect sr = crop.sr;
    const double s_down = crop.s_down;
    const cv::Mat& sub_s = crop.small;

    // Fused pass: achromatic white component with colored LED glare rejection (|B - R| > 28).
    cv::Mat w_s(sub_s.rows, sub_s.cols, CV_8UC1);
    for (int y = 0; y < sub_s.rows; ++y) {
        const uchar* src = sub_s.ptr<uchar>(y);
        uchar* dst = w_s.ptr<uchar>(y);
        for (int x = 0; x < sub_s.cols; ++x) {
            const int b = src[3 * x], g = src[3 * x + 1], r = src[3 * x + 2];
            dst[x] = (std::abs(b - r) > 28) ? 0
                                            : static_cast<uchar>(std::min(b, std::min(g, r)));
        }
    }

    cv::Mat w_blur;
    cv::GaussianBlur(w_s, w_blur, {3, 3}, 0.8);

    double mn = 0.0, mx = 0.0;
    cv::minMaxLoc(w_blur, &mn, &mx);
    if (mx - mn < 2.0) return false;
    cv::Mat w_norm;
    if (mx < 80.0) {
        w_blur.convertTo(w_norm, CV_8U, 255.0 / std::max(2.0, mx), 0.0);
    } else {
        w_norm = w_blur;
    }

    const int blk =
        std::clamp((static_cast<int>(std::min(w_norm.cols, w_norm.rows) * 0.45) | 1), 15, 61);
    cv::Mat bw;
    cv::adaptiveThreshold(w_norm, bw, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, blk, -10.0);
    static const cv::Mat k22 = cv::getStructuringElement(cv::MORPH_RECT, {2, 2});
    cv::morphologyEx(bw, bw, cv::MORPH_OPEN, k22);

    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(bw, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const double inv_s = 1.0 / s_down;
    for (const auto& c : cs) {
        const cv::Rect r_s = cv::boundingRect(c);
        const cv::Rect r(cvRound(r_s.x * inv_s), cvRound(r_s.y * inv_s),
                         cvRound(r_s.width * inv_s), cvRound(r_s.height * inv_s));
        if (r.width < min_w || r.width > max_w || r.height < min_h || r.height > max_h) continue;
        const int touch = (r_s.x <= 1) + (r_s.y <= 1) +
                          (r_s.x + r_s.width >= bw.cols - 1) +
                          (r_s.y + r_s.height >= bw.rows - 1);
        if (touch >= 3) continue;
        const double fill = cv::contourArea(c) / std::max(1.0, static_cast<double>(r_s.area()));
        if (fill < 0.14 || fill > 0.82) continue;

        const int px = std::max(3, r_s.width / 5);
        const int py = std::max(2, r_s.height / 4);
        const cv::Rect outer = cv::Rect(r_s.x - px, r_s.y - py, r_s.width + 2 * px, r_s.height + 2 * py) &
                               cv::Rect(0, 0, w_norm.cols, w_norm.rows);
        const double in_m = cv::mean(w_norm(r_s), bw(r_s))[0];

        int hist[256] = {};
        int ring_cnt = 0;
        for (int yy = outer.y; yy < outer.y + outer.height; ++yy) {
            const uchar* wp = w_norm.ptr<uchar>(yy);
            const bool in_y = (yy >= r_s.y && yy < r_s.y + r_s.height);
            for (int xx = outer.x; xx < outer.x + outer.width; ++xx) {
                if (in_y && xx >= r_s.x && xx < r_s.x + r_s.width) continue;
                ++hist[wp[xx]];
                ++ring_cnt;
            }
        }
        if (ring_cnt < 10) continue;
        int acc = 0, med_v = 0;
        const int half_cnt = ring_cnt / 2;
        for (int v = 0; v < 256; ++v) {
            acc += hist[v];
            if (acc > half_cnt) { med_v = v; break; }
        }
        const double out_med = static_cast<double>(med_v);
        if (in_m - out_med < 25.0) continue;

        const double cx_rel = std::abs((r_s.x + 0.5 * r_s.width) / std::max(1, bw.cols) - 0.5);
        const double sc = (in_m - out_med) * std::sqrt(static_cast<double>(r.area())) * (1.0 - 0.8 * cx_rel);
        out.push_back({cv::Rect(sr.x + r.x, sr.y + r.y, r.width, r.height), sc});
    }
    std::sort(out.begin(), out.end(),
              [](const DigitBox& a, const DigitBox& b) { return a.score > b.score; });
    return !out.empty();
}

bool findDigitBoxes(const cv::Mat& bgr, const cv::Rect& search_raw, double min_w, double max_w,
                    double min_h, double max_h, std::vector<DigitBox>& out) {
    DigitCrop crop = makeDigitCrop(bgr, search_raw);
    fillDigitCropRows(bgr, crop, 0, crop.small.rows);
    return findDigitBoxesIn(crop, min_w, max_w, min_h, max_h, out);
}

Light makeSynthBar(const cv::Point2f& c, float hh, Color color, const Light* ref_bar,
                   bool exact_ref = false) {
    Light l;
    l.color = color;
    l.center = c;
    l.top = {c.x, c.y - hh};
    l.bottom = {c.x, c.y + hh};
    l.length = std::max(4.0f, ref_bar ? (exact_ref ? ref_bar->length
                                                   : std::max(ref_bar->length, 2.0f * hh))
                                      : 2.0f * hh);
    l.width = ref_bar ? std::max(2.0f, ref_bar->width) : std::max(2.0f, 0.12f * l.length);
    l.tilt_deg = 0.0f;
    return l;
}

bool evalDigitQuad(const cv::Mat& img, NumberClassifier& classifier, const cv::Rect& db,
                   const cv::Point2f* lc_in, const cv::Point2f* rc_in,
                   const Light* l_ref, const Light* r_ref, float bar_h_ratio,
                   float armor_w_ratio, Color enemy_color,
                   const std::vector<std::string>& ignore_classes, bool is_tracking,
                   const std::string& target_label, double min_conf, ArmorDetection& out) {
    const float cx = db.x + 0.5f * db.width;
    const float cy = db.y + 0.5f * db.height;
    float best_conf = -1.f;
    bool found = false;

    const auto tryQuad = [&](const cv::Point2f& lc, const cv::Point2f& rc, float hh) {
        if (rc.x - lc.x < 12.f || hh < 2.f) return;
        if (lc.x < -0.35f * (rc.x - lc.x) || rc.x > img.cols + 0.35f * (rc.x - lc.x)) return;
        ArmorDetection ad;
        ad.type = ArmorType::SMALL;
        ad.color = enemy_color;
        ad.single_light = (!lc_in != !rc_in);
        if (ad.single_light) ad.real_bar = lc_in ? +1 : -1;
        ad.digit_only = (!lc_in && !rc_in);
        ad.corners = {{{lc.x, lc.y + hh}, {lc.x, lc.y - hh}, {rc.x, rc.y - hh}, {rc.x, rc.y + hh}}};
        ad.center = 0.5f * (lc + rc);
        ad.left = makeSynthBar(lc, hh, enemy_color, l_ref, ad.single_light);
        ad.right = makeSynthBar(rc, hh, enemy_color, r_ref, ad.single_light);
        if (ad.single_light) {
            const float real_len = std::max(4.0f, l_ref ? l_ref->length : r_ref->length);
            const float sep = static_cast<float>(cv::norm(rc - lc));
            const float synth_len = (sep / std::max(1.0f, real_len) <= 3.0f)
                                        ? std::max(4.0f, std::min(2.0f * hh, 0.95f * real_len))
                                        : std::max(4.0f, 2.0f * hh);
            if (!l_ref) ad.left.length = synth_len;
            else ad.right.length = synth_len;
        }
        if (!classifier.classifyOne(img, ad, 12)) return;
        const int nz = cv::countNonZero(ad.number_img);
        if (nz < 65 || nz > 460 || isRejectedLabel(ad.number, ignore_classes)) return;
        if (!is_tracking && (ad.number == "guard" || ad.number == "outpost")) return;
        if (is_tracking && !target_label.empty() && ad.number != target_label) return;
        if (ad.confidence >= min_conf && ad.confidence > best_conf) {
            best_conf = ad.confidence;
            out = std::move(ad);
            found = true;
        }
    };

    if (lc_in && rc_in) {
        const float mid_y = 0.5f * (lc_in->y + rc_in->y);
        const float pair_dx = rc_in->x - lc_in->x;
        const float avg_bar = 0.5f * (l_ref->length + r_ref->length);
        const float h_digit = db.height * bar_h_ratio;
        if (std::abs(cy - mid_y) > std::max(0.85f * avg_bar, 0.30f * pair_dx)) return false;
        if (h_digit < 0.35f * avg_bar || h_digit > 3.5f * avg_bar) return false;
        const float half_dy = 0.5f * (rc_in->y - lc_in->y);
        for (float mult : {1.0f, 0.88f, 1.12f}) {
            const float hh = 0.5f * h_digit * mult;
            tryQuad({lc_in->x, cy - half_dy}, {rc_in->x, cy + half_dy}, hh);
            if (best_conf >= 0.92f) break;
        }
    } else if (lc_in || rc_in) {
        const Light* real_bar = lc_in ? l_ref : r_ref;
        const cv::Point2f& bar_c = lc_in ? *lc_in : *rc_in;
        const float dx_bar = lc_in ? (cx - bar_c.x) : (bar_c.x - cx);
        const float w_center = 2.0f * dx_bar;
        const float w_digit = db.width * armor_w_ratio;
        const float h_digit = db.height * bar_h_ratio;
        if (dx_bar < 10.f || !real_bar) return false;
        // 1) Vertical alignment between digit center and observed bar
        if (std::abs(cy - bar_c.y) > std::max(0.55f * real_bar->length, 0.35f * w_center)) return false;
        // 2) Planar projective height invariant (holds under both yaw and steep pitch)
        if (h_digit < 0.42f * real_bar->length || h_digit > 2.4f * real_bar->length) return false;
        // 3) Horizontal bar-to-digit centering invariant
        if (w_center < 0.60f * w_digit || w_center > 1.55f * w_digit) return false;

        const float uw = 0.65f * w_center + 0.35f * w_digit;
        const float hh = 0.5f * h_digit;
        const float dy_lm = std::clamp(2.0f * (cy - bar_c.y), -0.45f * uw, 0.45f * uw);
        if (lc_in) {
            tryQuad({bar_c.x, bar_c.y}, {bar_c.x + uw, bar_c.y + dy_lm}, hh);
            if (best_conf < 0.90f && std::abs(dy_lm) > 3.0f) {
                tryQuad({bar_c.x, cy}, {bar_c.x + uw, cy}, hh);
            }
        } else {
            tryQuad({bar_c.x - uw, bar_c.y + dy_lm}, {bar_c.x, bar_c.y}, hh);
            if (best_conf < 0.90f && std::abs(dy_lm) > 3.0f) {
                tryQuad({bar_c.x - uw, cy}, {bar_c.x, cy}, hh);
            }
        }
    } else {
        const float hw = 0.5f * db.width * armor_w_ratio;
        const float hh = 0.5f * db.height * bar_h_ratio;
        for (float slope : {0.0f, -0.14f, +0.14f}) {
            const float hdy = slope * hw;
            tryQuad({cx - hw, cy - hdy}, {cx + hw, cy + hdy}, hh);
            if (best_conf >= 0.93f) break;
        }
    }
    return found;
}

}  // namespace

namespace {

bool readVarint(const uint8_t* data, std::size_t end, std::size_t& pos, uint64_t& val) {
    val = 0;
    int shift = 0;
    while (pos < end && shift < 64) {
        const uint8_t b = data[pos++];
        val |= static_cast<uint64_t>(b & 0x7fu) << shift;
        if ((b & 0x80u) == 0) return true;
        shift += 7;
    }
    return false;
}

bool skipField(const uint8_t* data, std::size_t end, std::size_t& pos, uint32_t wt) {
    uint64_t len = 0;
    switch (wt) {
        case 0: return readVarint(data, end, pos, len);
        case 1:
            if (pos + 8 > end) return false;
            pos += 8;
            return true;
        case 2:
            if (!readVarint(data, end, pos, len) || len > end - pos) return false;
            pos += static_cast<std::size_t>(len);
            return true;
        case 5:
            if (pos + 4 > end) return false;
            pos += 4;
            return true;
        default: return false;
    }
}

struct OnnxTensor {
    std::vector<int64_t> dims;
    int data_type = 0;
    std::vector<float> vals;
};

struct OnnxNode {
    std::string op_type;
    std::vector<std::string> inputs;
    int trans_b = 0;
    float alpha = 1.0f;
    float beta = 1.0f;
};

bool parseTensorProto(const uint8_t* data, std::size_t start, std::size_t end, std::string& name,
                      OnnxTensor& out) {
    std::size_t raw_pos = 0, raw_len = 0;
    std::size_t pos = start;
    while (pos < end) {
        uint64_t tag = 0;
        if (!readVarint(data, end, pos, tag)) return false;
        const uint32_t fn = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (fn == 1 && wt == 0) {
            uint64_t d = 0;
            if (!readVarint(data, end, pos, d)) return false;
            out.dims.push_back(static_cast<int64_t>(d));
        } else if (fn == 1 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, end, pos, len) || len > end - pos) return false;
            const std::size_t sub_end = pos + static_cast<std::size_t>(len);
            while (pos < sub_end) {
                uint64_t d = 0;
                if (!readVarint(data, sub_end, pos, d)) return false;
                out.dims.push_back(static_cast<int64_t>(d));
            }
        } else if (fn == 2 && wt == 0) {
            uint64_t dt = 0;
            if (!readVarint(data, end, pos, dt)) return false;
            out.data_type = static_cast<int>(dt);
        } else if (fn == 4 && wt == 5) {
            if (pos + 4 > end) return false;
            float v = 0.f;
            std::memcpy(&v, data + pos, 4);
            out.vals.push_back(v);
            pos += 4;
        } else if (fn == 4 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, end, pos, len) || len > end - pos || (len % 4) != 0) return false;
            const std::size_t cnt = static_cast<std::size_t>(len / 4);
            const std::size_t old_n = out.vals.size();
            out.vals.resize(old_n + cnt);
            if (cnt > 0) std::memcpy(out.vals.data() + old_n, data + pos, cnt * 4);
            pos += static_cast<std::size_t>(len);
        } else if (fn == 8 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, end, pos, len) || len > end - pos) return false;
            name.assign(reinterpret_cast<const char*>(data + pos), static_cast<std::size_t>(len));
            pos += static_cast<std::size_t>(len);
        } else if (fn == 9 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, end, pos, len) || len > end - pos) return false;
            raw_pos = pos;
            raw_len = static_cast<std::size_t>(len);
            pos += raw_len;
        } else {
            if (!skipField(data, end, pos, wt)) return false;
        }
    }
    if (out.data_type == 1 && out.vals.empty() && raw_len > 0 && (raw_len % 4) == 0) {
        const std::size_t cnt = raw_len / 4;
        out.vals.resize(cnt);
        std::memcpy(out.vals.data(), data + raw_pos, raw_len);
    }
    return true;
}

bool parseNodeProto(const uint8_t* data, std::size_t start, std::size_t end, OnnxNode& node) {
    std::size_t pos = start;
    while (pos < end) {
        uint64_t tag = 0;
        if (!readVarint(data, end, pos, tag)) return false;
        const uint32_t fn = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (fn == 1 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, end, pos, len) || len > end - pos) return false;
            node.inputs.emplace_back(reinterpret_cast<const char*>(data + pos),
                                     static_cast<std::size_t>(len));
            pos += static_cast<std::size_t>(len);
        } else if (fn == 4 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, end, pos, len) || len > end - pos) return false;
            node.op_type.assign(reinterpret_cast<const char*>(data + pos),
                                static_cast<std::size_t>(len));
            pos += static_cast<std::size_t>(len);
        } else if (fn == 5 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, end, pos, len) || len > end - pos) return false;
            const std::size_t a_end = pos + static_cast<std::size_t>(len);
            std::string aname;
            float af = 0.f;
            int64_t ai = 0;
            bool has_f = false, has_i = false;
            while (pos < a_end) {
                uint64_t atag = 0;
                if (!readVarint(data, a_end, pos, atag)) return false;
                const uint32_t afn = static_cast<uint32_t>(atag >> 3);
                const uint32_t awt = static_cast<uint32_t>(atag & 7u);
                if (afn == 1 && awt == 2) {
                    uint64_t alen = 0;
                    if (!readVarint(data, a_end, pos, alen) || alen > a_end - pos) return false;
                    aname.assign(reinterpret_cast<const char*>(data + pos),
                                 static_cast<std::size_t>(alen));
                    pos += static_cast<std::size_t>(alen);
                } else if (afn == 2 && awt == 5) {
                    if (pos + 4 > a_end) return false;
                    std::memcpy(&af, data + pos, 4);
                    has_f = true;
                    pos += 4;
                } else if (afn == 3 && awt == 0) {
                    uint64_t v = 0;
                    if (!readVarint(data, a_end, pos, v)) return false;
                    ai = static_cast<int64_t>(v);
                    has_i = true;
                } else {
                    if (!skipField(data, a_end, pos, awt)) return false;
                }
            }
            if (aname == "transB" && has_i) node.trans_b = static_cast<int>(ai);
            else if (aname == "alpha" && has_f) node.alpha = af;
            else if (aname == "beta" && has_f) node.beta = af;
        } else {
            if (!skipField(data, end, pos, wt)) return false;
        }
    }
    return true;
}

}  // namespace

bool TinyOnnxMlp::load(const std::string& onnx_path) {
    layers_.clear();
    w0_col_.clear();
    max_dim_ = 0;
    if (onnx_path.empty()) return false;

    std::ifstream in(onnx_path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamsize fsize = in.tellg();
    if (fsize <= 0 || fsize > 64 * 1024 * 1024) return false;
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<std::size_t>(fsize));
    if (!in.read(reinterpret_cast<char*>(buf.data()), fsize)) return false;

    const uint8_t* data = buf.data();
    const std::size_t end = buf.size();
    std::size_t graph_start = 0, graph_end = 0;
    std::size_t pos = 0;
    while (pos < end) {
        uint64_t tag = 0;
        if (!readVarint(data, end, pos, tag)) return false;
        const uint32_t fn = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (fn == 7 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, end, pos, len) || len > end - pos) return false;
            graph_start = pos;
            graph_end = pos + static_cast<std::size_t>(len);
            break;
        }
        if (!skipField(data, end, pos, wt)) return false;
    }
    if (graph_end <= graph_start) return false;

    std::unordered_map<std::string, OnnxTensor> inits;
    std::vector<OnnxNode> nodes;
    pos = graph_start;
    while (pos < graph_end) {
        uint64_t tag = 0;
        if (!readVarint(data, graph_end, pos, tag)) return false;
        const uint32_t fn = static_cast<uint32_t>(tag >> 3);
        const uint32_t wt = static_cast<uint32_t>(tag & 7u);
        if (fn == 1 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, graph_end, pos, len) || len > graph_end - pos) return false;
            OnnxNode node;
            if (!parseNodeProto(data, pos, pos + static_cast<std::size_t>(len), node)) return false;
            nodes.push_back(std::move(node));
            pos += static_cast<std::size_t>(len);
        } else if (fn == 5 && wt == 2) {
            uint64_t len = 0;
            if (!readVarint(data, graph_end, pos, len) || len > graph_end - pos) return false;
            std::string name;
            OnnxTensor tensor;
            if (!parseTensorProto(data, pos, pos + static_cast<std::size_t>(len), name, tensor))
                return false;
            if (!name.empty()) inits.emplace(std::move(name), std::move(tensor));
            pos += static_cast<std::size_t>(len);
        } else {
            if (!skipField(data, graph_end, pos, wt)) return false;
        }
    }

    int max_dim = 0;
    for (const auto& n : nodes) {
        if (n.op_type == "Gemm") {
            if (n.inputs.size() < 2) return false;
            const auto wit = inits.find(n.inputs[1]);
            if (wit == inits.end() || wit->second.dims.size() != 2 || wit->second.data_type != 1)
                return false;
            const OnnxTensor& wt_t = wit->second;
            const int d0 = static_cast<int>(wt_t.dims[0]);
            const int d1 = static_cast<int>(wt_t.dims[1]);
            if (d0 <= 0 || d1 <= 0) return false;
            Layer layer;
            layer.out_dim = n.trans_b ? d0 : d1;
            layer.in_dim = n.trans_b ? d1 : d0;
            if (static_cast<int>(wt_t.vals.size()) != layer.out_dim * layer.in_dim) return false;
            layer.w.resize(static_cast<std::size_t>(layer.out_dim) * layer.in_dim);
            if (n.trans_b) {
                for (std::size_t k = 0; k < layer.w.size(); ++k)
                    layer.w[k] = wt_t.vals[k] * n.alpha;
            } else {
                for (int i = 0; i < layer.in_dim; ++i) {
                    for (int o = 0; o < layer.out_dim; ++o) {
                        layer.w[static_cast<std::size_t>(o) * layer.in_dim + i] =
                            wt_t.vals[static_cast<std::size_t>(i) * layer.out_dim + o] * n.alpha;
                    }
                }
            }
            layer.b.assign(static_cast<std::size_t>(layer.out_dim), 0.f);
            if (n.inputs.size() >= 3 && !n.inputs[2].empty()) {
                const auto bit = inits.find(n.inputs[2]);
                if (bit == inits.end() || static_cast<int>(bit->second.vals.size()) != layer.out_dim)
                    return false;
                for (int o = 0; o < layer.out_dim; ++o) {
                    layer.b[static_cast<std::size_t>(o)] =
                        bit->second.vals[static_cast<std::size_t>(o)] * n.beta;
                }
            }
            max_dim = std::max(max_dim, layer.out_dim);
            layers_.push_back(std::move(layer));
        } else if (n.op_type == "Relu") {
            if (layers_.empty()) return false;
            layers_.back().relu = true;
        } else if (n.op_type == "Flatten" || n.op_type == "Reshape" || n.op_type == "Identity") {
            // Shape-only: the input is already the flat 784-vector of the 28x28 image.
        } else if (n.op_type == "Softmax") {
            // forward() applies the softmax itself (the confidence is its maximum).
        } else {
            // Anything else (Sigmoid, BatchNorm, Add, MatMul, Conv...) would be silently skipped
            // and give wrong scores: refuse the model instead.
            layers_.clear();
            return false;
        }
    }

    if (layers_.empty() || layers_[0].in_dim != 784) {
        layers_.clear();
        return false;
    }
    for (std::size_t k = 1; k < layers_.size(); ++k) {
        if (layers_[k].in_dim != layers_[k - 1].out_dim) {
            layers_.clear();
            return false;
        }
    }
    const int out0 = layers_[0].out_dim;
    w0_col_.resize(static_cast<std::size_t>(784) * out0);
    for (int o = 0; o < out0; ++o) {
        for (int i = 0; i < 784; ++i) {
            w0_col_[static_cast<std::size_t>(i) * out0 + o] =
                layers_[0].w[static_cast<std::size_t>(o) * 784 + i];
        }
    }
    layers_[0].w.clear();
    layers_[0].w.shrink_to_fit();
    max_dim_ = max_dim;
    return true;
}

bool TinyOnnxMlp::forward(const cv::Mat& u8_28x28, int& best_idx, float& best_conf) const {
    if (!ok() || u8_28x28.rows != 28 || u8_28x28.cols != 28 || u8_28x28.type() != CV_8UC1) {
        return false;
    }
    thread_local std::vector<float> h0, h1;
    if (static_cast<int>(h0.size()) < max_dim_) {
        h0.resize(static_cast<std::size_t>(max_dim_));
        h1.resize(static_cast<std::size_t>(max_dim_));
    }
    const int out0 = layers_[0].out_dim;
    float* dst0 = h0.data();
    std::copy(layers_[0].b.begin(), layers_[0].b.end(), dst0);
    for (int y = 0; y < 28; ++y) {
        const uchar* p = u8_28x28.ptr<uchar>(y);
        for (int x = 0; x < 28; ++x) {
            const uchar pv = p[x];
            if (pv == 0) continue;
            const float* wrow = w0_col_.data() + static_cast<std::size_t>(y * 28 + x) * out0;
            if (pv == 255) {
                for (int o = 0; o < out0; ++o) dst0[o] += wrow[o];
            } else {
                const float scale = static_cast<float>(pv) * (1.0f / 255.0f);
                for (int o = 0; o < out0; ++o) dst0[o] += wrow[o] * scale;
            }
        }
    }
    if (layers_[0].relu) {
        for (int o = 0; o < out0; ++o)
            if (dst0[o] < 0.f) dst0[o] = 0.f;
    }

    float* cur = h0.data();
    float* nxt = h1.data();
    for (std::size_t li = 1; li < layers_.size(); ++li) {
        const Layer& L = layers_[li];
        for (int o = 0; o < L.out_dim; ++o) {
            const float* wrow = L.w.data() + static_cast<std::size_t>(o) * L.in_dim;
            float sum = L.b[static_cast<std::size_t>(o)];
            for (int i = 0; i < L.in_dim; ++i) sum += wrow[i] * cur[i];
            nxt[o] = (L.relu && sum < 0.f) ? 0.f : sum;
        }
        std::swap(cur, nxt);
    }

    const int n_cls = layers_.back().out_dim;
    float max_v = cur[0];
    int idx = 0;
    for (int o = 1; o < n_cls; ++o) {
        if (cur[o] > max_v) {
            max_v = cur[o];
            idx = o;
        }
    }
    float sum_exp = 0.f;
    for (int o = 0; o < n_cls; ++o) sum_exp += std::exp(cur[o] - max_v);
    best_idx = idx;
    best_conf = (sum_exp > 0.f) ? (1.0f / sum_exp) : 0.f;
    return std::isfinite(best_conf);
}

Light makeLight(const cv::RotatedRect& rect, Color color) {
    Light l;
    l.rect = rect;
    l.color = color;
    cv::Point2f p[4];
    rect.points(p);
    const double d01 = cv::norm(p[0] - p[1]);
    const double d12 = cv::norm(p[1] - p[2]);
    cv::Point2f a, b;
    if (d01 <= d12) {
        a = (p[0] + p[1]) * 0.5f;
        b = (p[2] + p[3]) * 0.5f;
        l.width = static_cast<float>(d01);
        l.length = static_cast<float>(d12);
    } else {
        a = (p[1] + p[2]) * 0.5f;
        b = (p[3] + p[0]) * 0.5f;
        l.width = static_cast<float>(d12);
        l.length = static_cast<float>(d01);
    }
    if (a.y > b.y) std::swap(a, b);
    l.top = a;
    l.bottom = b;
    l.center = (l.top + l.bottom) * 0.5f;
    l.tilt_deg = longAxisTiltDeg(l.top, l.bottom);
    return l;
}

// ---------------------------------------------------------------- classifier

NumberClassifier::NumberClassifier(const std::string& model_path, const std::string& label_path,
                                   double threshold, std::vector<std::string> ignore_classes,
                                   bool lowlight_enhance, bool allow_fallback)
    : threshold_(threshold),
      ignore_(std::move(ignore_classes)),
      lowlight_enhance_(lowlight_enhance),
      allow_fallback_(allow_fallback) {
    if (!model_path.empty()) mlp_.load(model_path);
    std::ifstream in(label_path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) labels_.push_back(line);
    }
}

namespace {

// Zero columns [x0, x1) of every row of an 8-bit single-channel 28-wide image.
void zeroCols(cv::Mat& m, int x0, int x1) {
    for (int y = 0; y < m.rows; ++y) std::memset(m.ptr<uchar>(y) + x0, 0, static_cast<std::size_t>(x1 - x0));
}

}  // namespace

cv::Mat NumberClassifier::extractNumber(const cv::Mat& bgr, const ArmorDetection& armor,
                                       int light_len) const {
    // Same warp as the reference implementation the model was trained with:
    // bars of light_len px (default 12) inside a 28 px tall strip, 32 px (small) / 52 px (large) wide.
    constexpr int kWarpH = 28, kSmallW = 32, kLargeW = 52;
    const int top_y = (kWarpH - light_len) / 2 - 1;
    const int bottom_y = top_y + light_len;
    const int warp_w = armor.type == ArmorType::SMALL ? kSmallW : kLargeW;
    const cv::Point2f src[4] = {armor.corners[0], armor.corners[1], armor.corners[2],
                                armor.corners[3]};
    const cv::Point2f dst[4] = {{0.f, float(bottom_y)}, {0.f, float(top_y)},
                                {float(warp_w - 1), float(top_y)},
                                {float(warp_w - 1), float(bottom_y)}};
    // Per-thread scratch: classifyOne() runs concurrently during parallel fallback search.
    thread_local cv::Mat warp_buf, roi_buf;
    cv::warpPerspective(bgr, warp_buf, cv::getPerspectiveTransform(src, dst), {warp_w, kWarpH});
    const cv::Mat roi_bgr = warp_buf(cv::Rect((warp_w - 28) / 2, 0, 28, 28));
    if (lowlight_enhance_) {
        uchar white_buf[28 * 28];
        // Histogram of the 18x20 core: exact order statistics without repeated nth_element.
        int core_hist[256] = {};
        for (int y = 0; y < 28; ++y) {
            const uchar* sp = roi_bgr.ptr<uchar>(y);
            uchar* wp = white_buf + y * 28;
            for (int x = 0; x < 28; ++x) {
                const uchar mn = std::min(sp[3 * x], std::min(sp[3 * x + 1], sp[3 * x + 2]));
                wp[x] = mn;
                if (y >= 4 && y < 24 && x >= 5 && x < 23) ++core_hist[mn];
            }
        }
        constexpr int n = 18 * 20;
        const auto nth = [&core_hist](double q) {
            const int idx = std::min(n - 1, static_cast<int>(n * q));
            int acc = 0;
            for (int v = 0; v < 256; ++v) {
                acc += core_hist[v];
                if (acc > idx) return v;
            }
            return 255;
        };
        const int p20 = nth(0.20);
        const int p92 = nth(0.92);
        const int p95 = nth(0.95);
        const int p98 = nth(0.98);
        if (p92 < 140 && (p98 - p20) >= 2) {
            cv::Mat white(28, 28, CV_8UC1, white_buf);
            cv::Mat src_w = white;
            cv::Mat blur_buf;
            if ((p95 - p20) <= 12) {
                // Suppress 1-LSB quantization speckles before high-gain contrast stretch.
                cv::GaussianBlur(white, blur_buf, {3, 3}, 0.8);
                src_w = blur_buf;
            }
            const double lo = static_cast<double>(p20);
            const double hi = static_cast<double>(std::max(p95, p20 + 2));
            const double scale = 255.0 / (hi - lo);
            src_w.convertTo(roi_buf, CV_8U, scale, -lo * scale);
            // Mask outer 3px left/right columns where saturated light-bar cores bleed in.
            zeroCols(roi_buf, 0, 3);
            zeroCols(roi_buf, 25, 28);
            const double C = ((p95 - p20) <= 8) ? -10.0 : -5.0;
            cv::Mat out;
            cv::adaptiveThreshold(roi_buf, out, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv::THRESH_BINARY, 19, C);
            // Zero border ring (3px side, 2px top/bottom) to suppress corner screws/edge glow.
            zeroCols(out, 0, 3);
            zeroCols(out, 25, 28);
            for (int y : {0, 1, 26, 27}) std::memset(out.ptr<uchar>(y), 0, 28);
            return out;
        }
        // NOTE: the template (and the model's training pipeline) used RGB2GRAY on
        // BGR frames. Kept identical for nominal bright frames.
        cv::cvtColor(roi_bgr, roi_buf, cv::COLOR_RGB2GRAY);
    } else {
        cv::cvtColor(roi_bgr, roi_buf, cv::COLOR_RGB2GRAY);
    }
    cv::Mat out;
    cv::adaptiveThreshold(roi_buf, out, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY,
                          19, -3);
    return out;
}

bool NumberClassifier::classifyOne(const cv::Mat& bgr, ArmorDetection& armor, int light_len) {
    calls_.inc();
    armor.number_img = extractNumber(bgr, armor, light_len);
    int idx = 0;
    float conf = 0.f;
    if (!mlp_.forward(armor.number_img, idx, conf)) {
        armor.number = "unknown";
        armor.confidence = 0.f;
        return false;
    }
    armor.confidence = conf;
    armor.number = idx < static_cast<int>(labels_.size()) ? labels_[idx] : "negative";
    return true;
}

void NumberClassifier::classify(const cv::Mat& bgr, std::vector<ArmorDetection>& armors,
                                std::vector<RejectedArmor>* rejected) {
    if (rejected) rejected->clear();
    if (!mlp_.ok()) {
        for (auto& a : armors) a.number = "unknown";
        return;
    }
    const auto validateArmor = [&](const ArmorDetection& a, double min_conf) -> std::string {
        if (a.confidence < min_conf) return "low_conf";
        for (const auto& ig : ignore_) {
            if (a.number == ig) return "ignore:" + a.number;
        }
        const bool mismatch = (a.type == ArmorType::LARGE)
                                  ? (a.number == "2" || a.number == "guard")
                                  : (a.number == "1" || a.number == "base");
        if (mismatch) return "size_mismatch";
        return "";
    };

    for (auto& armor : armors) {
        classifyOne(bgr, armor);
    }
    std::vector<ArmorDetection> kept;
    kept.reserve(armors.size());
    for (auto& a : armors) {
        std::string reason = validateArmor(a, threshold_);
        if (!reason.empty() && a.type == ArmorType::LARGE) {
            // Steep pitch shortens bars so small plates look wide (cr > large_plate_ratio);
            // retry SMALL warp before rejecting so both #4 classification and PnP width match.
            ArmorDetection cand = a;
            cand.type = ArmorType::SMALL;
            classifyOne(bgr, cand, 12);
            if (validateArmor(cand, threshold_).empty()) {
                a = std::move(cand);
                reason.clear();
            }
        }
        if (!reason.empty()) {
            const float avg = 0.5f * (a.left.length + a.right.length);
            const float cr =
                static_cast<float>(cv::norm(a.right.center - a.left.center)) / std::max(1.f, avg);
            if (cr > 2.9f) {
                ArmorDetection cand = a;
                cand.type = ArmorType::SMALL;
                classifyOne(bgr, cand, 10);
                if (validateArmor(cand, std::max(threshold_, 0.65)).empty()) {
                    a = std::move(cand);
                    reason.clear();
                }
            }
        }
        if (!reason.empty() && upside_down_) {
            // Plate turned past 90 deg about its normal (turned over by hand, robot on its
            // side): the bars pair up exactly as for an upright plate, but the warp shows the
            // digit upside down. Warp it half-turned (corner order rotated by two) and read again.
            // The corners themselves stay: the half-turn relabelling maps the plate model onto
            // itself, so PnP still returns the true centre and normal.
            ArmorDetection cand = a;
            cand.corners = {a.corners[2], a.corners[3], a.corners[0], a.corners[1]};
            classifyOne(bgr, cand);
            if (validateArmor(cand, upside_down_min_conf_).empty()) {
                cand.corners = a.corners;
                a = std::move(cand);
                reason.clear();
            }
        }
        if (reason.empty()) {
            kept.push_back(std::move(a));
        } else {
            if (rejected) {
                rejected->push_back({a, a.corners, a.number, a.confidence, a.number_img, reason});
            }
            if (allow_fallback_) {
                // Debug aid: keep the unverified pair. Its label is whatever the classifier read
                // (never a hard-coded plate number), or "unknown" when that label is not usable.
                if (a.number == "negative" || a.number.empty() ||
                    std::find(ignore_.begin(), ignore_.end(), a.number) != ignore_.end())
                    a.number = "unknown";
                a.confidence = std::max(a.confidence, 0.5f);
                kept.push_back(std::move(a));
            }
        }
    }
    armors = std::move(kept);
}

// ---------------------------------------------------------------- detector

Detector::Detector(const DetectorConfig& cfg)
    : cfg_(cfg),
      classifier_(cfg.model_path, cfg.label_path, cfg.classify_threshold, cfg.ignore_classes,
                  cfg.lowlight_number_enhance, cfg.allow_unclassified_fallback) {
    classifier_.setUpsideDown(cfg.upside_down_enable, cfg.upside_down_min_conf);
}

void Detector::setConfig(const DetectorConfig& cfg) {
    if (cfg.model_path != cfg_.model_path || cfg.label_path != cfg_.label_path) {
        Detector replacement(cfg);
        *this = std::move(replacement);
        return;
    }
    cfg_ = cfg;
    classifier_.setThreshold(cfg.classify_threshold);
    classifier_.setIgnoreClasses(cfg.ignore_classes);
    classifier_.setLowlightEnhance(cfg.lowlight_number_enhance);
    classifier_.setAllowFallback(cfg.allow_unclassified_fallback);
    classifier_.setUpsideDown(cfg.upside_down_enable, cfg.upside_down_min_conf);
    digit_only_streak_ = 0;
}

std::vector<Light> Detector::findLights(const cv::Mat& bgr, cv::Mat& mask,
                                          bool want_mask) const {
    const int rows = bgr.rows;
    const int cols = bgr.cols;
    if (rows <= 0 || cols <= 0) {
        if (want_mask) mask.release();
        return {};
    }
    const std::size_t need_bytes = static_cast<std::size_t>(rows) * cols;
    if (mask_vec_.size() < need_bytes) mask_vec_.resize(need_bytes);
    cv::Mat mask_buf(rows, cols, CV_8UC1, mask_vec_.data(), static_cast<std::size_t>(cols));

    double thr = cfg_.channel_diff_threshold;
    cv::Rect active_roi(0, 0, cols, rows);

    if (cfg_.channel_diff_adaptive) {
        std::vector<cv::Mat> ch;
        cv::split(bgr, ch);
        cv::Mat diff;
        if (cfg_.enemy_color == Color::RED)
            cv::subtract(ch[2], ch[0], diff);
        else
            cv::subtract(ch[0], ch[2], diff);
        cv::Scalar mean, stddev;
        cv::meanStdDev(diff, mean, stddev);
        thr = std::clamp(mean[0] + cfg_.channel_diff_k * stddev[0],
                         cfg_.channel_diff_min, cfg_.channel_diff_max);
        cv::threshold(diff, mask_buf, thr, 255, cv::THRESH_BINARY);
    } else if (bgr.type() != CV_8UC3) {
        std::vector<cv::Mat> ch;
        cv::split(bgr, ch);
        cv::Mat diff;
        if (cfg_.enemy_color == Color::RED)
            cv::subtract(ch[2], ch[0], diff);
        else
            cv::subtract(ch[0], ch[2], diff);
        cv::threshold(diff, mask_buf, thr, 255, cv::THRESH_BINARY);
    } else {
        const int hi = cfg_.enemy_color == Color::RED ? 2 : 0;
        const int lo = 2 - hi;
        const int t = static_cast<int>(thr);

        // Pass 1 (Pigeonhole read-only even-row pre-scan): every vertical segment of length >= 3
        // touches at least one even row, so empty frames skip threshold + morphology + contours.
        const int n_even = (rows + 1) / 2;
        if (static_cast<int>(even_hit_.size()) < n_even) even_hit_.resize(n_even);
#if defined(__SSSE3__)
        const ChannelDiff16 simd(hi, lo, t);
        // Vectorised, the two scans take ~30 us each on one thread, less than handing them to
        // the OpenCV pool and waking it every frame (measured 82 -> 57 us on 055806); staying on
        // the calling thread also keeps a real-time caller from waiting on normal-priority workers.
        constexpr std::size_t kSerialBytes = static_cast<std::size_t>(-1);
#else
        constexpr std::size_t kSerialBytes = 120000;
#endif
        auto scanEvenRange = [&](int ks, int ke) {
            for (int k = ks; k < ke; ++k) {
                const uchar* src = bgr.ptr<uchar>(2 * k);
                int hit = 0;
#if defined(__SSSE3__)
                hit = rowHasChannelDiff(src, cols, hi, lo, t);
#else
                for (int x = 0; x < cols && !hit; ++x)
                    hit = (static_cast<int>(src[3 * x + hi]) - src[3 * x + lo] > t);
#endif
                even_hit_[static_cast<std::size_t>(k)] = static_cast<uint8_t>(hit);
            }
        };
        if (need_bytes <= kSerialBytes) {
            scanEvenRange(0, n_even);
        } else {
            cv::parallel_for_(cv::Range(0, n_even), [&](const cv::Range& range) {
                scanEvenRange(range.start, range.end);
            });
        }

        int first_k = n_even, last_k = -1;
        for (int k = 0; k < n_even; ++k) {
            if (even_hit_[static_cast<std::size_t>(k)]) {
                if (first_k > k) first_k = k;
                last_k = k;
            }
        }
        if (first_k > last_k) {
            if (want_mask) {
                mask.create(rows, cols, CV_8UC1);
                mask.setTo(0);
            }
            return {};
        }

        // Pass 2: exact threshold only on active row band [y0, y1) and tighten X extent.
        const int y0 = std::max(0, 2 * first_k - 4);
        const int y1 = std::min(rows, 2 * last_k + 5);
        if (static_cast<int>(row_has_fg_.size()) < rows) row_has_fg_.resize(rows);
        if (static_cast<int>(row_x0_.size()) < rows) row_x0_.resize(rows);
        if (static_cast<int>(row_x1_.size()) < rows) row_x1_.resize(rows);
        std::fill(row_has_fg_.begin() + y0, row_has_fg_.begin() + y1, 0);

        // Thresholds the band and records each row's first / last foreground column, so the
        // horizontal extent needs no second pass over the mask.
        auto threshBand = [&](int ys, int ye) {
            for (int y = ys; y < ye; ++y) {
                const uchar* src = bgr.ptr<uchar>(y);
                uchar* dst = mask_buf.ptr<uchar>(y);
                int first = -1, last = -1;
                int x = 0;
#if defined(__SSSE3__)
                for (; x + 16 <= cols; x += 16) {
                    const __m128i m = simd.mask(src + 3 * x);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + x), m);
                    const int bits = _mm_movemask_epi8(m);
                    if (bits) {
                        if (first < 0) first = x + __builtin_ctz(static_cast<unsigned>(bits));
                        last = x + 31 - __builtin_clz(static_cast<unsigned>(bits));
                    }
                }
#endif
                for (; x < cols; ++x) {
                    const uchar v =
                        (static_cast<int>(src[3 * x + hi]) - src[3 * x + lo] > t) ? 255 : 0;
                    dst[x] = v;
                    if (v) {
                        if (first < 0) first = x;
                        last = x;
                    }
                }
                row_has_fg_[static_cast<std::size_t>(y)] = first >= 0 ? 255 : 0;
                row_x0_[static_cast<std::size_t>(y)] = first;
                row_x1_[static_cast<std::size_t>(y)] = last;
            }
        };
        if (static_cast<std::size_t>(y1 - y0) * cols <= kSerialBytes) {
            threshBand(y0, y1);
        } else {
            cv::parallel_for_(cv::Range(y0, y1), [&](const cv::Range& range) {
                threshBand(range.start, range.end);
            });
        }

        int min_y = y1, max_y = -1;
        int min_x = cols, max_x = -1;
        for (int y = y0; y < y1; ++y) {
            if (!row_has_fg_[static_cast<std::size_t>(y)]) continue;
            if (min_y > y) min_y = y;
            max_y = y;
            min_x = std::min(min_x, row_x0_[static_cast<std::size_t>(y)]);
            max_x = std::max(max_x, row_x1_[static_cast<std::size_t>(y)]);
        }
        if (max_x < min_x || max_y < min_y) {
            if (want_mask) {
                mask.create(rows, cols, CV_8UC1);
                mask.setTo(0);
            }
            return {};
        }
        const int ry0 = std::max(y0, min_y - 4);
        const int ry1 = std::min(y1, max_y + 5);
        const int rx0 = std::max(0, min_x - 6);
        const int rx1 = std::min(cols, max_x + 7);
        active_roi = cv::Rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
    }

    // Pass 3: exact bitwise 1x3 erode + 5x5 close ONLY inside active_roi using pre-allocated buffers.
    const int aw = active_roi.width;
    const int ah = active_roi.height;
    const std::size_t roi_bytes = static_cast<std::size_t>(aw) * ah;
    if (morph_vec1_.size() < roi_bytes) morph_vec1_.resize(roi_bytes);
    if (morph_vec2_.size() < roi_bytes) morph_vec2_.resize(roi_bytes);
    cv::Mat m1_r(ah, aw, CV_8UC1, morph_vec1_.data(), static_cast<std::size_t>(aw));
    cv::Mat m2_r(ah, aw, CV_8UC1, morph_vec2_.data(), static_cast<std::size_t>(aw));

    const bool top_is_img_edge = (active_roi.y == 0);
    const bool bot_is_img_edge = (active_roi.y + ah == rows);
    for (int ly = 0; ly < ah; ++ly) {
        const int gy = active_roi.y + ly;
        const uchar* cur = mask_buf.ptr<uchar>(gy) + active_roi.x;
        uchar* dst = m1_r.ptr<uchar>(ly);
        if (ly == 0 && !top_is_img_edge) {
            const uchar* up = mask_buf.ptr<uchar>(gy - 1) + active_roi.x;
            if (ah == 1 && bot_is_img_edge) {
                for (int x = 0; x < aw; ++x) dst[x] = cur[x] & up[x];
            } else {
                const uchar* dn = mask_buf.ptr<uchar>(gy + 1) + active_roi.x;
                for (int x = 0; x < aw; ++x) dst[x] = cur[x] & up[x] & dn[x];
            }
        } else if (ly == 0) {
            if (ah == 1 && bot_is_img_edge) {
                std::memcpy(dst, cur, static_cast<std::size_t>(aw));
            } else {
                const uchar* dn = mask_buf.ptr<uchar>(gy + 1) + active_roi.x;
                for (int x = 0; x < aw; ++x) dst[x] = cur[x] & dn[x];
            }
        } else if (ly + 1 == ah && bot_is_img_edge) {
            const uchar* up = mask_buf.ptr<uchar>(gy - 1) + active_roi.x;
            for (int x = 0; x < aw; ++x) dst[x] = cur[x] & up[x];
        } else {
            const uchar* up = mask_buf.ptr<uchar>(gy - 1) + active_roi.x;
            const uchar* dn = mask_buf.ptr<uchar>(gy + 1) + active_roi.x;
            for (int x = 0; x < aw; ++x) dst[x] = cur[x] & up[x] & dn[x];
        }
    }

    static const cv::Mat k5 = cv::getStructuringElement(cv::MORPH_RECT, {5, 5});
    cv::dilate(m1_r, m2_r, k5);
    cv::erode(m2_r, m1_r, k5);

    if (want_mask) {
        mask.create(rows, cols, CV_8UC1);
        mask.setTo(0);
        m1_r.copyTo(mask(active_roi));
    }

    contours_buf_.clear();
    cv::findContours(m1_r, contours_buf_, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE,
                     active_roi.tl());

    // A blob is one contour, or several merged fragments of the same bar.
    struct Blob {
        std::vector<cv::Point> pts;
        double area;
        cv::Rect box;
    };
    std::vector<Blob> blobs;
    blobs.reserve(contours_buf_.size());
    for (auto& c : contours_buf_) {
        const double area = cv::contourArea(c);
        // Fragments smaller than a whole bar may still be merged below; a
        // blob that stays unmerged keeps the original area >= 12 floor.
        if (area < (cfg_.merge_split_lights ? 4.0 : 12.0)) continue;
        blobs.push_back({std::move(c), area, cv::Rect()});
        blobs.back().box = cv::boundingRect(blobs.back().pts);
    }
    if (cfg_.merge_split_lights && blobs.size() > 1 && blobs.size() <= 400) {
        // Two fragments of one vertical bar: stacked (a above b), their x
        // ranges overlap by at least half the narrower one, similar widths,
        // and a vertical gap no larger than merge_max_gap_ratio times their
        // summed heights, and a bright (saturated) gap.
        const auto meanGray = [&bgr](const cv::Rect& r) {
            cv::Mat g;
            cv::cvtColor(bgr(r & cv::Rect(0, 0, bgr.cols, bgr.rows)), g, cv::COLOR_BGR2GRAY);
            return cv::mean(g)[0];
        };
        const auto mergeable = [this, &meanGray](const cv::Rect& a, const cv::Rect& b) {
            const cv::Rect& up = a.y <= b.y ? a : b;
            const cv::Rect& dn = a.y <= b.y ? b : a;
            const int x0 = std::max(up.x, dn.x);
            const int overlap = std::min(up.x + up.width, dn.x + dn.width) - x0;
            const int wmin = std::min(up.width, dn.width), wmax = std::max(up.width, dn.width);
            if (overlap < 0.5 * wmin || wmax > 2 * wmin) return false;
            const int gap = dn.y - (up.y + up.height);
            // Overlapping boxes are not stacked fragments of one bar.
            if (gap < 0) return false;
            // Each fragment must be at least as tall as wide-ish: horizontal
            // strips must not grow into "bars" by merging.
            if (up.height * 2 < up.width || dn.height * 2 < dn.width) return false;
            if (gap > cfg_.merge_max_gap_ratio * (up.height + dn.height)) return false;
            if (gap == 0) return true;
            // The physical signature of a saturation split: the gap is the
            // white-hot core, at least as bright as the fragments around it.
            // A bar and its floor reflection have a dark gap and stay apart.
            const double g_gap = meanGray(cv::Rect(x0, up.y + up.height, overlap, gap));
            return g_gap >= 0.5 * (meanGray(up) + meanGray(dn));
        };
        // Additive: the union is an EXTRA candidate and the fragments stay.
        // Stray light stacked on a real bar also passes the checks above
        // (measured: a thin streak over a bar on 4.avi frame 654), and
        // replacing the fragments then breaks a pair that was correct.
        // Pairing scores length agreement, so the better reading wins.
        const std::size_t n = blobs.size();
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                if (!mergeable(blobs[i].box, blobs[j].box)) continue;
                Blob u = blobs[i];
                u.pts.insert(u.pts.end(), blobs[j].pts.begin(), blobs[j].pts.end());
                u.area += blobs[j].area;
                u.box |= blobs[j].box;
                blobs.push_back(std::move(u));
            }
        }
        if (cfg_.saturated_core_merge) {
            // Saturated white-core horizontal split: an overexposed bar can
            // lose channel difference along its center ridge and split into
            // left/right colored edges separated by a very bright (>=220) core.
            const auto horizMergeable = [this, &meanGray](const cv::Rect& a, const cv::Rect& b) {
                const cv::Rect& lf = a.x <= b.x ? a : b;
                const cv::Rect& rt = a.x <= b.x ? b : a;
                if (lf.height < lf.width || rt.height < rt.width) return false;
                const int y0 = std::max(lf.y, rt.y);
                const int y_ov = std::min(lf.y + lf.height, rt.y + rt.height) - y0;
                const int hmin = std::min(lf.height, rt.height);
                const int hmax = std::max(lf.height, rt.height);
                if (y_ov < 0.7 * hmin || hmax > 1.5 * hmin) return false;
                const int h_gap = rt.x - (lf.x + lf.width);
                if (h_gap < 0 || h_gap > 1.5 * (lf.width + rt.width)) return false;
                if (h_gap == 0) return true;
                const double g_gap = meanGray(cv::Rect(lf.x + lf.width, y0, h_gap, y_ov));
                return g_gap >= cfg_.saturated_core_gray &&
                       g_gap >= 0.9 * std::max(meanGray(lf), meanGray(rt));
            };
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    if (!horizMergeable(blobs[i].box, blobs[j].box)) continue;
                    Blob u = blobs[i];
                    u.pts.insert(u.pts.end(), blobs[j].pts.begin(), blobs[j].pts.end());
                    u.area += blobs[j].area;
                    u.box |= blobs[j].box;
                    blobs.push_back(std::move(u));
                }
            }
        }
    }

    std::vector<Light> lights;
    for (const auto& b : blobs) {
        const double area = b.area;
        if (area < 8.0) continue;
        const cv::RotatedRect rect = cv::minAreaRect(b.pts);
        const float w = rect.size.width, h = rect.size.height;
        if (w < 0.8f || h < 0.8f) continue;
        const float len = std::max(w, h), thick = std::min(w, h);
        if (len < cfg_.min_light_length) continue;
        const float aspect = len / thick;
        if (aspect < cfg_.min_light_aspect || aspect > cfg_.max_light_aspect) continue;
        if (area / (w * h) < cfg_.min_fill_ratio) continue;
        Light l = makeLight(rect, cfg_.enemy_color);
        if (l.tilt_deg > cfg_.max_light_tilt_deg) continue;
        if (cfg_.reject_horizontal_lights && l.tilt_deg >= 45.f) continue;
        lights.push_back(l);
    }
    if (lights.size() > 40) {
        std::partial_sort(lights.begin(), lights.begin() + 40, lights.end(),
                          [](const Light& a, const Light& b) { return a.length > b.length; });
        lights.resize(40);
    }
    return lights;
}

bool Detector::containsOtherLight(const Light& a, const Light& b,
                                  const std::vector<Light>& lights) const {
    const std::vector<cv::Point2f> pts{a.top, a.bottom, b.top, b.bottom};
    const cv::Rect box = cv::boundingRect(pts);
    for (const auto& l : lights) {
        if (l.center == a.center || l.center == b.center) continue;
        // With merge_split_lights a merged bar coexists with its own
        // fragments; a light lying inside one of the pair's bars is that
        // bar's fragment, not "another light inside the plate".
        if (cfg_.merge_split_lights &&
            (a.rect.boundingRect2f().contains(l.center) || b.rect.boundingRect2f().contains(l.center)))
            continue;
        if (box.contains(l.top) || box.contains(l.bottom) || box.contains(l.center)) return true;
    }
    return false;
}

std::vector<ArmorDetection> Detector::matchLights(const std::vector<Light>& lights) const {
    struct Cand {
        ArmorDetection det;
        float score, width;
    };
    std::vector<Cand> cands;
    for (std::size_t i = 0; i < lights.size(); ++i) {
        for (std::size_t j = i + 1; j < lights.size(); ++j) {
            const Light* l = &lights[i];
            const Light* r = &lights[j];
            if (l->center.x > r->center.x) std::swap(l, r);

            const float angle_diff = std::abs(l->tilt_deg * (l->top.x < l->bottom.x ? 1 : -1) -
                                              r->tilt_deg * (r->top.x < r->bottom.x ? 1 : -1));
            const float lmax = std::max(l->length, r->length), lmin = std::min(l->length, r->length);
            if (lmin < 1.f || lmax / lmin > cfg_.max_length_ratio) continue;
            const cv::Point2f dc = r->center - l->center;
            const float dx = dc.x;
            const float dy = std::abs(dc.y);
            cv::Point2f ul = l->bottom - l->top;
            const float nl = static_cast<float>(cv::norm(ul));
            if (nl > 1e-3f) ul /= nl;
            cv::Point2f ur = r->bottom - r->top;
            const float nr = static_cast<float>(cv::norm(ur));
            if (nr > 1e-3f) ur /= nr;
            cv::Point2f u = ul + ur;
            const float nu = static_cast<float>(cv::norm(u));
            if (nu > 1e-3f) u /= nu;

            float eff_dx = dx;
            float eff_dy = dy;
            if (angle_diff <= cfg_.max_pair_angle_diff_deg && nu > 1e-3f) {
                const float along = std::abs(dc.x * u.x + dc.y * u.y);
                const float perp = std::abs(dc.x * (-u.y) + dc.y * u.x);
                eff_dy = std::min(dy, along);
                eff_dx = std::max(dx, perp);
            }
            const float avg = 0.5f * (l->length + r->length);
            if (dx <= 0.f || (eff_dy > cfg_.max_center_y_diff * avg && eff_dy > cfg_.max_pair_roll_ratio * eff_dx))
                continue;
            const float thick = 0.5f * (l->width + r->width);
            const float gap = eff_dx - thick;
            if (gap < cfg_.min_gap_ratio * avg || gap > cfg_.max_gap_ratio * avg) continue;
            const float plate_ratio = (eff_dx + thick) / avg;
            if (plate_ratio < cfg_.min_plate_ratio || plate_ratio > cfg_.max_plate_ratio) continue;
            const float pitch_t = std::clamp((plate_ratio - 2.7f) / 2.3f, 0.f, 1.f);
            const float max_ang_eff =
                cfg_.max_pair_angle_diff_deg +
                pitch_t * std::max(0.f, cfg_.pitch_pair_angle_diff_deg - cfg_.max_pair_angle_diff_deg);
            if (angle_diff > max_ang_eff) continue;
            if (cfg_.reject_contained_lights && containsOtherLight(*l, *r, lights)) continue;

            ArmorDetection d;
            d.left = *l;
            d.right = *r;
            d.color = l->color;
            const float center_ratio = static_cast<float>(cv::norm(dc)) / avg;
            d.type = center_ratio > cfg_.large_plate_ratio ? ArmorType::LARGE : ArmorType::SMALL;
            const float dy_denom =
                std::max(cfg_.max_center_y_diff * avg, cfg_.max_pair_roll_ratio * eff_dx);
            const float score = angle_diff / std::max(1.f, max_ang_eff) +
                                (lmax / lmin - 1.f) / (cfg_.max_length_ratio - 1.f) + eff_dy / dy_denom;
            cands.push_back({d, score, eff_dx + thick});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score < b.score; });
    std::vector<ArmorDetection> out;
    for (const auto& c : cands) {
        const cv::Point2f center = (c.det.left.center + c.det.right.center) * 0.5f;
        bool dup = false;
        for (const auto& k : out)
            if (cv::norm(k.center - center) < 0.5f * c.width) dup = true;
        // a light may belong to one armor only
        for (const auto& k : out)
            if (k.left.center == c.det.left.center || k.right.center == c.det.right.center ||
                k.left.center == c.det.right.center || k.right.center == c.det.left.center)
                dup = true;
        // ...and a merged bar and its own fragment are the same physical bar.
        if (cfg_.merge_split_lights && !dup) {
            const auto inside = [](const Light& x, const Light& y) {
                return x.rect.boundingRect2f().contains(y.center) ||
                       y.rect.boundingRect2f().contains(x.center);
            };
            for (const auto& k : out)
                for (const Light* used : {&k.left, &k.right})
                    if (inside(*used, c.det.left) || inside(*used, c.det.right)) dup = true;
        }
        if (dup) continue;
        ArmorDetection d = c.det;
        d.center = center;
        out.push_back(d);
    }
    return out;
}

// PCA symmetry axis + brightness-edge search along it (idea from FYT2024).
void Detector::refineCorners(const cv::Mat& bgr, Light& light) const {
    if (light.width < 2.5f || light.length < 8.f) return;
    cv::Rect box = light.rect.boundingRect();
    const int pad = std::max(2, cvRound(0.15f * light.length));
    box = cv::Rect(box.x - pad, box.y - pad, box.width + 2 * pad, box.height + 2 * pad) &
          cv::Rect(0, 0, bgr.cols, bgr.rows);
    if (box.area() < 9) return;
    // Gray is built per light on small patches instead of converting the
    // whole frame: cvtColor is pointwise, so patch pixels are identical to
    // the full-frame conversion, and every sample below is provably inside
    // its patch (or outside the frame, where the sampler returns 0, exactly
    // matching the previous full-frame sampling semantics).
    cv::Mat roi;
    cv::extractChannel(bgr(box), roi, (light.color == Color::RED) ? 2 : 0);
    const double mean = cv::mean(roi)[0];

    // intensity-weighted centroid and covariance. Pixels at or below the mean have weight
    // exactly 0 and add +0.0 to every sum, so skipping them (most of the padded box is dark
    // background) leaves the accumulation order and the result bit-identical.
    // The bright pixels are found once (16 at a time: for an integer p, p > mean <=> p > floor
    // of mean) and listed in scan order; both passes walk that list, so every sum adds the same
    // terms in the same order as a full scan.
    struct BrightPx {
        int x, y;
        double w;
    };
    thread_local std::vector<BrightPx> bright;
    bright.clear();
    const int floor_mean = static_cast<int>(std::floor(mean));
    double sw = 0, sx = 0, sy = 0;
    for (int y = 0; y < roi.rows; ++y) {
        const uchar* p = roi.ptr<uchar>(y);
        int x = 0;
#if defined(__SSE2__)
        if (floor_mean < 255) {
            const __m128i lim = _mm_set1_epi8(static_cast<char>(floor_mean + 1));
            for (; x + 16 <= roi.cols; x += 16) {
                const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + x));
                // v >= floor(mean) + 1  <=>  max(v, lim) == v
                int bits = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(v, lim), v));
                while (bits) {
                    const int xi = x + __builtin_ctz(static_cast<unsigned>(bits));
                    bits &= bits - 1;
                    const double w = p[xi] - mean;
                    sw += w, sx += w * xi, sy += w * y;
                    bright.push_back({xi, y, w});
                }
            }
        } else {
            x = roi.cols;  // nothing exceeds 255
        }
#endif
        for (; x < roi.cols; ++x) {
            if (!(p[x] > mean)) continue;
            const double w = p[x] - mean;
            sw += w, sx += w * x, sy += w * y;
            bright.push_back({x, y, w});
        }
    }
    if (sw <= 0) return;
    const double mx = sx / sw, my = sy / sw;
    double cxx = 0, cyy = 0, cxy = 0;
    for (const BrightPx& b : bright) {
        cxx += b.w * (b.x - mx) * (b.x - mx);
        cyy += b.w * (b.y - my) * (b.y - my);
        cxy += b.w * (b.x - mx) * (b.y - my);
    }
    // principal eigenvector of [[cxx cxy][cxy cyy]]
    const double theta = 0.5 * std::atan2(2 * cxy, cxx - cyy);
    cv::Point2f axis(static_cast<float>(std::cos(theta)), static_cast<float>(std::sin(theta)));
    if (std::abs(axis.y) < 0.5f) return;  // not a vertical-ish bar; keep the rect corners
    if (axis.y > 0) axis = -axis;         // point upward
    const cv::Point2f centroid(static_cast<float>(mx + box.x), static_cast<float>(my + box.y));

    // Gray patch covering every findEdge sample point: samples are
    // centroid + axis*(+/- [0.35L, 0.7L)) + perp*i with |i| <= half, so the
    // componentwise reach below (plus 1.5 px for cvRound) always contains
    // them; the patch is clamped to the frame bounds.
    const float Lp = light.length;
    const int half_p = std::max(0, cvRound((light.width - 2) / 2));
    const cv::Point2f np(-axis.y, axis.x);
    const float rx = std::abs(axis.x) * 0.7f * Lp + std::abs(np.x) * half_p + 1.5f;
    const float ry = std::abs(axis.y) * 0.7f * Lp + std::abs(np.y) * half_p + 1.5f;
    cv::Rect patch(cvFloor(centroid.x - rx), cvFloor(centroid.y - ry),
                   static_cast<int>(std::ceil(2 * rx)) + 1, static_cast<int>(std::ceil(2 * ry)) + 1);
    patch &= cv::Rect(0, 0, bgr.cols, bgr.rows);
    const int ch_idx = (light.color == Color::RED) ? 2 : 0;
    cv::Mat gray;
    if (patch.area() > 0) {
        cv::extractChannel(bgr(patch), gray, ch_idx);
    } else {
        cv::extractChannel(bgr, gray, ch_idx);  // unreachable in practice
        patch = cv::Rect(0, 0, bgr.cols, bgr.rows);
    }
    const auto sampleBilinear = [&gray, &patch](float x, float y) -> float {
        const float lx = x - static_cast<float>(patch.x);
        const float ly = y - static_cast<float>(patch.y);
        const int x0 = static_cast<int>(std::floor(lx));
        const int y0 = static_cast<int>(std::floor(ly));
        if (x0 < 0 || y0 < 0 || x0 + 1 >= gray.cols || y0 + 1 >= gray.rows) {
            const int xi = cvRound(lx), yi = cvRound(ly);
            if (xi < 0 || yi < 0 || xi >= gray.cols || yi >= gray.rows) return 0.f;
            return static_cast<float>(gray.at<uchar>(yi, xi));
        }
        const float fx = lx - x0, fy = ly - y0;
        const uchar* r0 = gray.ptr<uchar>(y0);
        const uchar* r1 = gray.ptr<uchar>(y0 + 1);
        const float v0 = (1.f - fx) * r0[x0] + fx * r0[x0 + 1];
        const float v1 = (1.f - fx) * r1[x0] + fx * r1[x0 + 1];
        return (1.f - fy) * v0 + fy * v1;
    };

    double min_g = 0.0, max_g = 0.0;
    cv::minMaxLoc(gray, &min_g, &max_g);
    const float min_drop = std::clamp(0.10f * static_cast<float>(max_g - min_g), 4.f, 12.f);

    auto findEdge = [&](int dir) -> cv::Point2f {
        const float L = light.length;
        const cv::Point2f d = axis * static_cast<float>(dir);
        const cv::Point2f n(-axis.y, axis.x);
        const int half = std::max(0, cvRound((light.width - 2) / 2));
        const float s_max = 0.35f * L;
        cv::Point2f acc(0, 0);
        int count = 0;
        thread_local std::vector<float> vals;  // reused: no allocation per call
        vals.reserve(static_cast<std::size_t>(s_max) + 3);
        for (int i = -half; i <= half; ++i) {
            const cv::Point2f start = centroid + d * (0.35f * L) + n * static_cast<float>(i);
            vals.clear();
            for (float s = 0.f; s < s_max; s += 1.f) {
                const cv::Point2f pt = start + d * s;
                vals.push_back(sampleBilinear(pt.x, pt.y));
            }
            if (vals.size() < 2) continue;
            float best = 0.f;
            std::size_t best_k = 0;
            for (std::size_t k = 1; k < vals.size(); ++k) {
                const float drop = vals[k - 1] - vals[k];
                if (drop > best) {
                    best = drop;
                    best_k = k;
                }
            }
            if (best > min_drop && best_k >= 1) {
                float s_sub = static_cast<float>(best_k) - 0.5f;
                if (best_k >= 2 && best_k + 1 < vals.size()) {
                    const float g_prev = vals[best_k - 2] - vals[best_k - 1];
                    const float g_curr = best;
                    const float g_next = vals[best_k] - vals[best_k + 1];
                    const float denom = 2.f * (g_prev - 2.f * g_curr + g_next);
                    if (std::abs(denom) > 1e-4f) {
                        const float delta = std::clamp((g_prev - g_next) / denom, -0.5f, 0.5f);
                        s_sub += delta;
                    }
                }
                acc += start + d * s_sub;
                ++count;
            }
        }
        if (count == 0) return {-1, -1};
        cv::Point2f p = acc / count;
        // project onto the axis so both endpoints lie on the symmetry line
        const float t = (p - centroid).dot(axis);
        return centroid + axis * t;
    };

    const cv::Point2f top = findEdge(+1), bottom = findEdge(-1);
    if (top.x < 0 || bottom.x < 0) return;
    const float new_len = static_cast<float>(cv::norm(top - bottom));
    // reject refinements that change the bar length implausibly
    if (new_len < 0.7f * light.length || new_len > 1.4f * light.length) return;
    light.top = top;
    light.bottom = bottom;
    light.center = (top + bottom) * 0.5f;
    light.length = new_len;
}

std::size_t Detector::fallbackChunk() const {
    if (cfg_.fallback_threads == 1) return 1;
    const int n = cfg_.fallback_threads > 1 ? cfg_.fallback_threads : cv::getNumThreads();
    return static_cast<std::size_t>(std::max(1, n));
}

void Detector::resetTemplate() {
    target_tmpl_acc_.release();
    target_tmpl_bin_.release();
    target_tmpl_dil_.release();
    target_tmpl_label_.clear();
    target_tmpl_count_ = 0;
    digit_only_streak_ = 0;
}

bool Detector::normalizeFrame(const cv::Mat& bgr, cv::Mat& frame) const {
    // A dropped camera frame arrives as an empty Mat; cv::split on it yields
    // zero channels and the old code segfaulted on ch[2]. Treat empty (and
    // degenerate sub-2px) frames as "no armors" instead of crashing the
    // vision process. Grayscale frames are converted (their channel
    // difference is zero anyway); anything that is not 8-bit 1/3-channel
    // is rejected, never crashed on.
    if (bgr.empty() || bgr.rows < 2 || bgr.cols < 2) return false;
    if (bgr.type() == CV_8UC3) {
        frame = bgr;
        return true;
    }
    if (bgr.type() == CV_8UC1) {
        cv::cvtColor(bgr, frame, cv::COLOR_GRAY2BGR);
        return true;
    }
    return false;
}

bool Detector::inferFromSingleLight(const cv::Mat& frame, const std::vector<Light>& lights,
                                    std::optional<double> prior_yaw, bool is_tracking,
                                    const std::string& target_label, ArmorDetection& out) {
    if (!cfg_.single_light_enable || !classifier_.ok() || lights.empty()) return false;
    if (cfg_.single_light_track_only && !is_tracking) return false;

    std::vector<Light> cands;
    cands.reserve(lights.size());
    for (const auto& l : lights) {
        if (l.length >= cfg_.single_light_min_len) cands.push_back(l);
    }
    if (cands.empty()) return false;
    std::sort(cands.begin(), cands.end(),
              [](const Light& a, const Light& b) { return a.length > b.length; });
    if (cands.size() > 2) cands.resize(2);

    const double min_conf = is_tracking ? cfg_.single_light_conf_track : cfg_.single_light_conf_cold;
    const bool has_prior = prior_yaw.has_value();
    const float r_pred =
        has_prior ? std::clamp(2.45f * static_cast<float>(std::abs(std::cos(*prior_yaw))),
                               0.40f, 2.35f)
                  : 1.45f;

    std::vector<float> ratios{2.30f, 1.95f, 1.60f, 1.30f, 1.05f, 0.85f, 0.70f, 0.58f, 0.48f, 0.40f};
    if (has_prior) {
        bool dup = false;
        for (float r : ratios)
            if (std::abs(r - r_pred) < 0.06f) dup = true;
        if (!dup) ratios.push_back(r_pred);
        std::sort(ratios.begin(), ratios.end(),
                  [r_pred](float a, float b) { return std::abs(a - r_pred) < std::abs(b - r_pred); });
    }
    const std::vector<float> stage2_ratios{0.42f, 0.52f, 0.65f, 0.85f, 1.15f};

    const bool can_partial =
        is_tracking && cfg_.partial_template_enable && target_tmpl_count_ >= 3 &&
        !target_label.empty() && target_tmpl_label_ == target_label &&
        !target_tmpl_bin_.empty() && !target_tmpl_dil_.empty();

    float best_mlp_score = -1e9f;
    float best_mlp_conf = 0.f;
    bool mlp_found = false;
    ArmorDetection best_mlp_det;

    double best_partial_score = -1e9;
    double best_partial_dice = 0.0;
    bool partial_found = false;
    ArmorDetection best_partial_det;

    // A bar evaluated by an earlier pass of this frame failed every hypothesis it was given.
    // Only the residual-shear stage (run for the longest bar alone) can still be pending.
    const auto findSeen = [this](const Light& l) -> FallbackMemo::SingleBar* {
        for (auto& s : memo_.single)
            if (sameLight(s.bar, l)) return &s;
        return nullptr;
    };
    std::vector<bool> stage2_ran(cands.size(), false);

    for (std::size_t bi = 0; bi < cands.size(); ++bi) {
        const FallbackMemo::SingleBar* seen = findSeen(cands[bi]);
        if (seen && (seen->stage2_done || bi != 0)) continue;
        const bool skip_stage1 = (seen != nullptr);
        Light bar = cands[bi];
        if (cfg_.refine_corners) refineCorners(frame, bar);
        cv::Point2f v = bar.bottom - bar.top;
        const float h = static_cast<float>(cv::norm(v));
        if (h < cfg_.single_light_min_len) continue;
        v /= h;
        cv::Point2f n_right(v.y, -v.x);
        if (n_right.x < 0.f) n_right = -n_right;

        const float sy0 =
            cfg_.single_light_shear_enable
                ? std::clamp(-(bar.center.y - 0.5f * frame.rows) * 0.15f / h, -0.35f, 0.35f)
                : 0.f;
        std::vector<float> sy_stage2;
        if (cfg_.single_light_shear_enable) {
            sy_stage2 = {std::clamp(sy0 - 0.18f, -0.45f, 0.45f),
                         std::clamp(sy0 + 0.18f, -0.45f, 0.45f)};
            if (std::abs(sy0) > 0.12f) sy_stage2.push_back(0.f);
        }

        const int prefer_side = preferredSide(prior_yaw);
        const int sides_l[2] = {-1, +1};
        const int sides_r[2] = {+1, -1};
        const int* sides = (prefer_side > 0) ? sides_r : sides_l;

        // One single-bar hypothesis: geometry is decided up front (cheap, sequential); the
        // classification and template score are pure and run speculatively in parallel.
        struct Hyp {
            float ratio = 0.f;
            int side = 0;
            bool evaluated = false;
            bool fully_in = false;
            bool mlp_in = false;
            ArmorDetection cand;
            bool classified = false;
            bool pass_mlp = false;
            bool dice_eval = false;
            double dice = 0.0;
        };
        // The hypotheses of one (side, shear) over a list of ratios; pure geometry, no side effects.
        auto buildSet = [&](int side, float sy, const std::vector<float>& rset) {
            const cv::Point2f dir = n_right * static_cast<float>(side);
            std::vector<Hyp> hyps;
            hyps.reserve(rset.size());
            for (float ratio : rset) {
                if (ratio < 0.46f && h < 24.f) continue;
                const float sh_ratio =
                    (ratio < 1.05f) ? cfg_.single_light_bezel_shift : (0.5f * cfg_.single_light_bezel_shift);
                const float sh_px = cfg_.single_light_shear_enable
                                        ? std::clamp(sh_ratio * bar.width, 0.f, 0.14f * h)
                                        : 0.f;
                const cv::Point2f near_c = bar.center + dir * sh_px;
                const cv::Point2f near_top = near_c - v * (0.5f * h);
                const cv::Point2f near_bot = near_c + v * (0.5f * h);

                const float far_scale = (ratio < 0.75f) ? 0.90f : 0.94f;
                const float w = ratio * h;
                const cv::Point2f far_center = near_c + dir * w + v * (sy * h);
                const cv::Point2f far_top = far_center - v * (0.5f * h * far_scale);
                const cv::Point2f far_bot = far_center + v * (0.5f * h * far_scale);

                const bool fully_in =
                    (far_top.x >= 2.f && far_top.x < frame.cols - 2.f && far_bot.x >= 2.f &&
                     far_bot.x < frame.cols - 2.f && far_top.y >= 2.f &&
                     far_top.y < frame.rows - 2.f && far_bot.y >= 2.f &&
                     far_bot.y < frame.rows - 2.f);
                const cv::Point2f cand_c = 0.5f * (near_c + far_center);
                const bool center_in =
                    (cand_c.x >= 4.f && cand_c.x < frame.cols - 4.f && cand_c.y >= 4.f &&
                     cand_c.y < frame.rows - 4.f);
                const bool mlp_in =
                    fully_in || (center_in && far_center.x >= -0.28f * w &&
                                 far_center.x <= frame.cols + 0.28f * w &&
                                 far_top.y >= -0.15f * h && far_bot.y <= frame.rows + 0.15f * h);
                if (!fully_in && !mlp_in) {
                    if (!can_partial || h < 20.f) continue;
                    if (far_center.x < -w || far_center.x > frame.cols + w ||
                        far_bot.y < 2.f || far_top.y >= frame.rows - 2.f)
                        continue;
                }

                Hyp hp;
                hp.ratio = ratio;
                hp.side = side;
                hp.fully_in = fully_in;
                hp.mlp_in = mlp_in;
                ArmorDetection& cand = hp.cand;
                cand.type = ArmorType::SMALL;
                cand.color = bar.color;
                cand.single_light = true;
                cand.real_bar = (side < 0) ? -1 : +1;  // the far bar is synthesised on `side`
                cand.left = bar;
                cand.right = bar;
                if (side < 0) {
                    cand.corners = {far_bot, far_top, near_top, near_bot};
                    cand.left.top = far_top;
                    cand.left.bottom = far_bot;
                    cand.left.center = far_center;
                    cand.left.length = h * far_scale;
                } else {
                    cand.corners = {near_bot, near_top, far_top, far_bot};
                    cand.right.top = far_top;
                    cand.right.bottom = far_bot;
                    cand.right.center = far_center;
                    cand.right.length = h * far_scale;
                }
                cand.center =
                    (cand.corners[0] + cand.corners[1] + cand.corners[2] + cand.corners[3]) * 0.25f;
                hyps.push_back(std::move(hp));
            }
            return hyps;
        };
        // Classification and template score of one hypothesis: pure, so it may run early and in
        // parallel; it runs at most once.
        const auto evalHyp = [&](Hyp& hp) {
                if (hp.evaluated) return;
                hp.evaluated = true;
                const int side = hp.side;
                ArmorDetection& cand = hp.cand;
                hp.classified = classifier_.classifyOne(frame, cand);
                if (!hp.classified) return;
                const int nz = cv::countNonZero(cand.number_img);
                const double eff_min_conf =
                    hp.fully_in ? min_conf : std::max(min_conf, is_tracking ? 0.85 : 0.96);
                hp.pass_mlp =
                    hp.mlp_in && nz >= 70 && nz <= 450 && !isRejectedLabel(cand.number, cfg_.ignore_classes) &&
                    cand.confidence >= eff_min_conf &&
                    (is_tracking || (cand.number != "guard" && cand.number != "outpost")) &&
                    (!is_tracking || target_label.empty() || cand.number == target_label);
                // The template path only applies while no MLP hit exists; that is decided at
                // commit time, so the (pure) score is computed whenever it could be needed.
                if (!hp.pass_mlp && can_partial && h >= 20.f && nz >= 45 && nz <= 450) {
                    hp.dice = evalPartialTemplate(
                        cand.number_img, target_tmpl_bin_, target_tmpl_dil_, cand.corners,
                        frame.size(), side, cfg_.partial_template_min_cov,
                        cfg_.partial_template_max_leak, cfg_.partial_template_min_dice);
                    hp.dice_eval = true;
                }
        };
        // Evaluates several sets in one parallel batch, ahead of the in-order commit below. Each
        // batch boundary waits for its slowest hypothesis, so a few large batches finish sooner
        // than one batch per set; hypotheses past an early exit are evaluated for nothing, which
        // costs CPU but never changes what is committed.
        const bool prefetch_sets = fallbackChunk() > 1;
        const auto prefetch = [&](std::vector<std::vector<Hyp>>& sets) {
            std::vector<Hyp*> all;
            for (auto& set : sets)
                for (Hyp& hp : set) all.push_back(&hp);
            if (!prefetch_sets || all.size() < 2) return;
            cv::parallel_for_(cv::Range(0, static_cast<int>(all.size())), [&](const cv::Range& r) {
                for (int i = r.start; i < r.end; ++i) evalHyp(*all[i]);
            }, static_cast<double>(all.size()));
        };
        // Commits one set in index order with the original early exits; returns true on a
        // high-confidence stop.
        auto commitSet = [&](std::vector<Hyp>& hyps, bool& hit_mlp_side) {
            bool stop = false;
            const auto commit = [&](std::size_t i) {
                Hyp& hp = hyps[i];
                if (!hp.classified) return true;
                if (hp.pass_mlp) {
                    hit_mlp_side = true;
                    const float score =
                        hp.cand.confidence - (has_prior ? 0.12f * std::abs(hp.ratio - r_pred) : 0.f);
                    if (score > best_mlp_score) {
                        best_mlp_score = score;
                        best_mlp_conf = hp.cand.confidence;
                        best_mlp_det = std::move(hp.cand);
                        mlp_found = true;
                    }
                    if (best_mlp_conf >= 0.95f) {
                        stop = true;
                        return false;
                    }
                } else if (!mlp_found && hp.dice_eval && hp.dice > 0.0) {
                    const double pscore =
                        hp.dice - (has_prior ? 0.08 * std::abs(hp.ratio - r_pred) : 0.0);
                    if (pscore > best_partial_score) {
                        best_partial_score = pscore;
                        best_partial_dice = hp.dice;
                        hp.cand.number = target_label;
                        hp.cand.confidence = static_cast<float>(hp.dice);
                        best_partial_det = std::move(hp.cand);
                        partial_found = true;
                    }
                }
                return true;
            };
            const bool all_done = std::all_of(hyps.begin(), hyps.end(), [](const Hyp& hp) { return hp.evaluated; });
            speculateInOrder(hyps.size(), all_done ? 1 : fallbackChunk(),
                             [&](std::size_t i) { evalHyp(hyps[i]); }, commit);
            return stop;
        };

        // Stage 1: pinhole shear sy0 across full ratio list
        if (!skip_stage1) {
            std::vector<std::vector<Hyp>> s1;
            s1.push_back(buildSet(sides[0], sy0, ratios));
            s1.push_back(buildSet(sides[1], sy0, ratios));
            prefetch(s1);
            for (int si = 0; si < 2; ++si) {
                bool hit_side = false;
                if (commitSet(s1[si], hit_side)) break;
                if (prefer_side != 0 && si == 0 && hit_side) break;
            }
        }

        // Stage 2: residual shear offsets only on longest bar when Stage 1 didn't hit high-conf MLP
        if (bi == 0 && best_mlp_conf < 0.92f && !sy_stage2.empty()) {
            stage2_ran[bi] = true;
            std::vector<std::vector<Hyp>> s2;
            for (float sy : sy_stage2)
                for (int si = 0; si < 2; ++si) s2.push_back(buildSet(sides[si], sy, stage2_ratios));
            prefetch(s2);
            std::size_t g = 0;
            for (std::size_t k = 0; k < sy_stage2.size(); ++k) {
                bool early = false;
                for (int si = 0; si < 2; ++si) {
                    bool hit_side = false;
                    if (commitSet(s2[g + si], hit_side)) {
                        early = true;
                        break;
                    }
                    if (prefer_side != 0 && si == 0 && hit_side) break;
                }
                g += 2;
                if (early) break;
            }
        }
        if (best_mlp_conf >= 0.95f) break;
    }

    if (mlp_found) {
        out = std::move(best_mlp_det);
        return true;
    }
    if (partial_found) {
        out = std::move(best_partial_det);
        return true;
    }
    // Nothing passed: every candidate bar exhausted its hypotheses (stage 2 is either done,
    // disabled, or never applies to a non-longest bar). Remember them for a later pass.
    for (std::size_t bi = 0; bi < cands.size(); ++bi) {
        const bool done = stage2_ran[bi] || !cfg_.single_light_shear_enable;
        if (FallbackMemo::SingleBar* s = findSeen(cands[bi])) {
            s->stage2_done = s->stage2_done || done;
        } else {
            memo_.single.push_back({cands[bi], done});
        }
    }
    return false;
}

bool Detector::inferFromTwoLightsDigit(const cv::Mat& frame, const std::vector<Light>& lights,
                                       bool is_tracking, const std::string& target_label,
                                       ArmorDetection& out) {
    if (!cfg_.digit_fusion_enable || !classifier_.ok() || lights.size() < 2) return false;
    std::vector<Light> cands = lights;
    std::sort(cands.begin(), cands.end(),
              [](const Light& a, const Light& b) { return a.length > b.length; });
    if (cands.size() > 4) cands.resize(4);

    float best_conf = -1.f;
    bool found = false;
    const auto seenPair = [this](const Light& l, const Light& r) {
        for (const auto& p : memo_.pair_digit)
            if (sameLight(p.first, l) && sameLight(p.second, r)) return true;
        return false;
    };
    // Each plausible pair is one task (digit-box search + up to two quad fits), evaluated
    // speculatively in parallel and committed in the original pair order.
    struct PairTask {
        Light l, r;
        cv::Rect sr;
        float dx = 0.f, pad_y = 0.f;
        std::vector<ArmorDetection> cands;
        std::vector<char> ok;
    };
    std::vector<std::pair<Light, Light>> tried;
    std::vector<PairTask> tasks;
    for (std::size_t i = 0; i < cands.size(); ++i) {
        for (std::size_t j = i + 1; j < cands.size(); ++j) {
            const Light* l = &cands[i];
            const Light* r = &cands[j];
            if (l->center.x > r->center.x) std::swap(l, r);
            if (seenPair(*l, *r)) continue;
            tried.emplace_back(*l, *r);
            const float dx = r->center.x - l->center.x;
            const float dy = std::abs(r->center.y - l->center.y);
            const float avg = 0.5f * (l->length + r->length);
            const float lmax = std::max(l->length, r->length);
            const float lmin = std::min(l->length, r->length);
            if (dx < 20.f || dy / dx > 0.40f || dx / std::max(1.f, avg) > 22.f ||
                lmax / std::max(1.f, lmin) > 3.5f) {
                continue;
            }
            const float pad_y = std::max(avg * 1.65f, dx * 0.30f);
            const float mid_y = 0.5f * (l->center.y + r->center.y);
            PairTask t;
            t.l = *l;
            t.r = *r;
            t.dx = dx;
            t.pad_y = pad_y;
            t.sr = cv::Rect(cvRound(l->center.x + 0.06f * dx), cvRound(mid_y - pad_y),
                            cvRound(0.88f * dx), cvRound(2.0f * pad_y));
            tasks.push_back(std::move(t));
        }
    }
    // Parallel speculation evaluates every task anyway: shrink all their crops first, together.
    const bool precrop = fallbackChunk() > 1 && tasks.size() > 1;
    std::vector<DigitCrop> crops;
    if (precrop) {
        std::vector<DigitCrop*> ptrs;
        crops.reserve(tasks.size());
        for (const PairTask& t : tasks) crops.push_back(makeDigitCrop(frame, t.sr));
        for (DigitCrop& c : crops) ptrs.push_back(&c);
        fillDigitCrops(frame, ptrs);
    }
    const auto eval = [&](std::size_t i) {
        PairTask& t = tasks[i];
        std::vector<DigitBox> dbs;
        const bool boxes = precrop ? findDigitBoxesIn(crops[i], t.dx * 0.22, t.dx * 0.88, 6.0, t.pad_y * 1.8, dbs)
                                   : findDigitBoxes(frame, t.sr, t.dx * 0.22, t.dx * 0.88, 6.0, t.pad_y * 1.8, dbs);
        if (!boxes) return;
        const std::size_t n_try = std::min<std::size_t>(2, dbs.size());
        t.cands.resize(n_try);
        t.ok.assign(n_try, 0);
        for (std::size_t k = 0; k < n_try; ++k) {
            t.ok[k] = evalDigitQuad(frame, classifier_, dbs[k].rect, &t.l.center, &t.r.center, &t.l,
                                    &t.r, cfg_.digit_bar_height_ratio, cfg_.digit_armor_width_ratio,
                                    cfg_.enemy_color, cfg_.ignore_classes, is_tracking, target_label,
                                    cfg_.digit_fit_min_conf, t.cands[k]);
        }
    };
    bool done = false;
    const auto commit = [&](std::size_t i) {
        PairTask& t = tasks[i];
        for (std::size_t k = 0; k < t.ok.size(); ++k) {
            if (!t.ok[k]) continue;
            if (t.cands[k].confidence > best_conf) {
                best_conf = t.cands[k].confidence;
                out = std::move(t.cands[k]);
                found = true;
            }
            if (best_conf >= 0.94f) {
                done = true;
                return false;
            }
        }
        return true;
    };
    speculateInOrder(tasks.size(), fallbackChunk(), eval, commit);
    if (done) return true;
    if (!found) memo_.pair_digit.insert(memo_.pair_digit.end(), tried.begin(), tried.end());
    return found;
}

bool Detector::inferFromSingleLightDigit(const cv::Mat& frame, const std::vector<Light>& lights,
                                         std::optional<double> prior_yaw, bool is_tracking,
                                         const std::string& target_label, ArmorDetection& out) {
    if (!cfg_.digit_fusion_enable || !cfg_.single_light_enable || !classifier_.ok() ||
        lights.empty()) {
        return false;
    }
    if (cfg_.single_light_track_only && !is_tracking) return false;

    std::vector<Light> cands = lights;
    std::sort(cands.begin(), cands.end(),
              [](const Light& a, const Light& b) { return a.length > b.length; });
    if (cands.size() > 2) cands.resize(2);

    const int prefer_side = preferredSide(prior_yaw);
    const int sides_l[2] = {-1, +1};
    const int sides_r[2] = {+1, -1};
    const int* sides = (prefer_side > 0) ? sides_r : sides_l;

    const double min_conf =
        is_tracking ? std::max(cfg_.single_light_conf_track, 0.85) : cfg_.single_light_conf_cold;
    const float max_w_cap = std::min(420.0f, frame.cols * 0.35f);
    float best_conf = -1.f;
    bool found = false;
    const auto seenBar = [this](const Light& l) {
        for (const auto& s : memo_.single_digit)
            if (sameLight(s, l)) return true;
        return false;
    };
    // One task per (bar, side) in the original visiting order: digit-box search + up to two
    // quad fits, evaluated speculatively in parallel and committed in order.
    struct SideTask {
        Light bar;
        int bar_idx = 0;
        int si = 0;
        int side = 0;
        cv::Rect sr;
        float est_w = 0.f, pad_y = 0.f;
        bool boxes = false;
        std::vector<ArmorDetection> cands;
        std::vector<char> ok;
    };
    std::vector<Light> tried;
    std::vector<SideTask> tasks;
    int bar_idx = 0;
    for (const auto& b : cands) {
        if (b.length < cfg_.min_light_length) continue;
        if (seenBar(b)) continue;
        tried.push_back(b);
        Light bar = b;
        if (cfg_.refine_corners) refineCorners(frame, bar);
        const float est_w = std::clamp(bar.length * 10.0f, 180.0f, max_w_cap);
        const float pad_y = std::max(bar.length * 1.65f, est_w * 0.32f);
        for (int si = 0; si < 2; ++si) {
            SideTask t;
            t.bar = bar;
            t.bar_idx = bar_idx;
            t.si = si;
            t.side = sides[si];
            t.est_w = est_w;
            t.pad_y = pad_y;
            const int x0 = (t.side > 0) ? cvRound(bar.center.x + 3.0f)
                                        : cvRound(bar.center.x - est_w * 1.15f);
            t.sr = cv::Rect(x0, cvRound(bar.center.y - pad_y), cvRound(est_w * 1.15f),
                            cvRound(2.0f * pad_y));
            tasks.push_back(std::move(t));
        }
        ++bar_idx;
    }
    const bool precrop = fallbackChunk() > 1 && tasks.size() > 1;
    std::vector<DigitCrop> crops;
    if (precrop) {
        std::vector<DigitCrop*> ptrs;
        crops.reserve(tasks.size());
        for (const SideTask& t : tasks) crops.push_back(makeDigitCrop(frame, t.sr));
        for (DigitCrop& c : crops) ptrs.push_back(&c);
        fillDigitCrops(frame, ptrs);
    }
    const auto eval = [&](std::size_t i) {
        SideTask& t = tasks[i];
        std::vector<DigitBox> dbs;
        t.boxes = precrop ? findDigitBoxesIn(crops[i], 18.0, t.est_w * 0.88, 6.0, t.pad_y * 1.8, dbs)
                          : findDigitBoxes(frame, t.sr, 18.0, t.est_w * 0.88, 6.0, t.pad_y * 1.8, dbs);
        if (!t.boxes) return;
        const std::size_t n_try = std::min<std::size_t>(2, dbs.size());
        t.cands.resize(n_try);
        t.ok.assign(n_try, 0);
        for (std::size_t k = 0; k < n_try; ++k) {
            t.ok[k] = evalDigitQuad(frame, classifier_, dbs[k].rect,
                                    (t.side > 0) ? &t.bar.center : nullptr,
                                    (t.side < 0) ? &t.bar.center : nullptr,
                                    (t.side > 0) ? &t.bar : nullptr,
                                    (t.side < 0) ? &t.bar : nullptr,
                                    cfg_.digit_bar_height_ratio, cfg_.digit_armor_width_ratio,
                                    cfg_.enemy_color, cfg_.ignore_classes, is_tracking,
                                    target_label, min_conf, t.cands[k]);
        }
    };
    bool done = false;
    int skip_side1_of = -1;  // with a yaw prior, a hit on the preferred side skips the other
    const auto commit = [&](std::size_t i) {
        SideTask& t = tasks[i];
        if (t.si == 1 && t.bar_idx == skip_side1_of) return true;
        // A side whose digit-box search found nothing never reaches the side-skip check.
        if (!t.boxes) return true;
        for (std::size_t k = 0; k < t.ok.size(); ++k) {
            if (!t.ok[k]) continue;
            if (t.cands[k].confidence > best_conf) {
                best_conf = t.cands[k].confidence;
                out = std::move(t.cands[k]);
                found = true;
            }
            if (best_conf >= 0.94f) {
                done = true;
                return false;
            }
        }
        if (prefer_side != 0 && t.si == 0 && found) skip_side1_of = t.bar_idx;
        return true;
    };
    speculateInOrder(tasks.size(), fallbackChunk(), eval, commit);
    if (done) return true;
    if (!found) memo_.single_digit.insert(memo_.single_digit.end(), tried.begin(), tried.end());
    return found;
}

bool Detector::inferFromDigitOnly(const cv::Mat& frame, const cv::Rect& search_roi,
                                  const std::string& target_label, ArmorDetection& out) {
    if (!cfg_.digit_only_enable || !classifier_.ok() || target_label.empty() ||
        digit_only_streak_ >= cfg_.digit_only_max_streak || search_roi.width < 32 ||
        search_roi.height < 32) {
        return false;
    }
    std::vector<DigitBox> dbs;
    DigitCrop crop = makeDigitCrop(frame, search_roi);
    std::vector<DigitCrop*> one{&crop};
    fillDigitCrops(frame, one);
    if (!findDigitBoxesIn(crop, std::max(18.0, search_roi.width * 0.14), search_roi.width * 0.85,
                          std::max(10.0, search_roi.height * 0.10), search_roi.height * 0.88, dbs)) {
        return false;
    }
    float best_conf = -1.f;
    bool found = false;
    const std::size_t n_try = std::min<std::size_t>(2, dbs.size());
    for (std::size_t k = 0; k < n_try; ++k) {
        ArmorDetection cand;
        if (evalDigitQuad(frame, classifier_, dbs[k].rect, nullptr, nullptr, nullptr, nullptr,
                          cfg_.digit_bar_height_ratio, cfg_.digit_armor_width_ratio,
                          cfg_.enemy_color, cfg_.ignore_classes, true, target_label,
                          cfg_.digit_only_min_conf, cand)) {
            if (cand.confidence > best_conf) {
                best_conf = cand.confidence;
                out = std::move(cand);
                found = true;
            }
            if (best_conf >= 0.94f) return true;
        }
    }
    return found;
}

std::vector<ArmorDetection> Detector::finishDetect(const cv::Mat& frame,
                                                   std::vector<Light> lights,
                                                   const cv::Mat& mask, DetectorDebug* debug,
                                                   std::optional<double> prior_yaw,
                                                   bool is_tracking,
                                                   const std::string& target_label,
                                                   const cv::Rect& search_roi) {
    std::vector<ArmorDetection> armors = matchLights(lights);
    if (cfg_.refine_corners && !armors.empty()) {
        for (auto& a : armors) {
            refineCorners(frame, a.left);
            refineCorners(frame, a.right);
        }
    }
    for (auto& a : armors) {
        a.corners = {a.left.bottom, a.left.top, a.right.top, a.right.bottom};
        a.center = (a.corners[0] + a.corners[1] + a.corners[2] + a.corners[3]) * 0.25f;
    }
    if (debug) {
        if (debug->want_mask) debug->mask = mask;
        else debug->mask.release();
        debug->lights = lights;
        debug->pairs_before_classify = static_cast<int>(armors.size());
    }
    classifier_.classify(frame, armors, debug ? &debug->rejected : nullptr);
    for (const auto& a : armors) {
        if (!a.single_light && a.confidence >= 0.95f && a.number_img.rows == 28 &&
            a.number_img.cols == 28) {
            if (target_tmpl_label_ != a.number) {
                resetTemplate();
                target_tmpl_label_ = a.number;
            }
            cv::Mat fimg;
            a.number_img.convertTo(fimg, CV_32F, 1.0 / 255.0);
            if (target_tmpl_count_ == 0) target_tmpl_acc_ = fimg.clone();
            else target_tmpl_acc_ = 0.85f * target_tmpl_acc_ + 0.15f * fimg;
            ++target_tmpl_count_;
            target_tmpl_bin_ = (target_tmpl_acc_ > 0.45f);
            static const cv::Mat k33 = cv::getStructuringElement(cv::MORPH_RECT, {3, 3});
            cv::dilate(target_tmpl_bin_, target_tmpl_dil_, k33);
            break;
        }
    }
    if (!armors.empty()) {
        digit_only_streak_ = 0;
        return armors;
    }
    if (cfg_.digit_fusion_enable && lights.size() >= 2) {
        ArmorDetection fusion_det;
        if (inferFromTwoLightsDigit(frame, lights, is_tracking, target_label, fusion_det)) {
            armors.push_back(std::move(fusion_det));
            digit_only_streak_ = 0;
            return armors;
        }
    }
    if (!lights.empty()) {
        ArmorDetection single_det;
        if (inferFromSingleLight(frame, lights, prior_yaw, is_tracking, target_label, single_det)) {
            if (cfg_.digit_fusion_enable && single_det.confidence < 0.88f) {
                ArmorDetection digit_det;
                if (inferFromSingleLightDigit(frame, lights, prior_yaw, is_tracking, target_label,
                                              digit_det) &&
                    digit_det.confidence >= single_det.confidence + 0.08f) {
                    single_det = std::move(digit_det);
                }
            }
            armors.push_back(std::move(single_det));
            digit_only_streak_ = 0;
            return armors;
        }
        if (cfg_.digit_fusion_enable &&
            inferFromSingleLightDigit(frame, lights, prior_yaw, is_tracking, target_label,
                                      single_det)) {
            armors.push_back(std::move(single_det));
            digit_only_streak_ = 0;
            return armors;
        }
    }
    if (is_tracking && !search_roi.empty()) {
        ArmorDetection digit_det;
        if (inferFromDigitOnly(frame, search_roi, target_label, digit_det)) {
            armors.push_back(std::move(digit_det));
            ++digit_only_streak_;
            return armors;
        }
    }
    if (!is_tracking) digit_only_streak_ = 0;
    return armors;
}

std::vector<ArmorDetection> Detector::detect(const cv::Mat& bgr, DetectorDebug* debug) {
    return detect(bgr, cv::Rect(), debug, std::nullopt, false, "");
}

std::vector<ArmorDetection> Detector::detect(const cv::Mat& bgr, const cv::Rect& roi_hint,
                                           DetectorDebug* debug, std::optional<double> prior_yaw,
                                           bool is_tracking, const std::string& target_label) {
    classifier_.resetCallCount();
    std::vector<ArmorDetection> out =
        detectImpl(bgr, roi_hint, debug, prior_yaw, is_tracking, target_label);
    if (debug) debug->classify_calls = classifier_.callCount();
    return out;
}

std::vector<ArmorDetection> Detector::detectImpl(const cv::Mat& bgr, const cv::Rect& roi_hint,
                                               DetectorDebug* debug,
                                               std::optional<double> prior_yaw, bool is_tracking,
                                               const std::string& target_label) {
    memo_.clear();
    if (debug) {
        // Reset every per-frame field: callers (e.g. Pipeline) may reuse one debug object.
        debug->used_roi = false;
        debug->roi = cv::Rect();
        debug->rejected.clear();
        debug->lights.clear();
        debug->pairs_before_classify = 0;
        debug->mask.release();
    }
    cv::Mat frame;
    if (!normalizeFrame(bgr, frame)) return {};

    const cv::Rect clipped_roi =
        (roi_hint.width > 0 && roi_hint.height > 0)
            ? (roi_hint & cv::Rect(0, 0, frame.cols, frame.rows))
            : cv::Rect();
    const bool want_mask = (debug && debug->want_mask);
    bool roi_tried = false;
    std::size_t roi_lights_count = 0;
    if (cfg_.roi_enable && clipped_roi.width >= 64 && clipped_roi.height >= 64) {
        const double full_area = static_cast<double>(frame.cols) * frame.rows;
        if (static_cast<double>(clipped_roi.area()) < 0.65 * full_area) {
            roi_tried = true;
            cv::Mat sub_mask;
            std::vector<Light> lights = findLights(frame(clipped_roi), sub_mask, want_mask);
            roi_lights_count = lights.size();
            const cv::Point2f offset(static_cast<float>(clipped_roi.x),
                                     static_cast<float>(clipped_roi.y));
            for (auto& l : lights) {
                l.rect.center += offset;
                l.top += offset;
                l.bottom += offset;
                l.center += offset;
            }
            cv::Mat full_mask;
            if (want_mask && !sub_mask.empty()) {
                full_mask = cv::Mat::zeros(frame.size(), CV_8UC1);
                sub_mask.copyTo(full_mask(clipped_roi));
            }
            std::vector<ArmorDetection> armors =
                finishDetect(frame, std::move(lights), full_mask, debug, prior_yaw, is_tracking,
                             target_label, clipped_roi);
            if (!armors.empty()) {
                if (debug) {
                    debug->used_roi = true;
                    debug->roi = clipped_roi;
                }
                return armors;
            }
        }
    }

    cv::Mat mask;
    std::vector<Light> lights = findLights(frame, mask, want_mask);
    if (roi_tried && lights.size() == roi_lights_count) {
        const cv::Rect inner(clipped_roi.x + 4, clipped_roi.y + 4,
                             std::max(0, clipped_roi.width - 8),
                             std::max(0, clipped_roi.height - 8));
        bool all_inside = true;
        for (const auto& l : lights) {
            if (!inner.contains(l.top) || !inner.contains(l.bottom)) {
                all_inside = false;
                break;
            }
        }
        if (all_inside) {
            if (debug) {
                if (want_mask) debug->mask = mask;
                else debug->mask.release();
                debug->lights = lights;
            }
            return {};
        }
    }
    return finishDetect(frame, std::move(lights), mask, debug, prior_yaw, is_tracking, target_label,
                        roi_tried ? cv::Rect() : clipped_roi);
}

}  // namespace autoaim
