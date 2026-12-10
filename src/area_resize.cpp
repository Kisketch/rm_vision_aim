// OpenCV's generic INTER_AREA downscale (imgproc/src/resize.cpp: computeResizeAreaTab +
// ResizeArea_Invoker) re-implemented with the same weight tables and the same float operations in
// the same order for every output value, so the result is bit-identical. OpenCV accumulates each
// source row with a scatter loop whose dependency chains cannot be vectorised (~600 us for the
// 483x490 -> 240x243 digit-search crop); here each output pixel sums its taps in a register, the
// three channels of a tap in one SIMD multiply and add, and a source row shared by two output rows
// is summed once (~270 us).
//
// This file is compiled with -ffp-contract=off: a fused multiply-add rounds once where OpenCV
// rounds twice, which changes ~1 in 10^5 output values.
#include "autoaim/area_resize.hpp"
#include "autoaim/simd.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

#if AUTOAIM_SSE2
#include <emmintrin.h>
#endif

namespace autoaim {
namespace {

struct Tap {
    int di, si;
    float alpha;
};

// Verbatim from OpenCV's computeResizeAreaTab.
int computeTab(int ssize, int dsize, int cn, double scale, Tap* tab) {
    int k = 0;
    for (int dx = 0; dx < dsize; dx++) {
        const double fsx1 = dx * scale;
        const double fsx2 = fsx1 + scale;
        const double cellWidth = std::min(scale, ssize - fsx1);
        int sx1 = cvCeil(fsx1), sx2 = cvFloor(fsx2);
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        if (sx1 - fsx1 > 1e-3) {
            tab[k].di = dx * cn;
            tab[k].si = (sx1 - 1) * cn;
            tab[k++].alpha = static_cast<float>((sx1 - fsx1) / cellWidth);
        }
        for (int sx = sx1; sx < sx2; sx++) {
            tab[k].di = dx * cn;
            tab[k].si = sx * cn;
            tab[k++].alpha = static_cast<float>(1.0 / cellWidth);
        }
        if (fsx2 - sx2 > 1e-3) {
            tab[k].di = dx * cn;
            tab[k].si = sx2 * cn;
            tab[k++].alpha = static_cast<float>(std::min(std::min(fsx2 - sx2, 1.), cellWidth) / cellWidth);
        }
    }
    return k;
}

}  // namespace

cv::Size resizeAreaSize(const cv::Size& src, double f) {
    return {cv::saturate_cast<int>(src.width * f), cv::saturate_cast<int>(src.height * f)};
}

bool resizeAreaExact(const cv::Mat& src, cv::Mat& dst, double f) {
    const cv::Size ds = resizeAreaSize(src.size(), f);
    if (ds.width <= 0 || ds.height <= 0) return false;
    cv::Mat out(ds, CV_8UC3);
    if (!resizeAreaExactRows(src, out, f, 0, ds.height)) return false;
    dst = out;
    return true;
}

bool resizeAreaExactRows(const cv::Mat& src, cv::Mat& dst, double f, int row0, int row1) {
    const cv::Size ss = src.size();
    const cv::Size ds = resizeAreaSize(ss, f);
    const double scale = 1.0 / f;
    const int iscale = cv::saturate_cast<int>(scale);
    if (src.type() != CV_8UC3 || ds.width <= 0 || ds.height <= 0 || !(f < 1.0) ||
        std::abs(scale - iscale) < DBL_EPSILON || dst.size() != ds || dst.type() != CV_8UC3) {
        return false;
    }
    row0 = std::max(0, row0);
    row1 = std::min(ds.height, row1);
    if (row0 >= row1) return true;
    constexpr int cn = 3;
    const int dw = ds.width * cn;
    thread_local std::vector<Tap> xt, yt;
    thread_local std::vector<float> row, buf, sum;
    xt.resize(static_cast<std::size_t>(ss.width) * 2 + 2);
    yt.resize(static_cast<std::size_t>(ss.height) * 2 + 2);
    const int xn = computeTab(ss.width, ds.width, cn, scale, xt.data());
    const int yn = computeTab(ss.height, ds.height, 1, scale, yt.data());
    row.assign(static_cast<std::size_t>(ss.width) * cn + 4, 0.f);  // +4: 4-lane loads at the end
    buf.assign(static_cast<std::size_t>(dw) + 4, 0.f);
    sum.assign(static_cast<std::size_t>(dw), 0.f);
    // The table entries of the band (OpenCV's tabofs): sum starts at 0, and 0 + beta * buf is
    // exactly the beta * buf the whole-image pass assigns at a row's first entry.
    int j0 = 0;
    while (j0 < yn && yt[j0].di < row0) ++j0;
    int j1 = j0;
    while (j1 < yn && yt[j1].di < row1) ++j1;
    if (j0 >= j1) return true;

    int prev_dy = yt[j0].di, buf_row = -1;
    for (int j = j0; j < j1; ++j) {
        const float beta = yt[j].alpha;
        const int dy = yt[j].di;
        if (yt[j].si != buf_row) {
            buf_row = yt[j].si;
            const uchar* S = src.ptr<uchar>(buf_row);
            for (int x = 0; x < ss.width * cn; ++x) row[x] = S[x];
            // Horizontal pass: per output pixel, its taps in table order (OpenCV's order).
            int k = 0;
            for (int d = 0; d < ds.width; ++d) {
#if AUTOAIM_SSE2
                // Lane 3 is weighted 0 and then overwritten by the next pixel's store.
                __m128 t = _mm_setzero_ps();
                for (; k < xn && xt[k].di == cn * d; ++k) {
                    const float a = xt[k].alpha;
                    t = _mm_add_ps(t, _mm_mul_ps(_mm_loadu_ps(&row[xt[k].si]), _mm_set_ps(0.f, a, a, a)));
                }
                _mm_storeu_ps(&buf[cn * d], t);
#else
                float t0 = 0.f, t1 = 0.f, t2 = 0.f;
                for (; k < xn && xt[k].di == cn * d; ++k) {
                    const float a = xt[k].alpha;
                    const float* p = &row[xt[k].si];
                    t0 = t0 + p[0] * a;
                    t1 = t1 + p[1] * a;
                    t2 = t2 + p[2] * a;
                }
                buf[cn * d] = t0;
                buf[cn * d + 1] = t1;
                buf[cn * d + 2] = t2;
#endif
            }
        }
        // Vertical pass, as OpenCV: the first source row of an output row assigns, the rest add.
        if (dy != prev_dy) {
            uchar* D = dst.ptr<uchar>(prev_dy);
            for (int x = 0; x < dw; ++x) {
                D[x] = cv::saturate_cast<uchar>(sum[x]);
                sum[x] = beta * buf[x];
            }
            prev_dy = dy;
        } else {
            for (int x = 0; x < dw; ++x) sum[x] += beta * buf[x];
        }
    }
    uchar* D = dst.ptr<uchar>(prev_dy);
    for (int x = 0; x < dw; ++x) D[x] = cv::saturate_cast<uchar>(sum[x]);
    return true;
}

}  // namespace autoaim
