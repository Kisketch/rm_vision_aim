// Bit-exact, faster replacement for cv::resize(src, dst, Size(), f, f, INTER_AREA) when shrinking an
// 8-bit 3-channel image by a non-integer factor (OpenCV's generic area path).
#pragma once

#include <opencv2/core.hpp>

namespace autoaim {

// Writes exactly what OpenCV's INTER_AREA would, about 2x faster. Returns false, leaving dst
// untouched, for inputs it does not cover (not CV_8UC3, f >= 1, or an integer 1/f, which OpenCV
// serves from a separate fast path): the caller then uses cv::resize.
bool resizeAreaExact(const cv::Mat& src, cv::Mat& dst, double f);

// The same, for output rows [row0, row1) only, into a dst already sized by resizeAreaSize(); each
// output row is computed exactly as by the whole-image call, so bands can run on different
// threads. Returns false for inputs resizeAreaExact() does not cover.
cv::Size resizeAreaSize(const cv::Size& src, double f);
bool resizeAreaExactRows(const cv::Mat& src, cv::Mat& dst, double f, int row0, int row1);

}  // namespace autoaim
