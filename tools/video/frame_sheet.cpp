// Contact sheet of chosen video frames, for looking at what the detector saw.
//
//   frame_sheet VIDEO OUT.jpg [--cols N] [--width PX] FRAME [FRAME ...]
//
// Each frame is downscaled to --width (default 480) and labelled with its index; frames are
// tiled --cols per row (default 3). Frame indices match plate_test --dump's "frame" column.
// Used to attribute missed or mislabelled detections (docs/IMPROVEMENT_LOG.md, stage 3).
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s VIDEO OUT.jpg [--cols N] [--width PX] FRAME [FRAME ...]\n", argv[0]);
        return 2;
    }
    int cols = 3, width = 480;
    std::vector<int> frames;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cols" && i + 1 < argc) cols = std::max(1, std::atoi(argv[++i]));
        else if (a == "--width" && i + 1 < argc) width = std::max(64, std::atoi(argv[++i]));
        else frames.push_back(std::atoi(argv[i]));
    }
    if (frames.empty()) {
        std::fprintf(stderr, "no frames given\n");
        return 2;
    }
    cv::VideoCapture cap(argv[1]);
    if (!cap.isOpened()) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    // Read sequentially: seeking in MJPG AVI files is not frame-exact.
    const std::set<int> wanted(frames.begin(), frames.end());
    std::map<int, cv::Mat> got;
    cv::Mat f;
    for (int i = 0; i <= *wanted.rbegin() && cap.read(f); ++i)
        if (wanted.count(i)) got[i] = f.clone();
    if (got.empty()) {
        std::fprintf(stderr, "none of the frames exist\n");
        return 1;
    }
    const cv::Size src = got.begin()->second.size();
    const int height = width * src.height / src.width;
    const int rows = (static_cast<int>(frames.size()) + cols - 1) / cols;
    cv::Mat sheet(rows * height, cols * width, CV_8UC3, cv::Scalar(0, 0, 0));
    for (std::size_t k = 0; k < frames.size(); ++k) {
        const auto it = got.find(frames[k]);
        if (it == got.end()) continue;
        cv::Mat tile;
        cv::resize(it->second, tile, {width, height}, 0, 0, cv::INTER_AREA);
        cv::putText(tile, "f" + std::to_string(frames[k]), {6, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    {0, 255, 255}, 2);
        tile.copyTo(sheet(cv::Rect(static_cast<int>(k % cols) * width, static_cast<int>(k / cols) * height,
                                   width, height)));
    }
    if (!cv::imwrite(argv[2], sheet)) {
        std::fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    return 0;
}
