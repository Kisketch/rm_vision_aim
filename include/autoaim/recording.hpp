#pragma once

#include <opencv2/core.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace autoaim {

// Motion-JPEG AVI (RIFF, AVI 1.0) built from JPEG frames encoded by the caller. cv::VideoWriter's
// MJPG encoders manage 135-177 fps on a 1440x1080 frame, short of a 165 Hz camera; libjpeg through
// cv::imencode takes ~2.5 ms. The file opens in cv::VideoCapture and in ordinary players.
class MjpegAviWriter {
public:
    // AVI 1.0 offsets are 32-bit and many readers stop at 1 GiB: the file stops growing here.
    static constexpr std::uint64_t kMaxBytes = 1000ull * 1000ull * 1000ull;

    MjpegAviWriter() = default;
    MjpegAviWriter(const MjpegAviWriter&) = delete;
    MjpegAviWriter& operator=(const MjpegAviWriter&) = delete;
    ~MjpegAviWriter() { close(); }

    bool open(const std::string& path, cv::Size size, double fps);
    // Appends one JPEG frame. False (frame not stored) when not open, full or on an I/O error.
    bool write(const std::vector<unsigned char>& jpeg);
    // Writes the index and the final sizes; the file is unreadable until this runs.
    void close();
    bool isOpen() const { return out_.is_open(); }
    std::size_t frames() const { return index_.size(); }
    std::uint64_t bytes() const { return pos_; }

private:
    struct Entry {
        std::uint32_t offset;
        std::uint32_t size;
    };
    void put32(std::uint32_t v);
    void put16(std::uint16_t v);
    void tag(const char* fourcc);
    void patch32(std::uint64_t at, std::uint32_t v);

    std::ofstream out_;
    std::vector<Entry> index_;
    std::uint64_t pos_ = 0;       // bytes written so far
    std::uint64_t movi_pos_ = 0;  // position of the "movi" fourcc (index offsets are relative to it)
    std::uint64_t total_frames_pos_ = 0, avih_buffer_pos_ = 0, strh_length_pos_ = 0, strh_buffer_pos_ = 0;
    std::uint32_t max_frame_ = 0;
};

// "<dir>/rec_x.avi" -> "<dir>/rec_x.stamps.csv": the capture time of every frame of a recording.
std::string stampsPathFor(const std::string& video_path);

// Capture stamps (s), one per video frame in order; empty when the file does not exist. Throws
// std::runtime_error when it exists but cannot be parsed or is not strictly increasing.
std::vector<double> loadFrameStamps(const std::string& path);

// Median interval of a stamp sequence (0 when there are fewer than two stamps).
double medianInterval(const std::vector<double>& stamps);

struct RecordingStats {
    std::string path;
    std::size_t written = 0;
    std::size_t dropped = 0;    // frames the recorder could not keep up with (queue full, file full)
    std::size_t gaps = 0;       // intervals > 1.5 x the nominal period between saved frames
    double longest_gap_ms = 0;  // (camera dropouts and recorder drops both show up here)
};

// Raw camera recording on a background thread: each frame is JPEG-encoded (quality 90) into an
// MjpegAviWriter, and its capture stamp is appended to stampsPathFor(path), so a replay keeps the
// real timing even when frames were lost.
class AsyncRecorder {
public:
    AsyncRecorder() = default;
    AsyncRecorder(const AsyncRecorder&) = delete;
    AsyncRecorder& operator=(const AsyncRecorder&) = delete;
    ~AsyncRecorder() { stop(); }

    // A path without the .avi extension gets it. Returns false if the files cannot be created.
    bool start(const std::string& path, cv::Size size, double fps);
    // Copies the frame; drops it (counted) when the encoder is more than kQueue frames behind.
    void push(const cv::Mat& frame, double stamp);
    RecordingStats stop();

    bool active() const { return running_; }
    std::size_t writtenFrames() const { return written_; }
    const std::string& path() const { return path_; }

    static constexpr std::size_t kQueue = 32;
    static constexpr int kJpegQuality = 90;

private:
    void run();

    MjpegAviWriter avi_;
    std::ofstream stamps_out_;
    std::vector<double> saved_stamps_;
    std::string path_;
    double fps_ = 0;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::pair<cv::Mat, double>> queue_;
    std::thread worker_;
    std::atomic<bool> running_{false};
    bool stopping_ = false;  // under mu_
    std::atomic<std::size_t> written_{0};
    std::atomic<std::size_t> dropped_{0};
};

// Replays a recording as if a slower camera had captured it: keeps the source frame nearest each
// point of a regular grid at `fps` (within half a source interval). The grid keeps its phase over
// gaps in the source, so a dropout does not release a burst of frames.
class FrameRateEmulator {
public:
    FrameRateEmulator(double fps, double source_interval)
        : period_(1.0 / fps), half_source_(0.5 * source_interval) {}
    bool keep(double stamp);

private:
    double period_;
    double half_source_;
    double next_ = 0;
    bool started_ = false;
};

}  // namespace autoaim
