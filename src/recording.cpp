#include "autoaim/recording.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace autoaim {

// ---------------------------------------------------------------- MjpegAviWriter

void MjpegAviWriter::put32(std::uint32_t v) {
    const char b[4] = {static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff),
                       static_cast<char>((v >> 16) & 0xff), static_cast<char>((v >> 24) & 0xff)};
    out_.write(b, 4);
    pos_ += 4;
}

void MjpegAviWriter::put16(std::uint16_t v) {
    const char b[2] = {static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff)};
    out_.write(b, 2);
    pos_ += 2;
}

void MjpegAviWriter::tag(const char* fourcc) {
    out_.write(fourcc, 4);
    pos_ += 4;
}

void MjpegAviWriter::patch32(std::uint64_t at, std::uint32_t v) {
    out_.seekp(static_cast<std::streamoff>(at));
    const std::uint64_t keep = pos_;
    put32(v);
    pos_ = keep;
    out_.seekp(static_cast<std::streamoff>(pos_));
}

bool MjpegAviWriter::open(const std::string& path, cv::Size size, double fps) {
    close();
    if (size.width <= 0 || size.height <= 0 || size.width > 65535 || size.height > 65535 || !(fps > 0.0))
        return false;
    out_.open(path, std::ios::binary | std::ios::trunc);
    if (!out_) return false;
    pos_ = 0;
    index_.clear();
    max_frame_ = 0;
    const auto w = static_cast<std::uint32_t>(size.width), h = static_cast<std::uint32_t>(size.height);
    const std::uint32_t scale = 1000, rate = static_cast<std::uint32_t>(std::lround(fps * scale));

    tag("RIFF");
    put32(0);  // patched in close()
    tag("AVI ");
    tag("LIST");
    put32(4 + (8 + 56) + (8 + 4 + (8 + 56) + (8 + 40)));
    tag("hdrl");
    tag("avih");
    put32(56);
    put32(static_cast<std::uint32_t>(std::lround(1e6 / fps)));  // dwMicroSecPerFrame
    put32(0);                                                  // dwMaxBytesPerSec
    put32(0);                                                  // dwPaddingGranularity
    put32(0x10);                                               // dwFlags: AVIF_HASINDEX
    total_frames_pos_ = pos_;
    put32(0);  // dwTotalFrames
    put32(0);  // dwInitialFrames
    put32(1);  // dwStreams
    avih_buffer_pos_ = pos_;
    put32(0);  // dwSuggestedBufferSize
    put32(w);
    put32(h);
    for (int i = 0; i < 4; ++i) put32(0);

    tag("LIST");
    put32(4 + (8 + 56) + (8 + 40));
    tag("strl");
    tag("strh");
    put32(56);
    tag("vids");
    tag("MJPG");
    put32(0);  // dwFlags
    put16(0);  // wPriority
    put16(0);  // wLanguage
    put32(0);  // dwInitialFrames
    put32(scale);
    put32(rate);
    put32(0);  // dwStart
    strh_length_pos_ = pos_;
    put32(0);  // dwLength
    strh_buffer_pos_ = pos_;
    put32(0);           // dwSuggestedBufferSize
    put32(0xffffffff);  // dwQuality: default
    put32(0);           // dwSampleSize
    put16(0);
    put16(0);
    put16(static_cast<std::uint16_t>(w));
    put16(static_cast<std::uint16_t>(h));
    tag("strf");
    put32(40);
    put32(40);  // BITMAPINFOHEADER.biSize
    put32(w);
    put32(h);
    put16(1);   // biPlanes
    put16(24);  // biBitCount
    tag("MJPG");
    put32(w * h * 3);
    for (int i = 0; i < 4; ++i) put32(0);

    tag("LIST");
    put32(0);  // patched in close()
    movi_pos_ = pos_;
    tag("movi");
    if (!out_) {
        out_.close();
        return false;
    }
    return true;
}

bool MjpegAviWriter::write(const std::vector<unsigned char>& jpeg) {
    if (!out_.is_open() || jpeg.empty() || jpeg.size() > 0x7fffffff) return false;
    const std::uint64_t padded = jpeg.size() + (jpeg.size() & 1u);
    // Room for this chunk, the index (8 + 16 per frame) and nothing more.
    if (pos_ + 8 + padded + 8 + 16 * (index_.size() + 1) > kMaxBytes) return false;
    const std::uint64_t chunk = pos_;
    tag("00dc");
    put32(static_cast<std::uint32_t>(jpeg.size()));
    out_.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
    pos_ += jpeg.size();
    if (jpeg.size() & 1u) {
        out_.put('\0');
        ++pos_;
    }
    if (!out_) return false;
    index_.push_back({static_cast<std::uint32_t>(chunk - movi_pos_), static_cast<std::uint32_t>(jpeg.size())});
    max_frame_ = std::max(max_frame_, static_cast<std::uint32_t>(jpeg.size()));
    return true;
}

void MjpegAviWriter::close() {
    if (!out_.is_open()) return;
    const std::uint64_t movi_end = pos_;
    tag("idx1");
    put32(static_cast<std::uint32_t>(16 * index_.size()));
    for (const Entry& e : index_) {
        tag("00dc");
        put32(0x10);  // AVIIF_KEYFRAME
        put32(e.offset);
        put32(e.size);
    }
    const auto n = static_cast<std::uint32_t>(index_.size());
    patch32(4, static_cast<std::uint32_t>(pos_ - 8));
    patch32(movi_pos_ - 4, static_cast<std::uint32_t>(movi_end - movi_pos_));
    patch32(total_frames_pos_, n);
    patch32(avih_buffer_pos_, max_frame_ + 8);
    patch32(strh_length_pos_, n);
    patch32(strh_buffer_pos_, max_frame_ + 8);
    out_.close();
}

// ---------------------------------------------------------------- stamps files

std::string stampsPathFor(const std::string& video_path) {
    std::filesystem::path p(video_path);
    p.replace_extension(".stamps.csv");
    return p.string();
}

std::vector<double> loadFrameStamps(const std::string& path) {
    std::vector<double> stamps;
    std::ifstream in(path);
    if (!in) return stamps;
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        if (line.empty() || line[0] == '#' || line.rfind("frame", 0) == 0) continue;
        const auto comma = line.find(',');
        if (comma == std::string::npos) throw std::runtime_error(path + ":" + std::to_string(line_no) + ": expected frame,stamp");
        const char* field = line.c_str();
        char* end = nullptr;
        const long frame = std::strtol(field, &end, 10);
        const bool frame_ok = end != field && end == field + comma;
        const char* stamp_field = field + comma + 1;
        const double stamp = std::strtod(stamp_field, &end);
        bool stamp_ok = end != stamp_field;
        for (const char* c = end; stamp_ok && *c; ++c) stamp_ok = std::isspace(static_cast<unsigned char>(*c)) != 0;
        if (!frame_ok || !stamp_ok || frame != static_cast<long>(stamps.size()) || !std::isfinite(stamp))
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": expected frame " +
                                     std::to_string(stamps.size()) + " and a stamp");
        if (!stamps.empty() && !(stamp > stamps.back()))
            throw std::runtime_error(path + ":" + std::to_string(line_no) + ": stamps must increase");
        stamps.push_back(stamp);
    }
    return stamps;
}

double medianInterval(const std::vector<double>& stamps) {
    if (stamps.size() < 2) return 0.0;
    std::vector<double> d(stamps.size() - 1);
    for (std::size_t i = 1; i < stamps.size(); ++i) d[i - 1] = stamps[i] - stamps[i - 1];
    std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
    return d[d.size() / 2];
}

// ---------------------------------------------------------------- AsyncRecorder

bool AsyncRecorder::start(const std::string& path, cv::Size size, double fps) {
    stop();
    std::filesystem::path p(path);
    if (p.extension() != ".avi") {
        p.replace_extension(".avi");
        std::cout << "[REC] Motion-JPEG AVI only: writing " << p.string() << "\n";
    }
    std::error_code ec;
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    fps_ = fps > 1.0 ? fps : 47.5;
    if (!avi_.open(p.string(), size, fps_)) {
        std::cerr << "[REC] Failed to open " << p.string() << "\n";
        return false;
    }
    stamps_out_.open(stampsPathFor(p.string()), std::ios::trunc);
    if (!stamps_out_) {
        std::cerr << "[REC] Failed to open " << stampsPathFor(p.string()) << "\n";
        avi_.close();
        return false;
    }
    stamps_out_ << "frame,stamp\n";
    path_ = p.string();
    saved_stamps_.clear();
    written_ = 0;
    dropped_ = 0;
    stopping_ = false;
    running_ = true;
    worker_ = std::thread(&AsyncRecorder::run, this);
    std::cout << "[REC] Started -> " << path_ << " (" << size.width << "x" << size.height << " @ " << fps_
              << " Hz, JPEG quality " << kJpegQuality << ", stamps in " << stampsPathFor(path_) << ")\n";
    return true;
}

void AsyncRecorder::push(const cv::Mat& frame, double stamp) {
    if (!running_ || frame.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopping_) return;
        if (queue_.size() >= kQueue) {
            ++dropped_;
            return;
        }
    }
    cv::Mat copy = frame.clone();  // outside the lock: 1440x1080x3 is ~0.5 ms
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopping_) return;
        queue_.emplace_back(std::move(copy), stamp);
    }
    cv_.notify_one();
}

void AsyncRecorder::run() {
    std::vector<unsigned char> jpeg;
    const std::vector<int> params{cv::IMWRITE_JPEG_QUALITY, kJpegQuality};
    bool full_reported = false;
    char line[64];
    for (;;) {
        std::pair<cv::Mat, double> item;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stopping_ || !queue_.empty(); });
            if (queue_.empty()) break;  // stopping and drained
            item = std::move(queue_.front());
            queue_.pop_front();
        }
        if (!cv::imencode(".jpg", item.first, jpeg, params) || !avi_.write(jpeg)) {
            ++dropped_;
            if (!full_reported) {
                std::cerr << "[REC] " << path_ << ": frame not saved (the 1 GB AVI limit, or a disk error); "
                          << "later frames are dropped too. Press v twice for a new file.\n";
                full_reported = true;
            }
            continue;
        }
        std::snprintf(line, sizeof(line), "%zu,%.6f\n", saved_stamps_.size(), item.second);
        stamps_out_ << line;
        saved_stamps_.push_back(item.second);
        ++written_;
    }
}

RecordingStats AsyncRecorder::stop() {
    RecordingStats s;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!running_) return s;
        stopping_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    avi_.close();
    stamps_out_.close();
    running_ = false;
    s.path = path_;
    s.written = written_;
    s.dropped = dropped_;
    const double nominal = 1.0 / fps_;
    for (std::size_t i = 1; i < saved_stamps_.size(); ++i) {
        const double d = saved_stamps_[i] - saved_stamps_[i - 1];
        if (d > 1.5 * nominal) ++s.gaps;
        s.longest_gap_ms = std::max(s.longest_gap_ms, 1e3 * d);
    }
    std::cout << "[REC] Saved " << s.path << ": " << s.written << " frames, dropped by the recorder " << s.dropped
              << ", gaps > 1.5 frame periods " << s.gaps << " (longest interval " << s.longest_gap_ms
              << " ms)\n";
    return s;
}

// ---------------------------------------------------------------- FrameRateEmulator

bool FrameRateEmulator::keep(double stamp) {
    if (!started_) {
        started_ = true;
        next_ = stamp + period_;
        return true;
    }
    if (stamp < next_ - half_source_) return false;
    while (next_ - half_source_ <= stamp) next_ += period_;
    return true;
}

}  // namespace autoaim
