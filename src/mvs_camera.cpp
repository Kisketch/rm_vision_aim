#include "autoaim/mvs_camera.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "MvCameraControl.h"
#include "autoaim/device_clock.hpp"

namespace autoaim {
namespace {

// grab() never blocks longer than this, so the caller's stop flag (SIGINT) is seen quickly.
constexpr unsigned kGrabTimeoutMs = 200;
// No frame for this long (or 5 frame periods, whichever is longer) => the camera is lost.
constexpr double kStallTimeoutS = 2.0;
// Consecutive GetImageBuffer errors (other than a plain timeout) that count as lost.
constexpr int kMaxErrorStreak = 5;
// Reconnect back-off: first retry after kFirstRetryS, doubling up to kMaxRetryS. While waiting,
// grab() sleeps at most kMaxIdleSleepS per call.
constexpr double kFirstRetryS = 0.25;
constexpr double kMaxRetryS = 2.0;
constexpr double kMaxIdleSleepS = 0.1;
// Delay from the end of exposure until the frame is complete on the host (sensor readout +
// USB3 transfer), per payload byte. Measured on an MV-CS016-10UC: halving the payload
// (1555200 -> 777600 B) lowered the arrival floor by 2.75 ms, i.e. ~3.5 ns/B, ~5.4 ms per frame.
// camera.transfer_latency_us overrides the resulting estimate.
constexpr double kTransferNsPerByte = 3.5;
// Frames after an exposure change whose exposure is uncertain: mapped, but not learned from.
constexpr int kExposureSettleFrames = 3;

std::string mvError(const char* what, int code) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "MVS %s failed: 0x%08x", what, static_cast<unsigned>(code));
    return buf;
}

std::string serialOf(const MV_CC_DEVICE_INFO* info) {
    const unsigned char* sn = nullptr;
    std::size_t n = 0;
    if (info->nTLayerType == MV_USB_DEVICE) {
        sn = info->SpecialInfo.stUsb3VInfo.chSerialNumber;
        n = sizeof(info->SpecialInfo.stUsb3VInfo.chSerialNumber);
    } else if (info->nTLayerType == MV_GIGE_DEVICE) {
        sn = info->SpecialInfo.stGigEInfo.chSerialNumber;
        n = sizeof(info->SpecialInfo.stGigEInfo.chSerialNumber);
    }
    if (!sn) return {};
    const char* s = reinterpret_cast<const char*>(sn);
    return std::string(s, strnlen(s, n));
}

bool supportedPixelType(unsigned pt) {
    switch (pt) {
        case PixelType_Gvsp_Mono8:
        case PixelType_Gvsp_BayerRG8:
        case PixelType_Gvsp_BayerGB8:
        case PixelType_Gvsp_BayerGR8:
        case PixelType_Gvsp_BayerBG8:
        case PixelType_Gvsp_RGB8_Packed:
        case PixelType_Gvsp_BGR8_Packed:
        case PixelType_Gvsp_YUV422_Packed:
            return true;
        default:
            return false;
    }
}

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    const std::size_t k = std::min(v.size() - 1, static_cast<std::size_t>(q * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

// Optional timestamp diagnostics (AUTOAIM_CAMERA_TS_STATS=<seconds>): every interval, the
// distribution of old-minus-new exposure stamps and of host-side jitter.
struct TimestampStats {
    double interval_s = 0.0;  // 0 = off
    double t0 = -1.0, floor0 = 0.0;
    std::vector<double> diff_ms, jitter_ms, all_diff_ms;

    void add(double t, double diff_s, double jitter_s, const DeviceClockSync& clock,
             double transfer_s) {
        if (interval_s <= 0.0) return;
        if (!clock.ready()) {
            t0 = -1.0;
            return;
        }
        if (t0 < 0.0) {
            t0 = t;
            floor0 = clock.floor();
            diff_ms.clear();
            jitter_ms.clear();
        }
        diff_ms.push_back(diff_s * 1e3);
        jitter_ms.push_back(jitter_s * 1e3);
        if (all_diff_ms.size() < 2000000) all_diff_ms.push_back(diff_s * 1e3);
        if (t - t0 < interval_s) return;
        std::fprintf(stderr,
                     "[MvsCamera ts] %.1f s, %zu frames | old-new ms: min %.3f p10 %.3f p50 %.3f "
                     "p90 %.3f p99 %.3f max %.3f | host jitter ms: p50 %.3f p99 %.3f max %.3f | "
                     "transfer %.3f ms | floor drift %+.1f ppm | tick %.0f ns | reanchors %u\n",
                     t - t0, diff_ms.size(), percentile(diff_ms, 0.0), percentile(diff_ms, 0.1),
                     percentile(diff_ms, 0.5), percentile(diff_ms, 0.9), percentile(diff_ms, 0.99),
                     percentile(diff_ms, 1.0), percentile(jitter_ms, 0.5),
                     percentile(jitter_ms, 0.99), percentile(jitter_ms, 1.0), transfer_s * 1e3,
                     (clock.floor() - floor0) / (t - t0) * 1e6, clock.tickSeconds() * 1e9,
                     clock.reanchors());
        t0 = t;
        floor0 = clock.floor();
        diff_ms.clear();
        jitter_ms.clear();
    }

    void printTotal() const {
        if (interval_s <= 0.0 || all_diff_ms.empty()) return;
        std::fprintf(stderr,
                     "[MvsCamera ts] total %zu frames | old-new ms: min %.3f p1 %.3f p10 %.3f "
                     "p50 %.3f p90 %.3f p99 %.3f max %.3f\n",
                     all_diff_ms.size(), percentile(all_diff_ms, 0.0),
                     percentile(all_diff_ms, 0.01), percentile(all_diff_ms, 0.1),
                     percentile(all_diff_ms, 0.5), percentile(all_diff_ms, 0.9),
                     percentile(all_diff_ms, 0.99), percentile(all_diff_ms, 1.0));
    }
};

}  // namespace

double MvsCamera::steadyNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class MvsCamera::Impl {
public:
    explicit Impl(const CameraConfig& c)
        : cfg(c), exposure_req(c.exposure_us), gain_req(c.gain_db) {
        if (const char* s = std::getenv("AUTOAIM_CAMERA_TS_STATS")) stats.interval_s = std::atof(s);
    }
    ~Impl() {
        closeHandle();
        if (sdk_ready) MV_CC_Finalize();
        stats.printTotal();
    }

    CameraConfig cfg;
    double exposure_req, gain_req;  // re-applied on every (re)open
    bool sdk_ready = false;
    void* handle = nullptr;
    std::string serial;  // bound on first open; reconnects only accept this device
    std::atomic<bool> disconnect_event{false};

    // read back from the device by the last open()
    double exposure_us = 0.0, gain_db = 0.0, fps = 0.0;
    double transfer_s = 0.0;

    // stream health / reconnect state
    double last_frame_t = 0.0;
    int error_streak = 0;
    double lost_t = 0.0, next_try_t = 0.0, backoff_s = kFirstRetryS;
    int attempts = 0;
    unsigned reconnects = 0;
    bool unsupported_logged = false;

    DeviceClockSync clock;
    int exposure_settle = 0;
    bool tick_reject_logged = false;
    TimestampStats stats;

    static void __stdcall onException(unsigned int msg, void* user) {
        if (msg == MV_EXCEPTION_DEV_DISCONNECT) static_cast<Impl*>(user)->disconnect_event = true;
    }

    double stallTimeout() const {
        return std::max(kStallTimeoutS, 5.0 / std::max(fps, 0.1) + exposure_us * 1e-6);
    }

    void closeHandle() {
        if (!handle) return;
        MV_CC_StopGrabbing(handle);
        MV_CC_CloseDevice(handle);
        MV_CC_DestroyHandle(handle);
        handle = nullptr;
    }

    // Finds the device, opens it, applies every setting and starts streaming. Throws
    // std::runtime_error with the handle closed on any failure.
    void open() {
        MV_CC_DEVICE_INFO_LIST list{};
        int ret = MV_CC_EnumDevices(MV_USB_DEVICE | MV_GIGE_DEVICE, &list);
        if (ret != MV_OK) throw std::runtime_error(mvError("EnumDevices", ret));
        MV_CC_DEVICE_INFO* dev = nullptr;
        if (serial.empty()) {
            if (cfg.device_index < 0 || static_cast<unsigned>(cfg.device_index) >= list.nDeviceNum)
                throw std::runtime_error("MVS camera not found (device_index " +
                                         std::to_string(cfg.device_index) + ", " +
                                         std::to_string(list.nDeviceNum) + " device(s) present)");
            dev = list.pDeviceInfo[cfg.device_index];
        } else {
            for (unsigned i = 0; i < list.nDeviceNum && !dev; ++i)
                if (list.pDeviceInfo[i] && serialOf(list.pDeviceInfo[i]) == serial)
                    dev = list.pDeviceInfo[i];
            if (!dev)
                throw std::runtime_error("camera " + serial + " not present (" +
                                         std::to_string(list.nDeviceNum) + " device(s) enumerated)");
        }

        try {
            configure(dev);
        } catch (...) {
            closeHandle();
            throw;
        }
        if (serial.empty()) serial = serialOf(dev);
        clock.reset();
        exposure_settle = 0;
        error_streak = 0;
        last_frame_t = MvsCamera::steadyNow();
    }

private:
    void configure(MV_CC_DEVICE_INFO* dev) {
        auto set = [](const char* what, int r) {
            if (r != MV_OK) throw std::runtime_error(mvError(what, r));
        };
        void* h = nullptr;
        set("CreateHandle", MV_CC_CreateHandle(&h, dev));
        handle = h;
        set("OpenDevice", MV_CC_OpenDevice(handle, MV_ACCESS_Exclusive, 0));

        set("SetTriggerMode", MV_CC_SetEnumValueByString(handle, "TriggerMode", "Off"));
        set("SetExposureAuto", MV_CC_SetEnumValueByString(handle, "ExposureAuto", "Off"));
        {
            MVCC_FLOATVALUE ev{};
            float target = static_cast<float>(exposure_req);
            if (MV_CC_GetFloatValue(handle, "ExposureTime", &ev) == MV_OK)
                target = std::clamp(target, ev.fMin, ev.fMax);
            set("SetExposureTime", MV_CC_SetFloatValue(handle, "ExposureTime", target));
        }

        if (int r = MV_CC_SetEnumValueByString(handle, "GainAuto", "Off"); r != MV_OK) {
            std::fprintf(stderr, "MvsCamera warning: SetGainAuto(Off) returned 0x%08x\n",
                         static_cast<unsigned>(r));
        }
        {
            MVCC_FLOATVALUE gv{};
            float target_gain = static_cast<float>(gain_req);
            if (MV_CC_GetFloatValue(handle, "Gain", &gv) == MV_OK) {
                target_gain = std::clamp(target_gain, gv.fMin, gv.fMax);
            }
            if (int r = MV_CC_SetFloatValue(handle, "Gain", target_gain); r != MV_OK) {
                std::fprintf(stderr, "MvsCamera warning: SetGain(%.1f) returned 0x%08x\n",
                             target_gain, static_cast<unsigned>(r));
            }
            gain_db = target_gain;
            if (MV_CC_GetFloatValue(handle, "Gain", &gv) == MV_OK) gain_db = gv.fCurValue;
        }
        if (!cfg.balance_white_auto.empty()) {
            if (int r = MV_CC_SetEnumValueByString(handle, "BalanceWhiteAuto",
                                                   cfg.balance_white_auto.c_str());
                r != MV_OK) {
                std::fprintf(stderr, "MvsCamera warning: BalanceWhiteAuto(%s) returned 0x%08x\n",
                             cfg.balance_white_auto.c_str(), static_cast<unsigned>(r));
            }
        }

        set("SetFrameRateEnable", MV_CC_SetBoolValue(handle, "AcquisitionFrameRateEnable", true));
        set("SetFrameRate", MV_CC_SetFloatValue(handle, "AcquisitionFrameRate",
                                                static_cast<float>(cfg.frame_rate)));

        exposure_us = exposure_req;
        MVCC_FLOATVALUE expv{};
        if (MV_CC_GetFloatValue(handle, "ExposureTime", &expv) == MV_OK) exposure_us = expv.fCurValue;

        MVCC_FLOATVALUE fpsv{};
        if (MV_CC_GetFloatValue(handle, "ResultingFrameRate", &fpsv) == MV_OK && fpsv.fCurValue > 0)
            fps = fpsv.fCurValue;
        else
            fps = cfg.frame_rate;

        MVCC_ENUMVALUE pf{};
        set("GetPixelFormat", MV_CC_GetEnumValue(handle, "PixelFormat", &pf));
        if (!supportedPixelType(pf.nCurValue)) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "unsupported pixel format 0x%08x", pf.nCurValue);
            throw std::runtime_error(buf);
        }

        MVCC_INTVALUE_EX payload{};
        const bool have_payload = MV_CC_GetIntValueEx(handle, "PayloadSize", &payload) == MV_OK;
        if (cfg.transfer_latency_us >= 0.0) {
            transfer_s = cfg.transfer_latency_us * 1e-6;
        } else if (have_payload) {
            transfer_s = static_cast<double>(payload.nCurValue) * kTransferNsPerByte * 1e-9;
        } else {
            transfer_s = 0.0;
            std::fprintf(stderr, "MvsCamera warning: PayloadSize unreadable; transfer latency "
                                 "assumed 0 (set camera.transfer_latency_us)\n");
        }

        std::fprintf(stderr,
                     "MvsCamera: serial=%s exposure=%.0f us, gain=%.1f dB, fps=%.2f Hz, "
                     "pixel_format=0x%08x, payload=%lld B, transfer latency=%.2f ms%s\n",
                     serialOf(dev).c_str(), exposure_us, gain_db, fps, pf.nCurValue,
                     have_payload ? static_cast<long long>(payload.nCurValue) : -1LL,
                     transfer_s * 1e3, cfg.transfer_latency_us >= 0.0 ? " (configured)" : " (estimated)");

        if (int r = MV_CC_SetImageNodeNum(handle, 2); r != MV_OK)
            std::fprintf(stderr, "MvsCamera warning: SetImageNodeNum(2) returned 0x%08x\n",
                         static_cast<unsigned>(r));
        if (int r = MV_CC_SetGrabStrategy(handle, MV_GrabStrategy_LatestImagesOnly); r != MV_OK)
            std::fprintf(stderr, "MvsCamera warning: SetGrabStrategy(LatestImagesOnly) returned 0x%08x\n",
                         static_cast<unsigned>(r));

        disconnect_event = false;
        if (int r = MV_CC_RegisterExceptionCallBack(handle, &Impl::onException, this); r != MV_OK)
            std::fprintf(stderr, "MvsCamera warning: RegisterExceptionCallBack returned 0x%08x "
                                 "(unplugs are still caught by the stall timeout)\n",
                         static_cast<unsigned>(r));

        set("StartGrabbing", MV_CC_StartGrabbing(handle));
    }

public:
    void markLost(const std::string& why) {
        const double now = MvsCamera::steadyNow();
        std::fprintf(stderr,
                     "[MvsCamera] camera %s lost: %s (last frame %.2f s ago); closing it and "
                     "reconnecting\n",
                     serial.c_str(), why.c_str(), now - last_frame_t);
        closeHandle();
        lost_t = now;
        next_try_t = now + kFirstRetryS;
        backoff_s = kFirstRetryS;
        attempts = 0;
        clock.reset();
    }

    // Called by grab() while there is no handle. Returns true once streaming again; otherwise
    // sleeps briefly (never more than kMaxIdleSleepS) so that the caller keeps polling its
    // stop flag.
    bool serviceReconnect() {
        const double now = MvsCamera::steadyNow();
        if (now < next_try_t) {
            std::this_thread::sleep_for(
                std::chrono::duration<double>(std::min(next_try_t - now, kMaxIdleSleepS)));
            return false;
        }
        ++attempts;
        try {
            open();
        } catch (const std::exception& e) {
            const double wait = backoff_s;
            backoff_s = std::min(backoff_s * 2.0, kMaxRetryS);
            next_try_t = MvsCamera::steadyNow() + wait;
            if (attempts <= 5 || attempts % 10 == 0)
                std::fprintf(stderr,
                             "[MvsCamera] reconnect attempt %d failed (%.1f s since loss): %s; "
                             "retrying in %.2f s%s\n",
                             attempts, now - lost_t, e.what(), wait,
                             attempts == 5 ? " (from now on every 10th failure is logged)" : "");
            return false;
        }
        ++reconnects;
        std::fprintf(stderr, "[MvsCamera] reconnected to %s after %.1f s (%d attempt%s, reconnect #%u)\n",
                     serial.c_str(), MvsCamera::steadyNow() - lost_t, attempts,
                     attempts == 1 ? "" : "s", reconnects);
        return true;
    }
};

MvsCamera::MvsCamera(const CameraConfig& cfg) : impl_(std::make_unique<Impl>(cfg)) {
    if (int r = MV_CC_Initialize(); r != MV_OK)
        std::fprintf(stderr, "MvsCamera warning: MV_CC_Initialize returned 0x%08x\n",
                     static_cast<unsigned>(r));
    impl_->sdk_ready = true;
    impl_->open();  // on failure impl_ is destroyed, which also finalizes the SDK
    exposure_us_actual_ = impl_->exposure_us;
    gain_db_actual_ = impl_->gain_db;
    actual_fps_ = impl_->fps;
}

MvsCamera::~MvsCamera() = default;

double MvsCamera::setExposureUs(double exposure_us) {
    Impl& m = *impl_;
    m.exposure_req = exposure_us;
    if (!m.handle) return exposure_us_actual_;
    MVCC_FLOATVALUE ev{};
    float target = static_cast<float>(exposure_us);
    if (MV_CC_GetFloatValue(m.handle, "ExposureTime", &ev) == MV_OK) {
        target = std::clamp(target, ev.fMin, ev.fMax);
    }
    m.exposure_req = target;
    if (MV_CC_SetFloatValue(m.handle, "ExposureTime", target) == MV_OK &&
        MV_CC_GetFloatValue(m.handle, "ExposureTime", &ev) == MV_OK) {
        if (ev.fCurValue != m.exposure_us) m.exposure_settle = kExposureSettleFrames;
        m.exposure_us = exposure_us_actual_ = ev.fCurValue;
    }
    return exposure_us_actual_;
}

double MvsCamera::setGainDb(double gain_db) {
    Impl& m = *impl_;
    m.gain_req = gain_db;
    if (!m.handle) return gain_db_actual_;
    MVCC_FLOATVALUE gv{};
    float target = static_cast<float>(gain_db);
    if (MV_CC_GetFloatValue(m.handle, "Gain", &gv) == MV_OK) {
        target = std::clamp(target, gv.fMin, gv.fMax);
    }
    m.gain_req = target;
    if (MV_CC_SetFloatValue(m.handle, "Gain", target) == MV_OK &&
        MV_CC_GetFloatValue(m.handle, "Gain", &gv) == MV_OK) {
        m.gain_db = gain_db_actual_ = gv.fCurValue;
    }
    return gain_db_actual_;
}

bool MvsCamera::grab(cv::Mat& bgr, double& exposure_stamp) {
    Impl& m = *impl_;
    if (!m.handle) {
        if (!m.serviceReconnect()) return false;
        exposure_us_actual_ = m.exposure_us;
        gain_db_actual_ = m.gain_db;
        actual_fps_ = m.fps;
    }
    if (m.disconnect_event) {
        m.markLost("SDK reported a device disconnect");
        return false;
    }

    MV_FRAME_OUT frame{};
    const int ret = MV_CC_GetImageBuffer(m.handle, &frame, kGrabTimeoutMs);
    const double arrival = steadyNow();
    if (ret != MV_OK) {
        if (m.disconnect_event) {
            m.markLost("SDK reported a device disconnect");
        } else if (ret != static_cast<int>(MV_E_NODATA)) {
            if (m.error_streak++ == 0)
                std::fprintf(stderr, "[MvsCamera] %s\n", mvError("GetImageBuffer", ret).c_str());
            if (m.error_streak >= kMaxErrorStreak)
                m.markLost(mvError("GetImageBuffer", ret) + ", " + std::to_string(m.error_streak) +
                           " times in a row");
        } else if (!MV_CC_IsDeviceConnected(m.handle)) {
            m.markLost("device no longer connected");
        } else if (arrival - m.last_frame_t > m.stallTimeout()) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "no frame for %.1f s", arrival - m.last_frame_t);
            m.markLost(buf);
        }
        return false;
    }
    m.error_streak = 0;
    m.last_frame_t = arrival;

    const MV_FRAME_OUT_INFO_EX& info = frame.stFrameInfo;

    // The device latches its timestamp at the start of exposure (on the MV-CS016-10UC the
    // arrival floor moves 1:1 with exposure time), so the per-frame known delay from the
    // timestamp to host arrival is exposure + readout/transfer + host jitter.
    const std::uint64_t dev_ticks =
        (static_cast<std::uint64_t>(info.nDevTimeStampHigh) << 32) | info.nDevTimeStampLow;
    const double exp_s = m.exposure_us * 1e-6;
    const bool learn = m.exposure_settle <= 0;
    if (!learn) --m.exposure_settle;
    m.clock.addSample(dev_ticks, arrival, exp_s, learn);
    if (m.clock.ready()) {
        // floor = clock offset + minimum (readout + transfer) => exposure start in host time is
        // map() - transfer.
        exposure_stamp = m.clock.map(dev_ticks) - m.transfer_s + 0.5 * exp_s;
    } else {
        exposure_stamp = arrival - m.transfer_s - 0.5 * exp_s;
        if (m.clock.rejectedTickRate() > 0.0 && !m.tick_reject_logged) {
            m.tick_reject_logged = true;
            std::fprintf(stderr,
                         "[MvsCamera] device timestamp rate %.4g ticks/s is not a power of ten; "
                         "stamping frames by host arrival until it is\n",
                         m.clock.rejectedTickRate());
        }
    }
    const double old_stamp = arrival - 0.5 * exp_s;  // previous formula, for diagnostics
    m.stats.add(arrival, old_stamp - exposure_stamp, m.clock.residual(), m.clock, m.transfer_s);

    const int w = info.nWidth, h = info.nHeight;
    bool ok = true;
    switch (info.enPixelType) {
        case PixelType_Gvsp_Mono8:
            cv::cvtColor(cv::Mat(h, w, CV_8UC1, frame.pBufAddr), bgr, cv::COLOR_GRAY2BGR);
            break;
        // GenICam names Bayer patterns by row-0 (0,0)-(0,1), whereas OpenCV names
        // COLOR_BayerXY2BGR by row-1 (1,1)-(1,2), which swaps R and B:
        //   GenICam BayerRG8 == OpenCV COLOR_BayerBG2BGR (== COLOR_BayerRG2RGB)
        case PixelType_Gvsp_BayerRG8:
            cv::cvtColor(cv::Mat(h, w, CV_8UC1, frame.pBufAddr), bgr, cv::COLOR_BayerBG2BGR);
            break;
        case PixelType_Gvsp_BayerGB8:
            cv::cvtColor(cv::Mat(h, w, CV_8UC1, frame.pBufAddr), bgr, cv::COLOR_BayerGR2BGR);
            break;
        case PixelType_Gvsp_BayerGR8:
            cv::cvtColor(cv::Mat(h, w, CV_8UC1, frame.pBufAddr), bgr, cv::COLOR_BayerGB2BGR);
            break;
        case PixelType_Gvsp_BayerBG8:
            cv::cvtColor(cv::Mat(h, w, CV_8UC1, frame.pBufAddr), bgr, cv::COLOR_BayerRG2BGR);
            break;
        case PixelType_Gvsp_RGB8_Packed:
            cv::cvtColor(cv::Mat(h, w, CV_8UC3, frame.pBufAddr), bgr, cv::COLOR_RGB2BGR);
            break;
        case PixelType_Gvsp_BGR8_Packed:
            cv::Mat(h, w, CV_8UC3, frame.pBufAddr).copyTo(bgr);
            break;
        case PixelType_Gvsp_YUV422_Packed:
            cv::cvtColor(cv::Mat(h, w, CV_8UC2, frame.pBufAddr), bgr, cv::COLOR_YUV2BGR_Y422);
            break;
        default:
            if (!m.unsupported_logged) {
                m.unsupported_logged = true;
                std::fprintf(stderr, "MvsCamera: unsupported pixel type 0x%08x\n",
                             static_cast<unsigned>(info.enPixelType));
            }
            ok = false;
            break;
    }
    MV_CC_FreeImageBuffer(m.handle, &frame);
    return ok;
}

}  // namespace autoaim
