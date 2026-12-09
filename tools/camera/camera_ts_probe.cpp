// Camera timestamp probe (Hikrobot MVS SDK, live camera required).
//
// Measures the two facts MvsCamera's device-clock exposure stamps rely on, so that
// camera.transfer_latency_us can be re-measured on a new robot PC or USB controller:
//   1. when the camera latches its frame timestamp (exposure start or end), and
//   2. how long readout + transfer take per byte of payload.
//
// Method: the lower envelope of (host arrival time - device time) equals a constant, plus the
// exposure when the stamp is latched at exposure start, plus the payload-dependent readout and
// transfer time. Sweeping the exposure and the image height moves that envelope; its jumps give
// both answers. The probe also lists the camera's timestamp-related nodes (tick frequency, latch
// commands) and the device clock drift against steady_clock.
//
//   ./build/camera_ts_probe [--device N] [--frames N]
//
// Needs exclusive access: stop plate_test / plate_headless first. Every setting the probe changes
// (height, exposure, frame rate, trigger mode, auto exposure) is restored before it exits.
#include <MvCameraControl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

double steadyNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Sample {
    double arrival;       // steady_clock seconds when GetImageBuffer returned
    std::uint64_t ticks;  // device timestamp
};

void printInt(void* h, const char* key) {
    MVCC_INTVALUE_EX v{};
    const int r = MV_CC_GetIntValueEx(h, key, &v);
    if (r == MV_OK)
        std::printf("  %-30s %lld  [%lld .. %lld]\n", key, static_cast<long long>(v.nCurValue),
                    static_cast<long long>(v.nMin), static_cast<long long>(v.nMax));
    else
        std::printf("  %-30s (not available, 0x%08x)\n", key, static_cast<unsigned>(r));
}

void printFloat(void* h, const char* key) {
    MVCC_FLOATVALUE v{};
    const int r = MV_CC_GetFloatValue(h, key, &v);
    if (r == MV_OK)
        std::printf("  %-30s %.3f  [%.3f .. %.3f]\n", key, v.fCurValue, v.fMin, v.fMax);
    else
        std::printf("  %-30s (not available, 0x%08x)\n", key, static_cast<unsigned>(r));
}

// Everything the probe changes, saved on open and put back on every exit path.
class CameraSession {
public:
    ~CameraSession() { close(); }

    bool open(const MV_CC_DEVICE_INFO* info) {
        if (MV_CC_CreateHandle(&h_, info) != MV_OK) return false;
        const int r = MV_CC_OpenDevice(h_, MV_ACCESS_Exclusive, 0);
        if (r != MV_OK) {
            std::fprintf(stderr, "OpenDevice failed: 0x%08x (is plate_test / plate_headless running?)\n",
                         static_cast<unsigned>(r));
            MV_CC_DestroyHandle(h_);
            h_ = nullptr;
            return false;
        }
        MVCC_INTVALUE_EX iv{};
        have_height_ = MV_CC_GetIntValueEx(h_, "Height", &iv) == MV_OK;
        height_ = iv.nCurValue;
        height_inc_ = std::max<std::int64_t>(1, iv.nInc);
        height_min_ = iv.nMin;
        MVCC_FLOATVALUE fv{};
        have_exposure_ = MV_CC_GetFloatValue(h_, "ExposureTime", &fv) == MV_OK;
        exposure_ = fv.fCurValue;
        have_rate_ = MV_CC_GetFloatValue(h_, "AcquisitionFrameRate", &fv) == MV_OK;
        rate_ = fv.fCurValue;
        have_rate_enable_ = MV_CC_GetBoolValue(h_, "AcquisitionFrameRateEnable", &rate_enable_) == MV_OK;
        MVCC_ENUMVALUE ev{};
        have_trigger_ = MV_CC_GetEnumValue(h_, "TriggerMode", &ev) == MV_OK;
        trigger_ = ev.nCurValue;
        have_exposure_auto_ = MV_CC_GetEnumValue(h_, "ExposureAuto", &ev) == MV_OK;
        exposure_auto_ = ev.nCurValue;
        return true;
    }

    void close() {
        if (!h_) return;
        MV_CC_StopGrabbing(h_);
        if (have_height_) MV_CC_SetIntValueEx(h_, "Height", height_);
        if (have_exposure_auto_) MV_CC_SetEnumValue(h_, "ExposureAuto", exposure_auto_);
        if (have_exposure_) MV_CC_SetFloatValue(h_, "ExposureTime", exposure_);
        if (have_rate_enable_) MV_CC_SetBoolValue(h_, "AcquisitionFrameRateEnable", rate_enable_);
        if (have_rate_) MV_CC_SetFloatValue(h_, "AcquisitionFrameRate", rate_);
        if (have_trigger_) MV_CC_SetEnumValue(h_, "TriggerMode", trigger_);
        std::printf("Restored: height %lld, exposure %.0f us, frame rate %.2f Hz\n",
                    static_cast<long long>(height_), exposure_, rate_);
        MV_CC_CloseDevice(h_);
        MV_CC_DestroyHandle(h_);
        h_ = nullptr;
    }

    void* handle() const { return h_; }
    std::int64_t height() const { return height_; }
    // Largest height <= h the camera accepts.
    std::int64_t validHeight(std::int64_t h) const {
        h = std::max(height_min_, h);
        return h - (h - height_min_) % height_inc_;
    }

private:
    void* h_ = nullptr;
    bool have_height_ = false, have_exposure_ = false, have_rate_ = false;
    bool have_rate_enable_ = false, have_trigger_ = false, have_exposure_auto_ = false;
    std::int64_t height_ = 0, height_inc_ = 1, height_min_ = 0;
    float exposure_ = 0.f, rate_ = 0.f;
    bool rate_enable_ = false;
    unsigned trigger_ = 0, exposure_auto_ = 0;
};

bool grab(void* h, int n, std::vector<Sample>& out) {
    out.clear();
    int errors = 0;
    MV_FRAME_OUT f{};
    while (static_cast<int>(out.size()) < n) {
        const int r = MV_CC_GetImageBuffer(h, &f, 1000);
        const double t = steadyNow();
        if (r != MV_OK) {
            std::fprintf(stderr, "GetImageBuffer failed: 0x%08x\n", static_cast<unsigned>(r));
            if (++errors >= 3) return false;
            continue;
        }
        const auto& info = f.stFrameInfo;
        out.push_back({t, (static_cast<std::uint64_t>(info.nDevTimeStampHigh) << 32) | info.nDevTimeStampLow});
        MV_CC_FreeImageBuffer(h, &f);
    }
    return true;
}

// Lower envelope of d = arrival - device seconds: minimum per 0.5 s bin, then a least-squares
// line through the minima (its slope is the device clock drift).
struct Envelope {
    double a = 0.0, b = 0.0, t0 = 0.0;  // d(t) = a + b * (t - t0)
    double first_t = 0.0, last_t = 0.0;
    double res_p50_ms = 0.0, res_p99_ms = 0.0;  // host-side delay above the envelope
    double at(double t) const { return a + b * (t - t0); }
};

Envelope fitEnvelope(const std::vector<Sample>& all, double tick_s) {
    const std::vector<Sample> v(all.begin() + std::min<std::size_t>(10, all.size()), all.end());
    Envelope e;
    e.t0 = e.first_t = v.front().arrival;
    e.last_t = v.back().arrival;
    const auto d = [tick_s](const Sample& s) { return s.arrival - static_cast<double>(s.ticks) * tick_s; };
    std::vector<std::pair<double, double>> mins;
    for (std::size_t i = 0; i < v.size();) {
        const double bin_end = v[i].arrival + 0.5;
        double m = 1e300, mt = 0.0;
        for (; i < v.size() && v[i].arrival < bin_end; ++i)
            if (d(v[i]) < m) m = d(v[i]), mt = v[i].arrival;
        mins.emplace_back(mt - e.t0, m);
    }
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    const double n = static_cast<double>(mins.size());
    for (const auto& [x, y] : mins) sx += x, sy += y, sxx += x * x, sxy += x * y;
    const double den = n * sxx - sx * sx;
    e.b = (mins.size() > 1 && den > 0) ? (n * sxy - sx * sy) / den : 0.0;
    e.a = (sy - e.b * sx) / n;
    std::vector<double> res;
    for (const auto& s : v) res.push_back((d(s) - e.at(s.arrival)) * 1e3);
    std::sort(res.begin(), res.end());
    e.res_p50_ms = res[res.size() / 2];
    e.res_p99_ms = res[res.size() * 99 / 100];
    return e;
}

template <std::size_t N>
std::string fixedString(const unsigned char (&s)[N]) {
    return std::string(reinterpret_cast<const char*>(s), strnlen(reinterpret_cast<const char*>(s), N));
}

std::string serialOf(const MV_CC_DEVICE_INFO* di) {
    return di->nTLayerType == MV_GIGE_DEVICE ? fixedString(di->SpecialInfo.stGigEInfo.chSerialNumber)
                                             : fixedString(di->SpecialInfo.stUsb3VInfo.chSerialNumber);
}

}  // namespace

int main(int argc, char** argv) {
    unsigned device = 0;
    int frames = 160;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--device" && i + 1 < argc) device = static_cast<unsigned>(std::atoi(argv[++i]));
        else if (k == "--frames" && i + 1 < argc) frames = std::max(40, std::atoi(argv[++i]));
        else {
            std::printf("Usage: %s [--device N] [--frames N]\n", argv[0]);
            return k == "-h" || k == "--help" ? 0 : 2;
        }
    }

    MV_CC_Initialize();
    MV_CC_DEVICE_INFO_LIST list{};
    if (MV_CC_EnumDevices(MV_USB_DEVICE | MV_GIGE_DEVICE, &list) != MV_OK || device >= list.nDeviceNum) {
        std::fprintf(stderr, "Camera %u not found (%u device(s) enumerated)\n", device, list.nDeviceNum);
        MV_CC_Finalize();
        return 1;
    }
    const MV_CC_DEVICE_INFO* di = list.pDeviceInfo[device];
    std::printf("Camera %u: serial %s (%s)\n", device, serialOf(di).c_str(),
                di->nTLayerType == MV_GIGE_DEVICE ? "GigE" : "USB3");

    int rc = 0;
    {
        CameraSession cam;
        if (!cam.open(di)) {
            MV_CC_Finalize();
            return 1;
        }
        void* h = cam.handle();

        std::printf("\n[1] Timestamp-related nodes\n");
        for (const char* k : {"TimestampTickFrequency", "GevTimestampTickFrequency", "TimestampLatchValue",
                              "GevTimestampValue", "PayloadSize", "DeviceLinkSpeed",
                              "DeviceLinkCurrentThroughput", "DeviceLinkThroughputLimit", "Width", "Height"})
            printInt(h, k);
        for (const char* k : {"ResultingFrameRate", "ExposureTime", "SensorReadoutTime", "DeviceTemperature"})
            printFloat(h, k);
        for (const char* k : {"TimestampLatch", "GevTimestampControlLatch"}) {
            const int r = MV_CC_SetCommandValue(h, k);
            std::printf("  %-30s %s\n", k, r == MV_OK ? "supported (direct clock-offset measurement possible)"
                                                     : "not supported");
        }

        // 40 Hz leaves room for the 20 ms exposure step.
        MV_CC_SetEnumValueByString(h, "TriggerMode", "Off");
        MV_CC_SetEnumValueByString(h, "ExposureAuto", "Off");
        MV_CC_SetBoolValue(h, "AcquisitionFrameRateEnable", true);
        MV_CC_SetFloatValue(h, "AcquisitionFrameRate", 40.f);
        MV_CC_SetImageNodeNum(h, 2);
        MV_CC_SetGrabStrategy(h, MV_GrabStrategy_LatestImagesOnly);

        const std::int64_t full = cam.height();
        struct Segment {
            float exposure_us;
            std::int64_t height;
        };
        const Segment segs[] = {{2500.f, full},
                                {20000.f, full},
                                {2500.f, full},
                                {2500.f, cam.validHeight(full / 2)},
                                {2500.f, cam.validHeight(full / 4)},
                                {2500.f, full}};

        std::printf("\n[2] Arrival-minus-device envelope while sweeping exposure and height (%d frames each)\n",
                    frames);
        double tick_s = 0.0;
        std::vector<Envelope> env;
        std::vector<double> payload, exposure_s, level;  // level: envelope chained across segments
        std::vector<Sample> v;
        for (const auto& s : segs) {
            MV_CC_StopGrabbing(h);
            MV_CC_SetIntValueEx(h, "Height", s.height);
            MV_CC_SetFloatValue(h, "ExposureTime", s.exposure_us);
            MVCC_INTVALUE_EX ps{};
            MV_CC_GetIntValueEx(h, "PayloadSize", &ps);
            if (MV_CC_StartGrabbing(h) != MV_OK || !grab(h, frames, v)) {
                std::fprintf(stderr, "Grabbing failed; aborting\n");
                rc = 1;
                break;
            }
            if (tick_s == 0.0) {
                // Device tick period against steady_clock, rounded to a power of ten.
                const double raw = (v.back().arrival - v.front().arrival) /
                                   static_cast<double>(v.back().ticks - v.front().ticks);
                tick_s = std::pow(10.0, std::round(std::log10(raw)));
                std::printf("  device tick %.3g s (raw %.4g s)%s\n", tick_s, raw,
                            std::abs(raw / tick_s - 1.0) > 0.01 ? "  WARNING: not a power of ten" : "");
            }
            const Envelope e = fitEnvelope(v, tick_s);
            const double jump = env.empty() ? 0.0 : e.at(e.first_t) - env.back().at(env.back().last_t);
            level.push_back(level.empty() ? 0.0 : level.back() + jump);
            env.push_back(e);
            payload.push_back(static_cast<double>(ps.nCurValue));
            exposure_s.push_back(s.exposure_us * 1e-6);
            std::printf("  exposure %5.0f us  height %4lld  payload %8lld B | drift %+6.1f ppm | above envelope p50 "
                        "%.3f ms p99 %.3f ms | envelope step %+.3f ms\n",
                        s.exposure_us, static_cast<long long>(s.height), static_cast<long long>(ps.nCurValue),
                        e.b * 1e6, e.res_p50_ms, e.res_p99_ms, jump * 1e3);
        }

        if (rc == 0) {
            // (1) Exposure 2.5 -> 20 -> 2.5 ms: the envelope follows the exposure iff the stamp is
            // latched at exposure start.
            const double d_exp = exposure_s[1] - exposure_s[0];
            const double step = 0.5 * ((level[1] - level[0]) - (level[2] - level[1]));
            std::printf("\n[3] Results\n  exposure +%.1f ms moved the envelope by %+.2f ms -> ", d_exp * 1e3,
                        step * 1e3);
            if (std::abs(step - d_exp) < 1e-3) std::printf("timestamp latched at EXPOSURE START\n");
            else if (std::abs(step) < 1e-3) std::printf("timestamp latched at exposure END\n");
            else std::printf("unclear, repeat the measurement\n");

            // (2) Envelope vs payload over the 2.5 ms segments: slope = readout + transfer per byte.
            double sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
            for (std::size_t i = 0; i < level.size(); ++i) {
                if (std::abs(exposure_s[i] - exposure_s[0]) > 1e-9) continue;
                sx += payload[i], sy += level[i], sxx += payload[i] * payload[i], sxy += payload[i] * level[i];
                n += 1;
            }
            const double slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);  // s per byte
            const double full_payload = payload[0];
            std::printf("  readout + transfer: %.2f ns/B -> %.2f ms for a full %.0f B frame\n", slope * 1e9,
                        slope * full_payload * 1e3, full_payload);
            std::printf("  MvsCamera default estimate (3.5 ns/B): %.2f ms\n", 3.5e-9 * full_payload * 1e3);
            std::printf("  -> config: camera.transfer_latency_us: %.0f\n", slope * full_payload * 1e6);
            std::printf("  (the payload-independent part cannot be measured without a timestamp latch and is not "
                        "included)\n");
        }
    }  // CameraSession restores the settings and closes the camera here
    MV_CC_Finalize();
    return rc;
}
