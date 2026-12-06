#include "autoaim/mvs_camera.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "MvCameraControl.h"

namespace autoaim {
namespace {

std::string mvError(const char* what, int code) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "MVS %s failed: 0x%08x", what, static_cast<unsigned>(code));
    return buf;
}

}  // namespace

double MvsCamera::steadyNow() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class MvsCamera::Impl {
public:
    void* handle = nullptr;
    int nodata_streak = 0;

    ~Impl() { close(); }

    void close() {
        if (handle) {
            MV_CC_StopGrabbing(handle);
            MV_CC_CloseDevice(handle);
            MV_CC_DestroyHandle(handle);
            handle = nullptr;
        }
        MV_CC_Finalize();
    }
};

MvsCamera::MvsCamera(const CameraConfig& cfg) : impl_(std::make_unique<Impl>()) {
    try {
        MV_CC_Initialize();

        MV_CC_DEVICE_INFO_LIST list{};
        int ret = MV_CC_EnumDevices(MV_USB_DEVICE | MV_GIGE_DEVICE, &list);
        if (ret != MV_OK) throw std::runtime_error(mvError("EnumDevices", ret));
        if (cfg.device_index < 0 || static_cast<unsigned>(cfg.device_index) >= list.nDeviceNum)
            throw std::runtime_error("MVS camera not found (device_index out of range)");

        ret = MV_CC_CreateHandle(&impl_->handle, list.pDeviceInfo[cfg.device_index]);
        if (ret != MV_OK) throw std::runtime_error(mvError("CreateHandle", ret));

        ret = MV_CC_OpenDevice(impl_->handle, MV_ACCESS_Exclusive, 0);
        if (ret != MV_OK) throw std::runtime_error(mvError("OpenDevice", ret));

        auto set = [](const char* what, int r) {
            if (r != MV_OK) throw std::runtime_error(mvError(what, r));
        };
        set("SetTriggerMode", MV_CC_SetEnumValueByString(impl_->handle, "TriggerMode", "Off"));
        set("SetExposureAuto", MV_CC_SetEnumValueByString(impl_->handle, "ExposureAuto", "Off"));
        set("SetExposureTime",
            MV_CC_SetFloatValue(impl_->handle, "ExposureTime", static_cast<float>(cfg.exposure_us)));

        if (int r = MV_CC_SetEnumValueByString(impl_->handle, "GainAuto", "Off"); r != MV_OK) {
            std::fprintf(stderr, "MvsCamera warning: SetGainAuto(Off) returned 0x%08x\n",
                         static_cast<unsigned>(r));
        }
        {
            MVCC_FLOATVALUE gv{};
            float target_gain = static_cast<float>(cfg.gain_db);
            if (MV_CC_GetFloatValue(impl_->handle, "Gain", &gv) == MV_OK) {
                target_gain = std::clamp(target_gain, gv.fMin, gv.fMax);
            }
            if (int r = MV_CC_SetFloatValue(impl_->handle, "Gain", target_gain); r != MV_OK) {
                std::fprintf(stderr, "MvsCamera warning: SetGain(%.1f) returned 0x%08x\n",
                             target_gain, static_cast<unsigned>(r));
            }
            if (MV_CC_GetFloatValue(impl_->handle, "Gain", &gv) == MV_OK) {
                gain_db_actual_ = gv.fCurValue;
            }
        }
        if (!cfg.balance_white_auto.empty()) {
            if (int r = MV_CC_SetEnumValueByString(impl_->handle, "BalanceWhiteAuto",
                                                   cfg.balance_white_auto.c_str());
                r != MV_OK) {
                std::fprintf(stderr, "MvsCamera warning: BalanceWhiteAuto(%s) returned 0x%08x\n",
                             cfg.balance_white_auto.c_str(), static_cast<unsigned>(r));
            }
        }

        set("SetFrameRateEnable",
            MV_CC_SetBoolValue(impl_->handle, "AcquisitionFrameRateEnable", true));
        set("SetFrameRate",
            MV_CC_SetFloatValue(impl_->handle, "AcquisitionFrameRate", static_cast<float>(cfg.frame_rate)));

        MVCC_FLOATVALUE expv{};
        if (MV_CC_GetFloatValue(impl_->handle, "ExposureTime", &expv) == MV_OK)
            exposure_us_actual_ = expv.fCurValue;

        MVCC_FLOATVALUE fpsv{};
        if (MV_CC_GetFloatValue(impl_->handle, "ResultingFrameRate", &fpsv) == MV_OK && fpsv.fCurValue > 0)
            actual_fps_ = fpsv.fCurValue;
        else
            actual_fps_ = cfg.frame_rate;

        MVCC_ENUMVALUE pf{};
        set("GetPixelFormat", MV_CC_GetEnumValue(impl_->handle, "PixelFormat", &pf));
        std::fprintf(stderr, "MvsCamera: exposure=%.0f us, gain=%.1f dB, fps=%.2f Hz, pixel_format=0x%08x\n",
                     exposure_us_actual_, gain_db_actual_, actual_fps_, pf.nCurValue);

        if (int r = MV_CC_SetImageNodeNum(impl_->handle, 2); r != MV_OK)
            std::fprintf(stderr, "MvsCamera warning: SetImageNodeNum(2) returned 0x%08x\n",
                         static_cast<unsigned>(r));
        if (int r = MV_CC_SetGrabStrategy(impl_->handle, MV_GrabStrategy_LatestImagesOnly); r != MV_OK)
            std::fprintf(stderr, "MvsCamera warning: SetGrabStrategy(LatestImagesOnly) returned 0x%08x\n",
                         static_cast<unsigned>(r));

        set("StartGrabbing", MV_CC_StartGrabbing(impl_->handle));
    } catch (...) {
        impl_->close();
        throw;
    }
}

MvsCamera::~MvsCamera() = default;

double MvsCamera::setExposureUs(double exposure_us) {
    if (!impl_ || !impl_->handle) return exposure_us_actual_;
    MVCC_FLOATVALUE ev{};
    float target = static_cast<float>(exposure_us);
    if (MV_CC_GetFloatValue(impl_->handle, "ExposureTime", &ev) == MV_OK) {
        target = std::clamp(target, ev.fMin, ev.fMax);
    }
    if (MV_CC_SetFloatValue(impl_->handle, "ExposureTime", target) == MV_OK &&
        MV_CC_GetFloatValue(impl_->handle, "ExposureTime", &ev) == MV_OK) {
        exposure_us_actual_ = ev.fCurValue;
    }
    return exposure_us_actual_;
}

double MvsCamera::setGainDb(double gain_db) {
    if (!impl_ || !impl_->handle) return gain_db_actual_;
    MVCC_FLOATVALUE gv{};
    float target = static_cast<float>(gain_db);
    if (MV_CC_GetFloatValue(impl_->handle, "Gain", &gv) == MV_OK) {
        target = std::clamp(target, gv.fMin, gv.fMax);
    }
    if (MV_CC_SetFloatValue(impl_->handle, "Gain", target) == MV_OK &&
        MV_CC_GetFloatValue(impl_->handle, "Gain", &gv) == MV_OK) {
        gain_db_actual_ = gv.fCurValue;
    }
    return gain_db_actual_;
}

bool MvsCamera::grab(cv::Mat& bgr, double& exposure_stamp) {
    MV_FRAME_OUT frame{};
    for (;;) {
        int ret = MV_CC_GetImageBuffer(impl_->handle, &frame, 1000);
        if (ret == MV_OK) {
            impl_->nodata_streak = 0;
            break;
        }
        if (ret == static_cast<int>(MV_E_NODATA) && ++impl_->nodata_streak <= 10) continue;
        return false;
    }

    exposure_stamp = steadyNow() - exposure_us_actual_ * 0.5e-6;

    const MV_FRAME_OUT_INFO_EX& info = frame.stFrameInfo;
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
            std::fprintf(stderr, "MvsCamera: unsupported pixel type 0x%08x\n",
                         static_cast<unsigned>(info.enPixelType));
            ok = false;
            break;
    }
    MV_CC_FreeImageBuffer(impl_->handle, &frame);
    return ok;
}

}  // namespace autoaim
