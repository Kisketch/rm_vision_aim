// Maps a camera's free-running device clock onto the host steady_clock.
//
// Every frame gives one sample  d = arrival - known_delay - ticks * tick,  where `arrival` is
// the host steady time the frame was handed to us and `known_delay` is the part of the
// device-event -> arrival delay that we know per frame (e.g. the exposure time when the
// device latches its timestamp at exposure start). Host-side delays (USB completion,
// scheduling, frames waiting in the SDK queue) only ever add to d, so the lower envelope of d
// ("floor") is  clock offset + minimum fixed transport latency. The floor drifts slowly because
// the two oscillators differ by tens of ppm, so it is tracked as a leaky minimum: a sample
// below the floor is adopted at once, and the floor may rise by at most `leak_per_s` per
// second of host time. A forward jump (host clock step, mis-accounted delay) bigger than the
// leak can follow is caught by re-anchoring when no sample came within `reanchor_threshold_s`
// of the floor for a whole window.
//
// The tick period is not taken on trust: it is measured against the host clock over the first
// samples and snapped to the nearest power of ten (1 ns .. 1 us). Until then (and if the
// measured rate is not close to a power of ten) ready() is false and callers should fall back
// to host arrival time.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace autoaim {

class DeviceClockSync {
public:
    struct Params {
        double leak_per_s = 200e-6;          // max upward floor drift followed (200 ppm)
        double reanchor_window_s = 3.0;      // ... and the window for detecting a forward jump
        int reanchor_min_samples = 20;
        double reanchor_threshold_s = 5e-3;
        double rate_min_span_s = 0.4;        // host time needed to measure the tick period
        int rate_min_samples = 15;
        double rate_tolerance = 0.02;        // |measured / power-of-ten - 1| accepted
    };

    DeviceClockSync() = default;
    explicit DeviceClockSync(const Params& p) : p_(p) {}

    void reset() {
        const Params p = p_;
        *this = DeviceClockSync(p);
    }

    // Adds one frame. learn = false maps the frame (residual() is valid) without letting it move
    // the floor, for frames whose known_delay is uncertain (e.g. right after an exposure change).
    void addSample(std::uint64_t ticks, double arrival, double known_delay, bool learn = true) {
        if (tick_s_ <= 0.0) {
            measureRate(ticks, arrival);
            if (tick_s_ <= 0.0) return;
            floor_ = sampleValue(ticks, arrival, known_delay);
            last_learn_t_ = arrival;
            startWindow(arrival);
        }
        const double d = sampleValue(ticks, arrival, known_delay);
        const double pred = floor_ + p_.leak_per_s * std::max(0.0, arrival - last_learn_t_);
        residual_ = d - pred;
        if (!learn) return;

        floor_ = std::min(d, pred);
        last_learn_t_ = arrival;

        if (residual_ <= p_.reanchor_threshold_s) {
            startWindow(arrival);
        } else {
            win_min_ = std::min(win_min_, residual_);
            ++win_count_;
            if (win_count_ >= p_.reanchor_min_samples &&
                arrival - win_start_ >= p_.reanchor_window_s) {
                floor_ += win_min_;
                ++reanchors_;
                startWindow(arrival);
            }
        }
    }

    bool ready() const { return tick_s_ > 0.0; }
    double tickSeconds() const { return tick_s_; }
    // Host steady time of a device timestamp, shifted by the floor's fixed transport latency:
    // map(t) + known_delay is the earliest time a frame stamped t could have reached us.
    double map(std::uint64_t ticks) const { return static_cast<double>(ticks) * tick_s_ + floor_; }
    double floor() const { return floor_; }
    // How far the last sample sat above the floor (host-side jitter / queueing), seconds.
    double residual() const { return residual_; }
    unsigned reanchors() const { return reanchors_; }
    // Last rejected tick rate (ticks per host second), 0 if none; for diagnostics.
    double rejectedTickRate() const { return rate_failed_ticks_per_s_; }

private:
    double sampleValue(std::uint64_t ticks, double arrival, double known_delay) const {
        return arrival - known_delay - static_cast<double>(ticks) * tick_s_;
    }

    void measureRate(std::uint64_t ticks, double arrival) {
        if (rate_n_ == 0 || ticks <= rate_ticks0_ || arrival <= rate_t0_) {
            rate_ticks0_ = ticks;
            rate_t0_ = arrival;
            rate_n_ = 1;
            return;
        }
        ++rate_n_;
        const double span = arrival - rate_t0_;
        if (rate_n_ < p_.rate_min_samples || span < p_.rate_min_span_s) return;
        const double ticks_per_s = static_cast<double>(ticks - rate_ticks0_) / span;
        const double decade = std::pow(10.0, std::round(std::log10(ticks_per_s)));
        if (decade >= 1e6 && decade <= 1e9 &&
            std::abs(ticks_per_s / decade - 1.0) <= p_.rate_tolerance) {
            tick_s_ = 1.0 / decade;
        } else {
            rate_failed_ticks_per_s_ = ticks_per_s;
            rate_n_ = 0;  // try again over a fresh span
        }
    }

    void startWindow(double t) {
        win_start_ = t;
        win_min_ = std::numeric_limits<double>::infinity();
        win_count_ = 0;
    }

    Params p_{};
    double tick_s_ = 0.0;
    double floor_ = 0.0;
    double last_learn_t_ = 0.0;
    double residual_ = 0.0;
    unsigned reanchors_ = 0;
    // tick-rate measurement
    std::uint64_t rate_ticks0_ = 0;
    double rate_t0_ = 0.0;
    int rate_n_ = 0;
    double rate_failed_ticks_per_s_ = 0.0;
    // re-anchor window
    double win_start_ = 0.0;
    double win_min_ = std::numeric_limits<double>::infinity();
    int win_count_ = 0;
};

}  // namespace autoaim
