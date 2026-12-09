// Offline tests for autoaim::DeviceClockSync (include/autoaim/device_clock.hpp), the mapping from
// camera device timestamps to steady_clock used by MvsCamera. A simulated camera latches its
// timestamp at exposure start, its clock drifts against the host, and frames arrive after a
// fixed transfer delay plus host scheduling jitter. Needs neither the camera nor the MVS SDK.
//
// Run: ctest -R device_clock, or ./build/device_clock_tests
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

#include "autoaim/device_clock.hpp"

namespace {

int g_fails = 0;

#define CHECK(cond, ...)                                          \
    do {                                                          \
        if (!(cond)) {                                            \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);      \
            std::printf(__VA_ARGS__);                             \
            std::printf("\n");                                    \
            ++g_fails;                                            \
        }                                                         \
    } while (0)

// Parameters match what was measured on the MV-CS016-10UC: 10 ns ticks, +50..70 ppm drift,
// ~5.4 ms readout + USB transfer per full frame, 47.5 Hz.
struct SimCamera {
    double tick_s = 1e-8;
    double ppm = 55.0;          // device clock rate error against steady_clock
    double offset = -1234.5;    // device epoch in host seconds
    double transfer = 5.4e-3;   // exposure end -> frame complete on the host
    double period = 1.0 / 47.5;
    std::mt19937 rng{1};

    // Host-side delay: exponential, mean `mean_s` (an idle loop is ~30 us, a loaded host ~3 ms).
    double jitter(double mean_s) {
        std::exponential_distribution<double> e(1.0 / mean_s);
        return e(rng);
    }
};

constexpr int kFps = 47;

// Exposure-start error stays small across clock drift and host jitter.
void testDriftAndJitter() {
    for (double ppm : {-150.0, 0.0, 55.0, 150.0}) {
        for (double jitter_mean : {30e-6, 3e-3}) {
            SimCamera cam;
            cam.ppm = ppm;
            autoaim::DeviceClockSync sync;
            const double exposure = 2.5e-3;
            double max_err = 0.0;
            int n = 0;
            for (int i = 0; i < kFps * 120; ++i) {
                const double t_start = 100.0 + i * cam.period;  // true exposure start (host clock)
                const double dev_s = (t_start - cam.offset) / (1.0 + ppm * 1e-6);
                const auto ticks = static_cast<std::uint64_t>(dev_s / cam.tick_s);
                const double arrival = t_start + exposure + cam.transfer + cam.jitter(jitter_mean);
                sync.addSample(ticks, arrival, exposure);
                if (!sync.ready()) continue;
                const double est_start = sync.map(ticks) - cam.transfer;
                if (i > kFps * 5) {  // after a 5 s warm-up
                    max_err = std::max(max_err, std::abs(est_start - t_start));
                    ++n;
                }
            }
            CHECK(std::abs(sync.tickSeconds() - 1e-8) < 1e-15, "tick %g", sync.tickSeconds());
            const double bound = jitter_mean < 1e-4 ? 0.2e-3 : 1.5e-3;
            std::printf("  drift %+6.0f ppm, jitter %5.0f us: max |exposure-start error| over %d frames = %.3f ms, "
                        "reanchors %u\n",
                        ppm, jitter_mean * 1e6, n, max_err * 1e3, sync.reanchors());
            CHECK(max_err < bound, "ppm=%g jitter=%g max_err=%g s", ppm, jitter_mean, max_err);
        }
    }
}

// A +20 ms forward clock step must be re-anchored within a few seconds.
void testForwardStepReanchors() {
    SimCamera cam;
    autoaim::DeviceClockSync sync;
    const double exposure = 2.5e-3;
    double step = 0.0;
    int reanchor_frame = -1;
    for (int i = 0; i < kFps * 30; ++i) {
        if (i == kFps * 10) step = 20e-3;
        const double t_start = 100.0 + i * cam.period;
        const auto ticks = static_cast<std::uint64_t>((t_start - cam.offset) / cam.tick_s);
        const double arrival = t_start + exposure + cam.transfer + cam.jitter(30e-6) + step;
        const unsigned before = sync.reanchors();
        sync.addSample(ticks, arrival, exposure);
        if (sync.reanchors() != before && reanchor_frame < 0) reanchor_frame = i;
    }
    std::printf("  +20 ms clock step: re-anchored %.2f s after the step\n",
                (reanchor_frame - kFps * 10) / static_cast<double>(kFps));
    CHECK(reanchor_frame > kFps * 10 && reanchor_frame < kFps * 14, "reanchor frame %d", reanchor_frame);
}

// Frames marked learn=false (just after an exposure change) are mapped but never move the floor.
void testNoLearnKeepsFloor() {
    autoaim::DeviceClockSync sync;
    for (int i = 0; i < 100; ++i) sync.addSample(2000000ull * i, 50.0 + i * 0.02, 0.0);
    const double floor = sync.floor();
    sync.addSample(2000000ull * 100, 50.0 + 100 * 0.02 - 0.01, 0.0, /*learn=*/false);
    CHECK(sync.floor() == floor, "floor moved on a learn=false sample");
    CHECK(sync.residual() < -0.009, "residual %g", sync.residual());
}

// A tick rate that is not a power of ten (e.g. 125 MHz) is reported and never used.
void testRejectsOddTickRate() {
    autoaim::DeviceClockSync sync;
    for (int i = 0; i < 200; ++i)
        sync.addSample(static_cast<std::uint64_t>(i * 0.02 * 1.25e8), 10.0 + i * 0.02, 0.0);
    CHECK(!sync.ready(), "ready with a 125 MHz clock");
    CHECK(std::abs(sync.rejectedTickRate() - 1.25e8) < 1e5, "rate %g", sync.rejectedTickRate());
}

// All-zero timestamps (camera without a timestamp counter) never become ready.
void testZeroTimestampsNeverReady() {
    autoaim::DeviceClockSync sync;
    for (int i = 0; i < 200; ++i) sync.addSample(0, 10.0 + i * 0.02, 0.0);
    CHECK(!sync.ready(), "ready with zero timestamps");
}

}  // namespace

int main() {
    testDriftAndJitter();
    testForwardStepReanchors();
    testNoLearnKeepsFloor();
    testRejectsOddTickRate();
    testZeroTimestampsNeverReady();
    std::printf(g_fails ? "FAILED (%d checks)\n" : "ALL OK\n", g_fails);
    return g_fails != 0;
}
