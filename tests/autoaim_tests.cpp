// Self-contained unit tests (no framework): `ctest` or ./build/autoaim_tests.
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "autoaim/area_resize.hpp"
#include "autoaim/config.hpp"
#include "autoaim/detector.hpp"
#include "autoaim/pipeline.hpp"
#include "autoaim/pose.hpp"
#include "autoaim/realtime.hpp"
#include "autoaim/recording.hpp"
#include "autoaim/tracker.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <sstream>
#include <thread>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "    " << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond \
                      << "\n";                                                              \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

const std::string kRoot = AUTOAIM_ROOT;

autoaim::Config loadConfig() {
    autoaim::Config cfg = autoaim::Config::load(kRoot + "/config/blue_plate4.yaml");
    cfg.detector.model_path = kRoot + "/model/mlp.onnx";
    cfg.detector.label_path = kRoot + "/model/label.txt";
    return cfg;
}

cv::Mat samplePlate() { return cv::imread(kRoot + "/data/images/plate4_blue_on.jpg"); }

// Same synthetic scene construction as `plate_test --benchmark`.
struct Scenes {
    cv::Mat base_plate;
    cv::Mat clean;

    Scenes() {
        cv::resize(samplePlate(), base_plate, cv::Size(240, 206), 0, 0, cv::INTER_AREA);
        clean = cv::Mat(720, 960, CV_8UC3, cv::Scalar(15, 15, 20));
        base_plate.copyTo(clean(cv::Rect(360, 257, base_plate.cols, base_plate.rows)));
    }
    cv::Mat warped(const std::array<cv::Point2f, 4>& dst) const {
        cv::Mat out(720, 960, CV_8UC3, cv::Scalar(15, 15, 20));
        const cv::Point2f src[4] = {{0.f, 0.f},
                                    {static_cast<float>(base_plate.cols), 0.f},
                                    {static_cast<float>(base_plate.cols),
                                     static_cast<float>(base_plate.rows)},
                                    {0.f, static_cast<float>(base_plate.rows)}};
        cv::warpPerspective(base_plate, out, cv::getPerspectiveTransform(src, dst.data()),
                            out.size(), cv::INTER_LINEAR, cv::BORDER_TRANSPARENT);
        return out;
    }
    cv::Mat leftBarHidden() const {
        cv::Mat m = clean.clone();
        m(cv::Rect(360, 257, 42, base_plate.rows)) = cv::Scalar(15, 15, 20);
        return m;
    }
    cv::Mat bothBarsHidden() const {
        cv::Mat m = leftBarHidden();
        m(cv::Rect(360 + base_plate.cols - 42, 257, 42, base_plate.rows)) = cv::Scalar(15, 15, 20);
        return m;
    }
    cv::Mat occluded() const {
        cv::Mat m = clean.clone();
        m(cv::Rect(340, 230, 120, 260)) = cv::Scalar(15, 15, 20);
        return m;
    }
    cv::Mat whiteWall() const {
        cv::Mat m = clean.clone();
        m(cv::Rect(250, 200, 325, 320)) = cv::Scalar(200, 200, 200);
        return m;
    }
};

bool sameDetections(const std::vector<autoaim::ArmorDetection>& a,
                    const std::vector<autoaim::ArmorDetection>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].number != b[i].number || a[i].confidence != b[i].confidence ||
            a[i].single_light != b[i].single_light || a[i].digit_only != b[i].digit_only ||
            a[i].type != b[i].type)
            return false;
        for (int k = 0; k < 4; ++k)
            if (a[i].corners[k] != b[i].corners[k]) return false;
    }
    return true;
}

// ------------------------------------------------------------------ tests

void testPositiveImage() {
    autoaim::Config cfg = loadConfig();
    autoaim::Pipeline pipe(cfg);
    autoaim::FrameObservations obs;
    pipe.process(samplePlate(), 0, 0.0, obs);
    CHECK(obs.armors.size() == 1);
    if (obs.armors.size() == 1) {
        CHECK(obs.armors[0].det.number == "4");
        CHECK(obs.armors[0].det.confidence > 0.999f);
        CHECK(obs.armors[0].distance > 0.28 && obs.armors[0].distance < 0.31);
    }
}

// A plate turned upside down pairs its bars like an upright one; only the half-turned warp
// reads its digit. Same distance as upright (the half turn maps the plate model onto itself).
void testUpsideDownPlate() {
    cv::Mat flipped;
    cv::rotate(samplePlate(), flipped, cv::ROTATE_180);
    autoaim::Config cfg = loadConfig();
    CHECK(cfg.detector.upside_down_enable);
    {
        autoaim::Pipeline pipe(cfg);
        autoaim::FrameObservations obs;
        pipe.process(flipped, 0, 0.0, obs);
        CHECK(obs.armors.size() == 1);
        if (obs.armors.size() == 1) {
            CHECK(obs.armors[0].det.number == "4");
            CHECK(!obs.armors[0].det.single_light && !obs.armors[0].det.digit_only);
            CHECK(obs.armors[0].det.confidence >= cfg.detector.upside_down_min_conf);
            CHECK(obs.armors[0].distance > 0.28 && obs.armors[0].distance < 0.31);
        }
    }
    cfg.detector.upside_down_enable = false;
    autoaim::Detector det(cfg.detector);
    autoaim::DetectorDebug dbg;
    const auto armors = det.detect(flipped, &dbg);
    CHECK(dbg.pairs_before_classify == 1);
    for (const auto& a : armors) CHECK(a.single_light || a.digit_only);
}

void testNegativeImage() {
    autoaim::Config cfg = loadConfig();
    autoaim::Detector det(cfg.detector);
    const cv::Mat off = cv::imread(kRoot + "/data/images/plate4_off.jpg");
    CHECK(!off.empty());
    CHECK(det.detect(off).empty());
    CHECK(det.detect(cv::Mat()).empty());                          // dropped frame
    CHECK(det.detect(cv::Mat(4, 4, CV_32FC3, cv::Scalar(0))).empty());  // unsupported type
}

// The speculative parallel fallback search must return exactly what the sequential search
// returns, on scenes that exercise every fallback tier.
void testParallelFallbackMatchesSequential() {
    const Scenes sc;
    autoaim::Config cfg = loadConfig();
    autoaim::DetectorConfig seq_cfg = cfg.detector, par_cfg = cfg.detector;
    seq_cfg.fallback_threads = 1;
    par_cfg.fallback_threads = 0;
    autoaim::Detector seq(seq_cfg), par(par_cfg);
    for (int i = 0; i < 3; ++i) {  // build the tracked digit template
        CHECK(sameDetections(seq.detect(sc.clean), par.detect(sc.clean)));
    }

    struct Case {
        const char* name;
        cv::Mat img;
        cv::Rect roi;
        double prior;
        bool tracking;
        int expect;  // expected armor count, -1 = don't care
        bool expect_fallback;
    };
    const Case cases[] = {
        {"1L tracked", sc.leftBarHidden(), {}, -0.9, true, 1, true},
        {"1L + 40% occluded", sc.occluded(), {}, -0.9, true, 1, true},
        {"white wall negative", sc.whiteWall(), {}, -0.9, true, 0, false},
        {"0L digit-only", sc.bothBarsHidden(), cv::Rect(300, 200, 360, 320), 0.0, true, 1, true},
        {"75 deg pitch 2L+D", sc.warped({{{360.f, 332.f}, {600.f, 344.f}, {615.f, 400.f},
                                          {345.f, 388.f}}}),
         {}, 0.0, false, -1, false},
        {"1L cold + yaw shear", sc.warped({{{455.f, 390.f}, {525.f, 430.f}, {525.f, 595.f},
                                            {455.f, 605.f}}}),
         {}, 0.0, false, -1, false},
    };
    for (const auto& c : cases) {
        const auto a = seq.detect(c.img, c.roi, nullptr, c.prior, c.tracking, "4");
        const auto b = par.detect(c.img, c.roi, nullptr, c.prior, c.tracking, "4");
        if (!sameDetections(a, b)) std::cerr << "    mismatch in case: " << c.name << "\n";
        CHECK(sameDetections(a, b));
        if (c.expect >= 0) {
            if (static_cast<int>(a.size()) != c.expect)
                std::cerr << "    unexpected count in case " << c.name << ": " << a.size() << "\n";
            CHECK(static_cast<int>(a.size()) == c.expect);
        }
        if (c.expect_fallback && !a.empty()) CHECK(a[0].single_light || a[0].digit_only);
    }
}

// classifyOne() runs concurrently during the parallel fallback search.
void testClassifierThreadSafety() {
    autoaim::Config cfg = loadConfig();
    autoaim::Detector det(cfg.detector);
    const cv::Mat img = samplePlate();
    auto dets = det.detect(img);
    CHECK(dets.size() == 1);
    if (dets.empty()) return;
    autoaim::NumberClassifier clf(cfg.detector.model_path, cfg.detector.label_path, 0.5,
                                  {"negative"});
    autoaim::ArmorDetection ref = dets[0];
    CHECK(clf.classifyOne(img, ref));
    std::atomic<int> mismatches{0};
    cv::parallel_for_(cv::Range(0, 256), [&](const cv::Range& r) {
        for (int i = r.start; i < r.end; ++i) {
            autoaim::ArmorDetection a = dets[0];
            a.type = (i % 2) ? autoaim::ArmorType::LARGE : autoaim::ArmorType::SMALL;
            if (!clf.classifyOne(img, a)) ++mismatches;
            if (a.type == autoaim::ArmorType::SMALL &&
                (a.number != ref.number || a.confidence != ref.confidence ||
                 cv::countNonZero(a.number_img != ref.number_img) != 0))
                ++mismatches;
        }
    });
    CHECK(mismatches.load() == 0);
    CHECK(clf.callCount() == 1 + 256);
}

// The native ONNX loader must refuse what it cannot run instead of silently skipping it, and must
// survive truncated or hostile length fields.
void testOnnxLoaderRejectsBadModels() {
    const std::string model = kRoot + "/model/mlp.onnx";
    std::ifstream in(model, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(bytes.size() > 1000);
    autoaim::TinyOnnxMlp mlp;
    CHECK(mlp.load(model) && mlp.ok());

    const auto tmp = std::filesystem::temp_directory_path() / "autoaim_test_model.onnx";
    const auto loadBytes = [&](const std::string& b) {
        {
            std::ofstream out(tmp, std::ios::binary);
            out.write(b.data(), static_cast<std::streamsize>(b.size()));
        }
        autoaim::TinyOnnxMlp m;
        const bool ok = m.load(tmp.string());
        std::filesystem::remove(tmp);
        return ok && m.ok();
    };
    // Same graph with an activation the engine does not implement (Relu -> Selu).
    std::string selu = bytes;
    std::size_t replaced = 0;
    for (std::size_t p = selu.find("Relu"); p != std::string::npos; p = selu.find("Relu", p + 4), ++replaced)
        selu[p] = 'S';
    CHECK(replaced >= 1);
    CHECK(!loadBytes(selu));
    CHECK(!loadBytes(bytes.substr(0, bytes.size() / 2)));  // truncated file
    // Graph field (7, length-delimited) whose length varint is 2^64 - 1: must not wrap around.
    CHECK(!loadBytes(std::string("\x3a\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01", 11)));
}

// A plate moving at 1 m/s disappears for 0.3 s. While coasting, the lead prediction must stay
// near where the plate vanished instead of running on at the last velocity (with coast_tau = 0
// it runs ~0.45 m away).
double coastingDrift(double coast_tau) {
    autoaim::Config cfg = loadConfig();
    cfg.tracker.coast_tau = coast_tau;
    const autoaim::CameraModel cam(cfg.camera);
    autoaim::RobotTracker trk(cfg.tracker, cam);
    const double dt = 1.0 / 47.5;
    double y_last = 0.0, t = 0.0;
    int frame = 0;
    for (; frame < 60; ++frame) {
        t = frame * dt;
        autoaim::ArmorObservation o;
        o.det.number = "4";
        o.det.left.length = o.det.right.length = 40.f;
        y_last = -0.5 + 1.0 * t;
        o.position = cv::Vec3d(2.0, y_last, 0.0);
        o.distance = cv::norm(o.position);
        o.yaw = std::atan2(o.position[1], o.position[0]);
        trk.update({frame, t, {o}});
    }
    for (int k = 0; k < 15; ++k, ++frame) trk.update({frame, frame * dt, {}});
    if (!trk.active()) return -1.0;
    const auto xp = trk.predict(trk.stamp() + 0.15);
    return trk.armorPosition(xp, 0)[1] - y_last;
}

void testTrackerCoastingIsBounded() {
    const double free_run = coastingDrift(0.0);
    const double coasted = coastingDrift(0.1);
    std::cout << "  lead point drift after 0.3 s without measurements: coast_tau 0 -> " << free_run
              << " m, coast_tau 0.1 -> " << coasted << " m\n";
    CHECK(free_run > 0.35);
    CHECK(coasted > 0.0 && coasted < 0.2);
}

// A still plate seen through one bar. The inferred half flips between two width hypotheses
// every frame (as the 1L search does when the digit reads equally well at both). The plate model
// has a fixed physical width, so a different image width becomes a different yaw: the seen bar
// stays put while the reported centre swings around it (measured on 125250 frames 404-410:
// centre y flips by 7 mm, the seen bar by < 1.5 mm). Measuring the seen bar keeps the lead
// point still.
double singleBarLeadJitter(bool single_bar_measurement) {
    autoaim::Config cfg = loadConfig();
    cfg.tracker.single_bar_measurement = single_bar_measurement;
    const autoaim::CameraModel cam(cfg.camera);
    autoaim::RobotTracker trk(cfg.tracker, cam);
    const double dt = 1.0 / 47.5, hw = 0.5 * autoaim::kSmallArmor.light_width;
    const cv::Vec3d bar(0.75, 0.02, -0.04);  // the left bar, which is the one seen
    std::vector<double> lead_y;
    for (int f = 0; f < 120; ++f) {
        const double yaw = 0.75 + ((f % 2) ? 0.08 : -0.08);
        autoaim::ArmorObservation o;
        o.det.number = "4";
        o.det.single_light = true;
        o.det.real_bar = +1;
        o.det.left.length = 40.f;
        o.det.right.length = 36.f;
        o.position = bar - hw * cv::Vec3d(-std::sin(yaw), std::cos(yaw), 0.0);
        o.distance = cv::norm(o.position);
        o.yaw = yaw;
        trk.update({f, f * dt, {o}});
        if (f >= 60 && trk.active()) {
            const auto xp = trk.predict(trk.stamp() + 0.15);
            lead_y.push_back(trk.armorPosition(xp, 0)[1]);
        }
    }
    if (lead_y.size() < 30) return 1e9;
    double m = 0.0, v = 0.0;
    for (double y : lead_y) m += y;
    m /= lead_y.size();
    for (double y : lead_y) v += (y - m) * (y - m);
    return std::sqrt(v / lead_y.size());
}

void testSingleBarMeasurementIsStable() {
    const double centre = singleBarLeadJitter(false);
    const double bar = singleBarLeadJitter(true);
    std::cout << "  lead point jitter on a still 1L plate: centre measurement " << 1e3 * centre
              << " mm, bar measurement " << 1e3 * bar << " mm\n";
    CHECK(bar < 0.5 * centre);
}

// A plate swept back and forth (+-0.25 m, 0.8 s period, 1.5 m away), the motion of the hand-held
// recordings and of a dodging robot. RMS error (m) of the 150 ms lead point over the last 2 s.
double reciprocatingLeadError(bool reciprocation) {
    autoaim::Config cfg = loadConfig();
    cfg.tracker.reciprocation_enable = reciprocation;
    const autoaim::CameraModel cam(cfg.camera);
    autoaim::RobotTracker trk(cfg.tracker, cam);
    const double dt = 1.0 / 47.5, w = 2.0 * autoaim::kPi / 0.8, lead = 0.15;
    double e2 = 0.0;
    int n = 0;
    for (int f = 0; f < 190; ++f) {
        const double t = f * dt;
        autoaim::ArmorObservation o;
        o.det.number = "4";
        o.det.left.length = o.det.right.length = 30.f;
        o.position = cv::Vec3d(1.5, 0.25 * std::sin(w * t), 0.0);
        o.distance = cv::norm(o.position);
        o.yaw = 0.0;
        trk.update({f, t, {o}});
        if (t >= 2.0 && trk.active()) {
            const auto xp = trk.predict(t + lead);
            const double err = trk.armorPosition(xp, 0)[1] - 0.25 * std::sin(w * (t + lead));
            e2 += err * err;
            ++n;
        }
    }
    return n ? std::sqrt(e2 / n) : 1e9;
}

void testReciprocationPrediction() {
    const double straight = reciprocatingLeadError(false);
    const double harmonic = reciprocatingLeadError(true);
    std::cout << "  150 ms lead error on a +-0.25 m / 0.8 s sweep: straight-line " << 100 * straight
              << " cm, reciprocation " << 100 * harmonic << " cm\n";
    CHECK(harmonic < 0.5 * straight);
}

// Label vote. One still blue plate 1.5 m ahead; `reads` says what the classifier read on each
// frame ("" = nothing detected), with the confidence it gives misreads in the recordings.
struct LabelRun {
    std::vector<std::string> labels;  // tracker label after each frame ("" when not active)
    std::vector<int> matched;         // matched_count after each frame
};

LabelRun runLabels(autoaim::RobotTracker& trk, const std::vector<std::string>& reads, int& f,
                   const std::vector<cv::Vec3d>& extra = {}, const std::string& extra_number = "3") {
    const double dt = 1.0 / 47.5;
    LabelRun out;
    for (const auto& r : reads) {
        std::vector<autoaim::ArmorObservation> obs;
        if (!r.empty()) {
            autoaim::ArmorObservation o;
            o.det.number = r;
            o.det.confidence = r == "4" ? 1.0f : 0.93f;
            o.det.left.length = o.det.right.length = 30.f;
            o.position = cv::Vec3d(1.5, 0.0, 0.0);
            o.distance = 1.5;
            obs.push_back(o);
        }
        for (const auto& p : extra) {
            autoaim::ArmorObservation o;
            o.det.number = extra_number;
            o.det.confidence = 1.0f;
            o.det.left.length = o.det.right.length = 30.f;
            o.position = p;
            o.distance = cv::norm(p);
            obs.push_back(o);
        }
        trk.update({f, f * dt, obs});
        ++f;
        out.labels.push_back(trk.active() ? trk.label() : "");
        out.matched.push_back(trk.matched_count);
    }
    return out;
}

std::vector<std::string> repeat(const std::string& s, int n) { return std::vector<std::string>(n, s); }
std::vector<std::string> operator+(std::vector<std::string> a, const std::vector<std::string>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

void testLabelVote() {
    autoaim::Config cfg = loadConfig();
    cfg.tracker.label_vote = true;
    const autoaim::CameraModel cam(cfg.camera);

    // Every third frame misread inside an established track: the number stays, and the misread
    // plate still updates the track (without the vote each of those frames is a dropout).
    {
        autoaim::RobotTracker trk(cfg.tracker, cam);
        int f = 0;
        runLabels(trk, repeat("4", 60), f);
        std::vector<std::string> mixed;
        for (int i = 0; i < 45; ++i) mixed.push_back(i % 3 == 2 ? "3" : "4");
        const LabelRun r = runLabels(trk, mixed, f);
        int wrong = 0, dropped = 0;
        for (size_t i = 0; i < mixed.size(); ++i) {
            wrong += r.labels[i] != "4";
            dropped += r.matched[i] == 0;
        }
        std::cout << "  sporadic misreads: wrong label " << wrong << ", dropped frames " << dropped << "\n";
        CHECK(wrong == 0);
        CHECK(dropped == 0);

        autoaim::Config off = cfg;
        off.tracker.label_vote = false;
        autoaim::RobotTracker trk_off(off.tracker, cam);
        int g = 0;
        runLabels(trk_off, repeat("4", 60), g);
        const LabelRun r_off = runLabels(trk_off, mixed, g);
        int dropped_off = 0;
        for (int m : r_off.matched) dropped_off += m == 0;
        CHECK(dropped_off == 15);
    }

    // Lost for 0.5 s, then re-acquired at the same spot through a run of misreads: the new
    // track inherits the lost one's votes and keeps its number from the first frame.
    for (const bool memory : {true, false}) {
        autoaim::Config c = cfg;
        if (!memory) c.tracker.label_memory_time = 0.0;
        autoaim::RobotTracker trk(c.tracker, cam);
        int f = 0;
        runLabels(trk, repeat("4", 60), f);
        const LabelRun gap = runLabels(trk, repeat("", 24), f);
        CHECK(gap.labels.back().empty());  // the track was lost
        const LabelRun r = runLabels(trk, repeat("2", 15), f);
        int four = 0;
        for (size_t i = 2; i < r.labels.size(); ++i) four += r.labels[i] == "4";
        std::cout << "  re-acquired through 15 misreads (" << (memory ? "with" : "without")
                  << " memory): frames labelled 4: " << four << " of 13\n";
        CHECK(memory ? four == 13 : four == 0);
    }

    // Same, but a stray one-frame detection 0.8 m away starts (and loses) a track in the gap: it
    // must not erase the memory of the target.
    {
        autoaim::RobotTracker trk(cfg.tracker, cam);
        int f = 0;
        runLabels(trk, repeat("4", 60), f);
        runLabels(trk, repeat("", 22), f);
        runLabels(trk, {""}, f, {cv::Vec3d(1.5, 0.8, 0.0)}, "2");
        runLabels(trk, repeat("", 3), f);
        const LabelRun r = runLabels(trk, repeat("2", 15), f);
        int four = 0;
        for (size_t i = 2; i < r.labels.size(); ++i) four += r.labels[i] == "4";
        CHECK(four == 13);
    }

    // A fresh track started on a misread (nothing to inherit) is corrected after a few clean reads.
    {
        autoaim::RobotTracker trk(cfg.tracker, cam);
        int f = 0;
        const LabelRun r = runLabels(trk, repeat("3", 3) + repeat("4", 30), f);
        int first_four = -1;
        for (size_t i = 0; i < r.labels.size(); ++i)
            if (r.labels[i] == "4" && first_four < 0) first_four = static_cast<int>(i);
        CHECK(first_four >= 3 && first_four <= 6);
        CHECK(r.labels.back() == "4");
        for (size_t i = first_four; i < r.labels.size(); ++i) CHECK(r.labels[i] == "4");
    }

    // A same-colour robot reading another number 0.6 m away is a different robot: it neither
    // updates the track nor votes.
    {
        autoaim::RobotTracker trk(cfg.tracker, cam);
        int f = 0;
        const LabelRun r = runLabels(trk, repeat("4", 90), f, {cv::Vec3d(1.5, 0.6, 0.0)});
        CHECK(r.labels.back() == "4");
        CHECK(r.matched.back() == 1);
        CHECK(std::abs(trk.x()[autoaim::RobotTracker::YC]) < 0.35);  // centre stays behind the plate
        CHECK(std::abs(trk.armorPosition(trk.x(), 0)[1]) < 0.02);
    }

    // A real change of number at the same spot (sure reads of another robot) is followed within
    // the vote cap: the cap bounds how long an established number can resist.
    {
        autoaim::RobotTracker trk(cfg.tracker, cam);
        int f = 0;
        runLabels(trk, repeat("4", 200), f);
        const double dt = 1.0 / 47.5;
        int switched_at = -1;
        for (int i = 0; i < 80 && switched_at < 0; ++i) {
            autoaim::ArmorObservation o;
            o.det.number = "3";
            o.det.confidence = 1.0f;
            o.det.left.length = o.det.right.length = 30.f;
            o.position = cv::Vec3d(1.5, 0.0, 0.0);
            o.distance = 1.5;
            trk.update({f, f * dt, {o}});
            ++f;
            if (trk.label() == "3") switched_at = i;
        }
        std::cout << "  sure reads of another number: label follows after " << (switched_at + 1) * dt
                  << " s\n";
        CHECK(switched_at > 10 && (switched_at + 1) * dt < 1.0);
    }
}

// Raw recording: what the recorder writes is what cv::VideoCapture reads back, frame for frame,
// and the stamps file keeps the real capture times (a frame the camera lost leaves a gap).
void testRecordingRoundTrip() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "autoaim_rec_test";
    fs::remove_all(dir);
    const std::string path = (dir / "rec_test.avi").string();
    const double fps = 165.0;
    std::vector<cv::Mat> sent;
    std::vector<double> sent_stamps;
    {
        autoaim::AsyncRecorder rec;
        CHECK(rec.start(path, cv::Size(320, 240), fps));
        for (int i = 0; i < 60; ++i) {
            if (i == 30) continue;  // the camera lost this one
            cv::Mat f(240, 320, CV_8UC3);
            for (int y = 0; y < f.rows; ++y)
                for (int x = 0; x < f.cols; ++x)
                    f.at<cv::Vec3b>(y, x) = cv::Vec3b(static_cast<uchar>((x + 4 * i) & 255),
                                                      static_cast<uchar>((y * 2) & 255), static_cast<uchar>(8 * i));
            cv::putText(f, std::to_string(i), {100, 140}, cv::FONT_HERSHEY_SIMPLEX, 2.0, {255, 255, 255}, 3);
            const double stamp = 1234.5 + i / fps;
            rec.push(f, stamp);
            sent.push_back(f);
            sent_stamps.push_back(stamp);
        }
        const autoaim::RecordingStats st = rec.stop();
        CHECK(st.written == 59);
        CHECK(st.dropped == 0);
        CHECK(st.gaps == 1);
        CHECK(std::abs(st.longest_gap_ms - 2000.0 / fps) < 0.01);
    }
    cv::VideoCapture cap(path);
    CHECK(cap.isOpened());
    CHECK(std::abs(cap.get(cv::CAP_PROP_FPS) - fps) < 0.01);
    CHECK(static_cast<int>(cap.get(cv::CAP_PROP_FRAME_COUNT)) == 59);
    cv::Mat f;
    std::size_t n = 0;
    double worst = 0.0;
    while (cap.read(f) && n < sent.size()) {
        CHECK(f.size() == sent[n].size() && f.type() == CV_8UC3);
        cv::Mat diff;
        cv::absdiff(f, sent[n], diff);
        worst = std::max(worst, cv::mean(diff)[0] + cv::mean(diff)[1] + cv::mean(diff)[2]);
        ++n;
    }
    std::cout << "  recorded 59 frames at 165 Hz: read back " << n << ", worst mean |diff| " << worst / 3.0
              << " grey levels\n";
    CHECK(n == 59);
    CHECK(worst / 3.0 < 3.0);  // JPEG quality 90

    const std::vector<double> stamps = autoaim::loadFrameStamps(autoaim::stampsPathFor(path));
    CHECK(stamps.size() == 59);
    bool same = stamps.size() == sent_stamps.size();
    for (std::size_t i = 0; same && i < stamps.size(); ++i) same = std::abs(stamps[i] - sent_stamps[i]) < 1e-6;
    CHECK(same);
    CHECK(std::abs(autoaim::medianInterval(stamps) - 1.0 / fps) < 1e-6);

    // A missing stamps file is "no stamps"; a broken one is an error, never a silent guess.
    CHECK(autoaim::loadFrameStamps((dir / "absent.stamps.csv").string()).empty());
    for (const char* bad : {"frame,stamp\n0,1.0\n1,1.0\n", "frame,stamp\n0,1.0\n2,1.1\n", "frame,stamp\n0,x\n"}) {
        const fs::path bp = dir / "bad.stamps.csv";
        std::ofstream(bp) << bad;
        bool threw = false;
        try {
            autoaim::loadFrameStamps(bp.string());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    fs::remove_all(dir);
}

// A 165 Hz recording replayed as a 47.5 Hz camera: ~47.5 frames a second, every interval within
// half a source frame of 1/47.5 s, and no burst of frames after a gap in the source.
void testFrameRateEmulator() {
    const double src = 1.0 / 165.0, period = 1.0 / 47.5;
    autoaim::FrameRateEmulator emu(47.5, src);
    std::vector<double> kept;
    for (int i = 0; i < 660; ++i) {
        if (i >= 300 && i < 320) continue;  // 0.12 s the camera lost
        const double t = 10.0 + i * src;
        if (emu.keep(t)) kept.push_back(t);
    }
    int bad = 0;
    for (std::size_t i = 1; i < kept.size(); ++i) {
        const double d = kept[i] - kept[i - 1];
        const bool spans_gap = kept[i - 1] < 10.0 + 300 * src && kept[i] >= 10.0 + 320 * src;
        if (!spans_gap && std::abs(d - period) > src + 1e-9) ++bad;
        if (spans_gap && d < period - src) ++bad;
    }
    const double expected = (660 - 20) * src / period;
    std::cout << "  165 Hz -> 47.5 Hz: kept " << kept.size() << " of 640 frames (expected ~" << expected
              << "), intervals off the grid: " << bad << "\n";
    CHECK(bad == 0);
    CHECK(std::abs(static_cast<double>(kept.size()) - expected) <= 3.0);
}

// The digit search shrinks its crop with resizeAreaExact; it must write exactly what
// cv::resize(INTER_AREA) writes, on noise and on a real frame, for the crop sizes it sees.
void testAreaResizeMatchesOpenCV() {
    cv::Mat noise(1080, 1440, CV_8UC3);
    cv::randu(noise, 0, 256);
    cv::Mat photo;
    cv::resize(samplePlate(), photo, cv::Size(1440, 1080));
    cv::RNG rng(7);
    long long mismatches = 0, checked = 0;
    for (const cv::Mat* img : {&noise, &photo}) {
        for (int t = 0; t < 150; ++t) {
            const int w = rng.uniform(241, 800), h = rng.uniform(12, 600);
            const cv::Rect r(rng.uniform(0, img->cols - w), rng.uniform(0, img->rows - h), w, h);
            const double f = 240.0 / w;
            cv::Mat ref, got;
            cv::resize((*img)(r), ref, cv::Size(), f, f, cv::INTER_AREA);
            if (!autoaim::resizeAreaExact((*img)(r), got, f)) continue;
            ++checked;
            if (got.size() != ref.size()) {
                ++mismatches;
                continue;
            }
            mismatches += cv::countNonZero(cv::Mat(got != ref).reshape(1));
        }
    }
    CHECK(checked > 250);
    CHECK(mismatches == 0);
    // Row bands (as the digit search fills crops on several threads) give the same pixels.
    const cv::Rect r(300, 200, 483, 490);
    const double f = 240.0 / r.width;
    cv::Mat ref, banded(autoaim::resizeAreaSize(r.size(), f), CV_8UC3);
    cv::resize(photo(r), ref, cv::Size(), f, f, cv::INTER_AREA);
    for (int r0 = 0; r0 < banded.rows; r0 += 37) CHECK(autoaim::resizeAreaExactRows(photo(r), banded, f, r0, r0 + 37));
    CHECK(cv::countNonZero(cv::Mat(banded != ref).reshape(1)) == 0);
    cv::Mat out;
    CHECK(!autoaim::resizeAreaExact(noise(cv::Rect(0, 0, 480, 480)), out, 0.5));  // OpenCV fast path
    CHECK(!autoaim::resizeAreaExact(noise, out, 1.5));                            // not a shrink
}

void testPipelineTracksAndUsesRoi() {
    const Scenes sc;
    autoaim::Config cfg = loadConfig();
    autoaim::Pipeline pipe(cfg);
    autoaim::DetectorDebug dbg;
    autoaim::FrameObservations obs;
    bool used_roi = false;
    for (int i = 0; i < 12; ++i) {
        pipe.process(sc.clean, i, i / 47.5, obs, &dbg);
        CHECK(obs.armors.size() == 1);
        used_roi = used_roi || dbg.used_roi;
    }
    CHECK(pipe.tracker().state() == autoaim::TrackState::TRACKING);
    CHECK(used_roi);
    pipe.reset();
    CHECK(pipe.tracker().state() == autoaim::TrackState::LOST);
    CHECK(pipe.barBloomScale() == 1.0);
}

void testConfigUnknownKeysAndValidation() {
    std::vector<std::string> unknown;
    autoaim::Config::load(kRoot + "/config/blue_plate4.yaml", &unknown);
    for (const auto& k : unknown) std::cerr << "    unexpected unknown key: " << k << "\n";
    CHECK(unknown.empty());

    const auto path = std::filesystem::temp_directory_path() / "autoaim_test_config.yaml";
    const char* kCam = "camera:\n   fx: 1748.6\n   fy: 1748.6\n   cx: 705.5\n   cy: 553.5\n";
    // Missing intrinsics are an error, never a silent built-in guess.
    {
        std::ofstream f(path);
        f << "%YAML:1.0\n---\ncamera:\n   fx: 1748.6\n   fy: 1748.6\n   cx: 705.5\n";
    }
    bool threw = false;
    try {
        autoaim::Config::load(path.string(), &unknown);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    {
        std::ofstream f(path);
        f << "%YAML:1.0\n---\n" << kCam << "detector:\n   min_light_lenght: 9.\n   fallback_threads: 2\n"
             "tracker:\n   q_xyz: 0.3\nextras:\n   foo: 1\n";
    }
    autoaim::Config cfg = autoaim::Config::load(path.string(), &unknown);
    std::filesystem::remove(path);
    CHECK(cfg.detector.fallback_threads == 2);
    CHECK(cfg.tracker.q_xyz == 0.3);
    bool typo = false, section = false;
    for (const auto& k : unknown) {
        typo = typo || k == "detector.min_light_lenght";
        section = section || k == "extras";
    }
    CHECK(typo);
    CHECK(section);
    CHECK(unknown.size() == 2);

    autoaim::Config bad;
    bad.detector.fallback_threads = -1;
    CHECK(!bad.validate().empty());
    CHECK(autoaim::Config{}.validate().empty());
    autoaim::Config bad_vote;
    bad_vote.tracker.label_switch_margin = bad_vote.tracker.label_vote_cap;  // could never switch
    CHECK(!bad_vote.validate().empty());
    bad_vote = autoaim::Config{};
    bad_vote.tracker.label_vote_gate = 2.0 * bad_vote.tracker.max_match_distance;
    CHECK(!bad_vote.validate().empty());

    // runtime section: read, unknown-key free, validated
    {
        std::ofstream f(path);
        f << "%YAML:1.0\n---\n" << kCam << "runtime:\n   realtime: 1\n   rt_priority: 70\n   cpu_affinity: [2, 3]\n"
             "   lock_memory: 1\n";
    }
    autoaim::Config rcfg = autoaim::Config::load(path.string(), &unknown);
    std::filesystem::remove(path);
    CHECK(unknown.empty());
    CHECK(rcfg.runtime.realtime && rcfg.runtime.lock_memory && rcfg.runtime.rt_priority == 70);
    CHECK(rcfg.runtime.cpu_affinity == std::vector<int>({2, 3}));
    autoaim::Config bad_rt;
    bad_rt.runtime.rt_priority = 0;
    CHECK(!bad_rt.validate().empty());
}

// A plate rendered with known yaw and in-plane tilt (roll) is recovered by the solver. With the
// yaw/pitch-only model the tilt cannot be fitted: the reprojection error grows and leaks into yaw.
void testPoseRecoversRoll() {
    const autoaim::Config cfg = loadConfig();
    const autoaim::CameraModel cam(cfg.camera);
    const double deg = autoaim::kPi / 180.0;
    const cv::Vec3d center(1.0, 0.08, 0.03);
    const double los = std::atan2(center[1], center[0]);
    const double pitch = cfg.pose.armor_pitch_deg * deg;
    for (double roll_deg : {0.0, 8.0, -15.0}) {
        const double yaw = los + 20.0 * deg, roll = roll_deg * deg;
        autoaim::PoseConfig pc = cfg.pose;
        const autoaim::PoseSolver renderer(cam, pc);
        const auto pts = renderer.armorCornersFor(center, yaw, pitch, autoaim::ArmorType::SMALL, roll);
        autoaim::ArmorDetection det;
        det.type = autoaim::ArmorType::SMALL;
        det.number = "4";
        for (int i = 0; i < 4; ++i) det.corners[i] = cv::Point2f(cam.project(pts[i]));
        // corners: 0 left-bottom, 1 left-top, 2 right-top, 3 right-bottom
        const auto bar = [](autoaim::Light& l, const cv::Point2f& top, const cv::Point2f& bottom) {
            l.top = top;
            l.bottom = bottom;
            l.center = 0.5f * (top + bottom);
            l.length = static_cast<float>(cv::norm(top - bottom));
            l.width = 6.f;
        };
        bar(det.left, det.corners[1], det.corners[0]);
        bar(det.right, det.corners[2], det.corners[3]);
        det.center = 0.25f * (det.corners[0] + det.corners[1] + det.corners[2] + det.corners[3]);
        for (bool estimate : {true, false}) {
            pc.estimate_roll = estimate;
            const autoaim::PoseSolver solver(cam, pc);
            autoaim::ArmorObservation obs;
            CHECK(solver.solve(det, obs));
            const double yaw_err = std::abs(autoaim::wrapAngle(obs.yaw - yaw)) / deg;
            const double roll_err = std::abs(autoaim::wrapAngle(obs.roll - roll)) / deg;
            std::printf("  roll %+5.1f deg, estimate_roll=%d: yaw error %5.2f deg, roll error %5.2f deg, "
                        "reprojection %5.2f px\n",
                        roll_deg, estimate ? 1 : 0, yaw_err, estimate ? roll_err : roll_deg, obs.reproj_error);
            if (estimate) {
                CHECK(yaw_err < 1.0);
                CHECK(roll_err < 0.5);
                CHECK(obs.reproj_error < 0.5);
            } else if (roll_deg != 0.0) {
                CHECK(obs.reproj_error > 3.0);  // the yaw/pitch-only model cannot fit a tilted plate
            }
        }
    }
}

// Scheduling policy of one thread of this process (field 41 of /proc/self/task/TID/stat).
int threadPolicy(long tid) {
    std::ifstream f("/proc/self/task/" + std::to_string(tid) + "/stat");
    std::string s;
    std::getline(f, s);
    std::istringstream is(s.substr(s.rfind(')') + 2));
    std::string tok;
    for (int field = 3; is >> tok; ++field)  // the first token after "(comm) " is field 3
        if (field == 41) return std::stoi(tok);
    return -1;
}

void testRealtimeHelpers() {
    std::vector<int> cpus;
    CHECK(autoaim::parseCpuList("2,3", cpus) && cpus == std::vector<int>({2, 3}));
    CHECK(autoaim::parseCpuList(" 1-3 , 7", cpus) && cpus == std::vector<int>({1, 2, 3, 7}));
    CHECK(!autoaim::parseCpuList("", cpus));
    CHECK(!autoaim::parseCpuList("3-1", cpus));
    CHECK(!autoaim::parseCpuList("a,b", cpus));

    // Other threads get the policy (SCHED_BATCH needs no privilege; SCHED_FIFO uses the same path).
    {
        std::atomic<long> tid{0};
        std::atomic<bool> done{false};
        std::thread worker([&] {
            tid = syscall(SYS_gettid);
            while (!done) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
        while (!tid) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto st = autoaim::setOtherThreadsPolicy(SCHED_BATCH, 0);
        CHECK(st.ok);
        CHECK(threadPolicy(tid) == SCHED_BATCH);
        CHECK(threadPolicy(syscall(SYS_gettid)) != SCHED_BATCH);  // the caller is left alone
        autoaim::setOtherThreadsPolicy(SCHED_OTHER, 0);
        CHECK(threadPolicy(tid) == SCHED_OTHER);
        done = true;
        worker.join();
    }

    // Pin this thread to CPU 0, then restore its original mask.
    cpu_set_t original;
    CHECK(pthread_getaffinity_np(pthread_self(), sizeof(original), &original) == 0);
    const auto pinned = autoaim::pinToCpus({0});
    CHECK(pinned.ok);
    cpu_set_t now;
    pthread_getaffinity_np(pthread_self(), sizeof(now), &now);
    CHECK(CPU_COUNT(&now) == 1 && CPU_ISSET(0, &now));
    pthread_setaffinity_np(pthread_self(), sizeof(original), &original);

    // A CPU that does not exist is reported, never applied.
    const auto missing = autoaim::pinToCpus({100000});
    CHECK(!missing.ok && missing.message.find("does not exist") != std::string::npos);

    // SCHED_FIFO: either granted (then undone) or a clear "not permitted" message.
    const auto prio = autoaim::setRealtimePriority(10);
    if (prio.ok) {
        sched_param sp{};
        pthread_setschedparam(pthread_self(), SCHED_OTHER, &sp);
    } else {
        CHECK(prio.message.find("not permitted") != std::string::npos);
    }
}

}  // namespace

int main() {
    const std::pair<const char*, std::function<void()>> tests[] = {
        {"positive image", testPositiveImage},
        {"upside-down plate", testUpsideDownPlate},
        {"negative image / bad frames", testNegativeImage},
        {"parallel fallback == sequential", testParallelFallbackMatchesSequential},
        {"classifier thread safety", testClassifierThreadSafety},
        {"ONNX loader rejects unsupported / malformed models", testOnnxLoaderRejectsBadModels},
        {"exact INTER_AREA resize matches OpenCV", testAreaResizeMatchesOpenCV},
        {"pipeline tracks and uses ROI", testPipelineTracksAndUsesRoi},
        {"tracker coasting stays bounded", testTrackerCoastingIsBounded},
        {"single-bar measurement keeps a flipping 1L fit still", testSingleBarMeasurementIsStable},
        {"reciprocating motion is predicted through reversals", testReciprocationPrediction},
        {"tracker label vote (misreads, re-acquisition, other robots)", testLabelVote},
        {"raw recording round trip (Motion-JPEG AVI + capture stamps)", testRecordingRoundTrip},
        {"frame-rate emulation for replays", testFrameRateEmulator},
        {"config unknown keys / validation", testConfigUnknownKeysAndValidation},
        {"real-time helpers (affinity, SCHED_FIFO fallback)", testRealtimeHelpers},
        {"pose solver recovers yaw and roll", testPoseRecoversRoll},
    };
    int failed_tests = 0;
    for (const auto& [name, fn] : tests) {
        const int before = g_failures;
        fn();
        const bool ok = g_failures == before;
        failed_tests += ok ? 0 : 1;
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << name << "\n";
    }
    std::cout << (failed_tests ? "FAILED: " : "OK: ") << failed_tests << " of "
              << (sizeof(tests) / sizeof(tests[0])) << " tests failed\n";
    return failed_tests ? 1 : 0;
}
