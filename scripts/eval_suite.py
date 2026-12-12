#!/usr/bin/env python3
"""One-command accuracy / precision / latency evaluation over every recorded video.

  scripts/eval_suite.py [--bin build/plate_test] [--config config/blue_plate4.yaml]
                        [--out DIR] [--jobs N] [--serial] [--repeat N] [--reuse]
                        [--baseline BASE.json] [--json OUT.json]

Runs plate_test --dump on every rec_*.avi in $VIDEO_DIR (default data/videos), in parallel
(--jobs, default = CPU count) or one at a time (--serial: use this for latency numbers), then
prints one row per video and a frame-weighted aggregate:

  det%/trk%      detection / TRACKING rate (the lights-off video 042352 must stay at 0)
  pred cm        150 ms lead: RMSE of |prediction - later PnP observation| (same rule as plate_test)
  ang mrad       150 ms lead, angular error of the predicted direction seen from the camera:
                 RMSE / p50 / p90 (what aiming cares about; depth noise does not enter)
  2L noise       frame-to-frame noise (residual from a centred 5-frame mean) of distance (mm),
                 yaw (deg) and lateral position (mm) on runs of two-bar detections
  reproj         median reprojection error (px) of the fitted plate model, 2L and 1L
  latency        algo ms avg / p50 / p99 / max (only meaningful with --serial on a quiet machine)

With --baseline, every aggregate is printed next to the baseline's value. --json writes the full
result (per video + aggregate) for later comparison. Detection outputs are deterministic, so
accuracy numbers from parallel runs are exact; latency from parallel runs is not.

--repeat N with N > 1 runs N serial rounds, writes the original dumps to --out/round_1,
--out/round_2, etc., and summarises the median algo_ms for each frame across rounds.
Use --reuse with the same --repeat N to reanalyse those dumps. Accuracy uses the first round.
"""
import argparse
import csv
import json
import math
import os
import statistics as st
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor

LEAD_S = 0.150
MATCH_TOL_S = 0.015
NEGATIVE = "042352"


def run_one(bin_path, config, video, out_dir, extra=()):
    name = os.path.splitext(os.path.basename(video))[0]
    csv_path = os.path.join(out_dir, name + ".csv")
    with open(os.path.join(out_dir, name + ".log"), "w") as log:
        r = subprocess.run([bin_path, "--config", config, "--video", video, "--no-gui", "--dump", csv_path, *extra],
                           stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"{name}: plate_test exited with {r.returncode}")


def fnum(s):
    return float(s) if s not in ("", None) else None


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d = {
                "frame": r.get("frame"),
                "stamp": float(r["stamp"]),
                "det": int(r["armors"]) > 0,
                "mode": r["mode"],
                "state": r["state"],
                "algo": float(r["algo_ms"]),
                "cls": int(r["cls"]),
            }
            if d["det"]:
                d["pos"] = (float(r["x"]), float(r["y"]), float(r["z"]))
                d["dist"] = float(r["dist"])
                d["yaw"] = float(r["yaw"])
                d["reproj"] = float(r["reproj"])
            d["pred"] = (float(r["pred_x"]), float(r["pred_y"]), float(r["pred_z"])) if r["pred_x"] else None
            rows.append(d)
    return rows


def load_repeats(paths):
    rows = load(paths[0])
    if len(paths) == 1:
        return rows

    # The tail depends on which frames are slow, so align frames before taking medians.
    timings = [[r["algo"]] for r in rows]
    for path in paths[1:]:
        samples = load(path)
        if len(samples) != len(rows):
            raise RuntimeError(f"{path}: expected {len(rows)} frames, got {len(samples)}")
        for row, sample, times in zip(rows, samples, timings):
            if (row["frame"], row["stamp"]) != (sample["frame"], sample["stamp"]):
                raise RuntimeError(f"{path}: frame or timestamp differs from {paths[0]} at frame {row['frame']}")
            times.append(sample["algo"])
    for row, times in zip(rows, timings):
        row["algo"] = st.median(times)
    return rows


def angle(a, b):
    na, nb = math.hypot(*a), math.hypot(*b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    c = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb)))
    return math.acos(c)


def pred_errors(rows):
    """(3D error m, angular error rad) per matched 150 ms prediction (plate_test's rule)."""
    pending, out = deque(), []
    for r in rows:
        if r["det"]:
            while pending and pending[0][0] < r["stamp"] - MATCH_TOL_S:
                pending.popleft()
            if pending and abs(pending[0][0] - r["stamp"]) <= MATCH_TOL_S:
                p = pending.popleft()[1]
                out.append((math.dist(p, r["pos"]), angle(p, r["pos"])))
        if r["pred"] is not None:
            pending.append((r["stamp"] + LEAD_S, r["pred"]))
            while len(pending) > 64:
                pending.popleft()
    return out


def hp(vals):
    return [vals[i] - sum(vals[i - 2:i + 3]) / 5 for i in range(2, len(vals) - 2)]


def mode_runs(rows, mode):
    run = []
    for r in rows:
        if r["det"] and r["mode"] == mode:
            run.append(r)
        else:
            if len(run) >= 5:
                yield run
            run = []
    if len(run) >= 5:
        yield run


def q(v, p):
    if not v:
        return float("nan")
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def rms(v):
    return math.sqrt(sum(x * x for x in v) / len(v)) if v else 0.0


def analyse(rows):
    n = len(rows)
    det = [r for r in rows if r["det"]]
    errs = pred_errors(rows)
    noise = {"dist": [], "yaw": [], "lat": []}
    for run in mode_runs(rows, "2L"):
        ys = [run[0]["yaw"] + math.remainder(r["yaw"] - run[0]["yaw"], 2 * math.pi) for r in run]
        noise["dist"] += hp([r["dist"] for r in run])
        noise["yaw"] += hp(ys)
        noise["lat"] += hp([r["pos"][1] for r in run])
    t = [r["algo"] for r in rows]
    breaks = sum(1 for a, b in zip(rows, rows[1:]) if a["state"] == "TRACKING" and b["state"] != "TRACKING")
    return {
        "frames": n,
        "det": len(det),
        "modes": {m: sum(1 for r in det if r["mode"] == m) for m in ("2L", "1L", "0L")},
        "trk": sum(1 for r in rows if r["state"] == "TRACKING"),
        "breaks": breaks,
        "pred_e3": [e for e, _ in errs],
        "pred_ea": [a for _, a in errs],
        "noise": noise,
        "reproj2": [r["reproj"] for r in det if r["mode"] == "2L"],
        "reproj1": [r["reproj"] for r in det if r["mode"] == "1L"],
        "algo": t,
        "cls": [r["cls"] for r in rows],
    }


def summarise(a):
    n = max(1, a["frames"])
    e3, ea = a["pred_e3"], a["pred_ea"]
    nz = a["noise"]
    t = a["algo"]
    return {
        "frames": a["frames"],
        "det": a["det"],
        "det_pct": 100.0 * a["det"] / n,
        "modes": a["modes"],
        "trk_pct": 100.0 * a["trk"] / n,
        "breaks": a["breaks"],
        "pred_n": len(e3),
        "pred_cm": 100.0 * rms(e3),
        "pred_cm_p50": 100.0 * q(e3, 0.5) if e3 else 0.0,
        "ang_rms_mrad": 1e3 * rms(ea),
        "ang_p50_mrad": 1e3 * q(ea, 0.5) if ea else 0.0,
        "ang_p90_mrad": 1e3 * q(ea, 0.9) if ea else 0.0,
        "noise_dist_mm": 1e3 * st.pstdev(nz["dist"]) if len(nz["dist"]) > 1 else 0.0,
        "noise_yaw_deg": math.degrees(st.pstdev(nz["yaw"])) if len(nz["yaw"]) > 1 else 0.0,
        "noise_lat_mm": 1e3 * st.pstdev(nz["lat"]) if len(nz["lat"]) > 1 else 0.0,
        "reproj2_p50": st.median(a["reproj2"]) if a["reproj2"] else 0.0,
        "reproj1_p50": st.median(a["reproj1"]) if a["reproj1"] else 0.0,
        "lat_avg": sum(t) / max(1, len(t)),
        "lat_p50": q(t, 0.5),
        "lat_p99": q(t, 0.99),
        "lat_p999": q(t, 0.999),
        "lat_max": max(t) if t else 0.0,
        "slow2ms": sum(1 for v in t if v > 2.0),
        "cls_avg": sum(a["cls"]) / max(1, len(a["cls"])),
        "cls_max": max(a["cls"]) if a["cls"] else 0,
    }


def merge(analyses):
    m = {"frames": 0, "det": 0, "modes": {"2L": 0, "1L": 0, "0L": 0}, "trk": 0, "breaks": 0, "pred_e3": [],
         "pred_ea": [], "noise": {"dist": [], "yaw": [], "lat": []}, "reproj2": [], "reproj1": [],
         "algo": [], "cls": []}
    for a in analyses:
        for k in ("frames", "det", "trk", "breaks"):
            m[k] += a[k]
        for k in m["modes"]:
            m["modes"][k] += a["modes"][k]
        for k in ("pred_e3", "pred_ea", "reproj2", "reproj1", "algo", "cls"):
            m[k] += a[k]
        for k in m["noise"]:
            m["noise"][k] += a["noise"][k]
    return m


COLS = [
    ("det%", "det_pct", "{:6.2f}"), ("trk%", "trk_pct", "{:6.2f}"), ("brk", "breaks", "{:3d}"),
    ("predcm", "pred_cm", "{:6.2f}"), ("angRMS", "ang_rms_mrad", "{:6.1f}"), ("ang50", "ang_p50_mrad", "{:5.1f}"),
    ("ang90", "ang_p90_mrad", "{:5.1f}"), ("dMM", "noise_dist_mm", "{:5.1f}"), ("yawD", "noise_yaw_deg", "{:5.2f}"),
    ("latMM", "noise_lat_mm", "{:5.1f}"), ("rp2", "reproj2_p50", "{:5.2f}"), ("rp1", "reproj1_p50", "{:5.2f}"),
    ("avg", "lat_avg", "{:5.2f}"), ("p99", "lat_p99", "{:5.2f}"), ("max", "lat_max", "{:5.2f}"),
    ("cls", "cls_avg", "{:5.1f}"),
]

# Aggregate keys where lower is better (for the delta arrows); det/trk are higher-is-better.
LOWER_BETTER = {"breaks", "pred_cm", "ang_rms_mrad", "ang_p50_mrad", "ang_p90_mrad", "noise_dist_mm",
                "noise_yaw_deg", "noise_lat_mm", "reproj2_p50", "reproj1_p50", "lat_avg", "lat_p99", "lat_max",
                "cls_avg", "slow2ms", "lat_p999", "lat_p50"}


def row(name, s):
    cells = [f"{name:22s}", f"{s['frames']:6d}"]
    for _, k, f in COLS:
        cells.append(f.format(s[k]))
    return " ".join(cells)


def header():
    widths = [len(f.format(0 if f.endswith("d}") else 0.0)) for _, _, f in COLS]
    return " ".join([f"{'video':22s}", f"{'frames':>6s}"] + [h.rjust(w) for (h, _, _), w in zip(COLS, widths)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default="build/plate_test")
    ap.add_argument("--config", default="config/blue_plate4.yaml")
    ap.add_argument("--out", default=None, help="dump directory (default: a temp dir under outputs/)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--serial", action="store_true", help="one video at a time (for latency numbers)")
    ap.add_argument("--repeat", type=int, default=1, help="serial rounds for per-frame median latency (default: 1)")
    ap.add_argument("--baseline", help="JSON written by an earlier --json run")
    ap.add_argument("--json", help="write the full result here")
    ap.add_argument("--reuse", action="store_true", help="analyse the CSVs already in --out, do not run")
    ap.add_argument("--emulate-fps", type=float, default=0.0,
                    help="replay every video as if a camera at this rate had captured it (plate_test --emulate-fps)")
    args = ap.parse_args()

    if args.repeat < 1:
        ap.error("--repeat must be at least 1")
    if args.baseline and not os.path.isfile(args.baseline):
        sys.exit(f"baseline not found: {args.baseline}")
    video_dir = os.environ.get("VIDEO_DIR", "data/videos")
    videos = sorted(os.path.join(video_dir, f) for f in os.listdir(video_dir)
                    if f.startswith("rec_") and f.endswith(".avi"))
    if not videos:
        sys.exit(f"no rec_*.avi in {video_dir} (set VIDEO_DIR or run scripts/download_dataset.sh --videos)")
    out = args.out or os.path.join("outputs", "eval_run")
    round_dirs = [out] if args.repeat == 1 else [
        os.path.join(out, f"round_{n}") for n in range(1, args.repeat + 1)
    ]
    if not args.reuse:
        jobs = 1 if args.serial or args.repeat > 1 else max(1, args.jobs)
        # Longest videos first so the parallel run finishes as early as possible.
        order = sorted(videos, key=lambda v: -os.path.getsize(v))
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            for round_dir in round_dirs:
                os.makedirs(round_dir, exist_ok=True)
                extra = ("--emulate-fps", str(args.emulate_fps)) if args.emulate_fps > 0 else ()
                list(ex.map(lambda v: run_one(args.bin, args.config, v, round_dir, extra), order))

    per, analyses, neg = {}, [], None
    for video in videos:
        name = os.path.splitext(os.path.basename(video))[0]
        paths = [os.path.join(round_dir, name + ".csv") for round_dir in round_dirs]
        a = analyse(load_repeats(paths))
        per[name] = summarise(a)
        if NEGATIVE not in name:
            analyses.append(a)
        else:
            neg = a
    agg = summarise(merge(analyses))
    agg["negative_fp"] = neg["det"] if neg is not None else None

    print(header())
    for name in sorted(per):
        print(row(name.replace("rec_2026", ""), per[name]))
    print(row("ALL (positive videos)", agg))
    print(f"negative video false positives: {agg['negative_fp']}   frames>2ms: {agg['slow2ms']}   "
          f"p99.9 {agg['lat_p999']:.2f} ms   predictions matched: {agg['pred_n']}")

    if args.json:
        result = {"videos": per, "aggregate": agg, "config": args.config, "bin": args.bin}
        if args.repeat > 1:
            result["repeat"] = args.repeat
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)

    if args.baseline:
        base = json.load(open(args.baseline))
        b = base["aggregate"]
        print("\nvs baseline " + args.baseline)
        for _, k, f in COLS + [("", "slow2ms", "{:d}"), ("", "lat_p999", "{:.2f}"), ("", "negative_fp", "{}")]:
            if k not in b or b[k] is None:
                continue
            old, new = b[k], agg[k]
            if isinstance(old, (int, float)) and isinstance(new, (int, float)):
                d = new - old
                better = (d < 0) if k in LOWER_BETTER else (d > 0)
                mark = "=" if abs(d) < 1e-9 else ("better" if better else "WORSE")
                rel = f"{100.0 * d / old:+.1f}%" if old else ""
                print(f"  {k:14s} {old:10.3f} -> {new:10.3f}  {rel:>8s}  {mark}")
        worse = []
        for name, s in per.items():
            if name in base["videos"]:
                o = base["videos"][name]
                if s["det"] < o["det"]:
                    worse.append(f"{name}: det {o['det']} -> {s['det']}")
                if NEGATIVE not in name and s["ang_rms_mrad"] > 1.05 * o["ang_rms_mrad"] + 0.5:
                    worse.append(f"{name}: ang RMS {o['ang_rms_mrad']:.1f} -> {s['ang_rms_mrad']:.1f} mrad")
        if worse:
            print("  per-video regressions:\n    " + "\n    ".join(worse))
        else:
            print("  no per-video detection loss or >5% angular-error growth")



if __name__ == "__main__":
    main()
