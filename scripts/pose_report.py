#!/usr/bin/env python3
"""Pose precision and output stability from the per-frame dumps of scripts/run_video_regression.sh.

  scripts/pose_report.py RUN_DIR [RUN_DIR ...]     # one line per run, side by side

Per run (the lights-off negative video is skipped):
  precision  frame-to-frame noise of distance, yaw and lateral position (residual from a centred
             5-frame mean, so smooth motion does not count), median reprojection error;
             separately for two-bar (2L) and single-bar (1L) detections
  stability  distance step between consecutive frames within one mode vs. at a 2L<->1L switch,
             and tracking breaks (TRACKING -> anything else) per minute
  tilt       reprojection error by estimated |roll| (runs dumped with the roll column only)
"""
import csv
import math
import os
import statistics as st
import sys

FPS = 47.49


def hp(vals):
    return [vals[i] - sum(vals[i - 2:i + 3]) / 5 for i in range(2, len(vals) - 2)]


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def runs(rows, mode):
    run = []
    for r in rows:
        if r["mode"] == mode:
            run.append(r)
        else:
            if len(run) >= 5:
                yield run
            run = []
    if len(run) >= 5:
        yield run


def report(d):
    files = sorted(f for f in os.listdir(d) if f.endswith(".csv") and "042352" not in f)
    noise = {m: {"dist": [], "yaw": [], "lat": [], "reproj": []} for m in ("2L", "1L")}
    within, switch, tilt = [], [], []
    breaks, minutes = 0, 0.0
    for fn in files:
        rows = list(csv.DictReader(open(os.path.join(d, fn))))
        minutes += len(rows) / FPS / 60
        for m in ("2L", "1L"):
            noise[m]["reproj"] += [float(r["reproj"]) for r in rows if r["mode"] == m]
            for run in runs(rows, m):
                ys = [float(r["yaw"]) for r in run]
                ys = [ys[0] + math.remainder(y - ys[0], 2 * math.pi) for y in ys]
                noise[m]["dist"] += hp([float(r["dist"]) for r in run])
                noise[m]["yaw"] += hp(ys)
                noise[m]["lat"] += hp([float(r["y"]) for r in run])
        prev = None
        for r in rows:
            if prev and r["armors"] != "0" and prev["armors"] != "0" and {r["mode"], prev["mode"]} <= {"1L", "2L"}:
                step = abs(float(r["dist"]) - float(prev["dist"])) * 1000
                (within if r["mode"] == prev["mode"] else switch).append(step)
            if prev and prev["state"] == "TRACKING" and r["state"] != "TRACKING":
                breaks += 1
            if r["mode"] == "2L" and r.get("roll"):
                tilt.append((abs(math.degrees(float(r["roll"]))), float(r["reproj"])))
            prev = r
    name = os.path.basename(os.path.normpath(d))
    print(f"[{name}]")
    for m in ("2L", "1L"):
        n = noise[m]
        if len(n["dist"]) < 20:
            continue
        print(f"  {m} noise: distance {st.pstdev(n['dist']) * 1e3:.1f} mm, yaw {math.degrees(st.pstdev(n['yaw'])):.2f} deg, "
              f"lateral {st.pstdev(n['lat']) * 1e3:.1f} mm | reprojection p50 {st.median(n['reproj']):.2f} px")
    print(f"  distance step: within a mode p50 {q(within, .5):.1f} / p95 {q(within, .95):.1f} mm, "
          f"at a 2L<->1L switch p50 {q(switch, .5):.1f} / p95 {q(switch, .95):.1f} mm ({len(switch)} switches)")
    print(f"  tracking breaks: {breaks / max(minutes, 1e-9):.1f} per minute ({breaks} in {minutes:.1f} min)")
    if any(a > 0 for a, _ in tilt):  # all-zero roll = run made with pose.estimate_roll off
        cells = []
        for lo, hi in [(0, 5), (5, 15), (15, 90)]:
            b = [r for a, r in tilt if lo <= a < hi]
            if b:
                cells.append(f"|roll| {lo}-{hi} deg: {st.median(b):.2f} px")
        print("  2L reprojection by tilt: " + ", ".join(cells))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    for d in sys.argv[1:]:
        report(d)
