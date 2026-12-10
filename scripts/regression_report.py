#!/usr/bin/env python3
"""Summarise or compare per-frame dumps written by scripts/run_video_regression.sh.

  scripts/regression_report.py RUN_DIR                                # per-video table
  scripts/regression_report.py BASE_DIR NEW_DIR                       # compare two runs + gate
  scripts/regression_report.py RUN_DIR --golden scripts/regression_golden.csv   # gate vs frozen
  scripts/regression_report.py RUN_DIR --write-golden FILE            # freeze a run as golden

The gate (exit code 1) fails when, on any video, the detection or tracking rate of
NEW drops by more than --max-drop percentage points, or when the negative (lights-off)
video gets any detection.  Against a golden file the 150 ms prediction error may also grow
by at most max(0.3 cm, 5 %), and its angular RMSE (golden column ang_mrad) by at most
max(0.5 mrad, 5 %).  Latency is reported but never gated: it depends on the machine.
"""
import argparse
import csv
import math
import os
import sys
from collections import deque

LEAD_S = 0.150
MATCH_TOL_S = 0.015


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["frame"] = int(r["frame"])
        r["stamp"] = float(r["stamp"])
        r["det"] = int(r["armors"]) > 0
        for k in ("algo_ms",):
            r[k] = float(r[k])
        r["cls"] = int(r["cls"])
        r["pos"] = (float(r["x"]), float(r["y"]), float(r["z"])) if r["det"] else None
        r["pred"] = (float(r["pred_x"]), float(r["pred_y"]), float(r["pred_z"])) if r["pred_x"] else None
    return rows


def pct(sorted_vals, q):
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def angle(a, b):
    na, nb = math.hypot(*a), math.hypot(*b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb))))


def pred_errors(rows):
    """150 ms prediction errors with PredErrStats' matching rule (src/main.cpp, 15 ms
    tolerance): RMSE in cm of the 3D distance, RMSE in mrad of the direction seen from the
    camera (what aiming needs; depth noise does not enter), and the number of matches."""
    pending, e2, a2, n = deque(), 0.0, 0.0, 0
    for r in rows:
        if r["det"]:
            while pending and pending[0][0] < r["stamp"] - MATCH_TOL_S:
                pending.popleft()
            if pending and abs(pending[0][0] - r["stamp"]) <= MATCH_TOL_S:
                e2 += math.dist(pending[0][1], r["pos"]) ** 2
                a2 += angle(pending[0][1], r["pos"]) ** 2
                n += 1
                pending.popleft()
        if r["pred"] is not None:
            pending.append((r["stamp"] + LEAD_S, r["pred"]))
            while len(pending) > 64:
                pending.popleft()
    if not n:
        return 0.0, 0.0, 0
    return 100.0 * math.sqrt(e2 / n), 1e3 * math.sqrt(a2 / n), n


def stats(rows):
    n = len(rows)
    t = sorted(r["algo_ms"] for r in rows)
    det = sum(r["det"] for r in rows)
    modes = {m: sum(1 for r in rows if r["mode"] == m) for m in ("2L", "1L", "0L")}
    trk = sum(1 for r in rows if r["state"] == "TRACKING")
    err, ang, err_n = pred_errors(rows)
    return {
        "frames": n,
        "det_pct": 100.0 * det / max(1, n),
        "det": det,
        "modes": modes,
        "trk_pct": 100.0 * trk / max(1, n),
        "pred_cm": err,
        "ang_mrad": ang,
        "pred_n": err_n,
        "avg": sum(t) / max(1, n),
        "p50": pct(t, 0.50),
        "p95": pct(t, 0.95),
        "p99": pct(t, 0.99),
        "max": t[-1],
        "slow": sum(1 for v in t if v > 2.0),
        "cls_avg": sum(r["cls"] for r in rows) / max(1, n),
        "cls_max": max(r["cls"] for r in rows),
        "time_total": sum(t),
    }


def frame_diff(base, new):
    """Per-frame behaviour changes between two runs of the same video."""
    lost = gained = num_changed = mode_changed = 0
    pos_d = []
    for b, c in zip(base, new):
        if b["det"] and not c["det"]:
            lost += 1
        elif c["det"] and not b["det"]:
            gained += 1
        elif b["det"] and c["det"]:
            if b["number"] != c["number"]:
                num_changed += 1
            if b["mode"] != c["mode"]:
                mode_changed += 1
            pos_d.append(100.0 * math.dist(b["pos"], c["pos"]))
    moved = sum(1 for d in pos_d if d > 1.0)
    return {"lost": lost, "gained": gained, "num": num_changed, "mode": mode_changed,
            "moved_gt1cm": moved, "max_move_cm": max(pos_d) if pos_d else 0.0}


def videos(run_dir):
    return sorted(f[:-4] for f in os.listdir(run_dir) if f.endswith(".csv"))


def fmt_modes(m):
    return f"{m['2L']}/{m['1L']}/{m['0L']}"


def single(run_dir):
    print(f"{'video':24s} {'frames':>6s} {'det%':>7s} {'2L/1L/0L':>14s} {'trk%':>7s} {'pred cm':>8s} "
          f"{'avg':>6s} {'p50':>6s} {'p95':>6s} {'p99':>6s} {'max':>6s} {'>2ms':>5s} {'cls':>5s}")
    agg = []
    for v in videos(run_dir):
        s = stats(load(os.path.join(run_dir, v + ".csv")))
        agg.append(s)
        print(f"{v:24s} {s['frames']:6d} {s['det_pct']:7.2f} {fmt_modes(s['modes']):>14s} {s['trk_pct']:7.2f} "
              f"{s['pred_cm']:8.2f} {s['avg']:6.2f} {s['p50']:6.2f} {s['p95']:6.2f} {s['p99']:6.2f} "
              f"{s['max']:6.2f} {s['slow']:5d} {s['cls_avg']:5.1f}")
    n = sum(s["frames"] for s in agg)
    print(f"{'ALL':24s} {n:6d}  total algo time {sum(s['time_total'] for s in agg)/1000:.2f} s, "
          f"frames>2ms {sum(s['slow'] for s in agg)}")


def compare(base_dir, new_dir, max_drop, negative):
    failures = []
    print(f"{'video':24s} {'det% base→new':>17s} {'trk% base→new':>17s} {'pred cm base→new':>18s} "
          f"{'p95 ms':>13s} {'p99 ms':>13s} {'max ms':>13s} {'cls/frame':>11s}  frame diffs")
    tot_b = tot_n = 0.0
    slow_b = slow_n = 0
    all_b, all_n = [], []
    for v in videos(base_dir):
        npath = os.path.join(new_dir, v + ".csv")
        if not os.path.exists(npath):
            failures.append(f"{v}: missing in {new_dir}")
            continue
        b_rows, n_rows = load(os.path.join(base_dir, v + ".csv")), load(npath)
        b, n = stats(b_rows), stats(n_rows)
        d = frame_diff(b_rows, n_rows)
        tot_b += b["time_total"]
        tot_n += n["time_total"]
        slow_b += b["slow"]
        slow_n += n["slow"]
        all_b += [r["algo_ms"] for r in b_rows]
        all_n += [r["algo_ms"] for r in n_rows]
        diffs = (f"-{d['lost']}/+{d['gained']} det, {d['num']} num, {d['mode']} mode, "
                 f"{d['moved_gt1cm']} moved>1cm (max {d['max_move_cm']:.1f}cm)")
        print(f"{v:24s} {b['det_pct']:7.2f}→{n['det_pct']:7.2f} {b['trk_pct']:7.2f}→{n['trk_pct']:7.2f} "
              f"{b['pred_cm']:8.2f}→{n['pred_cm']:7.2f} {b['p95']:5.2f}→{n['p95']:5.2f} "
              f"{b['p99']:5.2f}→{n['p99']:5.2f} {b['max']:5.2f}→{n['max']:5.2f} "
              f"{b['cls_avg']:4.1f}→{n['cls_avg']:4.1f}  {diffs}")
        if negative and negative in v:
            if n["det"] > 0:
                failures.append(f"{v}: negative video has {n['det']} detections")
        else:
            if b["det_pct"] - n["det_pct"] > max_drop:
                failures.append(f"{v}: detection rate dropped {b['det_pct']:.2f} -> {n['det_pct']:.2f}")
            if b["trk_pct"] - n["trk_pct"] > max_drop:
                failures.append(f"{v}: tracking rate dropped {b['trk_pct']:.2f} -> {n['trk_pct']:.2f}")
    all_b.sort()
    all_n.sort()
    if all_b and all_n:
        print(f"\nALL frames: total algo time {tot_b/1000:.2f}s → {tot_n/1000:.2f}s, "
              f"p95 {pct(all_b,.95):.2f}→{pct(all_n,.95):.2f} ms, p99 {pct(all_b,.99):.2f}→{pct(all_n,.99):.2f} ms, "
              f"max {all_b[-1]:.2f}→{all_n[-1]:.2f} ms, frames>2ms {slow_b}→{slow_n}")
    if failures:
        print("\nGATE FAILED:")
        for f in failures:
            print("  - " + f)
        return 1
    print(f"\nGATE PASSED (max drop {max_drop} pp, negative video '{negative}' clean)")
    return 0


def write_golden(run_dir, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "frames", "det_pct", "trk_pct", "pred_cm", "ang_mrad"])
        for v in videos(run_dir):
            s = stats(load(os.path.join(run_dir, v + ".csv")))
            w.writerow([v, s["frames"], f"{s['det_pct']:.2f}", f"{s['trk_pct']:.2f}", f"{s['pred_cm']:.2f}",
                        f"{s['ang_mrad']:.1f}"])
    print(f"wrote {path}")
    return 0


def check_golden(run_dir, path, max_drop, negative):
    failures = []
    with open(path, newline="") as f:
        golden = list(csv.DictReader(f))
    print(f"{'video':24s} {'frames':>6s} {'det% gold→run':>17s} {'trk% gold→run':>17s} {'pred cm gold→run':>18s} "
          f"{'ang mrad gold→run':>19s} {'p95':>6s} {'p99':>6s} {'max':>6s}")
    checked = 0
    for g in golden:
        v = g["video"]
        p = os.path.join(run_dir, v + ".csv")
        if not os.path.exists(p):
            # Not every copy has every video (rec_20261209_055806 is not in Release v1.0.0);
            # run_video_regression.sh stops on a failed replay, so a missing dump means a
            # missing video, not a crash.
            print(f"{v:24s} skipped (video not in this run)")
            continue
        checked += 1
        s = stats(load(p))
        gd, gt, gp = float(g["det_pct"]), float(g["trk_pct"]), float(g["pred_cm"])
        ga = float(g["ang_mrad"]) if g.get("ang_mrad") else None  # older golden files lack it
        ang_txt = f"{ga:8.1f}→{s['ang_mrad']:8.1f}" if ga is not None else f"{'-':>8s}→{s['ang_mrad']:8.1f}"
        print(f"{v:24s} {s['frames']:6d} {gd:7.2f}→{s['det_pct']:7.2f} {gt:7.2f}→{s['trk_pct']:7.2f} "
              f"{gp:8.2f}→{s['pred_cm']:7.2f} {ang_txt} {s['p95']:6.2f} {s['p99']:6.2f} {s['max']:6.2f}")
        if s["frames"] != int(g["frames"]):
            failures.append(f"{v}: {s['frames']} frames, golden has {g['frames']}")
        if negative and negative in v:
            if s["det"] > 0:
                failures.append(f"{v}: negative video has {s['det']} detections")
            continue
        if gd - s["det_pct"] > max_drop:
            failures.append(f"{v}: detection rate {gd:.2f} -> {s['det_pct']:.2f}")
        if gt - s["trk_pct"] > max_drop:
            failures.append(f"{v}: tracking rate {gt:.2f} -> {s['trk_pct']:.2f}")
        if s["pred_cm"] - gp > max(0.3, 0.05 * gp):
            failures.append(f"{v}: 150 ms prediction error {gp:.2f} -> {s['pred_cm']:.2f} cm")
        if ga is not None and s["ang_mrad"] - ga > max(0.5, 0.05 * ga):
            failures.append(f"{v}: 150 ms angular error {ga:.1f} -> {s['ang_mrad']:.1f} mrad")
    if checked == 0:
        failures.append("none of the golden videos is in the run")
    if failures:
        print("\nGATE FAILED:")
        for f in failures:
            print("  - " + f)
        return 1
    print(f"\nGATE PASSED vs {path} ({checked} of {len(golden)} golden videos checked)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="one run dir, or BASE_DIR NEW_DIR")
    ap.add_argument("--max-drop", type=float, default=0.5, help="allowed det/track rate drop in pp")
    ap.add_argument("--negative", default="042352", help="substring of the lights-off negative video")
    ap.add_argument("--golden", help="gate one run against a frozen per-video summary CSV")
    ap.add_argument("--write-golden", help="write the run's per-video summary as a golden CSV")
    a = ap.parse_args()
    if len(a.runs) == 1:
        if a.write_golden:
            return write_golden(a.runs[0], a.write_golden)
        if a.golden:
            return check_golden(a.runs[0], a.golden, a.max_drop, a.negative)
        single(a.runs[0])
        return 0
    if len(a.runs) == 2:
        return compare(a.runs[0], a.runs[1], a.max_drop, a.negative)
    ap.error("give one or two run directories")


if __name__ == "__main__":
    sys.exit(main())
