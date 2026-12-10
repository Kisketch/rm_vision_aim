#!/usr/bin/env python3
"""Check that two runs produced the same output on every frame of every recording.

  scripts/compare_dumps.py OLD_DIR NEW_DIR [--ignore cls,...]

OLD_DIR / NEW_DIR hold the per-frame CSVs of plate_test --dump (eval_suite.py --out, or
run_video_regression.sh with a dump directory). Every column except the timing columns
(det_ms, pnp_ms, ekf_ms, algo_ms) and the ones given with --ignore must be identical, character
for character, on every frame. A pure performance change must pass this; the classifier-call
count `cls` is a cost, not an output, and differs when the search order of speculative work
changes (--ignore cls). Exit code 0 = identical, 1 = differences (the first ones are listed).
"""
import argparse
import csv
import os
import sys

TIMING = {"det_ms", "pnp_ms", "ekf_ms", "algo_ms"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--ignore", default="", help="comma-separated extra columns to ignore")
    args = ap.parse_args()
    skip = TIMING | {c for c in args.ignore.split(",") if c}

    files = sorted(f for f in os.listdir(args.old) if f.endswith(".csv"))
    if not files:
        sys.exit(f"no CSV files in {args.old}")
    differing, shown, frames = 0, 0, 0
    for fn in files:
        new_path = os.path.join(args.new, fn)
        if not os.path.exists(new_path):
            print(f"{fn}: missing in {args.new}")
            differing += 1
            continue
        old_rows = list(csv.DictReader(open(os.path.join(args.old, fn))))
        new_rows = list(csv.DictReader(open(new_path)))
        if len(old_rows) != len(new_rows):
            print(f"{fn}: {len(old_rows)} vs {len(new_rows)} frames")
            differing += 1
            continue
        for a, b in zip(old_rows, new_rows):
            frames += 1
            diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if k not in skip and a.get(k) != b.get(k)}
            if diff:
                differing += 1
                if shown < 10:
                    print(f"{fn} frame {a.get('frame')}: {diff}")
                    shown += 1
    print(f"{len(files)} recordings, {frames} frames compared; {differing} differ "
          f"(ignoring {', '.join(sorted(skip))})")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
