#!/usr/bin/env bash
# ctest entry point: run every recorded video and gate the result against the frozen
# per-video summary in scripts/regression_golden.csv. Exit code 77 = skipped (no videos).
#
# Usage: scripts/check_video_regression.sh [BIN]   (VIDEO_DIR overrides data/videos)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BIN="${1:-./build/plate_test}"
VIDEO_DIR="${VIDEO_DIR:-data/videos}"

shopt -s nullglob
VIDEOS=("$VIDEO_DIR"/rec_*.avi)
if [[ ${#VIDEOS[@]} -eq 0 ]]; then
  echo "No videos in $VIDEO_DIR (./scripts/download_dataset.sh --videos): skipped"
  exit 77
fi

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
VIDEO_DIR="$VIDEO_DIR" ./scripts/run_video_regression.sh "$BIN" config/blue_plate4.yaml "$OUT" > /dev/null
python3 scripts/regression_report.py "$OUT" --golden scripts/regression_golden.csv
