#!/usr/bin/env bash
# Run plate_test over every recorded video and print the per-video summary.
#
# Usage: scripts/run_video_regression.sh [BIN] [CONFIG] [DUMP_DIR]
#   BIN       plate_test executable          (default ./build/plate_test)
#   CONFIG    YAML config                    (default config/blue_plate4.yaml)
#   DUMP_DIR  optional: write one per-frame CSV per video plus summary.txt here,
#             then compare two runs with scripts/regression_report.py
# Env: VIDEO_DIR overrides the video folder  (default data/videos)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BIN="${1:-./build/plate_test}"
CFG="${2:-config/blue_plate4.yaml}"
DUMP_DIR="${3:-}"
VIDEO_DIR="${VIDEO_DIR:-data/videos}"

if [[ ! -x "$BIN" ]]; then
  echo "Error: executable not found: $BIN (build first with: cmake --build build -j8)" >&2
  exit 1
fi

shopt -s nullglob
VIDEOS=("$VIDEO_DIR"/rec_*.avi)
if [[ ${#VIDEOS[@]} -eq 0 ]]; then
  echo "No videos found in $VIDEO_DIR/. Download them first with: ./scripts/download_dataset.sh --videos" >&2
  exit 1
fi

if [[ -n "$DUMP_DIR" ]]; then
  mkdir -p "$DUMP_DIR"
  : > "$DUMP_DIR/summary.txt"
fi

for v in "${VIDEOS[@]}"; do
  args=(--config "$CFG" --video "$v" --no-gui)
  if [[ -n "$DUMP_DIR" ]]; then
    name="$(basename "${v%.*}")"
    args+=(--dump "$DUMP_DIR/$name.csv")
    "$BIN" "${args[@]}" | grep -A 8 "^\[VIDEO SUMMARY\]" | tee -a "$DUMP_DIR/summary.txt"
  else
    "$BIN" "${args[@]}" | grep -A 8 "^\[VIDEO SUMMARY\]"
  fi
done
