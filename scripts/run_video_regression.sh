#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

BIN="${1:-./build/plate_test}"
CFG="${2:-config/blue_plate4.yaml}"

if [[ ! -x "$BIN" ]]; then
  echo "Error: executable not found: $BIN (build first with: cmake --build build -j8)" >&2
  exit 1
fi

shopt -s nullglob
VIDEOS=(data/videos/rec_*.avi)
if [[ ${#VIDEOS[@]} -eq 0 ]]; then
  echo "No videos found in data/videos/. Download them first with: ./scripts/download_dataset.sh --videos" >&2
  exit 1
fi

for v in "${VIDEOS[@]}"; do
  "$BIN" --config "$CFG" --video "$v" --no-gui | grep -A 6 "^\[VIDEO SUMMARY\]"
done
