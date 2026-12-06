#!/usr/bin/env bash
set -euo pipefail

REPO="Kisketch/rm_vision_aim"
TAG="v1.0.0"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

WANT_DEMO=0
WANT_VIDEOS=0
WANT_CALIB=0
VERIFY=1

usage() {
  cat << 'EOF'
Usage: ./scripts/download_dataset.sh [OPTIONS]

Downloads and unpacks large videos & calibration assets from GitHub Release v1.0.0.
If no component flag is given, all components (--demo --videos --calibration) are downloaded.

Options:
  --all           Download demo video, all 12 raw videos, and 23 calibration snapshots (default)
  --demo          Download only outputs/demo_20261206_160645_dashboard.avi (~250 MB)
  --videos        Download & extract all 12 raw recordings to data/videos/ (~540 MB)
  --calibration   Download & extract all 23 calibration snaps to data/calibration/ (~48 MB)
  --no-verify     Skip SHA256 verification
  -h, --help      Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --all) WANT_DEMO=1; WANT_VIDEOS=1; WANT_CALIB=1 ;;
    --demo) WANT_DEMO=1 ;;
    --videos) WANT_VIDEOS=1 ;;
    --calibration) WANT_CALIB=1 ;;
    --no-verify) VERIFY=0 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
  shift
done

if [[ $WANT_DEMO -eq 0 && $WANT_VIDEOS -eq 0 && $WANT_CALIB -eq 0 ]]; then
  WANT_DEMO=1
  WANT_VIDEOS=1
  WANT_CALIB=1
fi

download_file() {
  local url="$1"
  local dest="$2"
  echo "[DOWNLOAD] $url -> $dest"
  if command -v curl >/dev/null 2>&1; then
    curl -fL --retry 3 --progress-bar "$url" -o "$dest"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --show-progress -O "$dest" "$url"
  else
    echo "Error: neither curl nor wget is installed." >&2
    exit 1
  fi
}

mkdir -p outputs data/videos data/calibration
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if [[ $VERIFY -eq 1 ]]; then
  download_file "${BASE_URL}/SHA256SUMS.txt" "${TMP_DIR}/SHA256SUMS.txt"
fi

verify_asset() {
  local fname="$1"
  local fpath="$2"
  if [[ $VERIFY -eq 1 ]]; then
    local expected
    expected="$(grep -E "[[:space:]]${fname}\$" "${TMP_DIR}/SHA256SUMS.txt" | awk '{print $1}')"
    if [[ -n "$expected" ]]; then
      local actual
      actual="$(sha256sum "$fpath" | awk '{print $1}')"
      if [[ "$expected" != "$actual" ]]; then
        echo "SHA256 mismatch for ${fname}!" >&2
        echo "  expected: $expected" >&2
        echo "  actual:   $actual" >&2
        exit 1
      fi
      echo "[VERIFY OK] $fname"
    fi
  fi
}

if [[ $WANT_DEMO -eq 1 ]]; then
  download_file "${BASE_URL}/demo_20261206_160645_dashboard.avi" "outputs/demo_20261206_160645_dashboard.avi"
  verify_asset "demo_20261206_160645_dashboard.avi" "outputs/demo_20261206_160645_dashboard.avi"
fi

if [[ $WANT_VIDEOS -eq 1 ]]; then
  download_file "${BASE_URL}/rm_vision_aim_raw_videos.tar" "${TMP_DIR}/rm_vision_aim_raw_videos.tar"
  verify_asset "rm_vision_aim_raw_videos.tar" "${TMP_DIR}/rm_vision_aim_raw_videos.tar"
  echo "[EXTRACT] -> data/videos/"
  tar -xf "${TMP_DIR}/rm_vision_aim_raw_videos.tar" -C "$ROOT_DIR"
fi

if [[ $WANT_CALIB -eq 1 ]]; then
  download_file "${BASE_URL}/rm_vision_aim_calibration_snaps.tar" "${TMP_DIR}/rm_vision_aim_calibration_snaps.tar"
  verify_asset "rm_vision_aim_calibration_snaps.tar" "${TMP_DIR}/rm_vision_aim_calibration_snaps.tar"
  echo "[EXTRACT] -> data/calibration/"
  tar -xf "${TMP_DIR}/rm_vision_aim_calibration_snaps.tar" -C "$ROOT_DIR"
fi

echo "[DONE] Dataset assets are ready."
