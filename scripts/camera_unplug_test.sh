#!/usr/bin/env bash
# Live-camera robustness test for plate_headless: needs the Hikrobot camera connected and someone
# to pull and re-plug its USB cable when prompted. Exit code 0 = PASS.
#
#   scripts/camera_unplug_test.sh reconnect [BIN] [CONFIG]
#       unplug -> the loss must be detected; re-plug -> streaming must resume on its own;
#       finally Ctrl-C must end the process cleanly (exit code 0).
#   scripts/camera_unplug_test.sh sigint [BIN] [CONFIG]
#       unplug -> while it is reconnecting, the script sends SIGINT: plate_headless must exit
#       with code 0 within 1 s. Re-plug the cable afterwards.
#
# Env: WAIT_TIMEOUT       seconds to wait for each unplug / re-plug (default 120)
#      SIGINT_AFTER       seconds after the loss before SIGINT in "sigint" mode (default 3)
#      AUTOAIM_CAMERA_TS_STATS  timestamp statistics interval written to the log (default 10)
# The full log is kept and its path printed at the end.
set -uo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${1:-}"
BIN="${2:-./build/plate_headless}"
CFG="${3:-config/blue_plate4.yaml}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-120}"
SIGINT_AFTER="${SIGINT_AFTER:-3}"
export AUTOAIM_CAMERA_TS_STATS="${AUTOAIM_CAMERA_TS_STATS:-10}"

if [[ "$MODE" != "reconnect" && "$MODE" != "sigint" ]]; then
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
if [[ ! -x "$BIN" ]]; then
  echo "Error: $BIN not found (build first: cmake --build build)" >&2
  exit 2
fi

LOG_DIR="$(mktemp -d)"
LOG="$LOG_DIR/plate_headless.log"
"$BIN" --config "$CFG" > "$LOG" 2>&1 &
PID=$!

now() { date +%s.%N; }
elapsed() { python3 -c "import sys; print(f'{float(sys.argv[2]) - float(sys.argv[1]):.3f}')" "$1" "$2"; }

finish() {  # result message, exit code
  if kill -0 "$PID" 2>/dev/null; then
    kill -INT "$PID" 2>/dev/null
    wait "$PID" 2>/dev/null
  fi
  echo
  echo "$1"
  echo "Full log: $LOG"
  exit "$2"
}
trap 'finish "Interrupted." 130' INT TERM

# wait_for PATTERN TIMEOUT_S [FROM_LINE]: true once PATTERN appears in the log after FROM_LINE.
wait_for() {
  local pattern="$1" timeout="$2" from="${3:-0}" t0
  t0=$(date +%s)
  while ! tail -n "+$((from + 1))" "$LOG" | grep -q -- "$pattern"; do
    if ! kill -0 "$PID" 2>/dev/null; then
      echo "plate_headless exited unexpectedly:"
      tail -n 15 "$LOG"
      finish "FAIL" 1
    fi
    (( $(date +%s) - t0 >= timeout )) && return 1
    sleep 0.1
  done
  return 0
}

echo "Mode: $MODE   binary: $BIN   config: $CFG"
wait_for "MvsCamera: serial=" 20 || finish "FAIL: the camera did not start streaming within 20 s" 1
grep -m1 "MvsCamera: serial=" "$LOG"

echo
echo ">>> Streaming. UNPLUG the camera's USB cable now (waiting up to ${WAIT_TIMEOUT} s)..."
wait_for " lost: " "$WAIT_TIMEOUT" || finish "FAIL: no camera loss detected within ${WAIT_TIMEOUT} s" 1
grep -m1 " lost: " "$LOG"

if [[ "$MODE" == "reconnect" ]]; then
  echo
  echo ">>> Loss detected. PLUG the cable back in (waiting up to ${WAIT_TIMEOUT} s)..."
  wait_for "reconnected to" "$WAIT_TIMEOUT" || finish "FAIL: no reconnect within ${WAIT_TIMEOUT} s of the loss" 1
  grep -m1 "reconnected to" "$LOG"
  # Streaming must really resume: a statistics line with frames, logged after the reconnect.
  line=$(grep -n "reconnected to" "$LOG" | tail -n 1 | cut -d: -f1)
  wait_for "\[MvsCamera ts\] [0-9.]* s, [1-9][0-9]* frames" "$((${AUTOAIM_CAMERA_TS_STATS%.*} + 10))" "$line" ||
    finish "FAIL: reconnected, but no frames arrived afterwards" 1
  tail -n "+$((line + 1))" "$LOG" | grep -m1 "\[MvsCamera ts\]"
  kill -INT "$PID"
  wait "$PID"
  rc=$?
  [[ $rc -eq 0 ]] || finish "FAIL: plate_headless exited with code $rc after SIGINT" 1
  finish "PASS: loss detected, streaming resumed after re-plugging, clean exit on SIGINT" 0
fi

# sigint mode: Ctrl-C while the camera is gone and plate_headless is retrying.
sleep "$SIGINT_AFTER"
kill -0 "$PID" 2>/dev/null || finish "FAIL: plate_headless exited on its own after the loss" 1
t0=$(now)
kill -INT "$PID"
wait "$PID"
rc=$?
dt=$(elapsed "$t0" "$(now)")
echo "SIGINT ${SIGINT_AFTER} s after the loss: exit code $rc after ${dt} s"
tail -n 3 "$LOG"
echo ">>> You can plug the cable back in now."
if [[ $rc -eq 0 ]] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) < 1.0 else 1)" "$dt"; then
  finish "PASS: clean exit within 1 s while reconnecting" 0
fi
finish "FAIL: expected exit code 0 within 1 s" 1
