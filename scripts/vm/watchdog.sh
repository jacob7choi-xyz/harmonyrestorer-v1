#!/usr/bin/env bash
# Runs as root from hr-watchdog.timer: power the VM off when its run has made no progress
# for STALL_SECONDS (hr-train.env), so a hung run does not keep the GPU billed. Stopping
# keeps the disk; the next start resumes from the newest checkpoint.
set -uo pipefail

REPO="${HR_REPO:-/opt/hr/repo}"
PYTHON="${HR_PYTHON:-/usr/bin/python3}"
EXIT_STALLED=3

"$PYTHON" -I "$REPO/scripts/vm/watchdog.py" \
  "$REPO/data/training_runs" "$TAG" "${STALL_SECONDS:-10800}"
status=$?
if [ "$status" -eq "$EXIT_STALLED" ]; then
  echo "run $TAG stalled; powering off"
  systemctl poweroff
elif [ "$status" -ne 0 ]; then
  echo "watchdog check failed with $status; not powering off" >&2
  exit "$status"
fi
