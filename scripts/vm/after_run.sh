#!/usr/bin/env bash
# Runs as root when hr-train.service's runner exits (ExecStopPost): copy the run's files to
# the bucket, then power the VM off, unless the runner was held or the VM is shutting down.
#
# systemd sets EXIT_CODE (how the runner ended) and EXIT_STATUS (its code or signal) for
# ExecStopPost, and hr-train.env sets PROJECT, BUCKET and TAG. The runner's codes are in
# dataset/run_parts.py: 0 done, 10 stopped, 11 held, 12 interrupted by SIGTERM.
#   exited 0 or 10, or any other code (a crash of the runner itself): final copy, power off,
#     so a finished or failed run does not keep the GPU billed.
#   exited 11: a marker or another runner held the run, so the VM was started to look at
#     it; it stays up (the watchdog powers it off after its stall limit).
#   exited 12, or ended by a signal: the VM is shutting down already; nothing is done.
set -uo pipefail

REPO="${HR_REPO:-/opt/hr/repo}"
# The copy runs as the service user; tests run it as themselves
read -r -a AS_USER <<< "${HR_AS_USER-runuser -u hrtrain --}"
EXIT_HELD=11
EXIT_INTERRUPTED=12

if [ "${EXIT_CODE:-}" != exited ]; then
  echo "runner ended by ${EXIT_CODE:-unknown} ${EXIT_STATUS:-}; the VM is shutting down"
  exit 0
fi
case "${EXIT_STATUS:-}" in
  "$EXIT_HELD") echo "runner held the run; the VM stays up"; exit 0 ;;
  "$EXIT_INTERRUPTED") echo "runner interrupted by SIGTERM; the VM is shutting down"; exit 0 ;;
esac

echo "runner exited ${EXIT_STATUS:-}; final copy, then power off"
if ! (cd "$REPO" && ${AS_USER[@]+"${AS_USER[@]}"} scripts/vm/upload.sh "$PROJECT" "$BUCKET" "$TAG" final); then
  echo "final copy incomplete; the files stay on the VM's disk" >&2
fi
systemctl poweroff
