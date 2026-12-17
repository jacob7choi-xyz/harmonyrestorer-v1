#!/usr/bin/env bash
# Copy a model v2 run's files from the training VM to its bucket, each object once.
#
# Usage (as the service user, from the repository root):
#     scripts/vm/upload.sh PROJECT BUCKET TAG          # during the run (every few minutes)
#     scripts/vm/upload.sh PROJECT BUCKET TAG final    # once the run has ended
#
# During the run only files that are complete once they have their name are copied: each
# epoch_NNNN.pt (train.py renames it into place) and train_config.json. history.jsonl and
# best.pt are rewritten as a part goes on, so they, final.pt, the part logs and the runner's
# markers are copied by the final pass. Objects are never overwritten (--no-clobber, and the
# VM's account may only create objects). A copied file is recorded, so it is not sent again;
# a failed copy is not recorded and is tried again on the next pass.
set -euo pipefail

PROJECT="${1:?usage: upload.sh PROJECT BUCKET TAG [final]}"
BUCKET="${2:?usage: upload.sh PROJECT BUCKET TAG [final]}"
TAG="${3:?usage: upload.sh PROJECT BUCKET TAG [final]}"
MODE="${4:-during}"
RUNS="${HR_RUNS:-data/training_runs}"
STATE="$RUNS/.uploaded_$TAG"

[[ "$TAG" =~ ^[a-z0-9]+$ ]] || { echo "tag must be lowercase letters and digits" >&2; exit 2; }
case "$MODE" in during | final) ;; *) echo "mode must be final or omitted" >&2; exit 2 ;; esac
[ -d "$RUNS" ] || exit 0

# One pass at a time: the timer's pass and the final pass must not send a file twice
exec 9>> "$STATE.lock"
flock 9
touch "$STATE"

candidates() {
  local arm base part name
  for arm in synthetic mixed; do
    base="v2_${arm}_${TAG}"
    for part in "$RUNS/$base" "$RUNS/${base}"_r*; do
      [[ -d "$part" && "$(basename "$part")" =~ ^${base}(_r[1-9][0-9]*)?$ ]] || continue
      for name in "$part"/epoch_[0-9][0-9][0-9][0-9].pt "$part/train_config.json"; do
        [ -f "$name" ] && echo "$name"
      done
      if [ "$MODE" = final ]; then
        for name in history.jsonl best.pt final.pt; do
          [ -f "$part/$name" ] && echo "$part/$name"
        done
        [ -f "$part.log" ] && echo "$part.log"
      fi
    done
  done
  if [ "$MODE" = final ]; then
    for name in "$RUNS/runner_$TAG".{done,stopped}; do
      [ -f "$name" ] && echo "$name"
    done
  fi
  return 0
}

failed=0
while IFS= read -r file; do
  relative="${file#"$RUNS"/}"
  grep -qxF "$relative" "$STATE" && continue
  if gcloud --project "$PROJECT" storage cp --no-clobber "$file" "gs://$BUCKET/runs/$relative"; then
    echo "$relative" >> "$STATE"
  else
    echo "copy failed, tried again on the next pass: $relative" >&2
    failed=1
  fi
done < <(candidates)
exit "$failed"
