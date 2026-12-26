#!/usr/bin/env bash
# Fetch the model v2 pair run from the bucket into data/pairs_v2_2 on the training VM.
#
# Usage (as the service user, from the repository root):
#     scripts/vm/fetch_pairs.sh PROJECT BUCKET
#
# Each tar is streamed from gs://BUCKET/pairs/ and extracted as it arrives, so the disk never
# holds a tar and its contents at once; its SHA-256 is taken on the way and must equal the one
# recorded when it was uploaded (scripts/vm/pairs_v2_2_tars.sha256). Everything lands in
# data/pairs_v2_2.partial first and takes the real name only after every check passed;
# dataset.v2_pairs.verify then checks every file against the run's own listing, which
# train.py does again at the start of every part.
set -euo pipefail

PROJECT="${1:?usage: fetch_pairs.sh PROJECT BUCKET}"
BUCKET="${2:?usage: fetch_pairs.sh PROJECT BUCKET}"
DEST="${HR_PAIRS:-data/pairs_v2_2}"
EXPECTED="${HR_TAR_HASHES:-scripts/vm/pairs_v2_2_tars.sha256}"
PARTIAL="$DEST.partial"

fail() { echo "fetch_pairs: $*" >&2; exit 1; }
sha256_of() {
  if command -v sha256sum > /dev/null; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1
}
# bsdtar stops reading at the end-of-archive marker and leaves the padding after it unread.
# Reading the rest keeps tee from writing into a closed pipe, which pipefail turns into a
# failed fetch, and tar's own status is the one returned.
extract() {
  local status=0
  tar -x -C "$PARTIAL" -f - || status=$?
  cat > /dev/null
  return "$status"
}

[ ! -e "$DEST" ] || fail "$DEST exists; refusing to replace it"
[ ! -e "$PARTIAL" ] || fail "$PARTIAL exists from an earlier attempt; remove it first"
[ -s "$EXPECTED" ] || fail "no tar hashes at $EXPECTED"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$PARTIAL"

for name in run.json files.sha256; do
  gcloud --project "$PROJECT" storage cp "gs://$BUCKET/pairs/$name" "$PARTIAL/$name"
done

while read -r expected tarball; do
  [ -n "$tarball" ] || continue
  mkfifo "$work/stream"
  sha256_of < "$work/stream" > "$work/actual" &
  hasher=$!
  echo "fetching $tarball"
  gcloud --project "$PROJECT" storage cat "gs://$BUCKET/pairs/$tarball" \
    | tee "$work/stream" | extract
  wait "$hasher"
  rm -f "$work/stream"
  actual="$(cat "$work/actual")"
  [ "$actual" = "$expected" ] || fail "$tarball has sha256 $actual, expected $expected"
  echo "$tarball matches its recorded sha256"
done < "$EXPECTED"

stray="$(find "$PARTIAL" \( -name '._*' -o -name '.DS_Store' \) -print -quit)"
[ -z "$stray" ] || fail "macOS metadata file in the pairs: $stray"
mv "$PARTIAL" "$DEST"
echo "pairs in $DEST"
