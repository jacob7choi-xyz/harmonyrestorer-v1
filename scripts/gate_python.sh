#!/usr/bin/env bash
# The single definition of a green Python gate, for backend, dataset, and benchmark.
#
# GitHub Actions invokes this script rather than restating the checks, so local runs and
# CI run the same checks; results can still differ, for example when an advisory is
# published between a local run and a CI run. Maintaining the list in two places
# produced a real failure: the secrets scan ran only in CI, so a scanner rejection was
# undetectable before pushing. Add a check here and both consumers get it.
#
# Usage: scripts/gate_python.sh
# The frontend gate is scripts/gate_frontend.sh.

set -euo pipefail

cd "$(dirname "$0")/.."

# Field names whose values are intentionally stored content digests. Closed on purpose:
# a new *_sha256 name does not inherit the exemption by matching a convention, it has to
# be added here and reviewed. Note what this is, and is not. It exempts a line whose key
# is one of these names and whose value is 64 lowercase hex characters. It does not
# verify that the value is a digest, so it is a trusted-field-name exemption rather than
# content verification. A high-entropy string under any other key still fails.
DIGEST_FIELDS='(sha256|canonical_sha256|checkpoint_sha256|corpus_sha256|decoded_pcm_sha256|document_sha256|protocol_sha256|degraded_sha256|opgan_checkpoint_sha256|uvr_model_sha256|uvr_vr_model_data_sha256|uvr_mdx_model_data_sha256)'
# md5 and sha1 values published by a source are exempted the same way, each only under
# its listed names and only at its own length: the MusicNet archive and metadata digests
# from its Zenodo record, and the md5 and sha1 the Internet Archive lists for each file in
# a frozen candidate universe.
MD5_FIELDS='(archive_md5|metadata_md5|md5)'
SHA1_FIELDS='(sha1)'
DIGEST_EXEMPTION="(\"${DIGEST_FIELDS}\": \"[0-9a-f]{64}\"|\"${MD5_FIELDS}\": \"[0-9a-f]{32}\"|\"${SHA1_FIELDS}\": \"[0-9a-f]{40}\")"
# Internet Archive Great 78 item identifiers in the listening study's frozen universe
# (benchmark/listening/manifests/universe_v1.json) end in a catalogue code such as
# gbia0168343a, which the scanner reads as a high-entropy string. This exempts a whole
# line only when its key is "identifier" and its value has that exact item shape. Any
# other value under "identifier", and any value under another key, is still scanned.
IDENTIFIER_EXEMPTION='^ *"identifier": "78_[a-z0-9_.-]+_gbia[0-9]{7}[a-z]",?$'
SECRETS_EXEMPTION="${DIGEST_EXEMPTION}|${IDENTIFIER_EXEMPTION}"

failed=()

run() {
  local label="$1"
  shift
  printf '\n=== %s ===\n' "$label"
  if "$@"; then
    return 0
  fi
  printf 'FAILED: %s\n' "$label"
  failed+=("$label")
  return 0
}

# The dependency population is proved before anything reads it, in two steps, because
# either alone is insufficient. `uv lock --check` proves the lock is current with
# pyproject.toml; `--frozen` alone would happily accept a stale lock. The sync check
# then proves the installed environment matches that lock.
run "lock is current with pyproject" uv lock --check
run "environment matches lock" uv sync --frozen --all-groups --all-extras --check

# Every subsequent tool runs with mutation forbidden. Bare `uv run` synchronises the
# environment by default, so the population proved above could otherwise be replaced
# part-way through the gate and the audit would describe a different set than the one
# that was checked.
UV_RUN=(uv run --frozen --no-sync)

# Recorded now, asserted at the end, so a mutation nothing else noticed still fails.
LOCK_DIGEST_BEFORE="$(shasum -a 256 uv.lock | cut -d" " -f1)"

run "format (ruff)" "${UV_RUN[@]}" ruff format --check backend/ dataset/ benchmark/ scripts/ ops/
run "lint (ruff)" "${UV_RUN[@]}" ruff check backend/ dataset/ benchmark/ scripts/ ops/
run "types (mypy)" "${UV_RUN[@]}" mypy backend/app/ ops/ benchmark/ dataset/
run "security (bandit)" "${UV_RUN[@]}" bandit -r backend/app/ ops/ -x ops/kill_switch/tests -q

# Dependency audit, with coverage asserted rather than assumed.
#
# GitHub Actions installs torch from the PyTorch CPU index, under a +cpu local version
# identifier (2.12.1+cpu when this check was written). A local version identifier does
# not exist on PyPI, so auditing the live environment made pip-audit report "could not
# be audited" for torch and exit zero anyway. CI had therefore never audited the largest
# runtime dependency while reporting a clean audit. That is the dependency-audit form
# of a silently shrinking denominator: coverage has to be explicit and fail closed.
#
# So the audit runs against a pinned list and then asserts nothing was skipped.
# Anything unauditable fails the gate instead of disappearing from the result. The
# population is the frozen lock rather than whatever happens to be installed: the
# "environment matches lock" check above is what makes this script audit the same
# dependency set locally and in CI.
#
# Advisory-version mapping, which is deliberately not called normalisation. PyTorch
# publishes its CPU build on a separate index under a local version identifier, so the
# deployed artifact is torch X.Y.Z+cpu while vulnerability databases key PyTorch
# advisories to upstream releases. No scanner indexes X.Y.Z+cpu, so the mapping has to
# happen somewhere; what matters is being clear about which identity each claim is about.
#
#   runtime artifact identity   torch==X.Y.Z+cpu
#   advisory lookup identity    torch==X.Y.Z
#
# The two are not interchangeable, and treating them as one caused a real defect: an
# earlier version rewrote the requirement and let pip-audit resolve it, which on Linux
# pulled the CUDA dependency closure of generic PyPI torch and audited a distribution
# that is not deployed. The audit now runs with --disable-pip so nothing is resolved and
# the mapping only affects which advisory record is consulted.
#
# Closed to torch alone. Any other package arriving with a local version identifier
# stays unmapped, is not represented in the report, and trips the coverage assertion,
# which is the intended outcome: a person decides whether upstream advisory data applies
# to that artifact.
ADVISORY_VERSION_MAPPED_PACKAGES="torch"
#
# Earlier waivers for PYSEC-2025-194 (torch) and PYSEC-2026-3447 (setuptools) were
# removed with the upgrade to torch 2.14.1, a release later than the 2.13.0 fix for the
# first, whose setuptools>=77.0.3 requirement allows releases later than the 83.0.0 fix
# for the second. Git history holds their reasoning. Every advisory pip-audit reports
# fails the gate except the one waived below, and that waiver reopens by itself when the
# assumptions it rests on stop holding.
#
# CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9, pillow, medium, published 2026-12-22. ImageMath's
# integer divide and modulo do not guard INT32_MIN divided by -1, which raises a hardware
# divide exception; a crafted TIFF can carry that value. The advisory covers <= 13.0.0
# and names no fixed release, and 13.0.0 was the newest release on PyPI when this was
# written, so there is nothing to upgrade to. pillow is not a direct dependency: it
# comes in through one chain, audio-separator to onnx2torch-py313 to torchvision to pillow.
#
# Waived on reachability: the flaw needs a caller of ImageMath. When this was written no
# tracked Python file named ImageMath, and no installed package outside Pillow's own PIL
# directory did either. The checks below repeat both searches on every run. They are
# tripwires on names, not proof: a package could reach ImageMath without spelling it,
# for example through getattr, and a search cannot see that.
WAIVED_PILLOW_ADVISORY="CVE-2026-137940"
WAIVED_PILLOW_PACKAGE="pillow"
WAIVED_PILLOW_VERSION="13.0.0"

# A waiver reasoned about one version says nothing about another, so any change to the
# waived package's version reopens the finding rather than inheriting the exception.
assert_waived_version() {
  local advisory="$1" package="$2" expected="$3" req="$4" actual
  actual="$(sed -nE "s/^${package}==([^ ]+)\$/\\1/p" "$req")"
  if [ "$actual" != "$expected" ]; then
    printf '%s is %s, but %s is waived only for %s. Re-establish applicability.\n' \
      "$package" "${actual:-absent}" "$advisory" "$expected"
    return 1
  fi
}

# grep and git grep exit 0 on a match and 1 on none. Any other status is a search that
# failed, such as an unreadable file, and it fails the waiver: treating it as no match
# would let a broken search keep the exception open.
imagemath_search_outcome() {
  local status="$1" where="$2"
  case "$status" in
    0)
      printf '%s now names ImageMath, so the basis for %s no longer holds.\n' \
        "$where" "$WAIVED_PILLOW_ADVISORY"
      return 1
      ;;
    1) return 0 ;;
    *)
      printf '%s could not be searched (exit %s), so the basis for %s is unchecked.\n' \
        "$where" "$status" "$WAIVED_PILLOW_ADVISORY"
      return 1
      ;;
  esac
}

# Searches one install directory, leaving out only Pillow's own top-level PIL package. A
# directory named PIL anywhere else is searched. A directory that is not there fails,
# since a search of nothing would otherwise read as finding nothing. The glob does not
# list dot-entries, which hold no importable package.
assert_install_dir_unreferenced() {
  local site_packages="$1" status=0 entry count=0
  local entries=()
  if [ ! -d "$site_packages" ]; then
    printf '%s %s does not exist and could not be searched, so the basis for %s is unchecked.\n' \
      "site-packages" "$site_packages" "$WAIVED_PILLOW_ADVISORY"
    return 1
  fi
  for entry in "$site_packages"/*; do
    [ "$entry" = "$site_packages/PIL" ] && continue
    entries+=("$entry")
    count=$((count + 1))
  done
  # With no operand, grep -r would search the current directory instead, so a directory
  # holding only PIL is reported as having no reference rather than passed to grep.
  if [ "$count" -eq 0 ]; then
    return 0
  fi
  grep -rq --include='*.py' 'ImageMath' -- "${entries[@]}" || status=$?
  imagemath_search_outcome "$status" "an installed package outside PIL" || return 1
}

# The reachability tripwire, over tracked source and every install directory given. Its
# test file is excluded because it has to name ImageMath to plant references.
assert_imagemath_unreferenced() {
  local status=0 site_packages
  if [ "$#" -eq 0 ]; then
    printf 'no install directory was given, so the basis for %s is unchecked.\n' \
      "$WAIVED_PILLOW_ADVISORY"
    return 1
  fi
  git grep -q 'ImageMath' -- '*.py' ':!scripts/tests/test_gate_advisory_waiver.py' \
    || status=$?
  imagemath_search_outcome "$status" "tracked source" || return 1
  for site_packages in "$@"; do
    assert_install_dir_unreferenced "$site_packages" || return 1
  done
}
# End of advisory waivers.

AUDIT_REQ="$(mktemp)"
AUDIT_JSON="$(mktemp)"
# One script-level cleanup. A RETURN trap would not be function-local: it fires again
# when later functions return, where its temp-file variable is out of scope.
trap 'rm -f "$AUDIT_REQ" "$AUDIT_JSON"' EXIT

audit_dependencies() {
  local req="$AUDIT_REQ" skipped normalise purelib platlib
  # Only torch is mapped from its runtime identity to its advisory identity.
  normalise="s/^(${ADVISORY_VERSION_MAPPED_PACKAGES})==([^+]+)\\+[A-Za-z0-9._]+\$/\\1==\\2/"

  # Drop the local project, which exists on no index and can never be audited.
  # run calls this function inside if, where errexit is off, so a failed stage of this
  # pipeline must return explicitly. pipefail makes any stage's failure the pipeline's.
  uv pip freeze | grep -vE '^(-e |harmonyrestorer([=<>@ ]|$))' | sed -E "$normalise" >"$req" \
    || return 1

  # Both install directories are searched. They are one directory in the environments
  # checked so far, but nothing guarantees that on every platform.
  purelib="$("${UV_RUN[@]}" python -c \
    'import sysconfig; print(sysconfig.get_paths()["purelib"])')" || return 1
  platlib="$("${UV_RUN[@]}" python -c \
    'import sysconfig; print(sysconfig.get_paths()["platlib"])')" || return 1
  assert_waived_version \
    "$WAIVED_PILLOW_ADVISORY" "$WAIVED_PILLOW_PACKAGE" "$WAIVED_PILLOW_VERSION" "$req" \
    || return 1
  assert_imagemath_unreferenced "$purelib" "$platlib" || return 1

  # --disable-pip alongside --no-deps is what actually prevents resolution. --no-deps
  # by itself still let the pip-backed collector expand the dependency closure, which is
  # how a fabricated base-version torch requirement dragged 19 CUDA packages into the
  # report on Linux while passing on macOS, where that closure happened to be a subset
  # of what was already installed.
  "${UV_RUN[@]}" pip-audit --requirement "$req" --no-deps --disable-pip --format json \
    --ignore-vuln "$WAIVED_PILLOW_ADVISORY" >"$AUDIT_JSON" || return 1

  # Coverage is asserted by identity, not by absence of complaint. Checking only for
  # skip_reason would miss a package pip-audit drops from its report entirely, since a
  # dropped package leaves no entry to inspect. Extracted to Python because the check
  # canonicalises names, which is more than shell should carry, and because it is
  # unit-testable there.
  "${UV_RUN[@]}" python scripts/audit_dependencies.py \
    --requirements "$req" \
    --report "$AUDIT_JSON" || return 1
}

run "dependency audit (pip-audit, coverage asserted)" audit_dependencies

run "backend tests" \
  "${UV_RUN[@]}" pytest backend/tests/ -v --tb=short --cov=backend/app --cov-fail-under=80
run "dataset tests" "${UV_RUN[@]}" pytest dataset/tests/ -v --tb=short
run "benchmark tests" "${UV_RUN[@]}" pytest benchmark/tests/ -v --tb=short
run "gate policy tests" "${UV_RUN[@]}" pytest scripts/tests/ -v --tb=short
run "ops tests" "${UV_RUN[@]}" pytest ops/kill_switch/tests/ -v --tb=short

scan_secrets() {
  # Null-delimited so a tracked filename containing whitespace is scanned rather than
  # split into fragments that silently match nothing. xargs exits non-zero if any
  # invocation reports a finding.
  git ls-files -z | xargs -0 "${UV_RUN[@]}" detect-secrets-hook --exclude-lines "$SECRETS_EXEMPTION"
}

run "secrets scan (detect-secrets)" scan_secrets

# The population proved at the start must be the population that was audited.
if [ "$(shasum -a 256 uv.lock | cut -d" " -f1)" != "$LOCK_DIGEST_BEFORE" ]; then
  printf '\nuv.lock changed while the gate was running; the audited population is not the proved one\n'
  failed+=("dependency population immutability")
fi

printf '\n'
if [ ${#failed[@]} -gt 0 ]; then
  printf 'GATE FAILED (%d): %s\n' "${#failed[@]}" "${failed[*]}"
  exit 1
fi
printf 'GATE PASSED\n'
