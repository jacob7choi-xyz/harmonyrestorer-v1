#!/usr/bin/env bash
# Set up the training VM for a model v2 run, after the repository was cloned from its
# verified git bundle into /opt/hr/repo (docs/model-v2-gcp-run.md, step 5).
#
# Usage (as root):
#     bash /opt/hr/repo/scripts/vm/setup.sh PROJECT BUCKET TAG EPOCHS
#
# Installs packages, uv (checksum pinned), the locked environment and the hash-pinned CUDA
# torch wheels, checks the GPU from torch, fetches the pairs, and installs the systemd units
# without starting them. Stops at the first failed step (set -euo pipefail).
set -euo pipefail

PROJECT="${1:?usage: setup.sh PROJECT BUCKET TAG EPOCHS}"
BUCKET="${2:?usage: setup.sh PROJECT BUCKET TAG EPOCHS}"
TAG="${3:?usage: setup.sh PROJECT BUCKET TAG EPOCHS}"
EPOCHS="${4:?usage: setup.sh PROJECT BUCKET TAG EPOCHS}"
HR=/opt/hr
REPO="$HR/repo"
SERVICE_USER=hrtrain
UV_VERSION="0.12.23"
# The same uv version and Linux x86_64 checksum as .github/workflows/ci.yml
UV_SHA256="9167d72b3319674b6303c4cbe071854bba13ebdf3d76b1a7cbdc175471fb66d6"  # pragma: allowlist secret
TORCH_BUILD="2.14.1+cu126"
STALL_SECONDS=10800

fail() { echo "setup: $*" >&2; exit 1; }
as_user() { runuser -u "$SERVICE_USER" -- "$@"; }

[ "$(id -u)" -eq 0 ] || fail "run as root"
[[ "$TAG" =~ ^[a-z0-9]+$ ]] || fail "tag must be lowercase letters and digits"
[[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || fail "epochs must be a positive whole number"
cd "$REPO"
[ -z "$(as_user git status --porcelain)" ] || fail "$REPO has changes"
echo "== code at $(as_user git rev-parse HEAD)"

echo "== GPU and driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

echo "== no automatic package upgrades while the run lasts (a new kernel can drop the driver)"
systemctl disable --now unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer

echo "== system packages (Ubuntu's signed repositories; build-essential compiles diffq)"
apt-get update -q
DEBIAN_FRONTEND=noninteractive apt-get install -y -q git libsndfile1 build-essential

echo "== uv $UV_VERSION, checked against its pinned sha256"
as_user curl -fsSL -o "$HR/uv.tar.gz" \
  "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz"
echo "$UV_SHA256  $HR/uv.tar.gz" | sha256sum -c -
as_user tar -xzf "$HR/uv.tar.gz" -C "$HR"
UV="$HR/uv-x86_64-unknown-linux-gnu/uv"

echo "== locked environment, then the CUDA torch build over the lock's CPU build"
as_user "$UV" sync --frozen --all-groups --all-extras --python 3.11
# --no-config: pyproject's constraint-dependencies would otherwise reach this install and
# break --require-hashes. --no-deps keeps every other package at its locked version.
as_user "$UV" pip install --no-config --python .venv/bin/python --no-deps --require-hashes \
  --index-url https://download.pytorch.org/whl/cu126 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match \
  -r scripts/vm/torch_cu126_hashed.txt
as_user .venv/bin/python -I -c "
import torch
assert torch.__version__ == '$TORCH_BUILD', torch.__version__
assert torch.cuda.is_available(), 'CUDA is not available'
x = torch.randn(1024, 1024, device='cuda', dtype=torch.float16)
assert torch.isfinite(x @ x).all()
print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))
"
[ -z "$(as_user git status --porcelain --untracked-files=no)" ] || fail "setup changed tracked files"

echo "== pairs"
as_user mkdir -p data/training_runs
as_user scripts/vm/fetch_pairs.sh "$PROJECT" "$BUCKET"

echo "== systemd units (enabled, not started)"
printf 'PROJECT=%s\nBUCKET=%s\nTAG=%s\nEPOCHS=%s\nSTALL_SECONDS=%s\n' \
  "$PROJECT" "$BUCKET" "$TAG" "$EPOCHS" "$STALL_SECONDS" > /etc/hr-train.env
chmod 0644 /etc/hr-train.env
install -m 0644 scripts/vm/hr-train.service scripts/vm/hr-upload.service \
  scripts/vm/hr-upload.timer scripts/vm/hr-watchdog.service scripts/vm/hr-watchdog.timer \
  /etc/systemd/system/
systemd-analyze verify /etc/systemd/system/hr-train.service \
  /etc/systemd/system/hr-upload.service /etc/systemd/system/hr-watchdog.service
systemctl daemon-reload
systemctl enable hr-train.service hr-upload.timer hr-watchdog.timer
echo "== setup done; start with: systemctl start hr-train.service hr-upload.timer hr-watchdog.timer"
