# Contributing to HarmonyRestorer

## Prerequisites

- [uv](https://github.com/astral-sh/uv), which installs the locked Python dependencies from `uv.lock`
- Python 3.11, the version in `.python-version`
- Node.js `^20.19.0` or `>=22.12.0`, the range the installed Vite declares (CI uses Node 22)
- Docker (optional, for full stack)

## Setup

### Backend

```bash
# Install every dependency group and extra, the environment the quality gate checks
uv sync --all-groups --all-extras

# The trained OpGAN checkpoint, from its GitHub release, checked against its recorded digest
uv run python scripts/fetch_checkpoint.py

# Run dev server
cd backend && uv run uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm ci
npm run dev    # Dev server on :3000
```

### Docker (full stack)

```bash
# The backend image copies the checkpoint when it is built
uv run python scripts/fetch_checkpoint.py
docker compose up --build
```

## Quality Gate

All checks must pass before submitting a PR. Python checks for `backend/`, `dataset/` and `benchmark/`, the same script CI runs (from the repo root):

```bash
scripts/gate_python.sh
```

Auto-fix formatting and lint findings:

```bash
uv run ruff format backend/ dataset/ benchmark/ scripts/
uv run ruff check --fix backend/ dataset/ benchmark/ scripts/
```

Frontend checks, the same script CI runs (from the repo root, after `npm ci` in `frontend/`):

```bash
scripts/gate_frontend.sh
```

## Dataset Pipeline (for OpGAN training)

The dataset pipeline downloads public domain classical recordings, preprocesses them, and generates noisy/clean training pairs. You need ~40 GB of free disk space.

### 1. Install dataset dependencies

```bash
# The backend setup above already installs the dataset extra; this is the same command
uv sync --all-groups --all-extras
```

### 2. Download source audio

Downloads FLAC recordings from the Musopen collection on Internet Archive (145 tracks, ~7 GB):

```bash
uv run python -m dataset.acquire --output data/raw/ --max-tracks 200 --formats .flac
```

Useful flags:
- `--formats .flac`: Only download FLAC files (skip MP3/OGG duplicates)
- `--exclude goldberg bach`: Skip files matching keywords (case-insensitive)
- `--max-tracks 50`: Limit download count (useful for testing)

### 3. Preprocess to training frames

Resamples to 16 kHz mono and slices into 2-second frames, discarding silence:

```bash
uv run python -m dataset.preprocess data/raw/ --output data/frames/
```

### 4. Generate noisy/clean pairs

Applies synthetic analog degradation (tape hiss, vinyl crackle, mains hum, HF rolloff, tape saturation) to create 5 noisy variants per clean frame:

```bash
uv run python -m dataset.generate_pairs data/frames/ --output data/pairs/ --seed 42
```

- `--seed 42` makes the noise generation deterministic and reproducible
- `--variants 10` increases variants per frame (default: 5)
- `--snr-min 5.0 --snr-max 30.0` controls noise intensity range

### 5. Train the OpGAN

Requires a CUDA GPU for practical training times. A Tesla T4 (15 GB VRAM) works well:

```bash
uv run python -m dataset.train --pairs data/pairs/ --checkpoint-dir data/training_runs/opgan_1 \
    --epochs 100 --batch-size 16
```

Training features:
- CUDA mixed precision (float16) enabled automatically on CUDA GPUs
- Checkpoints saved to the new directory named by `--checkpoint-dir`: one every epoch (`epoch_0001.pt` onward), `best.pt` and `final.pt`. `best.pt` is the epoch with the lowest validation selection metric, 10 times the temporal L1 loss plus 5 times the spectral loss. An existing directory is refused, so a run never replaces a checkpoint on disk, such as the served `checkpoints/final.pt`.
- Every epoch's training and validation losses and its selection metric written to `history.jsonl` in the run's directory, one line per epoch
- Resume from the latest epoch's checkpoint into another new directory: `--resume data/training_runs/opgan_1/epoch_0042.pt --checkpoint-dir data/training_runs/opgan_1_r1`. `best.pt` may be an earlier epoch, so resuming from it would train the later epochs again. A resumed run writes its own `history.jsonl`. Resume with the same pairs, validation directory and seed: the checkpoint records them, and a resume that differs is refused.
- `--seed` seeds model initialisation and the order of the training pairs; without it a run is unseeded
- Training config saved to `train_config.json` in the run's directory

MPS (Apple Silicon) works but is ~6x slower than a T4. CPU is not practical.

## Project Structure

```
backend/app/           # FastAPI backend
  routes/              # API endpoints
  services/            # Business logic (denoiser, job manager)
  models/              # OpGAN model, Self-ONN layers, chunking
frontend/src/          # React/TypeScript frontend
dataset/               # Training data pipeline & evaluation
  acquire.py           # Download from Internet Archive
  preprocess.py        # Resample, normalize, slice to frames
  noise.py             # Analog noise synthesis
  generate_pairs.py    # Create noisy/clean training pairs
  torch_dataset.py     # PyTorch Dataset for training
  train.py             # OpGAN training loop
  infer.py             # OpGAN batch inference
  infer_uvr.py         # UVR batch inference
  evaluate.py          # SDR/PESQ/STOI evaluation
data/                  # Generated data (gitignored)
  raw/                 # Downloaded source audio
  frames/              # Preprocessed 2s frames
  pairs/               # Noisy/clean training pairs
    clean/             # Clean reference frames
    noisy/             # Degraded variants
    metadata/          # Degradation params per variant (JSON)
checkpoints/           # Model checkpoints (gitignored)
```

## Code Standards

- **Python**: Ruff formatter and linter, mypy type checker
- **TypeScript**: ESLint, strict mode
- **Line length**: 100
- **Type hints**: Required on all public functions
- **Docstrings**: Google style, required on all public classes and functions
- **Logging**: Use `%s` formatting (not f-strings), include context (IDs, paths, counts)
- **No hardcoded values**: Use `config.py` for settings
- **No functions over 50 lines**

## Running Tests

```bash
# Backend tests
cd backend && uv run pytest -v

# Dataset tests (run from project root)
cd .. && uv run pytest dataset/tests/ -v

# Frontend tests
cd frontend && npm run test

# Single backend test
cd backend && uv run pytest tests/test_health.py::test_health_includes_job_counts -v

# Backend with coverage
cd backend && uv run pytest --cov=app --cov-report=html -v
```

## Security Rules

These are enforced and tested:

- Max file size: 50 MB
- Max audio duration: 10 minutes
- Allowed extensions: .wav, .mp3, .flac, .ogg, .m4a, .aac
- Filenames stored as UUIDs (never trust client input)
- Path traversal prevention on all file operations
- Rate limiting: 10 uploads a minute per client by default, where a client is its IPv4 address or the /64 block of its IPv6 address
- No stack traces in error responses
- Credentials via environment variables only
