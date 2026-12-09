# Model v2: compute and training settings

This document fixes, before any model v2 training run, where model v2 is trained, which arms are trained, with which settings, and how a run is carried out and recorded. The pairs are fixed in `docs/model-v2-pairs.md` and the noise in `docs/model-v2-noise.md`. How v2 is evaluated, which validation side selects checkpoints, and which checkpoint would be served are fixed in a separate evaluation document.

> **Note:** When this document was written on 2026-12-08, no model v2 training run had been made. The only training code run on model v2's pairs was the timing sample described below, which wrote no checkpoint. The merge of this document is the timestamp for the settings below.

## Facts this document rests on

### Timing on this machine

On 2026-12-08, at commit `6277e5a`, a scratch script timed training steps on the pairs of the second pair run (run manifest SHA-256 `e180643159cb06f66a56eb20a70ea1e3c8d7cb9de0560d22fc15817b7534ef79`). It used `dataset/train.py`'s own models, loss, optimizers, `train_epoch` and `validate`, with two data loader workers, on the `mixed` arm. The machine is an Apple M4 Pro with 14 CPU cores and 48 GiB of memory, running torch 2.14.1 on MPS (Metal Performance Shaders, Apple's GPU backend for torch). It is a laptop.

| Measurement | Batch size 8 | Batch size 16 |
|---|---|---|
| Seconds per training step, over 200 steps after 20 warm-up steps | 0.310 | 0.549 |
| MPS memory held by the driver after the steps | 2.06 GiB | 4.06 GiB |

Before the steps, `dataset.v2_pairs.verify` passed on the run's 350,884 listed files in 170 s, `train.py`'s path checks passed, and its dataset code indexed 135,040 training pairs and 11,160 validation pairs by file name in 2.1 s, without reading their audio. Fifty validation batches of 8 took 15.1 s, a figure that includes starting the data loader.

The figures below are projections from those 200 steps, not measurements of a full run. They assume the speed holds for days, which was not measured; a laptop may slow down as it heats.

| Projection for one arm (135,040 training pairs) | Batch size 8 | Batch size 16 |
|---|---|---|
| Training time per epoch | 87 min | 77 min |
| Training time for 100 epochs | about 145 h | about 129 h |

Validation over all 11,160 validation pairs adds about 7 minutes per epoch at batch size 8, from the 50-batch figure above.

### v1's training

The README and `docs/benchmarks.md` record that v1 was trained for 100 epochs in about 51 hours on an NVIDIA T4. Its corpus held 146,200 pairs, and `train.py` split them 90/10 at random (`docs/benchmarks.md`), which leaves 131,580 training pairs. The README's training command uses batch size 16; nothing records whether the run that made v1's checkpoint used it. v1's per-epoch time, its validation losses and its training log are not recorded. `checkpoints/train_config.json` on the author's machine records `epochs` 1 and `device` "mps", so it describes a one-epoch run on MPS, not that run. Dividing 51 hours by 100 epochs gives about 31 minutes per epoch on the T4, validation included. Against that, this machine's projected 77 minutes of training per epoch at batch size 16, plus about 7 minutes of validation, is about 2.5 to 2.7 times slower. The comparison is loose: v1's batch size, data loader settings, torch version and the rest of its machine are not recorded, and the training pair counts differ (131,580 against 135,040). `CONTRIBUTING.md` states that MPS is about six times slower than a T4, with no recorded source; it may describe another machine or torch version.

### Cloud options

The following were read from public pages on 2026-12-08. A figure marked "third party" was not found on the vendor's own page.

- **Google Colab.** The Colab FAQ (research.google.com/colaboratory/faq.html) states that notebooks "can run for at most 12 hours, depending on availability and your usage patterns", that higher plans offer background execution, that Pro+ supports continuous execution for up to 24 hours given enough compute units, that runtimes time out when idle, and that the GPU types available "vary over time". Plan prices and the compute units a T4 uses per hour appear only on third-party pages (about $9.99 per 100 units; about 1.2 units per hour on a T4). The runtime's disk size is not stated.
- **AWS EC2.** The EC2 quota documentation states that the quota "Running On-Demand G and VT instances" has a default of 0 (a limit counted in vCPUs) and is adjustable, so a T4 instance (g4dn) needs a quota increase first. The g4dn.xlarge on-demand price appears only on a third-party page (about $0.53 per hour).
- **Google Compute Engine.** A T4 price of $0.35 per GPU-hour appeared only in a search result attributed to Google's GPU pricing page, which did not load; the price of a machine to attach it to was not found. New projects have a GPU quota, and the page tells the reader to request an increase if needed.

Every cloud option would also need the 43 GB pair run uploaded, and the whole repository with its `.git` directory, because `dataset/train.py` records the git head and `dataset/v2_pairs.py` imports from `benchmark/`. A run of about 52 hours per arm (v1's 51 hours scaled by the number of training pairs, an inference) would span several Colab sessions.

## Where training runs

Model v2 is trained on the author's machine, the one timed above, on MPS. The speed was measured there, the verified pairs are already there, and no upload, quota request or fee is needed. The cost is time: the projections above come to about 11 to 12 days of continuous running for both arms at batch size 16, validation included. The cloud options are recorded above so that the choice can be revisited by amending this document if the local run does not hold its speed or cannot be kept running.

## What is trained

Both arms are trained, `synthetic` first and then `mixed`. The two-arm design of `docs/model-v2-pairs.md` only answers its question if both are trained. The order is the author's choice; nothing depends on it.

Both arms use the same settings, so that the pairs are the only difference between them:

| Setting | Value | Source |
|---|---|---|
| Epochs | 100 | v1's recorded epoch count |
| Batch size | 16 | the README's v1 command |
| Generator and discriminator learning rate | 2e-4 each | `train.py` defaults |
| Optimizer | AdamW, betas (0.5, 0.999) | `train.py` |
| Generator and discriminator | `OpGANGenerator(q=3)`, `OpGANDiscriminator(q=2)` | `train.py` |
| Loss | `OpGANLoss(lambda_temporal=10, lambda_spectral=5)` | `train.py` |
| Seed | 20261208, for both arms | this document |

The seed value is arbitrary. The same seed for both arms is meant to give both the same initial weights and, since both arms have 135,040 training pairs, the same order of pair indices. Whether a seeded run on MPS repeats exactly was not tested, so a repeated run is not assumed to reproduce the losses exactly.

## How a run is carried out

1. Training starts only after this document and the evaluation document are merged, and after the code changes listed below are merged.
2. The machine runs on mains power, with the lid open, and with `caffeinate -i -s` wrapping the training command so that it does not sleep.
3. Each arm is one run of `dataset/train.py` from the repository root, with `--pairs data/pairs_v2_2/<arm>/training`, the validation directory the evaluation document fixes, `--verify-root data/pairs_v2_2`, `--run-sha256 e180643159cb06f66a56eb20a70ea1e3c8d7cb9de0560d22fc15817b7534ef79`, the settings above, and a new `--checkpoint-dir data/training_runs/v2_<arm>_1`. Its log is written to `data/training_runs/v2_<arm>_1.log`.
4. If a run stops before its last epoch, it is resumed from its latest checkpoint into a new directory (`v2_<arm>_1_r1`, then `_r2`). The results document lists every part of each run, and the epochs each part covered. A resumed run starts its shuffling again from the seed, so its pair order differs from an uninterrupted run's.
5. `verify` checks the pairs once, when each run or resumed part starts. It does not check them during a run.

## Code changes needed before training

`dataset/train.py` as of commit `6277e5a` lacks three things this document relies on:

- **A checkpoint every epoch.** It saves a periodic checkpoint every 10 epochs only. At about 77 minutes per epoch, a stop just before a periodic save would lose nearly 10 epochs, about 13 hours of training. One checkpoint is about 18 MB, so a checkpoint every epoch takes about 1.8 GB per arm.
- **A per-epoch loss record.** It logs losses only every 10 epochs, and to the log only. The evaluation document needs every epoch's training and validation losses to select a checkpoint.
- **A seed option.** It does not seed torch, so model initialisation and shuffling differ on every run.

These are made in a separate code change, with tests, before any training run.

> **Note:** Added on 2026-12-09: `dataset/train.py` now makes the three changes. `--seed` seeds torch before the models are built and gives the training loader its own seeded generator; a resumed part seeds again from it, and no random state is saved in checkpoints. Every epoch is saved as `epoch_NNNN.pt`. After each epoch's checkpoint is saved, `history.jsonl` in the run's directory is rewritten with one line per epoch: the training and validation losses, the epoch's seconds, and the evaluation document's selection metric. Each checkpoint also holds its epoch's line. `best.pt` is chosen on that metric. A resumed part writes its own `history.jsonl` and may hold no `best.pt`, so the results document reads every part's record. Each checkpoint is fsynced before it takes its name; on macOS fsync does not ask the drive to flush its own cache, so a power loss can still lose recent checkpoints.

## Not decided here

- Which validation side selects each arm's checkpoints, and whether the best or the last checkpoint is the arm's result.
- How v2 is evaluated, on which recordings, and what result counts as an improvement over v1.
- Whether either arm's model is served. Serving a retrained model needs a new release and a change to the pinned checkpoint digest (ADR 007, ADR 008).
