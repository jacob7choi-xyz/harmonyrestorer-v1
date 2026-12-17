# Model v2: compute and training settings

This document fixes, before any model v2 training run, where model v2 is trained, which arms are trained, with which settings, and how a run is carried out and recorded. The pairs are fixed in `docs/model-v2-pairs.md` and the noise in `docs/model-v2-noise.md`. How v2 is evaluated, which validation side selects checkpoints, and which checkpoint would be served are fixed in a separate evaluation document.

> **Note:** When this document was written on 2026-12-08, no model v2 training run had been made. The only training code run on model v2's pairs was the timing sample described below, which wrote no checkpoint. The merge of this document is the timestamp for the settings below.

> **Note:** Amended on 2026-12-16: model v2 is to be trained on a Compute Engine VM with one NVIDIA T4, not on the author's machine. The measurements behind the change are in "The local run" and "Timing on a T4" below, and the change itself is in dated notes under "Where training runs" and "How a run is carried out". The settings are unchanged.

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

### The local run

> **Note:** Added on 2026-12-16.

On 2026-12-09 the `synthetic` arm was started on this machine as `v2_synthetic_1`, at commit `f049fb5`, with the settings below and the validation directory `data/pairs_v2_2/mixed/validation`. Its `train_config.json` records `device` "mps" and `mixed_precision` false. Its `history.jsonl` records three epochs, where each epoch's seconds run from the start of training to the end of validation:

| Epoch | Seconds | Selection metric |
|---|---|---|
| 1 | 4,082 | 0.2176 |
| 2 | 4,085 | 0.1917 |
| 3 | 4,110 | 0.2003 |

That is about 68 minutes per epoch, validation included, against the projection above of about 84 minutes (77 of training at batch size 16 and about 7 of validation, a figure measured at batch size 8). At that speed both arms would take about 9.5 days of continuous running. The run was stopped by hand during epoch 4; its log ends in a `KeyboardInterrupt`. Its directory on the author's machine holds `epoch_0001.pt` to `epoch_0003.pt` and a `best.pt` from epoch 2.

### v1's training

The README and `docs/benchmarks.md` record that v1 was trained for 100 epochs in about 51 hours on an NVIDIA T4. Its corpus held 146,200 pairs, and `train.py` split them 90/10 at random (`docs/benchmarks.md`), which leaves 131,580 training pairs. The README's training command uses batch size 16; nothing records whether the run that made v1's checkpoint used it. v1's per-epoch time, its validation losses and its training log are not recorded. `checkpoints/train_config.json` on the author's machine records `epochs` 1 and `device` "mps", so it describes a one-epoch run on MPS, not that run. Dividing 51 hours by 100 epochs gives about 31 minutes per epoch on the T4, validation included. Against that, this machine's projected 77 minutes of training per epoch at batch size 16, plus about 7 minutes of validation, is about 2.5 to 2.7 times slower. The comparison is loose: v1's batch size, data loader settings, torch version and the rest of its machine are not recorded, and the training pair counts differ (131,580 against 135,040). `CONTRIBUTING.md` states that MPS is about six times slower than a T4, with no recorded source; it may describe another machine or torch version.

### Cloud options

The following were read from public pages on 2026-12-08. A figure marked "third party" was not found on the vendor's own page.

- **Google Colab.** The Colab FAQ (research.google.com/colaboratory/faq.html) states that notebooks "can run for at most 12 hours, depending on availability and your usage patterns", that higher plans offer background execution, that Pro+ supports continuous execution for up to 24 hours given enough compute units, that runtimes time out when idle, and that the GPU types available "vary over time". Plan prices and the compute units a T4 uses per hour appear only on third-party pages (about $9.99 per 100 units; about 1.2 units per hour on a T4). The runtime's disk size is not stated.
- **AWS EC2.** The EC2 quota documentation states that the quota "Running On-Demand G and VT instances" has a default of 0 (a limit counted in vCPUs) and is adjustable, so a T4 instance (g4dn) needs a quota increase first. The g4dn.xlarge on-demand price appears only on a third-party page (about $0.53 per hour).
- **Google Compute Engine.** A T4 price of $0.35 per GPU-hour appeared only in a search result attributed to Google's GPU pricing page, which did not load; the price of a machine to attach it to was not found. New projects have a GPU quota, and the page tells the reader to request an increase if needed.

Every cloud option would also need the 43 GB pair run uploaded, and the whole repository with its `.git` directory, because `dataset/train.py` records the git head and `dataset/v2_pairs.py` imports from `benchmark/`. A run of about 52 hours per arm (v1's 51 hours scaled by the number of training pairs, an inference) would span several Colab sessions.

> **Note:** Added on 2026-12-16: the following us-central1 on-demand prices were read on 2026-12-15. Google's accelerator pricing page (cloud.google.com/products/compute/pricing/accelerator-optimized) lists a T4 attached to a VM at $0.35 per hour, in addition to the VM's machine type. Google's disk pricing page (cloud.google.com/compute/disks-image-pricing) lists balanced persistent disk at $0.000136986 per GiB-hour. The n1-standard-8 machine type (8 vCPUs) the T4 was attached to for the timing below costs $0.38 per hour according to a third-party page (gcloud-compute.com); Google's own page for it did not load, so that price is not confirmed by Google. This project's GPU quota (GPUS_ALL_REGIONS) was raised from 0 to 1 on 2026-12-15, and a request for 2 was refused the same day, so one T4 can run at a time.

### Timing on a T4

> **Note:** Added on 2026-12-16.

On 2026-12-15, at commit `9a9ba84`, a scratch script timed training steps on a Compute Engine VM in zone us-central1-c: machine type n1-standard-8, one NVIDIA T4 (14.56 GiB of memory as torch reports it), the Deep Learning VM image family `common-cu129-ubuntu-2204-nvidia-580` with driver 580.196.07, and a 100 GB balanced persistent disk. It ran Python 3.11.17 and torch 2.14.1+cu126 (CUDA runtime 12.6, cuDNN 91002), installed from `uv.lock` plus a hash-pinned list of torch's CUDA 12.6 wheels. As in the timing on the author's machine, it used `dataset/train.py`'s own models, loss, optimizers, `train_epoch` and `validate`, with two data loader workers and batch size 16. On CUDA, `train.py` turns on float16 autocast and a gradient scaler, which it does not do on MPS.

The data was a seeded subset of the `mixed` arm's pairs, copied to the VM's disk and checked against SHA-256 sums: 800 clean frames with their 4,000 training pairs, and 200 clean frames with their 1,000 validation pairs. The page cache was dropped before the run.

| Measurement | Batch size 16 |
|---|---|
| Seconds per training step, over 200 steps after 20 warm-up steps | 0.176 |
| Share of those 200 steps spent waiting for the data loader | 0.26% |
| Seconds per validation batch, over 50 batches | 0.075 |
| Peak GPU memory allocated | 1.76 GiB |

The returned losses were finite for the warm-up steps, the timed steps and validation. `train.py`'s gradient monitor found a non-finite generator gradient norm in 7 of the 20 warm-up steps and in none of the 200 timed steps. The gradient scaler's scale fell at 8 of its 220 updates, from its starting value of 65,536 to 256. That pattern fits the scaler lowering its scale until float16 gradients stop overflowing, which is how it is designed to work; this is an inference, and the 220 steps do not show how often it happens over a full run.

The figures below are projections from those steps, not measurements of a full run. They do not count starting the data loaders, saving checkpoints or running `verify`. The timing read 3,520 of the subset's training pairs; a full epoch reads 135,040. Whether disk reads keep up over a full epoch was not measured, nor whether the speed holds for days.

| Projection for one arm (8,440 training steps and 698 validation batches per epoch) | Batch size 16 |
|---|---|
| Time per epoch, validation included | about 25.6 min |
| Time for 100 epochs | about 43 h |

Both arms in turn come to about 85 hours, about 3.6 days. Against the local run's measured 68 minutes per epoch that is about 2.7 times faster; per training step, 0.549 s on MPS against 0.176 s on the T4 is about 3.1 times faster. At the prices above, 85 hours of the VM and the T4 cost about $62, before disk, storage and network charges and before any time spent on setup, checks or restarts.

## Where training runs

Model v2 is trained on the author's machine, the one timed above, on MPS. The speed was measured there, the verified pairs are already there, and no upload, quota request or fee is needed. The cost is time: the projections above come to about 11 to 12 days of continuous running for both arms at batch size 16, validation included. The cloud options are recorded above so that the choice can be revisited by amending this document if the local run does not hold its speed or cannot be kept running.

> **Note:** Amended on 2026-12-16: model v2 is to be trained on one on-demand Compute Engine VM in us-central1 with machine type n1-standard-8 and one T4, not on the author's machine. The local run was stopped by hand during its fourth epoch, and the T4 projection for both arms is about 3.6 days against about 9.5 days at the local run's measured speed. With a quota of one GPU, the arms run one after the other on the same VM type. The VM's environment is `uv.lock` plus the hash-pinned CUDA 12.6 torch wheels used in the T4 timing; that wheel list and the VM setup script are not in the repository as of this amendment. The code is a git bundle of a pinned commit, so `train.py` can record its git head; the pair run is uploaded and `verify` checks it on the VM. The local run's three epochs are kept as a stopped trial: they are not continued and not reported as part of the `synthetic` arm. That arm starts again from epoch 1 on the T4, so that both arms run on the same VM type with the same numerics (float16 autocast is on only on CUDA).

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

> **Note:** Added on 2026-12-16: whether a seeded run on CUDA with float16 autocast repeats exactly was not tested either, and the same assumption holds on the T4.

## How a run is carried out

1. Training starts only after this document and the evaluation document are merged, and after the code changes listed below are merged.
2. The machine runs on mains power, with the lid open, and with `caffeinate -i -s` wrapping the training command so that it does not sleep.
3. Each arm is one run of `dataset/train.py` from the repository root, with `--pairs data/pairs_v2_2/<arm>/training`, the validation directory the evaluation document fixes, `--verify-root data/pairs_v2_2`, `--run-sha256 e180643159cb06f66a56eb20a70ea1e3c8d7cb9de0560d22fc15817b7534ef79`, the settings above, and a new `--checkpoint-dir data/training_runs/v2_<arm>_1`. Its log is written to `data/training_runs/v2_<arm>_1.log`.
4. If a run stops before its last epoch, it is resumed from its latest checkpoint into a new directory (`v2_<arm>_1_r1`, then `_r2`). The results document lists every part of each run, and the epochs each part covered. A resumed run starts its shuffling again from the seed, so its pair order differs from an uninterrupted run's.
5. `verify` checks the pairs once, when each run or resumed part starts. It does not check them during a run.

> **Note:** Amended on 2026-12-16 for the Compute Engine VM: step 2 no longer applies. In its place, training runs on the VM as a service that starts when the VM boots, so that if the VM is restarted, for example after host maintenance, training continues; each such start is a resumed part under step 4, from the latest checkpoint into a new `_rN` directory. A restart before the first checkpoint is saved starts that run again from epoch 1. Steps 1, 3, 4 and 5 apply as written, with the paths inside the VM's copy of the repository and with one change to the names: because `v2_synthetic_1` is the stopped local run, the T4 runs end in `_2` for both arms (`v2_synthetic_2`, `v2_mixed_2`, their logs `v2_<arm>_2.log`, and resumed parts `v2_<arm>_2_r1`, then `_r2`). Creating the VM, uploading the pairs, copying checkpoints off the VM and deleting the VM afterwards are not fixed in this document.

> **Note:** Added on 2026-12-16: three changes to `dataset/train.py` bear on steps 4 and 5. First, step 4's last sentence no longer holds: each epoch is seeded from the seed plus the epoch's index, so a part resumed at epoch k shuffles the pairs and draws dropout as epoch k of an uninterrupted run would (tested on the CPU; whether the draws repeat exactly on the T4 was not tested). Second, an epoch that ends with non-finite weights, a non-finite selection metric or an AMP gradient scale below 1 is not saved: the run stops with exit code 3, its latest checkpoint is its last healthy epoch, and it is not resumed under step 4, because, as an inference not tested, a resume from the same weights would likely diverge again. Third, every checkpoint records the run it belongs to (the run's SHA-256, its training and validation sides relative to `data/pairs_v2_2`, and the seed), and a resume whose run differs is refused, so a part cannot continue from the other arm's checkpoint.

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
