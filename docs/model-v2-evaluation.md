# Model v2: evaluation rule

This document fixes, before any model v2 training run, how each arm's checkpoint is selected, on which recordings and noise model v2 is compared with v1, which comparisons are primary, and what result counts as an arm being better than v1. Compute and training settings are fixed in `docs/model-v2-compute.md`, the pairs in `docs/model-v2-pairs.md` and the noise in `docs/model-v2-noise.md`.

> **Note:** When this document was written on 2026-12-09, no model v2 training run had been made, no recording or noise had been scored with a model v2 checkpoint, and the fresh recordings described below had not been walked. The merge of this document is the timestamp for the rule.

## Why the benchmark's test partition is not v2's test

The benchmark protocol (`docs/benchmark-protocol.md`, "Governance") defines contamination as "test information reaching a system decision, through any channel", and states that a model changed in response to the test results "needs a fresh partition". Read plainly, that applies to model v2:

- The gain-steps measurement was made because two measurements of v1's SI-SNR improvement differed: 6.03 dB (piano) and 5.33 dB (chamber) in the README's results tables from the 2026-11-23 benchmark run, against 1.90 dB in Phase 0 (`docs/model-v2-gain-steps.md`, "Why").
- The gain-steps measurement found that v1's mean SI-SNR improvement on the demo recordings was 6.04 dB with the benchmark's low-pass and -4.85 dB without it.
- `docs/model-v2-noise.md` cites that result among what was known when model v2's training was started.
- Model v2's pairs are made without the low-pass (`docs/model-v2-pairs.md`).

Against this, the gain-steps and Phase 0 measurements scored only demo recordings, which the protocol allows to be auditioned freely; the gain-steps document states that model v2's training work "stays stopped whatever this shows"; and starting v2 was the author's decision rather than the result of a rule. None of these closes the channel the protocol describes, so the 2026-11-23 test partition is treated as not a pristine test of model v2. Its v1 results stand as published.

A second reason applies whatever the reading: the benchmark's degradation applies v1's low-pass to every frame, and in the gain-steps measurement the low-pass step alone accounted for a difference of 10.89 dB between conditions (6.04 against -4.85 dB). Model v2 is trained without it, so a comparison under that degradation favours v1 by construction. It is reported only as a labelled diagnostic.

The demo recordings are development data: the Phase 0 and gain-steps results on them shaped model v2. Comparisons on them are reported as development evidence, not as the test.

## Checkpoint selection

Each arm's checkpoints are compared on the `mixed` arm's validation side (`data/pairs_v2_2/mixed/validation`). Both arms' validation sides hold the same clean frames; on the `mixed` side, 5,599 of the 11,160 pairs carry real noise from uploaders whose clips are not in training (`docs/model-v2-noise.md`, split by uploader). Both arms are therefore selected on one yardstick that includes the kind of noise model v2 is meant for. The case against: the `synthetic` arm is then selected partly on noise it was not trained on.

The selection metric is the validation reconstruction loss, 10 times the temporal L1 loss plus 5 times the spectral loss, as `OpGANLoss` weights them in `dataset/train.py`. It leaves out the adversarial term of `train.py`'s validation total, because that term is measured against a discriminator that changes every epoch. The metric is computed on the whole validation side after every epoch and recorded.

Each arm's result is the checkpoint of the epoch with the lowest selection metric; the earliest such epoch if two are equal. The last epoch's checkpoint is reported beside it. v1's served checkpoint records epoch 100 of a 100-epoch run (`docs/adr/008-checkpoint-release.md`), so it is its run's last epoch; this rule differs on purpose, because v1's validation pairs were not held out by frame or recording (`docs/model-v2-pairs.md`), and model v2's are.

Both selected checkpoints and their SHA-256 digests are recorded in a commit pushed to the repository before any evaluation below is run, so that the order can be checked. Nothing in the evaluation below is used to choose or change a checkpoint.

## The fresh recordings

The evaluation recordings are a fresh partition built from the benchmark's two frozen candidate universes (`benchmark/manifests/universe_solo_piano.json`: 206 candidates from the Internet Archive item `musopen-chopin-complete-works-flac`; `benchmark/manifests/universe_chamber.json`: 80 MusicNet candidates). Model v2's 145 training recordings come from another item, `MusopenCollectionAsFlac`; the walk's digest and duplicate checks against the training corpus are what keep any of them out.

Two walks of these universes ran on 2026-11-23. The run `data/benchmark_runs/20261123T214738Z` (protocol v14) is the benchmark's walk. The earlier run `data/benchmark_runs/20261123T175457Z` (protocol v13) walked the same 96 `solo_piano` candidates with the same outcome counts, and fetched all 80 `chamber` candidates and refused each one with `UNSUPPORTED_CONTAINER`, a check of the file's container made before any decoding; its records hold no decoded digest, sample count or frame count for them.

- **The test reserve.** The v14 walk admitted 6 `solo_piano` recordings from 4 performers and 6 `chamber` recordings from 5 performer groups to `test_reserve`. They were never scored: the systems stage scores only `test` admissions (`benchmark/systems_pipeline.py`, `_scored_admissions`), and on 2026-12-09 none of their identifiers or digests appeared in any JSON or JSON Lines file, or in any file path, under `data/benchmark_systems/20261123T214738Z`. All twelve are taken into the fresh partition. The protocol states that a reserve recording that informs a decision "becomes development data permanently", so this ends their use as replacement test material for v1's benchmark.
- **A new walk.** A new walk adds recordings until each stratum's fresh partition holds 30, the protocol's N, or its candidates run out. It uses seed 20261209. It excludes every identifier in the v14 walk's audit trail, and every identifier the v13 walk decoded or admitted, so the 42 `chamber` candidates outside the v14 walk's audit trail, which the v13 walk refused by container alone, stay eligible. Otherwise it applies protocol v14's predicates in the order v14's `predicate_order_note` gives, with two changes: the cluster cap of 5 is counted within the fresh partition, including the reserve recordings; and the digest and duplicate checks compare against the training corpus, every admission of the v14 walk, and every earlier admission of the new walk.

Before eligibility rejections, the candidates the new walk may visit allow at most 43 more `solo_piano` recordings from 12 performers and 34 more `chamber` recordings from 18 performer groups under that cap. These are upper bounds: how many are admitted depends on the checks, and a stratum that runs out of candidates below 30 is reported with the number it reached. The walk fetches recordings and so needs a separate approval with its download size. It runs after this document is merged, and no model output on any fresh recording is produced or heard before the selected checkpoints are recorded.

Three of the reserve's `solo_piano` performers (Aya Higuchi, Xuan He and Frank Levy) also recorded demo recordings, which are development data. Different recordings by the same performer share playing, instrument and room; this is a weak link between development data and the fresh partition, not a shared recording, and it is stated here rather than removed.

## The noise

The primary noise is Aalto gramophone noise from discs that no measurement has read: the 58 validation discs and the 929 training discs of Phase 0's disc split (`benchmark/manifests/aalto_disc_split.json`), 987 discs in all, cut and joined as `docs/model-v2-phase0.md` describes for its evaluation discs. Phase 0's split reserved these discs for a research-only training arm; that arm was never built, and taking its noise for evaluation ends that plan unless a later document provides other noise for it. None of the Aalto set is in model v2's training or validation pairs (`docs/model-v2-noise.md`).

The 174 evaluation discs of that split are not used for the primary comparisons. Phase 0 measured v1 on them, and that result is among what was known when model v2 was started, the same kind of link that rules out the benchmark's test partition. On 2026-12-09 the only code that reads Aalto audio was `benchmark/measurements/real_noise_gap.py`, which takes only the evaluation discs; `benchmark/measurements/real_noise_split.py` reads only folder names and `info.csv` to make the split.

The three CC0 Freesound clips of Phase 0 (IDs 341761, 244676 and 481811) were also measured in Phase 0. They are reported, labelled descriptive, and do not enter the rule.

> **Note:** The Great 78 Project offers its collection "for use in research, teaching, and private study only" (`docs/model-v2-phase0.md`). The Aalto noise is used here only to compute evaluation figures, and no audio made from it is published. Whether evaluating a model that may be sold falls within that use is not settled by this document.

## What is measured

Each fresh recording is cut into the benchmark's 2-second frames at 16 kHz, and up to 40 eligible frames are taken at evenly spaced positions, as in Phase 0. Each frame is brought to training level as the systems stage does, and the noise is added at 5, 10, 15 and 20 dB SNR, one excerpt per frame and noise drawn from a generator seeded with 20261209 and the frame's identity, as Phase 0 seeds its draws. v1, the selected `synthetic` checkpoint and the selected `mixed` checkpoint each restore the same mixtures.

Each input and output is scored against the clean frame with the benchmark's `score_output`. Per recording, system and noise, the measurement records the mean over frames and SNRs of:

- the SI-SNR improvement: SI-SNR of the output minus SI-SNR of the mixture, in dB;
- the log-spectral distance (LSD) of the output.

## Primary comparisons and the rule

There are four primary comparisons: each arm against v1, in each stratum, on the Aalto noise from the 987 discs. For an arm and a stratum:

- The difference for a recording is the arm's mean SI-SNR improvement minus v1's on that recording. The estimate is the mean of these differences over the stratum's recordings.
- Its interval is a 95% bootstrap interval that resamples performer clusters with replacement, taking every recording of each drawn cluster, with 10,000 iterations and seed 20261209, from the 2.5th to the 97.5th percentile.
- The same estimate and interval are computed for LSD (the arm's LSD minus v1's; lower LSD is better).

An arm counts as better than v1 on held-out real 78 rpm noise only if, in both strata:

1. its mean SI-SNR improvement difference is at least 1 dB;
2. that difference's interval lies above zero;
3. its LSD difference's interval does not lie entirely above zero, so its output is not clearly further from the clean spectrum than v1's.

If a stratum's fresh partition has fewer than 5 performer clusters, the rule is not applied in that stratum and no arm counts as better than v1. With fewer clusters, a cluster bootstrap interval says little about other performers.

> **Note:** The 1 dB margin is a judgement made before any v2 result exists. It is the margin the gain-steps document used for a contributing step. The benchmark protocol itself names no winner; this rule is new, applies only to this comparison, and is reported with its intervals whichever way it falls.

## Reported, but not deciding anything

These are reported with their intervals and labelled descriptive:

- each arm against v1 on the Freesound evaluation clips, and on the 174 Aalto evaluation discs;
- each arm against v1 on v1's synthetic noise without the low-pass;
- the `mixed` arm against the `synthetic` arm, on every noise above (the question `docs/model-v2-pairs.md` leaves to this rule);
- each arm against v1 on clean input, with no noise added, as `docs/v1-clean-input.md` measures v1;
- each arm and v1 on the six demo recordings, as development evidence;
- each arm and v1 on the 2026-11-23 test partition under protocol v14's degradation, as a diagnostic that favours v1 by construction;
- each arm's last-epoch checkpoint beside its selected checkpoint.

No clean-input figure, for v1 or for either arm, is produced or reported until the answers to the v1 clean-input listening check (`docs/v1-clean-input.md`) are recorded.

## Listening

`docs/model-v2-phase0.md` calls the listening study the final judge. As written, the listening study (protocol v2) compares one OpGAN checkpoint with the original and UVR, names no winner, needs at least 15 consenting listeners, and excludes the author from the scored panel. Including model v2 needs a new listening protocol version. Listening is descriptive, comes after training, and does not gate training or the rule above. The v1 clean-input listening check is separate and keeps its own rule.

## What this needs before it can run

- The `train.py` changes `docs/model-v2-compute.md` lists, recording the selection metric every epoch.
- Measurement code that scores a checkpoint given by path and SHA-256. The existing measurement modules are tied to v1's pinned checkpoint, and the benchmark compares only OpGAN with UVR.
- The new walk, with its code and its download approved separately.

Each is a separate change with its own plan.

> **Note:** Added on 2026-12-24: the three are in place. The `train.py` changes were merged in PR #70 (`f049fb5`), as the note of 2026-12-09 in `docs/model-v2-compute.md` records. The new walk was merged in PR #93 (`9d9483d`) and ran on 2026-12-24, writing `data/v2_fresh_walk/20261224T084649Z/fresh_manifest.json`. The scoring code was merged in PR #94 (`b99f5fb`). The two implementation notes below describe the walk and the scoring, and the result is under "Result".

> **Note:** Implementation note, 2026-12-24. This records how the new walk was built and does not change the rules above. The walk is `benchmark/measurements/v2_fresh_walk.py`. Its values are frozen in `benchmark/manifests/v2_fresh_walk_spec.json`, whose SHA-256 is pinned in `benchmark/measurements/v2_fresh_walk_spec.py`: seed 20261209, 30 recordings per stratum, the v14 walk as the reference walk, and the digests of the v14 and v13 walks' protocol files, manifests and audit trails. The twelve reserve recordings count toward the 30, so each stratum needs 24 new admissions. The walk order is the seeded order over each stratum's whole universe, and an excluded candidate is skipped where it falls, with an audit line under `EXCLUDED_BY_PRIOR_WALK` and no fetch; the stored exclusion lists (96 `solo_piano`, 38 `chamber`) are derived again from both audit trails on every run, and a run whose derivation differs does not start. Every v14 admission enters the digest checks and the duplicate screen, and only the reserve admissions count toward the cluster cap. A completed run writes `fresh_manifest.json` under `data/v2_fresh_walk/<UTC start>/`, naming the specification's digest rather than the protocol's, so the systems stage's walk manifest reader refuses it. A flagged candidate halts the run for adjudication in `data/v2_fresh_walk_adjudications.json`.

> **Note:** Scoring implementation note, 2026-12-24. This records how the scoring was built and does not change the rules above. The scoring is `benchmark/measurements/v2_fresh_scoring_run.py`, with its inputs in `v2_fresh_scoring_inputs.py`, the per-frame scoring in `v2_fresh_scoring.py` and the rule in `v2_fresh_scoring_rule.py`. It reads the fresh partition only from the fresh walk's `fresh_manifest.json` with its SHA-256 pinned in code, and only canonical files inside the fresh run or the v14 walk's run. The three systems are pinned by path and SHA-256: v1's served checkpoint and the two selected checkpoints this document's selection rule chose, and a checkpoint whose generator keys differ in any way from the generator's is refused. The noise is the 58 validation and 929 training discs of the frozen split. Each frame's generator is seeded with 20261209, the recording's canonical digest, the frame's index and a code for the noise, so that a later descriptive noise draws its own stream. One excerpt is drawn per frame and scaled to each SNR, every system restores the same written mixture, and the mixture is scored once. This document does not say what a system failure on a frame means for the rule; the scoring treats any failure, or an output that conditioning refuses, as stopping the run, and nothing is written, so every system is always compared on the same frames. The bootstrap uses this document's seed, 20261209, not protocol v14's. A run writes `scores.json` under `data/v2_fresh_scoring/<UTC start>/`; restored audio stays in a temporary directory that is removed when the run ends. A dry run on 2026-12-24 checked every input and reported 60 recordings (10 `solo_piano` and 15 `chamber` performer clusters), 2,394 measured frames and 28,728 engine calls. When this note was written, no system had been run on any fresh recording.

## Result

The scoring ran on 2026-12-24 on main `b99f5fb` (the merge of the scoring code) and wrote `data/v2_fresh_scoring/20261225T011255Z/scores.json` (not tracked; SHA-256 `70f772de856fba0659139ebaf2fdde55ed8b116d9a20ef52f64bb2791600ff01`). It ran on the author's machine on MPS with torch 2.14.1, scored all 60 recordings of the fresh partition on 2,394 frames, and took 274 s of wall-clock time. Before it, a scratch script, not committed to the repository, scored one demo recording (Scherzo no. 2, Op. 31; development data) twice in one process on the same machine, and the two passes gave the same value for every frame, SNR and system, compared at full float precision. That shows repeatability on this machine only.

Neither arm counts as better than v1 under the rule above. Both arms meet the first two conditions in both strata. Both meet the third in `chamber` and miss it in `solo_piano`, where the interval of the LSD difference lies entirely above zero.

| Arm | Stratum | Performer clusters | SI-SNR improvement difference (dB) | LSD difference | Verdict |
|---|---|---|---|---|---|
| `mixed` | `chamber` | 15 | 7.41 (6.35 to 8.54) | -0.097 (-0.197 to 0.017) | better |
| `mixed` | `solo_piano` | 10 | 5.98 (5.79 to 6.19) | 0.208 (0.160 to 0.266) | not better |
| `synthetic` | `chamber` | 15 | 6.38 (5.39 to 7.51) | -0.068 (-0.321 to 0.221) | better |
| `synthetic` | `solo_piano` | 10 | 5.12 (4.93 to 5.32) | 1.629 (1.436 to 1.797) | not better |

Each difference is the arm minus v1, as a mean over the stratum's 30 recordings, with its 95% cluster bootstrap interval in parentheses.

Each system's means over each stratum's recordings are descriptive and decide nothing. Each mixture here is the clean frame at training level with Aalto noise added, without the benchmark degradation's low-pass and saturation, so v1's figures are not directly comparable with the README's benchmark results, as the Phase 0 result notes for its own figures.

| Stratum | System | SI-SNR improvement (dB) | Output LSD |
|---|---|---|---|
| `solo_piano` | v1 | 0.76 | 20.807 |
| `solo_piano` | `synthetic` | 5.88 | 22.437 |
| `solo_piano` | `mixed` | 6.75 | 21.015 |
| `chamber` | v1 | -0.87 | 14.353 |
| `chamber` | `synthetic` | 5.50 | 14.286 |
| `chamber` | `mixed` | 6.53 | 14.257 |

Per recording, each arm's mean SI-SNR improvement is higher than v1's on all 30 recordings of each stratum. In `solo_piano`, each arm's mean LSD is higher than v1's on all 30 recordings, by 0.955 to 2.342 for `synthetic` and by 0.039 to 0.497 for `mixed`. In `chamber`, it is higher on 14 of 30 recordings for `synthetic` and on 10 of 30 for `mixed`.

This document does not say what follows when no arm counts as better than v1, so the next step is decided separately. The result does not change which model is served: v1's checkpoint stays pinned, and serving a retrained model would need a new release and a new pinned digest, as `docs/model-v2-compute.md` states (ADR 007, ADR 008).

The result leaves these open:

- Why each arm's LSD is higher than v1's in `solo_piano`. The LSD was not examined per frequency band or per SNR, and no output of the scoring was listened to; the outputs were removed when the run ended.
- Every comparison under "Reported, but not deciding anything". None of them has been measured as that section describes it; the demo recording scored for the repeatability check is not that comparison, and its values are not reported.
- The listening study, which does not yet include model v2.

> **Note:** Added on 2026-12-25. After this section was written, a post-hoc, descriptive analysis examined the first open item per frequency band and per SNR, without listening: `docs/model-v2-lsd-bands.md`, "What the run found". The open items above are left as they were written, and nothing else in this section changes.

### Limits

- `solo_piano` has 10 performer clusters, twice the minimum of 5; its intervals describe resampling over those 10 performers.
- The mixtures add old surface noise to clean recordings rather than using real 78 rpm transfers, as in Phase 0, so they lack the recording character of acoustic-era transfers.
- One noise set (the 987 Aalto discs) and four SNRs were measured.
- Two measures were used, SI-SNR improvement and LSD. Neither was checked against listening here.

## Decision

On 2026-12-31 the project owner decided that model v2 is not shipped. v1's checkpoint stays pinned and served, so nothing about the deployed backend changes.

The basis is the result above: neither arm counts as better than v1, because in `solo_piano` each arm's LSD difference lies entirely above zero. In the band analysis (`docs/model-v2-lsd-bands.md`, `solo_piano`), band 6 (4 to 8 kHz) is the one band where both arms' LSD is clearly above v1's, by 0.710 for `mixed` and 3.387 for `synthetic`; bands 1, 3, 4 and 5 are below v1's, and band 2 is above by 0.040 and 0.142. That analysis does not say which change to model v2 would close the gap.

Three later pilot experiments, not tracked in the repository, did not supply such a change. Each used 3 seeds, trained on model v2's development pairs and was measured on development recordings, not on the fresh partition, under rules stated before it ran. The first replaced only the generator's operator layer with the one described in the Op-GAN paper, for 1,000 steps; it was better than the current layer on the selection measure and on 2 to 4 kHz LSD, and not on 4 to 8 kHz LSD. The second trained the paper's whole system for 40 epochs; the current recipe was better on every measure the rule compared. The third replaced the spectral term of the current loss with a multi-resolution STFT loss for 40 epochs; no measure the rule decides on could be told apart from the current loss. These pilots are small and test three changes only; they do not show that no change would close the gap.

What remains:

- The selected checkpoints and their digests stay recorded in `docs/model-v2-checkpoints.md`.
- The fresh partition has been used for this comparison. A model changed in response to these results needs another fresh partition before it is compared with v1, as "Why the benchmark's test partition is not v2's test" states.
- Reopening model v2 needs a stated hypothesis for the gap above 4 kHz in `solo_piano`, written before any new training run.
