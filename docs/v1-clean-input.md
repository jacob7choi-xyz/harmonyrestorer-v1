# v1 on clean, full-band input

This document fixes, before anything runs, how v1's effect on clean, full-band audio is measured and checked by ear, and what result leads to a proposal for the live site. The code is `benchmark/measurements/clean_input.py` (the measurement) and `benchmark/measurements/clean_input_listen.py` (the listening check).

> **Note:** No v1 or UVR output on clean input from these recordings had been computed by this project's measurements, and no listening clip had been built, when this document was written on 2026-11-26. The merge of this document is the timestamp for the rule below.

## Why

In the gain-steps measurement (`docs/model-v2-gain-steps.md`), v1's mean SI-SNR improvement was 6.04 dB when its input had passed through the benchmark's low-pass and -4.85 dB when it had not, and it was negative without the low-pass on all six demo recordings. v1's training noise applied that low-pass to every pair (`benchmark/degradation.py`). The live site runs v1 on every upload, and an upload that is full-band at 16 kHz, such as a later tape or LP transfer or a modern recording, did not pass through that filter. Whether v1's change to such audio is audible was not checked. This check asks that question for the site, starting from the simplest case: clean audio with nothing added.

## Data

The clean audio is the benchmark's `demo` partition: 6 CC0 solo piano recordings of the 2026-11-23 walk (`data/benchmark_runs/20261123T214738Z`), at 16 kHz mono and at training level (the recording scaled so that its peak is the degradation's headroom, as the systems stage does). Nothing is added and no low-pass is applied. No test recording is used, and nothing is downloaded.

## Part A: measurement

Part A describes the change and decides nothing on its own.

- The frames are Phase 0's: up to 40 eligible 2-second frames per recording at evenly spaced positions (`real_noise_gap.frame_indices`).
- v1 (the shipped checkpoint) and UVR-DeNoise each restore every frame through the benchmark's in-process engines. UVR-DeNoise is the backend's other engine (`DENOISER_ENGINE=uvr`); here it runs as the benchmark ran it, one 2-second 16 kHz mono frame at a time (see Limits).
- Each output is scored against the frame it was given, with the benchmark's `score_output`: SI-SNR, the shift-tolerant SI-SNR (maximum shift 1 sample), and the log-spectral distance.
- Per system, the mean over each recording's frames is reported, then the mean over recordings with the recording bootstrap's 95% interval, and the same for v1's value minus UVR's on each recording.

## Part B: blind listening check

### Clips

- From each recording, two 8-second excerpts (four consecutive frames) are cut. A candidate is a frame whose next four frames are all eligible, and the excerpts start at the candidates one third and two thirds of the way through the list. The positions are fixed by this rule, not chosen by listening.
- v1 is given each excerpt with one extra frame (2 seconds) of the recording on each side where the recording has one, so that the excerpt's own edges are not the input's edges, as they are not inside a whole upload. The middle 8 seconds of v1's output are kept, and the same 8 seconds of the input.
- Each excerpt is presented in two conditions: `original`, the excerpt untouched, and `opgan`, v1's output on it. Both are at 16 kHz mono, the rate at which the site returns restored audio, trimmed to a common length.
- The two conditions of an excerpt are loudness matched with the listening protocol's settings, read through `load_listening_protocol` (study 2's protocol v2 when this was written): ITU-R BS.1770 integrated loudness, a target of -23 LKFS, a sample-peak ceiling of -1 dBFS, and a lowering step of 0.1 LU. They are written as 16-bit PCM WAV.

### Trials

- 12 scored trials, one per excerpt, each with one condition on side A and the other on side B.
- 2 catch trials, each playing one condition of one excerpt on both sides; the two catch excerpts differ.
- The sides, the catch picks and the trial order are drawn from a seed taken from the operating system. The seed is written only to the sealed key, in a directory apart from the clips, which is not opened until the answers are recorded.
- The files are named `trial_01_A.wav` to `trial_14_B.wav`, so the names carry the trial and the side only.

### Listening

The listener is the author. For each trial, the listener plays both sides as often as wanted, on headphones at one volume setting throughout, and answers A, B or N (no preference). The answers are sent in chat and written to a file before the key is opened. Part A runs before the clips are built, and its figures are not shown to the listener until the answers are recorded.

## The rule

Over the 12 scored trials, the answers are mapped through the key to the condition chosen.

- **If `original` is preferred in at least 10 of the 12 scored trials,** v1's change to clean full-band audio is taken as audible and unwanted for the site. Options for the live site are then proposed, each with its own plan and approval: switching the site's default engine to UVR, a note on the site, or keeping v1 until model v2. Switching to UVR is considered only if, in Part A, the 95% interval of v1's SI-SNR minus UVR's lies below zero and the 95% interval of v1's log-spectral distance minus UVR's lies above zero, and even then only after a separate check of UVR run as the site would run it.
- **Otherwise,** no change to the site is proposed from this check, and model v2's work goes ahead as planned.

The catch answers are reported beside the result and do not change it.

> **Note:** The threshold is a judgement made before the check. For a listener choosing A or B at random with no N answers, at least 10 of 12 choices fall on one named condition with probability 79/4096, about 1.9%; answers of N lower it further. That figure describes chance agreement only; it is not a test of listeners in general.

## Limits

- One listener, who built v1 and knows what the check is looking for. The sides are blind; the purpose is not.
- Six recordings, all solo piano, and two excerpts from each.
- `original` is the excerpt at 16 kHz, not a recording at its source rate. The check compares v1's output with what the site would return if v1 changed nothing.
- Clean input is the simplest case. Real uploads also carry noise, and real 78 rpm transfers are band-limited; study 2's unscored dry run on real 78 transfers is the only listening on those so far.
- Part A's metrics are signal-level; they do not say what is audible.
- Part A's UVR runs one 2-second frame at a time at 16 kHz mono, which the README notes is likely outside the setting UVR was designed for; the site would run it on whole uploads. The Dockerfile does not copy a UVR model file into the image (read on 2026-11-26), so whether the live function can run UVR was not checked.

## Result

> **Note:** This section was added on 2027-01-01. It records the two runs below and changes nothing fixed above. Every figure is read from the result files named here, which are not tracked.

### Part A

Part A wrote `data/clean_input_1/clean_input.json` (SHA-256 `52d0fe2a723d2c721a606a9b1468d128b014bbf0425e67261446a45cb9b50d16`) at 23:20 UTC on 2026-11-26, three minutes after the merge of this document (`6bcc706`). It measured all 6 recordings. Each figure is the mean over recordings, with the recording bootstrap's 95% interval in parentheses; SI-SNR and LSD are in dB.

| System | SI-SNR | Shift-tolerant SI-SNR | LSD |
|---|---|---|---|
| v1 | 17.73 (17.32 to 18.14) | 19.40 (18.98 to 19.82) | 11.31 (10.78 to 11.97) |
| UVR-DeNoise | 39.95 (34.79 to 43.46) | 39.95 (34.79 to 43.46) | 9.01 (8.43 to 9.71) |
| v1 minus UVR-DeNoise | -22.22 (-25.57 to -17.27) | -20.54 (-23.92 to -15.59) | 2.30 (1.40 to 3.27) |

Per recording, v1's SI-SNR lies between 16.99 and 18.25 dB and its LSD between 10.51 and 12.79. UVR-DeNoise's SI-SNR lies between 27.24 dB (Scherzo no. 2, Op. 31) and 44.30 dB. The interval of v1's SI-SNR minus UVR-DeNoise's lies below zero and the interval of its LSD minus UVR-DeNoise's lies above zero, so Part A's condition for considering UVR-DeNoise is met; the rule applies that condition only when `original` is preferred in at least 10 scored trials, which Part B decides. On this clean audio, v1 changes its input more than UVR-DeNoise does, by both measures.

### Part B

The listener's answers were sent in chat and written to `data/clean_input_answers_1.json` (SHA-256 `0b4991f0f1ed5241f3edf6d70eaa105bf3968e824832676069874d771fcf91b5`) before the key was opened, and were scored into `data/clean_input_listen_1_result/clean_input_listen.json` (SHA-256 `111a01ecada5399ed70e89f9a19bf46c9350a589a16fde1a78ae3ac47c9c753a`), both at 00:10 UTC on 2026-12-20.

| Scored trials | Count |
|---|---|
| `original` preferred | 2 |
| `opgan` preferred | 0 |
| No preference | 10 |

`original` was preferred in trials 3 and 4. On trial 4 the listener remarked that one side was clearer and the other a bit more muffled. Trial 1 was first answered A with the remark "hardly any difference" and changed to N by the listener before trial 2. Both catch trials, 8 and 12, were answered N, which is correct for identical sides.

`original` was preferred in 2 of the 12 scored trials, below the rule's 10, so the decision is `input_not_preferred`: no change to the live site was proposed from this check, and model v2's work went ahead. Its outcome is recorded in `docs/model-v2-evaluation.md`.

### What it does and does not show

- v1 changes clean, full-band 16 kHz piano audio measurably (Part A), and in this check its one listener, who built v1, preferred the untouched excerpt in 2 of 12 trials, v1 in none, and answered no preference in the other 10.
- It says nothing about listeners in general, about instruments other than solo piano, or about noisy or band-limited input such as real 78 rpm transfers. The limits above apply unchanged.
