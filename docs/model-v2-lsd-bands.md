# Model v2: log-spectral distance by band

This document fixes a post-hoc, descriptive analysis of the model v2 scoring result before it is run. The result (`docs/model-v2-evaluation.md`, "Result") found that neither arm counts as better than v1, because in `solo_piano` the interval of each arm's LSD difference lies entirely above zero, and it left open why. This analysis looks at where in frequency, at which SNR, and in which direction each system's output spectrum differs from the clean spectrum.

> **Note:** This document was written on 2026-12-24, after the scoring's `scores.json` had been read and summarised (its per-recording and per-stratum values are in "Result"), and before any value below was computed. The commit that adds this file is the timestamp for that claim. Nothing here changes the rule, the verdict or any figure in "Result".

## Why it is post-hoc

The rule's LSD is one number per output: the mean over STFT frames of the root mean square, over all 513 bins, of the difference between the clean and output log magnitudes. A higher value can come from different causes, and the rule's figures cannot tell them apart. This analysis was chosen after seeing the result, so every number it produces is labelled descriptive, and none is a test.

Any change to model v2 made in response to this analysis is a decision informed by the fresh partition. The benchmark protocol (`docs/benchmark-protocol.md`, "Governance") states that a model changed in response to test results needs a fresh partition, so a model changed this way cannot be evaluated on these 60 recordings, which become development data for it.

## What is measured

**Inputs.** The same 60 fresh recordings, 2,394 frames, 4 SNRs and 3 systems as the scoring, with the same mixtures. Each mixture is rebuilt from the scoring's public pieces with the same seeds: the frame's generator from `MEASUREMENT_SEED` and its identity, the same disc and excerpt, the same scale at each SNR. Each system restores each mixture again, and each output is conditioned against the clean frame by the benchmark's `condition_pair`, as `score_output` does.

**Bands.** Six octave bands of the 513 STFT bins of the protocol's LSD (n_fft 1024 at 16 kHz, so each bin is 15.625 Hz wide):

| Band | Hertz | Bins (inclusive) | Bins |
|---|---|---|---|
| 1 | 0 to 250 | 0 to 15 | 16 |
| 2 | 250 to 500 | 16 to 31 | 16 |
| 3 | 500 to 1,000 | 32 to 63 | 32 |
| 4 | 1,000 to 2,000 | 64 to 127 | 64 |
| 5 | 2,000 to 4,000 | 128 to 255 | 128 |
| 6 | 4,000 to 8,000 | 256 to 512 | 257 |

Band 1 holds the DC bin and band 6 the Nyquist bin. For each STFT frame, the full-band squared distance is the bin-weighted mean of the six bands' squared distances, so band 6 carries 257 of the 513 weights. The six band values do not add up to the full-band value, because the root is taken per band.

**Statistics.** For each conditioned pair of a clean frame and an estimate (the mixture or a system's output), with each log magnitude computed as the protocol's LSD computes it, `20 * log10(|X| + 1e-08)`:

1. **Band LSD:** the protocol's LSD with the bins restricted to the band, from the same STFT, offset, log, RMS and mean operations. Computed over bins 0 to 512, it equals the protocol's LSD.
2. **Signed band difference:** the mean over STFT frames and the band's bins of the estimate's log magnitude minus the clean frame's, in dB. A positive value means the estimate is higher in the band on this log scale; a negative value means lower.
3. **Band energy ratio:** 10 times the log10 of the estimate's squared magnitudes summed over the band's bins and every STFT frame, divided by the clean frame's same sum, in dB. Unlike the signed difference, it is dominated by the band's loudest bins, so a bin near zero in the clean frame moves it little.
4. **Level difference:** 10 times the log10 of the ratio of the estimate's energy to the clean frame's energy, over the whole conditioned pair, in dB.

The mixture's values show where the added noise sits against each clean frame. Each system's values show what its output keeps, removes or adds.

**Per recording.** Each source's mean of each statistic over the recording's frames and SNRs, as the scoring takes its means, and its mean over the frames at each SNR.

**Differences.** For each arm, stratum, band and statistic, the arm's recording mean minus v1's, with the mean over the stratum's recordings and a 95% performer-cluster bootstrap interval made as the rule makes its intervals: 10,000 iterations, seed 20261209. The same difference is reported at each SNR for the full-band LSD. Both strata are reported; `chamber`, where both arms meet the LSD condition, is the comparison stratum for `solo_piano`.

## The consistency check

Before any value is written, the run checks that it reproduces the scoring. For every frame, SNR and system, the SI-SNR improvement and output LSD computed again by `score_output` on the rebuilt mixture and output must equal the values in `data/v2_fresh_scoring/20261225T011255Z/scores.json` (SHA-256 `70f772de856fba0659139ebaf2fdde55ed8b116d9a20ef52f64bb2791600ff01`), compared at full float precision, and the full-band LSD from the band computation must equal `score_output`'s LSD. A single difference stops the run and nothing is written.

Exact agreement across runs was checked on 2026-12-24 with a scratch script, not committed to the repository: in a new process on the author's machine, on MPS, it scored two fresh recordings again through the scoring's public functions (Impromptu no. 1, Op. 29, in `solo_piano`, and MusicNet 2119 in `chamber`, 40 frames each), and all 960 values of each equalled `scores.json` at full float precision. That shows agreement for those two recordings on that machine only.

A frame where the estimate or the clean frame has zero energy in the whole pair or in a band has no level difference or band energy ratio, and it stops the run as well.

## How the patterns will be read

These readings are fixed now. A pattern consistent with one of them is evidence for it on these recordings and this noise, not proof, and no output is listened to here.

| Pattern in `solo_piano`, arm against v1 | What it would be consistent with |
|---|---|
| A level difference away from zero, with signed band differences of the same sign in most bands | The output's level differs from the clean frame's, which LSD counts and SI-SNR, being scale-invariant, does not |
| A negative signed difference in band 6, with bands 1 to 5 near v1's | The output keeps less energy above 4 kHz than v1's |
| A positive signed difference in a band where the mixture's is also positive | The output leaves more of the added noise in that band than v1's |
| A positive signed difference in a band where the mixture's is near zero | The output adds energy that is in neither the clean frame nor the noise |
| A full-band LSD difference that grows with SNR | The output changes clean content more than v1's, rather than removing less noise |
| A band LSD difference and a positive signed difference in a band whose energy ratio is near v1's | The gap comes mostly from bins that are near zero in the clean frame, which the offset of `1e-08` weights heavily, rather than from energy that dominates the band |

A pattern that matches none of them is reported as it is.

## Output

A run writes `bands.json` under `data/v2_lsd_bands/<UTC start>/`, not tracked, holding the inputs' digests, the bands, every recording's means and every difference with its interval. Restored audio stays in a temporary directory that is removed when the run ends. The run fetches nothing; it is approved separately from this document and from its code.

## Limits

- One noise set (the 987 Aalto discs) and four SNRs, as in the scoring.
- No clean-input figure is produced, since `docs/model-v2-evaluation.md` withholds them until the v1 clean-input listening check is recorded.
- The bands are octaves chosen for this analysis; a finer split could show a pattern these hide.
- The log magnitude's offset of `1e-08` lets bins that are near zero in the clean frame take large negative values, so a band where the clean frame is near silent can show large distances from small absolute amounts of energy.

> **Note:** Implementation note, 2026-12-25. This records how the analysis was built and does not change what is fixed above. The statistics are in `benchmark/measurements/v2_lsd_bands.py` and the run in `benchmark/measurements/v2_lsd_bands_run.py`, which loads the inputs with the scoring's own checks, pins `scores.json` by SHA-256, and refuses it unless it names the same manifest, protocol and checkpoint digests, the same recordings by identifier and canonical digest with the same frame counts, and one entry per frame and SNR. Each frame is checked against `scores.json` as soon as it is computed. Beyond the checks described above, the run also requires each recording's mean output LSD and each arm's LSD difference and interval in each stratum to equal the scoring's, at full float precision. A dry run on 2026-12-25 checked every input and `scores.json`, and reported 60 recordings, 2,394 frames, 9,576 stored entries and 28,728 engine calls. When this note was written, the analysis had not been run.

## What the run found

> **Note:** This section was added on 2026-12-25, after the run. It changes nothing fixed above, and the Note at the top of this document, written before the run, describes the sections before this one.

The analysis ran on 2026-12-25 on main `cf49537` (the merge of its code) and wrote `data/v2_lsd_bands/20261225T195546Z/bands.json` (not tracked; SHA-256 `e6707e7fddb6e4b21b3dbe8bb8697e2317291532c886b1c15239cc4d4e3d97cf`). It ran on the author's machine on MPS with torch 2.14.1, measured all 60 recordings, and took 346 s of wall-clock time. Every check under "The consistency check" and in the implementation note held, so the rebuilt values equal `scores.json` at full float precision. The restored audio was removed when the run ended, and none of it was listened to.

Every figure below is post-hoc and descriptive, as "Why it is post-hoc" states, and the readings applied are the ones fixed under "How the patterns will be read". Each difference is the arm minus v1, as a mean over the stratum's 30 recordings, with its 95% cluster bootstrap interval in parentheses. Bands are numbered as under "What is measured", and every value is in dB.

### `solo_piano`

Means over the 30 recordings, for v1 and the mixture:

| Band | v1 band LSD | Mixture signed difference | v1 signed difference | Mixture energy ratio | v1 energy ratio |
|---|---|---|---|---|---|
| 1 | 15.45 | 8.90 | 7.13 | 2.75 | 1.41 |
| 2 | 2.31 | 0.74 | 0.69 | 0.01 | -0.07 |
| 3 | 4.43 | 1.83 | 1.80 | 0.04 | -0.03 |
| 4 | 10.24 | 6.67 | 6.47 | 0.72 | 0.56 |
| 5 | 21.32 | 19.01 | 17.85 | 5.60 | 4.66 |
| 6 | 23.87 | 34.31 | 18.58 | 18.50 | 10.26 |

Band LSD difference:

| Band | `mixed` | `synthetic` |
|---|---|---|
| 1 | -1.097 (-1.323 to -0.875) | -1.773 (-2.226 to -1.175) |
| 2 | 0.040 (0.029 to 0.050) | 0.142 (0.120 to 0.168) |
| 3 | -0.147 (-0.177 to -0.120) | -0.104 (-0.142 to -0.064) |
| 4 | -0.658 (-0.737 to -0.575) | -0.819 (-0.966 to -0.692) |
| 5 | -0.377 (-0.436 to -0.312) | -1.106 (-1.257 to -0.971) |
| 6 | 0.710 (0.628 to 0.785) | 3.387 (3.089 to 3.608) |

Signed band difference:

| Band | `mixed` | `synthetic` |
|---|---|---|
| 1 | -1.868 (-2.022 to -1.731) | -2.998 (-3.216 to -2.774) |
| 2 | -0.195 (-0.216 to -0.172) | -0.419 (-0.486 to -0.361) |
| 3 | -0.401 (-0.441 to -0.352) | -0.686 (-0.782 to -0.599) |
| 4 | -0.969 (-1.049 to -0.868) | -1.473 (-1.636 to -1.316) |
| 5 | -0.717 (-0.791 to -0.629) | -1.714 (-1.877 to -1.555) |
| 6 | 0.924 (0.856 to 0.990) | 5.068 (4.991 to 5.152) |

Band energy ratio difference:

| Band | `mixed` | `synthetic` |
|---|---|---|
| 1 | -1.472 (-1.760 to -1.167) | -1.594 (-1.911 to -1.264) |
| 2 | -0.091 (-0.097 to -0.084) | -0.160 (-0.182 to -0.138) |
| 3 | -0.136 (-0.155 to -0.118) | -0.226 (-0.259 to -0.196) |
| 4 | -0.566 (-0.630 to -0.494) | -0.760 (-0.868 to -0.660) |
| 5 | -0.844 (-0.914 to -0.759) | -1.323 (-1.455 to -1.184) |
| 6 | 1.592 (1.566 to 1.623) | 1.677 (1.631 to 1.731) |

The level difference is -0.254 (-0.262 to -0.245) for `mixed` and -0.317 (-0.336 to -0.299) for `synthetic`. The full-band LSD difference at each SNR:

| SNR | `mixed` | `synthetic` |
|---|---|---|
| 5 | -0.067 (-0.141 to 0.021) | 0.934 (0.765 to 1.094) |
| 10 | 0.200 (0.149 to 0.269) | 1.470 (1.287 to 1.643) |
| 15 | 0.350 (0.293 to 0.407) | 1.927 (1.712 to 2.104) |
| 20 | 0.349 (0.271 to 0.412) | 2.185 (1.907 to 2.389) |

In bands 1, 3, 4 and 5, both arms' band LSD is lower than v1's, with intervals below zero. In band 2 it is higher by 0.040 and 0.142, and in band 6 by 0.710 and 3.387. Both arms' signed differences are negative in bands 1 to 5 and positive in band 6.

### `chamber`

Band LSD difference:

| Band | `mixed` | `synthetic` |
|---|---|---|
| 1 | -1.233 (-1.841 to -0.645) | -0.857 (-1.546 to -0.219) |
| 2 | -0.011 (-0.062 to 0.040) | 0.070 (-0.031 to 0.141) |
| 3 | -0.171 (-0.224 to -0.107) | -0.136 (-0.211 to -0.055) |
| 4 | -0.580 (-0.722 to -0.442) | -0.574 (-0.741 to -0.427) |
| 5 | -0.314 (-0.458 to -0.187) | -0.643 (-0.891 to -0.424) |
| 6 | 0.198 (0.030 to 0.367) | 0.408 (-0.075 to 0.948) |

In band 6, the signed difference is 1.248 (0.923 to 1.658) for `mixed` and 4.701 (4.508 to 4.889) for `synthetic`, and the energy ratio difference is 1.885 (1.719 to 2.059) and 1.781 (1.678 to 1.880). The level difference is -0.112 (-0.275 to 0.072) for `mixed` and -0.264 (-0.350 to -0.154) for `synthetic`. The full-band LSD difference for `mixed` rises from -0.295 (-0.382 to -0.173) at 5 dB to 0.000 (-0.110 to 0.121) at 15 dB and -0.003 (-0.143 to 0.134) at 20 dB; for `synthetic` it does not move in one direction, and its interval includes zero at every SNR. In band 6, v1's signed difference is 4.14 in `chamber` against 18.58 in `solo_piano`, and the mixture's is 18.80 against 34.31.

### The fixed readings in `solo_piano`

| Reading | What was found |
|---|---|
| Level difference, with signed differences of the same sign in most bands | Matched. The level differences are -0.254 and -0.317, and the signed differences are negative in bands 1 to 5 for both arms. |
| Negative signed difference in band 6 | Not matched. It is positive for both arms. |
| Positive signed difference where the mixture's is also positive | Matched in band 6, where the mixture's is 34.31: the arms are 0.924 and 5.068 above v1, and their energy ratios 1.592 and 1.677 above v1's, which is itself 10.26 above the clean frame. |
| Positive signed difference where the mixture's is near zero | Not matched. Band 6 is the only band with a positive signed difference, and the mixture's there is 34.31. |
| Full-band LSD difference that grows with SNR | Matched for `synthetic`, from 0.934 at 5 dB to 2.185 at 20 dB. For `mixed` it grows from -0.067 at 5 dB, whose interval includes zero, to 0.350 at 15 dB, and is 0.349 at 20 dB. |
| Band LSD and signed differences in a band whose energy ratio is near v1's | Not matched as read here. In band 6 the energy ratio differs from v1's by 1.592 and 1.677, with intervals away from zero. The reading gives no number for "near", so this is a judgement. |

Three readings are matched. The level reading is matched by sign, but its size is small next to the gap: the level differences are -0.254 and -0.317, against full-band LSD differences of 0.208 and 1.629. The other two are consistent with different causes: the output leaving more of the added noise above 4 kHz than v1's, and the output changing clean content more than v1's as the SNR rises. This analysis does not separate those two.

As an inference from the definitions of the two statistics, a signed difference larger than the energy ratio difference suggests that, on the log scale, the band's quieter bins rose more than its loudest ones. In band 6 that holds for `synthetic` (5.068 against 1.677) and not for `mixed` (0.924 against 1.592).

### How much band 6 weighs

The six band values do not add up to the full-band value, because the root is taken per band. As a rough check, not a decomposition, computed from `bands.json` with a scratch script not committed to the repository: the square root of the bin-weighted mean of the squared stratum means of the band LSDs is 20.517 for v1, 20.772 for `mixed` and 22.194 for `synthetic` in `solo_piano`, against full-band means of 20.807, 21.015 and 22.437. Band 6 holds 68, 70 and 76 percent of that weighted sum in `solo_piano`, and 72, 74 and 75 percent in `chamber`. By this check, a rise in band 6 can outweigh the falls in bands 1 to 5.

### What it does not show

- Whether the noise left above 4 kHz or the clean content changed accounts for more of the gap.
- Whether the differences above 4 kHz are audible; nothing was listened to.
- Anything about other noise or about real 78 rpm transfers, as "Limits" states.
- Which change to model v2 would close the gap. A model changed in response to this analysis cannot be evaluated on these 60 recordings, as "Why it is post-hoc" states.
