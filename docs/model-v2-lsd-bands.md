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
