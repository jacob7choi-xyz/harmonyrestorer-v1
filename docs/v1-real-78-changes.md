# v1 on real 78 rpm transfers: where it changes the signal, and whether input level matters

This document fixes, before anything runs, two descriptive measurements of the served OpGAN checkpoint (v1) on real 78 rpm transfers, and how each result will be read. The code is `benchmark/measurements/v1_real_78.py`.

> **Note:** Amended on 2027-01-01, before any code ran on these transfers: the input contrast was added to M1 and to the reading of its first pattern, because on acoustic-era sides band 6 in the loud frames may hold mostly surface noise, and the sentence on full scale under M2 was corrected to what a 16-bit input allows. The first version is commit `3ea82c3`.

> **Note:** No v1 output on these transfers had been measured by this project's code when this document was written on 2027-01-01. The commit that adds this file is the timestamp for that claim. Study 2's listening pages were built from v1 output on the same sides, and the author's unscored dry runs listened to excerpts of them; no figure was computed from them.

## Why

In the author's unscored dry run of study 2 on 2027-01-01 (listener D901), v1 was preferred in all 3 of the 5 answered trials that included it, and the remarks described v1 as having less static than the original but sounding "more muffled, not as clear". Every condition in those pages is 16 kHz mono (`benchmark/listening/protocols/v2.json`, `clips`), so the difference heard was v1's change to a 16 kHz signal, not the site's conversion to 16 kHz. Model v2's evaluation found its gap to v1 above 4 kHz on synthetic mixtures (`docs/model-v2-lsd-bands.md`), and no band-resolved measurement of v1 on real transfers exists.

Two questions follow:

- **M1.** In which frequency bands does v1 remove or add energy on real 78 rpm transfers, and does it remove as much above 4 kHz from loud passages as from quiet ones?
- **M2.** Does the level of the input change v1's output beyond a change of scale? Training scaled every recording to a peak of 0.95 (`dataset/preprocess.py`, `normalize`), and the live path does not scale uploads (`backend/app/services/wav_io.py`, `load_mono`), so an upload reaches the model at its own level.

## Data

The 10 sides of study 2's acquisition, `data/listening_acquire_1/sources`, each a 96 kHz stereo FLAC from the Great 78 Project, between 164 and 253 seconds long. Each file is read only if its SHA-256 equals the `flac.sha256` recorded for its item in `data/listening_acquire_1/acquisition.json`; any other file, or a mismatch, stops the run before anything is computed.

> **Note:** The Great 78 Project offers its collection "for use in research, teaching, and private study only" (`docs/model-v2-phase0.md`). These sides are used here only to compute figures. No audio made from them is kept or published, and nothing here feeds training, as study 2's rules require.

## The site's path

Each side is converted as the live site converts an upload, then restored as the site restores it:

1. `decode_to_wav` (`backend/app/services/audio_decode.py`) decodes the FLAC with ffmpeg to a 16-bit PCM WAV at 16 kHz, the rate `input_sample_rate` gives for the OpGAN engine, keeping its two channels.
2. `OpGANDenoiserService.denoise` reads that WAV with `load_mono`, which averages the channels, restores it, and writes a 16 kHz 16-bit WAV.

The input `x` of a side is the mono signal `load_mono` returns from the decoded WAV, and its output `y` is the restored WAV as read back. The site's 4 MiB upload limit would refuse these files; this measures the conversion and the engine, not the upload limit.

## M1: band changes

`x` and `y` are cut into consecutive, non-overlapping 2-second frames (32,000 samples); a last frame shorter than that is left out. For each frame, `pair_statistics` (`benchmark/measurements/v2_lsd_bands.py`) is computed with `x` as the reference and `y` as the estimate, using protocol v14's log-spectral distance settings (n_fft 1024 at 16 kHz) and the same six octave bands. With `x` as the reference:

- the **band energy ratio** is `y`'s energy in the band over `x`'s, in dB: negative means v1 removed energy from the band;
- the **signed band difference** is the mean of `y`'s log magnitude minus `x`'s over the band's bins, in dB.

A frame in which `x` or `y` has no energy in the whole frame or in a band has no ratio; it is left out and counted, rather than stopping the run, because real transfers can hold digital silence.

For each frame, the input's own energy in each band is also kept: the sum of the squared STFT magnitudes of `x` over the band's bins.

Frames are ranked by the RMS of `x`. The **loud** frames are the top quarter of a side's frames and the **quiet** frames the bottom quarter, each rounded down, at least one frame each. For each side, the mean of each statistic is reported over all frames, the loud frames and the quiet frames. The **input contrast** of a band is the input's mean band energy over the loud frames divided by its mean over the quiet frames, in dB. Where a band carries music, its level follows the music's loudness and the contrast is well above 0 dB; where it carries mostly surface noise, whose level does not follow the music, the contrast is near 0 dB. Across sides, the mean and the range (lowest and highest side) are reported. With 10 sides and no clean reference, these figures are descriptive, and no interval is computed.

### How M1 will be read

These readings are fixed now. Each is consistent with what it names on these 10 sides, not proof of it. The 3 dB and 1 dB margins are judgements made before the run.

| Pattern, in the mean over sides | What it would be consistent with |
|---|---|
| In the loud frames, band 6's energy ratio is at least 3 dB more negative than every one of bands 1 to 5 | v1 removes more from 4 to 8 kHz than from the rest of the spectrum in loud passages. Read with band 6's input contrast: at 3 dB or more, band 6 carries music on these sides and the pattern fits the "muffled" remark; below 3 dB, band 6 carries mostly surface noise and the pattern fits the removal of that noise, not muffling |
| Band 6's energy ratio in the loud frames lies within 1 dB of its value in the quiet frames | v1 removes about as much above 4 kHz where the music is loud as where it is quiet |
| Band 6's energy ratio in the loud frames is at least 3 dB less negative than in the quiet frames | v1 removes less above 4 kHz where the music is loud |
| Any band's energy ratio is positive in the mean over sides | v1 adds energy in that band |

A pattern that matches none of these is reported as it is.

**Limit.** A real transfer has no clean reference. M1 shows what v1 removes or adds relative to its input; it cannot say whether what it removed was surface noise or music, and the input contrast only indicates which of the two a band mostly holds. The quiet frames may include the start or end of a side, where there is surface noise alone. All 10 sides were recorded between 1911 and 1922, before electrical recording came into general use (background, not checked here), so little music may lie above 4 kHz. The STFT window leaks some energy from just below 4 kHz into band 6's lowest bins, which raises band 6's contrast when the music is loud just below 4 kHz.

## M2: input level

For each side, the peak `p` of `x` is recorded, in dBFS. `x` is then scaled by a gain `g` to five levels, each written as a 16-bit PCM WAV at 16 kHz and restored by `denoise`, as an upload at that level would be:

- the side's own level (`g = 1`);
- the training level, a peak of 0.95, protocol v14's `degradation.ranges.headroom` (`g = 0.95 / p`);
- 6, 12 and 20 dB below the training level.

Each output is divided by its gain. The output at the training level is the reference `r`. For each other level, the measurement reports:

- the SI-SNR of that level's output against `r`, with protocol v14's SI-SNR settings, in dB; a model whose output only scales with its input would give the settings' cap;
- the band energy ratio of that output against `r`, per band, over the whole side.

No level puts a sample beyond full scale: the highest is the training level's peak of 0.95 or the side's own, whichever is higher, and the side's own peak comes from a 16-bit file. A side whose peak is zero has no gain to the training level and stops the run.

### How M2 will be read

Fixed now: if, on any side, the SI-SNR of any level's output against `r` is below 30 dB, input level is taken to change v1's output beyond a change of scale. That leads to a proposal, with its own plan and tests, to scale uploads to the training level before inference on the live site. Otherwise, no change is proposed from M2. The 30 dB threshold is a judgement made before the run.

The side's own level is reported beside the rule: how far real uploads sit from the training level is part of what decides whether a change would matter.

## Output

A run writes `results.json` under `data/v1_real_78/<UTC start>/`, not tracked, holding the inputs' digests, the checkpoint digest, the ffmpeg version, every side's figures and the summaries above. It is written atomically, and a run refuses an output directory that already exists. Decoded and restored audio stay in a temporary directory that is removed when the run ends, whether it succeeds or not. A `--dry-run` checks every input and the checkpoint and writes nothing. The run fetches nothing, and it is approved separately from this document and from its code.

## Limits

- 10 sides, all from study 2's universe of acoustic and early electrical classical 78s; other transfers, instruments and eras may differ.
- One engine path, on the author's machine. The live image's ffmpeg (7.1.5) differs from the Mac's, and decoded lengths differed slightly between them (`audio_decode.py`).
- The figures are signal-level and say nothing about what is audible.
- M2's lower levels add 16-bit quantisation at a lower level, as an upload at that level would carry.
