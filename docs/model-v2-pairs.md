# Model v2, Phase 1: training pairs and the clean validation split

This document fixes, before any pair is generated, how model v2's training and validation pairs are made: which clean frames go to each side, how noise is drawn and added, and what is recorded. The noise itself, and its split by uploader, are fixed in `docs/model-v2-noise.md`. Compute, the evaluation rule and training each get their own document later.

> **Note:** When this document was written on 2026-12-05, no model v2 pair had been generated, and no clean frame had been assigned to either side. `docs/model-v2-noise.md` lists pair generation and the clean validation split as separate documents; both are fixed here because the pair generator needs both, and neither is used without the other. The merge of this document is the timestamp for the rules below.

## Why

Four facts, each read or measured before this document was written, shape the rules below.

1. **v1's validation pairs were not held out by frame or recording.** `dataset/train.py` splits whatever pair directory it is given with `random_split` (seed 42) over all pairs. With five variants per frame and 10% of pairs held out, about 41% of frames would have variants on both sides (1 minus 0.9 to the fifth power minus 0.1 to the fifth power). That is a calculation that treats each pair as held out independently, which `random_split` only approximates, not a count of v1's split. Neighbouring frames of one recording would also have been on both sides.
2. **v1's degradation always applied a low-pass filter, and the target was the full-band clean frame.** `random_degradation` in `dataset/noise.py` always enables the low-pass, with a cutoff from 4 to 8 kHz. On the six demo recordings, v1's mean SI-SNR improvement was 6.04 dB with the low-pass and -4.85 dB without it (`docs/model-v2-gain-steps.md`).
3. **The current `dataset/noise.py` is not the code that made v1's pairs.** It scales hiss to the drawn SNR. v1's pairs most likely came from the code at `d8993b2` (ADR 002), which normalised hiss to unit peak and then scaled it as though it had unit power; on 25 of v1's pairs with hiss and the low-pass only, measured on 2026-11-20, the realised hiss SNR was 5.4 to 13.1 dB above the recorded value (median 10.25 dB).
4. **The clean corpus has four performers.** The artist tag of each of the 145 recordings, read on 2026-12-05, names one of four performers (table below). A split by album would put the same performer, and possibly the same room, on both sides.

## Arms

Two pair sets are made from the same clean frames, so that the effect of real noise can be separated from the effect of removing the low-pass:

| Arm | Noise |
|---|---|
| `synthetic` | Synthetic noise only, without the low-pass |
| `mixed` | For each variant, synthetic noise as in `synthetic` or real noise, with equal probability |

A `mixed` variant that draws synthetic noise is the same file as the `synthetic` arm's variant with the same frame and variant number: both use the same seed. The two arms therefore differ only in the variants where `mixed` draws real noise.

Whether both arms are trained, and how they are compared, is decided in the compute and evaluation documents. This document only makes both available.

## Clean audio

The clean audio is the 145 recordings of `benchmark/manifests/training_corpus.json`, and nothing else. The benchmark's test recordings were chosen to be disjoint from these 145, and no listening study item is used as clean audio; adding any other clean audio would need the disjointness checked again.

Before frames are made, each raw file's SHA-256 is computed from its bytes and compared with its entry in that manifest; a missing, extra or different file stops the run. The frames are then rebuilt into a new directory by `dataset/preprocess.py`, unchanged: 16 kHz, mono, peak-normalised per recording to 0.95, cut into 2-second frames without overlap, and frames with an RMS below 0.01 left out. The rebuilt frame count is compared with the 29,240 frames counted in `data/clean_frames` on 2026-12-05, and any difference is reported.

## Clean validation split

The split is by performer, as the recording's `artist` tag gives it (read with soundfile). All of one performer's recordings are on one side.

| Performer (artist tag) | Recordings | Frames in `data/clean_frames` | Share | Side |
|---|---|---|---|---|
| Czech National Symphony Orchestra | 58 | 15,080 | 51.6% | Training |
| Paul Pitman | 26 | 6,479 | 22.2% | Training |
| Musopen String Quartet | 29 | 5,450 | 18.6% | Training |
| Shelley Katz | 32 | 2,231 | 7.6% | Validation |

The validation side is Shelley Katz's 32 recordings (the Goldberg Variations). This is a judgement. Holding out any one performer keeps the two sides' performers disjoint; Shelley Katz has the fewest frames, so this choice keeps the most frames in training, and keeps the orchestra, the quartet and Paul Pitman's Schubert sonatas there. The two Borodin string quartets are tagged with the orchestra's name, and they follow their tag.

The split is written into a manifest that lists each recording's file name, SHA-256, artist tag and side. The manifest's SHA-256 is pinned in code, and its loader refuses any other manifest, as the noise manifest's loader does.

## Noise

### Synthetic

Synthetic noise is `dataset/noise.py`'s `random_degradation` at 16 kHz with its default ranges, with one change: the low-pass is not applied. `random_degradation` gains one option, `include_rolloff`, whose default (`True`) keeps its output unchanged, which a test checks. With `include_rolloff=False`, the cutoff is still drawn, so every other draw is the one the same seed gives with the low-pass, but the filter is not applied.

Everything else is as `random_degradation` draws it:

- hiss always, pink or brown, at an SNR from 5 to 30 dB measured against the signal it is added to;
- crackle on about half the variants, hum on about 30%, saturation on about 40% (drive 0.1 to 0.6);
- the result clipped to [-1, 1].

Saturation is kept. Its gain step was about 1 dB, and a contributor only on the shift-tolerant metric (`docs/model-v2-gain-steps.md`); nothing measured so far shows that removing it is needed.

> **Note:** `docs/model-v2-noise.md` names the synthetic source as `dataset/noise.py` "unchanged". The `include_rolloff` option is the only change to that file, and with its default the file's output is unchanged.

Because of fact 3 above, the hiss here is louder than in v1's pairs at the same recorded SNR.

### Real

Real noise comes only from the clips in `benchmark/manifests/freesound_vinyl_noise.json`, loaded through its pinned loader. Training pairs use only clips whose `split` is `training`, and validation pairs only clips whose `split` is `validation`.

- **Integrity.** Before use, each file's SHA-256 is computed from its bytes and compared with the manifest; any difference stops the run.
- **Isolation.** The generator runs from the repository root under `python -I`, with only the repository root added to `sys.path`, as the manifest builder does. The noise directory is never on `sys.path` and never the working directory.
- **Conversion.** Each file is read as float64, averaged to mono, and resampled to 16 kHz with `librosa.resample` at its default method, as Phase 0 did. Every accepted clip is at least 10 seconds long, so no clip is joined to another.
- **Drawing an excerpt.** An uploader is drawn with weight equal to their clips' total duration, capped at 60 seconds. Then a window start is drawn uniformly from every sample position, in that uploader's clips, at which a whole 2-second window fits.
- **Level.** The excerpt's mean is removed. The excerpt is then scaled so that the clean frame's power over the excerpt's power equals an SNR drawn uniformly from 5 to 30 dB. An excerpt with zero power stops the run.
- **Mixing.** The noisy input is the clean frame plus the scaled excerpt, clipped to [-1, 1]. No synthetic noise is added to a real-noise variant: the clips are recordings of a playback chain, so any hiss or hum of that chain is already in them. No one has listened to check.

The 60-second cap and the 5 to 30 dB range are judgements. The range is the nominal hiss range v1 was trained with (ADR 002). Neither was chosen by measuring or listening to evaluation noise, which `docs/model-v2-noise.md` forbids; Phase 0's 5 to 20 dB grid was not used to choose them.

The cap changes how often each second of noise is reused. The training side has 135,045 pairs per arm if the rebuilt frames number 29,240. If half of them draw real noise, about 135,000 seconds of real noise are drawn from 2,649.8 seconds. Each uploader's share and reuse follow from their capped weight:

| Weighting | Share of the 5 largest training uploaders | Reuse of each second of an uploader's noise |
|---|---|---|
| By duration | 66.7% | 51 times |
| Duration capped at 60 s (used) | 29.4% | 18 to 132 times |
| Equal per uploader | 19.2% | 12 to 494 times |

These figures are estimates from the manifest's durations before any pair was generated; the run reports the realised counts. On the validation side, the cap gives benfractal and kyles about 44% of the draws each and adambrower about 11%, where benfractal holds 76.1% of the validation duration.

## Variants, seeds and records

Each clean frame gets five variants, as v1's did. The seed of variant `v` of frame `i` of a recording is a `numpy.random.SeedSequence` of the base seed 20261205, the recording's SHA-256, `i` and `v`. Separate streams spawned from it decide:

1. the synthetic noise, used identically by both arms;
2. in `mixed`, whether the variant takes real noise;
3. in `mixed`, the uploader, the window and the SNR of the real noise.

For every pair, one line in a JSON Lines file per arm and side records:

- the clean frame and the variant number;
- the noise source;
- for synthetic noise, the drawn parameters; for real noise, the Freesound ID, uploader, window start and SNR;
- the number of samples clipped to [-1, 1].

Each arm and side is written as `clean/` and `noisy/` directories in the layout `dataset/torch_dataset.py` reads (noisy files named `<frame>__vNN.wav`), so the existing loader reads each side unchanged. A manifest for the whole run records the counts, the settings above, and the SHA-256 of the clean split manifest, the noise manifest and every input file.

## Checks before the pairs are used

After generation, and before any training:

1. the pair counts per arm and side match the frame counts times five;
2. every noisy file has its clean frame on the same side;
3. no training pair records a validation uploader or a validation recording, and no validation pair records a training one;
4. every `synthetic` file is byte-identical to the `mixed` file with the same name wherever `mixed` recorded synthetic noise;
5. the clipped-sample totals and the realised real-noise counts per uploader are reported.

The results are added to this document.

> **Note:** Changed on 2026-12-08, after the first run of that day: the checks were strengthened and a verification step added to `dataset/v2_pairs.py`. Check 1 now compares each side's clean and noisy file names with the frames the run was made from, and each record's frame, recording, index and variant with its file's name. Check 2 now compares every clean copy byte for byte with its frame. `check` also compares the frames' samples with the run manifest's frame digest. A run now writes `files.sha256`, in `shasum` format, the SHA-256 of every file under the output directory except the run manifest and the listing itself (the rebuilt frames directory is not listed), and the run manifest records that listing's digest. `verify` refuses a run unless its run manifest has the expected SHA-256 and the files under the output directory are exactly the listed ones with their listed digests; any other file, such as one a file browser adds, makes it refuse. Pairs are to be read for training only after `verify` passes; `dataset/train.py` does not run it yet. The first run of 2026-12-08 was made before these changes and has no listing.

> **Note:** `dataset/train.py` still splits its pair directory at random. The split above takes effect only when the training phase changes `train.py` to read the separate validation directory; until then it is not used.

> **Note:** Changed on 2026-12-08, after the second run of that day: `dataset/train.py` now reads a separate validation directory, given with `--val-pairs`, and only from a pair run that `dataset.v2_pairs.verify` checks before any pair is read. `--verify-root` names the run's root and `--run-sha256` its run manifest's SHA-256, which is given on the command line and not read from the run being checked. Both pair directories must be inside the root and the checkpoint directory outside it. A pair directory holding `pairs.jsonl`, which each side of a run made by `dataset/v2_pairs.py` holds, is refused without these options. Every training run now writes into a new `--checkpoint-dir` and refuses one that exists, so no run replaces `checkpoints/final.pt`. `verify` checks the files once, before training starts; it does not check them again during the run. Which arms are trained, and which validation side selects each arm's checkpoints, are still to be decided in the compute and evaluation documents.

## Results of the first run on 2026-12-08

The pairs were first generated by `dataset/v2_pairs.py` at commit `f383ffe` with no tracked changes, on darwin_arm64 with Python 3.11.17, numpy 2.3.5, scipy 1.17.1, librosa 0.11.0, soundfile 0.14.0 and soxr 1.1.0. The run manifest (`run.json`) has SHA-256 `d8ba796e70d535194a57a94b95a8797c78ce803a209ad930b43a54661c06ba7f`. The frames and pairs are kept locally and are not in the repository. The figures below are read from the run manifest and the JSON Lines records, except two kinds: the frame counts of `data/clean_frames` were counted from that directory on 2026-12-08, and the reuse figures divide by uploader durations from the noise manifest (`benchmark/manifests/freesound_vinyl_noise.json`).

> **Note:** Added on 2026-12-08: the pairs were generated a second time that day, by `dataset/v2_pairs.py` at commit `b0998a4`, which includes the listing and `verify`, with no tracked changes, on the same platform, Python and package versions. Its run manifest has SHA-256 `e180643159cb06f66a56eb20a70ea1e3c8d7cb9de0560d22fc15817b7534ef79` and its `files.sha256` has SHA-256 `ea5c97ac168a30c3981e66712984aa0afd879a84f4f7b3bf7780e5919b351e13`, the digest its run manifest records. `verify` passed on its 350,884 listed files (350,880 WAV files and the four JSON Lines files). Compared with the first run, the two have the same file names apart from the listing; all 350,880 pair WAV files and all 29,240 rebuilt frames have the same sample rate, channels, subtype, length and samples; the four JSON Lines files are byte for byte the same; and the run manifests differ only in `provenance.git_head` and the second run's listing digest. The figures below that are read from the run manifest and the records are the same for both runs. Pairs for training are to be read from the second run, after `verify` passes on it.

### Frames

The rebuild gave 29,240 frames, the same total as `data/clean_frames`:

| Performer (artist tag) | Frames rebuilt | Frames in `data/clean_frames` | Side |
|---|---|---|---|
| Czech National Symphony Orchestra | 15,079 | 15,080 | Training |
| Paul Pitman | 6,479 | 6,479 | Training |
| Musopen String Quartet | 5,450 | 5,450 | Training |
| Shelley Katz | 2,232 | 2,231 | Validation |

The training side has 27,008 frames and the validation side 2,232 (7.63%). Ten recordings have a different frame count from `data/clean_frames`, and the differences sum to zero:

| Recording | Performer | Frames in `data/clean_frames` | Frames rebuilt |
|---|---|---|---|
| Bach, Goldberg Variations, Variation 15 | Shelley Katz | 140 | 141 |
| Beethoven, Egmont Overture | Czech National Symphony Orchestra | 260 | 259 |
| Borodin, In the Steppes of Central Asia | Czech National Symphony Orchestra | 206 | 204 |
| Borodin, String Quartet No. 1, second movement | Czech National Symphony Orchestra | 257 | 256 |
| Brahms, Symphony No. 1, first movement | Czech National Symphony Orchestra | 446 | 444 |
| Mendelssohn, Symphony No. 4, first movement | Czech National Symphony Orchestra | 228 | 227 |
| Schubert, Sonata D. 784, first movement | Paul Pitman | 260 | 259 |
| Schubert, Sonata D. 845, third movement | Paul Pitman | 231 | 232 |
| Tchaikovsky, Symphony No. 6, first movement | Czech National Symphony Orchestra | 411 | 414 |
| Tchaikovsky, Symphony No. 6, third movement | Czech National Symphony Orchestra | 264 | 267 |

The cause of these differences was not examined. The pairs use the rebuilt frames only, and the run manifest records one SHA-256 over a list of every rebuilt frame's name and sample digest.

### Checks

Checks 1 to 4 passed. Each arm holds 135,040 training pairs and 11,160 validation pairs, five per frame. The estimate of 135,045 training pairs above assumed the frame counts of `data/clean_frames`.

### Real noise

In `mixed`, 67,624 of 135,040 training pairs (50.08%) and 5,599 of 11,160 validation pairs (50.17%) took real noise. All 26 training uploaders were drawn, from 685 to 4,079 times each. The realised figures and the estimates made before the run:

| Figure | Estimate | Realised |
|---|---|---|
| Share of the 5 training uploaders with the most duration (Brokenphono, jupiterr, hardcore scm, yfjesse, sapperlapje) | 29.4% | 29.4% |
| Reuse of each second of a training uploader's noise | 18 to 132 times | 18.0 to 139.1 times |
| Validation draws: benfractal, kyles, adambrower | about 44%, 44%, 11% | 43.8%, 44.7%, 11.4% |

Reuse is each uploader's draws times 2 seconds, divided by that uploader's total duration in the noise manifest.

### Samples at the limits

A pair's count is the number of its noisy samples at -1.0 or 1.0 after the clip to [-1, 1], as the run manifest records the definition. It is a count of samples at the limits, which can include a sample that was exactly at a limit before the clip.

| Arm and side | Noise | Pairs | Pairs with any sample at a limit | Samples at a limit | Most in one pair |
|---|---|---|---|---|---|
| `synthetic`, training | Synthetic | 135,040 | 927 (0.69%) | 66,490 | 3,464 |
| `synthetic`, validation | Synthetic | 11,160 | 128 (1.15%) | 9,076 | 1,256 |
| `mixed`, training | Synthetic | 67,416 | 464 (0.69%) | 35,435 | 3,464 |
| `mixed`, training | Real | 67,624 | 2,469 (3.65%) | 11,817 | 168 |
| `mixed`, validation | Synthetic | 5,561 | 63 (1.13%) | 6,578 | 1,256 |
| `mixed`, validation | Real | 5,599 | 844 (15.07%) | 5,157 | 43 |

Real-noise pairs reached a limit more often than synthetic ones; the pairs that did had fewer samples at a limit on average (4.8 in training and 6.1 in validation, against 76.4 and 104.4 for synthetic noise in `mixed`). These counts are reported, not acted on; no pair was removed.

### Corrections to the text above

These were found on 2026-12-08, after the first run. The text above is left as it was written, except the sentence on the frame digest under "Frames", which was corrected in place.

- **The run manifest's inputs.** The run manifest records the SHA-256 of the two pinned manifests, the 145 raw files and the 38 noise files. It does not record the digest of `benchmark/manifests/training_corpus.json`; the clean split manifest carries `corpus_sha256`, a digest over the corpus's per-file digests in filename order, not over that file's bytes.
- **The 10-second floor.** Every accepted clip is at least 10 seconds long (the shortest is 10.517 s), but the floor was applied in stage A screening (`docs/model-v2-noise.md`, criterion 2), not by the generator.
- **78 rpm noise.** One training clip, Freesound 350323, is described in its stage A record as the end of a 78; see the note in `docs/model-v2-noise.md`. No other accepted clip's stage A title or summary mentions a 78 or shellac; no clip has been listened to.
- **The clean recordings.** Nothing in the repository shows that they are modern studio recordings. What can be read is that all 145 carry the date tag 2012.

## Not decided here

- Whether both arms are trained, and on what compute.
- Which validation set each arm's checkpoints are selected on. The two arms' validation sides hold the same clean frames but different noise.
- How v2 is evaluated, and what result counts as an improvement.
- How training is run outside the repository root. `pyproject.toml` packages only `backend*` and `dataset*`, and the generator imports the manifest loaders from `benchmark/`.

## Limits

- No one has listened to the real noise (`docs/model-v2-noise.md`). Several clips' titles describe the end of a record, and needle-lift or tonearm sounds in them were not looked for; no automatic screen is used, because a threshold would have nothing to be calibrated against.
- The real noise is vinyl and other records, not 78 rpm shellac.
- Clean validation is one performer and one work, 7.6% of the frames.
- Validation noise is three uploaders, two of whom are expected to provide about 88% of its draws.
- The synthetic hiss is louder than v1's at the same recorded SNR, so the `synthetic` arm differs from v1 in more than the low-pass.
- The clean frames are modern studio recordings with noise added; they lack the recording character of acoustic-era transfers.
- The two arms show a difference only if the evaluation rule, written later, can detect one.
