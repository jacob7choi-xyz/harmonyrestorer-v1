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

> **Note:** `dataset/train.py` still splits its pair directory at random. The split above takes effect only when the training phase changes `train.py` to read the separate validation directory; until then it is not used.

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
