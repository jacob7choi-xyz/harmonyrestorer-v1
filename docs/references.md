# References

Research papers relevant to HarmonyRestorer's audio restoration approach, organized by topic. HarmonyRestorer is a blind, time-domain 1D Op-GAN whose generator and discriminator layout follows Ince et al. (2022). Its operator layer is not the generative neuron of that paper or of the Self-ONN paper (Kiranyaz et al. 2020); the note under item 6 describes the difference.

## Core Music Restoration and Historical Recordings

1. **Moliner & Valimaki**: "A Two-Stage U-Net for High-Fidelity Denoising of Historical Recordings" (ICASSP 2022)
   Time-frequency two-stage U-Net targeting shellac/78-RPM artifacts (hiss, crackle, thumps). Strong baseline for historical music denoising.
   [arXiv:2202.08702](https://arxiv.org/abs/2202.08702)

2. **Li et al.**: "Learning to Denoise Historical Music" (ISMIR 2020)
   Multi-scale generator built on a 2D convolutional U-Net over the complex STFT, trained with reconstruction and adversarial losses. Training pairs mix clean music with about 8,900 noise samples extracted from quiet segments of 801 historical recordings.
   [arXiv:2008.02027](https://arxiv.org/abs/2008.02027)

3. **Diffusion-Based Denoising of Historical Recordings** (Colibri/MDIB report)
   First serious treatment of diffusion models for historical audio denoising. Generative counterpart to the U-Net models above for analog artifacts.

4. **Ince et al.**: "Blind Restoration of Real-World Audio by 1D Operational GANs" (2022)
   Time-domain 1D Op-GAN for blind restoration of speech and music corrupted by a random blend of background noise, white Gaussian noise and reverberation. **HarmonyRestorer's generator and discriminator layout follows this paper; its operator layer does not (see the note under item 6).**
   [arXiv:2212.14618](https://arxiv.org/abs/2212.14618)

5. **Boukun et al.**: "A Variational Autoencoder Approach for Denoising and Inpainting" (Interspeech 2024)
   TVAE-based blind zero-shot restoration for denoising and inpainting. Unified generative view of dropouts + noise in music.

## Architecture Foundations (Self-ONNs, Op-GANs, Time vs T-F)

6. **Kiranyaz et al.**: "Self-Organized Operational Neural Networks with Generative Neurons" (2020)
   Core Self-ONN paper: generative neurons whose nodal operators are learned during training. The 1D Op-GAN paper (item 4) builds on it.
   [arXiv:2004.11778](https://arxiv.org/abs/2004.11778)

   > **Note:** HarmonyRestorer's operator layer (`backend/app/models/self_onn.py`) departs from the generative neuron of items 4 and 6. In both papers, a neuron raises its input to the powers 1 to Q, convolves each power with its own kernel and sums the results, a truncated Maclaurin series (item 6, Eqs. 5 and 6; item 4, Eqs. 3 to 6), and tanh activations keep the input near zero, where the series holds (item 6, Section III.A). HarmonyRestorer's layer convolves the input with q kernels, applies a fixed function (linear, sin, cos, tanh or exp) to each result, and mixes them with a softmax over learned weights; LeakyReLU sits between its generator's layers. Item 6 considers building a nodal operator from standard functions such as sin and exp and does not use it, citing stability (Section III.A, Eq. 2). The layer was written this way in the repository's first OpGAN code, and no reason for the choice is recorded. Whether it performs better or worse than the papers' neuron has not been measured.

7. **"Joint Time-Frequency and Time Domain Learning for Speech Enhancement"** (2020)
   Contrasts time-domain vs T-F processing and proposes a joint architecture. Useful conceptual reference when choosing domains for restoration.

## GAN-Based Enhancement and Super-Resolution

8. **Kuleshov et al.**: "Adversarial Audio Super-Resolution with Unsupervised Feature Losses"
   Canonical GAN-based audio super-resolution. Maps low-bandwidth audio to wideband with feature losses from a pre-trained network.

9. **AudioSR**: "AudioSR: Versatile Audio Super-resolution at Scale" (2023)
   Diffusion-based super-resolution for music, speech, and SFX. Upsamples 2-16 kHz bandwidth to 24 kHz / 48 kHz sampling rate.
   [arXiv:2309.07314](https://arxiv.org/abs/2309.07314) | [Project page](https://audioldm.github.io/audiosr/)

10. **FlashSR**: "FlashSR: One-step Versatile Audio Super-resolution via Diffusion" (2025)
    Single-step diffusion for audio SR via diffusion distillation and a specialized SR vocoder. Approx. 22x faster than AudioSR while maintaining quality.
    [arXiv:2501.10807](https://arxiv.org/abs/2501.10807)

11. **"Audio Super-Resolution with Latent Bridge Models"** (OpenReview 2026)
    Latent bridge model for bandwidth extension with arbitrary input-output sampling rates.

## Robust Enhancement and Blind Denoising

12. **Kim et al.**: "HiFi-GAN: High-Fidelity Denoising and Dereverberation Based on Deep Learning"
    GAN-based model mapping noisy/reverberant audio to clean studio-like quality. Architecture and loss design widely reused in music enhancement.

13. **Zhao**: "Robust Speech Enhancement in Noisy and Reverberant Environments Using Deep Neural Networks" (2020)
    Comprehensive study of DNN robustness to noise and reverberation. Good template for evaluating how music models hold up under noise and reverberation.

14. **Madhav et al.**: "Speech Denoising without Clean Training Data: a Noise2Noise Approach"
    Learns denoising from noisy-noisy pairs only. Relevant if clean stems are unavailable for training data.

## Synthetic Data Generation

15. **Li et al.**: training procedure in "Learning to Denoise Historical Music"
    Extracts pure noise from silent sections of historical records and mixes with clean modern music. HarmonyRestorer's v1 pipeline does not do this: it generates its noise (`dataset/noise.py`). This real-noise approach is the one considered for model v2 (`docs/model-v2-phase0.md`; see also entry #2).
    [arXiv:2008.02027](https://arxiv.org/abs/2008.02027)

## Priority Reading Order

For HarmonyRestorer specifically:

1. Ince 2022 (the layout our model follows)
2. Kiranyaz 2020 (the Self-ONN paper behind it)
3. Moliner & Valimaki 2022 (closest competitor to benchmark against)
4. Li 2020 (real-noise pair recipe; v1 generates its noise instead)
5. AudioSR (diffusion-based SR baseline and potential fallback if Op-GAN underperforms on bandwidth restoration)

## Evaluation Metrics

Papers above commonly use these metrics for benchmarking:

- **SDR / SI-SDR**: signal-level improvement; good for source-oriented evaluation
- **PESQ**: perceptual quality; widely used even for non-speech when no better perceptual reference exists
- **STOI**: intelligibility; more relevant for speech but sometimes reported for vocals
- **SI-SNR**: scale-invariant SNR; standard in source separation literature
