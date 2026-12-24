# Model v2: selected checkpoints

This document records, for each model v2 arm, the checkpoint that the selection rule in `docs/model-v2-evaluation.md` picks, and the last epoch's checkpoint reported beside it. That document requires both selected checkpoints and their SHA-256 digests to be in a commit pushed to the repository before any of its evaluation is run. This is that record.

> **Note:** When this document was written on 2026-12-23, no model v2 checkpoint from these runs had been used to restore, score or play any recording, demo, validation, fresh or otherwise. The only measurement made with them is the selection metric `dataset/train.py` computes on the validation side during training, which is what the rule selects on.

## The runs

Both arms ran on the Compute Engine VM described in `docs/model-v2-gcp-run.md`, from 2026-12-17 12:10 UTC to 2026-12-21 05:26 UTC, 100 epochs each, with no restarts. Both recorded the same `run_sha256`, `e180643159cb06f66a56eb20a70ea1e3c8d7cb9de0560d22fc15817b7534ef79`, in their `train_config.json`, and both were validated on `data/pairs_v2_2/mixed/validation`.

The run directories were copied from the bucket's `runs/v2_synthetic_2/` and `runs/v2_mixed_2/` to `data/training_runs/` on 2026-12-23. All 211 copied objects matched the bucket's size and MD5. The digests below were computed on those local copies.

## Selection

The rule takes, per arm, the epoch with the lowest selection metric in `history.jsonl`, and the earliest such epoch if two are equal. Neither arm has a tie at its minimum.

| Arm | Selected epoch | Selection metric | Last epoch | Selection metric |
|---|---|---|---|---|
| `synthetic` | 92 | 0.130110 | 100 | 0.136241 |
| `mixed` | 97 | 0.129188 | 100 | 0.140840 |

## Checkpoints

Each file is 18,023,391 bytes.

| Arm | Role | File | SHA-256 |
|---|---|---|---|
| `synthetic` | selected | `v2_synthetic_2/epoch_0092.pt` | `8f357e478a786b19673cdaa3e3b79a64c8d28d4cfc332c2f9685a22d41c741ed` | <!-- pragma: allowlist secret -->
| `synthetic` | last epoch | `v2_synthetic_2/epoch_0100.pt` | `5e3821223f9f7fcf7a1847f5cbe1a0b4c3da69e845bc57c694fbc2462cd598df` | <!-- pragma: allowlist secret -->
| `mixed` | selected | `v2_mixed_2/epoch_0097.pt` | `6439737ae1b5aa232b6d91e06188a5140c0fc59c21d2089ceee0324c7427e477` | <!-- pragma: allowlist secret -->
| `mixed` | last epoch | `v2_mixed_2/epoch_0100.pt` | `5dfb86c9ad37bcbb13d12d5dfcb54e88b421880c272856aa1bb27633212affcd` | <!-- pragma: allowlist secret -->

In both arms `best.pt` is byte-identical to the selected file.

> **Note:** Each run directory also holds a `final.pt` (18,023,071 bytes) whose digest differs from its `epoch_0100.pt`: `94f3b5c22211e2a349759295ca9884569bb8666e389f7a41b1d67c519d8467aa` for `synthetic` and `b8b04efb42c4c0eaddb37a7389241e9e38daa9254eb5f27e14a058e98e3ccc73` for `mixed`. `dataset/train.py` writes `final.pt` without the history line it writes into each epoch's checkpoint, which reads as the reason; the files' contents were not compared. Neither `final.pt` is selected or evaluated. <!-- pragma: allowlist secret -->
