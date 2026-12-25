# PST900 — original training records (frozen matched-five-seed experiment)

This archive records the completed local PST900 RGB–thermal comparison, without retraining, selecting results, modifying the MFNet experiments, or uploading any raw images, labels, predictions, or weights. All 15 runs are represented. The original experiment was frozen before the first optimizer step with SHA-256 `159d1941792d0ce5120ae35bb10d068c6f70bd6ba1b2f4110ac83928ea2fa8d8`.

## Directory guide

- `runs/seed{3407..3411}/{ssm,cnn,attention}/epoch{1..5}-updates.json`: **75** original, byte-exact files and **9,000** optimizer-step rows. Every row is an array of five fields: one-based within-epoch update index; number of accumulated microbatches; number of valid supervised pixels in that window; summed pixel-weighted cross-entropy; pre-optimizer-step global L2 gradient norm after normalizing by valid pixels. 120 steps per epoch (119 windows of eight and a tail of four) × five epochs = 600 steps per run. These are not epoch-average-only or curated examples.
- `history.json` per run (15 files): original five epoch summaries; includes weighted CE, augmentation stream hash, internal validation metrics/confusion, observed timing, allocated and reserved GPU memory, and finish timestamps.
- `final.json` per run (15 files): original final checkpoint digest, freeze, seed, arm, parameter count, and history. **No checkpoint binary is uploaded.**
- `paired_inputs_epoch{1,5}.json`: 10 original independent within-seed common-initialization and paired-input-hash receipts.
- `results/per-seed.csv`, `results/summary.json`: original, complete five-seed scientific summaries on the 288-frame official-named heldout partition, including paired differences. `prediction_seal.json` retains the original global receipt for 4,320 predictions; the individual predictions, images, full sample-ID catalog and raw confusion-array payload remain local.
- `PROTOCOL.md`, data/CPU/resume/CUDA/resource-entry/release receipts: original records of protocol and preparation. `freeze.public.json` is a public **derived** copy of the original freeze manifest, with only the private absolute output path replaced and JSON reserialized; the original digest is given in `SHA256_MANIFEST.json`. The source freeze hash recorded in all original run logs is unchanged. This evidence archive is not a runnable source-code release.
- `SHA256_MANIFEST.json`: SHA-256, byte count, Git blob SHA-1, and original SHA-256 for all 128 published evidence files (127 byte-exact originals and one derived freeze). This README and the index itself are not original logs and are outside that self-describing evidence list.

## Dataset, source, and scope

The release actually present in the pinned mirror includes **885** aligned triplets (597 in its train directory and 288 test), rather than the 894 cited by the original publication. We used 478 fit frames + 119 group-separated internal validation frames, preserving all 288 test frames. The author website/source and mirror provenance, CRC/identity checks, deterministic bag holdout, and five class IDs are documented in the protocol and data receipt. The mirror SHA does not attest authoritative equivalence to a separately downloaded original archive.

Same Sigma-Tiny dual encoders, Mamba decoder, pretrained classifier initialization, 480×640 canvas, full FP32, all parameters trainable, constant AdamW, matched seeds and inputs, and fixed fifth-epoch checkpoints. Parent accepted MFNet official-test base: `5555b77918bbcfc67a47262f885b32000ca9b931`. Experiment used bridge commit `4304edcea8eba15926c8720940379b563f4b60e4`, previously accepted comparison `4844924abda45124cac21420becd434c61a1ddf1`, pinned upstream Sigma `98ba3c6938d29169bbd27f91519084bb462561df`; code/init digests are available in the freeze copy. Source scripts, data and weights are intentionally not included.

| Arm | Actual parameters | Test mIoU (5 classes), % | Foreground mIoU, % | mAcc, % |
|---|---:|---:|---:|---:|
| SSM | 48,286,976 | 78.18 ± 2.95 | 72.89 ± 3.67 | 83.24 ± 5.02 |
| CNN | 48,275,744 | 77.13 ± 4.19 | 71.58 ± 5.21 | 81.80 ± 5.75 |
| Attention | 48,296,960 | 75.81 ± 5.03 | 69.93 ± 6.26 | 79.84 ± 6.32 |

Means ± sample SD across all five original seeds, not pixel-weighted pooling across seeds. mAcc is macro-class recall. Paired descriptive resampling used five training seeds and five test bags; see the original summary for all contrasts and intervals. This is same-protocol **within-dataset retraining on a second dataset**, not zero-shot transfer or evidence of state-space universality. Original recorded timings are not benchmark timings (sharing the RTX 3090 was permitted). No additional center-occlusion runs are included.

## Archive audit

Checked all 75 update-file row counts, exact 1–120 indices and accumulation sizes, finite recorded values, historic weighted CE consistency, 600 steps and five epochs per run, seed/arm and freeze identities in every final/history, per-seed common initialization and all five matched augmentation hashes, pinned source-freeze files in the local original experiment, all 15 rows in the original test CSV and summary/seal links. No new model training or evaluation performed for this upload. No code or previous result files were changed. This draft archive is awaiting independent acceptance; do not merge automatically.
