# Cramming across final SPS model sizes

## Hypothesis

At the same pretraining token count and cramming step budget, larger SPS models recover longer prefixes from a single optimized prediction embedding. Embedding width also varies with model size.

## Setup

Extend the wide-sum SPS protocol in `scripts.run_native_fixed_cramming.train`. Register the final checkpoints in the training script before submission. Pair texts by token IDs across models. Validate initialization against the prediction embedding of the checkpoint under test. The existing historical-vector equality check assumes the original checkpoint.

Time one full-budget text per model through optimization, serialization and blind replay. Use the same text across pilots. Retain successful pilot results in the main cohort and measure peak GPU memory before distributing the remaining texts.

## Results

On the shared pilot text, S, M and XL recovered 212, 263 and 282 tokens respectively. Each serialized vector reproduced the full selected prefix with teacher forcing and both blind decoders. All three runs reached the total step budget. The full paired cohort is pending.

## Conclusions

Compare paired teacher-forced horizons and exact prefix recovery with blind cached decoding. Report stopping reasons and the fraction that reached the optimizer budget alongside the horizons.

## Changelog

- 2026-12-03. Plan the final-checkpoint comparison and identify the initialization check to adapt before launch.
- 2026-12-03. Verified the three pilots and submitted the remaining paired texts to MLSpace.
