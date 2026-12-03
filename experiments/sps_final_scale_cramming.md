# Cramming across final SPS model sizes

## Hypothesis

At the same pretraining token count and cramming step budget, larger SPS models recover longer prefixes from a single optimized prediction embedding. Embedding width also varies with model size.

## Setup

The experiment registry and training function are in `scripts.run_native_fixed_cramming.train`. All models used the same tokenized texts and each checkpoint's native prediction embedding. The full-budget pilot for each model counts toward its cohort.

## Results

Across the same 48 texts, mean recovered prefixes were 205.79 tokens for S, 251.60 for M and 278.27 for XL. M exceeded S on every text. XL exceeded M on 45, tied on two and recovered five fewer tokens on one. Every selected prefix replayed exactly under teacher forcing and blind decoding with and without the KV cache.

Training and validation took 44.82 A100-hours for the main wave and 45.79 including the pilots. From the first main submission to the last saved completion, 6 h 35 min elapsed.

## Conclusions

Larger checkpoints achieved longer mean horizons under the common optimizer budget. All 144 measurements exhausted that budget, so the capacity ceiling remains open. Embedding width increased along with model size.

## Changelog

- 2026-12-03. Plan the final-checkpoint comparison and identify the initialization check to adapt before launch.
- 2026-12-03. Verified the three pilots and submitted the remaining paired texts to MLSpace.
- 2026-12-03. Audited the complete paired cohort, blind replay, stop reasons and runtime.
