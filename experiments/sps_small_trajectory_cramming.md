# Shared-prediction cramming along the native small SPS trajectory

## Hypothesis

Later pretraining snapshots recover longer prefixes on the same texts under a common cramming budget.

## Setup

Use the trajectory suites in `scripts.run_native_fixed_cramming.train` and compare each text with its existing final-checkpoint measurement from `sps_final_scale_cramming.md`.

## Results

Mean recovered lengths at 4B, 8B, 12B, 16B and 20B were 190.13, 194.08, 196.73, 198.94 and 205.79 tokens. Every selected prefix replayed exactly under teacher forcing and blind decoding with and without the KV cache.

## Conclusions

On this trajectory, the mean increased at every measured interval. Comparing the endpoints, 46 texts improved, one tied and one declined. All measurements reached the total optimizer budget.

## Changelog

- 2026-12-03. Register the intermediate snapshots for comparison with the completed small-model cohort.
- 2026-12-03. Audited the five paired cohorts and added the trajectory to the paper.
