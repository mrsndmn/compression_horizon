# Shared-prediction cramming along the native M and XL trajectories

## Hypothesis
Mean recovered prefix length increases with pretraining at each of the larger SPS model sizes.

## Setup
Use the trajectory suites in `scripts.run_native_fixed_cramming.train` and pair the resulting texts with the completed S trajectory and the final checkpoint of each size. Summaries come from the module's `--phase summary`, and the manuscript evidence is exported by `sps_paper.reproduce.export_trajectory`.

## Results
All eight single-job suites completed from snapshot `404cf7aee23a3f35fffbdcef91fff6ef1853db8c`, 48 texts each. Full job identifiers:

- M, 4B: `lm-mpi-job-6fd2040c-e4a2-4db5-83f0-21735bcbf6c7`.
- M, 8B: `lm-mpi-job-2910f605-1407-458e-85a4-64cfc72ed2e1`.
- M, 12B: `lm-mpi-job-9373827e-0f6d-4e70-99b6-8a455ab7cd22`.
- M, 16B: `lm-mpi-job-3eb68109-7d87-4688-aeda-83499ba8e85b`.
- XL, 4B: `lm-mpi-job-abffbf35-26fa-4d27-98ed-639255402924`.
- XL, 8B: `lm-mpi-job-5040adde-4586-4b7c-ad33-4878bba74ffc`.
- XL, 12B: `lm-mpi-job-6b7553ad-e02f-4a76-b839-8414dade0773`.
- XL, 16B: `lm-mpi-job-8f1496e4-5db5-46fa-8b9a-bb7099751ea2`.

Artifacts are under `artifacts/sps_cramming/trajectory_{m,xl}_{4,8,12,16}b/`; the merged per-text evidence for S, M and XL is `sps_paper/data/native_sps_trajectory.csv`, rendered into `tab:pretraining-trajectory`.

Mean recovered lengths at 4B, 8B, 12B, 16B and 20B were 229.92, 231.73, 233.44, 234.13 and 251.60 tokens for M and 233.08, 238.15, 249.25, 248.75 and 278.27 for XL. Every selected prefix replayed exactly under teacher forcing and blind decoding with and without the KV cache, with zero unequal vocabulary logits between cached, growing and full forwards.

From the first to the final snapshot the mean paired gain was 21.69 tokens for M (43 texts up, one tied, four down) and 45.19 for XL (47, 0, 1). M was nearly flat from 4B to 16B (interval gains 1.81, 1.71 and 0.69, with gaining and losing texts nearly balanced at each interval: 25/22, 24/23, 21/24) and then gained 17.48. XL gained 11.10 from 8B to 12B and lost 0.50 from 12B to 16B. M exceeded S on every text at every intermediate snapshot; XL exceeded M on 26 to 43 texts at intermediate snapshots (45 at 20B). Of the 384 fits, 381 reached the total update budget and three XL fits (one at 4B, two at 8B) stopped at the per-stage limit.

## Conclusions
Mean horizons grew across pretraining at both larger sizes, but the within-trajectory increase is not monotone for XL and is concentrated in the final interval for M. The size ordering S < M < XL holds at every snapshot, while the XL-minus-M gap at intermediate snapshots is small relative to the final 26.67 tokens. The 20B point reuses the final-checkpoint cohort, so the last interval also carries the longest update span.

## Changelog

- 2026-12-03. Register the intermediate checkpoints for full-cohort runs.
- 2026-12-23. Audit all eight completed suites, export the combined S/M/XL trajectory evidence and add it to the manuscript.
