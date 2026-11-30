## Hypothesis
A ceiling on the norm of a memory embedding changes the achieved reconstruction length and fixed-length token accuracy.

## Setup
Use the max-norm AR configurations in `scripts.pretrained_sps_worker.train_shard`. Pair each text with its archived unconstrained run.

## Results
The maximum-norm cap reduced the mean teacher-forced horizon from 295.06 to 9.54 tokens for Qwen and from 256.67 to 21.54 for SmolLM2. Mean blind greedy prefixes fell to 8.77 and 16.04 tokens. At the common evaluation length, token accuracy fell by 55.23 and 55.52 percentage points, respectively.

## Conclusions
Both original AR models achieved markedly shorter prefixes with the bound active. Most capped runs exhausted their per-stage budget. See the paired intervals in the manuscript appendix.

## Changelog
- 2026-11-30. Register the maximum vocabulary norm experiment.
- 2026-11-30. Audited both complete cohorts and added paired results to the appendix.
