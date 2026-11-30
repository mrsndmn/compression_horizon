## Hypothesis
A vocabulary-scale memory bound changes multiple-choice accuracy when one vector replaces the entire prompt.

## Setup
Use `scripts.run_ar_norm_benchmarks.train`. Compare the same examples across input conditions and retain every example regardless of reconstruction.

## Results
The cap changed answer accuracy by −0.4 and −2.7 percentage points on HellaSwag and ARC-Challenge for Qwen, and by +4.3 and +2.0 points for SmolLM2. All four paired intervals include zero.

## Conclusions
Bounding the memory reduced mean reconstruction accuracy throughout. Both memory arms scored below intact prompts on both tasks. The paired answer comparisons show no consistent gain from enforcing the cap.

## Changelog
- 2026-11-30. Register paired downstream benchmark runs.
- 2026-12-01. Audited the complete benchmark cohorts and added paired results to the appendix.
