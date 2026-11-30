# Downstream accuracy with a maximum-norm AR memory

## Question

Does keeping each optimized memory inside the input vocabulary's maximum L2 radius change answer accuracy when it replaces the benchmark prompt? The completed PG19 comparison measures reconstruction. The benchmark comparison measures whether the vector supplies information needed to select the correct answer.

## Paired design

Start with HellaSwag and ARC-Challenge on the same original AR checkpoints as the PG19 experiment. Freeze the example list before fitting. Preserve example IDs and option order across conditions. For each example, use the full shared prompt (context or question) as the reconstruction target. Exclude all candidate endings and labels from fitting. Use one vector per prompt across all choices.

Evaluate the intact prompt, a freely optimized memory, and a memory optimized with the maximum vocabulary radius enforced from initialization through each update. Add a cheap prompt-omitted control to measure answerability from the candidates alone. Keep any required BOS and answer formatting consistent. Use fixed-length full-prompt fitting for both optimized conditions, with matched initialization, loss, update budget and selection rule. Retain the best full-prompt reconstruction checkpoint by a prespecified rule regardless of convergence. The primary comparison holds the amount of removed text fixed within each example.

## Implementation and checks

Register the design in the training script. Share the existing norm projection and reuse the HellaSwag and ARC option scorers. Verify on local GPU that both workers train only on prompt IDs, use identical answer-token masks in all arms, and preserve the bound after reload. Check the intact arm against the existing scorer on identical examples. Audit available benchmark artifacts for exact design matches before reusing a control. PG19 embeddings are specific to different texts.

## Analysis and delivery

Select the answer by the highest mean conditional log probability over candidate tokens. Count each example once. Report answer accuracy, capped minus free in percentage points with a paired 95% bootstrap interval, and each arm's gap to intact prompts. Report whole-prompt reconstruction, perfect-reconstruction coverage, norm and prompt length alongside answer quality. Include every selected example in the primary denominator. Report discordant pairs and descriptive results by prompt length. If the capped memory scores near the prompt-omitted control, examine how much predictive information remains above that control.

After the smoke test, run matched benchmark cohorts and retain per-example predictions and option scores. Publish the paired table and evaluation protocol in the new paper's appendix once both cohorts pass the audit. Consider generative MMLU separately to distinguish answer validity from selection accuracy.
