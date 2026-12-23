# Targets and release rules

The targets and rules below were written before the stages they judge. `pipeline/chat_eval.py` scores every model
with the same prompts, and `pipeline/release_table.py` builds the release table from its result files and applies the
rules for the GGUF files. Scores are greedy; the sampled runs (temperature 0.7, top-p 0.9, seeds 1 to 3) are reported
beside them. A paired difference of at least two standard errors counts as beyond noise. The results, including every
target the model missed, are in the model cards.

## Targets for the bf16 model

Fifteen measures carry a target set before post-training. The reference is the unpruned Qwen3.5-2B instruct model run
through the same harness.

| Measure | Target |
|---|---|
| TurkishMMLU, letter logit, 900 items | at least 44 |
| gsm8k-tr, gate prompt, 1,319 items | above 42.0, aim 55 |
| XQuAD-tr F1, gate prompt | at least 55 |
| unanswerable questions answered with "metinde yok", 300 items | at least 90 percent |
| answerable questions wrongly refused, gate prompt | at most 10 percent |
| tool calls, exact match, 150 items | at least 60 |
| tool calls, right function name | at least 90 |
| valid JSON of attempted tool calls | at least 99 percent |
| a call when no offered tool fits, 150 items | at most 5 percent |
| voice replies free of markup, 139 items | at least 98 percent |
| English GSM8K, English MMLU, HumanEval+ in chat form, IFEval prompt strict, IFEval-tr prompt strict | each within 3 points of the reference |

The gate prompts are the fixed one-message prompts used to compare base models before training. Multi-turn tool task
success, words per voice reply and the safety suite are reported without a target.

## Rules for the GGUF files

A quantisation-aware distilled file ships if:

1. the sum of its greedy scores on 11 headline measures (TurkishMMLU, gsm8k-tr and XQuAD-tr F1 with the gate
   prompts, tool-call exact match and function name, multi-turn tool task success, English GSM8K, English MMLU,
   HumanEval+, IFEval and IFEval-tr prompt strict) is at least 97 percent (Q4 files) or 95 percent (Q3_K_M) of the
   bf16 sum;
2. it is not below its plainly quantised twin on any task;
3. it loses at most 3 points against bf16 on Turkish maths and on tool-call exact match.

If it misses, the plain twin is judged on rules 1 and 3, and a file that fails both is not released. No Q3_K_M file
met these rules; the distilled Q3_K_M file is published with its misses stated in the model cards.
