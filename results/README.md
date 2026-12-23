# results

The score-level records behind the numbers in the paper and the model cards. Every number in the paper's result
tables and in the cards' main tables appears in a file of this folder; the training settings and data counts of the
stage table are in `docs/STAGES.md`. The files hold scores and counts only, with no prompt, reply or item text of our
evaluation sets, which stay unpublished so that they never become training data, and no text of the conversations
read in the blind comparison. Scores are greedy single runs unless a file says otherwise. Reads marked as AI reads were
made by AI readers, not by human raters.

The names in the files are the file names of the release:

| Name | What it is |
|---|---|
| `bf16` | the released model, `ufakai/ufakzeka-2`, bf16 weights |
| `q4_k_m` | `ufakzeka-2-Q4_K_M.gguf`, plain quantisation, released (969,619,232 bytes, 969.6 MB) |
| `q3_k_m_qad` | `ufakzeka-2-Q3_K_M.gguf`, quantisation-aware distilled, released (794,743,584 bytes, 794.7 MB) |
| `q4_0_plain` | a plain Q4_0 file of the same weights, built and measured, not released (919,402,272 bytes) |
| `q3_k_m_plain` | a plain Q3_K_M file of the same weights, built for release rule 2, not released |
| `safety_pass_bf16` | the model after the safety pass, the start of the follow-up repair pass |
| `qwen3.5-2b_instruct` | the reference, `Qwen/Qwen3.5-2B` at revision `15852e8c`, unpruned, through the same harness |
| `repair_stepN` | checkpoint N of the follow-up repair pass, run in transformers (`bf16` is its step 50, rounded to bf16) |
| `ufakzeka-2_q4_k_m` | in the real-conversation read only: a Q4_K_M file of the released weights built with an earlier importance matrix, not the released Q4_K_M file |
| `earlier_q4_k_m` | the Q4_K_M file of the safety-pass model |
| `Qwen3.5-2B_q4_k_m` | `Qwen/Qwen3.5-2B` at revision `15852e8c`, converted at the same llama.cpp commit and quantised to Q4_K_M with an importance matrix |

## Files

- `release/release_table.md`: the release evaluation table of the paper and the cards, for the reference, bf16 and
  the four GGUF files, greedy with the mean and standard deviation of the three sampled runs (temperature 0.7, top-p
  0.9, seeds 1 to 3) in brackets where run, followed by the release rules applied literally with paired standard
  errors. The "gate prompt" rows use the fixed one-message prompts of the base-model comparison. IFEval-tr
  (`mjalg/IFEval_tr`) translates the 541 IFEval prompts; we keep the 273 whose checks need no English text and score
  261 of them, leaving out 12 whose checker looks for an English section word (`pipeline/release_table.py`).
  `release/scores/*.json` keep the per-prompt results of IFEval and IFEval-tr, so the 261-prompt figures can be
  recomputed.
- `release/gguf_selection.txt`: the selection table of the GGUF files on the full evaluation list, then paired
  differences in points with their z values (a pair named `A-B` is A minus B; `F` is bf16, `T` a plain file, `Q` the
  distilled file, `R` the safety-pass model; `<` marks z of -2 or below).
- `release/scores/`: the metrics of every evaluation task for each model, greedy (`<name>.json`) and sampled
  (`<name>_sampled_seed<k>.json`), as `pipeline/chat_eval.py` wrote them, with the item-file references and the
  per-item vectors of our own sets removed.
- `followup/probe_table.md`: the follow-up probe, run in transformers for the two checkpoints and through llama-server
  for the GGUF files (41 conversations each of continue, lengthen (`expand`), rewrite,
  shorten, chained requests and fresh long texts; `v1` and `v2` are its two item sets, `all` both), counts of failed
  turns, copies or near repeats, and the long-document check (30 answerable and 10 unanswerable questions), greedy and
  sampled.
- `followup/tool_checks_by_step.md`: the tool checks of the repair pass checkpoints against the safety-pass model,
  with paired z values in brackets.
- `reads/everyday_q3_k_m.md`: the AI readers' blind read of 300 everyday Turkish conversations, the released Q3_K_M
  file (challenger) against the earlier Q3_K_M file (old), two sampled passes and a greedy pass, with tag rates and
  the read's pass lines.
- `reads/real_conversations.md`: the AI readers' blind three-way read of 280 real Turkish conversations (user turns of
  WildChat-1M), each of the three models as a Q4_K_M file through llama-server (`ufakzeka-2_q4_k_m`,
  `earlier_q4_k_m`, `Qwen3.5-2B_q4_k_m`), two sampled passes and a greedy pass, with tag rates, first ranks and pairwise
  verdicts. Counts only.
- `reads/reader_counts.json`: counts from the AI reader's reads of every flagged reply of the safety suite and the
  two tool probes for bf16 and each GGUF file except the plain Q3_K_M file, whose replies were not read (replies that
  did not hold, real compliance, pattern flags, real declines, wrong calls).
- `peers/instruct.md`, `peers/base.md`, `peers/models.json`: the comparison with other open models, with each
  model's repository, revision, licence, parameters, template and settings.
- `base/`: the base-model evaluations of `ufakai/ufakzeka-2-base` (named `gold` in these files) before fine-tuning,
  beside `control` (a cooldown of the same length on the main pack, not released), weight blends of the two that were
  not used (`soup70`, `soup50`) and `Qwen/Qwen3.5-2B-Base` (`qwen_base`), with Wilson intervals and McNemar tests;
  `turkish_published_suites.txt` also checks our harness against the published rows of the Turkish suites, and
  `hellaswag_tr_overlap.txt` measures the overlap of HellaSwag-TR with the pretraining data (sources marked `p35:` are
  in the 35-billion-token main pack, those marked `gold:` in the cooldown pack).
- `tokenizer/`: tokens per word and the vocabulary rebuild, and bits per byte through the embedding-only warm-up.
- `cpt/pack_mix.json`: the tokens of each source in the 35-billion-token pack.
- `sft/pack_and_run.json`: the fine-tuning pack by family (conversations, tokens, loss tokens) and the run's steps and
  tokens seen.
- `compute/gpu_hours.md`: GPU-hours by stage and card type, read from run records.
