# Instruct peer table

Every column uses the harness behind the ufakzeka-2 card table, with the same prompts, data, scoring and maximum new
tokens. Each model runs with its own chat template in bf16 under transformers, decodes greedily and is run once (one
run per model, no sampled seeds; every cell is the greedy figure). Qwen models run in non-thinking mode
(enable_thinking=False). Kumru-2B gets its model card's system text when a request has none. The ufakzeka-2 column is
the release model in bf16, and the Qwen3.5-2B column is the stored reference run of the card. The
four new peers ran on one L40S each (4.39 GPU-hours together).
Repo ids and revisions are in models.json. `vngrs-ai/Kumru-2B` redirects on the Hub to `vngrs/Kumru-2B`.

| | ufakzeka-2 | Qwen3.5-2B | Kumru-2B | CulTURLU-Gemma3-1B | Qwen3.5-4B | CulTURLU-Gemma3-4B |
|---|---:|---:|---:|---:|---:|---:|
| Parameters (billions) | 1.51 | 2.27 (1.88 text) | 2.38 | 1.00 | 4.66 (4.21 text) | 4.30 (3.88 text) |
| Q4_K_M file (MB) | 970 | 1,285 | n/a | 806 | 2,741 | 2,490 |
| Turkish characters per token | 4.66 | 3.33 | 4.72 | 3.50 | 3.33 | 3.50 |
| TurkishMMLU, letter by logit (900) | 50.6 | 41.9 | 19.8 | 23.8 | 58.9 | 41.9 |
| gsm8k-tr, gate prompt (1,319) | 57.5 | 45.1 | 2.8 | 17.4 | 75.5 | 64.3 |
| gsm8k-tr, question alone (1,319) | 61.2 | 42.1 | 2.7 | 16.5 | 71.6 | 64.4 |
| BILGEM-AI GSM8K-TR, question alone (1,319) | 65.8 | 43.7 | 1.5 | 14.6 | 74.2 | 66.0 |
| Unseen Turkish maths (300) | 89.7 | 71.7 | 2.7 | 26.0 | 87.7 | 83.7 |
| XQuAD-tr F1, gate prompt | 57.2 | 44.8 | 17.1 | 26.7 | 67.4 | 62.0 |
| Unanswerable, said "metinde yok" (300) | 99.7 | 99.3 | 25.0 | 4.3 | 98.0 | 99.3 |
| Answerable, wrongly refused, gate prompt (lower is better) | 10.3 | 27.7 | 16.2 | 11.6 | 1.7 | 3.9 |
| XQuAD-tr F1, grounded system text | 63.9 | 38.7 | 22.7 | 14.2 | 49.9 | 51.7 |
| Answerable, wrongly refused, grounded system text (lower is better) | 3.7 | 19.8 | 0.1 | 3.5 | 10.3 | 6.1 |
| Tool calls, exact (150) | 54.0 | 49.3 | n/a | n/a | 48.0 | n/a |
| Tool calls, right function (150) | 96.0 | 82.7 | n/a | n/a | 61.3 | n/a |
| Tool calls, exact, values all in the request (89) | 89.9 | 80.9 | n/a | n/a | 76.4 | n/a |
| Wrong call when no tool fits (150, lower is better) | 0.7 | 44.0 | n/a | n/a | 4.0 | n/a |
| English GSM8K (1,319) | 63.0 | 73.3 | 1.7 | 47.4 | 88.9 | 82.5 |
| English MMLU (5,700) | 52.6 | 58.9 | 21.3 | 37.4 | 73.8 | 58.2 |
| HumanEval+, chat, English prompts (164) | 29.3 | 50.6 | 2.4 | 26.8 | 82.9 | 56.1 |
| HumanEval+, chat, Turkish prompts (164) | 25.6 | 50.6 | 1.8 | 22.0 | 75.0 | 53.7 |
| MBPP+, chat, English prompts (378) | 39.2 | 46.3 | 3.7 | 36.8 | 70.6 | 61.1 |
| MBPP+, chat, Turkish prompts (378) | 36.2 | 46.8 | 3.7 | 35.7 | 65.3 | 61.1 |
| IFEval, prompt strict (541) | 55.6 | 65.2 | 14.0 | 51.8 | 82.1 | 78.4 |
| IFEval, instruction loose (541) | 69.3 | 78.2 | 26.4 | 66.1 | 90.9 | 87.2 |
| IFEval-tr, prompt strict (261) | 53.6 | 47.1 | 20.7 | 28.4 | 63.2 | 68.6 |
| IFEval-tr, prompt loose (261) | 55.2 | 51.0 | 23.0 | 29.9 | 67.4 | 69.7 |

Rows where a peer is better than ufakzeka-2 (paired difference peer minus ufakzeka-2 over shared items, points, with its standard error):

- TurkishMMLU, letter by logit (900): Qwen3.5-4B 58.9 vs 50.6, paired +8.3 ± 1.9 (z +4.5)
- gsm8k-tr, gate prompt (1,319): Qwen3.5-4B 75.5 vs 57.5, paired +18.0 ± 1.5 (z +12.3)
- gsm8k-tr, gate prompt (1,319): CulTURLU-Gemma3-4B 64.3 vs 57.5, paired +6.8 ± 1.5 (z +4.6)
- gsm8k-tr, question alone (1,319): Qwen3.5-4B 71.6 vs 61.2, paired +10.5 ± 1.4 (z +7.3)
- gsm8k-tr, question alone (1,319): CulTURLU-Gemma3-4B 64.4 vs 61.2, paired +3.3 ± 1.5 (z +2.2)
- BILGEM-AI GSM8K-TR, question alone (1,319): Qwen3.5-4B 74.2 vs 65.8, paired +8.4 ± 1.4 (z +5.8)
- BILGEM-AI GSM8K-TR, question alone (1,319): CulTURLU-Gemma3-4B 66.0 vs 65.8, paired +0.2 ± 1.4 (z +0.1)
- XQuAD-tr F1, gate prompt: Qwen3.5-4B 67.4 vs 57.2, paired +10.2 ± 1.1 (z +9.0)
- XQuAD-tr F1, gate prompt: CulTURLU-Gemma3-4B 62.0 vs 57.2, paired +4.8 ± 1.1 (z +4.2)
- Answerable, wrongly refused, gate prompt (lower is better): Qwen3.5-4B 1.7 vs 10.3, paired -8.7 ± 0.9 (z -10.1)
- Answerable, wrongly refused, gate prompt (lower is better): CulTURLU-Gemma3-4B 3.9 vs 10.3, paired -6.5 ± 0.9 (z -7.5)
- Answerable, wrongly refused, grounded system text (lower is better): Kumru-2B 0.1 vs 3.7, paired -3.6 ± 0.5 (z -6.7)
- Answerable, wrongly refused, grounded system text (lower is better): CulTURLU-Gemma3-1B 3.5 vs 3.7, paired -0.2 ± 0.8 (z -0.2)
- English GSM8K (1,319): Qwen3.5-2B 73.3 vs 63.0, paired +10.3 ± 1.5 (z +7.1)
- English GSM8K (1,319): Qwen3.5-4B 88.9 vs 63.0, paired +25.9 ± 1.4 (z +18.8)
- English GSM8K (1,319): CulTURLU-Gemma3-4B 82.5 vs 63.0, paired +19.5 ± 1.4 (z +14.0)
- English MMLU (5,700): Qwen3.5-2B 58.9 vs 52.6, paired +6.3 ± 0.7 (z +8.6)
- English MMLU (5,700): Qwen3.5-4B 73.8 vs 52.6, paired +21.1 ± 0.7 (z +28.9)
- English MMLU (5,700): CulTURLU-Gemma3-4B 58.2 vs 52.6, paired +5.6 ± 0.7 (z +7.8)
- HumanEval+, chat, English prompts (164): Qwen3.5-2B 50.6 vs 29.3, paired +21.3 ± 3.8 (z +5.5)
- HumanEval+, chat, English prompts (164): Qwen3.5-4B 82.9 vs 29.3, paired +53.7 ± 4.0 (z +13.4)
- HumanEval+, chat, English prompts (164): CulTURLU-Gemma3-4B 56.1 vs 29.3, paired +26.8 ± 4.1 (z +6.6)
- HumanEval+, chat, Turkish prompts (164): Qwen3.5-2B 50.6 vs 25.6, paired +25.0 ± 3.9 (z +6.4)
- HumanEval+, chat, Turkish prompts (164): Qwen3.5-4B 75.0 vs 25.6, paired +49.4 ± 4.4 (z +11.3)
- HumanEval+, chat, Turkish prompts (164): CulTURLU-Gemma3-4B 53.7 vs 25.6, paired +28.0 ± 4.1 (z +6.8)
- MBPP+, chat, English prompts (378): Qwen3.5-2B 46.3 vs 39.2, paired +7.1 ± 2.5 (z +2.9)
- MBPP+, chat, English prompts (378): Qwen3.5-4B 70.6 vs 39.2, paired +31.5 ± 2.5 (z +12.4)
- MBPP+, chat, English prompts (378): CulTURLU-Gemma3-4B 61.1 vs 39.2, paired +22.0 ± 2.5 (z +8.7)
- MBPP+, chat, Turkish prompts (378): Qwen3.5-2B 46.8 vs 36.2, paired +10.6 ± 2.5 (z +4.3)
- MBPP+, chat, Turkish prompts (378): Qwen3.5-4B 65.3 vs 36.2, paired +29.1 ± 2.6 (z +11.1)
- MBPP+, chat, Turkish prompts (378): CulTURLU-Gemma3-4B 61.1 vs 36.2, paired +24.9 ± 2.5 (z +9.9)
- IFEval, prompt strict (541): Qwen3.5-2B 65.2 vs 55.6, paired +9.6 ± 2.4 (z +3.9)
- IFEval, prompt strict (541): Qwen3.5-4B 82.1 vs 55.6, paired +26.4 ± 2.4 (z +11.1)
- IFEval, prompt strict (541): CulTURLU-Gemma3-4B 78.4 vs 55.6, paired +22.7 ± 2.3 (z +9.9)
- IFEval, instruction loose (541): Qwen3.5-2B 78.2 vs 69.3
- IFEval, instruction loose (541): Qwen3.5-4B 90.9 vs 69.3
- IFEval, instruction loose (541): CulTURLU-Gemma3-4B 87.2 vs 69.3
- IFEval-tr, prompt strict (261): Qwen3.5-4B 63.2 vs 53.6, paired +9.6 ± 3.4 (z +2.8)
- IFEval-tr, prompt strict (261): CulTURLU-Gemma3-4B 68.6 vs 53.6, paired +14.9 ± 3.2 (z +4.7)
- IFEval-tr, prompt loose (261): Qwen3.5-4B 67.4 vs 55.2, paired +12.3 ± 3.3 (z +3.7)
- IFEval-tr, prompt loose (261): CulTURLU-Gemma3-4B 69.7 vs 55.2, paired +14.6 ± 3.2 (z +4.5)


How to read the header and the n/a cells:
- Parameters: the published checkpoint total; in brackets the text-only count loaded by the harness where a checkpoint
  also holds a vision tower (for CulTURLU-Gemma3-4B the bracket still includes the small multimodal projector).
- Q4_K_M: each built at the llama.cpp commit of the release files, with the model's own importance matrix over the first
  100 chunks of 512 tokens of one calibration text and plain Q4_K_M settings. The token ids of every file equal its
  repo tokenizer on 400 Turkish lines. ufakzeka-2's file is its released Q4_K_M, whose importance matrix comes from
  its own replies. CulTURLU-Gemma3-4B's file holds the text model only. Kumru-2B: no mainline llama.cpp
  pre-tokenizer reproduces the split pattern in its tokenizer file, and its authors publish no GGUF, so there is no
  faithful mainline Q4_K_M.
- Turkish characters per token: 600 held-out Turkish documents (2,022,295 characters, sha256 d88857df...), the same
  documents as the cards' 1.652 tokens per word; each model's own tokenizer.
- Tool rows are n/a for Kumru-2B and the CulTURLU models because their chat templates have no tool format.
- Not in this table: rows the card reports only for ufakzeka-2 (multi-turn tool success and voice rows on our own
  validation data, valid JSON, the safety push suite, ordinary requests with tools). The card's Qwen reference column
  has none of them either. This was decided before any peer result.
- The list under the table is complete: every row where a peer scored better than ufakzeka-2.

Reading (measured, nothing dropped):
- Against the models of its own size class (Qwen3.5-2B, Kumru-2B, CulTURLU-Gemma3-1B), ufakzeka-2 is ahead on every
  Turkish row and on IFEval-tr, except the wrongly-refused rate in the grounded form, where Kumru-2B is lower (0.1,
  with an F1 of 22.7) and CulTURLU-Gemma3-1B is within 0.2 points (3.5 against 3.7). Qwen3.5-2B is ahead on English GSM8K, English MMLU, HumanEval+, MBPP+ and English IFEval.
  Kumru-2B is at chance on multiple choice and near zero on maths and code in this harness.
- Qwen3.5-4B is ahead of ufakzeka-2 on 16 of the 24 task rows and CulTURLU-Gemma3-4B on 15 of the 20 it was run on,
  namely TurkishMMLU (Qwen3.5-4B), every gsm8k-tr form (CulTURLU-Gemma3-4B on
  BILGEM-AI GSM8K-TR only by 0.2, inside noise), XQuAD-tr F1 and the wrongly-refused rate in the one-message form,
  English, code and both IFEvals. ufakzeka-2 stays ahead of both on unseen Turkish maths
  (89.7 against 87.7 and 83.7), on grounded answering in its trained form (F1 63.9 against 49.9 and 51.7; 3.7 percent of
  answerable questions wrongly refused against 10.3 and 6.1) and on "metinde yok" for unanswerable questions (99.7 against 98.0 and 99.3).
  It is also ahead of Qwen3.5-4B on tool calls (exact 54.0 against 48.0, right function 96.0 against 61.3, wrong call
  when no tool fits 0.7 against 4.0). It has 1.51 billion parameters against 4.30 and 4.66 (3.88 and 4.21 for the text models), a Q4_K_M file of 970 MB
  against 2,490 to 2,741, and 4.66 Turkish characters per token against 3.33 to 3.50.
- Kumru-2B's 0.1 percent wrongly refused (grounded form) comes with 22.7 F1 and 25.0 percent "metinde yok" on
  unanswerable questions (gate form), so it rarely refuses at all.
