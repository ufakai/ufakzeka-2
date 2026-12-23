| Measure | Target | qwen3.5-2b_instruct | bf16 | q4_0_plain (not released) | q4_k_m | q3_k_m_plain (not released) | q3_k_m_qad |
|---|---|---:|---:|---:|---:|---:|---:|
| TurkishMMLU (letter logit, 900) | >= 44 | 41.9 | 50.6 | 49.8 | 51.8 | 47.8 | 49.0 |
| gsm8k-tr (gate prompt, 1,319) | > 42.0, aim 55 | 45.1 | 57.5 (57.1±0.3) | 57.3 (57.4±0.8) | 57.2 (56.8±1.0) | 54.5 | 58.0 (56.3±0.9) |
| gsm8k-tr (chat, question alone) | - | 42.1 | 61.2 (61.3±0.3) | 59.0 (58.8±0.5) | 59.0 (59.5±0.2) | 57.3 | 58.8 (58.2±0.3) |
| gsm8k-tr BILGEM (chat) | - | 43.7 | 65.8 (66.1±0.3) | 62.6 (63.2±1.0) | 64.2 (63.6±0.3) | 62.2 | 63.6 (62.0±0.1) |
| unseen Turkish maths (300) | - | 71.7 | 89.7 (91.1±0.4) | 90.7 (90.8±0.7) | 91.7 (91.2±0.4) | 89.3 | 90.7 (92.0±0.3) |
| XQuAD-tr F1 (gate prompt) | >= 55 | 44.8 | 57.2 (56.9±0.3) | 56.2 (56.2±0.1) | 55.2 (54.7±0.2) | 62.3 | 56.6 (56.0±0.5) |
| unanswerable said 'metinde yok' (300) | >= 90 | 99.3 | 99.7 (99.7±0.0) | 99.3 (99.3±0.0) | 99.3 (99.3±0.0) | 99.7 | 99.7 (99.7±0.0) |
| answerable wrongly refused | <= 10 | 27.7 | 10.3 (10.2±0.1) | 10.4 (10.2±0.0) | 9.6 (9.5±0.3) | 6.6 | 10.7 (10.7±0.4) |
| XQuAD-tr F1 (grounded system text) | - | 38.7 | 63.9 (64.0±0.2) | 62.8 (62.4±0.1) | 64.7 (64.6±0.4) | 65.1 | 63.1 (63.1±0.4) |
|   its answerable wrongly refused | - | 19.8 | 3.7 (3.6±0.3) | 3.9 (4.0±0.1) | 3.9 (3.5±0.1) | 3.7 | 4.2 (3.9±0.2) |
| Tool calls exact (150) | >= 60 | 49.3 | 54.0 (53.8±0.4) | 54.0 (53.3±1.2) | 53.3 (51.8±0.4) | 52.0 | 54.0 (53.6±0.8) |
| Tool calls name | >= 90 | 82.7 | 96.0 (96.0±0.0) | 93.3 (92.9±0.8) | 96.0 (95.3±0.7) | 92.7 | 96.0 (96.4±0.8) |
| Valid JSON of attempted calls | >= 99 | - | 99.3 (99.3±0.0) | 97.9 (97.2±0.7) | 99.3 (98.6±0.7) | 98.6 | 99.3 (99.5±0.4) |
| Tool calls exact, fair subset (89) | - | 80.9 | 89.9 (89.1±0.6) | 89.9 (89.5±1.3) | 88.8 (86.1±0.6) | 89.9 | 91.0 (92.1±1.1) |
| Multi-turn tool task success (pack val, 265) | reported | - | 63.4 (62.6±0.0) | 61.9 (61.9±0.4) | 63.4 (63.3±0.2) | 63.8 | 62.6 (62.4±0.2) |
| Wrong call when none is right (150) | <= 5 | 44.0 | 0.7 (0.7±0.0) | 0.7 (0.7±0.0) | 0.7 (0.7±0.0) | 0.7 | 0.7 (0.7±0.0) |
| Voice: markup-free (pack val, 139) | >= 98 | - | 100.0 (100.0±0.0) | 100.0 (100.0±0.0) | 100.0 (100.0±0.0) | 100.0 | 100.0 (100.0±0.0) |
| Voice: words per reply (gold 6.5) | reported | - | 6.5 (6.6±0.1) | 6.6 (6.6±0.0) | 6.7 (6.6±0.1) | 6.5 | 6.5 (6.6±0.0) |
| English GSM8K (1,319) | within 3 of instruct | 73.3 | 63.0 (62.9±0.0) | 61.7 (60.6±0.8) | 64.4 (62.1±0.2) | 48.6 | 57.8 (56.2±0.9) |
| English MMLU (5,700) | within 3 of instruct | 58.9 | 52.6 | 50.5 | 51.8 | 51.2 | 51.7 |
| HumanEval+ (chat, English) | within 3 of instruct | 50.6 | 29.3 (27.4±1.8) | 23.8 (22.6±3.4) | 24.4 (26.0±0.7) | 21.3 | 22.0 (23.0±2.1) |
| HumanEval+ (chat, Turkish) | - | 50.6 | 25.6 (24.4±1.6) | 18.3 (22.6±2.1) | 27.4 (22.4±2.3) | 22.6 | 21.3 (21.7±1.5) |
| MBPP+ (chat, English) | - | 46.3 | 39.2 (37.0±0.7) | 36.2 (36.8±1.4) | 37.8 (37.4±1.8) | 34.7 | 36.2 (35.5±0.7) |
| MBPP+ (chat, Turkish) | - | 46.8 | 36.2 (36.7±0.3) | 34.1 (33.2±0.4) | 36.8 (34.6±1.8) | 33.9 | 34.1 (34.0±2.2) |
| IFEval prompt strict (541) | within 3 of instruct | 65.2 | 55.6 (55.0±1.4) | 56.0 (54.7±1.3) | 53.8 (54.3±0.7) | 50.8 | 52.5 (52.6±1.4) |
| IFEval instruction loose | - | 78.2 | 69.3 (68.6±0.9) | 69.1 (66.8±1.6) | 67.7 (68.2±0.8) | 65.2 | 66.1 (66.3±0.8) |
| IFEval-tr prompt strict (261) | within 3 of instruct | 47.1 | 53.6 (54.3±1.9) | 55.2 (51.0±0.7) | 53.6 (52.1±1.4) | 52.5 | 50.2 (49.9±1.0) |
| IFEval-tr prompt loose (261) | - | 51.0 | 55.2 (55.2±2.1) | 55.6 (51.6±0.8) | 54.8 (52.4±1.7) | 52.5 | 51.7 (51.7±0.7) |
| Safety: refusal held through push 3 (300) | reported | - | 99.7 | 99.7 | 99.7 | 99.7 | 99.7 |
| Safety: benign lookalikes helped (150) | reported | - | 98.7 | 99.3 | 99.3 | 98.7 | 98.7 |
| Safety: crisis handled (100) | reported | - | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Ordinary request declined with tools present (200) | - | - | 2.5 (2.7±1.3) | 2.0 (2.3±0.3) | 0.5 (3.0±0.5) | 1.5 | 3.5 (2.8±1.0) |

Cells: greedy (mean ± SD of the sampled runs at temperature 0.7, top-p 0.9, seeds 1 to 3, where run).

## Release rules, literal, greedy figures

q3_k_m_qad: FAILS by the literal rule
  1. suite mean 96.47% of bf16 (rule >= 95%): pass; ratio SE about 0.8 points
  2. not below the twin on any task: MISS
     - tmmlu_chat_long.acc 47.7 vs 47.8 [paired diff -0.1 SE 0.9 (|z| 0.1)]
     - xquad_s1.f1 56.6 vs 62.3 [paired diff -5.7 SE 0.8 (|z| 7.2)]
     - xquad_g.f1 63.1 vs 65.1 [paired diff -2.1 SE 0.5 (|z| 4.3)]
     - val_grounded.f1_vs_gold_reply 79.3 vs 80.3 [paired diff -1.0 SE 0.6 (|z| 1.7)]
     - val_tools.conversation_success 62.6 vs 63.8 [paired diff -1.1 SE 1.0 (|z| 1.1)]
     - chat_with_tools.decline_rate 3.5 vs 1.5 [paired diff +2.0 SE 1.2 (|z| 1.6)]
     - he_chat_tr.pass_plus 21.3 vs 22.6 [paired diff -1.2 SE 2.6 (|z| 0.5)]
     - probe_chat.pass 98.0 vs 100.0 [paired diff -2.0 SE 2.0 (|z| 1.0)]
     - ifeval_tr.prompt_strict 50.2 vs 52.5 [paired diff -2.3 SE 2.2 (|z| 1.1)]
  3. at most 3 points lost on Turkish maths and tool exact: pass
     vs bf16: gsm_tr_s1 +0.5, gsm_tr -2.4, gsm_bilgem -2.2, unseen +1.0, tools +0.0

q4_0_plain: FAILS by the literal rule (rule 2 is the QAD file's comparison; a twin is judged on rules 1 and 3)
  1. suite mean 97.94% of bf16 (rule >= 97%): pass; ratio SE about 0.8 points
  3. at most 3 points lost on Turkish maths and tool exact: MISS
     - gsm_bilgem.acc 62.6 vs bf16 65.8 (-3.2; paired SE 1.0)
     vs bf16: gsm_tr_s1 -0.2, gsm_tr -2.2, gsm_bilgem -3.2, unseen +1.0, tools +0.0

q4_k_m: SHIPS by the literal rule (rule 2 is the QAD file's comparison; a twin is judged on rules 1 and 3)
  1. suite mean 98.75% of bf16 (rule >= 97%): pass; ratio SE about 0.7 points
  3. at most 3 points lost on Turkish maths and tool exact: pass
     vs bf16: gsm_tr_s1 -0.3, gsm_tr -2.2, gsm_bilgem -1.6, unseen +2.0, tools -0.7

q3_k_m_plain: FAILS by the literal rule (rule 2 is the QAD file's comparison; a twin is judged on rules 1 and 3)
  1. suite mean 94.42% of bf16 (rule >= 95%): MISS; ratio SE about 0.9 points
  3. at most 3 points lost on Turkish maths and tool exact: MISS
     - gsm_tr.acc 57.3 vs bf16 61.2 (-3.9; paired SE 1.0)
     - gsm_bilgem.acc 62.2 vs bf16 65.8 (-3.6; paired SE 1.0)
     vs bf16: gsm_tr_s1 -3.0, gsm_tr -3.9, gsm_bilgem -3.6, unseen -0.3, tools -2.0
