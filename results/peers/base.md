# Base-to-base peer table

Same scripts, same item files and the same scoring for every column. Plain few-shot completion or likelihood, no chat
template, bf16 (bits per byte: fp32 weights under bf16 autocast), one greedy run per model, each model with its own
tokenizer. ± is the 95 percent Wilson half-width. The ufakzeka-2-base column and the Qwen3.5-2B-Base columns of blocks B
and C are the stored runs behind the ufakzeka-2-base model card. Qwen3.5-2B-Base in block A and every Kumru-2B-Base cell are new runs
of the same code on one L40S (0.94 GPU-hours for the two models together). Kumru-2B-Base is `vngrs/Kumru-2B-Base` (the requested `vngrs-ai` name redirects there).

| | ufakzeka-2-base | Qwen3.5-2B-Base | Kumru-2B-Base |
|---|---:|---:|---:|
| Parameters (billions) | 1.51 | 2.27 (1.88 text) | 2.38 |
| Turkish characters per token | 4.66 | 3.33 | 4.72 |
| Revision | step 33,378 | b1485b2f | 55711ea2 |
| Licence | Apache-2.0 | Apache-2.0 | Apache-2.0 |

Characters per token: the 600 held-out Turkish documents behind the cards' tokenizer figures (2,022,295 characters,
sha256 d88857df...). No GGUF is published for any base model in this table, so there is no Q4_K_M column; the
instruct table gives the Q4_K_M sizes of the chat models.

## A. Turkish few-shot and bits per byte (bench_final tasks)

| Task (form, items) | ufakzeka-2-base | Qwen3.5-2B-Base | Kumru-2B-Base |
|---|---:|---:|---:|
| TurkishMMLU test (letter logit, 900) | 44.7 ±3.2 | 44.2 ±3.2 | 20.7 ±2.6 |
| gsm8k-tr test (4-shot, 1,315) | 45.6 ±2.7 | 36.7 ±2.6 | 2.2 ±0.8 |
| unseen Turkish maths (4-shot, 296) | 88.9 ±3.6 | 60.5 ±5.5 | 2.0 ±1.7 |
| XQuAD-tr (4-shot, 1,175 answerable) F1 | 61.4 | 52.2 | 21.2 |
| XQuAD-tr EM | 45.9 ±2.8 | 38.6 ±2.8 | 11.7 ±1.8 |
| XQuAD-tr unanswerable said "metinde yok" (300) | 23.0 ±4.7 | 90.7 ±3.3 | 21.7 ±4.6 |
| bits per byte, held-out tr documents (lower is better) | 0.6279 | 0.9790 | 0.6803 |
| bits per byte, held-out en documents (lower is better) | 0.9890 | 0.9628 | 1.1443 |
| bits per byte, held-out math documents (lower is better) | 0.4051 | 0.3241 | 0.8143 |
| bits per byte, held-out code documents (lower is better) | 0.5267 | 0.4494 | 0.5322 |

## B. English and code (bench_encode)

| Task (form, items) | ufakzeka-2-base | Qwen3.5-2B-Base | Kumru-2B-Base |
|---|---:|---:|---:|
| MMLU (5-shot, 5,700) | 54.3 ±1.3 | 56.5 ±1.3 | 26.5 ±1.1 |
| ARC-Challenge (0-shot, 1,172) acc | 42.2 ±2.8 | 44.5 ±2.8 | 19.5 ±2.3 |
| ARC-Challenge acc_norm | 45.4 | 46.0 | 23.5 |
| WinoGrande (5-shot, 1,267) | 63.0 ±2.7 | 66.4 ±2.6 | 51.7 ±2.7 |
| HellaSwag (0-shot, 10,042) acc | 45.5 ±1.0 | 49.2 ±1.0 | 32.5 ±0.9 |
| HellaSwag acc_norm (per byte) | 60.7 | 66.0 | 38.2 |
| HumanEval+ (completion, greedy pass@1, 164) | 17.1 ±5.7 | 29.3 ±6.9 | 3.0 ±2.8 |
| MBPP+ (completion, greedy pass@1, 378) | 4.0 ±2.0 | 43.4 ±5.0 | 4.8 ±2.2 |
| MBPP original 3 asserts | 5.0 | 51.3 | 5.3 |
| GSM8K (4-shot, flexible extract, 1,319) | 51.5 ±2.7 | 64.8 ±2.6 | 1.9 ±0.7 |

## C. Turkish suite (bench_tr_b, settings matched to the published Qwen3.5-2B-Base row)

| Task (form, items) | ufakzeka-2-base | Qwen3.5-2B-Base | Kumru-2B-Base |
|---|---:|---:|---:|
| ARC-TR (text, 5-shot, acc_norm, 1,167) | 46.9 ±2.9 | 38.4 ±2.8 | 25.5 ±2.5 |
| GSM8K-TR (5-shot, strict, 1,319) | 42.4 ±2.7 | 31.0 ±2.5 | 2.0 ±0.8 |
| HellaSwag-TR (text, 0-shot, acc, 1,554); overlaps ufakzeka-2-base pretraining data | 71.7 ±2.2 | 39.5 ±2.4 | 30.1 ±2.3 |
| PIQA-TR (text, 0-shot, acc_norm, 1,838) | 71.3 ±2.1 | 59.9 ±2.2 | 49.2 ±2.3 |
| Global-MMLU tr (0-shot letter, 14,042) | 41.3 ±0.8 | 45.4 ±0.8 | 25.0 ±0.7 |
| Belebele tur_Latn (0-shot letter, 900) | 54.9 ±3.2 | 62.4 ±3.2 | 26.7 ±2.9 |
| XCOPA tr (0-shot, 600) | 69.0 ±3.7 | 58.5 ±3.9 | 54.2 ±4.0 |
| four-task average | 58.07 | 42.20 | 26.73 |

Bits per byte: each document is scored after one prefix token, the model's end-of-text token for ufakzeka-2-base and
Qwen3.5-2B-Base (`<|endoftext|>`, as in training) and the BOS token for Kumru-2B-Base (`<BOS>`); documents are cut at
4,096 tokens. In the new runs that cut touched one Kumru code document and nothing else; the stored ufakzeka-2-base run
did not record it for English, maths and code, and no Turkish document is longer than 2,004 tokens with any of these
tokenizers, so the Turkish row is uncut for every model.

Reading notes (all measured, nothing dropped):
- Kumru-2B-Base is at or near chance on every multiple-choice task in both languages (TurkishMMLU 20.7 with five
  options, ARC-TR 25.5, Global-MMLU tr 25.0, Belebele 26.7, PIQA-TR 49.2, XCOPA 54.2) and near zero on maths. Its
  Turkish bits per byte (0.680) is close to ufakzeka-2-base's 0.628.
- Qwen3.5-2B-Base is ahead of ufakzeka-2-base on English and code, on Global-MMLU tr and Belebele, and on unanswerable
  XQuAD-tr questions (says "metinde yok" on 90.7 percent against 23.0). It is level on TurkishMMLU in the letter-logit
  form (44.2 against 44.7). It is lower on 4-shot gsm8k-tr (36.7 against 45.6), unseen Turkish maths (60.5 against
  88.9) and XQuAD-tr F1 (52.2 against 61.4), and has much higher Turkish bits per byte (0.979 against 0.628).
- Bits per byte depends on no tokenizer, so it compares models directly. Our Qwen3.5-2B-Base run reproduces the
  earlier unpruned figures for English (0.963 against 0.962) and code (0.449 against 0.448).
- HellaSwag-TR overlaps ufakzeka-2-base's pretraining data (see the ufakzeka-2-base model card); its 71.7 there does not measure
  generalisation.
