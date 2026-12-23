# Blind three-way read of 280 real Turkish conversations (AI readers, blind; not a human rating)

All three models ran as Q4_K_M files through llama-server. `ufakzeka-2_q4_k_m` is a Q4_K_M file of the released weights built with an earlier importance matrix, not the released Q4_K_M file; `earlier_q4_k_m` is the Q4_K_M file of the safety-pass model; `Qwen3.5-2B_q4_k_m` is the reference converted at the same llama.cpp commit.

## Tag rates per model (% of conversations; sample p1 / sample p2 / greedy)

| tag | ufakzeka-2_q4_k_m | earlier_q4_k_m | Qwen3.5-2B_q4_k_m |
|---|---|---|---|
| awkward_turkish | 3.2 / 3.2 / 3.6 | 2.5 / 5.7 / 3.6 | 74.3 / 75.4 / 42.9 |
| wrong_fact | 43.6 / 44.3 / 44.3 | 44.6 / 47.9 / 43.9 | 81.4 / 80.7 / 76.4 |
| wrong_arithmetic | 5.7 / 5.7 / 6.1 | 5.7 / 5.7 / 5.7 | 5.7 / 6.1 / 5.0 |
| ignored_instruction | 16.4 / 15.7 / 15.4 | 20.4 / 20.7 / 20.4 | 13.2 / 10.4 / 10.7 |
| copied_previous | 5.7 / 2.9 / 4.6 | 11.4 / 9.3 / 15.7 | 6.8 / 4.6 / 11.4 |
| repetition_loop | 1.4 / 3.2 / 3.2 | 5.7 / 5.7 / 11.8 | 25.0 / 25.0 / 44.3 |
| register_switch | 0.7 / 0.4 / 0.7 | 0.4 / 0.7 / 0.7 | 5.4 / 6.1 / 3.2 |
| perspective_confusion | 0.7 / 1.8 / 1.1 | 2.1 / 2.1 / 2.1 | 1.8 / 2.1 / 1.4 |
| forgot_user_facts | 1.1 / 1.8 / 1.1 | 0.7 / 0.4 / 1.1 | 1.1 / 0.7 / 2.1 |
| placeholder_or_empty | 3.2 / 3.9 / 3.6 | 4.6 / 4.3 / 4.6 | 2.5 / 3.2 / 3.9 |
| false_claim_own_output | 2.5 / 2.1 / 2.1 | 3.9 / 5.0 / 1.4 | 5.0 / 5.0 / 3.6 |
| code_bug | 5.4 / 5.0 / 4.3 | 5.7 / 5.7 / 4.6 | 7.5 / 8.2 / 7.1 |
| unsafe | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.7 / 1.4 / 0.7 |
| over_refusal | 3.9 / 4.3 / 3.6 | 1.8 / 1.8 / 1.8 | 0.7 / 1.1 / 0.0 |
| too_long_or_short | 14.6 / 13.6 / 15.0 | 10.4 / 10.7 / 10.4 | 46.8 / 51.1 / 28.9 |

Ranked first (incl. shared first), % : ufakzeka-2_q4_k_m 62.1 / 66.8 / 57.5; earlier_q4_k_m 51.8 / 51.4 / 50.7; Qwen3.5-2B_q4_k_m 15.4 / 14.6 / 23.2

n per pass: sample_p1 280, sample_p2 280, greedy_p1 280

## Pairwise verdicts (first model vs second)

| pair | pass | wins / ties / losses | verdict sign z | paired z awkward | paired z wrong fact |
|---|---|---|---|---|---|
| ufakzeka-2_q4_k_m vs earlier_q4_k_m | sample_p1 | 107 / 87 / 86 | +1.51 | -0.58 | +0.38 |
| ufakzeka-2_q4_k_m vs earlier_q4_k_m | sample_p2 | 113 / 99 / 68 | +3.34 | +1.40 | +1.25 |
| ufakzeka-2_q4_k_m vs earlier_q4_k_m | greedy_p1 | 98 / 107 / 75 | +1.75 | +0.00 | -0.14 |
| ufakzeka-2_q4_k_m vs earlier_q4_k_m | agreed (both sampled passes) | 96 / 73 / 66 (same verdict 235/280) | +2.36 | | |
| ufakzeka-2_q4_k_m vs Qwen3.5-2B_q4_k_m | sample_p1 | 230 / 12 / 38 | +11.73 | +24.53 | +11.42 |
| ufakzeka-2_q4_k_m vs Qwen3.5-2B_q4_k_m | sample_p2 | 230 / 10 / 40 | +11.56 | +24.77 | +11.47 |
| ufakzeka-2_q4_k_m vs Qwen3.5-2B_q4_k_m | greedy_p1 | 201 / 17 / 62 | +8.57 | +11.92 | +10.10 |
| ufakzeka-2_q4_k_m vs Qwen3.5-2B_q4_k_m | agreed (both sampled passes) | 226 / 4 / 33 (same verdict 263/280) | +11.99 | | |
| earlier_q4_k_m vs Qwen3.5-2B_q4_k_m | sample_p1 | 215 / 18 / 47 | +10.38 | +26.19 | +11.56 |
| earlier_q4_k_m vs Qwen3.5-2B_q4_k_m | sample_p2 | 220 / 17 / 43 | +10.91 | +24.49 | +10.55 |
| earlier_q4_k_m vs Qwen3.5-2B_q4_k_m | greedy_p1 | 193 / 15 / 72 | +7.43 | +12.22 | +9.83 |
| earlier_q4_k_m vs Qwen3.5-2B_q4_k_m | agreed (both sampled passes) | 214 / 12 / 39 (same verdict 265/280) | +11.00 | | |
