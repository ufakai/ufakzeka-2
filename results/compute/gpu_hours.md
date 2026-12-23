# GPU-hours

Read from run records, namely the trainer clock of the continued-pretraining run, the instance time of the cooldown branch,
and the wall time of every post-training, data and evaluation container, each of which ran one GPU.

| Work | GPU | GPU-hours, runs that produced the release | GPU-hours, all recorded runs |
|---|---|---:|---:|
| Continued pretraining, main run to the branch point (steps 1 to 28,610), trainer clock | GH200 | 242.11 | 242.11 |
| Continued pretraining, cooldown branch (steps 28,610 to 33,378), instance time | GH200 | 39.49 | 39.49 |
| Continued pretraining, cooldown of the main run (not used) and setup overhead | GH200 | 0 | 41.27 |
| Continued pretraining, total | GH200 | 281.60 | 322.87 |
| Post-training and distillation runs up to the safety pass | H100 | 46.45 | |
| Follow-up repair pass | H200 | 0.22 | |
| Q3_K_M distillation | H200 | 3.43 | |
| Post-training and distillation runs, total, smoke checks and discarded arms included in the last column | H100, H200, B200 | 50.10 | 96.56 (77.64 H100, 13.57 H200, 5.35 B200) |
| Sampling, mining and data building for the post-training stages | H100, H200, L40S, L4, A100, B200 | 16.10 | 31.19 |
| Evaluation | H100, H200, L40S, L4, B200 | | 67.17 |
| All recorded post-training, data and evaluation work | | | 194.92 |
| Comparison with other open models, instruct and base | L40S | | 4.39 and 0.94 |

These figures cover the runs with usable time records. Some GPU sessions for data generation, pair sampling, data
scoring, the tokenizer warm-up and early evaluations, and a first pretraining run stopped early, have none and are
not counted, nor is the base model's own pretraining.
