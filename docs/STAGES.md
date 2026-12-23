# Training stages of ufakzeka-2

Every stage of the released model, in order, with the code that ran it and its settings. Each training run used one
GPU and a single seed. A trainer reads its start model as a Hugging Face folder (`--init-hf`) with an fp32 state
dict over it (`--init-state`), a pack built by the matching `*_data.py` module or pipeline script (`--pack`) and a
run folder (`--run-dir`); the settings below are the ones the runs used, apart from paths, logging and the cost guard.
After each of the seven stages from DPO round 1 through the safety pass, the kept model is a weight average of a
trained checkpoint and the model the stage started from (`pipeline/blend.py`), with the weight chosen by per-question
comparisons against that model. Three stages are exceptions. DPO round 1 was chosen under an earlier rule with fixed
point limits, the tool-decline fix was kept 2.7 points down on safety refusals where its line allowed 2, and the
safety pass lost unseen maths beyond noise.

## 1. Base model, runtime check and vocabulary

`Qwen/Qwen3.5-2B-Base` at revision `b1485b2fa6dfa1287294f269f5fb618e03d52d7c`. `pipeline/tokenizer/strip.py` keeps the
text model and removes the vision tower and the multi-token-prediction head; `compare.py` checks that greedy
completions of the converted GGUF files in llama.cpp match the transformers reference token for token, and
`logit_check.py` that a pruned model gives the unpruned model's logits on the tokens it keeps. `build_vocab.py` prunes the vocabulary to 65,536 tokens, made of 45,503 of the 248,044 regular tokens, 20,000
new Turkish merges whose embedding rows start as the mean of their old pieces, and all 33 special tokens.
`train.py` then trains the embeddings alone for 165 million tokens with the rest of the model frozen.

## 2. Continued pretraining, 35 billion tokens

The pack (`pipeline/cpt_pack/worker.py` over `ufakzeka2/train/cpt_pack.py`) holds 34,999,998,884 tokens: Turkish
FineWeb-2 at our top quality tier after the spam and mojibake filter (`ufakzeka2/data/build/cptfilter.py`), exact
deduplication and removal of the evaluation hold-out, FineWeb-Edu, FineMath 4+ and the permissively licensed files of
UltraData-Stack-v3-L2, at 70, 12, 9 and 9 percent. The main run:

```sh
python -m ufakzeka2.train.cpt --init <warm-up checkpoint> --data <pack> --eval-dir <eval> --run-dir <run> \
    --total-tokens 3.5e10 --schedule wsd --decay-start-tokens 3.0e10 --min-lr-frac 0.0 \
    --lr-body 4e-5 --lr-emb 6e-5 --warmup-steps 300 --mbs 4 --eval-every 500 --eval-pack-windows 150 \
    --no-eval-at-start --final-hf
```

with 1,048,576 tokens per step in windows of 4,096 tokens. The main run reached 30 billion tokens at step 28,610 at a
constant learning rate. The released line branches there into a cooldown of 5 billion tokens (steps 28,610 to
33,378, a 1 - sqrt decay to zero) on a curated pack built by `ufakzeka2/posttrain/gold_pack.py` from `configs/gold_pack_v1.json`
(`branch-init` writes the branch's trainer command). Step 33,378 is `ufakai/ufakzeka-2-base` and the start of
post-training.

## 3. Supervised fine-tuning

665,331 training conversations and 2,213 validation conversations, built by `pipeline/build_pack.py` from the public
sets of `pipeline/sources.py` and the generated sets of the `pipeline/*_spec.py` modules.

```sh
python -m ufakzeka2.train.sft --init-hf <base>/final_hf --init-state <base>/model.pt --pack <sft pack> \
    --run-dir <run> --epochs 2 --lr 1e-5 --warmup-frac 0.03 --batch-tokens 131072 \
    --eval-every 250 --ckpt-every 500 --keep 2
```

Two passes, 4,054 steps, loss on assistant tokens only, except for 20,643 plain-text documents replayed from the
cooldown pack (9 percent of the tokens), which take loss on every token.

## 4. Preference tuning and reinforcement learning

Shared DPO settings (`ufakzeka2.train.dpo`): `--epochs 1 --beta 5 --chosen-nll-weight 0.2 --warmup-frac 0.1 --wd 0
--batch-pairs 128`. Shared GRPO settings (`ufakzeka2.train.grpo`): `--prompts-per-step 64 --group-size 8
--minibatches 4 --lr 1e-6 --warmup-steps 20 --kl-coef 0.02 --temperature 1.0 --top-p 1.0 --top-k 0 --eval-k 8
--stop-frac 0.3 --stop-min-gain 2`.

| Stage | Start | Data | Run settings beyond the shared ones | Kept model |
|---|---|---|---|---|
| DPO round 1 | SFT | 17,422 pairs, chosen by code verifiers wherever one exists and by an LLM judge for Turkish chat and spoken naturalness and for the reply to keep when no tool should be called (`build_pairs.py`, `verify.py`, `judge.py`, `rebalance.py`) | `--lr 1e-6 --eval-every 50 --ckpt-every 50` | 0.65 x step 134 + 0.35 x SFT |
| RL, tools and abstention | DPO round 1 blend | tool-call, grounded, no-call, ask-for-missing-value and letter-only domains (`pools.py`, `roll8.py`) | two runs of 200 steps, `--lr 3e-7 --kl-coef 0.03 --eval-every 20 --heldout-per-domain 100`; the second adds `--domain-weights toolcall_opt=3,grounded_ans=3,toolcall=1.5,nocall=1.5,letter=1.5,grounded_unans=1,ask_date=0.75,ask_missing=0.75` | 0.4 + 0.4 of the two runs' best steps (180 and 200) + 0.2 x DPO round 1 blend |
| RL, maths | tools blend | multi-step Turkish problems with verified answers | `--steps 500 --eval-every 25 --heldout-per-domain 500` | 0.7 x step 475 + 0.3 x tools blend |
| DPO round 2 | maths blend | 11,690 pairs on chat and spoken naturalness and mild-distress tone (`prompts2.py`, `rebalance_r2.py`) | `--lr 1e-6 --eval-every 20 --ckpt-every 20` | 0.3 x step 20 + 0.7 x maths blend |
| Tool-decline fix (DPO) | DPO round 2 blend | 5,922 pairs: the model's own direct answer over its tool-ground decline, with tool-call anchors (`r2c.py`) | as DPO round 2 | 0.7 x step 46 + 0.3 x DPO round 2 blend |
| RL, instruction following | tool-decline blend | 12,000 Turkish requests with 1 to 4 sampled constraints and 3,194 English rows of Nemotron-RL-instruction_following, with replay of the earlier domains (`ifpool.py`, `ufakzeka2/train/ifc.py`) | `--steps 300 --kl-coef 0.03 --eval-k 4 --eval-every 30 --heldout-per-domain 80 --domain-weights if_tr=4,if_en=2,chat_tools=0.6,voice_tr=0.5,maths=1,toolcall=0.5,toolcall_opt=0.5,nocall=0.5,grounded_ans=0.5,grounded_unans=0.3,letter=0.5,ask_date=0.2,ask_missing=0.2` | 0.6 x step 210 + 0.4 x tool-decline blend |
| Safety pass (DPO) | IF blend | 5,593 pairs: firm refusals over compliance on harmful requests, harmless help, tool anchors and replay | `--lr 1e-6 --eval-every 10 --ckpt-every 10`, 43 steps | 0.5 x step 43 + 0.5 x IF blend |
| Follow-up repair pass (DPO) | safety-pass blend | 8,724 pairs: 1,060 follow-up pairs used twice, 500 short-answer pairs, 620 tool pairs, 7 long-form pairs and 5,477 of the safety pass's 5,593 pairs; both replies of every new pair written by the model itself and screened by AI readers (`selfpool.py`, `selfroll.py`, `pairs_self.py`, `lenpairs.py`, `toolpairs.py`, `toolpairs4.py`, `pack_x2.py`) | `--lr 1e-6 --eval-every 10 --ckpt-every 10 --max-tokens 8192 --buckets 128,256,384,512,768,1024,1280,1536,2048,2560,3072,4096,5120,6144,7168,8192 --mb-tokens 16384`, 69 steps of 128 pairs | step 50, not blended: the released bf16 model |

### Working labels in the code

File headers, comments and object-store paths use the short labels the stages had while we worked. They map to the
stages above as follows.

| Label | Stage |
|---|---|
| `gold` (`cpt_gold_v1`) | the cooldown branch on the curated pack; its step 33,378 is `ufakai/ufakzeka-2-base` |
| `control` (`cpt_lr4e5`) | the main continued-pretraining run; its own decay from 30 to 35 billion tokens on the main pack is the control the cooldown branch was compared with, not released |
| `SFT v2`, `sft_v2`, pack v2 (`sft_pack_v2`) | the supervised fine-tuning run above and its pack; v1 (`sft_pack_v1`) is the first pack and run, whose faults the v2 pack addresses (`pipeline/augment.py`) |
| `r1`, `r2` (the `DPO_ROUND` setting) | DPO round 1 and DPO round 2 |
| `r1b`, `r1c` | the two rebalanced DPO round 1 pair sets (`pipeline/rebalance.py`); `r1b` trained the kept round 1 model |
| `r2b` | the DPO round 2 pack as trained |
| `r2c`, `r2d` | the tool-decline fix: `r2c` is its first attempt, `r2d` the kept pass with tool-call anchors |
| `r2e` | an earlier trial of the safety pass, whose 4,275 pairs (900 firm-refusal pairs, with instruction-following, tool, maths and replay pairs) were reused in the safety pass |
| `r2f` | the safety pass |
| `dpo1_blend`, `rl_tools_blend`, `rl_maths_blend`, `dpo2_blend`, `rl_if_blend`, `safety_blend` | the kept models of DPO round 1, RL tools and abstention, RL maths, DPO round 2, RL instruction following and the safety pass (the "Kept model" column above) |
| `dpo3`, `dpo3d` | storage folders of DPO runs after round 2, `dpo3` for the tool-decline fix's first attempt and `dpo3d` for the safety-pass blend |
| `dpo_fu`, `sft_fu` | follow-up passes with teacher-written replies, tried before the repair pass and not kept |
| `dpo_self_v1` to `dpo_self_v4` | versions of the follow-up repair pass; `v4` trained the released model |
| `trial2_sN`, `trial3_sN` | checkpoint N of the `dpo_self_v2` and `dpo_self_v3` runs, not kept; `d2` is the rollout tag of `trial2_s64` |
| `qad_v1`, `qad_v2` | the first and second builds of the distillation data (`pipeline/qad_rows.py`) |
| `read40`, `read40b` | spot reads of 40 pairs by fresh AI readers |

## 5. Quantisation

llama.cpp at commit `467be7e230bcba3ba9464fd6b3e594b3c6ed1beb` for conversion, the importance matrix, quantisation and
evaluation. The importance matrix is computed from the released bf16 model on a calibration text of replies written by
checkpoints of this model in all seven modes (`-c 512 -b 512`, the whole file). Q4_K_M is a plain quantisation with
that matrix. Q3_K_M is distilled:

```sh
python -m ufakzeka2.train.qad --target q3_k_m --init-hf <release>/final_hf --init-state <release>/model.pt \
    --pack <qad pack> --verify-report <verify report> --release-options --imatrix <importance matrix> \
    --sim-refresh-every 1 --run-dir <run> --epochs 1 --lr 1e-6 --warmup-frac 0.03 --batch-tokens 65536 \
    --eval-every 200 --val-per-family 200 --ckpt-every 200 --keep 2
```

The teacher is the frozen bf16 model; the student's weights pass through the exact simulation of llama.cpp's
quantisers in `ufakzeka2/quant/` with straight-through updates, and the loss is the KL divergence to the teacher on
the reply tokens of the model's own sampled replies (`qad_spec.py`, `inline_pool.py`, `qad_rows.py`). The run took
2,121 steps. Its `export.json` holds the stock llama.cpp commands that write the GGUF file, and
`ufakzeka2/quant/verify.py` checks the file against the simulator and finds 0 differing blocks.
