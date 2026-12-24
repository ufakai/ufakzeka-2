# ufakzeka-2

ufakzeka-2 is an open Turkish-first language model by ufak AI with 1.51 billion parameters, built from
`Qwen/Qwen3.5-2B-Base`. We kept the base model's text part, rebuilt its vocabulary as 65,536 tokens with 20,000
new Turkish merges, continued pretraining on 35 billion tokens, about 70 percent of them Turkish, and post-trained it
for Turkish chat, tool calling, answering from a given text, short spoken replies and maths. The weights are released
under the Apache License 2.0 on Hugging Face in three repositories:
[ufakai/ufakzeka-2](https://huggingface.co/ufakai/ufakzeka-2) (bf16 weights for transformers),
[ufakai/ufakzeka-2-GGUF](https://huggingface.co/ufakai/ufakzeka-2-GGUF) (Q4_K_M and Q3_K_M files for llama.cpp) and
[ufakai/ufakzeka-2-base](https://huggingface.co/ufakai/ufakzeka-2-base) (the checkpoint after continued pretraining,
from which every post-training stage started). The model cards there give the measured results, the targets the
model met and missed, and the training data source by source. The paper is at
https://arxiv.org/abs/2612.39131, the write-up at
https://ufakai.com/research/ufakzeka-2, the model's page with the docs at https://ufakzeka.com/en/ufakzeka-2, and the
model runs in your browser, on your own device, at https://sohbet.ufakzeka.com/en.

This repository holds the code that built the model, namely the runtime check and vocabulary rebuild, the continued
pretraining data filters, pack and trainer, the generation specs and the fine-tuning pack, the preference-pair and
reinforcement-learning pools with their code verifiers, the trainers of every post-training stage, the weight
blends, the follow-up repair pass, quantisation-aware distillation with its exact simulation of llama.cpp's
quantisers, and the evaluation harness with the release rules.

## What is here

- `ufakzeka2/chat/`: the chat format (ChatML, tool calls as JSON between `<tool_call>` tags, the system texts of the
  modes), its Jinja template, the renderer used in training and the tool-call schema checks.
- `ufakzeka2/train/`: the trainers. `cpt.py` with `cpt_data.py`, `cpt_pack.py` and `cpt_eval.py` for continued
  pretraining; `sft.py` for supervised fine-tuning, with loss on assistant tokens only (and on every token of the plain-text
  replay documents); `dpo.py` for length-normalised
  DPO with a chosen-likelihood term; `grpo.py` with `grpo_rewards.py` and `ifc.py` (the Turkish-aware
  instruction-following checkers) for reinforcement learning with verifiable rewards; `qad.py` for
  quantisation-aware distillation. Each trainer has a CPU self-test on a toy model (`--selftest`).
- `ufakzeka2/quant/`: PyTorch ports of llama.cpp's Q4_0, Q4_1, Q8_0, Q3_K, Q4_K, Q5_K and Q6_K quantisers, bit for
  bit equal to llama.cpp at the pinned commit, the type map of its presets, the importance-matrix reader, a GGUF reader
  and the verifier that compares an exported file with the simulator block by block.
- `ufakzeka2/data/build/` and `ufakzeka2/posttrain/`: text records, deduplication, 13-gram decontamination against the
  public test sets (`heldout_index.tsv` lists them), the unseen maths set and the tool-call test, row filters by source
  and licence, the continued-pretraining text filter, and the build of the curated cooldown pack (`gold_pack.py`, with
  the maths cleaning in `gold_maths.py`).
- `pipeline/tokenizer/`: the removal of the vision tower and the logit check (`strip.py`, `logit_check.py`), the
  vocabulary rebuild (`build_vocab.py`), the embedding-only warm-up (`train.py`), bits-per-byte measurement and the GGUF
  checks (`compare.py`, `gguf_check.py`).
- `pipeline/cpt_data/` and `pipeline/cpt_pack/`: the spam and mojibake measurements and filters of the Turkish web
  text, and the worker that tokenized and packed the 35-billion-token mix.
- `pipeline/`: the scripts of the post-training stages, which import each other by name and run from this folder.
  `*_spec.py`, `gen_common.py` and `gen_run.py` generate the synthetic fine-tuning sets with an open-weight LLM served
  by vLLM and check every row that has a checkable answer; `sources.py`, `augment.py` and `build_pack.py` turn the
  public datasets and the generated sets into the fine-tuning pack; `prompts.py`, `rollout.py`, `verify.py`,
  `build_pairs.py`, `judge.py` and `r2c.py` build the preference pairs; `pools.py`, `roll8.py` and `ifpool.py` build
  the RL pools; `blend.py` makes the weight averages between stages; `selfpool.py`, `selfroll.py`, `pairs_self.py`,
  `lenpool.py`, `lenpairs.py`, `toolpool*.py`, `toolroll*.py`, `toolpairs*.py` and `pack_x2.py` build the pairs of the
  follow-up repair pass; `qad_spec.py`, `inline_pool.py` and `qad_rows.py` build the distillation data.
- `pipeline/chat_eval.py`: the evaluation harness, with `bench.py`, `bench_final.py`, `bench_encode.py` and
  `cpt_eval.py` (a copy of `ufakzeka2/train/cpt_eval.py`) for the base-model suites, `samples.py` and `pref.py` for the
  sampled reads, `score.py` and `score_v2.py` for the follow-up probe, the IFEval checker
  (`ifeval_instructions*.py`, `ifeval_utils.py`) and `agree.py`, which compares our instruction-following checkers with
  it. `release_table.py` builds the release table and applies the release rules.
- `docs/STAGES.md`: every training stage of the released model with its trainer, start checkpoint and settings.
  `docs/RELEASE_RULES.md`: the targets and the rules for the GGUF files, as they were set before the files were built.
- `results/`: the measurements. Every number in the paper's result tables and the cards' main tables traces to a file
  there, namely the release table with the release rules applied, the scores of every evaluation task for each model, the
  GGUF selection table, the follow-up probe, the AI readers' reads as counts, the comparison with other open models,
  the base-model evaluations, the tokenizer, pack and fine-tuning figures and the GPU-hours. `results/README.md` says
  which file holds what. The files hold scores and counts, never the prompts or replies of our evaluation sets.
- `ATTRIBUTION.md`: the base model, every training dataset with its licence, the tools and the evaluation sets.

The scripts ran on single-GPU machines (H100, H200, A100, L40S, L4 and B200 for post-training and evaluation, one GH200
for continued pretraining) from a flat working folder that held the pipeline scripts beside the `ufakzeka2` package.
The pipeline scripts are published as the record of what ran, not as a turnkey pipeline, and some of them read inputs
or import helpers from sibling folders of that working folder that are not part of this repository.
Inputs and outputs live in an S3-compatible object store under keys that start with the stage, `ufakzeka-2/step2/`
for the tokenizer, `step3` for continued pretraining, `step5` for the generated data and the cooldown pack, `step6`
for fine-tuning and its evaluation, `step7` for preference tuning; the scripts read the store's endpoint and keys from
a `store.env` file (`STORE_ENDPOINT`, `STORE_KEY_ID`, `STORE_APP_KEY`, `STORE_BUCKET`) and never print them. Some
scripts read checkpoints from a mounted volume (`/post`, `/vol`) and keep their working files in `/workspace`. In the
code, "Step 1" is the comparison of base models before training, which is where the gate prompts of the evaluation
come from. The generation and judge scripts take the model, endpoint and key of their LLM from their arguments,
environment or a configuration file, and the identifiers of the models used for this release are not included.

This repository was built from the lab's working repository. It leaves out the first data stage, which downloaded
the Turkish web sets and gave their rows the language, quality-tier and deduplication labels the pack reads, because
its job code is tied to the machines we used. It also leaves out the training data and the generated sets, the model
weights (on Hugging Face), the evaluation item sets we wrote ourselves (the unseen Turkish maths problems, the safety
push suite, the follow-up and long-document probes, the everyday conversations and the held-out splits), the
conversations read in the blind comparison, the generation spec of the safety set, the job launchers of the machines
we used, and the lab's plans and working notes. Some short evaluation prompts are defined inside
`pipeline/chat_eval.py` (the code probes and the tool lists of the tools-offered probe); they are for evaluation only
and were excluded from training.

## Install and test

Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --extra test
uv run pytest
uv run python -m ufakzeka2.train.sft --selftest
uv run python -m ufakzeka2.train.dpo --selftest
uv run python -m ufakzeka2.train.grpo --selftest
uv run python -m ufakzeka2.train.qad --selftest
cd pipeline && uv run python chat_eval.py --selftest && uv run python verify.py --selftest
```

The tests and self-tests need no GPU, no model weights and no network. The quantiser tests that compare with
llama.cpp itself are skipped unless a build of llama.cpp at commit `467be7e230bcba3ba9464fd6b3e594b3c6ed1beb` is
present, with `Z2_LLAMA_CPP` naming its folder and `Z2_GGML_LIB` the folder of its `libggml-base` library. The data,
generation and evaluation scripts need the optional dependencies (`uv sync --extra data --extra eval`, and vLLM for
generation and rollouts).

## Run the model

The model cards show how to run each file. With a transformers version that supports the Qwen3.5 architecture (we
evaluated with 5.22.1):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("ufakai/ufakzeka-2")
model = AutoModelForCausalLM.from_pretrained("ufakai/ufakzeka-2", dtype="bfloat16")

msgs = [{"role": "user", "content": "Kışın evde enerji tasarrufu yapmak için üç pratik öneri verir misin?"}]
inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.7, top_p=0.9)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

For llama.cpp, use the GGUF files with `llama-server --jinja`, which renders the chat template the model was trained
with.

## Licences

The code is under the Apache License 2.0 (`LICENSE`), as are the weights. `NOTICE` lists the third-party code in
this repository with its licence. Every training dataset has its own licence, listed in `ATTRIBUTION.md`, which
credits each dataset as its licence requires; none of the training data is in this repository.

## Citation

```bibtex
@misc{teke2026ufakzeka2,
  title         = {ufakzeka-2: Building and Evaluating a 1.5B-Parameter {Turkish}-First Language Model},
  author        = {Teke, Sait Furkan},
  year          = {2026},
  eprint        = {2612.39131},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.39131}
}

@misc{ufakzeka2model2026,
  title        = {ufakzeka-2},
  author       = {{ufak AI}},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/ufakai/ufakzeka-2}}
}
```
