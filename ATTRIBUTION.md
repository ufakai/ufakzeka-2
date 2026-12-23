## Attribution

ufakzeka-2 is a derived work of the base model and the datasets below. Each is used under its own licence; the
ODC-By 1.0 and CC BY datasets require this notice. None of the training data is redistributed in this release; the
weights are the derived work.

### Base model

| model | authors | licence |
|---|---|---|
| Qwen3.5-2B-Base (`Qwen/Qwen3.5-2B-Base`), text part only, vocabulary pruned and extended | Qwen team | Apache-2.0 |

### Continued pretraining

| dataset | authors | licence |
|---|---|---|
| FineWeb-2 (`HuggingFaceFW/fineweb-2`, `tur_Latn`) | Hugging Face | ODC-By 1.0, Common Crawl terms of use |
| FineWeb-Edu (`HuggingFaceFW/fineweb-edu`) | Hugging Face | ODC-By 1.0, Common Crawl terms of use |
| FineMath 4+ (`HuggingFaceTB/finemath`) | Hugging Face | ODC-By 1.0, Common Crawl terms of use |
| UltraData-Stack-v3-L2 (`openbmb/UltraData-Stack-v3-L2`), files with a permissive licence only | OpenBMB | ODC-By 1.0, plus the licences of the source files |
| HPLT 3.0 (`tur_Latn`), cooldown only | HPLT project | CC0 1.0 |
| DocHPLT-v3-clean (`HPLT/DocHPLT-v3-clean`, `en-tr`), English-Turkish document pairs, cooldown only | HPLT project | CC0 1.0 |
| FinePDFs-Edu (`HuggingFaceFW/finepdfs-edu`, `tur_Latn`), cooldown only | Hugging Face | ODC-By 1.0 |
| AkademikDerlem (`turkish-nlp-suite/AkademikDerlem`), only articles from journals that DOAJ lists under CC BY, cooldown only | turkish-nlp-suite, and the authors of the articles | CC BY-SA 4.0 on the hub; the articles used are CC BY |
| BILGE-Synthetic-Stories, -Web, -Math (`BILGEM-AI`), cooldown only | TÜBİTAK BİLGEM | Apache-2.0 |
| FineWeb2-HQ-QA (`epfml/FineWeb2-HQ-QA`, `tur_Latn`), cooldown only | EPFL Machine Learning and Optimization Lab, built on FineWeb-2 | ODC-By 1.0 |
| OpenMathReasoning (`nvidia/OpenMathReasoning`), cooldown and fine-tuning | NVIDIA | CC BY 4.0 |
| Nemotron-SFT-Math-v4 (`nvidia/Nemotron-SFT-Math-v4`), rows whose own licence field is CC BY 4.0 only, cooldown and fine-tuning | NVIDIA | CC BY 4.0 (rows used) |

### Supervised fine-tuning

| dataset | authors | licence |
|---|---|---|
| EuroMultiSynth-Instruct-decontaminated-v0.1 (`openeurollm`), Turkish | OpenEuroLLM | Apache-2.0 |
| tohum-tr-talimat (`egenksban10`) | egenksban10 | Apache-2.0 |
| Aya Dataset (`CohereLabs/aya_dataset`), Turkish | Cohere Labs and Aya contributors | Apache-2.0 |
| turkish-chat-max-25k (`cisimcik`) | cisimcik | Apache-2.0 |
| turkish_instructions, everyday-conversations-tur (`SoAp9035`) | SoAp9035 | Apache-2.0 |
| muri-it (`akoksal/muri-it`), Turkish rows | akoksal | Apache-2.0 |
| Marul-SFT-TR (`MarulAI`) | MarulAI | Apache-2.0 |
| Turkce-Atlas-Instruct, Turkish-SFT-Dataset-v1.0 (`AlicanKiraz0`) | Alican Kiraz | MIT |
| lavoir-dialogues-tr (`moganai`) | Mogan AI | CC BY 4.0 |
| megazeka-kesir-tr-steps, megazeka-denklem-tr-steps (`pandakingpunc`) | pandakingpunc | CC0 1.0 |
| orca-math-word-problems-200k (`microsoft`) | Microsoft | MIT |
| GSM8K train split (`openai/gsm8k`) | OpenAI | MIT |
| WikiRAG-TR (`Metin`) | Metin | Apache-2.0 |
| turkish-extractive-qa-1.5m (`GoktugD`) | GoktugD | CC0 1.0 |
| turkish-tool-calling-10k, turkish-function-calling-20k (`atasoglu`); the 150 rows of our tool-call test removed | atasoglu | MIT |
| turkish-tool-calling (`ituperceptron`) | ituperceptron | Apache-2.0 |
| turkish-hermes-function-calling (`Tuguberk`) | Tuguberk | Apache-2.0 |
| Toucan-1.5M (`Agent-Ark`), `Qwen3` and `OSS` subsets | Agent-Ark | Apache-2.0 |
| oellm-eu-tooluse-v1 (`openeurollm`) | OpenEuroLLM | Apache-2.0 |
| When2Call (`nvidia/When2Call`), `train_sft` | NVIDIA | CC BY 4.0 |
| Nemotron-SFT-Agentic-v4 (`nvidia`), `tool_calling` | NVIDIA | OpenMDW-1.1 |
| OpenCodeInstruct (`nvidia`), rows whose tests all passed | NVIDIA | CC BY 4.0 |
| Magicoder-OSS-Instruct-75K (`ise-uiuc`) | ise-uiuc | MIT |
| tulu-3-sft-mixture (`allenai`), 9 of its 19 sources | Allen Institute for AI | ODC-By 1.0, plus the licences of its sources |
| smol-smoltalk (`HuggingFaceTB`) | Hugging Face | Apache-2.0 |
| Nemotron-SFT-Safety-v2 (`nvidia`) | NVIDIA | CC BY 4.0, Apache-2.0 and MIT (per row) |
| tr-alignment-dataset (`ritterlich`), `chosen` replies only | ritterlich | Apache-2.0 |

### Reinforcement learning prompts

| dataset | authors | licence |
|---|---|---|
| Nemotron-RL-instruction_following (`nvidia`), English prompts with WildChat requests | NVIDIA | ODC-By 1.0 |

Preference pairs, RL prompts and distillation prompts were otherwise drawn from the fine-tuning sources above and
from our generated sets, never from an evaluation set.

### Generated data

The sets written for this project cover Turkish chat, voice-style replies, Turkish worked maths, grounded question
answering with "metinde yok" twins over FineWeb-2 passages, multi-turn tool conversations whose scenarios were fixed
by code, code with tests, JSON output, safety, honesty and identity conversations. The text was written by an open-weight LLM that
we ran ourselves, and every row with a checkable answer was checked by code (maths answers, tool-call schemas,
answer spans, tests, markup and length). An LLM judge scored the naturalness of chat and voice reply pairs, and
picked the reply to keep when no tool should be called, for preference tuning. Rows in which the assistant names itself as another model were removed. In the last training pass, the follow-up repair
pass, both replies of every new preference pair were written by checkpoints of ufakzeka-2 itself and screened by AI
readers; no teacher model wrote either side. None of the generated data is redistributed.

### Tools

llama.cpp (MIT) for conversion, quantisation and GGUF evaluation; transformers (Apache-2.0) for training and
evaluation; vLLM (Apache-2.0) for sampling; the IFEval checker of lm-evaluation-harness (Apache-2.0 files, MIT
repository) for IFEval and IFEval-tr scoring. The top quality tier of the Turkish FineWeb-2 data was selected with
the FineWeb2-HQ document lists (`epfml`) and the JQL quality scores (`JQL-AI`), used as selection signals only.

### Evaluation sets (not redistributed)

TurkishMMLU (`AYueksel/TurkishMMLU`), gsm8k-tr (`mukayese/gsm8k-tr`), GSM8K-TR (`BILGEM-AI/GSM8K-TR`), XQuAD
(`google/xquad`, `xquad.tr`, CC BY-SA 4.0), GSM8K test (`openai/gsm8k`), MMLU (`cais/mmlu`), HumanEval+ and MBPP+
(`evalplus`), IFEval (`google/IFEval`), IFEval-tr (`mjalg/IFEval_tr`), the base-model test sets ARC-TR, HellaSwag-TR
and PIQA-TR (`BILGEM-AI/ARC-Challenge-TR`, `Hellaswag-TR`, `PIQA-TR`), Global-MMLU (`CohereLabs/Global-MMLU`, tr),
Belebele (`facebook/belebele`, tur_Latn), XCOPA (`cambridgeltl/xcopa`, tr), ARC-Challenge, WinoGrande and HellaSwag,
the 150 held-out rows of
`atasoglu/turkish-function-calling-20k`, our own held-out sets (unseen Turkish maths, tools offered and not
needed, safety push suite, voice and multi-turn tool validation splits, follow-up requests, everyday Turkish
conversations), and 280 Turkish conversations from WildChat-1M (`allenai/WildChat-1M`, ODC-By 1.0; Zhao et al.,
WildChat, ICLR 2024), user turns only, for a blind comparison. Fine-tuning rows that share a 13-gram
with the public test sets of the chat evaluation, the unseen maths set or the tool-call test were removed, and our
validation, safety and follow-up tests are separate splits. The overlap of the pretraining data with the base-model
test sets is reported in the base model card.
