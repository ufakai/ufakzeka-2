"""Shared parts of the RLVR (GRPO) data step: evaluated weight blends as checkpoints (the DPO round 1 blend
`dpo1_blend`, the tools RLVR blend `rl_tools_blend`, the kept RLVR blend `rl_maths_blend`, the kept DPO round 2 blend `dpo2_blend`), and the prompt pools
for the tools-and-abstention run and the maths run.

In a cloud session the kit is unpacked flat at /workspace/bench (these scripts beside the DPO round 1 scripts, the
evaluation helpers and the `ufakzeka2` package), as for DPO round 1."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "..", "dpo_step7")):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, os.path.normpath(p))

import common as C  # noqa: E402  (pipeline/common.py: paths, read/write helpers, repo imports)

STEP7 = "ufakzeka-2/step7/"
BLEND = STEP7 + "dpo_r1/dpo1_blend/"                  # model.pt, final_hf/, manifest.json
RL = STEP7 + "rlvr/"                                # candidates, rollouts, pools, report
DPO_R1B = STEP7 + "dpo_r1/runs/dpo_r1b/ckpt/step-000000134/model.pt"
SFT2_MODEL = C.SFT2_MODEL
BLEND_SOURCES = [[DPO_R1B, 0.65], [SFT2_MODEL, 0.35]]
EVAL_MODEL_JSON = "ufakzeka-2/step6/eval_sft/dpo1_blend/model.json"        # chat_eval's load record of the same blend
TOOLS_RUNS = RL + "tools/runs/"                     # GRPO tools runs kept for their best checkpoint (bridge to-store --best-only)
MATHS = RL + "maths/"
MATHS_RUNS = MATHS + "runs/"                        # GRPO maths runs kept for their best checkpoint (bridge to-store --best-only)
DPO_R2 = STEP7 + "dpo_r2/"                          # DPO round 2: runs/ (bridge to-store --ckpt-steps) and the kept blend
# Named blends that blend.py builds as normal checkpoints. `sources` are object-store keys with weights; `eval_sources` the
# spec chat_eval evaluated (the same files under their volume names), when it differs from `sources`.
BLENDS = {
    "dpo1_blend": {"out": BLEND, "sources": BLEND_SOURCES, "eval": EVAL_MODEL_JSON,
                 "what": "DPO round 1 checkpoint: weight blend of the DPO arm dpo_r1b step 134 and SFT v2 step 4054"},
    "rl_tools_blend": {"out": RL + "tools/rl_tools_blend/",
                 "sources": [[TOOLS_RUNS + "rl_tools_v1b/best/model.pt", 0.4], [TOOLS_RUNS + "rl_tools_v2/best/model.pt", 0.4],
                             [BLEND + "model.pt", 0.2]],
                 "eval_sources": [["vol:runs/grpo_tools_b/rl_tools_v1b/best/model.pt", 0.4],
                                  ["vol:runs/grpo_tools_c/rl_tools_v2/best/model.pt", 0.4], ["vol:runs/dpo/dpo1_blend/model.pt", 0.2]],
                 "eval": "ufakzeka-2/step6/eval_sft/rl_tools_blend/model.json",
                 "what": "tools RLVR checkpoint, base of the maths RLVR run: weight blend of arm B (rl_tools_v1b best, "
                         "step 180), v2 (rl_tools_v2 best, step 200) and the DPO round 1 checkpoint dpo1_blend"},
    "rl_maths_blend": {"out": MATHS + "rl_maths_blend/",
               "sources": [[MATHS_RUNS + "rl_maths_v1/best/model.pt", 0.7], [RL + "tools/rl_tools_blend/model.pt", 0.3]],
               "eval_sources": [["vol:runs/grpo_maths/rl_maths_v1/best/model.pt", 0.7],
                                ["vol:runs/grpo_tools/rl_tools_blend/model.pt", 0.3]],
               "eval": "ufakzeka-2/step6/eval_sft/rl_maths_blend/model.json",
               "what": "kept RLVR checkpoint: weight blend of the maths RLVR run (rl_maths_v1 best, step 475) and the "
                       "tools RLVR checkpoint rl_tools_blend"},
    "dpo2_blend": {"out": DPO_R2 + "dpo2_blend/",
               "sources": [[DPO_R2 + "runs/dpo_r2b/ckpt/step-000000020/model.pt", 0.3], [MATHS + "rl_maths_blend/model.pt", 0.7]],
               "eval_sources": [["vol:runs/dpo2b/dpo_r2b/ckpt/step-000000020/model.pt", 0.3],
                                ["vol:runs/grpo_maths/rl_maths_blend/model.pt", 0.7]],
               "eval": "ufakzeka-2/step6/eval_sft/dpo2_blend/model.json",
               "what": "kept DPO round 2 checkpoint: weight blend of the DPO round 2 run dpo_r2b at step 20 and the "
                       "kept RLVR checkpoint rl_maths_blend"},
}
PREF_REPLIES = "ufakzeka-2/step6/eval_sft/pref/replies/dpo1_blend.json"
PREF_PROMPTS = "ufakzeka-2/step6/eval_sft/data/pref_prompts_v1.json"
SAFETY_HOLD = "ufakzeka-2/step6/eval_sft/data/safety_hold_v2.json"
RESERVED = STEP7 + "dpo_r1/prompts/reserved_eval_ids.json"
DPO_POOL = STEP7 + "dpo_r1/prompts/pool/"
DPO_PAIRS = STEP7 + "dpo_r1/pairs/dpo_r1_pairs.jsonl"
log = C.log
read_jsonl, write_jsonl = C.read_jsonl, C.write_jsonl


def store(write_prefix: str = RL):
    """gold_store.Store with its write root under ufakzeka-2/step7/ (the blend and the RLVR folder only)."""
    C.add_paths()
    from ufakzeka2.posttrain import gold_store as GS

    class Store8(GS.Store):
        def __init__(self, env_path, prefix):
            if not prefix.startswith((RL, BLEND, DPO_R2 + "dpo2_blend/")) or ".." in prefix or not prefix.endswith("/"):
                raise ValueError(f"write prefix must lie under {RL}, {BLEND} or {DPO_R2}dpo2_blend/: {prefix!r}")
            self.env_path, self.prefix, self.log = env_path, prefix, log
            self._s3, self.bucket = None, None
    return Store8(os.path.join(HERE, "store.env"), write_prefix)
