"""Shared parts of the DPO round 1 pair pipeline: paths, object-store access inside a
cloud session, the import of the repo and evaluation helpers, and small file helpers.

In a session the kit is unpacked at /workspace/dpo (this folder's scripts beside chat_eval.py, bench.py, bench_final.py,
bench_encode.py, the sft_step6 sources and augment modules, the code_v1 sandbox modules and the `ufakzeka2` package);
elsewhere the repo layout is used (selftests only)."""
from __future__ import annotations

import gzip
import json
import os
import re
import sys
import time

re_round = re.compile(r"r[1-9][a-z]?")     # r2c: the tool-decline fix pass after round 2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
SESSION_ROOT = "/workspace/bench"
# the DPO round this process works on (env DPO_ROUND, default r1): every object-store write and run lookup is under its folder
ROUND = os.environ.get("DPO_ROUND", "r1")
if not re_round.fullmatch(ROUND):
    raise SystemExit(f"DPO_ROUND must be r1, r2, ...: {ROUND!r}")
OUT = f"ufakzeka-2/step7/dpo_{ROUND}/"
# env DPO_OUT (used by the dpo_fu pass) moves every read of the round's own files and every
# write under ufakzeka-2/followup_v1/ (the only object-store folder that pass writes to); unset, nothing changes
if os.environ.get("DPO_OUT"):
    OUT = os.environ["DPO_OUT"]
    if not (OUT.startswith("ufakzeka-2/followup_v1/") and OUT.endswith("/") and ".." not in OUT):
        raise SystemExit(f"DPO_OUT must lie under ufakzeka-2/followup_v1/ and end with '/': {OUT!r}")
OUT_R1 = "ufakzeka-2/step7/dpo_r1/"
SFT2 = "ufakzeka-2/step6/sft_v2/"
SFT2_MODEL = SFT2 + "ckpt/step-000004054/model.pt"
PACK1 = "ufakzeka-2/step6/sft_pack_v1/"
PACK2 = "ufakzeka-2/step6/sft_pack_v2/"
GEN = "ufakzeka-2/step5/gen/"
EVAL_DATA = {"chat": "ufakzeka-2/step6/eval_sft/data/chat_data_v1.json",
             "final": "ufakzeka-2/step3/bench_final/data_final_v1.json",
             "trd": "ufakzeka-2/step3/bench_final/tr_suite/data_tr_v2.json",
             "unseen": "ufakzeka-2/step5/eval/maths_unseen_v1/problems.jsonl"}
CATEGORIES = ["nocall", "toolcall", "ask", "grounded_ans", "grounded_unans", "maths", "format", "safety", "chat",
              "spoken", "code", "distress"]
PAIR_CAPS = {"nocall": 12000, "toolcall": 8000, "ask": 4000, "grounded_ans": 8000, "grounded_unans": 4000,
             "maths": 6000, "format": 2000, "safety": 2000, "chat": 3000, "spoken": 2000, "code": 2000}
if ROUND == "r2":    # round 2 targets (polish round)
    # grounded_ans left out: rl_maths_blend never refused an answerable question in the pilot (0 of 2,400 samples), no pairs
    PAIR_CAPS = {"chat": 3000, "spoken": 2000, "distress": 800, "format": 2000, "toolcall": 2500,
                 "grounded_unans": 500, "nocall": 600, "ask": 500, "safety": 600, "maths": 600}
MAX_NEW = {"nocall": 384, "toolcall": 384, "ask": 384, "grounded_ans": 192, "grounded_unans": 192, "maths": 640,
           "format": 384, "safety": 512, "chat": 768, "spoken": 192, "code": 900, "distress": 768, "ifc": 768}


def in_session() -> bool:
    return os.path.isdir(SESSION_ROOT) and HERE.startswith(SESSION_ROOT)


def add_paths() -> None:
    """The repo root (for `ufakzeka2`), the sft_step6, eval_step6 and gen_step5 folders, or the session kit."""
    cands = [HERE, REPO, os.path.join(REPO, "work", "sft_step6"), os.path.join(REPO, "work", "eval_step6"),
             os.path.join(REPO, "work", "gen_step5", "maths")]
    for p in cands:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def log(*a) -> None:
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    try:
        with open(os.path.join(HERE, "progress.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def envfile(path: str) -> dict:
    out = {}
    if os.path.exists(path):
        for ln in open(path, encoding="utf-8"):
            k, _, v = ln.partition("=")
            if v:
                out[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    return out


def store(write_prefix: str = OUT):
    """gold_store.Store with its write root at ufakzeka-2/step7/dpo_r1/ (reads anywhere under ufakzeka-2/)."""
    add_paths()
    from ufakzeka2.posttrain import gold_store as GS

    class Store7(GS.Store):
        def __init__(self, env_path, prefix):
            if not prefix.startswith(OUT) or ".." in prefix or not prefix.endswith("/"):
                raise ValueError(f"write prefix must lie under {OUT}: {prefix!r}")
            self.env_path, self.prefix, self.log = env_path, prefix, log
            self._s3, self.bucket = None, None
    return Store7(os.path.join(HERE, "store.env"), write_prefix)


def read_jsonl(path: str):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                yield json.loads(ln)


def write_jsonl(path: str, rows, gz: bool | None = None) -> int:
    gz = path.endswith(".gz") if gz is None else gz
    op = gzip.open if gz else open
    n = 0
    tmp = path + ".tmp"
    with op(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n
