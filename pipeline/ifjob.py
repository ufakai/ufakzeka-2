"""CPU machine job: the instruction-following GRPO pool, end to end (runs in /workspace/bench).

    python ifjob.py            # marker "IFPOOL DONE" (or "IFPOOL FAILED")

1. Downloads nvidia/Nemotron-RL-instruction_following at the pinned revision (ODC-By, read on the hub 2026-12-17).
2. Fetches from the object store: the DPO round 2 chat and spoken pools, every evaluation data file (eval_sft/data/), the raw rows
   of the tools and maths RLVR pools (replay), the tokenizer.
3. `ifpool.py rows` (spec in its docstring), then the trainer's `grpo_data build`.
4. Uploads raw rows to ufakzeka-2/step7/rlvr/pools/if/{train,heldout}.jsonl.gz with report.json and review pages
   (30 rows per IF and voice domain), and the built pool to rlvr/pools_built/if/ (manifest.json last).
The bridge to the storage volume (pack/rlvr/if) runs after, as for the maths pool."""
from __future__ import annotations

import gzip
import json
import os
import random
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common8 as K  # noqa: E402

C = K.C
NEM_REPO, NEM_REV, NEM_FILE = ("nvidia/Nemotron-RL-instruction_following", "e9eb9f741fb8bc0d72c7361164c4164207b90868",
                               "instruction_following.jsonl")
CHAT = K.DPO_R2 + "prompts/pool/chat.jsonl.gz"
SPOKEN = K.DPO_R2 + "prompts/pool/spoken.jsonl.gz"
EVAL_DIR = "ufakzeka-2/step6/eval_sft/data/"
EXTRA_EVAL = ["ufakzeka-2/step7/rlvr/pools/tools/heldout.jsonl.gz", "ufakzeka-2/step7/rlvr/pools/maths/heldout.jsonl.gz"]
REPLAY = [K.RL + f"pools/{n}/{s}.jsonl.gz" for n in ("tools", "maths") for s in ("train", "heldout")]
TOKENIZER = "ufakzeka-2/step2/tokenizer/b/tokenizer.json"
MAX_PROMPT = 1100                                   # IF rows: prompt tokens (the Turkish rows reach about 1,070)
TOOLS = K.STEP7 + "dpo_r2c/prompts/tools_r2c.json"   # the r2c builder's training tool catalogue (no probe tools)


def main() -> int:
    t0 = time.time()
    st = K.store(K.RL)
    work = os.path.join(HERE, "ifwork")
    os.makedirs(work, exist_ok=True)
    # 1. Nemotron
    from huggingface_hub import hf_hub_download
    tok = None
    hub = os.path.join(HERE, "hub.env")
    if os.path.exists(hub):
        for ln in open(hub):
            k, _, v = ln.strip().partition("=")
            if k.strip().removeprefix("export ").strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") and v:
                tok = v.strip().strip("'\"")
    nem = hf_hub_download(NEM_REPO, NEM_FILE, repo_type="dataset", revision=NEM_REV, token=tok)
    nrows = sum(1 for _ in open(nem, encoding="utf-8"))
    C.log("nemotron rows", nrows, NEM_REV)
    # 2. the object store inputs
    loc = {}
    for key in [CHAT, SPOKEN, TOKENIZER, TOOLS] + REPLAY:
        loc[key] = os.path.join(work, key.replace("/", "__"))
        st.get(key, loc[key])
    evals = []
    for key, _size in st.ls(EVAL_DIR):
        if key.endswith(".json"):
            p = os.path.join(work, key.replace("/", "__"))
            st.get(key, p)
            evals.append(p)
    # held-out RLVR rows: their user turns also count as evaluation text for the exclusion
    for key in EXTRA_EVAL:
        p = os.path.join(work, key.replace("/", "__"))
        st.get(key, p)
        rows = [json.loads(x) for x in gzip.open(p, "rt", encoding="utf-8") if x.strip()]
        jp = p + ".texts.json"
        json.dump([r["prompt_text"] for r in rows], open(jp, "w", encoding="utf-8"), ensure_ascii=False)
        evals.append(jp)
    C.log("eval files", [os.path.basename(e) for e in evals])
    # 3. rows and build
    out = os.path.join(work, "rows")
    cmd = [sys.executable, os.path.join(HERE, "ifpool.py"), "rows", "--chat", loc[CHAT], "--nemotron", nem,
           "--spoken", loc[SPOKEN], "--tools-json", loc[TOOLS], "--eval-json", *evals, "--replay", *[loc[k] for k in REPLAY], "--out", out]
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=HERE))
    C.log("ifpool", r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    if r.returncode:
        C.log("IFPOOL FAILED rows")
        return 1
    from ufakzeka2.train import grpo_data as GD
    bdir = os.path.join(work, "built")
    shutil.rmtree(bdir, ignore_errors=True)
    try:
        man = GD.build([os.path.join(out, "train.jsonl.gz"), os.path.join(out, "heldout.jsonl.gz")], loc[TOKENIZER],
                       bdir, log=C.log)
    except SystemExit as e:
        C.log("IFPOOL FAILED build", str(e)[:2000])
        return 1
    # IF rows with prompts over MAX_PROMPT tokens are dropped (a few pasted documents among the English rows; a long
    # prompt widens every generation chunk it lands in) and the pool is built again
    long_ids = set()
    for s_ in ("train", "heldout"):
        for x in gzip.open(os.path.join(bdir, f"{s_}.jsonl.gz"), "rt", encoding="utf-8"):
            x = json.loads(x)
            if x["domain"].startswith("if_") and len(x["prompt_ids"]) > MAX_PROMPT:
                long_ids.add(x["id"])
    if long_ids:
        for s_ in ("train", "heldout"):
            p = os.path.join(out, f"{s_}.jsonl.gz")
            keep = [x for x in (json.loads(y) for y in gzip.open(p, "rt", encoding="utf-8")) if x["id"] not in long_ids]
            GD._write_gz(p, keep)
        shutil.rmtree(bdir, ignore_errors=True)
        man = GD.build([os.path.join(out, "train.jsonl.gz"), os.path.join(out, "heldout.jsonl.gz")], loc[TOKENIZER],
                       bdir, log=C.log)
    C.log("dropped for prompt length", len(long_ids))
    rep = json.load(open(os.path.join(out, "report.json"), encoding="utf-8"))
    rep["dropped_prompt_over_tokens"] = {"max": MAX_PROMPT, "rows": len(long_ids)}
    rep["nemotron"] = {"repo": NEM_REPO, "revision": NEM_REV, "file": NEM_FILE, "rows": nrows, "licence": "ODC-By"}
    rep["build"] = {"rows": man["rows"], "max_prompt_tokens": man.get("max_prompt_tokens"),
                    "counts": man.get("counts")}
    rep["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(os.path.join(out, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # review pages: 30 rows per IF and voice domain (prompt tail and constraints)
    rows = [json.loads(x) for x in gzip.open(os.path.join(out, "train.jsonl.gz"), "rt", encoding="utf-8")]
    rv = os.path.join(out, "review")
    os.makedirs(rv, exist_ok=True)
    for dom in ("if_tr", "if_en", "voice_tr", "chat_tools"):
        sel = [x for x in rows if x["domain"] == dom]
        random.Random(9).shuffle(sel)
        with open(os.path.join(rv, f"{dom}.txt"), "w", encoding="utf-8") as f:
            for x in sel[:30]:
                f.write(f"=== {x['id']} max_new {x['max_new']} {json.dumps(x['verifier']['constraints'], ensure_ascii=False)}\n")
                f.write(x["prompt_text"][-1500:] + "\n\n")
    for s in ("train", "heldout"):
        st.put(os.path.join(out, f"{s}.jsonl.gz"), f"pools/if/{s}.jsonl.gz")
    for f in sorted(os.listdir(rv)):
        st.put(os.path.join(rv, f), f"pools/if/review/{f}")
    st.put(os.path.join(out, "report.json"), "pools/if/report.json")
    for f in sorted(os.listdir(bdir)):
        if f != "manifest.json":
            st.put(os.path.join(bdir, f), f"pools_built/if/{f}")
    st.put(os.path.join(bdir, "manifest.json"), "pools_built/if/manifest.json")
    C.log("IFPOOL", json.dumps({"build": rep["build"], "skipped": rep.get("skipped")}, ensure_ascii=False)[:4000])
    C.log("IFPOOL DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
