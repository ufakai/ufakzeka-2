"""QAD pack (stage 7) from the on-policy rollouts of the start model, in a GPU job (kit in /workspace/bench).

    DPO_ROUND=r2 python qad_rows.py --run qad_v1 --tokenizer vol:pack/dpo_pack_r2b/tokenizer.json

Reads every shard of rollouts/<run>/ (rollout.py rows: prompt_ids, samples with their sampled ids), turns each sample
into one row of ufakzeka2.train.qad_data (id `<prompt id>#s<k>`, mode from the shard's source name, split by a seeded
hash of the prompt id so all samples of a prompt fall on one side), builds the pack with `qad_data build`, checks it
with `qad_data check`, and writes to the object store under ufakzeka-2/step7/qad/:
    qad_pack_v1/            the pack (manifest.json, shards, tokenizer.json)
    calib/qad_calib_v1.txt  importance-matrix text: rendered prompt plus sampled reply (special tokens kept) of train
                            samples, about --calib-tokens per mode, modes mixed in a seeded order, one per line block
    calib/tok_parity_v1.jsonl  prompt texts with the training tokenizer's ids (the GGUF's tokenizer is checked against
                            them); the pack's tokenizer.json is the training packs' file (its vocabulary and added tokens
                            equal the model folder's; its pre-tokenizer regex is the one tokenizer_config names)
    qad_pack_v1_report.json counts per mode and source, drops, unfinished samples
Round 2 (--run qad_v2 --name qad_pack_v2): the same files with the pack's tag (v2) in their names; the calib and
parity files of v1 are never rewritten.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import shutil
import sys

import common as C

C.add_paths()

MODE = {"chat": "chat", "distress": "chat", "safety": "chat", "spoken": "spoken", "spoken_long": "spoken",
        "toolcall": "tools", "ask": "tools", "format_json": "tools", "nocall": "no_tool", "grounded_ans": "grounded",
        "grounded_pub": "grounded", "grounded_unans": "grounded", "grounded_inline": "grounded", "maths": "maths",
        "format_letter": "maths", "code": "code"}
OUT_PREFIX = "ufakzeka-2/step7/qad/"
VAL_PER_MILLE = 12


def hrank(*parts) -> int:
    return int(hashlib.sha256("|".join(("qad_v1",) + parts).encode()).hexdigest()[:12], 16)


def qstore():
    from ufakzeka2.posttrain import gold_store as GS

    class StoreQ(GS.Store):
        def __init__(self, env_path, prefix):
            if prefix != OUT_PREFIX:
                raise ValueError(prefix)
            self.env_path, self.prefix, self.log = env_path, prefix, C.log
            self._s3, self.bucket = None, None
    return StoreQ(os.path.join(C.HERE, "store.env"), OUT_PREFIX)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="qad_v1")
    ap.add_argument("--tokenizer", required=True, help="vol:<path on ufz-post> or an object-store key")
    ap.add_argument("--name", default="qad_pack_v1")
    ap.add_argument("--calib-tokens", type=int, default=32000, help="importance-matrix tokens per mode")
    ap.add_argument("--parity-per-mode", type=int, default=40)
    a = ap.parse_args()
    tag = a.name.rpartition("_")[2]          # qad_pack_v1 -> v1: calib/qad_calib_<tag>.txt, tok_parity_<tag>.jsonl
    st, qs = C.store(), qstore()
    work = os.path.join(C.HERE, "qad_work")
    os.makedirs(work, exist_ok=True)
    tok = os.path.join(work, "tokenizer.json")
    if a.tokenizer.startswith("vol:"):
        shutil.copy(os.path.join(os.environ.get("Z2_VOL_ROOT", "/post"), a.tokenizer[4:]), tok)
    else:
        st.get(a.tokenizer, tok)
    spec = st.get_json(C.OUT + f"prompts/runs/{a.run}.json")
    planned = set()
    import rollout as RO
    for s in RO.shard_list(spec, st, os.path.join(C.HERE, "cache_dpo")):
        planned.add(s["name"])
    keys = sorted(k for k, _ in st.ls(C.OUT + f"rollouts/{a.run}/") if k.endswith(".jsonl.gz") and "/claims/" not in k)
    have = {os.path.basename(k)[:-len(".jsonl.gz")] for k in keys}
    C.log("shards planned", len(planned), "on the object store", len(have), "missing", len(planned - have))
    rows_p = os.path.join(work, "rows.jsonl.gz")
    seen = set()
    cnt = collections.Counter()
    by_src = collections.Counter()
    calib_c = collections.defaultdict(list)       # mode -> [(rank, text, n_tokens)]
    parity_c = collections.defaultdict(list)
    with gzip.open(rows_p + ".tmp", "wt", encoding="utf-8") as out:
        for k in keys:
            stem = os.path.basename(k)[:-len(".jsonl.gz")].rpartition("-")[0]
            mode = MODE[stem]
            local = os.path.join(work, "shard.jsonl.gz")
            st.get(k, local)
            for r in C.read_jsonl(local):
                pid = str(r["id"])
                split = "val" if hrank("split", pid) % 1000 < VAL_PER_MILLE else "train"
                pids = r["prompt_ids"]
                if split == "train" and hrank("par", pid) % 1000 < 20:     # a 2% sample is enough for both lists
                    parity_c[mode].append((hrank("par", pid), r["prompt_text"], pids))
                for i, s in enumerate(r["samples"]):
                    sid = f"{pid}#s{i}"
                    if sid in seen:
                        cnt["duplicate_id"] += 1
                        continue
                    seen.add(sid)
                    ids = s.get("ids") or []
                    if not ids:
                        cnt["empty_reply"] += 1
                        continue
                    cnt[f"unfinished_{mode}"] += int(not s.get("finished"))
                    out.write(json.dumps({"id": sid, "mode": mode, "split": split, "prompt_ids": pids,
                                          "reply_ids": ids}) + "\n")
                    cnt[f"{split}_{mode}"] += 1
                    by_src[stem] += 1
                    if split == "train" and hrank("cal", sid) % 1000 < 20:
                        calib_c[mode].append((hrank("cal", sid), r["prompt_text"] + s["text"], len(pids) + len(ids)))
    os.replace(rows_p + ".tmp", rows_p)
    C.log("rows", json.dumps(dict(cnt)), json.dumps(dict(by_src)))
    from ufakzeka2.train import qad_data as QD
    pack = os.path.join(work, a.name)
    shutil.rmtree(pack, ignore_errors=True)
    man = QD.build(rows_p, tok, pack)
    C.log("PACK", json.dumps({"counts": man["counts"], "drops": man["drops"]}))
    from ufakzeka2.train import sft_data as D
    splits = {s: D.PackSplit(pack, s) for s in ("train", "val")}
    chk = QD.preflight(pack, tok, splits, 65536, log=C.log)
    C.log("CHECK", "PASS" if chk["pass"] else "FAIL", json.dumps(chk["failures"]), json.dumps(chk["warnings"]))
    if not chk["pass"]:
        return 1
    # importance-matrix text: per mode the train samples in hash order up to the token budget, modes interleaved
    blocks = []
    calib_tok = {}
    for mode, lst in sorted(calib_c.items()):
        lst.sort(key=lambda x: x[0])
        n = 0
        for rk, text, nt in lst:
            if n >= a.calib_tokens:
                break
            blocks.append((hrank("mix", str(rk)), text))
            n += nt
        calib_tok[mode] = n
    blocks.sort(key=lambda x: x[0])
    calib_p = os.path.join(work, f"qad_calib_{tag}.txt")
    with open(calib_p, "w", encoding="utf-8") as f:
        for _, t in blocks:
            f.write(t.rstrip("\n") + "\n")
    # tokenizer parity rows: ids of the pack tokenizer (the training tokenizer) on the rendered prompt; the sampler's
    # prompt ids (the model folder's tokenizer as transformers loads it) are compared with them here
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tok)
    par_p = os.path.join(work, f"tok_parity_{tag}.jsonl")
    par_stats = collections.Counter()
    with open(par_p, "w", encoding="utf-8") as f:
        for mode, lst in sorted(parity_c.items()):
            lst.sort(key=lambda x: x[0])
            for _, text, ids in lst:
                ref = tk.encode(text, add_special_tokens=False).ids
                par_stats["checked"] += 1
                par_stats["sampler_ids_differ"] += int(ref != ids)
            for _, text, ids in lst[:a.parity_per_mode]:
                f.write(json.dumps({"mode": mode, "text": text, "ids": tk.encode(text, add_special_tokens=False).ids},
                                   ensure_ascii=False) + "\n")
    C.log("PARITY sampler prompt ids against the pack tokenizer", json.dumps(dict(par_stats)))
    for f in sorted(os.listdir(pack)):
        qs.put(os.path.join(pack, f), f"{a.name}/{f}")
    qs.put(calib_p, f"calib/qad_calib_{tag}.txt")
    qs.put(par_p, f"calib/tok_parity_{tag}.jsonl")
    tot = {m: sum(man["counts"].get(s, {}).get(m, {}).get("tokens", 0) for s in ("train", "val")) for m in MODE.values()}
    loss = {m: sum(man["counts"].get(s, {}).get(m, {}).get("loss_tokens", 0) for s in ("train", "val"))
            for m in MODE.values()}
    rep = {"run": a.run, "shards_planned": len(planned), "shards_used": len(keys), "missing": sorted(planned - have),
           "counts": man["counts"], "drops": man["drops"], "rows": dict(cnt), "by_source": dict(by_src),
           "tokens_per_mode": tot, "reply_tokens_per_mode": loss, "calib_tokens_per_mode": calib_tok,
           "calib_blocks": len(blocks), "parity_sample": dict(par_stats), "val_per_mille": VAL_PER_MILLE, "tokenizer_sha256": QD.sha_file(tok)}
    qs.put_json(rep, f"{a.name}_report.json")
    C.log("REPORT", json.dumps({k: rep[k] for k in ("tokens_per_mode", "reply_tokens_per_mode", "calib_tokens_per_mode",
                                                     "drops", "shards_used")}))
    C.log("QAD ROWS DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
