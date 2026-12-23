"""QAD token pack: the packer for pre-tokenised on-policy samples, and the preflight (stage 7).

    python -m ufakzeka2.train.qad_data build --rows samples.jsonl.gz --tokenizer tokenizer.json --out DIR \
        [--shard-rows 50000] [--max-tokens 4096]
    python -m ufakzeka2.train.qad_data check --pack DIR [--model-tokenizer final_hf/tokenizer.json]

Input: JSON lines (plain or .gz), one sample each: `id` (unique), `mode` (one of MODES: chat, spoken, tools, no_tool,
grounded, maths, code), `split` ("train" or "val"), `prompt_ids` (the rendered prompt up to and including the
assistant generation header, as the sampler fed it) and `reply_ids` (the sampled reply with its end-of-turn token).
The sampler writes them; nothing is re-tokenised here.

Output: the SFT pack layout (`sft_data.PackSplit` reads it, so batching, bucketing and the padding probe are the SFT
trainer's): per split shards `<split>-NNNNN.tokens.u16`, `.mask.u8` (1 on the reply tokens, the positions the KL is
taken on), `.ends.i64`, `.meta.jsonl` (id, family = the mode, n_tokens, n_loss); `tokenizer.json` beside the shards;
`manifest.json` with size and sha256 of every shard, the tokenizer sha256, the format name, counts and tokens per mode
and split, and the drops (over `--max-tokens`, empty reply, duplicate id stop the build).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys

import numpy as np

from . import sft_data as D

FORMAT = "qad_pack_v1"
MODES = ("chat", "spoken", "tools", "no_tool", "grounded", "maths", "code")
MAX_TOKENS = 4096


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def _open(p: str):
    return gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, encoding="utf-8")


def build(rows_path: str, tokenizer_json: str, out: str, shard_rows: int = 50000, max_tokens: int = MAX_TOKENS,
          vocab_size: int = 65536) -> dict:
    if os.path.exists(out):
        raise FileExistsError(out)
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    shutil.copy(tokenizer_json, os.path.join(tmp, "tokenizer.json"))
    buf = {"train": [], "val": []}
    shard_no = {"train": 0, "val": 0}
    counts: dict = {}
    drops = {"over_max_tokens": 0, "empty_reply": 0}
    seen: set[str] = set()

    def flush(split):
        rows = buf[split]
        if not rows:
            return
        base = f"{split}-{shard_no[split]:05d}"
        toks = np.concatenate([r[0] for r in rows]).astype(np.uint16)
        msk = np.concatenate([r[1] for r in rows]).astype(np.uint8)
        ends = np.cumsum([len(r[0]) for r in rows]).astype(np.int64)
        toks.tofile(os.path.join(tmp, base + ".tokens.u16"))
        msk.tofile(os.path.join(tmp, base + ".mask.u8"))
        ends.tofile(os.path.join(tmp, base + ".ends.i64"))
        with open(os.path.join(tmp, base + ".meta.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r[2], ensure_ascii=False) + "\n")
        shard_no[split] += 1
        buf[split] = []

    with _open(rows_path) as fh:
        for ln_no, ln in enumerate(fh, 1):
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("id", "mode", "split", "prompt_ids", "reply_ids"):
                if k not in r:
                    raise ValueError(f"line {ln_no}: missing {k}")
            if r["split"] not in buf:
                raise ValueError(f"line {ln_no}: split {r['split']!r}")
            if r["mode"] not in MODES:
                raise ValueError(f"line {ln_no}: mode {r['mode']!r} not in {MODES}")
            if r["id"] in seen:
                raise ValueError(f"line {ln_no}: duplicate id {r['id']}")
            seen.add(r["id"])
            p, a = list(r["prompt_ids"]), list(r["reply_ids"])
            if not a:
                drops["empty_reply"] += 1
                continue
            ids = np.asarray(p + a, dtype=np.int64)
            if len(ids) > max_tokens:
                drops["over_max_tokens"] += 1
                continue
            if ids.min() < 0 or ids.max() >= min(vocab_size, 65536):
                raise ValueError(f"line {ln_no}: token id out of range")
            mask = np.zeros(len(ids), dtype=np.uint8)
            mask[len(p):] = 1
            meta = {"id": str(r["id"]), "family": r["mode"], "source": "qad_onpolicy", "n_tokens": int(len(ids)),
                    "n_loss": int(mask[1:].sum())}
            c = counts.setdefault(r["split"], {}).setdefault(r["mode"], {"rows": 0, "tokens": 0, "loss_tokens": 0})
            c["rows"] += 1
            c["tokens"] += int(len(ids))
            c["loss_tokens"] += meta["n_loss"]
            buf[r["split"]].append((ids, mask, meta))
            if len(buf[r["split"]]) >= shard_rows:
                flush(r["split"])
    for s in buf:
        flush(s)
    files = {f: {"size": os.path.getsize(os.path.join(tmp, f)), "sha256": sha_file(os.path.join(tmp, f))}
             for f in sorted(os.listdir(tmp)) if f != "tokenizer.json"}
    man = {"format": FORMAT, "files": files, "tokenizer": {"sha256": sha_file(os.path.join(tmp, "tokenizer.json"))},
           "counts": counts, "drops": drops, "max_tokens": max_tokens, "modes": list(MODES)}
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)
    os.replace(tmp, out)
    return man


def preflight(pack: str, model_tokenizer_json: str, splits: dict, vocab_size: int, log=print) -> dict:
    """Manifest and files, tokenizer identity, id range, loss tokens in every example, modes on both splits."""
    fails, warns = [], []
    mp = os.path.join(pack, "manifest.json")
    if not os.path.exists(mp):
        return {"pass": False, "failures": ["no manifest.json"], "warnings": []}
    man = json.load(open(mp))
    if man.get("format") != FORMAT:
        fails.append(f"format {man.get('format')!r}, expected {FORMAT}")
    for f, row in man.get("files", {}).items():
        p = os.path.join(pack, f)
        if not os.path.exists(p) or os.path.getsize(p) != row["size"] or sha_file(p) != row["sha256"]:
            fails.append(f"{f}: missing or differs from the manifest")
    tk = os.path.join(pack, "tokenizer.json")
    if not os.path.exists(tk) or sha_file(tk) != man.get("tokenizer", {}).get("sha256"):
        fails.append("pack tokenizer.json differs from the manifest")
    if os.path.exists(tk) and os.path.exists(model_tokenizer_json):
        a, b = json.load(open(tk)), json.load(open(model_tokenizer_json))
        if a.get("model", {}).get("vocab") != b.get("model", {}).get("vocab") or \
                a.get("added_tokens") != b.get("added_tokens"):
            fails.append("the pack's tokenizer is not the model's (vocabulary or added tokens differ)")
    for name, sp in splits.items():
        mx = max(int(sp.tok_maps[s].max()) for s in range(len(sp.tok_maps)))
        if mx >= vocab_size:
            fails.append(f"{name}: token id {mx} >= vocab {vocab_size}")
        nl = np.asarray(sp.n_loss_meta)
        if (nl <= 0).any():
            fails.append(f"{name}: {int((nl <= 0).sum())} examples without loss tokens")
        fams = set(sp.families)
        miss = [m for m in MODES if m not in fams]
        if miss:
            warns.append(f"{name}: modes missing {miss}")
    log(f"QAD_PACK counts {json.dumps(man.get('counts', {}))} drops {json.dumps(man.get('drops', {}))}")
    return {"pass": not fails, "failures": fails, "warnings": warns, "counts": man.get("counts"),
            "drops": man.get("drops")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", required=True)
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--shard-rows", type=int, default=50000)
    b.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    c = sub.add_parser("check")
    c.add_argument("--pack", required=True)
    c.add_argument("--model-tokenizer", default="")
    c.add_argument("--vocab-size", type=int, default=65536)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        man = build(a.rows, a.tokenizer, a.out, a.shard_rows, a.max_tokens)
        print(json.dumps({"counts": man["counts"], "drops": man["drops"]}, indent=1))
        return 0
    splits = {s: D.PackSplit(a.pack, s) for s in ("train", "val")}
    res = preflight(a.pack, a.model_tokenizer or os.path.join(a.pack, "tokenizer.json"), splits, a.vocab_size)
    print(json.dumps(res, indent=1))
    return 0 if res["pass"] else 6


if __name__ == "__main__":
    sys.exit(main())
