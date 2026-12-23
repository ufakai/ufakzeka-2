"""DPO pair pack: the packer (CPU, run on a cloud machine by the data step), the reader, the step plan and the preflight.

    python -m ufakzeka2.train.dpo_data build --pairs pairs.jsonl --tokenizer tokenizer.json --out DIR \
        [--tokenizer-key ufakzeka-2/step2/tokenizer/b/tokenizer.json] [--shard-pairs 20000] [--max-tokens 4096]
    python -m ufakzeka2.train.dpo_data check --pack DIR [--model-tokenizer final_hf/tokenizer.json]

Input (one JSON object per line, written by the pair builder): `id` (str, unique), `category` (str), `split`
("train" or "val"), `prompt_text` (the rendered chat-template text up to and including the assistant generation
header, exactly what the model was given when it sampled), `chosen_text` and `rejected_text` (the generated reply
text with special tokens such as `<tool_call>` kept, without the end-of-turn token), `verifier` (str), `meta` (object).

Tokenisation, exactly as the template does it. The prompt is parsed back into messages and tools
(`sft_preflight.parse_rendered`), rendered again with the generation header and required to equal `prompt_text`
byte for byte (so it is a render of the one template and nothing else); its ids are `template.encode(...,
add_generation_prompt=True)`. A reply is split at the template's special and added token strings (each one id, as
a tokenizer that parses special strings gives it) and the text between them is encoded without special tokens,
which is what `template.encode` does inside an assistant span; the template's end-of-turn id (`<|im_end|>`) is
appended. The ids are therefore the canonical encoding of the decoded sample; a sampler that produced a
non-canonical id sequence for the same text is not detected here (the text is the same).

Drops, counted in the manifest: a pair whose longer sequence (prompt + reply + end token) is over `--max-tokens`
(both replies go, the pair is one unit), and a pair whose chosen and rejected ids are identical. A row with a missing
field, another split name, a duplicate id, a prompt that is not a template render ending in the assistant header,
or a reply holding `<|im_end|>` stops the build with its line number.

Pack layout, per split `train` and `val`: `<split>-NNNNN.tokens.u16` (per pair: prompt, chosen reply, rejected
reply, flat), `<split>-NNNNN.lens.i32` (pairs x 3: prompt, chosen and rejected lengths), `<split>-NNNNN.meta.jsonl`
(id, category, verifier, the three lengths, sha256 of prompt_text, meta); `tokenizer.json` (the file the pack was
encoded with, beside the pack and outside `files`, as the SFT pack's bridge layout has it) and `manifest.json`
(size and sha256 of every pack file, the tokenizer and template hashes, counts per category and split, drops).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass

import numpy as np

from ..chat import template as T

MAX_TOKENS = 4096
FORMAT = "dpo_pack_v1"
SHARD_RE = re.compile(r"^(train|val)-(\d{5})\.(tokens\.u16|lens\.i32|meta\.jsonl)$")
KINDS = ("tokens.u16", "lens.i32", "meta.jsonl")
TOKENIZER_KEY = "ufakzeka-2/step2/tokenizer/b/tokenizer.json"
FIELDS = ("id", "category", "split", "prompt_text", "chosen_text", "rejected_text", "verifier", "meta")
_SPLIT_RE = re.compile("(" + "|".join(re.escape(x) for x in sorted(T._SPECIAL_SET | set(T.TEMPLATE_ADDED), key=len,
                                                                   reverse=True)) + ")")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- tokenisation

def assistant_header() -> str:
    """The text the template writes for `add_generation_prompt` (`<|im_start|>assistant\\n`)."""
    m = [{"role": "user", "content": "x"}]
    a, b = T.render(m), T.render(m, add_generation_prompt=True)
    if not b.startswith(a):
        raise RuntimeError("the generation header is not a suffix of the render")
    return b[len(a):]


def encode_reply(tok, text: str) -> list[int]:
    """Reply ids without the end token: special and added token strings as their ids, the rest encoded plainly
    (the inside of an assistant span in `template.encode`)."""
    ids: list[int] = []
    old = tok.encode_special_tokens
    tok.encode_special_tokens = True
    try:
        for part in _SPLIT_RE.split(text):
            if not part:
                continue
            tid = tok.token_to_id(part) if (part in T._SPECIAL_SET or part in T.TEMPLATE_ADDED) else None
            if tid is not None:
                ids.append(tid)
            else:
                ids += tok.encode(part, add_special_tokens=False).ids
    finally:
        tok.encode_special_tokens = old
    return ids


def encode_prompt(tok, prompt_text: str, header: str) -> list[int]:
    """Prompt ids through the template; raises ValueError when the text is not a render of the one template."""
    from .sft_preflight import ParseError, parse_rendered
    if not prompt_text.endswith(header):
        raise ValueError("prompt_text does not end with the assistant generation header")
    try:
        msgs, tools = parse_rendered(prompt_text[:-len(header)])
        again = T.render(msgs, tools, add_generation_prompt=True)
    except (ParseError, T.TemplateError, json.JSONDecodeError, KeyError) as e:
        raise ValueError(f"prompt_text does not parse as a template render: {type(e).__name__}: {e}"[:300])
    if again != prompt_text:
        k = next((i for i, (x, y) in enumerate(zip(again, prompt_text)) if x != y), min(len(again), len(prompt_text)))
        raise ValueError(f"prompt_text is not what the template renders (first difference at char {k}: "
                         f"{prompt_text[max(0, k - 30):k + 30]!r})")
    ids, _ = T.encode(tok, msgs, tools, add_generation_prompt=True)
    return ids


# ---------------------------------------------------------------- packer

def build(pairs: str, tokenizer_json: str, out: str, shard_pairs: int = 20000, max_tokens: int = MAX_TOKENS,
          tokenizer_key: str = TOKENIZER_KEY, log=print) -> dict:
    from tokenizers import Tokenizer
    from .sft_preflight import template_sha
    tok = Tokenizer.from_file(tokenizer_json)
    eot = tok.token_to_id(T.IM_END)
    if eot is None:
        raise SystemExit(f"tokenizer lacks {T.IM_END}")
    V = tok.get_vocab_size(with_added_tokens=True)
    if V > 65536:
        raise SystemExit(f"vocabulary {V} does not fit uint16")
    header = assistant_header()
    os.makedirs(out, exist_ok=True)
    if any(SHARD_RE.match(f) for f in os.listdir(out)):
        raise SystemExit(f"{out} already holds pack shards: use an empty directory")
    rows = {"train": [], "val": []}
    seen: set[str] = set()
    drops = {"over_max_tokens": 0, "identical": 0}
    drop_ids = {"over_max_tokens": [], "identical": []}
    n_in = 0
    with open(pairs, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            n_in += 1
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{pairs}:{ln}: not JSON: {e}")
            miss = [k for k in FIELDS if k not in r]
            if miss:
                raise SystemExit(f"{pairs}:{ln}: missing fields {miss}")
            bad = [k for k in FIELDS if k != "meta" and not isinstance(r[k], str)]
            if bad or not isinstance(r["meta"], dict):
                raise SystemExit(f"{pairs}:{ln}: wrong types in {bad or ['meta']}")
            if r["split"] not in rows:
                raise SystemExit(f"{pairs}:{ln}: split {r['split']!r} is not train or val")
            if r["id"] in seen:
                raise SystemExit(f"{pairs}:{ln}: duplicate id {r['id']!r}")
            seen.add(r["id"])
            for k in ("chosen_text", "rejected_text"):
                if T.IM_END in r[k]:
                    raise SystemExit(f"{pairs}:{ln}: {k} holds {T.IM_END}; the packer appends the end token")
            try:
                p = encode_prompt(tok, r["prompt_text"], header)
            except ValueError as e:
                raise SystemExit(f"{pairs}:{ln} ({r['id']}): {e}")
            c = encode_reply(tok, r["chosen_text"]) + [eot]
            j = encode_reply(tok, r["rejected_text"]) + [eot]
            if c == j:
                drops["identical"] += 1
                drop_ids["identical"].append(r["id"])
                continue
            if len(p) + max(len(c), len(j)) > max_tokens:
                drops["over_max_tokens"] += 1
                drop_ids["over_max_tokens"].append(r["id"])
                continue
            rows[r["split"]].append((r, p, c, j))
            if n_in % 5000 == 0:
                log(f"read {n_in} rows")
    if not rows["train"] or not rows["val"]:
        raise SystemExit(f"both splits need pairs: train {len(rows['train'])}, val {len(rows['val'])}")
    shutil.copy(tokenizer_json, os.path.join(out, "tokenizer.json"))
    counts: dict = {}
    for split, rs in rows.items():
        for s0 in range(0, len(rs), shard_pairs):
            part = rs[s0:s0 + shard_pairs]
            base = f"{split}-{s0 // shard_pairs:05d}"
            flat = np.concatenate([np.asarray(p + c + j, dtype=np.uint16) for _, p, c, j in part])
            lens = np.asarray([[len(p), len(c), len(j)] for _, p, c, j in part], dtype=np.int32)
            flat.tofile(os.path.join(out, base + ".tokens.u16"))
            lens.tofile(os.path.join(out, base + ".lens.i32"))
            with open(os.path.join(out, base + ".meta.jsonl"), "w", encoding="utf-8") as f:
                for r, p, c, j in part:
                    f.write(json.dumps({"id": r["id"], "category": r["category"], "verifier": r["verifier"],
                                        "n_prompt": len(p), "n_chosen": len(c), "n_rejected": len(j),
                                        "prompt_sha256": sha_bytes(r["prompt_text"].encode("utf-8")),
                                        "meta": r["meta"]}, ensure_ascii=False) + "\n")
        cs = counts.setdefault(split, {})
        for r, p, c, j in rs:
            x = cs.setdefault(r["category"], {"pairs": 0, "prompt_tokens": 0, "chosen_tokens": 0,
                                              "rejected_tokens": 0})
            x["pairs"] += 1
            x["prompt_tokens"] += len(p)
            x["chosen_tokens"] += len(c)
            x["rejected_tokens"] += len(j)
    files = {f: {"size": os.path.getsize(os.path.join(out, f)), "sha256": sha_file(os.path.join(out, f))}
             for f in sorted(os.listdir(out)) if SHARD_RE.match(f)}
    man = {"format": FORMAT, "files": files,
           "tokenizer": {"key": tokenizer_key, "sha256": sha_file(tokenizer_json), "vocab_size": V},
           "template": {"sha256": template_sha()}, "end_token": {"text": T.IM_END, "id": eot},
           "assistant_header": header, "max_tokens": max_tokens, "rows_in": n_in,
           "pairs": {s: len(rs) for s, rs in rows.items()}, "counts": counts, "dropped": drops,
           "dropped_ids_sample": {k: v[:50] for k, v in drop_ids.items()},
           "source": {"file": os.path.basename(pairs), "sha256": sha_file(pairs)}}
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    log(f"DPO PACK DONE {out}: train {len(rows['train'])} val {len(rows['val'])} pairs, dropped {drops}")
    return man


# ---------------------------------------------------------------- reader

def shard_files(root: str, split: str) -> list[dict[str, str]]:
    by: dict[str, dict[str, str]] = {}
    for f in sorted(os.listdir(root)):
        m = SHARD_RE.match(f)
        if m and m.group(1) == split:
            by.setdefault(m.group(2), {})[m.group(3)] = f
    out = []
    for n in sorted(by):
        miss = [k for k in KINDS if k not in by[n]]
        if miss:
            raise ValueError(f"{split}-{n}: missing {miss}")
        out.append(by[n])
    if not out:
        raise ValueError(f"no {split} shards in {root}")
    return out


class PairSplit:
    """One split of the pair pack, memory-mapped. Pair i is (prompt, chosen, rejected) int64 arrays; a sequence is
    prompt + reply, and `length[i]` is the longer of the pair's two sequences."""

    def __init__(self, root: str, split: str, max_tokens: int = MAX_TOKENS):
        self.root, self.split = root, split
        self.files = shard_files(root, split)
        self.tok_maps = []
        shard, start, lens, cat, ids, ver = [], [], [], [], [], []
        self.categories: list[str] = []
        ci: dict[str, int] = {}
        for s, fs in enumerate(self.files):
            tk = np.memmap(os.path.join(root, fs["tokens.u16"]), dtype=np.uint16, mode="r")
            ln = np.fromfile(os.path.join(root, fs["lens.i32"]), dtype=np.int32).reshape(-1, 3)
            rows = [json.loads(x) for x in open(os.path.join(root, fs["meta.jsonl"]), encoding="utf-8") if x.strip()]
            if len(rows) != len(ln):
                raise ValueError(f"{fs['meta.jsonl']}: {len(rows)} rows for {len(ln)} pairs")
            if int(ln.sum()) != len(tk):
                raise ValueError(f"{fs['tokens.u16']}: {len(tk)} tokens, lengths sum to {int(ln.sum())}")
            if (ln[:, 0] < 1).any() or (ln[:, 1:] < 1).any():
                raise ValueError(f"{fs['lens.i32']}: an empty prompt or reply")
            st = np.concatenate([[0], np.cumsum(ln.sum(1))[:-1]])
            for j, r in enumerate(rows):
                if [r.get("n_prompt"), r.get("n_chosen"), r.get("n_rejected")] != ln[j].tolist():
                    raise ValueError(f"{r.get('id')}: meta lengths differ from {fs['lens.i32']}")
                c = str(r.get("category", "unknown"))
                if c not in ci:
                    ci[c] = len(self.categories)
                    self.categories.append(c)
                shard.append(s)
                start.append(int(st[j]))
                lens.append(ln[j])
                cat.append(ci[c])
                ids.append(str(r["id"]))
                ver.append(str(r.get("verifier", "")))
            self.tok_maps.append(tk)
        if not ids:
            raise ValueError(f"{split}: no pairs")
        self.shard = np.asarray(shard, dtype=np.int32)
        self.start = np.asarray(start, dtype=np.int64)
        self.lens = np.asarray(lens, dtype=np.int64).reshape(-1, 3)
        self.category = np.asarray(cat, dtype=np.int32)
        self.ids, self.verifier = ids, ver
        self.length = self.lens[:, 0] + self.lens[:, 1:].max(1)
        if int(self.length.max()) > max_tokens:
            raise ValueError(f"{split}: a pair has {int(self.length.max())} tokens, over {max_tokens}")

    def __len__(self) -> int:
        return len(self.ids)

    def pair(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s, a = int(self.shard[i]), int(self.start[i])
        p, c, r = (int(x) for x in self.lens[i])
        t = self.tok_maps[s][a:a + p + c + r].astype(np.int64)
        return t[:p], t[p:p + c], t[p + c:]


class SeqView:
    """The pair split seen as single sequences (2i chosen, 2i + 1 rejected) with the reply as the loss mask: the
    interface of `sft_data.PackSplit` that `sft_padprobe` reads."""

    def __init__(self, sp: PairSplit):
        self.sp = sp
        self.length = np.stack([sp.lens[:, 0] + sp.lens[:, 1], sp.lens[:, 0] + sp.lens[:, 2]], 1).reshape(-1)
        self.family = np.repeat(sp.category, 2)
        self.families = sp.categories
        self.ids = [f"{x}/{k}" for x in sp.ids for k in ("chosen", "rejected")]

    def __len__(self) -> int:
        return len(self.ids)

    def example(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        p, c, r = self.sp.pair(j // 2)
        y = c if j % 2 == 0 else r
        return np.concatenate([p, y]), np.concatenate([np.zeros(len(p), np.uint8), np.ones(len(y), np.uint8)])

    def n_loss(self, j: int) -> int:
        return int(self.sp.lens[j // 2, 1 + j % 2])


# ---------------------------------------------------------------- the step plan and micro-batches

def pairs_per_micro(L: int, mb_tokens: int) -> int:
    """Pairs in a micro-batch of bucket L: two rows each (chosen, rejected), `mb_tokens // L` rows at most."""
    return max(1, (mb_tokens // L) // 2)


@dataclass(frozen=True)
class Micro:
    L: int
    idx: tuple[int, ...]   # pair indices


def bucket_for(n: int, buckets) -> int:
    for L in buckets:
        if n <= L + 1:
            return L
    raise ValueError(f"sequence of {n} tokens is longer than the largest bucket {buckets[-1]} + 1")


def epoch_plan(lengths: np.ndarray, seed: int, epoch: int, buckets, mb_tokens: int, batch_pairs: int,
               fixed_order: bool = False) -> list[list[Micro]]:
    """Steps of one epoch. The pairs in the order of numpy PCG64([seed, epoch]) are cut into steps of `batch_pairs`
    (the last may be shorter); inside a step each pair goes to the smallest bucket that holds its longer sequence and
    each bucket is cut into micro-batches of `pairs_per_micro` pairs, largest bucket first. A step's loss is the mean
    over its pairs, so the cut into micro-batches does not change it. The batch at (epoch, step) depends on nothing
    else, so a resume is exact by construction."""
    rng = np.random.Generator(np.random.PCG64([seed, epoch]))
    n = len(lengths)
    perm = np.arange(n) if fixed_order else rng.permutation(n)
    bucket_of = np.asarray([bucket_for(int(x), buckets) for x in lengths])
    steps = []
    for s0 in range(0, n, batch_pairs):
        grp = perm[s0:s0 + batch_pairs]
        mbs = []
        for L in sorted(buckets, reverse=True):
            members = grp[bucket_of[grp] == L]
            k = pairs_per_micro(L, mb_tokens)
            mbs += [Micro(L, tuple(int(x) for x in members[q:q + k])) for q in range(0, len(members), k)]
        steps.append(mbs)
    return steps


def plan_digest(plans) -> str:
    h = hashlib.sha256()
    for e, steps in enumerate(plans):
        for s, st in enumerate(steps):
            for mb in st:
                h.update(f"{e}.{s}.{mb.L}:".encode())
                h.update(np.asarray(mb.idx, dtype=np.int64).tobytes())
    return h.hexdigest()


def assemble(sp: PairSplit, mb: Micro, mb_tokens: int, pad_id: int):
    """(ids int64, mask uint8) of shape (2 x pairs_per_micro, L + 1), rows 2k chosen and 2k + 1 rejected of pair k;
    the mask is 1 on reply tokens (reply and end token); and the reply lengths (n_chosen, n_rejected) of the real
    pairs. Rows past the real pairs are padding with no mask."""
    k = pairs_per_micro(mb.L, mb_tokens)
    x = np.full((2 * k, mb.L + 1), pad_id, dtype=np.int64)
    m = np.zeros((2 * k, mb.L + 1), dtype=np.uint8)
    nc, nr = [], []
    for q, i in enumerate(mb.idx):
        p, c, r = sp.pair(i)
        for row, y in ((2 * q, c), (2 * q + 1, r)):
            x[row, :len(p)] = p
            x[row, len(p):len(p) + len(y)] = y
            m[row, len(p):len(p) + len(y)] = 1
        nc.append(len(c))
        nr.append(len(r))
    return x, m, np.asarray(nc, dtype=np.int64), np.asarray(nr, dtype=np.int64)


def val_selection(sp: PairSplit, per_category: int, seed: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64([seed, 10_000]))
    take, seen = [], {}
    for i in rng.permutation(len(sp)):
        c = int(sp.category[i])
        if seen.get(c, 0) < per_category:
            seen[c] = seen.get(c, 0) + 1
            take.append(int(i))
    return np.asarray(sorted(take), dtype=np.int64)


# ---------------------------------------------------------------- preflight

def preflight(pack: str, model_tokenizer_json: str, splits: dict[str, PairSplit], emb=None, sample_per_category: int = 16,
              seed: int = 0, log=print, vocab_size: int | None = None, pack_tokenizer_json: str | None = None) -> dict:
    """Every check before a paid DPO step: pack files against the manifest (size, sha256), the pack's tokenizer and
    the template against the manifest's hashes, the model's tokenizer equal to the pack's by function, the control
    strings one id each with a finite non-zero embedding row, every pair's structure (ids in the vocabulary, the
    prompt ending in the assistant header ids, each reply closed by the end-of-turn id and holding no other one,
    chosen and rejected differ), and a round trip on a sample of every category (the prompt parses, re-renders to the
    same text and re-encodes to the same ids; each reply re-encodes to the same ids). Two decoded pairs are logged."""
    from tokenizers import Tokenizer
    from . import sft_preflight as P
    res: dict = {"checks": {}, "failures": [], "warnings": []}

    def fail(name, msg):
        res["failures"].append(f"{name}: {msg}")

    man_p = os.path.join(pack, "manifest.json")
    man = json.load(open(man_p, encoding="utf-8"))
    res["pack_manifest_sha256"] = sha_file(man_p)
    if man.get("format") != FORMAT:
        fail("pack", f"manifest format {man.get('format')!r} is not {FORMAT}")
    mf = P.manifest_files(man)
    need = [f for sp in splits.values() for fs in sp.files for f in fs.values()]
    bad = []
    for f in need:
        p, row = os.path.join(pack, f), mf.get(f)
        if row is None:
            bad.append(f"{f} not in manifest")
        elif os.path.getsize(p) != row["size"]:
            bad.append(f"{f} size {os.path.getsize(p)} != {row['size']}")
        elif sha_file(p) != row["sha256"]:
            bad.append(f"{f} sha256 differs")
    extra = sorted(set(mf) - set(need))
    if extra:
        bad.append(f"manifest lists files the reader did not find: {extra[:5]}")
    res["checks"]["pack_files"] = {"files": len(need), "bad": bad}
    for b in bad:
        fail("pack", b)

    src = pack_tokenizer_json if pack_tokenizer_json and os.path.exists(pack_tokenizer_json) else model_tokenizer_json
    tok_sha, tpl_sha = sha_file(src), P.template_sha()
    m_tok, m_tpl = P.manifest_value(man, P.TOKENIZER_KEYS), P.manifest_value(man, P.TEMPLATE_KEYS)
    res["checks"]["hashes"] = {"tokenizer_file": src, "tokenizer": tok_sha, "manifest_tokenizer": m_tok,
                               "template": tpl_sha, "manifest_template": m_tpl}
    if m_tok != tok_sha:
        fail("tokenizer", f"{os.path.basename(src)} sha256 {tok_sha[:12]} != manifest {str(m_tok)[:12]}")
    if m_tpl != tpl_sha:
        fail("template", f"chat template sha256 {tpl_sha[:12]} != manifest {str(m_tpl)[:12]}")
    tok = Tokenizer.from_file(src)
    if src != model_tokenizer_json:
        probe = [T.render([{"role": "user", "content": "Merhaba! 12 + 30 kaç eder? İ ı ş ğ ü ö ç"},
                           {"role": "assistant", "content": "42.", "tool_calls": [
                               {"name": "hesap", "arguments": {"ifade": "12+30"}}]},
                           {"role": "tool", "content": "{\"sonuc\": 42}"},
                           {"role": "assistant", "content": "Sonuç 42."}], add_generation_prompt=True),
                 "def f(x):\n    return x ** 2  # kod\n"]
        d = P.tokenizer_differences(tok, Tokenizer.from_file(model_tokenizer_json), probe)
        res["checks"]["model_tokenizer_matches_pack"] = not d
        for x in d:
            fail("tokenizer", f"the model's tokenizer differs from the pack's: {x}")

    norms = None
    if emb is not None:
        import torch
        with torch.no_grad():
            norms = emb.detach().float().norm(dim=1).cpu().numpy()
    ctrl = {}
    for s in P.CONTROL_STRINGS:
        tid = tok.token_to_id(s)
        enc = tok.encode(s, add_special_tokens=False).ids
        ctrl[s] = {"id": tid, "encodes_to": enc}
        if tid is None or enc != [tid]:
            fail("control", f"{s} does not encode to exactly one id ({enc})")
        elif norms is not None:
            if tid >= len(norms) or not np.isfinite(norms[tid]) or norms[tid] == 0.0:
                fail("control", f"{s} has no finite non-zero embedding row")
            else:
                ctrl[s]["norm"] = round(float(norms[tid]), 4)
    res["checks"]["control_strings"] = ctrl

    eot = tok.token_to_id(T.IM_END)
    if (man.get("end_token") or {}).get("id") != eot:
        fail("pack", f"manifest end token {man.get('end_token')} is not {T.IM_END} = {eot}")
    hdr = encode_reply(tok, assistant_header())
    V = vocab_size or tok.get_vocab_size(with_added_tokens=True)
    st = {}
    for name, sp in splits.items():
        n_bad = {"vocab": 0, "header": 0, "end": 0, "inner_end": 0, "identical": 0}
        for s, mm in enumerate(sp.tok_maps):
            if int(np.asarray(mm).max()) >= V:
                n_bad["vocab"] += 1
        for i in range(len(sp)):
            p, c, r = sp.pair(i)
            if len(p) < len(hdr) or p[-len(hdr):].tolist() != hdr:
                n_bad["header"] += 1
            if c[-1] != eot or r[-1] != eot:
                n_bad["end"] += 1
            if (c[:-1] == eot).any() or (r[:-1] == eot).any():
                n_bad["inner_end"] += 1
            if len(c) == len(r) and np.array_equal(c, r):
                n_bad["identical"] += 1
        cats = {}
        for ci, cn in enumerate(sp.categories):
            sel = sp.category == ci
            cats[cn] = {"pairs": int(sel.sum()), "max_len": int(sp.length[sel].max())}
        man_n = ((man.get("pairs") or {}).get(name))
        if man_n != len(sp):
            fail("structure", f"{name}: manifest says {man_n} pairs, the shards hold {len(sp)}")
        st[name] = {"pairs": len(sp), "categories": cats, "bad": n_bad, "max_len": int(sp.length.max())}
        for k, v in n_bad.items():
            if v:
                fail("structure", f"{name}: {v} {'shards' if k == 'vocab' else 'pairs'} fail the {k} check")
    res["checks"]["structure"] = st

    rng = np.random.Generator(np.random.PCG64([seed, 77]))
    rt = {}
    shown = 0
    for name, sp in splits.items():
        for ci, cn in enumerate(sp.categories):
            members = np.flatnonzero(sp.category == ci)
            pick = rng.choice(members, size=min(sample_per_category, len(members)), replace=False)
            r_ = rt.setdefault(f"{name}/{cn}", {"checked": 0, "failed": 0, "problems": []})
            for i in pick:
                p, c, r = sp.pair(int(i))
                probs = []
                ptext = tok.decode(p.tolist(), skip_special_tokens=False)
                try:
                    if encode_prompt(tok, ptext, assistant_header()) != p.tolist():
                        probs.append("prompt ids differ from template.encode of the decoded prompt")
                except ValueError as e:
                    probs.append(str(e)[:200])
                for nm, y in (("chosen", c), ("rejected", r)):
                    txt = tok.decode(y[:-1].tolist(), skip_special_tokens=False)
                    if encode_reply(tok, txt) != y[:-1].tolist():
                        probs.append(f"{nm} reply does not re-encode to the same ids")
                r_["checked"] += 1
                if probs:
                    r_["failed"] += 1
                    if len(r_["problems"]) < 5:
                        r_["problems"].append({"id": sp.ids[int(i)], "problems": probs})
                elif name == "train" and shown < 2:
                    shown += 1
                    log(f"PREFLIGHT_PAIR id={sp.ids[int(i)]} category={cn} verifier={sp.verifier[int(i)]} prompt "
                        f"{len(p)} chosen {len(c)} rejected {len(r)} tokens\n--- prompt (tail)\n"
                        f"{ptext[-600:]}\n--- chosen\n{tok.decode(c.tolist(), skip_special_tokens=False)[:800]}\n"
                        f"--- rejected\n{tok.decode(r.tolist(), skip_special_tokens=False)[:800]}")
            if r_["failed"]:
                fail("round_trip", f"{name}/{cn}: {r_['failed']} of {r_['checked']} pairs fail, e.g. {r_['problems'][0]}")
    res["checks"]["round_trip"] = rt
    res["pass"] = not res["failures"]
    return res


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DPO pair pack: build or check")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--pairs", required=True)
    b.add_argument("--tokenizer", required=True, help="the project tokenizer.json (the file the pack is encoded with)")
    b.add_argument("--out", required=True)
    b.add_argument("--tokenizer-key", default=TOKENIZER_KEY, help="object-store key of that tokenizer file (the bridge reads it)")
    b.add_argument("--shard-pairs", type=int, default=20000)
    b.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    c = sub.add_parser("check")
    c.add_argument("--pack", required=True)
    c.add_argument("--model-tokenizer", default="", help="default: the pack's tokenizer.json")
    c.add_argument("--sample", type=int, default=16)
    c.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.pairs, a.tokenizer, a.out, a.shard_pairs, a.max_tokens, a.tokenizer_key)
        return 0
    tj = os.path.join(a.pack, "tokenizer.json")
    sp = {s: PairSplit(a.pack, s, a.max_tokens) for s in ("train", "val")}
    r = preflight(a.pack, a.model_tokenizer or tj, sp, sample_per_category=a.sample, pack_tokenizer_json=tj)
    print(json.dumps({k: v for k, v in r.items() if k != "checks"}, indent=1))
    print("CHECK", "PASS" if r["pass"] else "FAIL")
    return 0 if r["pass"] else 6


if __name__ == "__main__":
    sys.exit(main())
