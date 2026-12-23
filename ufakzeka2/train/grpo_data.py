"""GRPO prompt pools: the builder (CPU, run where the pool rows are made), the reader, the deterministic prompt stream
with domain weights, the held-out selection, the micro-batch plan and the preflight.

    python -m ufakzeka2.train.grpo_data build --rows tools.jsonl.gz [more ...] --tokenizer tokenizer.json --out DIR
    python -m ufakzeka2.train.grpo_data check --pool DIR [--model-tokenizer final_hf/tokenizer.json]

Input rows (jsonl or jsonl.gz, one object per line):
    id          str, unique over all files
    domain      str: the mixing and reporting unit ("tools", "nocall", "ask", "grounded", "letter", "maths", ...)
    split       "train" or "heldout"
    prompt_text the conversation rendered by the one chat template up to and including the assistant header
                (`template.render(messages, tools, add_generation_prompt=True)`)
    max_new     int, the reply token limit; a reply that reaches it without an end token scores the reward floor
    verifier    object, `kind` one of grpo_rewards.KINDS plus that kind's fields (grpo_rewards docstring)
    meta        object, optional, carried through
    reference   str, optional: a known-good reply; the build requires it to pass its verifier

The build parses every prompt back into messages and tools, requires the template to render it to the same text,
encodes it with `template.encode`, and fills the verifier's `tools` (from the prompt), `context` (system, user and
tool-result text, for the stated-value checks) and `user` (user text) where the row does not give them. It refuses
a duplicate id, a prompt that is in both splits, an unknown verifier kind, a verifier without its fields, a
reference that does not pass, and a prompt that is not a template render.

Pool layout: `train.jsonl.gz` and `heldout.jsonl.gz` (rows as above plus `prompt_ids`), `tokenizer.json` (beside the
pool, outside `files`, as the DPO pack has it) and `manifest.json` (format, size and sha256 of the two row files, the
tokenizer as {key, sha256} the bridge fetches it by, the template hash, counts per split, domain and verifier kind,
the longest prompt). Upload the pool to the object store under a prefix ending in its name, then `bridge.py to-volume --pack
<prefix>` puts it at `pack/<name>/` on the storage volume.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass

import numpy as np

from ..chat import template as T
from . import grpo_rewards as GR

FORMAT = "grpo_pool_v1"
SPLITS = ("train", "heldout")
FIELDS = ("id", "domain", "split", "prompt_text", "max_new", "verifier")
TOKENIZER_KEY = "ufakzeka-2/step2/tokenizer/b/tokenizer.json"


def h64(*parts) -> int:
    """A 64-bit hash of the parts (blake2b), independent of library versions: the stream's order key."""
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        b = str(p).encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return int.from_bytes(h.digest(), "little")


def read_rows(path: str) -> list[dict]:
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _write_gz(path: str, rows: list[dict]):
    """Deterministic gzip (no name, mtime 0), so the same rows give the same bytes and hash."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as g:
        for r in rows:
            g.write((json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    with open(path, "wb") as f:
        f.write(buf.getvalue())


def conversation_text(messages: list[dict], roles=("system", "user", "tool")) -> str:
    return "\n".join(m.get("content") or "" for m in messages if m["role"] in roles)


def verifier_from_dpo(p: dict) -> dict:
    """A DPO round 1 pool row ({category, messages, tools, gold}) as a GRPO verifier object."""
    g, cat = dict(p.get("gold") or {}), p["category"]
    base = {"tools": p.get("tools") or [], "context": conversation_text(p["messages"]),
            "user": conversation_text(p["messages"], ("user",))}
    if cat == "toolcall":
        return {"kind": "toolcall", "calls": g["calls"], **base}
    if cat == "nocall":
        return {"kind": "nocall", "request_like": g.get("kind") not in ("twin_chat",), **base}
    if cat == "ask":
        mode = g.get("kind", "missing")
        v = {"kind": "ask", "mode": "missing" if mode == "missing" else "runtime_date", "target": g["target"], **base}
        if v["mode"] == "missing":
            v["missing"] = g["missing"]
        else:
            v.update(date_params=g["date_params"], relative_ok=g.get("relative_ok") or {},
                     relative_words=g.get("relative_words") or [], date_tool=g.get("date_tool"))
        return v
    if cat in ("grounded_ans", "grounded_unans"):
        return {"kind": "grounded", "answerable": cat == "grounded_ans", "answers": g.get("answers") or [],
                "passage": g.get("passage", ""), "question": g.get("question", ""),
                "absent_answer": g.get("absent_answer")}
    if cat == "format" and g.get("kind") == "letter":
        return {"kind": "letter", "letter": g["letter"], "n": g.get("n", 4)}
    if cat == "maths":
        return {"kind": "maths", "answer": g["answer"]}
    raise ValueError(f"no GRPO verifier for DPO category {cat!r}")


# ---------------------------------------------------------------- build

def build(row_files: list[str], tokenizer_json: str, out: str, tokenizer_key: str = TOKENIZER_KEY, log=print) -> dict:
    from tokenizers import Tokenizer
    from . import dpo_data as DD
    from . import sft_preflight as P
    from .sft_preflight import parse_rendered
    tok = Tokenizer.from_file(tokenizer_json)
    header = DD.assistant_header()
    seen: set[str] = set()
    by_split: dict[str, list[dict]] = {s: [] for s in SPLITS}
    texts: dict[str, set] = {s: set() for s in SPLITS}
    for path in row_files:
        for ln, r in enumerate(read_rows(path), 1):
            where = f"{os.path.basename(path)} line {ln}"
            miss = [f for f in FIELDS if f not in r]
            if miss:
                raise SystemExit(f"{where}: missing fields {miss}")
            if r["split"] not in SPLITS:
                raise SystemExit(f"{where}: split {r['split']!r} is not one of {SPLITS}")
            if r["id"] in seen:
                raise SystemExit(f"{where}: duplicate id {r['id']!r}")
            seen.add(r["id"])
            if not (isinstance(r["max_new"], int) and r["max_new"] > 0):
                raise SystemExit(f"{where}: max_new must be a positive int")
            try:
                ids = DD.encode_prompt(tok, r["prompt_text"], header)
            except ValueError as e:
                raise SystemExit(f"{where}: {e}")
            msgs, tools = parse_rendered(r["prompt_text"][:-len(header)])
            v = dict(r["verifier"])
            v.setdefault("tools", tools or [])
            v.setdefault("context", conversation_text(msgs))
            v.setdefault("user", conversation_text(msgs, ("user",)))
            probs = GR.check_verifier(v)
            if probs:
                raise SystemExit(f"{where}: verifier: {probs}")
            if r.get("reference") is not None:
                sc = GR.score(v, r["reference"] + T.IM_END, True)
                if not sc.passed:
                    raise SystemExit(f"{where}: the reference reply does not pass its verifier ({sc.kind}, "
                                     f"{sc.reward})")
            row = {k: r[k] for k in FIELDS if k != "verifier"}
            row.update(verifier=v, prompt_ids=ids, meta=r.get("meta") or {})
            if r.get("reference") is not None:
                row["reference"] = r["reference"]
            by_split[r["split"]].append(row)
            texts[r["split"]].add(r["prompt_text"])
    both = texts["train"] & texts["heldout"]
    if both:
        raise SystemExit(f"{len(both)} prompts are in both splits")
    os.makedirs(out, exist_ok=True)
    files = {}
    for s in SPLITS:
        rows = sorted(by_split[s], key=lambda x: x["id"])
        p = os.path.join(out, f"{s}.jsonl.gz")
        _write_gz(p, rows)
        files[f"{s}.jsonl.gz"] = {"size": os.path.getsize(p), "sha256": P.sha_file(p)}
    shutil.copyfile(tokenizer_json, os.path.join(out, "tokenizer.json"))
    counts = {s: {} for s in SPLITS}
    for s in SPLITS:
        for r in by_split[s]:
            d = counts[s].setdefault(r["domain"], {"rows": 0, "kinds": {}})
            d["rows"] += 1
            k = r["verifier"]["kind"]
            d["kinds"][k] = d["kinds"].get(k, 0) + 1
    man = {"format": FORMAT, "files": files,
           "tokenizer": {"key": tokenizer_key, "sha256": P.sha_file(tokenizer_json),
                         "vocab_size": tok.get_vocab_size(with_added_tokens=True)},
           "template": {"sha256": P.template_sha()},
           "end_token": {"text": T.IM_END, "id": tok.token_to_id(T.IM_END)},
           "rows": {s: len(by_split[s]) for s in SPLITS}, "counts": counts,
           "max_prompt_tokens": max((len(r["prompt_ids"]) for s in SPLITS for r in by_split[s]), default=0),
           "max_new_max": max((r["max_new"] for s in SPLITS for r in by_split[s]), default=0),
           "sources": [os.path.basename(f) for f in row_files]}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    log(f"GRPO pool {out}: {man['rows']} rows, counts {json.dumps(counts, ensure_ascii=False)}")
    return man


# ---------------------------------------------------------------- reader

class Pool:
    """One split of a built pool, in id order."""

    def __init__(self, root: str, split: str):
        self.root, self.split = root, split
        self.file = f"{split}.jsonl.gz"
        rows = read_rows(os.path.join(root, self.file))
        self.rows = rows
        self.ids = [r["id"] for r in rows]
        self.domain = [r["domain"] for r in rows]
        self.domains = sorted(set(self.domain))
        self.prompt_ids = [np.asarray(r["prompt_ids"], dtype=np.int64) for r in rows]
        self.max_new = np.asarray([r["max_new"] for r in rows], dtype=np.int64)
        self.verifier = [r["verifier"] for r in rows]

    def __len__(self):
        return len(self.rows)

    def by_domain(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for i, d in enumerate(self.domain):
            out.setdefault(d, []).append(i)
        return out


def parse_weights(spec: str, domains: list[str], sizes: dict[str, int]) -> dict[str, float]:
    """`--domain-weights`: "" or "auto" = proportional to the pool's rows per domain; otherwise "d=w,d=w" (a domain
    left out gets weight 0 and is never drawn). Normalised to sum 1."""
    if not spec or spec == "auto":
        w = {d: float(sizes[d]) for d in domains}
    else:
        w = {}
        for part in spec.split(","):
            k, _, v = part.partition("=")
            k = k.strip()
            if k not in domains:
                raise ValueError(f"domain {k!r} is not in the pool ({domains})")
            w[k] = float(v)
        w = {d: w.get(d, 0.0) for d in domains}
    tot = sum(w.values())
    if tot <= 0 or any(x < 0 for x in w.values()):
        raise ValueError(f"bad domain weights {w}")
    return {d: x / tot for d, x in w.items()}


class Stream:
    """The train prompts as one endless sequence fixed by (seed, weights): draw j takes the domain picked by smooth
    weighted round robin (every window of draws holds the domains in proportion, so calling, not calling, asking and
    grounded prompts share each batch), and that domain's k-th draw takes position k mod n of the domain's epoch
    k // n order (rows sorted by a hash of seed, domain, epoch and id). The only state is the cursor j."""

    def __init__(self, pool: Pool, weights: dict[str, float], seed: int):
        self.pool, self.seed = pool, seed
        self.members = {d: v for d, v in pool.by_domain().items() if weights.get(d, 0) > 0}
        self.order = [d for d in sorted(self.members)]
        self.w = [weights[d] for d in self.order]
        self._cur = [0.0] * len(self.order)
        self._count = {d: 0 for d in self.order}
        self._j = 0
        self._epochs: dict[tuple[str, int], list[int]] = {}

    def _pick(self) -> str:
        for i, w in enumerate(self.w):
            self._cur[i] += w
        best = max(range(len(self.order)), key=lambda i: (self._cur[i], -i))
        self._cur[best] -= 1.0
        return self.order[best]

    def _epoch(self, d: str, e: int) -> list[int]:
        key = (d, e)
        if key not in self._epochs:
            m = self.members[d]
            self._epochs[key] = sorted(m, key=lambda i: h64(self.seed, d, e, self.pool.ids[i]))
            if len(self._epochs) > 4 * len(self.order):
                for k in [k for k in self._epochs if k[1] < e - 1]:
                    self._epochs.pop(k, None)
        return self._epochs[key]

    def seek(self, j: int):
        """Fast-forward (or restart and forward) to cursor j."""
        if j < self._j:
            self.__init__(self.pool, dict(zip(self.order, self.w)), self.seed)
        while self._j < j:
            d = self._pick()
            self._count[d] += 1
            self._j += 1

    @property
    def cursor(self) -> int:
        return self._j

    def take(self, n: int) -> list[int]:
        out = []
        for _ in range(n):
            d = self._pick()
            k = self._count[d]
            m = len(self.members[d])
            out.append(self._epoch(d, k // m)[k % m])
            self._count[d] += 1
            self._j += 1
        return out

    def epochs_done(self) -> dict[str, float]:
        return {d: self._count[d] / len(self.members[d]) for d in self.order}


def heldout_selection(pool: Pool, per_domain: int, seed: int) -> list[int]:
    """The first `per_domain` rows of each domain in a hash order fixed by the seed (the same set at every
    evaluation and every session)."""
    out = []
    for d, m in sorted(pool.by_domain().items()):
        out += sorted(sorted(m, key=lambda i: h64(seed, "heldout", d, pool.ids[i]))[:per_domain])
    return out


# ---------------------------------------------------------------- micro-batches (rows right-padded to a bucket)

def bucket_for(n_tokens: int, buckets) -> int:
    """Smallest bucket L whose row (L + 1 slots: inputs and shifted targets) holds a sequence of n tokens."""
    for L in buckets:
        if n_tokens <= L + 1:
            return L
    raise ValueError(f"sequence of {n_tokens} tokens is longer than the largest bucket {buckets[-1]} + 1")


def rows_for(L: int, mb_tokens: int) -> int:
    return max(1, mb_tokens // L)


@dataclass(frozen=True)
class Micro:
    L: int
    rows: tuple


def micro_plan(lengths, buckets, mb_tokens: int) -> list[Micro]:
    """Rows (indices into `lengths`) grouped by bucket, longest bucket first, `rows_for(L)` rows per micro-batch, in
    index order inside a bucket (deterministic)."""
    by: dict[int, list[int]] = {}
    for i, n in enumerate(lengths):
        by.setdefault(bucket_for(int(n), buckets), []).append(i)
    out = []
    for L in sorted(by, reverse=True):
        r = rows_for(L, mb_tokens)
        m = by[L]
        out += [Micro(L, tuple(m[k:k + r])) for k in range(0, len(m), r)]
    return out


def assemble(seqs: list[np.ndarray], starts: list[int], mb: Micro, mb_tokens: int, pad_id: int):
    """(x, m) of a micro-batch, both (rows_for(L), L + 1): sequence s of row q at x[q, :len(s)], the loss mask on the
    reply tokens (positions starts[q] .. len(s) - 1), the remaining rows all padding with no loss."""
    R = rows_for(mb.L, mb_tokens)
    x = np.full((R, mb.L + 1), pad_id, dtype=np.int64)
    m = np.zeros((R, mb.L + 1), dtype=np.uint8)
    for q, i in enumerate(mb.rows):
        s = seqs[i]
        x[q, :len(s)] = s
        m[q, starts[i]:len(s)] = 1
    return x, m


def minibatch_split(n_rows: int, n_mb: int, seed: int, step: int) -> list[list[int]]:
    """Rows of a step in a hash order fixed by (seed, step), cut into `n_mb` near-equal parts (each sorted)."""
    order = sorted(range(n_rows), key=lambda i: h64(seed, "mb", step, i))
    k = math.ceil(n_rows / max(1, n_mb)) if n_rows else 0
    parts = [sorted(order[a:a + k]) for a in range(0, n_rows, k)] if k else []
    return [p for p in parts if p]


# ---------------------------------------------------------------- preflight

def preflight(pool_dir: str, model_tokenizer_json: str, pools: dict[str, Pool], emb=None, sample_per_domain: int = 8,
              max_seq: int | None = None, log=print, vocab_size: int | None = None,
              pool_tokenizer_json: str | None = None) -> dict:
    """Every check before a paid GRPO step: row files against the manifest (size, sha256), the pool's tokenizer and the
    template against the manifest's hashes, the model's tokenizer equal to the pool's by function, the control strings
    one id each with a finite non-zero embedding row, each row's prompt ids inside the vocabulary and ending in the
    assistant header ids, prompt + max_new within the largest bucket, the verifier complete, no id or prompt in both
    splits, and a round trip on a sample of every domain (decoded ids equal prompt_text, which encodes back to the same
    ids). References, where rows carry one, must pass their verifier."""
    from tokenizers import Tokenizer
    from . import dpo_data as DD
    from . import sft_preflight as P
    res: dict = {"checks": {}, "failures": [], "warnings": []}

    def fail(name, msg):
        res["failures"].append(f"{name}: {msg}")

    man_p = os.path.join(pool_dir, "manifest.json")
    man = json.load(open(man_p, encoding="utf-8"))
    res["pool_manifest_sha256"] = P.sha_file(man_p)
    if man.get("format") != FORMAT:
        fail("pool", f"manifest format {man.get('format')!r} is not {FORMAT}")
    mf = P.manifest_files(man)
    bad = []
    for f in [p.file for p in pools.values()]:
        p, row = os.path.join(pool_dir, f), mf.get(f)
        if row is None:
            bad.append(f"{f} not in manifest")
        elif os.path.getsize(p) != row["size"]:
            bad.append(f"{f} size {os.path.getsize(p)} != {row['size']}")
        elif P.sha_file(p) != row["sha256"]:
            bad.append(f"{f} sha256 differs")
    res["checks"]["pool_files"] = {"bad": bad}
    for b in bad:
        fail("pool", b)
    src = pool_tokenizer_json if pool_tokenizer_json and os.path.exists(pool_tokenizer_json) else model_tokenizer_json
    tok_sha, tpl_sha = P.sha_file(src), P.template_sha()
    m_tok, m_tpl = P.manifest_value(man, P.TOKENIZER_KEYS), P.manifest_value(man, P.TEMPLATE_KEYS)
    if m_tok != tok_sha:
        fail("tokenizer", f"{os.path.basename(src)} sha256 {tok_sha[:12]} != manifest {str(m_tok)[:12]}")
    if m_tpl != tpl_sha:
        fail("template", f"chat template sha256 {tpl_sha[:12]} != manifest {str(m_tpl)[:12]}")
    res["checks"]["hashes"] = {"tokenizer": tok_sha, "template": tpl_sha}
    tok = Tokenizer.from_file(src)
    if src != model_tokenizer_json:
        probe = [T.render([{"role": "user", "content": "Yarın 06:45'e koşu diye alarm kur. İ ı ş ğ ü ö ç"},
                           {"role": "assistant", "content": "", "tool_calls": [
                               {"name": "alarm_kur", "arguments": {"saat": "06:45", "etiket": "koşu"}}]},
                           {"role": "tool", "content": "{\"tamam\": true}"}], add_generation_prompt=True)]
        d = P.tokenizer_differences(tok, Tokenizer.from_file(model_tokenizer_json), probe)
        res["checks"]["model_tokenizer_matches_pool"] = not d
        for x in d:
            fail("tokenizer", f"the model's tokenizer differs from the pool's: {x}")
    norms = None
    if emb is not None:
        import torch
        with torch.no_grad():
            norms = emb.detach().float().norm(dim=1).cpu().numpy()
    ctrl = {}
    for s in P.CONTROL_STRINGS:
        tid = tok.token_to_id(s)
        enc = tok.encode(s, add_special_tokens=False).ids
        ctrl[s] = {"id": tid}
        if tid is None or enc != [tid]:
            fail("control", f"{s} does not encode to exactly one id ({enc})")
        elif norms is not None and (tid >= len(norms) or not np.isfinite(norms[tid]) or norms[tid] == 0.0):
            fail("control", f"{s} has no finite non-zero embedding row")
    res["checks"]["control_strings"] = ctrl
    hdr = DD.encode_reply(tok, DD.assistant_header())
    V = vocab_size or tok.get_vocab_size(with_added_tokens=True)
    st = {}
    for name, pl in pools.items():
        nb = {"vocab": 0, "header": 0, "length": 0, "verifier": 0, "reference": 0}
        for i in range(len(pl)):
            p = pl.prompt_ids[i]
            if len(p) and int(p.max()) >= V:
                nb["vocab"] += 1
            if len(p) < len(hdr) or p[-len(hdr):].tolist() != hdr:
                nb["header"] += 1
            if max_seq is not None and len(p) + int(pl.max_new[i]) > max_seq:
                nb["length"] += 1
            if GR.check_verifier(pl.verifier[i]):
                nb["verifier"] += 1
            ref = pl.rows[i].get("reference")
            if ref is not None and not GR.score(pl.verifier[i], ref + T.IM_END, True).passed:
                nb["reference"] += 1
        st[name] = {"rows": len(pl), "domains": {d: len(v) for d, v in pl.by_domain().items()}, "bad": nb}
        if (man.get("rows") or {}).get(name) != len(pl):
            fail("structure", f"{name}: manifest says {(man.get('rows') or {}).get(name)} rows, the file holds {len(pl)}")
        for k, v in nb.items():
            if v:
                fail("structure", f"{name}: {v} rows fail the {k} check")
    if "train" in pools and "heldout" in pools:
        a, b = pools["train"], pools["heldout"]
        if set(a.ids) & set(b.ids):
            fail("structure", "ids in both splits")
        if {r["prompt_text"] for r in a.rows} & {r["prompt_text"] for r in b.rows}:
            fail("structure", "prompts in both splits")
    res["checks"]["structure"] = st
    rt, shown = {}, 0
    for name, pl in pools.items():
        for d, m in sorted(pl.by_domain().items()):
            pick = sorted(m, key=lambda i: h64("preflight", pl.ids[i]))[:sample_per_domain]
            r_ = rt.setdefault(f"{name}/{d}", {"checked": 0, "failed": 0, "problems": []})
            for i in pick:
                probs = []
                text = tok.decode(pl.prompt_ids[i].tolist(), skip_special_tokens=False)
                if text != pl.rows[i]["prompt_text"]:
                    probs.append("decoded prompt ids differ from prompt_text")
                try:
                    if DD.encode_prompt(tok, pl.rows[i]["prompt_text"], DD.assistant_header()) != pl.prompt_ids[i].tolist():
                        probs.append("prompt_text does not encode to the stored ids")
                except ValueError as e:
                    probs.append(str(e)[:200])
                r_["checked"] += 1
                if probs:
                    r_["failed"] += 1
                    r_["problems"].append({"id": pl.ids[i], "problems": probs})
                elif name == "train" and shown < 2:
                    shown += 1
                    log(f"PREFLIGHT_PROMPT id={pl.ids[i]} domain={d} kind={pl.verifier[i]['kind']} "
                        f"{len(pl.prompt_ids[i])} tokens, max_new {int(pl.max_new[i])}\n--- prompt (tail)\n{text[-600:]}")
            if r_["failed"]:
                fail("round_trip", f"{name}/{d}: {r_['failed']} of {r_['checked']} fail, e.g. {r_['problems'][0]}")
    res["checks"]["round_trip"] = rt
    res["pass"] = not res["failures"]
    return res


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GRPO prompt pool: build or check")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--rows", nargs="+", required=True)
    b.add_argument("--tokenizer", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--tokenizer-key", default=TOKENIZER_KEY)
    c = sub.add_parser("check")
    c.add_argument("--pool", required=True)
    c.add_argument("--model-tokenizer", default="")
    c.add_argument("--sample", type=int, default=8)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.rows, a.tokenizer, a.out, a.tokenizer_key)
        return 0
    tj = os.path.join(a.pool, "tokenizer.json")
    pools = {s: Pool(a.pool, s) for s in SPLITS}
    r = preflight(a.pool, a.model_tokenizer or tj, pools, sample_per_domain=a.sample, pool_tokenizer_json=tj)
    print(json.dumps({k: v for k, v in r.items() if k != "checks"}, indent=1))
    print("CHECK", "PASS" if r["pass"] else "FAIL")
    return 0 if r["pass"] else 6


if __name__ == "__main__":
    sys.exit(main())
