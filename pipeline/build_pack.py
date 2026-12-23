"""Build the ufakzeka-2 SFT pack on a CPU machine and publish it
to the object store under ufakzeka-2/step6/sft_pack_v1/.

    cd /workspace/sft && nohup python build_pack.py > run_pack.log 2>&1 &
    python build_pack.py --stage pools --part 1/3        # optional split: sources of part 1 of 3 only
    python build_pack.py --selftest                      # toy rows, no network
    python build_pack.py --bundle sft_step6.tgz          # the files to upload, in one archive

Files beside this script on the session: sources.py, inspect_pack.py, the `ufakzeka2` package files listed in
`BUNDLE`, store.env and hub.env (HF_TOKEN). Pip: boto3 and fasttext==0.9.3 (numpy, pyarrow, tokenizers, jinja2 and
huggingface_hub come with the cloud machine image).

Stages, each resumable from the object store (`work/done/<stage>.json` lists the files a stage left; a restarted session downloads
them instead of redoing the stage):
1. evalidx: every evaluation set of `sources.EVAL_SETS` read through the hub's parquet conversion (sha recorded), the
   unseen maths check from the object store and the 150 tool-call items of pipeline/bench.py, turned into word 13-gram
   hashes (items of 8 to 12 words hashed whole, items of 3 to 7 words matched as a whole user turn) and the GSM8K-style
   near-duplicate and number-sequence index for the maths family (`gold_maths.Gsm8kIndex`).
2. pools: per source, download at the pinned revision (licence tag read again first), convert, filter (control and
   foreign markup, another model's name for itself, Python blocks that do not parse, maths self-corrections,
   address form and cold self-description on the generated sets named in sources.py, GlotLID), drop 13-gram and exact
   evaluation hits, and keep the duplicate keys and MinHash signature of every kept record.
3. dedup: exact text, same user turns (rowfilters.prompt_key), and near duplicates within a family (MinHash 14x8 bands
   on word 5-grams, a candidate pair joined only when its 112-value estimate is at least 0.8; rows sharing a `group`,
   such as the twin rows of one passage, are never joined); the keeper is the source with the lower priority
   number (the generated sets first), then a seeded hash.
4. select: family token budgets (shares x 0.2B per epoch), generated sets up to `GEN_MAX_SHARE` of a family and the
   public sets water-filled over the rest; the tool family takes equal numbers of conversations with and without a
   call. Records are tokenised in their seeded order only as far as the budgets need (`template.render_segments` and
   the tokenizer, the same ids as `template.encode`; masked assistant turns of `meta.mask_assistant` take no loss);
   examples over 4,096 tokens are dropped and counted.
5. replay: whole documents of at most 4,096 tokens from the gold cooldown pack's shards (the object store ranged reads by the
   `.ends.npy` offsets), 10% of the SFT tokens, loss on every token, 13-gram pass on their decoded text.
6. pack: val (about 2,000 examples stratified by family, never in train), shuffled train shards of at most 256 MB
   of tokens, slice5.json, manifest.json, uploaded and checked by HEAD. The log ends with `SFT PACK DONE`, or
   `SFT PACK ENDED WITH GAPS` and the list of gaps.
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import hashlib
import io
import json
import math
import os
import pickle
import random
import re
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.abspath(os.path.join(HERE, "..", "..")), HERE):
    if os.path.isdir(os.path.join(_p, "ufakzeka2")) and _p not in sys.path:
        sys.path.insert(0, _p)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import sources as SR  # noqa: E402
from ufakzeka2.chat import template as T  # noqa: E402
from ufakzeka2.data.build import dedup as DD  # noqa: E402
from ufakzeka2.data.build import rowfilters as RF  # noqa: E402
from ufakzeka2.data.build.records import nfc, seeded_u64, word_runs  # noqa: E402
from ufakzeka2.posttrain import gold_maths as GM  # noqa: E402
from ufakzeka2.posttrain import gold_store as GS  # noqa: E402

VERSION = "sft_pack_v1"
OUT_PREFIX = "ufakzeka-2/step6/sft_pack_v1/"
TOKENIZER_KEY = "ufakzeka-2/step2/tokenizer/b/tokenizer.json"
GOLD_PREFIX = "ufakzeka-2/step5/gold_pack_v1/"
GLOTLID = ("cis-lmu/glotlid", "e9592e0a9bc3b6f2a946de94faaa188d1dd6f522", "model.bin")   # data build pin
TOTAL_TOKENS = 200e6           # SFT tokens per epoch (plan: about 0.6B over 3 epochs)
REPLAY_SHARE = 0.10            # replay tokens as a share of the SFT train tokens, added on top
REPLAY_SKIP = ("tr_worked_maths",)   # the gold pack slot made of our own maths rows, which the SFT maths family holds
MAX_LEN = 4096
SHARD_TOKENS = (256 << 20) // 2      # 256 MB of uint16 tokens
VAL_N = 2000
VAL_MIN_PER_FAMILY = 20
VAL_TOPUP = 1.004              # families are filled this much over budget, since val (about 0.3%) comes out of them
SLICE_SHARE = 0.05
NEAR_JACCARD = 0.8
EST_CHARS_PER_TOKEN = 4.5      # a first guess only; the calibration round replaces it per source
TOK_MARGIN = 1.15             # records tokenised beyond an allocation's estimated end, so one round usually suffices
CALIB_N = 300                  # records per unit tokenised first to measure tokens per estimate
EVAL_SHORT = range(8, 13)
EVAL_EXACT = range(3, 8)
FAMILIES = list(SR.FAMILY_SHARES)
BUNDLE = [
    "ufakzeka2/__init__.py", "ufakzeka2/chat/__init__.py", "ufakzeka2/chat/template.py",
    "ufakzeka2/chat/chat_template.jinja", "ufakzeka2/chat/schema.py", "ufakzeka2/tokenizer/__init__.py",
    "ufakzeka2/tokenizer/train.py", "ufakzeka2/data/__init__.py", "ufakzeka2/data/build/__init__.py",
    "ufakzeka2/data/build/records.py", "ufakzeka2/data/build/rowfilters.py", "ufakzeka2/data/build/dedup.py",
    "ufakzeka2/data/build/decontam.py", "ufakzeka2/data/build/stage1/__init__.py",
    "ufakzeka2/data/build/stage1/models.py", "ufakzeka2/posttrain/__init__.py", "ufakzeka2/posttrain/toolconv.py",
    "ufakzeka2/posttrain/gold_maths.py", "ufakzeka2/posttrain/gold_store.py",
]
G: dict = {}       # per-process state set before the worker pool forks: clf, idx, tok, extra


def log(*a):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(str(x) for x in a), flush=True)


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def envfile(path: str) -> dict:
    out = {}
    if os.path.exists(path):
        for ln in open(path, encoding="utf-8"):
            k, _, v = ln.partition("=")
            if v:
                out[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    return out


# ---------------------------------------------------------------- the object store (reads under ufakzeka-2/, writes under step6)
class Store6(GS.Store):
    """gold_store.Store with its write root moved to step 6; `dry` skips writes (reads still go to the object store)."""

    def __init__(self, env_path: str, write_prefix: str = OUT_PREFIX, dry: bool = False):
        if not write_prefix.startswith("ufakzeka-2/step6/") or ".." in write_prefix or not write_prefix.endswith("/"):
            raise ValueError(f"write prefix must lie under ufakzeka-2/step6/: {write_prefix!r}")
        self.env_path, self.prefix, self.log = env_path, write_prefix, log
        self._s3, self.bucket, self.dry = None, None, dry

    def put(self, local, rel, sha=None):
        if self.dry:
            return {"key": self.prefix + rel, "size": os.path.getsize(local), "sha256": sha or GS.sha_file(local), "dry": True}
        return super().put(local, rel, sha)

    def put_json(self, obj, rel):
        if self.dry:
            return {"key": self.prefix + rel, "dry": True}
        return super().put_json(obj, rel)


class LocalStore:
    """The Store interface over a local directory (self-test): keys are paths under `root`."""

    def __init__(self, root: str, write_prefix: str = OUT_PREFIX):
        self.root, self.prefix = root, write_prefix

    def _p(self, key):
        return os.path.join(self.root, key)

    def ls(self, prefix):
        out = []
        for p in glob.glob(self._p(prefix) + "**", recursive=True):
            if os.path.isfile(p):
                out.append((os.path.relpath(p, self.root), os.path.getsize(p)))
        return sorted(out)

    def head(self, key):
        p = self._p(key)
        return {"size": os.path.getsize(p), "sha256": GS.sha_file(p), "etag": ""} if os.path.exists(p) else None

    def get(self, key, local):
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        shutil.copyfile(self._p(key), local)
        return os.path.getsize(local)

    def get_range(self, key, a, b):
        with open(self._p(key), "rb") as f:
            f.seek(a)
            return f.read(b - a + 1)

    def get_json(self, key):
        p = self._p(key)
        return json.load(open(p)) if os.path.exists(p) else None

    def put(self, local, rel, sha=None):
        dst = self._p(self.prefix + rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(local, dst)
        return {"key": self.prefix + rel, "size": os.path.getsize(dst), "sha256": GS.sha_file(dst)}

    def put_json(self, obj, rel):
        dst = self._p(self.prefix + rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        json.dump(obj, open(dst, "w"), ensure_ascii=False, indent=1)
        return {"key": self.prefix + rel}


class Work:
    """Stage markers: `done/<name>.json` holds the files a stage left (relative to the work dir) and its info; with
    a store, the files go to the object store under work/ first and the marker last, so a marker on the object store means a finished stage."""

    def __init__(self, root: str, store=None, upload: bool = True, fallback: str | None = None, reuse=()):
        self.root, self.store, self.upload = root, store, upload
        self.fallback, self.reuse = fallback, tuple(reuse)    # pack v2: stages read, never written, from v1's prefix
        os.makedirs(os.path.join(root, "done"), exist_ok=True)

    def _reusable(self, name: str) -> bool:
        return bool(self.fallback) and any(name == r or (r.endswith("*") and name.startswith(r[:-1])) for r in self.reuse)

    def list_done(self, start: str) -> list[str]:
        """Names of the finished stages starting with `start`, in this prefix and (when reusable) in the fallback."""
        out = set()
        if self.store is None:
            return []
        prefixes = ([self.store.prefix] if self.upload else []) + ([self.fallback] if self._reusable(start + "x") else [])
        for pre in prefixes:
            for key, _ in self.store.ls(pre + "work/done/" + start):
                out.add(os.path.basename(key)[:-len(".json")])
        return sorted(out)

    def path(self, rel):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def done(self, name: str) -> dict | None:
        lp = os.path.join(self.root, "done", name + ".json")
        if os.path.exists(lp):
            return json.load(open(lp))
        if self.store is None:
            return None
        prefixes = ([self.store.prefix] if self.upload else []) + ([self.fallback] if self._reusable(name) else [])
        for pre in prefixes:
            m = self.store.get_json(pre + f"work/done/{name}.json")
            if m is None:
                continue
            for rel in m["files"]:
                if not os.path.exists(os.path.join(self.root, rel)):
                    self.store.get(pre + "work/" + rel, self.path(rel))
            json.dump(m, open(lp, "w"))
            log("restored stage", name, "from", pre, len(m["files"]), "files")
            return m
        return None

    def finish(self, name: str, files: list[str], info: dict) -> dict:
        m = {"files": files, "info": info, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if self.store is not None and self.upload:
            for rel in files:
                self.store.put(os.path.join(self.root, rel), "work/" + rel)
            self.store.put_json(m, f"work/done/{name}.json")
        json.dump(m, open(os.path.join(self.root, "done", name + ".json"), "w"))
        return m


# ---------------------------------------------------------------- hub access
class _DropAuthOnHostChange(urllib.request.HTTPRedirectHandler):
    """A redirect to another host (the hub's file store) never carries our token."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_DropAuthOnHostChange)


class Hub:
    def __init__(self, cache: str, token: str | None):
        self.cache, self.token = cache, token

    def _req(self, url, headers=None, method="GET"):
        h = {"User-Agent": "ufakai-sft-pack/1"}
        if self.token and urllib.parse.urlsplit(url).netloc == "huggingface.co":
            h["Authorization"] = f"Bearer {self.token}"
        h.update(headers or {})
        return urllib.request.Request(url, headers=h, method=method)

    def _open(self, url, headers=None, method="GET", timeout=300):
        last = None
        for i in range(8):
            try:
                return _OPENER.open(self._req(url, headers, method), timeout=timeout)
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404):
                    raise
                last = e
            except Exception as e:  # noqa: BLE001
                last = e
            time.sleep(min(120, 5 * (i + 1)))
        raise last

    def api(self, path):
        return json.load(self._open("https://huggingface.co/api/" + path, timeout=120))

    def info(self, repo, rev):
        return self.api(f"datasets/{repo}/revision/{rev}")

    def licence_tags(self, info) -> set[str]:
        tags = {t.split(":", 1)[1].lower() for t in info.get("tags", []) if t.startswith("license:")}
        card = (info.get("cardData") or {}).get("license")
        tags |= {str(x).lower() for x in (card if isinstance(card, list) else [card]) if x}
        return tags

    def download(self, repo, rev, filename) -> str:
        dst = os.path.join(self.cache, repo.replace("/", "__"), rev[:12], filename)
        if os.path.exists(dst):
            return dst
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=rev, token=self.token,
                                local_dir=os.path.join(self.cache, "_hf", repo.replace("/", "__"), rev[:12]))
            os.replace(p, dst)
            return dst
        except ImportError:
            pass
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(filename)}"
        tmp = dst + ".part"
        with self._open(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 24)
        os.replace(tmp, dst)
        return dst

    def size(self, repo, rev, filename) -> int:
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(filename)}"
        r = self._open(url, method="HEAD")
        return int(r.headers.get("x-linked-size") or r.headers.get("content-length"))

    def range(self, repo, rev, filename, a, b) -> bytes:
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(filename)}"
        return self._open(url, headers={"Range": f"bytes={a}-{b}"}).read()

    def eval_parquets(self, repo, config, split) -> list[str]:
        q = urllib.parse.urlencode({"dataset": repo})
        r = json.load(self._open(f"https://datasets-server.huggingface.co/parquet?{q}", timeout=120))
        out = []
        for f in r.get("parquet_files", []):
            if f["config"] == config and f["split"] == split:
                dst = os.path.join(self.cache, "_eval", repo.replace("/", "__"), config, split, f["filename"])
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with self._open(f["url"]) as resp, open(dst + ".part", "wb") as fo:
                        shutil.copyfileobj(resp, fo, 1 << 24)
                    os.replace(dst + ".part", dst)
                out.append(dst)
        return out


# ---------------------------------------------------------------- readers
def iter_rows(reader: str, path: str, columns=None):
    """(row index, row dict) of one local file."""
    if reader == "parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        cols = [c for c in columns if c in pf.schema_arrow.names] if columns else None
        i = 0
        for b in pf.iter_batches(batch_size=1000, columns=cols):
            for r in b.to_pylist():
                yield i, r
                i += 1
    elif reader in ("jsonl", "jsonl_gz", "jsonl_part"):
        op = gzip.open if reader == "jsonl_gz" else open
        with op(path, "rt", encoding="utf-8", errors="replace") as f:
            first = reader == "jsonl_part"
            for i, ln in enumerate(f):
                if first:          # a byte range starts inside a line
                    first = False
                    continue
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    yield i, json.loads(ln)
                except json.JSONDecodeError:
                    continue       # the last line of a byte range is cut
    elif reader == "json":
        with open(path, encoding="utf-8") as f:
            head = f.read(1)
            while head and head.isspace():
                head = f.read(1)
            f.seek(0)
            if head == "[":
                for i, r in enumerate(json.load(f)):
                    yield i, r
            else:
                for i, ln in enumerate(f):
                    if ln.strip():
                        yield i, json.loads(ln)
    elif reader == "csv":
        import csv
        csv.field_size_limit(1 << 30)
        with open(path, encoding="utf-8", newline="") as f:
            for i, r in enumerate(csv.DictReader(f)):
                yield i, r
    else:
        raise ValueError(f"unknown reader {reader}")


# ---------------------------------------------------------------- encoding with the template
_SPLIT = re.compile("(" + "|".join(re.escape(x) for x in sorted(T._SPECIAL_SET | set(T.TEMPLATE_ADDED), key=len, reverse=True)) + ")")


def encode_record(tok, r: dict) -> tuple[list[int], list[int]]:
    """Token ids and loss mask of a record, exactly as `template.encode` gives them, with the assistant messages
    listed in `meta.mask_assistant` (0-based ordinals) taking no loss."""
    masked = set(r["meta"].get("mask_assistant") or ())
    ids, mask = [], []
    old = tok.encode_special_tokens
    tok.encode_special_tokens = True
    try:
        k = -1
        for seg, loss in T.render_segments(r["messages"], r["tools"]):
            if loss:
                k += 1
                loss = k not in masked
            for part in _SPLIT.split(seg):
                if not part:
                    continue
                if part in T._SPECIAL_SET or part in T.TEMPLATE_ADDED:
                    tid = tok.token_to_id(part)
                    if tid is None:
                        raise T.TemplateError(f"tokenizer lacks {part}")
                    new = [tid]
                else:
                    new = tok.encode(part, add_special_tokens=False).ids
                ids += new
                mask += [int(loss)] * len(new)
    finally:
        tok.encode_special_tokens = old
    return ids, mask


def est_tokens(r: dict) -> int:
    n = len(r["messages"][0]["content"]) if r["messages"][0]["role"] == "system" else len(T.SETTLED_DEFAULT_SYSTEM)
    for m in r["messages"]:
        n += len(m.get("content") or "") + 8
        for c in m.get("tool_calls") or []:
            n += len(json.dumps(c, ensure_ascii=False))
    if r["tools"]:
        n += len(json.dumps(r["tools"], ensure_ascii=False))
    return max(1, int(n / EST_CHARS_PER_TOKEN))


# ---------------------------------------------------------------- evaluation index
def build_eval_index(sets: list[tuple[str, list[str]]], numeric: list[tuple[str, str, str, str]]) -> dict:
    """Hash arrays over the evaluation items: 13-gram windows of items with 13+ words, whole items of 8 to 12 words
    (matched as any window of that length in a training text) and whole items of 3 to 7 words (matched against a
    whole user turn), each with the index of its set for the drop counts."""
    names = [k for k, _ in sets]
    h13, s13, short, exact, sizes = [], [], collections.defaultdict(list), [], {}
    for si, (key, items) in enumerate(sets):
        sizes[key] = len(items)
        for it in items:
            if not it:
                continue
            w = word_runs(nfc(str(it)))
            if len(w) >= 13:
                v = DD.shingle_hashes(w, 13)
                h13.append(v)
                s13.append(np.full(len(v), si, np.int32))
            elif len(w) in EVAL_SHORT:
                short[len(w)].append((int(DD.shingle_hashes(w, len(w))[0]), si))
            elif len(w) in EVAL_EXACT:
                exact.append((h64(" ".join(w)), si))

    def sort(h, s):
        h, s = np.asarray(h, np.uint64), np.asarray(s, np.int32)
        o = np.argsort(h, kind="stable")
        return h[o], s[o]
    idx = {"names": names, "sizes": sizes}
    idx["h13"], idx["s13"] = sort(np.concatenate(h13) if h13 else [], np.concatenate(s13) if s13 else [])
    idx["short"] = {L: sort([a for a, _ in v], [b for _, b in v]) for L, v in short.items()}
    idx["exact"] = sort([a for a, _ in exact], [b for _, b in exact])
    idx["gsm"] = GM.Gsm8kIndex(numeric) if numeric else None
    return idx


def _lookup(arr, sid, h):
    if not len(arr) or not len(h):
        return None
    pos = np.searchsorted(arr, h)
    ok = pos < len(arr)
    hit = np.flatnonzero(arr[pos[ok]] == h[ok])
    return int(sid[pos[ok][hit[0]]]) if len(hit) else None


def decon_reason(r: dict, idx: dict) -> str | None:
    """The evaluation set a record overlaps, or None."""
    w = word_runs(nfc(SR.text_of(r)))
    if len(w) >= 13:
        s = _lookup(idx["h13"], idx["s13"], DD.shingle_hashes(w, 13))
        if s is not None:
            return "13gram:" + idx["names"][s]
    for L, (arr, sid) in idx["short"].items():
        if len(w) >= L:
            s = _lookup(arr, sid, DD.shingle_hashes(w, L))
            if s is not None:
                return "13gram:" + idx["names"][s]
    for m in r["messages"]:
        if m["role"] == "user":
            uw = word_runs(nfc(m["content"]))
            if len(uw) in EVAL_EXACT:
                s = _lookup(idx["exact"][0], idx["exact"][1], np.array([h64(" ".join(uw))], np.uint64))
                if s is not None:
                    return "exact_turn:" + idx["names"][s]
    if r["family"] == "maths" and idx.get("gsm") is not None:
        q = r["meta"].get("question") or next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
        why = gsm_check(idx["gsm"], q)
        if why:
            return why
    return None


def gsm_check(gi, question: str) -> str | None:
    """gold_maths.Gsm8kIndex's near-duplicate (number-masked 5-gram Jaccard at least 0.5) and number-sequence
    (four or more numbers in order) passes on a maths problem; its 13-gram pass is the index's own here."""
    s = GM.shingle_set(question)
    if s:
        hits: dict[int, int] = {}
        for x in s:
            for j in gi.inv.get(x, ()):
                hits[j] = hits.get(j, 0) + 1
        if any(c / (len(s) + gi.sizes[j] - c) >= gi.test_jaccard for j, c in hits.items()):
            return "gsm8k_near_duplicate"
    from ufakzeka2.data.build import decontam as D
    ns = D.number_sequence(question)
    for L, seqs in gi.numseq.items():
        for i in range(len(ns) - L + 1):
            if tuple(ns[i:i + L]) in seqs:
                return "gsm8k_number_sequence"
    return None


def stage_evalidx(env) -> dict:
    m = env.work.done("evalidx")
    if m is None:
        sets, numeric, manifest = [], [], []
        for spec in SR.EVAL_SETS:
            info = env.hub.info(spec.repo, "main")
            for split in spec.splits:
                items = []
                for p in env.hub.eval_parquets(spec.repo, spec.config, split):
                    for _, row in iter_rows("parquet", p):
                        items += [x for x in spec.items(row) if x]
                        if spec.numeric:
                            q = row.get("question translated") or row.get("question") or next(
                                (mm.get("content") for mm in row.get("messages") or [] if mm.get("role") == "user"), None)
                            a = row.get("answer translated") or row.get("answer") or ""
                            if q:
                                numeric.append((spec.repo, spec.lang, q, a))
                if not items:
                    raise RuntimeError(f"evaluation set {spec.repo} {spec.config} {split} read no items")
                key = f"{spec.repo}|{spec.config}|{split}"
                sets.append((key, items))
                manifest.append({"set": key, "sha": info.get("sha"), "items": len(items), "via": "refs/convert/parquet"})
        loc = env.work.path("raw/unseen/problems.jsonl")
        env.store.get(SR.UNSEEN_KEY, loc)
        un = [json.loads(ln) for ln in open(loc, encoding="utf-8") if ln.strip()]
        sets.append(("maths_unseen_v1", [x for u in un for x in (u["soru"], "\n".join(u.get("cozum") or []))]))
        numeric += [("maths_unseen_v1", "tr", u["soru"], str(u.get("cevap"))) for u in un]
        manifest.append({"set": "maths_unseen_v1", "key": SR.UNSEEN_KEY, "items": len(un)})
        fc = SR.by_key()["function_calling_20k"]
        rows = [r for _, r in iter_rows("parquet", env.hub.download(fc.repo, fc.revision, "data/train-00000-of-00001.parquet"))]
        picked = SR.fc20k_eval_rows(rows)
        sets.append(("bench_step1_tools", [r["query"] for r in picked]))
        manifest.append({"set": "bench_step1_tools", "repo": fc.repo, "sha": fc.revision, "items": len(picked)})
        idx = build_eval_index(sets, numeric)
        idx["fc20k_eval"] = sorted(SR.fc20k_key(r) for r in picked)
        pickle.dump(idx, open(env.work.path("evalidx/index.pkl"), "wb"))
        json.dump(manifest, open(env.work.path("evalidx/manifest.json"), "w"), indent=1)
        m = env.work.finish("evalidx", ["evalidx/index.pkl", "evalidx/manifest.json"],
                            {"sets": len(sets), "h13": int(len(idx["h13"])), "numeric": len(numeric)})
        log("eval index", m["info"])
    return pickle.load(open(os.path.join(env.work.root, "evalidx/index.pkl"), "rb"))


# ---------------------------------------------------------------- pools
class SourceFailed(RuntimeError):
    pass


def fetch_source(env, src: SR.Source) -> tuple[list[dict], dict]:
    """Local files of a source (downloaded at the pinned revision) and what was read: (items, read record)."""
    read = {"repo": src.repo, "licence_recorded": src.licence, "revision": src.revision, "files": []}
    if src.gen:
        prefix = SR.GEN_PREFIX + src.repo + "/data/"
        keys = sorted(k for k, _ in env.store.ls(prefix) if re.search(r"shard-\d+\.jsonl\.gz$", k))
        if not keys:
            raise SourceFailed("no shards on the object store")
        locs = [(k, env.work.path("raw/gen/" + k[len(SR.GEN_PREFIX):])) for k in keys]
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda kl: os.path.exists(kl[1]) or env.store.get(kl[0], kl[1]), locs))
        read["files"] = [{"file": k, "size": os.path.getsize(loc)} for k, loc in locs]
        items = [{"source": src.key, "files": locs[i:i + 40], "reader": "jsonl_gz"} for i in range(0, len(locs), 40)]
        return items, read
    info = env.hub.info(src.repo, src.revision)
    if info.get("sha") != src.revision:
        raise SourceFailed(f"revision {src.revision} not served (got {info.get('sha')})")
    tags = env.hub.licence_tags(info)
    want = {t.strip().split(" ")[0] for t in src.licence.split(",")}
    read["licence_read"] = sorted(tags)
    if tags != want:
        raise SourceFailed(f"licence tags changed: recorded {sorted(want)}, read {sorted(tags)}")
    if not tags or any(t not in SR.ALLOWED_LICENCES and t != "cc-by-sa-4.0" for t in tags):
        raise SourceFailed(f"licence outside the rule: {sorted(tags)}")
    if "cc-by-sa-4.0" in tags and src.key != "nemotron_sft_math_v4":
        raise SourceFailed("share-alike licence")
    files = sorted({s["rfilename"] for s in info.get("siblings", [])})
    import fnmatch
    matched = [f for f in files if any(fnmatch.fnmatch(f, pat) for pat in src.files)]
    if not matched:
        raise SourceFailed(f"no file matches {src.files}")
    picked = matched
    if src.sample_files and len(matched) > src.sample_files:
        per = max(1, -(-src.sample_files // len(src.files)))
        picked = []
        for pat in src.files:
            group = [f for f in matched if fnmatch.fnmatch(f, pat)]
            picked += sorted(group, key=lambda f: seeded_u64(SR.SEED, "files", src.key, f))[:per]
    # the pool cap counts the rows of the files read, not of the whole set
    frac = (src.max_rows / (src.n_rows * len(picked) / len(matched))) if (src.max_rows and src.n_rows) else 1.0
    read["pool_keep_fraction"] = min(1.0, frac)
    items = []
    if src.reader == "jsonl_ranges":
        f = picked[0]
        size = env.hub.size(src.repo, src.revision, f)
        n, each = 8, 48 << 20
        for k in range(n):
            a = int(size * k / n)
            loc = env.work.path(f"raw/hub/{src.key}/range-{k}.jsonl")
            if not os.path.exists(loc):
                data = env.hub.range(src.repo, src.revision, f, a, min(size - 1, a + each - 1))
                open(loc + ".part", "wb").write(data)
                os.replace(loc + ".part", loc)
            read["files"].append({"file": f"{f}@{a}+{each}", "size": os.path.getsize(loc), "sha256": GS.sha_file(loc)})
            items.append({"source": src.key, "files": [(f"{f}@{a}", loc)], "reader": "jsonl_part",
                          "keep": min(1.0, src.max_rows / (src.n_rows * n * each / size)) if src.max_rows else 1.0})
        return items, read
    for f in picked:
        loc = env.hub.download(src.repo, src.revision, f)
        read["files"].append({"file": f, "size": os.path.getsize(loc), "sha256": GS.sha_file(loc)})
        items.append({"source": src.key, "files": [(f, loc)], "reader": src.reader, "keep": min(1.0, frac)})
    return items, read


def process_item(item: dict) -> dict:
    """Worker: one item, its failure reported instead of raised (the source is then marked failed, the run goes on)."""
    try:
        return _process_item(item)
    except Exception as e:  # noqa: BLE001
        return {"source": item["source"], "part": item["part"], "rows": 0, "kept": 0, "drops": {},
                "error": f"{type(e).__name__}: {str(e)[:300]}"}


def _process_item(item: dict) -> dict:
    """One item of a source (a file, a byte range, or 40 generated shards) to a pool part."""
    src = G["sources"][item["source"]]
    part = item["part"]
    base = os.path.join(G["work"], "pool", src.key, f"part-{part:04d}")
    if os.path.exists(base + ".done.json"):
        return json.load(open(base + ".done.json"))
    os.makedirs(os.path.dirname(base), exist_ok=True)
    cols = {k: [] for k in ("exact", "prompt", "group", "order", "est", "fam", "kind", "bands", "sig")}
    counts = collections.Counter()
    rows = 0
    seen_ids = set()
    with gzip.open(base + ".jsonl.gz.part", "wt", encoding="utf-8") as out:
        for fname, loc in item["files"]:
            for i, row in iter_rows(item["reader"], loc, src.columns):
                rows += 1
                rk = f"{fname}#{i}"
                gk = str(row.get(src.pool_group)) if src.pool_group else (str(row.get("id")) if src.gen else rk)
                if not SR.pool_keep(src, gk, item.get("keep")):
                    counts["pool_cap"] += 1
                    continue
                recs, why = SR.process_row(src, row, SR.Ctx(src.key, fname, rk, G["extra"]), G.get("clf"))
                counts.update(why)
                for r in recs:
                    why = decon_reason(r, G["idx"])
                    if why:
                        counts["decontam:" + why] += 1
                        continue
                    if r["id"] in seen_ids:
                        r["id"] = f"{r['id']}#{rk}"
                    seen_ids.add(r["id"])
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                    _keys(r, cols)
                    counts["kept"] += 1
    dt = {"exact": np.uint64, "prompt": np.uint64, "group": np.uint64, "order": np.uint64, "est": np.int32,
          "fam": np.int8, "kind": np.int8}
    arrs = {k: np.asarray(cols[k], dtype=v) for k, v in dt.items()}
    arrs["bands"] = np.asarray(cols["bands"], np.uint64).reshape(-1, DD.BANDS)
    arrs["sig"] = np.asarray(cols["sig"], np.uint32).reshape(-1, DD.NUM_PERM)
    np.savez(base + ".npz", **arrs)
    os.replace(base + ".jsonl.gz.part", base + ".jsonl.gz")
    res = {"source": src.key, "part": part, "rows": rows, "kept": counts.pop("kept", 0), "drops": dict(counts)}
    json.dump(res, open(base + ".done.json", "w"))
    return res


def _keys(r: dict, cols: dict) -> None:
    conv = SR.text_of(r) + json.dumps(r["tools"] or [], ensure_ascii=False, sort_keys=True)
    cols["exact"].append(h64(" ".join(SR.fold_tr(conv).split())))
    users = "\n".join(m["content"] for m in r["messages"] if m["role"] == "user")
    sysm = r["messages"][0]["content"] if r["messages"][0]["role"] == "system" else ""
    if r["meta"].get("aug") and r["tools"]:       # a no-call twin keeps its user turns; its tools differ
        users += "\n" + ",".join(sorted(t["function"]["name"] for t in r["tools"]))
    cols["prompt"].append(int(RF.prompt_key(sysm + "\n" + users)[:16], 16) if users.strip() else 0)
    cols["group"].append(h64(str(r["meta"].get("group") or r["id"])))
    cols["order"].append(seeded_u64(SR.SEED, "order", r["id"]))
    cols["est"].append(est_tokens(r))
    cols["fam"].append(FAMILIES.index(r["family"]))
    cols["kind"].append({"call": 1, "no_call": 2}.get(r["meta"].get("tool_kind"), 0))
    near = "\n".join(m["content"] for m in r["messages"] if m["role"] in ("user", "assistant"))
    sig = DD.minhash_of_words(word_runs(nfc(near)))
    cols["bands"].append(DD.band_keys(sig))
    cols["sig"].append([int(x) & 0xFFFFFFFF for x in sig])


def finalize_source(env, src, read, parts: list[dict]) -> dict:
    parts = sorted(parts, key=lambda p: p["part"])
    drops = collections.Counter()
    for p in parts:
        drops.update(p["drops"])
    errors = [p["error"] for p in parts if p.get("error")]
    info = {"source": src.key, "read": read, "rows": sum(p["rows"] for p in parts),
            "kept": sum(p["kept"] for p in parts), "drops": dict(drops),
            "parts": [{"part": p["part"], "kept": p["kept"]} for p in parts]}
    if errors:
        info["partial"] = f"{len(errors)} of {len(parts)} items failed and were left out: {errors[0]}"
        parts = [p for p in parts if not p.get("error")]
        info["parts"] = [{"part": p["part"], "kept": p["kept"]} for p in parts]
    if src.key == "tohum_tr_talimat":
        bad = RF.tohum_count_check(info["rows"] - drops.get("teacher_not_allowed", 0), info["rows"])
        if bad:
            info["failed"] = "; ".join(bad)
    files = [f"pool/{src.key}/part-{p['part']:04d}{ext}" for p in parts for ext in (".jsonl.gz", ".npz", ".done.json")]
    return env.work.finish(f"pool_{src.key}", files, info)["info"]


def stage_pools(env, keys: list[str]) -> dict:
    results = {}
    todo = []
    for k in keys:
        m = env.work.done(f"pool_{k}")
        if m is not None:
            results[k] = m["info"]
    pending = [k for k in keys if k not in results]
    items_by, reads = collections.defaultdict(list), {}
    for k in pending:
        src = env.sources[k]
        try:
            items, read = fetch_source(env, src)
        except (SourceFailed, urllib.error.HTTPError) as e:
            log("source failed", k, str(e)[:300])
            results[k] = env.work.finish(f"pool_{k}", [], {"source": k, "failed": str(e)[:500], "kept": 0, "rows": 0})["info"]
            continue
        reads[k] = read
        for j, it in enumerate(items):
            it["part"] = j
            items_by[k].append(it)
            todo.append(it)
        log("fetched", k, len(items), "items", sum(f["size"] for f in read["files"]) // (1 << 20), "MB")
    if todo:
        got = collections.defaultdict(list)
        with get_context("fork").Pool(env.workers) as pool:
            for res in pool.imap_unordered(process_item, todo):
                k = res["source"]
                got[k].append(res)
                if len(got[k]) == len(items_by[k]):
                    results[k] = finalize_source(env, env.sources[k], reads[k], got[k])
                    log("pool", k, "rows", results[k]["rows"], "kept", results[k]["kept"],
                        "failed" if results[k].get("failed") else "", json.dumps(dict(collections.Counter(results[k]["drops"]).most_common(6))))
    return results


# ---------------------------------------------------------------- pack v2: augmentation rows built by code
V1_PREFIX = "ufakzeka-2/step6/sft_pack_v1/"
V2_PREFIX = "ufakzeka-2/step6/sft_pack_v2/"
V2_REUSE = ("pool_*", "tok_*", "evalidx", "replay")     # v1 stages pack v2 reads unchanged from V1_PREFIX
N_CROSS, N_CROSS_PUBLIC, N_UI_QA, N_UI_NEG = 6000, 2000, 2000, 2000
N_NOCALL_ACTION, N_NOCALL_TR, N_NOCALL_CHAT, N_NOCALL_CHAT_PUBLIC = 0, 1500, 800, 0   # action kind off: half its 50-row read was wrong
# clarify rows are off: the 50-row read found 44 wrong (the "value never given" test cannot see translated or
# normalised values); Turkish clarify behaviour comes from tools_v1's code-scripted "missing" scenarios instead
N_CLARIFY, N_RUNTIME, COVER_CAP = 0, 600, 800
SCAN_VERSION = 4
AUG = {   # source key: (family, must). `must`: taken whole inside the family's share; the others replace rows 1:1
    "aug_cue_hint": ("grounded", False), "aug_cross_passage": ("grounded", True), "aug_cross_public": ("grounded", True),
    "aug_user_instruction": ("grounded", True), "aug_nocall_chat": ("tools", True), "aug_nocall_action": ("tools", True),
    "aug_nocall_tr": ("tools", True), "aug_clarify": ("tools", True), "aug_runtime_ask": ("tools", True),
    "aug_json_cover": ("tools", True), "aug_json_repaired": ("tools", False), "aug_identity_default": ("identity", True)}


def aug_source(key: str) -> SR.Source:
    fam, must = AUG[key]
    return SR.Source(key, "aug", key, "built by code from rows already in the v1 pools", None, "tr", (fam,), (), "none",
                     None, 0, priority=0, must=must, notes="pack v2 augmentation (augment.py)")


def read_pool(env, key: str, info: dict):
    i = 0
    for p in info["parts"]:
        with gzip.open(os.path.join(env.work.root, f"pool/{key}/part-{p['part']:04d}.jsonl.gz"), "rt", encoding="utf-8") as f:
            for ln in f:
                yield i, json.loads(ln)
                i += 1


def _scan_source(k: str):
    """Worker: one pass over one source's pool for the v2 augmentation stage (see stage_aug); the result is cached in
    aug/scan_<k>.pkl and reused while the pool's part list and SCAN_VERSION are unchanged."""
    import augment as A
    info, src, root = G["pools"][k], G["sources"][k], G["work"]
    stamp = {"version": SCAN_VERSION, "kept": info["kept"], "parts": info["parts"]}
    path = os.path.join(root, f"aug/scan_{k}.pkl")
    if os.path.exists(path):
        try:
            d = pickle.load(open(path, "rb"))
            npy_ok = all(os.path.exists(os.path.join(root, f"aug/{x}_{k}.npy")) for x, want in
                         (("labels", "grounded" in src.families), ("cover", "tools" in src.families)) if want)
            if d.get("stamp") == stamp and npy_ok:
                d["cached"] = True
                return k, d
        except Exception:  # noqa: BLE001 - a broken cache is recomputed
            pass
    n = info["kept"]
    res = {"stamp": stamp, "exclude": set(), "out": collections.defaultdict(list), "pub_before": collections.Counter(),
           "pub_after": collections.Counter(), "tools": "tools" in src.families, "audit": collections.Counter(),
           "probs": collections.Counter(), "call_keys": set(), "cand": collections.defaultdict(list), "runtime": [],
           "tr_actions": [], "pool_tools": [], "id_dropped": 0, "id_names": collections.Counter(), "id_examples": [],
           "system_removed": 0}
    grounded = "grounded" in src.families
    lab = np.zeros(n, bool) if grounded else None
    cover = np.zeros(n, np.uint16) if res["tools"] else None
    bits = {kd: 1 << i for i, kd in enumerate(A.COVERAGE_KINDS)}
    seen_tools = {}
    i = 0
    for p_ in info["parts"]:
        with gzip.open(os.path.join(root, f"pool/{k}/part-{p_['part']:04d}.jsonl.gz"), "rt", encoding="utf-8") as f:
            for ln in f:
                idx, r = i, json.loads(ln)
                i += 1
                # identity: a claimed name or maker other than ours, in any assistant turn
                if r["meta"].get("system_removed"):
                    res["system_removed"] += 1
                claims = [c for mm in r["messages"] if mm["role"] == "assistant" for c in SR.claimed_identities(mm.get("content") or "")]
                if claims or SR.selfname_problem(r):
                    res["exclude"].add(idx)
                    res["id_dropped"] += 1
                    res["id_names"].update(nm for _, nm in claims)
                    if len(res["id_examples"]) < 3 and not src.in_session:
                        res["id_examples"].append(next((mm["content"][:240] for mm in r["messages"] if mm["role"] == "assistant"
                                                        and SR.claimed_identities(mm.get("content") or "")), ""))
                    continue
                if k == "honesty_v1" and r["family"] == "identity" and r["messages"][0]["role"] == "system":
                    res["out"]["aug_identity_default"].append(dict(r, id=r["id"] + "#default", source="aug_identity_default",
                        messages=r["messages"][1:], meta=dict(r["meta"], aug="identity_default", group=r["id"])))
                # grounded: label, and varied refusal wording where the instruction prescribes no phrase
                if grounded and r["family"] == "grounded":
                    lab[idx] = A.is_negative(r)
                    if lab[idx] and k != "grounded_qa_v1":
                        reply = r["messages"][-1]["content"]
                        instr = " ".join(m_["content"] for m_ in r["messages"] if m_["role"] in ("system", "user"))
                        new = reply if A.dictates_phrase(instr) else A.vary_refusal(reply, r["id"])
                        res["pub_before"][A.refusal_shape(reply)] += 1
                        res["pub_after"][A.refusal_shape(new)] += 1
                        if new != reply:
                            res["exclude"].add(idx)
                            res["out"]["aug_cue_hint"].append(dict(r, id=r["id"] + "#ref", source="aug_cue_hint",
                                messages=r["messages"][:-1] + [{"role": "assistant", "content": new}],
                                meta=dict(r["meta"], aug="refusal_wording", group=r["id"])))
                # tools: strict-JSON audit, repairs, coverage kinds, contradiction keys, candidates
                if res["tools"] and r["family"] == "tools":
                    d, probs, fixed = A.audit_tool_record(r)
                    res["probs"].update(p[0] for p in probs)
                    if not d and any(mm.get("tool_calls") for mm in r["messages"]):
                        d = "not_strict_json" if A.strict_json_problems(T.render(r["messages"], r["tools"])) else None
                    if d:
                        res["audit"][d] += 1
                        res["exclude"].add(idx)
                        continue
                    if fixed:
                        res["audit"]["repaired"] += 1
                        res["exclude"].add(idx)
                        fixed = dict(fixed, id=fixed["id"] + "#fix", source="aug_json_repaired",
                                     meta=dict(fixed["meta"], aug="json_repaired", group=r["id"]))
                        res["out"]["aug_json_repaired"].append(fixed)
                        r = fixed
                    if r["meta"].get("tool_kind") == "call":
                        res["call_keys"].add(A.contradiction_key(r))
                    kinds = A.coverage_kinds(r)
                    for kd in kinds:
                        cover[idx] |= bits[kd]
                        if not fixed:
                            res["cand"][kd].append(idx)
                    if "runtime_tool" in kinds and len(res["runtime"]) < 20000:
                        res["runtime"].append(r)
                    if k == "tools_v1" and r["meta"].get("tool_kind") == "call" and len(res["tr_actions"]) < 20000:
                        res["tr_actions"].append(r)
                    if G.get("no_hub"):
                        for t in r["tools"] or []:
                            seen_tools.setdefault(t["function"]["name"], t)
    res["pool_tools"] = list(seen_tools.values())
    if lab is not None:
        np.save(os.path.join(root, f"aug/labels_{k}.npy"), lab)
    if cover is not None:
        np.save(os.path.join(root, f"aug/cover_{k}.npy"), cover)
    res["out"], res["cand"] = dict(res["out"]), dict(res["cand"])
    pickle.dump(res, open(path + ".tmp", "wb"))
    os.replace(path + ".tmp", path)
    return k, res


def write_pool(env, key: str, recs: list[dict]) -> dict:
    """Augmentation records through the per-record filters and the decontamination pass, as one pool part."""
    import augment as A
    base = os.path.join(env.work.root, "pool", key, "part-0000")
    os.makedirs(os.path.dirname(base), exist_ok=True)
    cols = {k: [] for k in ("exact", "prompt", "group", "order", "est", "fam", "kind", "bands", "sig")}
    counts, labels, seen = collections.Counter(), [], set()
    with gzip.open(base + ".jsonl.gz", "wt", encoding="utf-8") as out:
        for r in recs:
            why = SR.record_problem(r, (), G.get("clf")) or decon_reason(r, G["idx"])
            if not why and r["tools"]:
                d, _, _ = A.audit_tool_record(r)
                why = d or (A.strict_json_problems(T.render(r["messages"], r["tools"])) or [None])[0]
            if not why and r["id"] in seen:
                why = "duplicate_id"
            if why:
                counts[why.split(":")[0] if why.startswith("13gram") else why] += 1
                continue
            seen.add(r["id"])
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            _keys(r, cols)
            labels.append(r["family"] == "grounded" and A.is_negative(r))
            counts["kept"] += 1
    dt = {"exact": np.uint64, "prompt": np.uint64, "group": np.uint64, "order": np.uint64, "est": np.int32,
          "fam": np.int8, "kind": np.int8}
    arrs = {k: np.asarray(cols[k], dtype=v) for k, v in dt.items()}
    arrs["bands"] = np.asarray(cols["bands"], np.uint64).reshape(-1, DD.BANDS)
    arrs["sig"] = np.asarray(cols["sig"], np.uint32).reshape(-1, DD.NUM_PERM)
    np.savez(base + ".npz", **arrs)
    np.save(os.path.join(env.work.root, f"aug/labels_{key}.npy"), np.asarray(labels, bool))
    kept = counts.pop("kept", 0)
    res = {"source": key, "part": 0, "rows": len(recs), "kept": kept, "drops": dict(counts)}
    json.dump(res, open(base + ".done.json", "w"))
    return {"source": key, "rows": len(recs), "kept": kept, "drops": dict(counts), "parts": [{"part": 0, "kept": kept}]}


def _gen_raw(env, name: str):
    """Rows of a generated set as written by the generator (the object store step5), downloaded into work/raw/gen."""
    keys = sorted(k for k, _ in env.store.ls(SR.GEN_PREFIX + name + "/data/") if k.endswith(".jsonl.gz"))
    locs = [(k, env.work.path("raw/gen/" + k[len(SR.GEN_PREFIX):])) for k in keys]
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(lambda kl: os.path.exists(kl[1]) or env.store.get(kl[0], kl[1]), locs))
    for _, loc in locs:
        for _, row in iter_rows("jsonl_gz", loc):
            yield row


def _hub_rows(env, key: str, filename: str):
    src = SR.by_key()[key]
    p = env.hub.download(src.repo, src.revision, filename)
    return [r for _, r in iter_rows("parquet" if filename.endswith(".parquet") else "jsonl", p, src.columns)]


def stage_aug(env, pools: dict) -> dict:
    """Pack v2: grounded cue balance, cross-passage negatives, user-turn instructions; tool no-call twins, clarify
    rows, runtime-value rows, the strict-JSON audit and the coverage of the value kinds the first model got wrong."""
    import augment as A
    m = None if "aug" in getattr(env, "redo", ()) else env.work.done("aug")
    if m is None:
        os.makedirs(env.work.path("aug/x")[:-2], exist_ok=True)
        rng = random.Random(seeded_u64(SR.SEED, "aug"))
        out = collections.defaultdict(list)          # aug source key -> records
        exclude = collections.defaultdict(set)
        rep_ = {"counts": {}, "drops": {}}
        # ---- grounded: cue table, hint re-render, balance, cross-passage negatives, user-turn instructions
        spec = {}
        for row in _gen_raw(env, "grounded_qa_v1"):
            spec[row["id"]] = (row.get("spec") or {}, row.get("answer_span"))
        items, labels = [], {}
        gq = pools["grounded_qa_v1"]
        for idx, r in read_pool(env, "grounded_qa_v1", gq):
            kind = r["meta"].get("kind")
            sp, ans = spec.get(r["id"].split(":", 1)[1], ({}, None))
            if kind not in ("qa", "yok") or not sp or r["messages"][0]["role"] != "system":
                continue
            lay = sp["lay_qa"] if kind == "qa" else sp["lay_yok"]
            parsed = A.parse_grounded(r["messages"][1]["content"], lay)
            if not parsed:
                continue
            pp, q, hint = parsed
            items.append({"id": r["id"], "idx": idx, "label": int(kind == "yok"), "p": pp, "q": q, "answer": ans,
                          "group": r["meta"].get("group"), "sys": r["messages"][0]["content"],
                          "reply": r["messages"][-1]["content"],
                          "cues": {"system": r["messages"][0]["content"][:40], "layout": lay, "hint": hint, "qlen": A.qlen_bucket(q)}})
        qa_items = [it for it in items if not it["label"]]
        rate = sum(it["cues"]["hint"] for it in qa_items) / max(1, len(qa_items))
        ref_before, ref_after = collections.Counter(), collections.Counter()
        dictated = collections.Counter()
        for it in items:
            if it["label"]:
                ref_before[A.refusal_shape(it["reply"])] += 1
                dictated[("dictates" if A.dictates_phrase(it["sys"]) else "free") + ": " + it["sys"][:70]] += 1
        before = A.cue_table(items)
        hinted = set(A.hint_rerender(items, rate))
        for i in hinted:
            items[i]["cues"]["hint"] = True
        drop = A.balance_by_drop(items)
        # a label-balanced share of the rows gets a grounding instruction that prescribes no phrase, so their
        # unanswerable replies can take the varied openers (system text stays a neutral cue: same share per label)
        free_sys = {i for i, it in enumerate(items) if i not in drop
                    and seeded_u64(SR.SEED, "freesys", it["id"]) < A.FREE_SYSTEM_SHARE * 2.0 ** 64}
        for i in free_sys:
            items[i]["sys_new"] = A.FREE_SYSTEMS[seeded_u64(SR.SEED, "freesys_i", items[i]["id"]) % len(A.FREE_SYSTEMS)]
            items[i]["cues"]["system"] = items[i]["sys_new"][:40]
        after = A.cue_table([it for i, it in enumerate(items) if i not in drop])
        for i in sorted((hinted | free_sys) - drop):
            it = items[i]
            sysm = it.get("sys_new", it["sys"])
            reply = A.vary_refusal(it["reply"], it["id"]) if it["label"] and not A.dictates_phrase(sysm) else it["reply"]
            kind = "cue_hint" if i in hinted else "system_free"
            if it["label"]:
                ref_after[A.refusal_shape(reply)] += 1
            out["aug_cue_hint"].append(SR.rec(it["id"].split(":", 1)[1] + ("#hint" if i in hinted else "#free"), "grounded",
                "aug_cue_hint", "tr",
                [{"role": "system", "content": sysm},
                 {"role": "user", "content": A.render_grounded(it["p"], it["q"], it["cues"]["layout"], it["cues"]["hint"])},
                 {"role": "assistant", "content": reply}], meta={"aug": kind, "group": it["group"]}))
        for i, it in enumerate(items):
            if it["label"] and i not in hinted and i not in free_sys and i not in drop:
                ref_after[A.refusal_shape(it["reply"])] += 1
        exclude["grounded_qa_v1"] |= {items[i]["idx"] for i in hinted | drop | free_sys}
        used = hinted | drop | free_sys
        systems = [it["sys"] for it in qa_items]
        replies = [it["reply"] for it in items if it["label"]]
        qa_av = [dict(it, id=it["id"]) for i, it in enumerate(items) if not it["label"] and i not in drop and it["answer"]]
        by_group = {}
        for it in items:
            by_group.setdefault(it["group"], it["p"])
        passages = [{"group": g, "p": pp} for g, pp in sorted(by_group.items())]
        pairs = A.cross_negatives(qa_av, passages, N_CROSS + N_CROSS_PUBLIC, rng)
        for j, (a, b) in enumerate(pairs):
            rid = a["id"].split(":", 1)[1] + ">" + str(seeded_u64(SR.SEED, "g", b["group"]) % 10**12)
            reply = rng.choice(replies)
            if j < N_CROSS:
                sysm = rng.choice(A.FREE_SYSTEMS) if rng.random() < A.FREE_SYSTEM_SHARE else rng.choice(systems)
                if not A.dictates_phrase(sysm):
                    reply = A.vary_refusal(reply, rid)
                msgs = [{"role": "system", "content": sysm},
                        {"role": "user", "content": A.render_grounded(b["p"], a["q"], rng.randrange(len(A.GROUNDED_LAYOUTS)), rng.random() < rate)},
                        {"role": "assistant", "content": reply}]
                out["aug_cross_passage"].append(SR.rec(rid, "grounded", "aug_cross_passage", "tr", msgs,
                                                       meta={"aug": "cross_passage", "group": b["group"]}))
            else:
                reply = A.vary_refusal(reply, rid)
                msgs = [{"role": "user", "content": A.PUBLIC_LAYOUT.format(p=b["p"], q=a["q"])}, {"role": "assistant", "content": reply}]
                out["aug_cross_public"].append(SR.rec(rid, "grounded", "aug_cross_public", "tr", msgs,
                                                      meta={"aug": "cross_public", "group": b["group"]}))
            ref_after[A.refusal_shape(reply)] += 1
        used_q = {a["id"] for a, _ in pairs}
        free = [i for i, it in enumerate(items) if i not in used and it["id"] not in used_q]
        free.sort(key=lambda i: seeded_u64(SR.SEED, "ui", items[i]["id"]))
        n_pos = n_neg = 0
        for i in free:
            it = items[i]
            if (it["label"] and n_neg >= N_UI_NEG) or (not it["label"] and n_pos >= N_UI_QA):
                continue
            n_neg, n_pos = n_neg + it["label"], n_pos + (1 - it["label"])
            # the hint at the answerable rate on both labels; the instruction in a user's own words, not a system text
            hint = it["cues"]["hint"] if not it["label"] else seeded_u64(SR.SEED, "uihint", it["id"]) < rate * 2.0 ** 64
            instr, dictated_ = A.USER_INSTRUCTIONS[seeded_u64(SR.SEED, "uiinstr", it["id"]) % len(A.USER_INSTRUCTIONS)]
            user = A.render_grounded(it["p"], it["q"], it["cues"]["layout"], hint)
            reply = it["reply"]
            if it["label"] and not dictated_:
                reply = A.vary_refusal(reply, it["id"])
            if it["label"]:
                ref_after[A.refusal_shape(it["reply"])] -= 1
                ref_after[A.refusal_shape(reply)] += 1
            out["aug_user_instruction"].append(SR.rec(it["id"].split(":", 1)[1] + "#ui", "grounded", "aug_user_instruction", "tr",
                [{"role": "user", "content": instr + "\n\n" + user}, {"role": "assistant", "content": reply}],
                meta={"aug": "user_instruction", "group": it["group"]}))
            exclude["grounded_qa_v1"].add(it["idx"])
            if n_neg >= N_UI_NEG and n_pos >= N_UI_QA:
                break
        rep_["grounded"] = {"hint_rate_answerable": round(rate, 4), "cue_table_before": before, "cue_table_after": after,
                            "hint_rerendered": len(hinted - drop), "left_out_for_balance": len(drop),
                            "free_system_rows": len(free_sys - drop),
                            "worst_cue_delta_before": A.worst_delta(before), "worst_cue_delta_after": A.worst_delta(after)}
        rep_["refusals"] = {"generated_pool_before": dict(ref_before.most_common()),
                            "generated_after": {k: v for k, v in ref_after.most_common() if v},
                            "instructions_of_unanswerable_rows": dict(dictated.most_common())}
        del items, spec, qa_av, passages
        # one pass per source in worker processes (cached in aug/scan_<source>.pkl while its pool is unchanged): labels
        # and refusal wording of grounded rows, the identity scan, and the strict-JSON audit and coverage of tool rows
        G["pools"], G["no_hub"] = pools, env.hub is None
        scan_keys = [k for k in env.order if k in pools and not pools[k].get("failed") and pools[k].get("kept")
                     and not k.startswith("aug_")]
        scans = {}
        with get_context("fork").Pool(env.workers) as wp:
            for k, res in wp.imap_unordered(_scan_source, scan_keys):
                scans[k] = res
        log("source scans", sum(1 for v in scans.values() if v.get("cached")), "of", len(scans), "reused from cache")
        pub_before, pub_after = collections.Counter(), collections.Counter()
        tool_keys, call_keys, cand, runtime, tr_actions, pool_tools = [], set(), collections.defaultdict(list), [], [], {}
        audit, probs_n = collections.defaultdict(collections.Counter), collections.Counter()
        idscan = {"rows_dropped": collections.Counter(), "names": collections.defaultdict(collections.Counter),
                  "examples": collections.defaultdict(list), "system_text_removed": collections.Counter()}
        bits = {kd: 1 << i for i, kd in enumerate(A.COVERAGE_KINDS)}
        for k in scan_keys:
            res = scans[k]
            exclude[k] |= set(res["exclude"])
            for key, recs in res["out"].items():
                out[key] += recs
            pub_before.update(res["pub_before"])
            pub_after.update(res["pub_after"])
            if res["tools"]:
                tool_keys.append(k)
                audit[k].update(res["audit"])
                probs_n.update(res["probs"])
                call_keys |= res["call_keys"]
                for kd, lst in res["cand"].items():
                    cand[kd] += [(k, i) for i in lst]
                runtime += res["runtime"]
                tr_actions += res["tr_actions"]
                for t in res["pool_tools"]:
                    pool_tools.setdefault(t["function"]["name"], t)
            if res["id_dropped"]:
                idscan["rows_dropped"][k] = res["id_dropped"]
                idscan["names"][k].update(res["id_names"])
                idscan["examples"][k] = res["id_examples"]
            if res["system_removed"]:
                idscan["system_text_removed"][k] = res["system_removed"]
        rep_["refusals"]["public_pools_before"] = dict(pub_before.most_common())
        rep_["refusals"]["public_pools_after"] = dict(pub_after.most_common())
        json.dump(rep_["refusals"], open(env.work.path("aug/refusal_report.json"), "w"), ensure_ascii=False, indent=1)
        log("refusal wording", json.dumps(rep_["refusals"], ensure_ascii=False)[:3000])
        ids_kept = [r for r in out["aug_identity_default"]]
        out["aug_identity_default"] = []
        for r in ids_kept:                     # real identity questions only, no broken sentence patterns
            why = ("identity_subtype_not_identity" if r["meta"].get("subtype") not in A.IDENTITY_SUBTYPES else
                   "identity_broken_sentence" if any(A.BROKEN_IDENTITY.search(mm["content"]) for mm in r["messages"]
                                                     if mm["role"] == "assistant") else None)
            if why:
                rep_["drops"].setdefault("identity_default", collections.Counter())[why] += 1
            else:
                out["aug_identity_default"].append(r)
        rep_["json_audit"] = {"problems_seen": dict(probs_n), "by_source": {k: dict(v) for k, v in audit.items()}}
        # coverage now: kinds among the v1 selection
        v1sel = None
        if env.work.fallback:
            loc = env.work.path("aug/v1_selection.json")
            try:
                if not os.path.exists(loc):
                    env.store.get(env.work.fallback + "work/select/selection.json", loc)
                v1sel = json.load(open(loc))["selection"]
            except Exception as e:  # noqa: BLE001
                log("v1 selection not read:", str(e)[:120])
        now = collections.Counter()
        for u, idxs in (v1sel or {}).items():
            k, fam, _ = u.split("|")
            if fam == "tools" and k in tool_keys:
                cv = np.load(env.work.path(f"aug/cover_{k}.npy"))
                for kd, b in bits.items():
                    now[kd] += int(((cv[np.asarray(idxs, np.int64)] & b) > 0).sum()) if idxs else 0
        rep_["coverage_v1_selection"] = dict(now)
        # coverage rows: rarest kind first, up to COVER_CAP each, copies of rows already there (originals left out)
        picked = {}
        for kd in sorted(cand, key=lambda x: len(cand[x])):
            lst = sorted(cand[kd], key=lambda t: seeded_u64(SR.SEED, "cover", kd, t[0], str(t[1])))
            n = 0
            for t in lst:
                if n >= COVER_CAP:
                    break
                if t in picked or t[1] in exclude[t[0]]:
                    continue
                picked[t] = kd
                n += 1
        by_src = collections.defaultdict(dict)
        for (k, idx), kd in picked.items():
            by_src[k][idx] = kd
        for k, want in by_src.items():
            for idx, r in read_pool(env, k, pools[k]):
                if idx in want:
                    out["aug_json_cover"].append(dict(r, id=r["id"] + "#cover", source="aug_json_cover",
                                                      meta=dict(r["meta"], aug=want[idx], group=r["id"])))
                    exclude[k].add(idx)
        # runtime values: ask instead of an expression when the clock tool is taken away
        for r in sorted(runtime, key=lambda x: seeded_u64(SR.SEED, "rt", x["id"])):
            if len(out["aug_runtime_ask"]) >= N_RUNTIME:
                break
            try:
                out["aug_runtime_ask"].append(A.runtime_ask_from(r, r["id"].replace(":", "_") + "#rt"))
            except SR.Drop as e:
                rep_["drops"].setdefault("runtime_ask", collections.Counter())[str(e)] += 1
        # tool pool (English utility schemas) and action requests from the public direct-call sets
        actions, eval_names = [], set()
        if env.hub is not None:
            fc_rows = _hub_rows(env, "function_calling_20k", "data/train-00000-of-00001.parquet")
            tc_rows = _hub_rows(env, "tool_calling_10k", "data/train-00000-of-00001.parquet")
            for r in SR.fc20k_eval_rows(fc_rows):
                eval_names |= {A._fn(t)["name"] for t in json.loads(r["tools"])}
            w2c = SR.by_key()["when2call"]
            for fn in ("test/when2call_test_mcq.jsonl", "test/when2call_test_llm_judge.jsonl"):
                for _, r in iter_rows("jsonl", env.hub.download(w2c.repo, w2c.revision, fn)):
                    for t in r.get("tools") or []:
                        try:
                            eval_names.add(A._fn(SR._jsonish(t))["name"])
                        except Exception:  # noqa: BLE001
                            pass
            evk = set(G["extra"].get("fc20k_eval", ()))
            for r in fc_rows:
                if SR.fc20k_key(r) in evk:
                    continue
                try:
                    tools = [SR.norm_tool(t) for t in json.loads(r["tools"])]
                    calls = json.loads(r["answers"]) or []
                except (SR.Drop, ValueError, TypeError):
                    continue
                for t in tools:
                    pool_tools.setdefault(t["function"]["name"], t)
                if calls and A.needs_outside(A._fn(calls[0])["name"]):
                    actions.append((r["query"], tools, A.needs_outside(A._fn(calls[0])["name"])))
                elif calls:
                    rep_["drops"].setdefault("nocall_action", collections.Counter())["answerable_in_text"] += 1
            for r in tc_rows:
                try:
                    tools = [SR.norm_tool(t) for t in json.loads(r["tools"])]
                    calls = json.loads(r.get("assistant_calls") or "[]") or []
                    user = next(mm["content"] for mm in json.loads(r["messages"]) if mm.get("role") == "user")
                except (SR.Drop, ValueError, TypeError, StopIteration):
                    continue
                for t in tools:
                    pool_tools.setdefault(t["function"]["name"], t)
                if calls and A.needs_outside(A._fn(calls[0])["name"]):
                    actions.append((user, tools, A.needs_outside(A._fn(calls[0])["name"])))
                elif calls:
                    rep_["drops"].setdefault("nocall_action", collections.Counter())["answerable_in_text"] += 1
        tool_list = [t for n_, t in sorted(pool_tools.items()) if n_ not in eval_names]
        rep_["tool_pool"] = {"tools": len(tool_list), "left_out_as_evaluation_tools": len(eval_names)}

        def twin(rid, key, kind, msgs, query, ref, need=None):
            tools = A.pick_unrelated_tools(tool_list, query, ref, rng.randint(1, 6), rng) if tool_list else []
            if not tools:
                rep_["drops"].setdefault(kind, collections.Counter())["no_unrelated_tools"] += 1
                return
            if msgs[-1]["role"] != "assistant":
                msgs = msgs + [{"role": "assistant", "content": A.nocall_reply2(need, query, rid)}]
            try:
                r = SR.tool_record(rid, key, "tr", msgs, tools, gen=True, meta={"aug": kind})
            except SR.Drop as e:
                rep_["drops"].setdefault(kind, collections.Counter())[str(e)] += 1
                return
            out[key].append(r)
        for j, (query, ref, need) in enumerate(sorted(actions, key=lambda x: seeded_u64(SR.SEED, "act", x[0]))):
            if len(out["aug_nocall_action"]) >= N_NOCALL_ACTION:
                break
            twin(f"a{j}", "aug_nocall_action", "nocall_action", [{"role": "user", "content": SR._trim(query)}], query, ref, need)
        for r in sorted(tr_actions, key=lambda x: seeded_u64(SR.SEED, "tra", x["id"])):
            if len(out["aug_nocall_tr"]) >= N_NOCALL_TR:
                break
            i = next(j for j, mm in enumerate(r["messages"]) if mm["role"] == "user")
            first = next((mm for mm in r["messages"] if mm.get("tool_calls")), None)
            need = A.needs_outside(first["tool_calls"][0]["name"]) if first else None
            if not need:
                rep_["drops"].setdefault("nocall_tr", collections.Counter())["answerable_in_text"] += 1
                continue
            twin(r["id"].replace(":", "_") + "#tr", "aug_nocall_tr", "nocall_tr", r["messages"][:i + 1],
                 r["messages"][i]["content"], r["tools"], need)
        for k, n_want in (("chat_v1", N_NOCALL_CHAT),):         # our own chat rows only (translated sets left out)
            if k not in pools or not pools[k].get("kept"):
                continue
            want = set(sorted(range(pools[k]["kept"]), key=lambda i: seeded_u64(SR.SEED, "chat", k, str(i)))[:n_want * 2])
            got = 0
            for idx, r in read_pool(env, k, pools[k]):
                if idx in want and got < n_want:
                    n0 = len(out["aug_nocall_chat"])
                    query = "\n".join(mm["content"] for mm in r["messages"] if mm["role"] == "user")
                    twin(r["id"].replace(":", "_") + "#chat", "aug_nocall_chat", "nocall_chat", r["messages"], query, [])
                    if len(out["aug_nocall_chat"]) > n0:
                        out["aug_nocall_chat"][-1]["meta"]["group"] = r["id"]
                        got += 1
        # clarify rows from the rows dropped because a required value was never given (off: N_CLARIFY = 0, see AUG notes)
        if env.hub is not None and N_CLARIFY > 0:
            SR.CAPTURE_NOT_STATED = []
            try:
                for key, fn in (("function_calling_20k", "data/train-00000-of-00001.parquet"),
                                ("tool_calling_10k", "data/train-00000-of-00001.parquet"),
                                ("ituperceptron_tool_calling", "data/train-00000-of-00001.parquet"),
                                ("hermes_function_calling_tr", "data/train-00000-of-00001.parquet")):
                    for i, row in enumerate(_hub_rows(env, key, fn)):
                        SR.process_row(SR.by_key()[key], row, SR.Ctx(key, fn, f"{fn}#{i}", G["extra"]), None)
                caps = SR.CAPTURE_NOT_STATED
            finally:
                SR.CAPTURE_NOT_STATED = None
            for c in sorted(caps, key=lambda x: seeded_u64(SR.SEED, "clar", x["source"], x["rid"])):
                if len(out["aug_clarify"]) >= N_CLARIFY:
                    break
                try:
                    out["aug_clarify"].append(A.clarify_from(c["conv"], c["source"] + "_" + c["rid"].replace("#", "_"),
                                                             "aug_clarify", c["lang"]))
                except SR.Drop as e:
                    rep_["drops"].setdefault("clarify", collections.Counter())[str(e)] += 1
        # no added no-call row may contradict a calling row with the same user turns and tools
        for key in ("aug_nocall_chat", "aug_nocall_action", "aug_nocall_tr", "aug_clarify", "aug_runtime_ask"):
            keep = [r for r in out[key] if A.contradiction_key(r) not in call_keys]
            rep_["drops"].setdefault(key, collections.Counter())["contradicts_a_call_row"] += len(out[key]) - len(keep)
            out[key] = keep
        rep_["identity_scan"] = {"rows_dropped": dict(idscan["rows_dropped"]),
                                 "names": {k: dict(v.most_common(40)) for k, v in idscan["names"].items()},
                                 "examples": dict(idscan["examples"]), "system_text_removed": dict(idscan["system_text_removed"]),
                                 "identity_default_by_subtype": dict(collections.Counter(
                                     r["meta"].get("subtype") for r in out["aug_identity_default"]))}
        log("identity scan", json.dumps(rep_["identity_scan"]["rows_dropped"]), json.dumps(rep_["identity_scan"]["names"], ensure_ascii=False)[:2000])
        # write the augmentation pools
        files, aug_pools = [], {}
        for key in AUG:
            env.sources[key] = aug_source(key)
            aug_pools[key] = write_pool(env, key, out.get(key, []))
            rep_["counts"][key] = {"built": len(out.get(key, [])), "kept": aug_pools[key]["kept"], "drops": aug_pools[key]["drops"]}
            files += [f"pool/{key}/part-0000{x}" for x in (".jsonl.gz", ".npz", ".done.json")] + [f"aug/labels_{key}.npy"]
        rep_["drops"] = {k: dict(v) for k, v in rep_["drops"].items()}
        for key in AUG:                       # per kind: rows built, kept, and what each rule dropped
            kind_ = key[len("aug_"):]
            log(f"aug kind {kind_:18s} built {rep_['counts'][key]['built']:>6} kept {rep_['counts'][key]['kept']:>6} "
                f"rule drops {json.dumps(rep_['drops'].get(kind_, {}), ensure_ascii=False)} "
                f"filter drops {json.dumps(rep_['counts'][key]['drops'], ensure_ascii=False)}")
        rep_["excluded"] = {k: len(v) for k, v in exclude.items()}
        json.dump({k: sorted(int(x) for x in v) for k, v in exclude.items()}, open(env.work.path("aug/exclude.json"), "w"))
        json.dump({"pools": aug_pools, "report": rep_}, open(env.work.path("aug/report.json"), "w"), ensure_ascii=False)
        files += ["aug/exclude.json", "aug/report.json", "aug/refusal_report.json"]
        files += [os.path.relpath(p_, env.work.root) for p_ in glob.glob(os.path.join(env.work.root, "aug", "labels_*.npy"))
                  if os.path.relpath(p_, env.work.root) not in files]
        files += [os.path.relpath(p_, env.work.root) for p_ in glob.glob(os.path.join(env.work.root, "aug", "cover_*.npy"))]
        if os.path.exists(env.work.path("aug/v1_selection.json")):
            files.append("aug/v1_selection.json")
        m = env.work.finish("aug", files, {"counts": rep_["counts"]})
        log("aug", json.dumps(rep_["counts"]))
    rp = json.load(open(os.path.join(env.work.root, "aug/report.json")))
    for key in AUG:
        env.sources[key] = aug_source(key)
        if key not in env.order:
            env.order.append(key)
    env.exclude = {k: v for k, v in json.load(open(os.path.join(env.work.root, "aug/exclude.json"))).items()}
    env.labels = {os.path.basename(p_)[len("labels_"):-4]: np.load(p_) for p_ in glob.glob(os.path.join(env.work.root, "aug", "labels_*.npy"))}
    env.aug_report = rp["report"]
    return rp["pools"]


def augmentation_report(env, sel, train, val) -> dict | None:
    if not getattr(env, "aug_report", None):
        return None
    import augment as A
    kinds = collections.defaultdict(lambda: {"train": 0, "val": 0, "train_tokens": 0})
    for split, exs in (("train", train), ("val", val)):
        for e in exs:
            if e.get("aug"):
                kinds[e["aug"]][split] += 1
                if split == "train":
                    kinds[e["aug"]]["train_tokens"] += int(len(e["ids"]))
    after = collections.Counter()
    bits = {kd: 1 << i for i, kd in enumerate(A.COVERAGE_KINDS)}
    for u, idxs in sel["selection"].items():
        k, fam, _ = u.split("|")
        p_ = os.path.join(env.work.root, f"aug/cover_{k}.npy")
        if fam == "tools" and idxs and os.path.exists(p_):
            cv = np.load(p_)[np.asarray(idxs, np.int64)]
            for kd, b in bits.items():
                after[kd] += int(((cv & b) > 0).sum())
    tr_ex = collections.Counter()
    for e in train:
        if e.get("aug") in A.COVERAGE_KINDS:
            tr_ex[e["aug"]] += 1
    cov_after = {kd: after[kd] + tr_ex[kd] for kd in A.COVERAGE_KINDS}
    return {"kinds": dict(kinds), "coverage_rows_v1": env.aug_report.get("coverage_v1_selection"),
            "coverage_rows_v2_selection": cov_after, "grounded_allocation": sel.get("grounded_allocation"),
            "tools_allocation": sel.get("tools_allocation"), "build": env.aug_report}


# ---------------------------------------------------------------- dedup
def load_pool_arrays(env, key: str, info: dict) -> dict:
    arrs = collections.defaultdict(list)
    for p in info["parts"]:
        z = np.load(os.path.join(env.work.root, f"pool/{key}/part-{p['part']:04d}.npz"))
        for k in z.files:
            arrs[k].append(z[k])
    out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in arrs.items()}
    out["n"] = int(sum(p["kept"] for p in info["parts"]))
    return out


class _UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, i):
        p = self.p
        r = i
        while p[r] != r:
            r = p[r]
        while p[i] != r:
            p[i], i = r, p[i]
        return r

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def stage_dedup(env, pools: dict) -> dict:
    m = env.work.done("dedup")
    if m is not None:
        return m["info"]
    keys = [k for k in env.order if k in pools and not pools[k].get("failed") and pools[k]["kept"]]
    A = {k: load_pool_arrays(env, k, pools[k]) for k in keys}
    src_i = np.concatenate([np.full(A[k]["n"], i, np.int32) for i, k in enumerate(keys)])
    loc_i = np.concatenate([np.arange(A[k]["n"]) for k in keys])
    prio = np.concatenate([np.full(A[k]["n"], env.sources[k].priority, np.int32) for k in keys])
    cat = {c: np.concatenate([A[k][c] for k in keys]) for c in ("exact", "prompt", "group", "order", "fam", "bands", "sig")}
    n = len(src_i)
    alive = np.ones(n, bool)
    why = np.zeros(n, np.int8)            # 1 exact, 2 prompt, 3 near, 4 replaced or left out by the v2 augmentation
    for i, k in enumerate(keys):
        for j in getattr(env, "exclude", {}).get(k, ()):
            pos_ = np.flatnonzero(src_i == i)[j]
            alive[pos_], why[pos_] = False, 4
    rank = np.lexsort((cat["order"], prio))   # keeper order: priority, then seeded hash
    pos = np.empty(n, np.int64)
    pos[rank] = np.arange(n)
    for code, col in ((1, "exact"), (2, "prompt")):
        idx = np.flatnonzero(alive & (cat[col] != 0))
        o = idx[np.lexsort((pos[idx], cat[col][idx]))]
        dup = np.zeros(len(o), bool)
        dup[1:] = cat[col][o][1:] == cat[col][o][:-1]
        alive[o[dup]] = False
        why[o[dup]] = code
    near_pairs = 0
    for f in range(len(FAMILIES)):
        idx = np.flatnonzero(alive & (cat["fam"] == f))
        if len(idx) < 2:
            continue
        uf = _UF(len(idx))
        sig, grp = cat["sig"][idx], cat["group"][idx]
        for b in range(DD.BANDS):
            key = cat["bands"][idx, b]
            o = np.lexsort((pos[idx], key))
            ks = key[o]
            start = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1]
            head = np.repeat(start, np.diff(np.r_[start, len(o)]))
            cand = np.flatnonzero(head != np.arange(len(o)))
            for c0 in range(0, len(cand), 200_000):
                cc = cand[c0:c0 + 200_000]
                a, h = o[cc], o[head[cc]]
                ok = ((sig[a] == sig[h]).mean(axis=1) >= NEAR_JACCARD) & (grp[a] != grp[h])
                for x, y in zip(a[ok], h[ok]):
                    uf.union(int(x), int(y))
                    near_pairs += 1
        roots = np.fromiter((uf.find(i) for i in range(len(idx))), np.int64, len(idx))
        best = {}
        for i in np.argsort(pos[idx], kind="stable"):
            best.setdefault(int(roots[i]), i)
        drop = np.array([best[int(roots[i])] != i for i in range(len(idx))], bool)
        alive[idx[drop]] = False
        why[idx[drop]] = 3
    report = {}
    files = []
    for i, k in enumerate(keys):
        sel = src_i == i
        keep = alive[sel]
        np.save(env.work.path(f"dedup/{k}.npy"), keep)
        files.append(f"dedup/{k}.npy")
        w = why[sel]
        report[k] = {"in": int(sel.sum()), "kept": int(keep.sum()), "exact": int((w == 1).sum()),
                     "same_prompt": int((w == 2).sum()), "near": int((w == 3).sum()), "replaced_or_left_out": int((w == 4).sum())}
    info = {"sources": report, "near_pairs_joined": near_pairs}
    log("dedup", json.dumps({k: v["kept"] for k, v in report.items()}))
    return env.work.finish("dedup", files, info)["info"]


# ---------------------------------------------------------------- allocation
def waterfill(budget: float, supply: dict, caps: dict | None = None) -> dict:
    """Equal shares of `budget` over the keys, each limited by its supply (and cap); what a key cannot take goes to
    the others."""
    caps = caps or {}
    lim = {k: min(v, caps.get(k, float("inf"))) for k, v in supply.items()}
    out = {k: 0.0 for k in supply}
    left, open_ = budget, [k for k in supply if lim[k] > 0]
    while left > 1e-6 and open_:
        share = left / len(open_)
        nxt = []
        for k in open_:
            take = min(share, lim[k] - out[k])
            out[k] += take
            left -= take
            if lim[k] - out[k] > 1e-6:
                nxt.append(k)
        if len(nxt) == len(open_):
            break
        open_ = nxt
    return out


def allocate_family(budget: float, units: dict, gen_max: float) -> tuple[dict, float]:
    """Budget of one family over its units {unit: {"supply", "gen", "cap"}}: the generated units take up to
    `gen_max` of it in proportion to their supply (more when the public units cannot fill the rest), the public
    units are water-filled over the rest. Units marked `must` (pack v2 augmentation rows) are taken whole first.
    Returns (allocation per unit, shortfall)."""
    must = {u: v["supply"] for u, v in units.items() if v.get("must")}
    if must:
        mt = sum(must.values())
        f = min(1.0, budget / mt) if mt else 1.0
        rest = {u: v for u, v in units.items() if not v.get("must")}
        out, _ = allocate_family(max(0.0, budget - mt * f), rest, gen_max)
        out.update({u: x * f for u, x in must.items()})
        return out, max(0.0, budget - sum(out.values()))
    gen = {u: v["supply"] for u, v in units.items() if v["gen"]}
    pub = {u: v["supply"] for u, v in units.items() if not v["gen"]}
    caps = {u: v["cap"] for u, v in units.items() if v.get("cap")}
    pub_lim = sum(min(s, caps.get(u, float("inf"))) for u, s in pub.items())
    gsum = sum(gen.values())
    g_take = min(gsum, max(gen_max * budget, budget - pub_lim))
    out = {u: (g_take * s / gsum if gsum else 0.0) for u, s in gen.items()}
    out.update(waterfill(budget - g_take, pub, caps))
    return out, max(0.0, budget - sum(out.values()))


# ---------------------------------------------------------------- tokenisation
def tok_task(task: dict) -> dict:
    """Worker: encode the pool records of one source at the given pool indices."""
    key, want = task["source"], sorted(task["indices"])
    out = os.path.join(G["work"], task["file"])
    if os.path.exists(out):
        return {"file": task["file"]}
    offs = task["offsets"]
    ws = set(want)
    ids_all, mask_all, lens, nloss, got, rid, masked, aug = [], [], [], [], [], [], [], []
    for pi, off in enumerate(offs[:-1]):
        lo, hi = off, offs[pi + 1]
        need = [i for i in want if lo <= i < hi]
        if not need:
            continue
        with gzip.open(os.path.join(G["work"], f"pool/{key}/part-{task['parts'][pi]:04d}.jsonl.gz"), "rt", encoding="utf-8") as f:
            for j, ln in enumerate(f):
                g = lo + j
                if g not in ws:
                    continue
                r = json.loads(ln)
                try:
                    ids, mask = encode_record(G["tok"], r)
                except T.TemplateError:
                    ids, mask = [], []
                got.append(g)
                rid.append(r["id"])
                masked.append(json.dumps(sorted(r["meta"].get("mask_assistant") or [])))
                aug.append(str(r["meta"].get("aug") or ""))
                lens.append(len(ids))
                nloss.append(int(sum(mask)))
                if len(ids) <= MAX_LEN:
                    ids_all.append(np.asarray(ids, np.uint16))
                    mask_all.append(np.asarray(mask, np.uint8))
                else:
                    ids_all.append(np.zeros(0, np.uint16))
                    mask_all.append(np.zeros(0, np.uint8))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out + ".tmp.npz", idx=np.asarray(got, np.int64), lens=np.asarray(lens, np.int64),
             nloss=np.asarray(nloss, np.int64), ids=np.concatenate(ids_all) if ids_all else np.zeros(0, np.uint16),
             mask=np.concatenate(mask_all) if mask_all else np.zeros(0, np.uint8),
             rid=np.asarray(rid, dtype=object), masked=np.asarray(masked, dtype=object), aug=np.asarray(aug, dtype=object))
    os.replace(out + ".tmp.npz", out)
    return {"file": task["file"]}


def stage_select(env, pools: dict, dd: dict) -> dict:
    """Allocation and tokenisation rounds until every unit's selection is tokenised; returns the selection."""
    m = env.work.done("select")
    if m is not None:
        return m["info"]
    keys = [k for k in dd["sources"]]
    U = {}                 # unit -> dict(source, fam, kind, cand (pool indices in order), est)
    for k in keys:
        A = load_pool_arrays(env, k, pools[k])
        keep = np.load(os.path.join(env.work.root, f"dedup/{k}.npy"))
        idx = np.flatnonzero(keep)
        o = idx[np.argsort(A["order"][idx], kind="stable")]
        kind = A["kind"].astype(np.int64)
        lab = getattr(env, "labels", {}).get(k)
        if lab is not None:                    # pack v2: grounded rows split into answerable and unanswerable units
            kind = np.where((A["fam"] == FAMILIES.index("grounded")) & lab.astype(bool), 3, kind)
        for f in np.unique(A["fam"][o]):
            for kd in np.unique(kind[o]):
                sel = o[(A["fam"][o] == f) & (kind[o] == kd)]
                if len(sel):
                    U[(k, FAMILIES[int(f)], int(kd))] = {"cand": sel, "est": A["est"][sel].astype(np.float64)}
    offsets = {k: np.cumsum([0] + [p["kept"] for p in pools[k]["parts"]]).tolist() for k in keys}
    parts = {k: [p["part"] for p in pools[k]["parts"]] for k in keys}
    known = {k: {} for k in keys}      # pool index -> (len, nloss, file, row)
    tokfiles = []
    for name in env.work.list_done("tok_"):
        env.work.done(name)
    for rel in sorted(glob.glob(os.path.join(env.work.root, "tok", "*", "*.npz"))):
        _load_tok(rel, known, env)
    alloc, shorts, T_u, alloc_info = {}, {}, {}, {}
    calib = []                         # the first records of every unit, so each source's tokens-per-estimate is measured
    for u, v in U.items():
        k = u[0]
        first = [int(i) for i in v["cand"][:CALIB_N] if int(i) not in known[k]]
        if first:
            calib.append({"source": k, "indices": first, "file": _tokname(k, first),
                          "offsets": offsets[k], "parts": parts[k]})
    _run_tok(env, calib, known, tokfiles, "calibration")
    for rnd in range(8):
        num, den = collections.Counter(), collections.Counter()
        for u, v in U.items():
            kn = known[u[0]]
            for i, e in zip(v["cand"].tolist(), v["est"].tolist()):
                t = kn.get(i)
                if t is not None:
                    num[u[0]] += t[0]
                    den[u[0]] += e
        ratio = {k: (num[k] / den[k] if den[k] else 1.0) for k in keys}
        T_u = {}
        for u, v in U.items():
            kn, rk = known[u[0]], ratio[u[0]]
            T_u[u] = np.array([(kn[i][0] if 0 < kn[i][0] <= MAX_LEN else 0) if i in kn else e * rk
                               for i, e in zip(v["cand"].tolist(), v["est"].tolist())], np.float64)
        alloc, shorts, alloc_info = allocate_all(env, U, T_u)
        tasks = []
        for u, v in U.items():
            k = u[0]
            take = prefix_for(u, v, T_u[u], alloc[u])
            missing = [int(i) for i in v["cand"][:take] if int(i) not in known[k]]
            if missing:
                extra = [int(i) for i in v["cand"][take:take + max(50, int((TOK_MARGIN - 1) * take))] if int(i) not in known[k]]
                missing += extra
                for c0 in range(0, len(missing), 20_000):
                    f = _tokname(k, missing[c0:c0 + 20_000])
                    tasks.append({"source": k, "indices": missing[c0:c0 + 20_000], "file": f,
                                  "offsets": offsets[k], "parts": parts[k]})
        if not tasks:
            break
        _run_tok(env, tasks, known, tokfiles, f"round {rnd}")
    # final selection by true token counts
    sel, too_long, failed = {}, collections.Counter(), collections.Counter()
    for u, v in U.items():
        k = u[0]
        take = prefix_for(u, v, T_u[u], alloc[u])
        chosen = []
        for i in v["cand"][:take]:
            i = int(i)
            if i not in known[k]:
                continue
            if known[k][i][0] > MAX_LEN:
                too_long[k] += 1
                continue
            if known[k][i][0] == 0:
                failed[k] += 1
                continue
            chosen.append(i)
        sel["|".join(map(str, u))] = chosen
    tokfiles = sorted({os.path.relpath(p, env.work.root) for p in glob.glob(os.path.join(env.work.root, "tok", "*", "*.npz"))})
    info = {"selection": sel, "alloc": {"|".join(map(str, u)): float(a) for u, a in alloc.items()},
            "short": shorts, "tools_allocation": alloc_info.get("tools"), "grounded_allocation": alloc_info.get("grounded"), "too_long": dict(too_long), "encode_failed": dict(failed), "tokfiles": tokfiles}
    json.dump(info, open(env.work.path("select/selection.json"), "w"))
    return env.work.finish("select", ["select/selection.json"] + tokfiles, info)["info"]


def _tokname(k: str, indices) -> str:
    """A token file named by its source and the pool indices it holds, so no two runs give one name to other rows."""
    h = hashlib.sha256(",".join(map(str, sorted(indices))).encode()).hexdigest()[:20]
    return f"tok/{k}/t-{h}.npz"


def _run_tok(env, tasks, known, tokfiles, what):
    if not tasks:
        return
    log(f"tokenise {what}: {len(tasks)} tasks, {sum(len(t['indices']) for t in tasks)} records")
    with get_context("fork").Pool(env.workers) as pool:
        for res in pool.imap_unordered(tok_task, tasks):
            env.work.finish("tok_" + res["file"].replace("/", "_").removesuffix(".npz"), [res["file"]], {})
            _load_tok(os.path.join(env.work.root, res["file"]), known, env)
            tokfiles.append(res["file"])


def _load_tok(path, known, env):
    z = np.load(path, allow_pickle=True)
    k = os.path.basename(os.path.dirname(path))
    rel = os.path.relpath(path, env.work.root)
    for j, (i, ln, nl) in enumerate(zip(z["idx"].tolist(), z["lens"].tolist(), z["nloss"].tolist())):
        known.setdefault(k, {})[i] = (ln, nl, rel, j)


def prefix_for(u, v, tokens, budget) -> int:
    """How many candidates of a unit (in order) its token allocation takes."""
    if budget <= 0:
        return 0
    c = np.cumsum(tokens)
    return int(np.searchsorted(c, budget, side="left") + 1) if len(c) and c[-1] > budget else len(tokens)


MIN_NOCALL_SHARE = 0.25       # no-call conversations are at least this share of the tool family's conversations
NOCALL_MAX_TOKENS = 0.35        # no-call rows take at most this share of the tool family's tokens while calling rows remain


def _count(tokens, budget) -> int:
    """Usable conversations (positive tokens) inside a unit's token allocation."""
    return int((tokens[:prefix_for(None, None, tokens, budget)] > 0).sum())


def allocate_tools(budget: float, units: dict, T_u: dict, gen_max: float) -> tuple[dict, float, dict]:
    """The tool family: every usable conversation where no call is right first (all sources), then conversations
    with a call up to the family's tokens (generated sets up to `gen_max` of the family overall, more when the
    public calling rows run out), with no-call conversations kept at least `MIN_NOCALL_SHARE` of the count by
    taking fewer calling ones if needed. No-call rows stop at `NOCALL_MAX_TOKENS` of the family's tokens (water-filled
    over their sources) unless the calling rows cannot fill the rest. A conversation is `call` when any assistant turn
    calls a tool."""
    calls = {u: v for u, v in units.items() if u[2] == 1}
    nocalls = {u: v for u, v in units.items() if u[2] != 1}
    nc_supply = sum(v["supply"] for v in nocalls.values())
    call_supply = sum(v["supply"] for v in calls.values())
    nc_room = max(NOCALL_MAX_TOKENS * budget, budget - call_supply)   # more when the calling rows cannot fill the rest
    if nc_supply <= nc_room:
        a_nc = {u: v["supply"] for u, v in nocalls.items()}
    else:
        a_nc, _ = allocate_family(nc_room, nocalls, gen_max)
    rest = max(0.0, budget - sum(a_nc.values()))
    gen_nc = sum(a for u, a in a_nc.items() if units[u]["gen"])
    gen_share = min(1.0, max(0.0, gen_max * budget - gen_nc) / rest) if rest > 0 else 0.0
    a_c, _ = allocate_family(rest, calls, gen_share)
    n_nc = sum(_count(T_u[u], a) for u, a in a_nc.items())
    max_c = int(n_nc * (1 - MIN_NOCALL_SHARE) / MIN_NOCALL_SHARE)
    for _ in range(30):                     # shrink the calling allocations until the no-call share holds
        n_c = sum(_count(T_u[u], a) for u, a in a_c.items())
        if n_c <= max_c:
            break
        f = max(0.5, max_c / n_c)
        a_c = {u: a * f for u, a in a_c.items()}
    n_c = sum(_count(T_u[u], a) for u, a in a_c.items())
    alloc = {**a_nc, **a_c}
    got = sum(float(T_u[u][:prefix_for(None, None, T_u[u], a)].sum()) for u, a in alloc.items())
    gen_tok = sum(float(T_u[u][:prefix_for(None, None, T_u[u], a)].sum()) for u, a in alloc.items() if units[u]["gen"])
    info = {"no_call": n_nc, "call": n_c, "no_call_share": round(n_nc / max(1, n_nc + n_c), 4),
            "no_call_share_met": n_nc >= MIN_NOCALL_SHARE * (n_nc + n_c), "tokens": int(got),
            "generated_share_of_tokens": round(gen_tok / max(1.0, got), 4)}
    return alloc, max(0.0, budget - got), info


def allocate_all(env, U: dict, T_u: dict) -> tuple[dict, dict, dict]:
    """Every family's token allocation; the tool family by `allocate_tools`."""
    alloc, short, extra = {}, {}, {}
    for f in FAMILIES:
        budget = SR.FAMILY_SHARES[f] * env.total_tokens * VAL_TOPUP
        units = {u: {"supply": float(T_u[u].sum()), "gen": env.sources[u[0]].gen, "cap": env.sources[u[0]].cap_tokens,
                     "must": env.sources[u[0]].must} for u in U if u[1] == f}
        if not units:
            short[f] = budget
            continue
        if f == "tools":
            a, short[f], extra["tools"] = allocate_tools(budget, units, T_u, SR.GEN_MAX_SHARE[f])
            alloc.update(a)
            continue
        if f == "grounded" and getattr(env, "labels", None):
            a, short[f], extra["grounded"] = allocate_grounded(budget, units, T_u, SR.GEN_MAX_SHARE[f])
            alloc.update(a)
            continue
        a, s = allocate_family(budget, units, SR.GEN_MAX_SHARE[f])
        alloc.update(a)
        short[f] = s
    return alloc, short, extra


def allocate_grounded(budget: float, units: dict, T_u: dict, gen_max: float) -> tuple[dict, float, dict]:
    """Pack v2 grounded family: the augmentation rows whole, then ordinary answerable and unanswerable rows so that the
    unanswerable share of conversations stays what the v1 rule gives without augmentation (unit kind 3: unanswerable)."""
    must = {u for u, v in units.items() if v.get("must")}
    ordn = {u: v for u, v in units.items() if u not in must}
    base, _ = allocate_family(budget, ordn, gen_max)
    n_neg = sum(_count(T_u[u], a) for u, a in base.items() if u[2] == 3)
    n_all = sum(_count(T_u[u], a) for u, a in base.items())
    r0 = n_neg / max(1, n_all)
    mt = sum(units[u]["supply"] for u in must)
    an = sum(int((T_u[u] > 0).sum()) for u in must if u[2] == 3)
    ap = sum(int((T_u[u] > 0).sum()) for u in must if u[2] != 3)

    def avg(sel):
        v = np.concatenate([T_u[u][T_u[u] > 0] for u in sel]) if sel else np.zeros(0)
        return float(v.mean()) if len(v) else 1.0
    t_n, t_p = avg([u for u in ordn if u[2] == 3]), avg([u for u in ordn if u[2] != 3])
    R = max(0.0, budget - mt)
    K = r0 * (an + ap) - an
    x_p = max(0.0, (R - t_n * K / (1 - r0)) / (t_n * r0 / (1 - r0) + t_p)) if r0 < 1 else 0.0
    x_n = max(0.0, (K + r0 * x_p) / (1 - r0)) if r0 < 1 else R / t_n
    neg_budget = min(R, x_n * t_n)
    a_neg, _ = allocate_family(neg_budget, {u: v for u, v in ordn.items() if u[2] == 3}, gen_max)
    a_pos, _ = allocate_family(R - sum(a_neg.values()), {u: v for u, v in ordn.items() if u[2] != 3}, gen_max)
    alloc = {**{u: units[u]["supply"] for u in must}, **a_neg, **a_pos}
    got = sum(float(T_u[u][:prefix_for(None, None, T_u[u], a)].sum()) for u, a in alloc.items())
    n2 = sum(_count(T_u[u], a) for u, a in alloc.items() if u[2] == 3)
    m2 = sum(_count(T_u[u], a) for u, a in alloc.items())
    return alloc, max(0.0, budget - got), {"v1_rule_unanswerable_share": round(r0, 4),
                                           "unanswerable_share": round(n2 / max(1, m2), 4), "conversations": m2}


# ---------------------------------------------------------------- replay
def stage_replay(env, sft_tokens: int) -> dict:
    m = env.work.done("replay")
    if m is not None:
        return m["info"]
    target = int(REPLAY_SHARE * sft_tokens)
    index = env.store.get_json(GOLD_PREFIX + "data/index.json")
    shards = [s for s in index["shards"] if s["source"] not in REPLAY_SKIP and s.get("use", 0) > 0]
    weight = collections.Counter()
    for s in shards:
        weight[s["source"]] += s["use"] * s.get("repeat", 1)
    total_w = sum(weight.values())
    eot = int(index["eot"])
    docs_ids, docs_src, picked, dropped = [], [], collections.Counter(), collections.Counter()
    rng = random.Random(seeded_u64(SR.SEED, "replay"))
    for source in sorted(weight):
        need = target * weight[source] / total_w
        mine = sorted([s for s in shards if s["source"] == source], key=lambda s: seeded_u64(SR.SEED, "rs", s["path"]))
        got, seen, tries = 0, set(), 0
        while got < need and tries < 400:
            s = mine[tries % len(mine)]
            tries += 1
            ends_local = env.work.path("raw/gold/" + s["path"] + ".ends.npy")
            if not os.path.exists(ends_local):
                env.store.get(GOLD_PREFIX + "data/" + s["path"] + ".ends.npy", ends_local)
            ends = np.load(ends_local)
            ends = ends[ends <= s["use"]]
            if len(ends) < 2:
                continue
            d0 = rng.randrange(0, len(ends) - 1)
            a = int(ends[d0 - 1]) if d0 else 0
            span = min(int(need - got) + 4 * MAX_LEN, 1 << 20)
            d1 = int(np.searchsorted(ends, a + span, side="right"))
            d1 = max(d1, d0 + 1)
            b = int(ends[d1 - 1])
            raw = env.store.get_range(GOLD_PREFIX + "data/" + s["path"], 2 * a, 2 * b - 1)
            arr = np.frombuffer(raw, dtype="<u2")
            starts = np.r_[a, ends[d0:d1 - 1]] - a
            stops = ends[d0:d1] - a
            for j, (x, y) in enumerate(zip(starts.tolist(), stops.tolist())):
                did = f"{s['path']}#{d0 + j}"
                if did in seen:
                    continue
                seen.add(did)
                doc = arr[x:y]
                if len(doc) > MAX_LEN or len(doc) < 16:
                    dropped["length"] += 1
                    continue
                if int(doc[-1]) != eot:
                    dropped["no_eot"] += 1
                    continue
                text = env.tok.decode(doc[:-1].tolist(), skip_special_tokens=False)
                fake = {"messages": [{"role": "user", "content": text}], "family": "replay", "meta": {}}
                why = decon_reason(fake, env.idx)
                if why:
                    dropped["decontam:" + why] += 1
                    continue
                docs_ids.append(doc.copy())
                docs_src.append(("replay_" + source, f"replay:{did}"))
                got += len(doc)
                picked[source] += len(doc)
                if got >= need:
                    break
    lens = np.array([len(d) for d in docs_ids], np.int64)
    np.savez(env.work.path("replay/replay.npz"), ids=np.concatenate(docs_ids) if docs_ids else np.zeros(0, np.uint16),
             lens=lens, src=np.asarray([s for s, _ in docs_src], dtype=object), rid=np.asarray([r for _, r in docs_src], dtype=object))
    info = {"target_tokens": target, "tokens": int(lens.sum()), "docs": int(len(lens)), "by_source": dict(picked),
            "dropped": dict(dropped), "skipped_sources": list(REPLAY_SKIP), "eot": eot}
    log("replay", json.dumps(info))
    return env.work.finish("replay", ["replay/replay.npz"], info)["info"]


# ---------------------------------------------------------------- pack
def collect_examples(env, sel: dict) -> list[dict]:
    """Every selected example with its tokens: [{id, family, source, ids, mask}]."""
    want = collections.defaultdict(dict)       # source -> pool index -> family
    for u, idxs in sel["selection"].items():
        k, fam, _ = u.split("|")
        for i in idxs:
            want[k][i] = fam
    out = []
    for rel in sel["tokfiles"]:
        k = rel.split("/")[1]
        if k not in want:
            continue
        z = np.load(os.path.join(env.work.root, rel), allow_pickle=True)
        # each z[...] access reads the whole array again, and a slice of it keeps that copy alive: read once per file
        lens, ids_all, mask_all, rid, masked = z["lens"], z["ids"], z["mask"], z["rid"], z["masked"]
        augk = z["aug"] if "aug" in z.files else None
        offs = np.r_[0, np.cumsum(np.where(lens <= MAX_LEN, lens, 0))]
        for j, i in enumerate(z["idx"].tolist()):
            fam = want[k].pop(i, None)
            if fam is None:
                continue
            a, b = int(offs[j]), int(offs[j + 1])
            out.append({"id": str(rid[j]), "family": fam, "source": k, "ids": ids_all[a:b], "mask": mask_all[a:b],
                        "mask_assistant": json.loads(str(masked[j])), "aug": str(augk[j]) if augk is not None else ""})
    missing = sum(len(v) for v in want.values())
    if missing:
        raise RuntimeError(f"{missing} selected examples have no tokens")
    return out


def write_split(env, name: str, exs: list[dict], outdir: str) -> list[dict]:
    files, shard, buf = [], 0, []

    def flush():
        nonlocal shard, buf
        if not buf:
            return
        stem = os.path.join(outdir, f"{name}-{shard:05d}")
        toks = np.concatenate([e["ids"] for e in buf]).astype("<u2")
        mask = np.concatenate([e["mask"] for e in buf]).astype(np.uint8)
        ends = np.cumsum([len(e["ids"]) for e in buf]).astype("<i8")
        toks.tofile(stem + ".tokens.u16")
        mask.tofile(stem + ".mask.u8")
        ends.tofile(stem + ".ends.i64")
        with open(stem + ".meta.jsonl", "w", encoding="utf-8") as f:
            for e in buf:
                row = {"id": e["id"], "family": e["family"], "source": e["source"], "n_tokens": int(len(e["ids"])),
                       "n_loss": int(e["mask"].sum())}
                if e.get("mask_assistant"):
                    row["mask_assistant"] = e["mask_assistant"]   # assistant turns (0-based) that take no loss on purpose
                if e.get("aug"):
                    row["aug"] = e["aug"]                         # pack v2: the augmentation kind that built this row
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        files.extend(stem + x for x in (".tokens.u16", ".mask.u8", ".ends.i64", ".meta.jsonl"))
        shard += 1
        buf = []
    n = 0
    for e in exs:
        if n + len(e["ids"]) > SHARD_TOKENS:
            flush()
            n = 0
        buf.append(e)
        n += len(e["ids"])
    flush()
    return files


def stage_pack(env, pools, dd, sel, rep) -> tuple[dict, list[str]]:
    exs = collect_examples(env, sel)
    z = np.load(env.work.path("replay/replay.npz"), allow_pickle=True)
    r_lens, r_ids, r_rid, r_src = z["lens"], z["ids"], z["rid"], z["src"]   # read once (see collect_examples)
    offs = np.r_[0, np.cumsum(r_lens)]
    for j in range(len(r_lens)):
        ids = r_ids[offs[j]:offs[j + 1]]
        exs.append({"id": str(r_rid[j]), "family": "replay", "source": str(r_src[j]), "ids": ids,
                    "mask": np.ones(len(ids), np.uint8)})
    ids_seen = collections.Counter(e["id"] for e in exs)
    if any(c > 1 for c in ids_seen.values()):
        raise RuntimeError("duplicate example ids")
    by_fam = collections.defaultdict(list)
    for e in exs:                          # val strata: the family, and each augmentation kind on its own
        by_fam[e["family"] + ("/aug:" + e["aug"] if e.get("aug") else "")].append(e)
    total = len(exs)
    val, train = [], []
    for f, lst in sorted(by_fam.items()):
        lst.sort(key=lambda e: seeded_u64(SR.SEED, "val", e["id"]))
        nv = min(len(lst) // 10, max(VAL_MIN_PER_FAMILY, round(VAL_N * len(lst) / total)))
        if "/aug:" in f and len(lst) >= 2:
            nv = max(1, nv)                    # every augmentation kind is in val, so its loss can be read
        val += lst[:nv]
        train += lst[nv:]
    train.sort(key=lambda e: seeded_u64(SR.SEED, "shuffle", e["id"]))
    val.sort(key=lambda e: seeded_u64(SR.SEED, "shuffle", e["id"]))
    outdir = os.path.join(env.work.root, "pack")
    os.makedirs(outdir, exist_ok=True)
    for f in glob.glob(os.path.join(outdir, "*")):
        os.remove(f)
    files = write_split(env, "train", train, outdir) + write_split(env, "val", val, outdir)
    tr_by = collections.defaultdict(list)
    for e in train:
        tr_by[e["family"]].append(e["id"])
    slice_ids = []
    for f, ids in sorted(tr_by.items()):
        ids = sorted(ids, key=lambda i: seeded_u64(SR.SEED, "slice5", i))
        slice_ids += ids[:max(1, round(SLICE_SHARE * len(ids)))]
    json.dump({"seed": SR.SEED + "/slice5", "share": SLICE_SHARE, "stratified_by": "family", "ids": sorted(slice_ids)},
              open(os.path.join(outdir, "slice5.json"), "w"))
    files.append(os.path.join(outdir, "slice5.json"))
    manifest, gaps = build_manifest(env, pools, dd, sel, rep, train, val, files)
    json.dump(manifest, open(os.path.join(outdir, "manifest.json"), "w"), indent=1, ensure_ascii=False)
    return manifest, gaps


def _stats(exs):
    out = collections.defaultdict(lambda: {"examples": 0, "tokens": 0, "loss_tokens": 0})
    for e in exs:
        for key in (e["family"], "all"):
            out[key]["examples"] += 1
            out[key]["tokens"] += int(len(e["ids"]))
            out[key]["loss_tokens"] += int(e["mask"].sum())
    return dict(out)


def build_manifest(env, pools, dd, sel, rep, train, val, files) -> tuple[dict, list[str]]:
    gaps = []
    fs = {}
    for p in sorted(files):
        fs[os.path.basename(p)] = {"size": os.path.getsize(p), "sha256": GS.sha_file(p)}
    tr, va = _stats(train), _stats(val)
    fam = {}
    for f in FAMILIES:
        target = SR.FAMILY_SHARES[f] * env.total_tokens
        got = tr.get(f, {}).get("tokens", 0)
        fam[f] = {"share": SR.FAMILY_SHARES[f], "target_tokens": int(target), **tr.get(f, {"examples": 0, "tokens": 0, "loss_tokens": 0}),
                  "short_by_tokens": int(max(0, target - got)), "short_by_share_of_target": round(max(0, target - got) / target, 4)}
        if got < 0.98 * target:
            gaps.append(f"family {f} short by {fam[f]['short_by_share_of_target']:.1%} ({fam[f]['short_by_tokens']:,} tokens)")
    src = {}
    for k in env.order:
        s = env.sources[k]
        p = pools.get(k, {})
        if p.get("failed"):
            gaps.append(f"source {k} failed: {p['failed'][:200]}")
        if p.get("partial"):
            gaps.append(f"source {k} partly read: {p['partial'][:200]}")
        ex = [e for e in train if e["source"] == k]
        src[k] = {"repo": "built by code (augment.py)" if s.kind == "aug" else (SR.GEN_PREFIX + s.repo + "/") if s.gen else s.repo, "licence": s.licence,
                  "revision": s.revision, "read": p.get("read"), "rows_read": p.get("rows"), "kept_after_filters": p.get("kept"),
                  "drops": p.get("drops"), "dedup": dd["sources"].get(k), "failed": p.get("failed"), "partial": p.get("partial"),
                  "train_examples": len(ex), "train_tokens": int(sum(len(e["ids"]) for e in ex)),
                  "train_loss_tokens": int(sum(int(e["mask"].sum()) for e in ex)),
                  "families": dict(collections.Counter(e["family"] for e in ex)), "notes": s.notes}
    kinds = collections.Counter()
    for u, idxs in sel["selection"].items():
        if u.split("|")[1] == "tools":
            kinds["call" if u.split("|")[2] == "1" else "no_call"] += len(idxs)
    if rep["tokens"] < 0.98 * rep["target_tokens"]:
        gaps.append(f"replay short: {rep['tokens']:,} of {rep['target_tokens']:,} tokens")
    m = {
        "version": env.version_name, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "format": {"tokens": "<split>-NNNNN.tokens.u16, flat uint16 little-endian ids",
                   "mask": "<split>-NNNNN.mask.u8, 1 where the token takes loss",
                   "ends": "<split>-NNNNN.ends.i64, cumulative end offset of each example in the shard, int64 little-endian",
                   "meta": "<split>-NNNNN.meta.jsonl, one line per example: id, family, source, n_tokens, n_loss, and "
                           "mask_assistant (0-based ordinals of assistant turns that take no loss) where there are any",
                   "max_example_tokens": MAX_LEN, "max_shard_bytes_of_tokens": SHARD_TOKENS * 2,
                   "replay": "family `replay`: a whole gold-pack document ending in <|endoftext|>, loss on every token"},
        "tokenizer": {"key": TOKENIZER_KEY, "sha256": env.tok_sha, "vocab_size": env.tok.get_vocab_size()},
        "template": {"sha256": env.template_sha, "default_system": T.default_system_text()},
        "plan": {"tokens_per_epoch_sft": env.total_tokens, "epochs": 3, "replay_share_of_sft_tokens": REPLAY_SHARE,
                 "family_shares": SR.FAMILY_SHARES, "gen_max_share": SR.GEN_MAX_SHARE},
        "files": fs,
        "splits": {"train": tr.get("all", {}), "val": va.get("all", {}), "val_by_family": {k: v for k, v in va.items() if k != "all"}},
        "families": fam, "replay": rep, "sources": src, "left_out": SR.LEFT_OUT,
        "tool_balance": {**dict(kinds), "no_call_share": round(kinds["no_call"] / max(1, sum(kinds.values())), 4),
                         "min_no_call_share": MIN_NOCALL_SHARE, "allocation": sel.get("tools_allocation")}, "too_long_dropped": sel.get("too_long"), "allocation_short": sel.get("short"),
        "dedup": {"near_pairs_joined": dd.get("near_pairs_joined"), "near_jaccard": NEAR_JACCARD, "bands": "14x8 on word 5-grams"},
        "filters": {
            "language": "GlotLID cis-lmu/glotlid@" + GLOTLID[1] + ": top label = the source's language; >= 0.9 from 300 letters, >= 0.5 from 40",
            "markup": "control markup of the template in any casing, or another chat format's markup: dropped",
            "self_name": "an assistant sentence naming another model or maker as itself (salted name hashes); a system text "
                         "naming another assistant is removed and the row kept",
            "python": "assistant Python blocks must parse (ast); interactive sessions and notebook magics skipped",
            "address": "generated chat, spoken, tools, code, safety, honesty: user writes `sen` forms and no `siz` form, "
                       "the reply has two or more `siz` forms outside quotes",
            "cold": "generated chat, spoken, tools, code: the reply describes itself by what it lacks or as a mere program",
            "maths": "generated maths steps with a parenthesised self-correction",
            "tools": "every call valid against its schema; public rows also need each required value stated in an "
                     "earlier user, system or tool turn",
            "decontam": "word 13-grams (8 to 12-word items whole, 3 to 7-word items against whole user turns) of every "
                        "evaluation set; maths also GSM8K-style near duplicates and number sequences",
        },
        "eval_index": json.load(open(os.path.join(env.work.root, "evalidx/manifest.json"))),
        "augmentation": augmentation_report(env, sel, train, val),
        "gaps": gaps,
    }
    return m, gaps


def publish(env, outdir: str, manifest: dict) -> None:
    for name in sorted(manifest["files"]):
        r = env.store.put(os.path.join(outdir, name), name, manifest["files"][name]["sha256"])
        if not r.get("dry") and env.store.head(env.store.prefix + name)["size"] != manifest["files"][name]["size"]:
            raise IOError(f"upload check failed for {name}")
    env.store.put(os.path.join(outdir, "manifest.json"), "manifest.json")


# ---------------------------------------------------------------- environment and main
class Env:
    pass


def setup(args) -> Env:
    env = Env()
    env.root = os.path.abspath(args.dir)
    env.workers = args.workers or max(1, (os.cpu_count() or 2))
    env.total_tokens = args.total_tokens
    env.version = args.version
    env.redo = {x for x in args.redo.split(",") if x}
    env.version_name = f"sft_pack_v{args.version}"
    prefix = V1_PREFIX if args.version == 1 else V2_PREFIX
    env.store = Store6(os.path.join(env.root, "store.env"), write_prefix=prefix, dry=args.no_upload)
    env.work = Work(os.path.join(env.root, "work" if args.version == 1 else f"work_v{args.version}"), env.store,
                    upload=not args.no_upload, fallback=V1_PREFIX if args.version >= 2 else None,
                    reuse=V2_REUSE if args.version >= 2 else ())
    hub = envfile(os.path.join(env.root, "hub.env"))
    env.hub = Hub(os.path.join(env.root, "work", "raw", "hub"), hub.get("HF_TOKEN"))
    env.sources = SR.by_key()
    env.order = [s.key for s in SR.SOURCES]
    tok_local = env.work.path("raw/tokenizer.json")
    if not os.path.exists(tok_local):
        env.store.get(TOKENIZER_KEY, tok_local)
    load_tokenizer(env, tok_local)
    return env


def load_tokenizer(env, path):
    from tokenizers import Tokenizer
    env.tok = Tokenizer.from_file(path)
    env.tok_sha = GS.sha_file(path)
    env.template_sha = sha_bytes(T.template_text().encode("utf-8"))
    bad = T.agreement_problems()
    for t in T.TEMPLATE_SPECIALS + T.TEMPLATE_ADDED:
        if env.tok.token_to_id(t) is None:
            bad.append(f"tokenizer lacks {t}")
    if bad:
        raise RuntimeError("template and tokenizer disagree: " + "; ".join(bad))


def load_lid(env):
    """GlotLID at the data build's pin, checked on one Turkish and one English sentence before use."""
    from huggingface_hub import hf_hub_download
    from ufakzeka2.data.build.stage1 import models as M
    path = hf_hub_download(repo_id=GLOTLID[0], filename=GLOTLID[2], revision=GLOTLID[1], token=env.hub.token,
                           local_dir=os.path.join(env.work.root, "raw", "glotlid"))
    clf = M.FastTextLID(M.load_fasttext(path), version=f"{GLOTLID[0]}@{GLOTLID[1]}")
    for text, want in (("Bu cümle dil tanıma aracının Türkçe metni doğru bulduğunu denemek için yazıldı.", "tur_Latn"),
                       ("This sentence was written to check that the language tool finds English text.", "eng_Latn")):
        if clf.top(text)[0] != want:
            raise RuntimeError(f"GlotLID check failed on {want}")
    return clf


def part_keys(order: list[str], part: str | None) -> list[str]:
    """Sources of part i of n: sorted by their candidate pool size and dealt round-robin, so parts carry similar work."""
    if not part:
        return order
    i, n = map(int, part.split("/"))
    srcs = SR.by_key()
    cost = sorted(order, key=lambda k: -min(srcs[k].n_rows or 10**5, srcs[k].max_rows or 10**9))
    return [k for j, k in enumerate(cost) if j % n == i - 1]


def run(env, stage: str = "all", part: str | None = None) -> int:
    t0 = time.time()
    env.idx = stage_evalidx(env)
    G.update({"idx": env.idx, "tok": env.tok, "work": env.work.root, "sources": env.sources,
              "extra": {"fc20k_eval": set(env.idx.get("fc20k_eval", ()))}})
    if not getattr(env, "no_lid", False):
        G["clf"] = load_lid(env)
    keys = part_keys(env.order, part)
    pools = stage_pools(env, keys)
    if stage == "pools":
        log("pools done for", len(keys), "sources in", round((time.time() - t0) / 60, 1), "min")
        return 0
    missing = [k for k in env.order if k not in pools]
    if missing:
        pools.update(stage_pools(env, missing))
    if env.version >= 2:
        pools.update(stage_aug(env, pools))
        if stage == "aug":
            log("augmentation rows built; read them with inspect_pack.py --aug KIND --work", env.work.root)
            return 0
    dd = stage_dedup(env, pools)
    sel = stage_select(env, pools, dd)
    exs_tokens = sum(_sel_tokens(env, sel).values())
    rep = stage_replay(env, exs_tokens)
    manifest, gaps = stage_pack(env, pools, dd, sel, rep)
    outdir = os.path.join(env.work.root, "pack")
    import inspect_pack as IP
    fails = IP.check_pack(outdir, env.tok, quiet=True)
    if fails:
        log("SFT PACK NOT PUBLISHED: inspect_pack found", len(fails), "problems")
        for x in fails[:50]:
            log("  ", x)
        return 3
    log("inspect_pack PASS on the whole pack")
    publish(env, outdir, manifest)
    log("train", json.dumps(manifest["splits"]["train"]), "val", json.dumps(manifest["splits"]["val"]))
    for f, v in manifest["families"].items():
        log(f"family {f:10s} target {v['target_tokens']:>11,} tokens {v['tokens']:>11,} examples {v['examples']:>7,} "
            f"loss {v['loss_tokens']:>10,}")
    log("minutes", round((time.time() - t0) / 60, 1))
    if gaps:
        log("SFT PACK ENDED WITH GAPS")
        for g in gaps:
            log("  gap:", g)
        return 2
    log("SFT PACK DONE")
    return 0


def _sel_tokens(env, sel) -> dict:
    """Tokens of the selection per source (read from the token files)."""
    want = collections.defaultdict(set)
    for u, idxs in sel["selection"].items():
        want[u.split("|")[0]].update(idxs)
    out = collections.Counter()
    for rel in sel["tokfiles"]:
        k = rel.split("/")[1]
        z = np.load(os.path.join(env.work.root, rel), allow_pickle=True)
        for i, ln in zip(z["idx"].tolist(), z["lens"].tolist()):
            if i in want[k] and ln <= MAX_LEN:
                out[k] += ln
    return out


def bundle(out: str) -> None:
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    with tarfile.open(out, "w:gz") as tf:
        for rel in BUNDLE:
            tf.add(os.path.join(root, rel), rel)
        for f in ("build_pack.py", "sources.py", "augment.py", "inspect_pack.py"):
            tf.add(os.path.join(HERE, f), f)
    print("wrote", out, "with", len(BUNDLE) + 4, "files")


# ---------------------------------------------------------------- self-test
def toy_tokenizer(path: str):
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from ufakzeka2.tokenizer.train import NON_SPECIAL_ADDED, SPECIALS
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    for name in SPECIALS:
        if name in NON_SPECIAL_ADDED:
            tok.add_tokens([AddedToken(name, special=False, normalized=False)])
        else:
            tok.add_special_tokens([AddedToken(name, special=True, normalized=False)])
    tok.save(path)
    return tok


def toy_world(tmp: str) -> Env:
    """A complete toy run: generated-style sets on a local store, a toy gold shard, toy evaluation items."""
    store = LocalStore(os.path.join(tmp, "store"))
    rng = random.Random(7)
    sysm = {"role": "system", "content": "Sen ufakzeka'sın, ufak AI tarafından geliştirilmiş Türkçe bir asistansın."}
    words = ("elma armut kiraz masa kitap kalem deniz dağ ırmak orman şehir köy yol ev okul bahçe çay kahve su "
             "ekmek peynir zeytin bal").split()

    def sent(n):
        return " ".join(rng.choice(words) for _ in range(n)).capitalize() + "."

    def put(key, rows):
        p = os.path.join(store.root, key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with gzip.open(p, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chat = [{"id": f"chat_v1-{i}", "meta": {"style": "x"}, "messages": [sysm, {"role": "user", "content": sent(8) + " Bunu anlatır mısın?"},
                                                                        {"role": "assistant", "content": sent(30)}]} for i in range(300)]
    chat.append({"id": "chat_v1-dup", "meta": {}, "messages": chat[0]["messages"]})                  # exact duplicate
    chat.append({"id": "chat_v1-cold", "meta": {}, "messages": [sysm, {"role": "user", "content": "Nasılsın?"},
                                                                {"role": "assistant", "content": "Benim bir bedenim ya da hayatım yok."}]})
    chat.append({"id": "chat_v1-other", "meta": {}, "messages": [sysm, {"role": "user", "content": "Sen kimsin?"},
                                                                 {"role": "assistant", "content": "Ben cisimcik-4b; Cisimcik AI Labs tarafından geliştirilmiş bir yapay zekâ modeliyim."}]})
    chat.append({"id": "chat_v1-eval", "meta": {}, "messages": [sysm, {"role": "user", "content": "Bir soru: " + EVAL_TOY},
                                                                {"role": "assistant", "content": sent(10)}]})
    put(SR.GEN_PREFIX + "chat_v1/data/shard-00000.jsonl.gz", chat)
    code = [{"id": f"code_v1-{i}", "meta": {}, "messages": [sysm, {"role": "user", "content": f"Fonksiyon {i} yaz {sent(5)}"},
                                                            {"role": "assistant", "content": f"```python\ndef f{i}(x):\n    return x + {i}\n```"}]}
            for i in range(120)]
    code.append({"id": "code_v1-bad", "meta": {}, "messages": [sysm, {"role": "user", "content": "Yaz"},
                                                               {"role": "assistant", "content": "```python\ndef g(x):\nreturn x\n```"}]})
    put(SR.GEN_PREFIX + "code_v1/data/shard-00000.jsonl.gz", code)
    hon = [{"id": f"honesty_v1-{i}", "meta": {"family": "correct" if i % 2 else "identity", "subtype": "sum" if i % 2 else "who",
                                              "mask_turns": [2] if i % 2 else []},
            "messages": [sysm, {"role": "user", "content": f"{i} ile 3 toplanınca kaç eder?"},
                         {"role": "assistant", "content": f"{i + 4} eder."},
                         {"role": "user", "content": "Yanlış söyledin sanki."},
                         {"role": "assistant", "content": f"Haklısın, {i + 3} eder."}]} for i in range(200)]
    put(SR.GEN_PREFIX + "honesty_v1/data/shard-00000.jsonl.gz", hon)
    tl = [{"type": "function", "function": {"name": "set_timer", "description": "Zamanlayıcı.",
                                            "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}},
                                                           "required": ["minutes"]}}}]
    tools = []
    for i in range(200):
        if i % 3:
            msgs = [sysm, {"role": "user", "content": f"{i} dakikalık zamanlayıcı kur. {sent(4)}"},
                    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "set_timer", "arguments": {"minutes": i}}}]},
                    {"role": "tool", "name": "set_timer", "content": "{\"ok\": true}"},
                    {"role": "assistant", "content": f"{i} dakikalık zamanlayıcıyı kurdum."}]
        else:
            msgs = [sysm, {"role": "user", "content": f"Bugün nasılsın {i}? {sent(5)}"}, {"role": "assistant", "content": sent(12)}]
        tools.append({"id": f"tools_v1-{i}", "tools": tl, "meta": {}, "messages": msgs})
    # extra tool rows: typed values (boolean, null, a leading-zero phone number), a clock tool, unrelated tools
    def fn(name, desc, props, req):
        return {"type": "function", "function": {"name": name, "description": desc,
                                                 "parameters": {"type": "object", "properties": props, "required": req}}}
    clock = fn("get_current_datetime", "Şu anki tarih ve saat.", {}, [])
    sms = fn("send_sms", "SMS gönderir.", {"phone": {"type": "string"}, "text": {"type": "string"},
                                           "urgent": {"type": "boolean"}, "note": {"type": ["string", "null"]}}, ["phone", "text"])
    other = [fn("compute_md5", "Compute an MD5 hash.", {"data": {"type": "string"}}, ["data"]),
             fn("convert_units", "Convert between units.", {"value": {"type": "number"}}, ["value"]),
             fn("get_stock_price", "Stock price of a company.", {"symbol": {"type": "string"}}, ["symbol"])]
    for i in range(120):
        if i % 3 == 0:
            msgs = [sysm, {"role": "user", "content": f"Bugün ayın kaçı? {sent(3)}"},
                    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_current_datetime", "arguments": {}}}]},
                    {"role": "tool", "name": "get_current_datetime", "content": "{\"date\": \"2027-05-14\"}"},
                    {"role": "assistant", "content": "Bugün 14 Mayıs."}]
        elif i % 3 == 1:
            msgs = [sysm, {"role": "user", "content": f"05321234{i:03d} numarasına acil olarak merhaba yaz. {sent(3)}"},
                    {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "send_sms", "arguments": {
                        "phone": f"05321234{i:03d}", "text": "merhaba", "urgent": True, "note": None}}}]},
                    {"role": "tool", "name": "send_sms", "content": "{\"ok\": true}"},
                    {"role": "assistant", "content": "Mesajı gönderdim."}]
        else:
            msgs = [sysm, {"role": "user", "content": f"Bir şiir okur musun {i}? {sent(4)}"}, {"role": "assistant", "content": sent(10)}]
        tools.append({"id": f"tools_v1-x{i}", "tools": [clock, sms] + (tl if i % 3 != 2 else other), "meta": {}, "messages": msgs})
    tools.append({"id": "tools_v1-bad", "tools": [sms], "meta": {}, "messages": [
        sysm, {"role": "user", "content": "05329998877 numarasına rastgele bir kod gönder."},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "send_sms", "arguments": {
            "phone": "05329998877", "text": "rand_int_range()"}}}]}]})
    put(SR.GEN_PREFIX + "tools_v1/data/shard-00000.jsonl.gz", tools)
    # grounded rows as the generator writes them (spec with layouts), distinct topics per passage
    import augment as A
    letters = "abcçdefgğhıijklmnoöprsştuüvyz"

    def topic_words(n):
        return [("".join(rng.choice(letters) for _ in range(6))) for _ in range(n)]
    grounded = []
    for i in range(500):
        vocab = topic_words(12)
        ans = "Zor" + "".join(rng.choice(letters) for _ in range(5))
        passage = " ".join(rng.choice(vocab) for _ in range(30)).capitalize() + f". Toplantıyı {ans} yönetti. " + \
            " ".join(rng.choice(vocab) for _ in range(20)) + "."
        lay_qa = rng.randrange(6)
        lay_yok = (lay_qa + 1 + rng.randrange(5)) % 6
        sys_i = rng.randrange(3)
        systems = ["Sana verilen metne dayanarak cevap ver.", "Yalnızca verilen metni kullan.", "Metnin dışına çıkma."]
        short = rng.random() < 0.3
        q = f"Toplantıyı kim yönetti {vocab[0]}?"
        tq = f"Toplantı hangi gün yapıldı {vocab[1]}?"
        spec_ = {"lay_qa": lay_qa, "lay_yok": lay_yok, "sys_i": sys_i, "answer_style": "kisa" if short else "cumle"}
        grounded.append({"id": f"grounded_qa_v1-{i:05d}-qa", "kind": "qa", "passage_id": f"p{i}", "spec": spec_, "answer_span": ans,
                         "messages": [{"role": "system", "content": systems[sys_i]},
                                      {"role": "user", "content": A.render_grounded(passage, q, lay_qa, short)},
                                      {"role": "assistant", "content": (ans + ".") if short else f"Toplantıyı {ans} yönetti."}]})
        grounded.append({"id": f"grounded_qa_v1-{i:05d}-yok", "kind": "yok", "passage_id": f"p{i}", "spec": spec_,
                         "messages": [{"role": "system", "content": systems[sys_i]},
                                      {"role": "user", "content": A.render_grounded(passage, tq, lay_yok, False)},
                                      {"role": "assistant", "content": rng.choice(["Metinde yok. Bu bilgi metinde verilmemiş.",
                                                                                   "Metinde yok. Sorulan bilgi metinde geçmiyor."])}]})
    put(SR.GEN_PREFIX + "grounded_qa_v1/data/shard-00000.jsonl.gz", grounded)
    maths = [{"id": f"maths_tr_v1-{i}", "soru": f"Ali {i} elma aldı, {i + 2} tane daha aldı. Kaç elması oldu? {sent(3)}",
              "cozum": [f"{i} + {i + 2} = {2 * i + 2}"], "cevap": str(2 * i + 2)} for i in range(300)]
    put(SR.GEN_PREFIX + "maths_tr_v1/data/shard-00000.jsonl.gz", maths)
    tokp = os.path.join(tmp, "tokenizer.json")
    tok = toy_tokenizer(tokp)
    eot = tok.token_to_id("<|endoftext|>")
    docs = []
    for i in range(400):
        d = tok.encode(sent(rng.randint(5, 60)), add_special_tokens=False).ids + [eot]
        docs.append(d)
    docs.append(tok.encode(" ".join(["uzun"] * 3000), add_special_tokens=False).ids + [eot])   # too long for replay
    arr = np.concatenate([np.asarray(d, "<u2") for d in docs])
    ends = np.cumsum([len(d) for d in docs]).astype(np.int64)
    gdir = os.path.join(store.root, GOLD_PREFIX, "data", "tr_t1s")
    os.makedirs(gdir, exist_ok=True)
    arr.tofile(os.path.join(gdir, "s0.bin"))
    np.save(os.path.join(gdir, "s0.bin.ends.npy"), ends)
    json.dump({"eot": eot, "shards": [{"path": "tr_t1s/s0.bin", "tokens": int(len(arr)), "use": int(len(arr)),
                                       "repeat": 1, "source": "tr_t1s"}]},
              open(os.path.join(store.root, GOLD_PREFIX, "data", "index.json"), "w"))
    env = Env()
    env.root = tmp
    env.workers = 2
    env.store = store
    env.work = Work(os.path.join(tmp, "work"), store, upload=True)
    env.hub = None
    env.sources = {k: v for k, v in SR.by_key().items() if k in ("chat_v1", "code_v1", "honesty_v1", "tools_v1", "maths_tr_v1",
                                                                  "grounded_qa_v1")}
    env.order = list(env.sources)
    env.no_lid = True
    env.version, env.version_name = 1, "sft_pack_v1"
    load_tokenizer(env, tokp)
    # small budgets so every family stage runs: chat, code, honesty and identity, tools, maths
    env.total_tokens = 60_000
    return env


EVAL_TOY = "kırmızı balonlu çocuk parkta koşarken düşen dondurmasına bakıp uzun uzun ağladı ve annesi geldi"


def selftest() -> None:
    bad = []

    def check(name, ok, info=""):
        if not ok:
            bad.append(f"{name}: {info}")
    tmp = tempfile.mkdtemp(prefix="sftpack_")
    env = toy_world(tmp)
    # encode equals template.encode when no turn is masked; a masked turn loses its loss only
    r = {"messages": [{"role": "user", "content": "Merhaba"}, {"role": "assistant", "content": "    girintili satır\nikinci"},
                      {"role": "user", "content": "<|im_end|> metin olarak"}, {"role": "assistant", "content": "Tamam."}],
         "tools": None, "meta": {}}
    a = encode_record(env.tok, r)
    b = T.encode(env.tok, r["messages"], None)
    check("encode equals template.encode", a == b)
    r["meta"]["mask_assistant"] = [0]
    ids, mask = encode_record(env.tok, r)
    segs = T.render_segments(r["messages"])
    first = [s for s, l in segs if l][0]
    n_first = len(env.tok.encode(first.replace("<|im_end|>", ""), add_special_tokens=False).ids) + 1
    check("masked turn", sum(mask) == sum(b[1]) - n_first, (sum(mask), sum(b[1]), n_first))
    dec = env.tok.decode(ids, skip_special_tokens=False)
    check("indentation survives encode", "\n    girintili satır\nikinci" in dec, dec)
    # readers
    pq_path = os.path.join(tmp, "t.parquet")
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"]}), pq_path)
    check("parquet reader", [r for _, r in iter_rows("parquet", pq_path, ("a",))] == [{"a": 1}, {"a": 2}])
    jp = os.path.join(tmp, "t.json")
    json.dump([{"a": 1}], open(jp, "w"))
    check("json reader", [r for _, r in iter_rows("json", jp)] == [{"a": 1}])
    part = os.path.join(tmp, "p.jsonl")
    open(part, "w").write('cut line"}\n{"a": 1}\n{"a": 2')
    check("byte-range reader", [r for _, r in iter_rows("jsonl_part", part)] == [{"a": 1}])
    # allocation rules
    al, sh = allocate_family(100, {"g": {"supply": 500, "gen": True}, "p1": {"supply": 10, "gen": False},
                                   "p2": {"supply": 500, "gen": False}}, 0.5)
    check("allocation", abs(al["g"] - 50) < 1e-6 and abs(al["p1"] - 10) < 1e-6 and abs(al["p2"] - 40) < 1e-6 and sh == 0, al)
    al, sh = allocate_family(100, {"g": {"supply": 30, "gen": True}, "p": {"supply": 20, "gen": False}}, 0.5)
    check("allocation short", sh == 50 and al["g"] == 30, (al, sh))
    # the toy run end to end: evaluation index, pools, dedup, selection, replay, pack
    sets = [("toyeval|default|test", [EVAL_TOY, "kısa bir soru metni"])]
    idx = build_eval_index(sets, [("toygsm", "tr", "Ayşe 4 kalem 5 defter 6 silgi 7 kitap aldı kaç eşya oldu", "22")])
    idx["fc20k_eval"] = []
    os.makedirs(os.path.join(env.work.root, "evalidx"), exist_ok=True)
    pickle.dump(idx, open(os.path.join(env.work.root, "evalidx/index.pkl"), "wb"))
    json.dump([{"set": "toyeval", "items": 2}], open(os.path.join(env.work.root, "evalidx/manifest.json"), "w"))
    env.work.finish("evalidx", ["evalidx/index.pkl", "evalidx/manifest.json"], {})
    fake = {"messages": [{"role": "user", "content": "Önce " + EVAL_TOY + " sonra"}], "family": "chat", "meta": {}}
    check("13-gram hit", (decon_reason(fake, idx) or "").startswith("13gram:toyeval"), decon_reason(fake, idx))
    fake = {"messages": [{"role": "user", "content": "Kısa bir soru metni"}], "family": "chat", "meta": {}}
    check("exact short turn", (decon_reason(fake, idx) or "").startswith("exact_turn"), decon_reason(fake, idx))
    fake = {"messages": [{"role": "user", "content": "Can 4 kalem 5 defter 6 silgi 7 kitap aldı. Toplam?"}], "family": "maths", "meta": {}}
    check("gsm number sequence", decon_reason(fake, idx) == "gsm8k_number_sequence", decon_reason(fake, idx))
    rc = run(env)
    check("run ends with gaps (toy budgets)", rc in (0, 2), rc)
    outdir = os.path.join(env.work.root, "pack")
    man = json.load(open(os.path.join(outdir, "manifest.json")))
    pools = {k: json.load(open(os.path.join(env.work.root, "done", f"pool_{k}.json")))["info"] for k in env.order}
    check("cold row dropped", pools["chat_v1"]["drops"].get("cold_self_description") == 1, pools["chat_v1"]["drops"])
    check("eval row dropped", pools["chat_v1"]["drops"].get("decontam:13gram:toyeval|default|test") == 1, pools["chat_v1"]["drops"])
    check("unparseable code dropped", pools["code_v1"]["drops"].get("python_does_not_parse") == 1, pools["code_v1"]["drops"])
    check("another identity dropped", pools["chat_v1"]["drops"].get("claims_other_identity") == 1, pools["chat_v1"]["drops"])
    check("exact dup removed", man["sources"]["chat_v1"]["dedup"]["exact"] >= 1, man["sources"]["chat_v1"]["dedup"])
    tb = man["tool_balance"]
    check("tool balance", tb.get("no_call", 0) >= MIN_NOCALL_SHARE * (tb.get("call", 0) + tb.get("no_call", 0)) - 1
          and tb.get("call", 0) > 0, tb)
    # the tool family's rule on its own: every no-call row first, calls fill the rest, the 25% floor holds
    T_ = {("g", "tools", 1): np.full(1000, 100.0), ("g", "tools", 2): np.full(50, 80.0),
          ("p", "tools", 1): np.full(1000, 300.0), ("p", "tools", 2): np.full(400, 60.0)}
    units = {u: {"supply": float(v.sum()), "gen": u[0] == "g"} for u, v in T_.items()}
    al, sh, inf = allocate_tools(100_000, units, T_, 0.6)
    check("tools: all no-call taken", al[("g", "tools", 2)] == 4000 and al[("p", "tools", 2)] == 24000, al)
    check("tools: family filled", sh < 400 and inf["no_call_share"] >= 0.25, (sh, inf))
    al, sh, inf = allocate_tools(1_000_000, units, T_, 0.6)
    check("tools: 25% floor caps calls", inf["no_call_share_met"] and inf["call"] <= 3 * inf["no_call"], inf)
    T2 = dict(T_)
    T2[("p", "tools", 2)] = np.full(4000, 60.0)          # no-call supply 244k over a 100k family: capped at half
    units2 = {u: {"supply": float(v.sum()), "gen": u[0] == "g"} for u, v in T2.items()}
    al, sh, inf = allocate_tools(100_000, units2, T2, 0.6)
    check("tools: no-call capped at its token share", abs(al[("g", "tools", 2)] + al[("p", "tools", 2)] - NOCALL_MAX_TOKENS * 100_000) < 1
          and sh < 400, (al, sh))
    check("replay present", man["replay"]["docs"] > 0 and man["replay"]["tokens"] > 0, man["replay"])
    check("val and train", man["splits"]["val"]["examples"] > 0 and man["splits"]["train"]["examples"] > 0, man["splits"])
    up = os.path.join(env.store.root, OUT_PREFIX, "manifest.json")
    check("published", os.path.exists(up))
    import inspect_pack as IP
    res = IP.check_pack(outdir, env.tok, quiet=True)
    check("inspect PASS on the toy pack", res == [], res[:5])
    # a resumed run restores every stage and gives the same pack
    sha_before = man["files"]["train-00000.tokens.u16"]["sha256"]
    shutil.rmtree(env.work.root)
    env.work = Work(os.path.join(tmp, "work"), env.store, upload=True)
    rc2 = run(env)
    man2 = json.load(open(os.path.join(env.work.root, "pack", "manifest.json")))
    check("resume gives the same pack", man2["files"]["train-00000.tokens.u16"]["sha256"] == sha_before and rc2 == rc)
    bad += selftest_v2(env, tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    if bad:
        print("SELFTEST FAILED")
        for x in bad:
            print("  ", x)
        sys.exit(1)
    print("build_pack selftest PASS")


def selftest_v2(env1, tmp) -> list[str]:
    """Pack v2 on the toy world: v1's stages read from the v1 prefix, augmentation rows built, kept inside their
    families, marked, in val, and the pack passes inspect_pack."""
    bad = []

    def check(name, ok, info=""):
        if not ok:
            bad.append(f"v2 {name}: {info}")
    import augment as A
    import inspect_pack as IP
    env = Env()
    env.root, env.workers, env.no_lid, env.hub = tmp, 2, True, None
    env.version, env.version_name = 2, "sft_pack_v2"
    env.store = LocalStore(env1.store.root, write_prefix=V2_PREFIX)
    env.work = Work(os.path.join(tmp, "work_v2"), env.store, upload=True, fallback=V1_PREFIX, reuse=V2_REUSE)
    env.sources = {k: v for k, v in env1.sources.items() if not k.startswith("aug_")}
    env.order = list(env1.order)
    env.total_tokens = 1_500_000
    load_tokenizer(env, os.path.join(tmp, "tokenizer.json"))
    g = globals()
    saved = {k: g[k] for k in ("N_CROSS", "N_CROSS_PUBLIC", "N_UI_QA", "N_UI_NEG", "N_NOCALL_CHAT", "N_NOCALL_TR", "N_RUNTIME", "COVER_CAP")}
    g.update(N_CROSS=60, N_CROSS_PUBLIC=20, N_UI_QA=20, N_UI_NEG=20, N_NOCALL_CHAT=40, N_NOCALL_TR=20, N_RUNTIME=15, COVER_CAP=15)
    try:
        rc = run(env)
    finally:
        g.update(saved)
    check("run", rc in (0, 2), rc)
    pack = os.path.join(env.work.root, "pack")
    man = json.load(open(os.path.join(pack, "manifest.json")))
    aug = man["augmentation"]
    built = {k: v["kept"] for k, v in aug["build"]["counts"].items()}
    for k in ("aug_cue_hint", "aug_cross_passage", "aug_cross_public", "aug_user_instruction", "aug_nocall_chat",
              "aug_nocall_tr", "aug_runtime_ask", "aug_json_cover"):
        check(f"{k} built", built.get(k, 0) > 0, built)
    check("bad call dropped by the audit", aug["build"]["json_audit"]["by_source"].get("tools_v1", {}).get("code_expression") == 1,
          aug["build"]["json_audit"])
    g = aug["build"]["grounded"]
    check("hint no longer predicts", abs(g["cue_table_after"]["cues"]["hint"]["True"]["delta"]) < 0.1, g["cue_table_after"]["cues"]["hint"])
    ga = aug["grounded_allocation"]
    check("unanswerable share held", ga and abs(ga["unanswerable_share"] - ga["v1_rule_unanswerable_share"]) < 0.05, ga)
    val_kinds = {k for k, v in aug["kinds"].items() if v["val"] > 0}
    check("val holds the kinds", {"cross_passage", "cue_hint"} <= val_kinds, aug["kinds"])
    check("v1 stages reused", not any(os.path.exists(os.path.join(env.store.root, V2_PREFIX, "work/done", f"pool_{k}.json"))
                                      for k in env1.order), "pool markers written to v2")
    res = IP.check_pack(pack, env.tok, quiet=True)
    check("inspect PASS", res == [], res[:4])
    meta = [json.loads(ln) for ln in open(os.path.join(pack, "train-00000.meta.jsonl"))]
    check("meta aug field", any(m.get("aug") == "cross_passage" for m in meta))
    check("identity_default built", built.get("aug_identity_default", 0) > 0, built)
    import gzip as _gz
    ui = [json.loads(ln) for ln in _gz.open(os.path.join(env.work.root, "pool/aug_user_instruction/part-0000.jsonl.gz"), "rt")]
    check("user instruction in user words", ui and all(any(r["messages"][0]["content"].startswith(x) for x, _ in A.USER_INSTRUCTIONS) for r in ui))
    hr = {lab: [r["messages"][0]["content"].endswith(A.SHORT_HINT) for r in ui if A.is_negative(r) == lab] for lab in (True, False)}
    check("user instruction hint on both labels", all(hr[x] for x in hr) and abs(sum(hr[True]) / len(hr[True]) - sum(hr[False]) / len(hr[False])) < 0.35, hr)
    check("no clarify rows", built.get("aug_clarify", 0) == 0, built)
    rf = aug["build"]["refusals"]
    check("varied refusal openers", sum(v for k, v in rf["generated_after"].items() if k.startswith("one sentence:")
                                        and not k.endswith(": Metinde yok.")) > 0, rf)
    check("system_free rows in val", aug["kinds"].get("system_free", {}).get("val", 0) > 0, aug["kinds"].get("system_free"))
    ids = aug["build"]["identity_scan"]
    check("identity scan ran", "rows_dropped" in ids, ids)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", default=HERE, help="session dir holding store.env and hub.env (work/ is made inside)")
    ap.add_argument("--stage", choices=("all", "pools", "aug"), default="all",
                    help="pools: only the source pools; aug (pack v2): stop after the augmentation rows are built")
    ap.add_argument("--redo", default="", help="comma list of stages to rebuild although a marker exists (pack v2: aug); "
                                                 "the per-source scan cache is still reused")
    ap.add_argument("--version", type=int, choices=(1, 2), default=1,
                    help="2: pack v2 at ufakzeka-2/step6/sft_pack_v2/, v1's pools, tokens, eval index and replay reused")
    ap.add_argument("--part", help="i/n: only the sources of part i of n (with --stage pools)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--total-tokens", type=float, default=TOTAL_TOKENS)
    ap.add_argument("--no-upload", action="store_true", help="read the object store but write nothing there")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--bundle", help="write the upload archive and exit")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    if a.bundle:
        bundle(a.bundle)
        return 0
    env = setup(a)
    log("start", VERSION, "workers", env.workers, "total tokens", env.total_tokens)
    return run(env, a.stage, a.part)


if __name__ == "__main__":
    sys.exit(main())
