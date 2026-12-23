"""Build the gold cooldown pack: about 5B tokens for the second cooldown branch,
in the on-disk format `ufakzeka2.train.cpt` already reads (uint16 shards, `.ends.npy`, `index.json` written by
`cpt_pack.mix_rows` and `cpt_pack.write_index`), on the object store under ufakzeka-2/step5/gold_pack_v1/. The branch run points
`cpt.py --data` at ufakzeka-2/step5/gold_pack_v1/data/ and needs no trainer change.

    python -m ufakzeka2.posttrain.gold_pack dry-run --spec configs/gold_pack_v1.json [--store-env F | --records-map M]
    python -m ufakzeka2.posttrain.gold_pack build --spec configs/gold_pack_v1.json --store-env F --work /workspace/gold
    python -m ufakzeka2.posttrain.gold_pack verify --spec configs/gold_pack_v1.json --store-env F
    python -m ufakzeka2.posttrain.gold_pack branch-init --store-env F --run-dir DIR

Spec (configs/gold_pack_v1.json): slots with their share of `total_tokens`, each with sources in priority order. A
source takes what is left of its slot, up to what it can supply; a slot that stays short gives the rest to
`shortfall_to`, which is built last. Source kinds:
- `pack35_docs`: documents cut out of the 35B pack's own shards by their `.ends.npy` (no re-tokenising), selected by
  the first-stage tier code of their Stage 1 row (35B plan keep table, Stage 1 row-group sizes, tier-cut codes) and by whether
  the 35B index used them (`seen`: unseen, seen or any). A document is seen when its shard is in the 35B index and it
  ends inside the used prefix.
- `stage1_rows`: Stage 1 parquet rows by tier-cut code, read from the object store by row group (`gold_store.RangedFile`), with an
  optional seeded band on a per-row hash (so two slots can split one set), optional top-by-score (`cut` files of
  s2-tiercut-map), the 35B filter (`full`: `cptfilter.decide` with the 35B dropped hosts; `mojibake`; `keep35`: the
  35B plan keep rows) and the 35B evaluation-document removal; files in a seeded token-weighted order, taken until the
  source has what it needs.
- `hub_rows`: parquet files of a hub set at the 35B pack's pinned revision, either the files the 35B pack left unused
  or the ones it used, with `where` and optional top-by-score (pass 1 keeps one score array per file on the object store, the
  threshold is global, pass 2 tokenises).
- `gen_maths`: the generated Turkish maths sets (`gold_maths`): rendered, cleaned against the GSM8K test split,
  near-duplicates removed, repeated `repeat` times in the mix.
- `hub_maths`: English worked solutions (OpenMathReasoning, Nemotron-SFT-Math-v4): revisions resolved once and kept
  in work/, rows kept by their own licence field (or the card's, recorded) against an allowed list, solutions of at
  most `max_solution_tokens`, one solution per problem, problem and solution as plain text, the GSM8K test passes; a
  set or file that cannot be read (a gated login) is logged and skipped, and the next source fills.
- `unmapped`: a part of the plan with no data on the object store yet; it supplies nothing and is reported.
A source with `qa_check` is sample-checked first (`has_question_and_answer`); failing, it supplies nothing.
seq, batch, steps and total_tokens come from the control run's newest checkpoint (`control.prefix`, state.json args).
Every maths source also passes the GSM8K test cleaning (`gsm8k: true`); every text source drops exact duplicates
(cpt_pack.doc_key) within the source and the Step 2 evaluation documents (cpt_pack.is_eval).

Resumable: each item (a Stage 1 file, a hub file, a 35B task) uploads its shards, then `done/<source>/<item>.json`;
each source writes `done/<source>.json` once it has what it needs. Items run in a fixed order and a source stops on
measured tokens, so a restart takes the same decisions. the object store: at most 2 connections (`gold_store.Store`), writes only
under the pack prefix. `manifest.json` lists every published file with size, sha256 and ETag; `verify` checks each by
HEAD, never by reading bytes back.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from ..data.build.records import seeded_u64
from ..train import cpt_pack as P
from . import gold_maths as GM
from .gold_store import Store, sha_file

B = 1e9
SHARD_TOKENS = 256 << 20          # an output shard holds at most this many tokens
MARGIN = 1.02                     # a source builds this much over its need, so the mix cut never comes up short
TOP_MARGIN = 1.05                 # top-by thresholds aim this much over the need (later drops come out of it)
BYTES_PER_TOKEN = 3.4             # top-by estimate for rows with no token count (code; the 35B pack measured 3.5)
POOL_MIN = 4000                   # texts per call above which filters and the GSM8K pass use worker processes
_U64 = float(1 << 64)


def log(*a):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(str(x) for x in a), flush=True)


# ---------------------------------------------------------------- spec
def load_spec(path: str) -> dict:
    spec = json.load(open(path, encoding="utf-8"))
    if not spec["out_prefix"].startswith("ufakzeka-2/step5/gold_pack_v1/"):
        raise ValueError("out_prefix must be ufakzeka-2/step5/gold_pack_v1/")
    s = sum(x["share"] for x in spec["slots"])
    if abs(s - 1.0) > 1e-9:
        raise ValueError(f"slot shares add to {s}")
    names = [src["name"] for sl in spec["slots"] for src in sl["sources"]]
    if len(names) != len(set(names)):
        raise ValueError("source names must be unique")
    if spec["shortfall_to"] not in {sl["name"] for sl in spec["slots"]}:
        raise ValueError("shortfall_to names no slot")
    return spec


def build_order(spec: dict) -> list[dict]:
    """Slots in spec order with the shortfall slot last."""
    return [s for s in spec["slots"] if s["name"] != spec["shortfall_to"]] + \
        [s for s in spec["slots"] if s["name"] == spec["shortfall_to"]]


def allocate(spec: dict, avail: dict[str, float]) -> dict:
    """Planned tokens per source from the supply (`avail`: unique tokens per source). A gen_maths source asks for
    repeat x its unique tokens; every other source for what is left of its slot. Shortfalls move to `shortfall_to`."""
    total = float(spec["total_tokens"])
    plan, short = {}, 0.0
    for sl in build_order(spec):
        target = sl["share"] * total + (short if sl["name"] == spec["shortfall_to"] else 0.0)
        left = target
        rows = []
        for src in sl["sources"]:
            a = float(avail.get(src["name"], 0.0))
            rep = int(src.get("repeat", 1))
            want = 0.0 if src["kind"] == "unmapped" else min(left, rep * a, float(src.get("max_tokens", 1e18)))
            want = float(int(max(0.0, want)))
            rows.append({"source": src["name"], "kind": src["kind"], "available": a, "repeat": rep,
                         "tokens": want})
            left -= want
        if sl["name"] != spec["shortfall_to"]:
            short += left
        plan[sl["name"]] = {"target": target, "sources": rows, "short": left}
    return plan


def loader_windows(shards: list[dict], seq: int) -> int:
    return sum(max(0, (int(s["use"]) - 1) // seq) * int(s.get("repeat", 1)) for s in shards)


# ---------------------------------------------------------------- the control run, read from its own checkpoints
def branch_geometry(args: dict) -> dict:
    """From the control run's recorded flags (`args` of a checkpoint's state.json, cpt.py `vars(args)`): the branch
    start step (the last constant-LR step, kept as a milestone), the steps and tokens the branch reads, seq and
    windows per step."""
    if args.get("schedule") != "wsd":
        raise ValueError(f"control run schedule is {args.get('schedule')!r}, a branch needs wsd")
    bt, seq = int(args["batch_tokens"]), int(args["seq"])
    start = int(float(args["decay_start_tokens"]) // bt)
    total = int(float(args["total_tokens"]) // bt)
    return {"start_step": start, "total_steps": total, "steps": total - start, "seq": seq, "batch_tokens": bt,
            "tokens": (total - start) * bt, "windows": (total - start) * (bt // seq)}


def control_args(ls, get_json, prefix: str) -> tuple[str, dict]:
    """(checkpoint name, recorded flags) of the newest complete checkpoint under `prefix` + ckpt/."""
    names = sorted(k.split("/")[-2] for k, _ in ls(prefix + "ckpt/") if k.endswith("/COMPLETE.json"))
    if not names:
        raise FileNotFoundError(f"no complete checkpoint under {prefix}ckpt/")
    st = get_json(prefix + f"ckpt/{names[-1]}/state.json")
    return names[-1], st["args"]


def apply_control(spec: dict, args: dict, source: str) -> dict:
    """The spec's seq, batch and steps from the control run, and total_tokens = what the branch reads x (1 + margin)
    (each shard drops its last partial window, so the pack keeps one epoch)."""
    g = branch_geometry(args)
    spec = dict(spec, seq=g["seq"], batch_tokens=g["batch_tokens"], steps=g["steps"])
    spec["total_tokens"] = float(int(g["tokens"] * (1 + float(spec["control"].get("margin", 0.006)))))
    spec["control_read"] = {"from": source, **g}
    return spec


BOOL_FLAGS = ("grad_ckpt", "no_eval_at_start", "final_hf")


def trainer_cmd(args: dict, overrides: dict) -> list[str]:
    """The cpt.py command line that repeats the recorded flags with `overrides` (data, run dir, prefix, caps)."""
    a = {**args, **overrides}
    out = ["python", "-m", "ufakzeka2.train.cpt"]
    for k in sorted(a):
        v = a[k]
        if k in BOOL_FLAGS or isinstance(v, bool):
            if v:
                out.append("--" + k.replace("_", "-"))
            continue
        if v is None or v == "":
            continue
        out += ["--" + k.replace("_", "-"), repr(v) if isinstance(v, float) else str(v)]
    return out


# ---------------------------------------------------------------- inputs read from the object store (or local copies for a dry run)
class Records:
    """Small JSON inputs by object-store key: from the store, or from local copies (`records_map`: key -> path)."""

    def __init__(self, store: Store | None, records_map: dict | None = None):
        self.store, self.map = store, records_map or {}
        self._cache: dict = {}

    def json(self, key: str):
        if key not in self._cache:
            if key in self.map:
                self._cache[key] = json.load(open(self.map[key], encoding="utf-8"))
            elif self.store is not None:
                self._cache[key] = self.store.get_json(key)
            else:
                self._cache[key] = None
        return self._cache[key]


def stem(name: str) -> str:
    return os.path.basename(name).split(".")[0][:80]


def stage1_source(key: str) -> str:
    return key.split("/")[4]


class Pack35:
    """The 35B pack: its index (which shard prefixes were used), task list and per-task records."""

    def __init__(self, rec: Records, prefix: str):
        self.rec, self.prefix = rec, prefix
        self.index = rec.json(prefix + "data/index.json")
        self.tasks = rec.json(prefix + "tasks.json")
        self.report = rec.json(prefix + "report.json")
        if not (self.index and self.tasks):
            raise FileNotFoundError(f"35B pack index or task list missing under {prefix}")
        self.used = {s["path"]: int(s["use"]) for s in self.index["shards"]}

    def pack_tasks(self, source: str) -> list[dict]:
        return [t for t in self.tasks["tasks"] if t.get("source") == source and t["kind"] in ("pack_tr", "pack_hub")]

    def hub(self, source: str) -> dict:
        return self.tasks["hub"][source]

    def hub_files(self, source: str) -> list[str]:
        return [f for t in self.pack_tasks(source) for f in (t.get("files") or [t["file"]])]

    def stage1_keys(self) -> set[str]:
        return {t["key"] for t in self.tasks["tasks"] if t["kind"] == "pack_tr"}

    def done(self, task_id: str) -> dict:
        d = self.rec.json(self.prefix + f"done/{task_id}.json")
        if not d:
            raise FileNotFoundError(f"35B done record {task_id}")
        return d["result"]

    def task_split(self, task: dict) -> tuple[int, int]:
        """(tokens of the task's shards, tokens the 35B index used of them), from the report and the index; a shard
        path is <source>/<stem of its input file>_rg<first>-<last>.bin (cpt_pack.file_jobs)."""
        total = int(self.report["tasks"][task["id"]]["tokens"]) if self.report else 0
        inputs = [task["key"]] if task["kind"] == "pack_tr" else (task.get("files") or [task["file"]])
        heads = tuple(f"{task['source']}/{stem(x)}_rg" for x in inputs)
        used = sum(u for p, u in self.used.items() if p.startswith(heads))
        return total, used


class Tiers:
    """The first-stage tier cut: one code per Stage 1 row, per file (`tiercut.json` and its `.npy` files)."""

    def __init__(self, rec: Records, key: str):
        self.key = key
        self.base = key.rsplit("/", 1)[0] + "/"
        t = rec.json(key)
        if not t:
            raise FileNotFoundError(key)
        self.codes = t["codes"]
        self.tpw = float(t.get("tokens_per_word", 1.767))
        self.files = {m["stage1_key"]: m for m in t["manifests"]}

    def code(self, tier: str) -> int:
        return int(self.codes[tier])

    def npy_key(self, stage1_key: str) -> str:
        rel = self.files[stage1_key]["tiers"]
        return self.base + rel[len("tiercut/"):]

    def of(self, sources: list[str], tier: str) -> list[tuple[str, int]]:
        """(stage1 key, estimated tokens of that tier) for the files of these Stage 1 sources holding the tier."""
        out = [(k, int(m["tokens"].get(tier, 0))) for k, m in self.files.items() if stage1_source(k) in sources]
        return sorted([x for x in out if x[1] > 0])


def safe_name(item_id: str) -> str:
    """`stage1.driver.safe_name`, repeated here so the session needs no driver code (a test keeps the two equal)."""
    import hashlib
    return hashlib.sha256(item_id.encode()).hexdigest()[:20] + "_" + "".join(
        c if c.isalnum() or c in "._-" else "_" for c in item_id)[-80:]


def cut_key(stage1_key: str) -> str:
    """The s2-tiercut-map `.cut.parquet` of a Stage 1 file (safe_name of the item id, the key under stage1/)."""
    return "ufakzeka-2/stage1/s2-tiercut-map/cut/" + safe_name(stage1_key[len("ufakzeka-2/stage1/"):]) + ".cut.parquet"


def weighted_order(seed: str, name: str, items: list[tuple[str, float]]) -> list[str]:
    """A seeded order in which an item comes early in proportion to its weight (Efraimidis and Spirakis)."""
    def k(it):
        u = (seeded_u64(seed, "order", name, it[0]) + 0.5) / _U64
        return -math.log(u) / max(it[1], 1.0)
    return [it[0] for it in sorted(items, key=lambda it: (k(it), it[0]))]


# ---------------------------------------------------------------- the dry run
def estimates(spec: dict, rec: Records) -> tuple[dict, dict]:
    """(unique tokens per source, a note per source), from manifests and records only."""
    p35 = Pack35(rec, spec["pack35"])
    tiers = Tiers(rec, spec["tiercut"])
    avail, notes = {}, {}
    for sl in spec["slots"]:
        for src in sl["sources"]:
            n, kind = src["name"], src["kind"]
            if kind == "unmapped":
                avail[n], notes[n] = 0.0, "UNMAPPED: " + src.get("note", "")
            elif kind == "pack35_docs":
                tot = 0.0
                for t in p35.pack_tasks(src["pack_source"]):
                    allt, used = p35.task_split(t)
                    frac = {"unseen": (allt - used), "seen": used, "any": allt}[src.get("seen", "any")] / max(1, allt)
                    if src.get("tier"):
                        tot += tiers.files.get(t["key"], {"tokens": {}})["tokens"].get(src["tier"], 0) * frac
                    else:
                        tot += allt * frac
                avail[n] = tot
                notes[n] = ("tier-cut tokens [est, words x %.3f] x unseen share by shard" % tiers.tpw
                            if src.get("tier") else "measured 35B shard tokens")
            elif kind == "stage1_rows":
                files = tiers.of(src["stage1_sources"], src["tier"])
                if src.get("exclude_pack35_files"):
                    files = [f for f in files if f[0] not in p35.stage1_keys()]
                lo, hi = src.get("band", [0.0, 1.0])
                avail[n] = sum(t for _, t in files) * (hi - lo)
                notes[n] = f"{len(files)} Stage 1 files, tier-cut tokens [est] x band {hi - lo:.2f}" + \
                    ("; the top by score is taken" if src.get("top_by") else "")
            elif kind == "hub_rows":
                fsrc = src["files"]["from_pack35"]
                ts = p35.pack_tasks(fsrc)
                used_files = p35.hub_files(fsrc)
                per = sum(int(p35.report["tasks"][t["id"]]["tokens"]) for t in ts) / max(1, len(used_files))
                nf = len(used_files) if src["files"]["use"] == "used" else \
                    int(src["files"]["total_files"]) - len(used_files)
                avail[n] = per * nf
                notes[n] = f"{nf} files x {per / 1e6:.0f}M tokens a file measured by the 35B pack [est]" + \
                    ("; the top by score is taken" if src.get("top_by") else "")
            elif kind == "gen_maths":
                rows, shards, read = 0, 0, 0
                for pre in src["prefixes"]:
                    m = rec.json(pre + "manifest.json")
                    if m:
                        read += 1
                        rows += int(m.get("rows_kept") or 0)
                        shards += int(m.get("shards_data") or 0)
                tpr = float(src.get("tokens_per_row_est", 170.0))
                if read:
                    avail[n] = rows * tpr
                    notes[n] = (f"manifests: {rows} rows in {shards} shards x {tpr:.0f} tokens a row [est], before "
                                "cleaning; the build takes the shards present then")
                else:
                    avail[n] = float(src.get("plan_unique_tokens", 1e8))
                    notes[n] = "no manifest read; the plan's figure [est]"
            elif kind == "hub_maths":
                avail[n] = float(src.get("est_available_tokens", 0.0))
                notes[n] = ("supply not read before the build (hub); " + ", ".join(s["repo"] for s in src["sets"]) +
                            f"; solutions of at most {src['max_solution_tokens']} tokens, licence by row or card")
            else:
                raise ValueError(kind)
    return avail, notes


def dry_run(spec: dict, rec: Records) -> dict:
    if rec.store is not None and spec.get("control"):
        name, args = control_args(rec.store.ls, rec.json, spec["control"]["prefix"])
        spec = apply_control(spec, args, f"{spec['control']['prefix']}ckpt/{name}/state.json")
        print("control run:", json.dumps(spec["control_read"]))
    else:
        print("control run not read (no object store): seq, batch, steps and total_tokens are the spec's own values")
    avail, notes = estimates(spec, rec)
    plan = allocate(spec, avail)
    total = 0.0
    print(f"{'slot':<14}{'source':<22}{'target B':>9}{'avail B':>9}{'rep':>4}{'planned B':>10}  note")
    for sl in spec["slots"]:
        p = plan[sl["name"]]
        for i, r in enumerate(p["sources"]):
            tgt = f"{p['target'] / B:>9.3f}" if i == 0 else " " * 9
            print(f"{sl['name'] if i == 0 else '':<14}{r['source']:<22}{tgt}{r['available'] / B:>9.3f}"
                  f"{r['repeat']:>4}{r['tokens'] / B:>10.3f}  {notes[r['source']]}")
            total += r["tokens"]
        if p["short"] > 1:
            print(f"{'':<14}{'(short)':<22}{'':>9}{'':>9}{'':>4}{p['short'] / B:>10.3f}  "
                  + ("moved to " + spec["shortfall_to"] if sl["name"] != spec["shortfall_to"] else "pack shrinks"))
    need = spec["steps"] * spec["batch_tokens"]
    print(f"planned total {total / B:.3f}B; the branch reads {need / B:.3f}B ({spec['steps']} steps), "
          f"margin {(total - need) / B:.3f}B")
    return {"plan": plan, "avail": avail, "notes": notes, "total": total}


# ---------------------------------------------------------------- shared build helpers
def _encode(tok, eot: int, texts: list[str]) -> tuple[list[np.ndarray], int]:
    """Each text as uint16 ids followed by <|endoftext|>; texts whose ids already hold it are dropped (counted)."""
    out, bad = [], 0
    for k in range(0, len(texts), 2000):
        for e in tok.encode_batch(texts[k:k + 2000], add_special_tokens=False):
            if eot in e.ids:
                bad += 1
                continue
            out.append(np.asarray(e.ids + [eot], dtype=np.uint16))
    return out, bad


_W: dict = {}


def _winit(kind: str, arg):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if kind == "gsm8k":
        _W["idx"] = GM.Gsm8kIndex(arg)
    else:
        _W["dropped"] = frozenset(arg or ())


def _wdoc(text: str):
    return _W["idx"].check_doc(text)


def _wdecide(xh):
    from ..data.build import cptfilter as F
    return F.decide(xh[0], xh[1], _W["dropped"])


def _pool_map(kind: str, arg, fn, xs: list, local):
    if len(xs) < POOL_MIN:
        return [local(x) for x in xs]
    with ProcessPoolExecutor(os.cpu_count(), mp_context=get_context("spawn"), initializer=_winit,
                             initargs=(kind, arg)) as ex:
        return list(ex.map(fn, xs, chunksize=256))


class Ctx:
    def __init__(self, spec: dict, store: Store, work: str):
        self.spec, self.store, self.work = spec, store, work
        self.out = spec["out_prefix"]
        self.rec = Records(store)
        self.p35 = Pack35(self.rec, spec["pack35"])
        self.tiers = Tiers(self.rec, spec["tiercut"])
        self._tok = self._eval = self._gsm = self._hosts = None
        self._keys: dict = {}
        os.makedirs(work, exist_ok=True)

    def fetch(self, key: str) -> str:
        """A the object store object at a local path named by its key (so a size match can never stand for another object)."""
        p = os.path.join(self.work, "in", key.replace("/", "__"))
        self.store.get(key, p)
        return p

    # lazily loaded inputs
    def tok(self):
        if self._tok is None:
            from tokenizers import Tokenizer
            p = os.path.join(self.work, "tok", "tokenizer.json")
            self.store.get(self.spec["tokenizer"], p)
            t = Tokenizer.from_file(p)
            eot = t.token_to_id("<|endoftext|>")
            if eot is None or t.get_vocab_size() > 65536:
                raise ValueError("tokenizer needs <|endoftext|> and at most 65,536 ids")
            self._tok = (t, eot)
        return self._tok

    def eval_keys(self) -> frozenset:
        if self._eval is None:
            paths = []
            for k in self.spec["eval_jsonl"]:
                p = os.path.join(self.work, "eval", os.path.basename(k))
                self.store.get(k, p)
                paths.append(p)
            self._eval = frozenset(P.load_eval_keys(paths))
        return self._eval

    def dropped_hosts(self) -> list[str]:
        if self._hosts is None:
            self._hosts = self.rec.json(self.spec["pack35"] + "plan/dropped_hosts.json") or []
        return self._hosts

    def gsm8k_items(self) -> list:
        """(set id, language, question, answer) of every GSM8K test copy in the spec; fetched from the hub once and
        kept under work/ on the object store with the revisions read, so every later session uses the same items."""
        if self._gsm is None:
            rel = "work/gsm8k_test.json"
            d = self.store.get_json(self.out + rel)
            if d is None:
                d = fetch_gsm8k(self.spec["gsm8k_test"], os.path.join(self.work, "hub"))
                self.store.put_json(d, rel)
            self._gsm = [tuple(x) for x in d["items"]]
            log("GSM8K test items", len(self._gsm), json.dumps(d["sources"]))
        return self._gsm

    def gsm8k_docs(self, texts: list[str]) -> list:
        items = self.gsm8k_items()
        if not hasattr(self, "_gidx"):
            self._gidx = GM.Gsm8kIndex(items)
        return _pool_map("gsm8k", items, _wdoc, texts, self._gidx.check_doc)

    # done markers
    def done(self, rel: str):
        return self.store.get_json(self.out + "done/" + rel)

    def mark(self, rel: str, obj: dict):
        self.store.put_json(obj, "done/" + rel)

    # output shards
    def emit(self, source: str, domain: str, item: str, docs: list[np.ndarray], nbytes: int) -> list[dict]:
        """Write the documents as shards of at most SHARD_TOKENS tokens under data/<source>/, upload each (.bin,
        .ends.npy, record) and return the records (path relative to data/)."""
        recs, cur, n = [], [], 0
        groups = []
        for d in docs:
            if cur and n + len(d) > SHARD_TOKENS:
                groups.append(cur)
                cur, n = [], 0
            cur.append(d)
            n += len(d)
        if cur:
            groups.append(cur)
        tot_tok = max(1, sum(len(d) for d in docs))
        for g, grp in enumerate(groups):
            rel = f"{source}/{item}-{g:03d}.bin"
            loc = os.path.join(self.work, "out", rel)
            os.makedirs(os.path.dirname(loc), exist_ok=True)
            ids = np.concatenate(grp)
            ids.tofile(loc + ".tmp")
            os.replace(loc + ".tmp", loc)
            ends = np.cumsum([len(d) for d in grp], dtype=np.int64)
            np.save(loc + ".ends.npy", ends)
            sha = sha_file(loc)
            ends_sha = sha_file(loc + ".ends.npy")
            self.store.put(loc, "data/" + rel, sha)
            self.store.put(loc + ".ends.npy", "data/" + rel + ".ends.npy", ends_sha)
            rec = {"path": rel, "tokens": int(len(ids)), "docs": len(grp),
                   "bytes": int(nbytes * len(ids) / tot_tok), "sha256": sha, "source": source, "domain": domain,
                   "bin_size": os.path.getsize(loc), "ends_size": os.path.getsize(loc + ".ends.npy"),
                   "ends_sha256": ends_sha}
            self.store.put_json(rec, "data/" + rel + ".json")
            os.remove(loc)  # the .ends.npy stays for the mix cut
            recs.append(rec)
        return recs

    def item(self, src: dict, item: str, fn) -> dict:
        """Run one item unless its done marker exists; fn() -> (docs, nbytes, stats)."""
        rel = f"{src['name']}/{item}.json"
        d = self.done(rel)
        if d is not None:
            return d
        t0 = time.time()
        docs, nbytes, stats = fn()
        recs = self.emit(src["name"], src["domain"], item, docs, nbytes) if docs else []
        d = {"item": item, "records": recs, "tokens": sum(r["tokens"] for r in recs), "stats": stats,
             "seconds": round(time.time() - t0, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.mark(rel, d)
        log("ITEM", src["name"], item, d["tokens"], "tokens", json.dumps(stats)[:300])
        return d

    def seen_keys(self, src: dict, before: list[str]) -> set:
        """Exact-duplicate keys of the items of this source already done (kept on the object store per item, cached here); the
        caller's clean pass adds the new item's keys to the same set."""
        ks, loaded = self._keys.setdefault(src["name"], (set(), set()))
        for it in before:
            if it in loaded:
                continue
            p = os.path.join(self.work, "keys", src["name"], it + ".npy")
            try:
                self.store.get(self.out + f"work/keys/{src['name']}/{it}.npy", p)
                ks.update(np.load(p).tolist())
            except FileNotFoundError:
                pass
            loaded.add(it)
        return ks

    def put_keys(self, src: dict, item: str, keys: list[int]):
        p = os.path.join(self.work, "keys", src["name"], item + ".npy")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        np.save(p, np.asarray(sorted(keys), dtype=np.uint64))
        self.store.put(p, f"work/keys/{src['name']}/{item}.npy")
        self._keys.setdefault(src["name"], (set(), set()))[1].add(item)

    def clean_texts(self, src: dict, texts: list[str], hosts: list | None, stats: dict, seen: set,
                    keys35: list | None = None) -> list[str]:
        """The 35B filter, evaluation documents, exact duplicates and (maths) the GSM8K test pass, in that order."""
        from ..data.build import cptfilter as F
        mode = src.get("filter", "none")
        out = []
        if mode == "full":
            dropped = self.dropped_hosts()
            res = _pool_map("decide", dropped, _wdecide, list(zip(texts, hosts or [None] * len(texts))),
                            lambda xh: F.decide(xh[0], xh[1], frozenset(dropped)))
        elif mode == "mojibake":
            res = [F.mojibake(x) for x in texts]
        elif mode == "keep35":
            res = []
            for x, (rep, k) in zip(texts, keys35):
                if rep:
                    v, x = F.mojibake(x)
                    if v != F.REPAIRED:
                        raise RuntimeError("35B repair verdict changed")
                if P.doc_key(x) != k:
                    raise RuntimeError("Stage 1 row differs from the 35B plan key (misaligned rows)")
                res.append(("ok", x))
        else:
            res = [("ok", x) for x in texts]
        for v, x in res:
            if v not in ("ok", "repaired"):
                stats[v] = stats.get(v, 0) + 1
                continue
            if P.is_eval(x, self.eval_keys()):
                stats["eval_doc"] = stats.get("eval_doc", 0) + 1
                continue
            k = P.doc_key(x)
            if k in seen:
                stats["exact_dup"] = stats.get("exact_dup", 0) + 1
                continue
            seen.add(k)
            out.append(x)
        if src.get("gsm8k") and out:
            hits = self.gsm8k_docs(out)
            for h in hits:
                if h:
                    stats[h] = stats.get(h, 0) + 1
            out = [x for x, h in zip(out, hits) if not h]
        return out


# ---------------------------------------------------------------- kind: pack35_docs
def stage1_offsets(store: Store, key: str) -> np.ndarray:
    import pyarrow.parquet as pq
    md = pq.ParquetFile(store.open(key)).metadata
    return np.concatenate([[0], np.cumsum([md.row_group(i).num_rows for i in range(md.num_row_groups)])])


def select_docs(ends: np.ndarray, use: int | None, mode: str) -> np.ndarray:
    """Mask of the documents of one 35B shard by seen state: seen means the shard is in the 35B index and the
    document ends inside its used prefix (the mix cut at a document boundary)."""
    seen = np.zeros(len(ends), bool) if use is None else ends <= use
    return {"unseen": ~seen, "seen": seen, "any": np.ones(len(ends), bool)}[mode]


def slice_docs(ids: np.ndarray, ends: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    starts = np.concatenate([[0], ends[:-1]])
    return [ids[a:b] for a, b, m in zip(starts, ends, mask) if m]


def run_pack35(ctx: Ctx, src: dict, want: float) -> float:
    import pyarrow.parquet as pq
    p35, st = ctx.p35, ctx.store
    tasks = p35.pack_tasks(src["pack_source"])
    produced = 0.0
    for t in tasks:
        if produced >= want * MARGIN:
            break
        item = stem(t.get("key") or t["id"])

        def fn(t=t):
            stats = {"docs_in": 0, "selected": 0, "shards_skipped_seen": 0}
            res = p35.done(t["id"])
            keep = codes = off = None
            if src.get("tier"):
                keep = pq.read_table(ctx.fetch(p35.prefix + f"plan/keep/{t['source']}/{stem(t['key'])}.parquet"))
                codes = np.load(ctx.fetch(ctx.tiers.npy_key(t["key"])))
                off = stage1_offsets(st, t["key"])
                k_rg, k_idx = keep.column("rg").to_numpy(), keep.column("idx").to_numpy()
            docs, texts_tok = [], 0
            for r in sorted(res["shards"], key=lambda r: r["path"]):
                use = p35.used.get(r["path"])
                if src["seen"] == "unseen" and use is not None and use >= int(r["tokens"]):
                    stats["shards_skipped_seen"] += 1
                    continue
                if src["seen"] == "seen" and use is None:
                    continue
                ends = np.load(ctx.fetch(p35.prefix + f"data/{r['path']}.ends.npy"))
                if len(ends) != int(r["docs"]) or int(ends[-1]) != int(r["tokens"]):
                    raise RuntimeError(f"{r['path']}: ends do not match the 35B record")
                mask = select_docs(ends, use, src["seen"])
                if keep is not None:
                    m = np.isin(k_rg, r["row_groups"])
                    if int(m.sum()) != len(ends):
                        raise RuntimeError(f"{r['path']}: {int(m.sum())} keep rows against {len(ends)} documents")
                    pos = off[k_rg[m]] + k_idx[m]
                    mask &= codes[pos] == ctx.tiers.code(src["tier"])
                stats["docs_in"] += len(ends)
                if not mask.any():
                    continue
                bp = ctx.fetch(p35.prefix + f"data/{r['path']}")
                ids = np.fromfile(bp, dtype=np.uint16)
                part = slice_docs(ids, ends, mask)
                os.remove(bp)
                if src.get("gsm8k"):
                    tok, eot = ctx.tok()
                    texts = tok.decode_batch([d[:-1].tolist() for d in part])
                    hits = ctx.gsm8k_docs(texts)
                    for h in hits:
                        if h:
                            stats[h] = stats.get(h, 0) + 1
                    part = [d for d, h in zip(part, hits) if not h]
                stats["selected"] += len(part)
                texts_tok += sum(len(d) for d in part)
                docs += part
            all_b = sum(int(r.get("bytes", 0)) for r in res["shards"])
            all_t = sum(int(r["tokens"]) for r in res["shards"])
            return docs, int(texts_tok * all_b / max(1, all_t)), stats
        d = ctx.item(src, item, fn)
        produced += d["tokens"]
    return produced


# ---------------------------------------------------------------- kind: stage1_rows
def band_mask(seed: str, key: str, n: int, lo: float, hi: float) -> np.ndarray:
    """Rows whose seeded hash of (file, position) falls in [lo, hi): two slots with disjoint bands never share a row."""
    if lo <= 0.0 and hi >= 1.0:
        return np.ones(n, bool)
    u = np.fromiter(((seeded_u64(seed, "band", key, str(i)) + 0.5) / _U64 for i in range(n)), np.float64, n)
    return (u >= lo) & (u < hi)


def read_rows(store: Store, key: str, pos: np.ndarray, cols: list[str]) -> dict:
    """The given columns of the rows at sorted positions `pos` of a Stage 1 file, reading only their row groups."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(store.open(key))
    md = f.metadata
    off = np.concatenate([[0], np.cumsum([md.row_group(i).num_rows for i in range(md.num_row_groups)])])
    rg_of = np.searchsorted(off, pos, side="right") - 1
    out = {c: [] for c in cols}
    for rg in np.unique(rg_of):
        tab = f.read_row_group(int(rg), columns=cols)
        local = (pos[rg_of == rg] - off[rg]).tolist()
        for c in cols:
            col = tab.column(c).to_pylist()
            out[c] += [col[i] for i in local]
    return out


def stage1_selection(ctx: Ctx, src: dict, key: str, thr: float | None) -> tuple[np.ndarray, list | None]:
    """Sorted positions of the rows this source takes from one Stage 1 file, and the 35B keep (repaired, key) pairs
    for `filter: keep35`."""
    st = ctx.store
    codes = np.load(ctx.fetch(ctx.tiers.npy_key(key)))
    sel = codes == ctx.tiers.code(src["tier"])
    lo, hi = src.get("band", [0.0, 1.0])
    sel &= band_mask(ctx.spec["seed"], key, len(codes), lo, hi)
    if thr is not None:
        sc = cut_scores(ctx, key, len(codes))[0]
        sel &= sc >= thr
    keys35 = None
    if src.get("filter") == "keep35":
        import pyarrow.parquet as pq
        keep = pq.read_table(ctx.fetch(ctx.p35.prefix + f"plan/keep/{src['keep_source']}/{stem(key)}.parquet"))
        off = stage1_offsets(st, key)
        kpos = off[keep.column("rg").to_numpy()] + keep.column("idx").to_numpy()
        m = sel[kpos]
        order = np.argsort(kpos[m], kind="stable")
        pos = kpos[m][order]
        keys35 = list(zip(keep.column("repaired").to_numpy()[m][order].tolist(),
                          keep.column("key").to_numpy()[m][order].tolist()))
        return pos, keys35
    return np.flatnonzero(sel), keys35


def cut_scores(ctx: Ctx, key: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(score, estimated tokens) per Stage 1 row from its s2-tiercut-map cut file (NaN scores rank last)."""
    import pyarrow.parquet as pq
    t = pq.read_table(ctx.fetch(cut_key(key)), columns=["pos", "score", "words"])
    if t.num_rows != n or not np.array_equal(t.column("pos").to_numpy(), np.arange(n)):
        raise RuntimeError(f"cut file of {key} does not align with its tier codes")
    sc = np.nan_to_num(t.column("score").to_numpy().astype(np.float64), nan=-np.inf)
    return sc, np.rint(t.column("words").to_numpy() * ctx.tiers.tpw)


def top_threshold(scores: np.ndarray, tokens: np.ndarray, need: float) -> float:
    """The score at which the rows scoring at least it first hold `need` tokens (-inf when all rows are needed)."""
    if len(scores) == 0:
        return -np.inf
    o = np.argsort(-scores, kind="stable")
    c = np.cumsum(tokens[o])
    i = int(np.searchsorted(c, need))
    return float(scores[o[min(i, len(o) - 1)]]) if i < len(o) else -np.inf


def run_stage1(ctx: Ctx, src: dict, want: float) -> float:
    files = ctx.tiers.of(src["stage1_sources"], src["tier"])
    if src.get("exclude_pack35_files"):
        files = [f for f in files if f[0] not in ctx.p35.stage1_keys()]
    lo, hi = src.get("band", [0.0, 1.0])
    thr = None
    order = weighted_order(ctx.spec["seed"], src["name"], [(k, t * (hi - lo)) for k, t in files])
    if src.get("top_by"):
        # pass 1 over the small cut files: one global score threshold, then the files holding the most selected
        # tokens first, so the source stops after the fewest Stage 1 reads
        state = ctx.done(f"{src['name']}/_threshold.json")
        if state is None:
            sc_all, tk_all = [], []
            for k, _ in files:
                codes = np.load(ctx.fetch(ctx.tiers.npy_key(k)))
                m = (codes == ctx.tiers.code(src["tier"])) & band_mask(ctx.spec["seed"], k, len(codes), lo, hi)
                sc, tk = cut_scores(ctx, k, len(codes))
                sc_all.append(sc[m])
                tk_all.append(tk[m])
            thr = top_threshold(np.concatenate(sc_all), np.concatenate(tk_all), want * TOP_MARGIN)
            per = {k: float(t[s >= thr].sum()) for (k, _), s, t in zip(files, sc_all, tk_all)}
            state = {"threshold": thr, "rows": int(sum(len(s) for s in sc_all)), "need": want * TOP_MARGIN,
                     "order": sorted((k for k in per if per[k] > 0), key=lambda k: (-per[k], k)),
                     "selected_tokens_est": per}
            ctx.mark(f"{src['name']}/_threshold.json", state)
        thr, order = state["threshold"], state["order"]
        log("TOP", src["name"], "threshold", thr)
    produced, before = 0.0, []
    for key in order:
        if produced >= want * MARGIN:
            break
        item = stem(key)

        def fn(key=key):
            stats = {}
            pos, keys35 = stage1_selection(ctx, src, key, thr)
            stats["rows_selected"] = int(len(pos))
            if not len(pos):
                return [], 0, stats
            cols = ["text"] + (["host"] if src.get("filter") == "full" else [])
            got = read_rows(ctx.store, key, pos, cols)
            texts = [x or "" for x in got["text"]]
            seen = ctx.seen_keys(src, before)
            kept = ctx.clean_texts(src, texts, got.get("host"), stats, seen, keys35)
            ctx.put_keys(src, item, [P.doc_key(x) for x in kept])
            tok, eot = ctx.tok()
            docs, bad = _encode(tok, eot, kept)
            if bad:
                stats["eot_inside"] = bad
            return docs, sum(len(x.encode("utf-8")) for x in kept), stats
        d = ctx.item(src, item, fn)
        produced += d["tokens"]
        before.append(item)
    return produced


# ---------------------------------------------------------------- kind: hub_rows
def hub_listing(repo: str, revision: str, path: str) -> list[str]:
    from huggingface_hub import HfApi
    fl = HfApi().list_repo_tree(repo, path_in_repo=path, repo_type="dataset", revision=revision, recursive=True)
    return sorted(x.path for x in fl if hasattr(x, "size") and x.path.endswith(".parquet"))


def hub_get(ctx: Ctx, h: dict, f: str) -> str:
    from huggingface_hub import hf_hub_download
    from .gold_store import retry
    return retry(lambda: hf_hub_download(h["repo"], f, repo_type="dataset", revision=h["revision"],
                                         local_dir=os.path.join(ctx.work, "hub")), f"hub {f}")


def hub_rows_of(ctx: Ctx, src: dict, loc: str, extra: tuple) -> tuple[list, dict]:
    """(texts of the `where` rows, their other columns) of one hub file, row group by row group."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(loc)
    texts, cols = [], {c: [] for c in extra}
    for rg in range(f.num_row_groups):
        tx, sel, t = P._read_rg(f, rg, src["text_column"], src.get("where"), extra)
        for i, s in enumerate(sel):
            if s:
                texts.append(tx[i])
                for c in extra:
                    cols[c].append(t[c][i])
    return texts, cols


def run_hub(ctx: Ctx, src: dict, want: float) -> float:
    fsrc = src["files"]["from_pack35"]
    h = dict(ctx.p35.hub(fsrc))
    used = ctx.p35.hub_files(fsrc)
    if src["files"]["use"] == "used":
        files = used
    else:
        lst = ctx.done(f"{src['name']}/_listing.json")
        if lst is None:
            lst = {"files": hub_listing(h["repo"], h["revision"], h["path"])}
            ctx.mark(f"{src['name']}/_listing.json", lst)
        files = [f for f in lst["files"] if f not in set(used)]
    top = src.get("top_by")
    thr = None
    if top:
        extra = (top["column"],) + ((top["tokens_column"],) if top.get("tokens_column") else ())
        state = ctx.done(f"{src['name']}/_threshold.json")
        if state is None:
            sc_all, tk_all = [], []
            for f in files:
                rel = f"work/scores/{src['name']}/{stem(f)}.npz"
                p = os.path.join(ctx.work, "scores", src["name"], stem(f) + ".npz")
                if ctx.store.head(ctx.out + rel) is None:
                    loc = hub_get(ctx, h, f)
                    texts, cols = hub_rows_of(ctx, src, loc, extra)
                    sc = np.asarray([np.nan if v is None else float(v) for v in cols[top["column"]]], np.float64)
                    tk = (np.asarray(cols[top["tokens_column"]], np.float64) if top.get("tokens_column") else
                          np.asarray([len(x.encode("utf-8")) / BYTES_PER_TOKEN for x in texts], np.float64))
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    np.savez(p, score=sc, tokens=tk)
                    ctx.store.put(p, rel)
                else:
                    ctx.store.get(ctx.out + rel, p)
                z = np.load(p)
                sc_all.append(np.nan_to_num(z["score"], nan=-np.inf))
                tk_all.append(z["tokens"])
            sc_all, tk_all = np.concatenate(sc_all), np.concatenate(tk_all)
            state = {"threshold": top_threshold(sc_all, tk_all, want * TOP_MARGIN), "rows": int(len(sc_all)),
                     "need": want * TOP_MARGIN, "files": len(files)}
            ctx.mark(f"{src['name']}/_threshold.json", state)
        thr = state["threshold"]
        log("TOP", src["name"], "threshold", thr)
    produced, before = 0.0, []
    for f in files:
        if not top and produced >= want * MARGIN:
            break
        item = stem(f)

        def fn(f=f):
            stats = {}
            loc = hub_get(ctx, h, f)
            extra = (top["column"],) if top else ()
            texts, cols = hub_rows_of(ctx, src, loc, extra)
            stats["rows_where"] = len(texts)
            if top:
                sc = np.nan_to_num(np.asarray([np.nan if v is None else float(v) for v in cols[top["column"]]],
                                              np.float64), nan=-np.inf)
                texts = [x for x, s in zip(texts, sc) if s >= thr]
                stats["rows_top"] = len(texts)
            seen = ctx.seen_keys(src, before)
            kept = ctx.clean_texts(src, texts, None, stats, seen)
            ctx.put_keys(src, item, [P.doc_key(x) for x in kept])
            tok, eot = ctx.tok()
            docs, bad = _encode(tok, eot, kept)
            if bad:
                stats["eot_inside"] = bad
            os.remove(loc)
            return docs, sum(len(x.encode("utf-8")) for x in kept), stats
        d = ctx.item(src, item, fn)
        produced += d["tokens"]
        before.append(item)
    return produced


# ---------------------------------------------------------------- the question-and-answer sample check
_QLINE = re.compile(r"^\s*(soru|question|q)\s*\d*\s*[:.)]", re.I)
_ALINE = re.compile(r"^\s*(cevap|yanıt|answer|a)\s*\d*\s*[:.)]", re.I)


def has_question_and_answer(text: str) -> bool:
    """A question (a line ending in "?" or marked Soru/Question/Q) with an answer: a line marked Cevap/Yanıt/Answer/A,
    or a non-question line of at least three words right after a question line. A list of questions with nothing
    after them fails."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    isq = [ln.endswith("?") or bool(_QLINE.match(ln)) for ln in lines]
    if not any(isq):
        return False
    if any(_ALINE.match(ln) for ln in lines):
        return True
    return any(q and not isq[i + 1] and len(lines[i + 1].split()) >= 3 for i, q in enumerate(isq[:-1]))


def qa_check(ctx: Ctx, src: dict) -> dict:
    """Sample rows of a stage1_rows source (seeded files, the rows this source would take) and the share holding both
    a question and an answer; passed when the share reaches `min_share`. Kept in done/<source>/_qa_check.json."""
    rel = f"{src['name']}/_qa_check.json"
    d = ctx.done(rel)
    if d is not None:
        return d
    cfg = src["qa_check"]
    files = ctx.tiers.of(src["stage1_sources"], src["tier"])
    order = weighted_order(ctx.spec["seed"], src["name"] + "-qa", [(k, 1.0) for k, _ in files])
    texts = []
    per = max(1, int(cfg.get("rows", 200)) // int(cfg.get("files", 4)))
    for key in order[:int(cfg.get("files", 4))]:
        pos, _ = stage1_selection(ctx, src, key, None)
        texts += [x or "" for x in read_rows(ctx.store, key, pos[:per], ["text"])["text"]]
    ok = [has_question_and_answer(x) for x in texts]
    share = sum(ok) / max(1, len(ok))
    d = {"rows": len(texts), "with_question_and_answer": int(sum(ok)), "share": round(share, 4),
         "min_share": cfg.get("min_share", 0.8), "passed": bool(texts) and share >= cfg.get("min_share", 0.8),
         "samples": [x[-600:] for x in texts[:5]], "failing_samples": [x[-600:] for x, o in zip(texts, ok) if not o][:5]}
    ctx.mark(rel, d)
    log("QA_CHECK", src["name"], "passed" if d["passed"] else "FAILED: slot dropped, tokens to " +
        ctx.spec["shortfall_to"], d["share"], "of", d["rows"])
    return d


# ---------------------------------------------------------------- kind: hub_maths (English worked solutions)
def licence_norm(v) -> str:
    return re.sub(r"[\s_]+", "-", str(v or "").strip().lower())


def hub_revisions(ctx: Ctx, src: dict) -> dict:
    """Each set's revision, card licence and file list, resolved once and kept in work/<source>_revisions.json. A set
    that cannot be read (a gated login, a missing repository) is recorded as unreadable and skipped."""
    rel = f"work/{src['name']}_revisions.json"
    d = ctx.store.get_json(ctx.out + rel)
    if d is not None:
        return d
    from huggingface_hub import HfApi
    api, d = HfApi(), {}
    for s in src["sets"]:
        try:
            info = api.dataset_info(s["repo"])
            rev = info.sha
            card = [t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")]
            files = sorted(x.path for x in api.list_repo_tree(s["repo"], path_in_repo=s["path"], repo_type="dataset",
                                                               revision=rev, recursive=True)
                           if hasattr(x, "size") and x.path.endswith(".parquet") and s.get("file_contains", "") in x.path)
            hint = s.get("file_order_hint")
            if hint:
                files = [f for f in files if hint in f] + [f for f in files if hint not in f]
            d[s["id"]] = {"repo": s["repo"], "revision": rev, "card_licence": card, "files": files, "status": "ok"}
        except Exception as e:  # noqa: BLE001
            d[s["id"]] = {"repo": s["repo"], "status": f"unreadable: {type(e).__name__}: {str(e)[:200]}"}
        log("HUB_SET", s["id"], d[s["id"]].get("revision"), d[s["id"]]["status"], len(d[s["id"]].get("files", [])),
            "files")
    ctx.store.put_json(d, rel)
    return d


def maths_rows(rows: list[dict], s: dict, allowed: set, card: list, max_sol: int, tok, stats: dict) -> list[tuple]:
    """(problem, text) of the rows kept by licence and solution length; text is problem, blank line, solution."""
    from ..data.build import assemble
    join = getattr(assemble, s["assemble"])
    lic_col = s.get("licence_column")
    out = []
    for r in rows:
        lic = r.get(lic_col) if lic_col else (card[0] if card else s.get("card_licence"))
        if licence_norm(lic) not in allowed:
            stats["licence_" + (licence_norm(lic) or "none")] = stats.get("licence_" + (licence_norm(lic) or "none"), 0) + 1
            continue
        text = join(lambda c, r=r: r.get(c))
        if not text:
            stats["empty"] = stats.get("empty", 0) + 1
            continue
        sol = text[len(str(r.get(s["problem"]) or "").strip()) + 2:]
        if len(sol) > max_sol * 8:  # no tokenizer gives fewer than one token per 8 characters here
            stats["solution_long"] = stats.get("solution_long", 0) + 1
            continue
        out.append((str(r.get(s["problem"]) or ""), text, sol))
    keep = []
    for k in range(0, len(out), 2000):
        enc = tok.encode_batch([x[2] for x in out[k:k + 2000]], add_special_tokens=False)
        for x, e in zip(out[k:k + 2000], enc):
            if len(e.ids) > max_sol:
                stats["solution_long"] = stats.get("solution_long", 0) + 1
            else:
                keep.append((x[0], x[1]))
    return keep


def run_hub_maths(ctx: Ctx, src: dict, want: float) -> float:
    import pyarrow.parquet as pq
    revs = hub_revisions(ctx, src)
    allowed = {licence_norm(x) for x in src["allowed_licences"]}
    sets = []
    for s in src["sets"]:
        r = revs[s["id"]]
        if r["status"] != "ok":
            continue
        if not s.get("licence_column") and licence_norm((r["card_licence"] or [s.get("card_licence")])[0]) not in allowed:
            log("HUB_SET", s["id"], "card licence not allowed:", r["card_licence"])
            continue
        sets.append((s, r))
    items = []
    for i in range(max([len(r["files"]) for _, r in sets] or [0])):   # the sets' files in turn
        items += [(s, r, r["files"][i]) for s, r in sets if i < len(r["files"])]
    produced, before = 0.0, []
    gidx = GM.Gsm8kIndex(ctx.gsm8k_items()) if items else None
    for s, r, f in items:
        if produced >= want * MARGIN:
            break
        item = f"{s['id']}-{stem(f)}"

        def fn(s=s, r=r, f=f):
            from huggingface_hub import hf_hub_download
            stats = {}
            try:
                loc = hf_hub_download(r["repo"], f, repo_type="dataset", revision=r["revision"],
                                      local_dir=os.path.join(ctx.work, "hub"))
            except Exception as e:  # noqa: BLE001  (a gated file: logged, the next source fills)
                stats["unreadable"] = f"{type(e).__name__}: {str(e)[:200]}"
                return [], 0, stats
            pf = pq.ParquetFile(loc)
            extra = tuple(c for c in (s["solution"], s.get("licence_column")) if c)
            rows = []
            try:
                for rg in range(pf.num_row_groups):
                    tx, sel, t = P._read_rg(pf, rg, s["problem"], s.get("where"), extra)
                    rows += [{s["problem"]: tx[i], **{c: t[c][i] for c in extra}} for i, ok in enumerate(sel) if ok]
            except KeyError as e:  # a file of another shape (a problems-only split): logged and skipped
                stats["schema"] = str(e)[:200]
                os.remove(loc)
                return [], 0, stats
            stats["rows_where"] = len(rows)
            tok, eot = ctx.tok()
            kept = maths_rows(rows, s, allowed, r["card_licence"], int(src["max_solution_tokens"]), tok, stats)
            seen = ctx.seen_keys(src, before)
            texts = []
            for prob, text in kept:
                k = P.doc_key(prob)    # one solution per problem (OpenMathReasoning has several)
                if k in seen:
                    stats["same_problem"] = stats.get("same_problem", 0) + 1
                    continue
                if P.is_eval(text, ctx.eval_keys()):
                    stats["eval_doc"] = stats.get("eval_doc", 0) + 1
                    continue
                why = gidx.check_problem(text, prob)
                if why:
                    stats[why] = stats.get(why, 0) + 1
                    continue
                seen.add(k)
                texts.append((k, text))
            ctx.put_keys(src, item, [k for k, _ in texts])
            docs, bad = _encode(tok, eot, [t for _, t in texts])
            stats.update(kept=len(docs), eot_inside=bad)
            os.remove(loc)
            return docs, sum(len(t.encode("utf-8")) for _, t in texts), stats
        d = ctx.item(src, item, fn)
        produced += d["tokens"]
        before.append(item)
    return produced


# ---------------------------------------------------------------- kind: gen_maths
def fetch_gsm8k(entries: list[dict], hub_dir: str) -> dict:
    """The GSM8K test copies from the hub, each at the revision read now (recorded)."""
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    items, sources = [], []
    for e in entries:
        try:
            rev = e.get("revision") or api.dataset_info(e["repo"]).sha
            f = e.get("file")
            if not f:
                cands = sorted(x for x in api.list_repo_files(e["repo"], repo_type="dataset", revision=rev)
                               if "test" in x.lower() and x.endswith((".parquet", ".jsonl", ".json")))
                if not cands:
                    raise FileNotFoundError(f"no test file in {e['repo']}")
                f = cands[0]
            loc = hf_hub_download(e["repo"], f, repo_type="dataset", revision=rev, local_dir=hub_dir)
        except Exception as ex:  # noqa: BLE001
            if not e.get("optional"):
                raise
            sources.append({"repo": e["repo"], "skipped": f"{type(ex).__name__}: {str(ex)[:200]}"})
            continue
        df = pd.read_parquet(loc) if f.endswith(".parquet") else pd.read_json(loc, lines=f.endswith(".jsonl"))
        qc = next(c for c in ("question", "soru", "Question", "input", "problem") if c in df.columns)
        ac = next((c for c in ("answer", "cevap", "Answer", "output", "solution") if c in df.columns), None)
        n = 0
        for _, r in df.iterrows():
            q = str(r[qc] or "")
            a = str(r[ac] or "") if ac else ""
            if q.strip():
                items.append((e["repo"], e["lang"], q, a))
                n += 1
        sources.append({"repo": e["repo"], "revision": rev, "file": f, "lang": e["lang"], "question": qc,
                        "answer": ac, "items": n})
    return {"items": items, "sources": sources}


def run_gen_maths(ctx: Ctx, src: dict) -> float:
    """All generated rows at once (near-duplicates need the whole set): render, GSM8K test passes, near-duplicate
    removal, tokenising. One item; the report goes to work/<source>_report.json."""
    def fn():
        rows, taken, skipped = [], [], []
        for pre in src["prefixes"]:
            data = {k.split("/")[-1].split(".")[0]: (k, s) for k, s in ctx.store.ls(pre + "data/")
                    if k.endswith(".jsonl.gz")}
            stats_ = {k.split("/")[-1].split(".")[0] for k, _ in ctx.store.ls(pre + "stats/") if k.endswith(".json")}
            for sh in sorted(data):
                k, size = data[sh]
                if sh not in stats_:  # gen_run writes the data first and the stats last: no stats, not finished
                    skipped.append(k)
                    continue
                p = ctx.fetch(k)
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    rows += [json.loads(ln) for ln in f if ln.strip()]
                os.remove(p)
                taken.append([k, size])
        ctx.store.put_json({"taken": taken, "data_without_stats": skipped}, f"work/{src['name']}_shards.json")
        stats = {"rows_in": len(rows), "shards": len(taken), "data_without_stats": len(skipped)}
        gidx = GM.Gsm8kIndex(ctx.gsm8k_items())
        texts, keep_rows = [], []
        seen = set()
        for r in rows:
            try:
                t = GM.render(r)
            except ValueError as e:
                stats[f"render_{e}"] = stats.get(f"render_{e}", 0) + 1
                continue
            if P.is_eval(t, ctx.eval_keys()):
                stats["eval_doc"] = stats.get("eval_doc", 0) + 1
                continue
            k = P.doc_key(r["soru"])
            if k in seen:
                stats["exact_dup"] = stats.get("exact_dup", 0) + 1
                continue
            seen.add(k)
            why = gidx.check_problem(t, r["soru"])
            if why:
                stats[why] = stats.get(why, 0) + 1
                continue
            texts.append(t)
            keep_rows.append(r)
        fresh_tag = src.get("fresh", "maths_tr_v1")
        ids = [r["id"] for r in keep_rows]
        fresh = np.asarray([str(i).startswith(fresh_tag) for i in ids])
        names = {}
        skill = np.asarray([names.setdefault((r.get("spec") or {}).get("skill"), len(names)) for r in keep_rows],
                           np.int64)
        sigs = np.stack([GM.signature(r["soru"]) for r in keep_rows]) if keep_rows else np.zeros((0, 112), np.uint64)
        pairs = GM.candidate_pairs(sigs)
        sim = GM.est_jaccard(sigs, pairs)
        fp = fresh[pairs[:, 0]] & fresh[pairs[:, 1]]
        same = skill[pairs[:, 0]] == skill[pairs[:, 1]]
        tau = float(src["near_dup_jaccard"]) if src.get("near_dup_jaccard") else None
        auto_tau, sweep = GM.choose_threshold(sim, same, fp)
        tau = tau if tau is not None else auto_tau
        keep, dropped = GM.near_dup_keep(ids, fresh, pairs, sim, tau)
        stats["near_dup"] = int((~keep).sum())
        samples = []
        for lo_, hi_ in ((tau - 0.1, tau), (tau, tau + 0.1)):
            sel = np.flatnonzero((sim >= lo_) & (sim < hi_))[:10]
            samples += [{"sim": round(float(sim[s]), 3), "a": texts[pairs[s, 0]][:300], "b": texts[pairs[s, 1]][:300]}
                        for s in sel]
        final = [t for t, k in zip(texts, keep) if k]
        tok, eot = ctx.tok()
        docs, bad = _encode(tok, eot, final)
        stats.update(kept=len(docs), eot_inside=bad, unique_tokens=int(sum(len(d) for d in docs)))
        report = {"stats": stats, "threshold": tau, "auto_threshold": auto_tau, "sweep": sweep,
                  "candidate_pairs": int(len(pairs)), "samples_around_threshold": samples,
                  "gsm8k_items": gidx.n_items, "numseq_min": gidx.numseq_min, "test_jaccard": gidx.test_jaccard}
        ctx.store.put_json(report, f"work/{src['name']}_report.json")
        return docs, sum(len(t.encode("utf-8")) for t in final), stats
    return ctx.item(src, "all", fn)["tokens"]


# ---------------------------------------------------------------- build, mix, manifest
def build(spec: dict, store: Store, work: str) -> dict:
    if spec.get("control"):
        name, args = control_args(store.ls, store.get_json, spec["control"]["prefix"])
        spec = apply_control(spec, args, f"{spec['control']['prefix']}ckpt/{name}/state.json")
        log("CONTROL", json.dumps(spec["control_read"]))
    ctx = Ctx(spec, store, work)
    total = float(spec["total_tokens"])
    wants, short = {}, 0.0
    for sl in build_order(spec):
        left = sl["share"] * total + (short if sl["name"] == spec["shortfall_to"] else 0.0)
        for src in sl["sources"]:
            if src["kind"] == "unmapped" or left <= 0:
                wants[src["name"]] = (0, 1)
                continue
            if src.get("qa_check") and not qa_check(ctx, src)["passed"]:
                wants[src["name"]] = (0, 1)
                continue
            rep = int(src.get("repeat", 1))
            ask = min(left, float(src.get("max_tokens", 1e18)))
            sd = ctx.done(f"{src['name']}.json")
            if sd is None or sd.get("asked", -1) < ask:
                fn = {"pack35_docs": run_pack35, "stage1_rows": run_stage1, "hub_rows": run_hub,
                      "hub_maths": run_hub_maths}.get(src["kind"])
                got = run_gen_maths(ctx, src) if src["kind"] == "gen_maths" else fn(ctx, src, ask)
                sd = {"asked": ask, "produced": got, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                ctx.mark(f"{src['name']}.json", sd)
            take = float(int(min(ask, rep * sd["produced"])))
            wants[src["name"]] = (take, rep)
            left -= take
            log("SOURCE", sl["name"], src["name"], f"produced {sd['produced'] / B:.3f}B take {take / B:.3f}B")
        if sl["name"] != spec["shortfall_to"]:
            short += max(0.0, left)
    return mix(ctx, wants)


def mix(ctx: Ctx, wants: dict) -> dict:
    spec, st = ctx.spec, ctx.store
    rows, srcs = [], []
    dom = {src["name"]: src["domain"] for sl in spec["slots"] for src in sl["sources"]}
    for name, (take, rep) in wants.items():
        if take <= 0:
            continue
        for k, _ in st.ls(ctx.out + f"done/{name}/"):
            if os.path.basename(k).startswith("_"):
                continue
            rows += st.get_json(k)["records"]
        srcs.append({"name": name, "domain": dom[name], "tokens": take, "max_repeat": rep})
    mix_spec = {"seed": 0, "sources": srcs, "version": spec["version"]}

    def cut(r, want):
        p = os.path.join(ctx.work, "out", r["path"] + ".ends.npy")
        if not os.path.exists(p):
            st.get(ctx.out + f"data/{r['path']}.ends.npy", p)
        return P.cut_from_ends(np.load(p), want)
    shards, report, total = P.mix_rows(rows, mix_spec, cut)
    need = spec["steps"] * (spec["batch_tokens"] // spec["seq"])
    wins = loader_windows(shards, spec["seq"])
    if wins < need:
        raise RuntimeError(f"pack has {wins} windows of {spec['seq'] + 1} tokens, the branch needs {need}")
    tok, eot = ctx.tok()
    loc = os.path.join(ctx.work, "mix")
    idx = P.write_index(loc, shards, mix_spec, report, total, eot, spec["tokenizer"],
                        {"gold": {"wants": wants, "windows": wins, "windows_needed": need,
                                  "control": spec.get("control_read")}})
    st.put(os.path.join(loc, "index.json"), "data/index.json")
    man = {"files": {}, "version": spec["version"]}
    in_index = {s["path"] for s in shards}
    for r in rows:
        if r["path"] in in_index:
            man["files"][f"data/{r['path']}"] = {"size": r["bin_size"], "sha256": r["sha256"]}
            man["files"][f"data/{r['path']}.ends.npy"] = {"size": r["ends_size"], "sha256": r["ends_sha256"]}
    man["files"]["data/index.json"] = {"size": os.path.getsize(os.path.join(loc, "index.json")),
                                       "sha256": sha_file(os.path.join(loc, "index.json"))}
    for rel, m in man["files"].items():
        h = st.head(ctx.out + rel)
        if not (h and h["size"] == m["size"] and h["sha256"] == m["sha256"]):
            raise IOError(f"{rel} on the object store does not match its record")
        m["etag"] = h["etag"]
    st.put_json(man, "manifest.json")
    qa = {src["name"]: st.get_json(ctx.out + f"done/{src['name']}/_qa_check.json")
          for sl in spec["slots"] for src in sl["sources"] if src.get("qa_check")}
    st.put_json({"mix": {"report": report, "tokens": total, "spec": mix_spec}, "windows": wins,
                 "control": spec.get("control_read"), "qa_check": qa}, "report.json")
    log("PACK_OK", total, "tokens,", len(shards), "shards,", wins, "windows")
    return idx


def verify(spec: dict, store: Store) -> list[str]:
    """Every file of manifest.json checked by HEAD: size, sha256 metadata and ETag. No byte is read back."""
    man = store.get_json(spec["out_prefix"] + "manifest.json")
    if not man:
        return ["manifest.json missing"]
    bad = []
    for rel, m in sorted(man["files"].items()):
        h = store.head(spec["out_prefix"] + rel)
        if h is None:
            bad.append(f"{rel}: missing")
        elif h["size"] != m["size"] or h["sha256"] != m["sha256"] or (m.get("etag") and h["etag"] != m["etag"]):
            bad.append(f"{rel}: differs ({h})")
    return bad


# ---------------------------------------------------------------- the branch run directory
CONTROL_PREFIX = "ufakzeka-2/step3/cpt_lr4e5/"     # the live control run
BRANCH_PREFIX = "ufakzeka-2/step3/cpt_gold_v1/"    # cpt_store.the object store refuses checkpoint prefixes outside ufakzeka-2/step3/
PACK_DATA = "ufakzeka-2/step5/gold_pack_v1/data/"


def branch_init(store_env: str, run_dir: str, overrides: dict, src_prefix: str = CONTROL_PREFIX,
                step: int | None = None, pack: str = PACK_DATA, branch_prefix: str = BRANCH_PREFIX) -> dict:
    """A run directory whose newest checkpoint is the control run's last constant-LR milestone, with a fresh data
    position: the trainer resumes weights, optimiser, LR step and RNG from it and starts the pack at epoch 0, cursor 0.
    Nothing is taken from memory: the start step comes from the control's recorded flags (decay_start_tokens //
    batch_tokens, unless `step` is given), seed and seq from the checkpoint's loader state, and every trainer flag
    from the checkpoint's `args`; `branch_cmd.sh` repeats them with data, run dir, prefix and `overrides` (the caps)
    changed. The spent time is reset, since the cost and time caps count `elapsed_s` of the checkpoint, and the
    checkpoint is marked uploaded, so the branch does not copy it to its own prefix. Refuses a pack with fewer
    windows than the branch reads."""
    from ..train.cpt_store import ObjectStore, sha_file as sha
    store = ObjectStore(store_env, src_prefix)
    os.makedirs(run_dir, exist_ok=True)

    def get_json(key):
        p = os.path.join(run_dir, "control_" + key.replace("/", "__"))
        store.get(key, p)
        return json.load(open(p))
    newest, args = control_args(store.ls, get_json, src_prefix)
    g = branch_geometry(args)
    step = g["start_step"] if step is None else step
    name = f"step-{step:09d}"
    pre = src_prefix + f"ckpt/{name}/"
    keys = dict(store.ls(pre))
    if pre + "COMPLETE.json" not in keys:
        raise FileNotFoundError(f"{pre} is not complete on the object store (newest complete: {newest})")
    d = os.path.join(run_dir, "ckpt", name)
    os.makedirs(d, exist_ok=True)
    for k, size in keys.items():
        p = os.path.join(d, k[len(pre):])
        if not (os.path.exists(p) and os.path.getsize(p) == size):
            store.get(k, p)
    man = json.load(open(os.path.join(d, "manifest.json")))
    for f, m in man["files"].items():
        if os.path.getsize(os.path.join(d, f)) != m["size"] or sha(os.path.join(d, f)) != m["sha256"]:
            raise IOError(f"{name}/{f} does not match its manifest")
    sp = os.path.join(d, "state.json")
    stt = json.load(open(sp))
    if stt["step"] != step:
        raise ValueError(f"checkpoint is at step {stt['step']}, not {step}")
    args, g = stt["args"], branch_geometry(stt["args"])
    idx = get_json(pack + "index.json")
    need = (g["total_steps"] - step) * (g["batch_tokens"] // g["seq"])
    have = loader_windows(idx["shards"], g["seq"])
    if have < need:
        raise ValueError(f"pack has {have} windows of {g['seq'] + 1} tokens, the branch reads {need}")
    os.replace(sp, os.path.join(d, "state.control.json"))
    stt.update(loader={"seed": stt["loader"]["seed"], "seq": stt["loader"]["seq"], "epoch": 0, "cursor": 0},
               elapsed_s=0.0, branch_of={"prefix": src_prefix, "checkpoint": name, "elapsed_s": stt["elapsed_s"]})
    stt.pop("where", None)
    json.dump(stt, open(sp, "w"), indent=1)
    json.dump({name: {"milestone": True, "from_store": True, "branch_start": True}},
              open(os.path.join(run_dir, "uploaded.json"), "w"), indent=1)
    cmd = trainer_cmd(args, {"data": pack, "run_dir": run_dir, "store_prefix": branch_prefix, **overrides})
    with open(os.path.join(run_dir, "branch_cmd.sh"), "w") as f:
        f.write("# flags from " + pre + "state.json args; changed: data, run_dir, store_prefix, " +
                ", ".join(sorted(overrides)) + "\n" + " ".join(cmd) + "\n")
    return {"state": stt, "cmd": cmd, "windows": have, "windows_needed": need}


# ---------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("dry-run", "build", "verify"):
        p = sub.add_parser(c)
        p.add_argument("--spec", required=True)
        p.add_argument("--store-env", default="")
        if c == "dry-run":
            p.add_argument("--records-map", default="", help="JSON {object-store key: local path} instead of ObjectStore")
        if c == "build":
            p.add_argument("--work", required=True)
    b = sub.add_parser("branch-init")
    b.add_argument("--store-env", required=True)
    b.add_argument("--run-dir", required=True)
    b.add_argument("--src-prefix", default=CONTROL_PREFIX)
    b.add_argument("--step", type=int, default=None, help="default: the control's decay start step")
    b.add_argument("--max-cost", type=float, required=True, help="the branch's own cap (the control's is not reused)")
    b.add_argument("--rate-per-hour", type=float, default=None, help="default: the control's recorded price")
    b.add_argument("--set", action="append", default=[], help="KEY=VALUE for another flag (init, eval_dir, store_env)")
    a = ap.parse_args(argv)
    if a.cmd == "branch-init":
        ov = {"max_cost": a.max_cost, **({"rate_per_hour": a.rate_per_hour} if a.rate_per_hour else {})}
        ov.update(kv.split("=", 1) for kv in a.set)
        r = branch_init(os.path.expanduser(a.store_env), a.run_dir, ov, a.src_prefix, a.step)
        print("BRANCH_READY", r["state"]["step"], json.dumps(r["state"]["loader"]), r["windows"], ">=",
              r["windows_needed"])
        print(" ".join(r["cmd"]))
        return 0
    spec = load_spec(a.spec)
    store = Store(os.path.expanduser(a.store_env), spec["out_prefix"]) if a.store_env else None
    if a.cmd == "dry-run":
        rmap = json.load(open(a.records_map)) if a.records_map else None
        dry_run(spec, Records(store, rmap))
    elif a.cmd == "build":
        if store is None:
            ap.error("build needs --store-env")
        build(spec, store, a.work)
    else:
        bad = verify(spec, store)
        print("\n".join(bad) if bad else "VERIFY_OK")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
