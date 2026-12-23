"""Tokenise parquet text rows into the uint16 CPT shards and apply the mix by tokens.

    python -m ufakzeka2.train.cpt_pack pack --spec mix.json --tokenizer DIR_OR_JSON --out SHARD_DIR [--procs N]
    python -m ufakzeka2.train.cpt_pack mix --spec mix.json --records RECORDS.jsonl --ends-dir DIR --out INDEX_DIR
    python -m ufakzeka2.train.cpt_pack wrap --bin a.bin [--bin b.bin ...] --domain mixed --out SHARD_DIR

Mix spec (JSON). A source takes `weight` (share of total_tokens) or `tokens` (an absolute target; total_tokens is
then the sum of the targets); `max_repeat` may be set per source:

    {"total_tokens": 3.5e10, "seed": 0, "max_repeat": 4,
     "holdout": {"skip_row_groups": {"hplt3_tur_10_1.": [-1]}, "eval_jsonl": ["/data/eval/tr.jsonl"]},
     "sources": [
       {"name": "tr", "domain": "tr", "weight": 0.70, "files": ["/data/tr/*.parquet"], "text_column": "text",
        "where": {"tier": ["T1"]}, "cptfilter": true, "dedup": true, "host_column": "host"},
       {"name": "en", "domain": "en", "weight": 0.12, "files": ["/data/en/*.parquet"]},
       {"name": "math", "domain": "math", "weight": 0.09, "files": ["/data/math/*.parquet"]},
       {"name": "code", "domain": "code", "weight": 0.09, "files": ["/data/code/*.parquet"],
        "text_column": "content", "where": {"source_meta.file_meta.license_type": ["permissive"]}}]}

Options of the pack job (all off unless set):
- `where`: keep rows whose columns hold one of the listed values; a dotted name reads into a struct column (or a
  column holding a JSON or Python-literal dict per row).
- `holdout`: `skip_row_groups` leaves out whole row groups of the files whose name contains the key (negative
  indices count from the end; the Turkish evaluation documents were drawn from the last row group of three files),
  and `eval_jsonl` leaves out every document that is an evaluation document: its key (below), taken after the same
  truncation the evaluation sets used (4,000 characters at a space or a line end), matches an evaluation text.
- `cptfilter`: the per-document filter of `ufakzeka2/data/build/cptfilter.py` in its two passes. Pass 1 (`scan`)
  runs `decide(text, None)` on every selected row and fills a HostTable from the salad and spun verdicts; the
  verdicts are kept per row, so pass 2 (`plan`) needs no text: it drops every row of `HostTable.dropped()` hosts.
  Rows with verdict "repaired" are packed with the repaired text (recomputed at pack time and checked against the
  key kept in pass 1).
- `dedup`: exact duplicates across all files of every dedup source (in spec order, files sorted, rows in file order;
  the first copy is kept), by `doc_key`: blake2b-64 of the NFC text with every whitespace run collapsed to one
  space. Only rows that survive the filter take part.

Step 1 (parallel over CPU cores, one process per job of up to 8 row groups, resumable: a finished job leaves a
.json next to its .bin): every kept row becomes its tokens followed by <|endoftext|>, written in row order. A
`.ends.npy` beside each shard holds the cumulative token offset after every document, so the mix can cut a shard
at a document boundary without the shard itself.
Step 2 (the mix, `mix_rows`): a source's shards are taken in a seeded order until its target is reached, the last
one cut at a document boundary. A source with fewer tokens than its target is repeated up to max_repeat times
(whole passes, then a cut prefix); if that is still short, the shortfall is reported and the output is smaller. The
index records target and actual tokens per source; the loader's shuffle does the interleaving. The mix needs only
the shard records (.json) and, for the cut shard of each source, its .ends.npy, so it runs with the shards on the object store.
"""

from __future__ import annotations

import argparse
import ast
import glob
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
from multiprocessing import get_context

import numpy as np

RG_PER_JOB = 8
EVAL_MAXC = 4000
_TOK = None
_EOT = None
_OPT: dict = {}

VERDICTS = ("ok", "repaired", "drop_mojibake", "drop_salad", "drop_spun", "drop_host")
V_OK, V_REPAIRED, V_MOJI, V_SALAD, V_SPUN, V_HOST = range(6)
# plan outcomes beyond the filter verdicts
DROP_EVAL, DROP_DUP = "drop_eval", "drop_dup"


# ---------------------------------------------------------------- keys and hold-out
_WS_RE = re.compile(r"\s+")


def norm_text(t: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", t)).strip()


def doc_key(t: str) -> int:
    """Exact-duplicate key: blake2b-64 of the NFC text with whitespace runs collapsed (an unsigned 64-bit int)."""
    return int.from_bytes(hashlib.blake2b(norm_text(t).encode("utf-8"), digest_size=8).digest(), "little")


def eval_trunc(t: str, code: bool = False) -> str:
    """The truncation the Step 2 evaluation sets used (pipeline/tokenizer/prep_data.py `trunc`)."""
    if len(t) <= EVAL_MAXC:
        return t
    cut = t.rfind("\n" if code else " ", 0, EVAL_MAXC)
    return t[:cut if cut > EVAL_MAXC // 2 else EVAL_MAXC]


def load_eval_keys(paths: list[str]) -> set[int]:
    keys = set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    keys.add(doc_key(json.loads(ln)["text"]))
    return keys


def is_eval(text: str, keys: set[int] | frozenset) -> bool:
    if not keys:
        return False
    a = eval_trunc(text, False)
    if doc_key(a) in keys:
        return True
    b = eval_trunc(text, True)
    return b != a and doc_key(b) in keys


def skipped_row_groups(path: str, nrg: int, skip: dict | None) -> set[int]:
    out = set()
    name = os.path.basename(path)
    for sub, rgs in (skip or {}).items():
        if sub in name:
            out |= {r % nrg for r in rgs}
    return out


# ---------------------------------------------------------------- row selection
def _dig(v, path: list[str]):
    """The value at a dotted path of a struct value, or of a dict serialised as JSON or a Python literal. For a
    serialised dict the leaf key is first looked up with a pattern (one match only, a scalar string value), which
    spares a full literal parse per row; anything else falls back to the parse."""
    if isinstance(v, str) and path:
        m = re.findall(r"""['"]""" + re.escape(path[-1]) + r"""['"]\s*:\s*['"]([^'"]*)['"]""", v)
        if len(m) == 1:
            return m[0]
    for k in path:
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except ValueError:
                v = ast.literal_eval(v)
        if not isinstance(v, dict):
            return None
        v = v.get(k)
    return v


def _read_rg(f, rg: int, text_column: str, where: dict | None, extra: tuple = ()):
    """(texts, selected mask, other columns) of one row group; `where` keys may be dotted (struct or dict-per-row
    columns). Only selected texts are turned into Python strings; the others are None."""
    import pyarrow as pa
    names = f.schema_arrow.names
    tops = {k.split(".")[0] for k in (where or {})}
    for top in tops:
        if top not in names:
            raise KeyError(f"where column {top!r} not in {names}")
    cols = [text_column] + sorted((tops | set(extra)) - {text_column})
    tab = f.read_row_group(rg, columns=[c for c in cols if c in names])
    t = {c: tab.column(c).to_pylist() for c in tab.column_names if c != text_column}
    tc = tab.column(text_column)
    sel = [bool(x) for x in tc.is_valid().to_pylist()]
    for k, allowed in (where or {}).items():
        top, *rest = k.split(".")
        allowed = set(allowed)
        col = t[top]
        for i in range(len(sel)):
            if sel[i]:
                sel[i] = (_dig(col[i], rest) if rest else col[i]) in allowed
    pick = [i for i, x in enumerate(sel) if x]
    texts = [None] * len(sel)
    for i, x in zip(pick, tc.take(pa.array(pick, pa.int64())).to_pylist() if pick else []):
        texts[i] = x
    sel = [s and bool(x) for s, x in zip(sel, texts)]
    t[text_column] = texts
    return texts, sel, t


# ---------------------------------------------------------------- pass 1: scan (filter verdicts, keys, hosts)
def _scan_init(opt: dict):
    global _OPT
    _OPT = dict(opt)
    _OPT["eval_keys"] = frozenset(opt.get("eval_keys") or ())


def _scan_job(job: dict) -> dict:
    import pyarrow.parquet as pq
    from ufakzeka2.data.build import cptfilter as F
    code = {v: i for i, v in enumerate(VERDICTS)}
    f = pq.ParquetFile(job["file"])
    hc = _OPT.get("host_column")
    texts, sel, t = _read_rg(f, job["rg"], _OPT["text_column"], _OPT.get("where"), (hc,) if hc else ())
    if hc and hc not in t:  # a missing host column would silently switch the host rule off
        raise KeyError(f"host column {hc!r} not in {f.schema_arrow.names}")
    hosts = t.get(hc) if hc else None
    idx, verd, keys, nb, ev, hs = [], [], [], [], [], []
    for i, x in enumerate(texts):
        if not sel[i]:
            continue
        if _OPT.get("cptfilter"):
            v, kept = F.decide(x, None)
        else:
            v, kept = "ok", x
        idx.append(i)
        verd.append(code[v])
        keys.append(doc_key(kept))
        nb.append(len(x.encode("utf-8")))
        ev.append(is_eval(x, _OPT["eval_keys"]))
        hs.append((hosts[i] or "") if hosts is not None else "")
    return {"rg": job["rg"], "idx": np.asarray(idx, np.int32), "verdict": np.asarray(verd, np.uint8),
            "key": np.asarray(keys, np.uint64), "nbytes": np.asarray(nb, np.int64), "eval": np.asarray(ev, bool),
            "host": hs, "rows": len(texts)}


def scan_file(path: str, opt: dict, procs: int, skip_row_groups: dict | None = None):
    """Pass 1 over one parquet file. Returns (table, host_table, summary): table has one row per selected row
    (rg, idx, verdict, key, nbytes, eval, host); host_table is a cptfilter.HostTable; the summary counts the rows
    and bytes of the held-out row groups."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ufakzeka2.data.build import cptfilter as F
    f = pq.ParquetFile(path)
    nrg = f.num_row_groups
    skip = skipped_row_groups(path, nrg, skip_row_groups)
    held = {"rows": 0, "bytes": 0, "row_groups": sorted(skip)}
    for rg in sorted(skip):
        texts, sel, _ = _read_rg(f, rg, opt["text_column"], opt.get("where"))
        held["rows"] += sum(sel)
        held["bytes"] += sum(len(x.encode("utf-8")) for x, s in zip(texts, sel) if s)
    jobs = [{"file": path, "rg": rg} for rg in range(nrg) if rg not in skip]
    parts = []
    t0 = time.process_time()
    with get_context("spawn").Pool(procs, initializer=_scan_init, initargs=(opt,)) as pool:
        for r in pool.imap(_scan_job, jobs):
            parts.append(r)
    parts.sort(key=lambda r: r["rg"])
    tab = pa.table({
        "rg": pa.array(np.concatenate([np.full(len(p["idx"]), p["rg"], np.int32) for p in parts]) if parts
                       else np.zeros(0, np.int32)),
        "idx": pa.array(np.concatenate([p["idx"] for p in parts]) if parts else np.zeros(0, np.int32)),
        "verdict": pa.array(np.concatenate([p["verdict"] for p in parts]) if parts else np.zeros(0, np.uint8)),
        "key": pa.array(np.concatenate([p["key"] for p in parts]) if parts else np.zeros(0, np.uint64)),
        "nbytes": pa.array(np.concatenate([p["nbytes"] for p in parts]) if parts else np.zeros(0, np.int64)),
        "eval": pa.array(np.concatenate([p["eval"] for p in parts]) if parts else np.zeros(0, bool)),
        "host": pa.array([h for p in parts for h in p["host"]], pa.string()),
    })
    ht = F.HostTable()
    spam = {VERDICTS.index(F.SALAD), VERDICTS.index(F.SPUN)}
    for h, v in zip(tab.column("host").to_pylist(), tab.column("verdict").to_numpy()):
        ht.add(h, int(v) in spam)
    summary = {"file": os.path.basename(path), "row_groups": nrg, "rows_total": f.metadata.num_rows,
               "selected": tab.num_rows, "selected_bytes": int(pc_sum(tab, "nbytes")), "held_out_row_groups": held,
               "scan_parent_cpu_s": round(time.process_time() - t0, 1)}
    return tab, ht, summary


def pc_sum(tab, col: str) -> int:
    a = tab.column(col).to_numpy()
    return int(a.sum()) if len(a) else 0


def host_table_to_arrow(ht):
    import pyarrow as pa
    hs = sorted(ht.n)
    return pa.table({"host": pa.array(hs, pa.string()), "n": pa.array([ht.n[h] for h in hs], pa.int64()),
                     "spam": pa.array([ht.spam.get(h, 0) for h in hs], pa.int64())})


def host_table_from_arrow(tab):
    from ufakzeka2.data.build import cptfilter as F
    ht = F.HostTable()
    for h, n, s in zip(tab.column("host").to_pylist(), tab.column("n").to_pylist(), tab.column("spam").to_pylist()):
        ht.n[h] = n
        if s:
            ht.spam[h] = s
    return ht


# ---------------------------------------------------------------- pass 2: plan (host rule, eval, dedup)
def plan(scans: list[tuple[str, str, object]], host_tables: list, dedup: bool = True):
    """scans: (source, file_id, table) in the dedup order (the first copy is kept). Returns (keep, report, dropped):
    keep[file_id] = arrow table (rg, idx, repaired, key) of the rows to pack; report per source: docs and bytes per
    outcome; dropped = the hosts dropped by the host rule."""
    import pyarrow as pa
    from ufakzeka2.data.build import cptfilter as F
    ht = F.HostTable()
    for h in host_tables:
        ht.merge(h)
    dropped = ht.dropped()
    outs, alive_keys, alive_pos = [], [], []
    for si, (src, fid, tab) in enumerate(scans):
        v = tab.column("verdict").to_numpy().astype(np.uint8).copy()
        hosts = tab.column("host").to_pylist()
        if dropped:
            hostdrop = np.fromiter((h in dropped for h in hosts), bool, len(hosts))
            v[hostdrop & (v <= V_REPAIRED)] = V_HOST
        out = np.array([VERDICTS[i] for i in v], dtype=object)
        out[(v <= V_REPAIRED) & tab.column("eval").to_numpy()] = DROP_EVAL
        alive = np.flatnonzero(np.isin(out, ["ok", "repaired"]))
        keys = tab.column("key").to_numpy()
        alive_keys.append(keys[alive])
        alive_pos.append(np.stack([np.full(len(alive), si, np.int64), alive.astype(np.int64)], 1))
        outs.append(out)
    if dedup and alive_keys:
        allk = np.concatenate(alive_keys)
        allp = np.concatenate(alive_pos)
        _, first = np.unique(allk, return_index=True)
        dup = np.ones(len(allk), bool)
        dup[first] = False
        for si, row in allp[dup]:
            outs[si][row] = DROP_DUP
    keep, report = {}, {}
    for (src, fid, tab), out in zip(scans, outs):
        rep = report.setdefault(src, {})
        nb = tab.column("nbytes").to_numpy()
        for name in np.unique(out) if len(out) else []:
            m = out == name
            r = rep.setdefault(str(name), {"docs": 0, "bytes": 0})
            r["docs"] += int(m.sum())
            r["bytes"] += int(nb[m].sum())
        k = np.isin(out, ["ok", "repaired"])
        keep[fid] = pa.table({"rg": tab.column("rg").filter(pa.array(k)), "idx": tab.column("idx").filter(pa.array(k)),
                              "repaired": pa.array(out[k] == "repaired"),
                              "key": tab.column("key").filter(pa.array(k))})
    return keep, report, sorted(dropped)


# ---------------------------------------------------------------- step 1: tokenise into shards
def _init(tok_path: str, opt: dict | None = None):
    global _TOK, _EOT, _OPT
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from tokenizers import Tokenizer
    _TOK = Tokenizer.from_file(tok_path)
    _EOT = _TOK.token_to_id("<|endoftext|>")
    if _EOT is None or _TOK.get_vocab_size() > 65536:
        raise ValueError("tokenizer needs <|endoftext|> and at most 65,536 ids")
    _OPT = dict(opt or {})
    _OPT["eval_keys"] = frozenset(_OPT.get("eval_keys") or ())


def _job_texts(job: dict, f, rg: int, counts: dict) -> list[str]:
    """The texts one row group contributes: the plan's keep rows (repaired ones re-repaired and checked against the
    key of pass 1), or the `where` rows minus evaluation documents."""
    texts, sel, _ = _read_rg(f, rg, job["text_column"], job.get("where"))
    keep = job.get("keep")
    if keep is not None:
        from ufakzeka2.data.build import cptfilter as F
        idx, rep, keys = keep.get(rg, ([], [], []))
        out = []
        for i, r, k in zip(idx, rep, keys):
            x = texts[i]
            if r:
                v, x = F.mojibake(x)
                if v != F.REPAIRED:
                    raise RuntimeError(f"{job['file']} rg {rg} row {i}: repair verdict changed to {v}")
            if doc_key(x) != k:
                raise RuntimeError(f"{job['file']} rg {rg} row {i}: text key differs from the plan (misaligned rows)")
            out.append(x)
        counts["rows_skipped"] += len(texts) - len(out)
        return out
    out = []
    for i, x in enumerate(texts):
        if not sel[i]:
            counts["rows_skipped"] += 1
        elif is_eval(x, _OPT.get("eval_keys") or frozenset()):
            counts["eval_dropped_docs"] += 1
            counts["eval_dropped_bytes"] += len(x.encode("utf-8"))
        else:
            out.append(x)
    return out


def _job(job: dict) -> dict:
    import pyarrow.parquet as pq
    out = job["out"]
    if os.path.exists(out + ".json") and os.path.exists(out):
        return json.load(open(out + ".json"))
    f = pq.ParquetFile(job["file"])
    n = docs = nbytes = 0
    h = hashlib.sha256()
    ends = []
    counts = {"rows_skipped": 0, "eval_dropped_docs": 0, "eval_dropped_bytes": 0}
    tmp = out + ".tmp"
    with open(tmp, "wb") as fo:
        for rg in job["row_groups"]:
            texts = _job_texts(job, f, rg, counts)
            for k in range(0, len(texts), 2000):
                batch = texts[k:k + 2000]
                enc = _TOK.encode_batch(batch, add_special_tokens=False)
                arrs = [np.asarray(e.ids + [_EOT], dtype=np.uint16) for e in enc]
                ids = np.concatenate(arrs)
                b = ids.tobytes()
                fo.write(b)
                h.update(b)
                ends.append(n + np.cumsum([len(a) for a in arrs], dtype=np.int64))
                n += len(ids)
                docs += len(batch)
                nbytes += sum(len(x.encode("utf-8")) for x in batch)
    e = np.concatenate(ends) if ends else np.zeros(0, np.int64)
    np.save(out + ".ends.tmp.npy", e)
    os.replace(out + ".ends.tmp.npy", out + ".ends.npy")
    os.replace(tmp, out)
    row = {"path": out, "tokens": n, "docs": docs, "bytes": nbytes, "sha256": h.hexdigest(), "source": job["source"],
           "domain": job["domain"], "file": os.path.basename(job["file"]), "row_groups": job["row_groups"], **counts}
    json.dump(row, open(out + ".json", "w"))
    return row


def file_jobs(fp: str, source: dict, out_dir: str, skip_row_groups: dict | None = None, keep=None,
              rg_per_job: int = RG_PER_JOB) -> list[dict]:
    """Jobs of up to `rg_per_job` row groups for one file (held-out row groups left out). `keep`: the plan's arrow
    table (rg, idx, repaired, key) for this file."""
    import pyarrow.parquet as pq
    nrg = pq.ParquetFile(fp).num_row_groups
    skip = skipped_row_groups(fp, nrg, skip_row_groups)
    stem = os.path.basename(fp).split(".")[0][:80]
    by_rg = None
    if keep is not None:
        by_rg = {}
        rg = keep.column("rg").to_numpy()
        idx, rep, key = keep.column("idx").to_numpy(), keep.column("repaired").to_numpy(), keep.column("key").to_numpy()
        for r in np.unique(rg):
            m = rg == r
            by_rg[int(r)] = (idx[m].tolist(), rep[m].tolist(), key[m].tolist())
    rgs_all = [r for r in range(nrg) if r not in skip]
    jobs = []
    for a in range(0, len(rgs_all), rg_per_job):
        rgs = rgs_all[a:a + rg_per_job]
        j = {"file": fp, "row_groups": rgs, "source": source["name"], "domain": source.get("domain", source["name"]),
             "text_column": source.get("text_column", "text"), "where": source.get("where"),
             "out": os.path.join(out_dir, source["name"], f"{stem}_rg{rgs[0]:05d}-{rgs[-1]:05d}.bin")}
        if by_rg is not None:
            j["keep"] = {r: by_rg[r] for r in rgs if r in by_rg}
        jobs.append(j)
    return jobs


def run_jobs(jobs: list[dict], tok_path: str, procs: int, eval_keys=None, log=print) -> list[dict]:
    for j in jobs:
        os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
    t0 = time.time()
    rows = []
    with get_context("spawn").Pool(procs, initializer=_init,
                                   initargs=(tok_path, {"eval_keys": sorted(eval_keys or ())})) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs), 1):
            rows.append(r)
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                tok = sum(x["tokens"] for x in rows)
                log(f"  {i}/{len(jobs)} jobs, {tok / 1e6:.1f}M tokens, {tok / (time.time() - t0):.0f} tok/s")
    return rows


# ---------------------------------------------------------------- step 2: the mix
def cut_from_ends(ends: np.ndarray, want: int) -> int:
    """Largest document-aligned prefix of at most `want` tokens (at least one document)."""
    if len(ends) == 0:
        return 0
    if want >= int(ends[-1]):
        return int(ends[-1])
    i = int(np.searchsorted(ends, want, side="right"))
    return int(ends[i - 1]) if i > 0 else int(ends[0])


def _cut_at_doc(path: str, want: int, eot: int) -> int:
    """Cut of a local shard: from its .ends.npy when present, else by scanning for <|endoftext|>."""
    if os.path.exists(path + ".ends.npy"):
        return cut_from_ends(np.load(path + ".ends.npy"), want)
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    if want >= len(mm):
        return len(mm)
    ends = np.flatnonzero(mm[:want] == eot)
    return int(ends[-1]) + 1 if len(ends) else min(len(mm), want)


def mix_rows(rows: list[dict], spec: dict, cut) -> tuple[list[dict], dict, int]:
    """The mix over shard records (path relative to the index dir, tokens, docs, bytes, sha256, source, domain).
    `cut(row, want)` returns the document-aligned prefix of at most `want` tokens of that shard."""
    srcs = spec["sources"]
    if all("tokens" in s for s in srcs):
        total = float(sum(float(s["tokens"]) for s in srcs))
    else:
        wsum = sum(s["weight"] for s in srcs)
        if abs(wsum - 1.0) > 1e-6:
            raise ValueError(f"weights add to {wsum}, not 1")
        total = float(spec["total_tokens"])
    rng = random.Random(spec.get("seed", 0))
    shards, report = [], {}
    for s in srcs:
        max_rep = int(s.get("max_repeat", spec.get("max_repeat", 4)))
        mine = sorted((r for r in rows if r["source"] == s["name"] and r["tokens"] > 0), key=lambda r: r["path"])
        rng.shuffle(mine)
        avail = sum(r["tokens"] for r in mine)
        want = int(float(s["tokens"])) if "tokens" in s else int(s["weight"] * total)
        full = min(max_rep, want // max(1, avail))
        got = 0

        def add(r, use, rep):
            shards.append({"path": r["path"], "tokens": r["tokens"], "use": use, "repeat": rep, "domain": r["domain"],
                           "source": s["name"], "sha256": r["sha256"]})
        if full >= 1:
            for r in mine:
                add(r, r["tokens"], full)
            got = full * avail
        rest = want - got if full < max_rep else 0
        for r in mine:
            if rest <= 0:
                break
            use = int(cut(r, rest))
            if use > rest:  # its first document alone is longer than what is left: the target is an upper bound
                break
            if use <= 0:
                continue
            add(r, use, 1)
            got += use
            rest -= use
        report[s["name"]] = {"domain": s.get("domain", s["name"]), "target_tokens": want, "tokens": got,
                             "available_tokens": avail, "docs_available": sum(r["docs"] for r in mine),
                             "bytes_available": sum(r["bytes"] for r in mine), "shards_available": len(mine),
                             "full_passes": full, "short_by": max(0, want - got)}
    out_total = sum(v["tokens"] for v in report.values())
    for v in report.values():
        v["share"] = v["tokens"] / max(1, out_total)
    return shards, report, out_total


def write_index(out_dir: str, shards: list[dict], spec: dict, report: dict, total: int, eot: int, tokenizer: str,
                extra: dict | None = None) -> dict:
    idx = {"vocab_size": 65536, "eot": eot, "tokenizer": tokenizer, "shards": shards,
           "mix": {"spec": spec, "report": report, "tokens": total}, **(extra or {})}
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "index.json.tmp")
    json.dump(idx, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(out_dir, "index.json"))
    return idx


# ---------------------------------------------------------------- one machine: all steps
def pack(spec: dict, tok_path: str, out_dir: str, procs: int) -> dict:
    """All steps on one machine: scans and the plan for sources with `cptfilter` or `dedup`, tokenising, the mix."""
    import pyarrow.parquet as pq
    if os.path.isdir(tok_path):
        tok_path = os.path.join(tok_path, "tokenizer.json")
    hold = spec.get("holdout") or {}
    skip = hold.get("skip_row_groups")
    ekeys = load_eval_keys(hold.get("eval_jsonl") or [])
    t0 = time.time()
    files = {}
    for s in spec["sources"]:
        files[s["name"]] = sorted({p for g in s["files"] for p in glob.glob(g)})
        if not files[s["name"]]:
            raise FileNotFoundError(f"source {s['name']}: no file matches {s['files']}")
    keeps, plan_report, dropped = {}, {}, []
    planned = [s for s in spec["sources"] if s.get("cptfilter") or s.get("dedup")]
    if planned:
        scans, hts = [], []
        for s in planned:
            opt = {"text_column": s.get("text_column", "text"), "where": s.get("where"),
                   "host_column": s.get("host_column"), "cptfilter": bool(s.get("cptfilter")),
                   "eval_keys": sorted(ekeys)}
            for fp in files[s["name"]]:
                tab, ht, _ = scan_file(fp, opt, procs, skip)
                scans.append((s["name"], fp, tab))
                hts.append(ht)
        keeps, plan_report, dropped = plan(scans, hts, dedup=any(s.get("dedup") for s in planned))
    jobs = []
    for s in spec["sources"]:
        for fp in files[s["name"]]:
            jobs += file_jobs(fp, s, out_dir, skip, keeps.get(fp) if s in planned else None)
    print(f"{len(jobs)} jobs on {procs} processes", flush=True)
    rows = run_jobs(jobs, tok_path, procs, ekeys)
    for r in rows:
        r["path"] = os.path.relpath(r["path"], out_dir)
    _init(tok_path)
    shards, report, total = mix_rows(rows, spec, lambda r, want: _cut_at_doc(os.path.join(out_dir, r["path"]), want,
                                                                            _EOT))
    return write_index(out_dir, shards, spec, report, total, _EOT, os.path.abspath(tok_path),
                       {"plan": {"report": plan_report, "dropped_hosts": len(dropped)},
                        "pack_seconds": round(time.time() - t0, 1)})


def wrap(bins: list[str], domain: str, out_dir: str) -> dict:
    """Index existing uint16 token files (for example the Step 2 warm-up stream) as shards, used whole."""
    os.makedirs(out_dir, exist_ok=True)
    shards = []
    for b in bins:
        n = os.path.getsize(b) // 2
        h = hashlib.sha256()
        with open(b, "rb") as f:
            for blk in iter(lambda: f.read(1 << 24), b""):
                h.update(blk)
        shards.append({"path": os.path.relpath(os.path.abspath(b), os.path.abspath(out_dir)), "tokens": n, "use": n,
                       "repeat": 1, "domain": domain, "source": os.path.basename(b), "sha256": h.hexdigest()})
    idx = {"vocab_size": 65536, "shards": shards, "mix": {"wrapped": True, "tokens": sum(s["use"] for s in shards)}}
    json.dump(idx, open(os.path.join(out_dir, "index.json"), "w"), indent=1)
    return idx


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--spec", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--procs", type=int, default=os.cpu_count())
    m = sub.add_parser("mix", help="the mix from shard records (one JSON object per line, path relative to --out)")
    m.add_argument("--spec", required=True)
    m.add_argument("--records", required=True)
    m.add_argument("--ends-dir", required=True, help="dir holding <path>.ends.npy for the shards (fetched on demand)")
    m.add_argument("--out", required=True)
    m.add_argument("--eot", type=int, required=True)
    m.add_argument("--tokenizer-ref", default="")
    w = sub.add_parser("wrap")
    w.add_argument("--bin", action="append", required=True)
    w.add_argument("--domain", default="mixed")
    w.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        idx = pack(json.load(open(a.spec)), a.tokenizer, a.out, a.procs)
        print(json.dumps(idx["mix"]["report"], indent=1))
        print("PACK_OK", idx["mix"]["tokens"], "tokens in", idx["pack_seconds"], "s")
    elif a.cmd == "mix":
        spec = json.load(open(a.spec))
        rows = [json.loads(ln) for ln in open(a.records) if ln.strip()]
        shards, report, total = mix_rows(
            rows, spec, lambda r, want: cut_from_ends(np.load(os.path.join(a.ends_dir, r["path"] + ".ends.npy")), want))
        write_index(a.out, shards, spec, report, total, a.eot, a.tokenizer_ref)
        print(json.dumps(report, indent=1))
        print("MIX_OK", total, "tokens")
    else:
        idx = wrap(a.bin, a.domain, a.out)
        print("WRAP_OK", idx["mix"]["tokens"], "tokens")


if __name__ == "__main__":
    sys.exit(main())
