"""SFT pack reader and the deterministic, exactly resumable step plan.

Pack layout (the object store `ufakzeka-2/step6/sft_pack_v1/`, built on a cloud machine): per split `train` and `val`, shards
`<split>-NNNNN.tokens.u16` (flat uint16 ids), `<split>-NNNNN.mask.u8` (1 where the token carries loss),
`<split>-NNNNN.ends.i64` (cumulative end offset of each example in the shard), `<split>-NNNNN.meta.jsonl` (one row
per example: id, family, source, n_tokens, n_loss, and optionally `mask_assistant` or `masked_turns`, the 0-based
ordinals of assistant turns masked on purpose); `slice5.json` (5% list of train example ids) and `manifest.json` (size and sha256 per file,
counts, tokenizer hash, template hash). Examples are at most `max_tokens` (MAX_TOKENS, 4,096, by default;
`--max-tokens` raises it, with buckets to match).

Batching. Each example is its own row, right-padded, causal attention, no attention mask: with right padding every
real token sees only real tokens before it (SDPA's causal mask in the softmax layers; the Gated DeltaNet recurrence
and its short causal convolution run left to right), so padding changes only padded positions, whose targets carry
no loss. No cross-example packing: that needs per-document state resets in the linear-attention kernels and a
varlen path through the softmax layers, which this trainer does not have, so it would leak context between
examples. Length bucketing keeps the padding small instead.

A row of bucket L holds up to L + 1 tokens: the model reads the first L and predicts the next L. A micro-batch holds
`mb_tokens // L` rows of one bucket (a fixed shape per bucket, so a compiled layer sees one static shape per bucket);
a step is `n_micro` micro-batches (a fixed compute per step, so the throughput guard compares like with like).

Plan of epoch e: the examples (or the `--subset` ones) in the order of numpy PCG64([seed, e]); cut into groups of
`group` examples; inside a group each example goes to the smallest bucket that holds it, each bucket is cut into
micro-batches, and the group's micro-batches are shuffled with the same generator; consecutive micro-batches form
steps. The last micro-batch of a bucket in a group may be partly empty (rows of padding with no loss); the last step
of an epoch may hold fewer micro-batches. The position is (epoch, step in epoch): the batch at a position depends on
nothing else, so a resume is exact by construction.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass

import numpy as np

MAX_TOKENS = 4096
DEFAULT_BUCKETS = (128, 256, 384, 512, 768, 1024, 1280, 1536, 2048, 2560, 3072, 4096)
SHARD_RE = re.compile(r"^(train|val)-(\d{5})\.(tokens\.u16|mask\.u8|ends\.i64|meta\.jsonl)$")
KINDS = ("tokens.u16", "mask.u8", "ends.i64", "meta.jsonl")


def shard_files(root: str, split: str) -> list[dict[str, str]]:
    """The shards of one split, each a dict kind -> file name, in shard order; refuses a shard with a missing file."""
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


def load_subset(path: str) -> set[str]:
    obj = json.load(open(path, encoding="utf-8"))
    ids = obj.get("ids", obj.get("train_ids")) if isinstance(obj, dict) else obj
    if not isinstance(ids, list) or not ids:
        raise ValueError(f"{path}: expected a list of example ids (or {{'ids': [...]}})")
    return {str(x) for x in ids}


class PackSplit:
    """One split of the pack, memory-mapped. Example i is (tokens int64, mask uint8) of length `length[i]`."""

    def __init__(self, root: str, split: str, subset: set[str] | None = None, max_tokens: int = MAX_TOKENS):
        self.root, self.split = root, split
        self.files = shard_files(root, split)
        self.tok_maps, self.mask_maps = [], []
        shard, start, length, fam, ids, src, n_loss_meta, masked = [], [], [], [], [], [], [], []
        self.families: list[str] = []
        fam_idx: dict[str, int] = {}
        for s, fs in enumerate(self.files):
            tk = np.memmap(os.path.join(root, fs["tokens.u16"]), dtype=np.uint16, mode="r")
            mk = np.memmap(os.path.join(root, fs["mask.u8"]), dtype=np.uint8, mode="r")
            ends = np.fromfile(os.path.join(root, fs["ends.i64"]), dtype=np.int64)
            if len(tk) != len(mk):
                raise ValueError(f"{fs['tokens.u16']}: {len(tk)} tokens but {len(mk)} mask bytes")
            if len(ends) == 0 or ends[-1] != len(tk) or np.any(np.diff(np.concatenate([[0], ends])) <= 0):
                raise ValueError(f"{fs['ends.i64']}: ends must rise strictly and end at {len(tk)}")
            rows = [json.loads(ln) for ln in open(os.path.join(root, fs["meta.jsonl"]), encoding="utf-8") if ln.strip()]
            if len(rows) != len(ends):
                raise ValueError(f"{fs['meta.jsonl']}: {len(rows)} rows for {len(ends)} examples")
            st = np.concatenate([[0], ends[:-1]])
            for j, r in enumerate(rows):
                n = int(ends[j] - st[j])
                if int(r.get("n_tokens", n)) != n:
                    raise ValueError(f"{r.get('id')}: meta n_tokens {r.get('n_tokens')} but {n} in the shard")
                if subset is not None and str(r["id"]) not in subset:
                    continue
                f = str(r.get("family", "unknown"))
                if f not in fam_idx:
                    fam_idx[f] = len(self.families)
                    self.families.append(f)
                shard.append(s)
                start.append(int(st[j]))
                length.append(n)
                fam.append(fam_idx[f])
                ids.append(str(r["id"]))
                src.append(str(r.get("source", "")))
                n_loss_meta.append(int(r.get("n_loss", -1)))
                masked.append(tuple(int(x) for x in (r.get("masked_turns") or r.get("mask_assistant") or ())))
            self.tok_maps.append(tk)
            self.mask_maps.append(mk)
        if not ids:
            raise ValueError(f"{split}: no examples (subset empty or not matching)")
        self.shard = np.asarray(shard, dtype=np.int32)
        self.start = np.asarray(start, dtype=np.int64)
        self.length = np.asarray(length, dtype=np.int64)
        self.family = np.asarray(fam, dtype=np.int32)
        self.ids, self.source, self.n_loss_meta, self.masked_turns = ids, src, n_loss_meta, masked
        if int(self.length.max()) > max_tokens:
            raise ValueError(f"{split}: an example has {int(self.length.max())} tokens, over {max_tokens}")
        if subset is not None:
            missing = len(subset) - len(set(ids))
            if missing:
                raise ValueError(f"{split}: {missing} subset ids not found in the pack")

    def __len__(self) -> int:
        return len(self.ids)

    def example(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        s, a, n = int(self.shard[i]), int(self.start[i]), int(self.length[i])
        return self.tok_maps[s][a:a + n].astype(np.int64), np.asarray(self.mask_maps[s][a:a + n], dtype=np.uint8)

    def n_loss(self, i: int) -> int:
        """Loss-carrying targets of example i: mask positions 1..n-1 (the first token is never a target)."""
        return int(self.example(i)[1][1:].sum())


def bucket_for(n_tokens: int, buckets=DEFAULT_BUCKETS) -> int:
    """Smallest bucket L whose row (L + 1 tokens) holds the example."""
    for L in buckets:
        if n_tokens <= L + 1:
            return L
    raise ValueError(f"example of {n_tokens} tokens is longer than the largest bucket {buckets[-1]} + 1")


def rows_for(L: int, mb_tokens: int) -> int:
    return max(1, mb_tokens // L)


@dataclass(frozen=True)
class Micro:
    L: int
    idx: tuple[int, ...]   # example indices; len(idx) <= rows_for(L)


def epoch_plan(lengths: np.ndarray, seed: int, epoch: int, buckets=DEFAULT_BUCKETS, mb_tokens: int = 16384,
               n_micro: int = 8, group: int = 16384, fixed_order: bool = False) -> list[list[Micro]]:
    """Steps of one epoch, each a list of micro-batches (see the module docstring)."""
    rng = np.random.Generator(np.random.PCG64([seed, epoch]))
    n = len(lengths)
    perm = np.arange(n) if fixed_order else rng.permutation(n)
    micros: list[Micro] = []
    bucket_of = np.asarray([bucket_for(int(x), buckets) for x in lengths])
    for g0 in range(0, n, group):
        grp = perm[g0:g0 + group]
        mbs: list[Micro] = []
        for L in buckets:
            members = grp[bucket_of[grp] == L]
            r = rows_for(L, mb_tokens)
            mbs += [Micro(L, tuple(int(x) for x in members[k:k + r])) for k in range(0, len(members), r)]
        order = np.arange(len(mbs)) if fixed_order else rng.permutation(len(mbs))
        micros += [mbs[j] for j in order]
    return [micros[k:k + n_micro] for k in range(0, len(micros), n_micro)]


def plan_digest(plans: list[list[list[Micro]]]) -> str:
    h = hashlib.sha256()
    for e, steps in enumerate(plans):
        for s, st in enumerate(steps):
            for mb in st:
                h.update(f"{e}.{s}.{mb.L}:".encode())
                h.update(np.asarray(mb.idx, dtype=np.int64).tobytes())
    return h.hexdigest()


def assemble(split: PackSplit, mb: Micro, mb_tokens: int, pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    """One micro-batch as (ids int64, mask uint8), both (rows, L + 1); empty rows are padding with no loss."""
    R = rows_for(mb.L, mb_tokens)
    x = np.full((R, mb.L + 1), pad_id, dtype=np.int64)
    m = np.zeros((R, mb.L + 1), dtype=np.uint8)
    for r, i in enumerate(mb.idx):
        t, k = split.example(i)
        x[r, :len(t)] = t
        m[r, :len(k)] = k
    return x, m


def val_selection(split: PackSplit, per_family: int, seed: int) -> np.ndarray:
    """Up to `per_family` validation examples per family, the first ones in a seeded order (fixed for the run)."""
    rng = np.random.Generator(np.random.PCG64([seed, 10_000]))
    order = rng.permutation(len(split))
    take, seen = [], {}
    for i in order:
        f = int(split.family[i])
        if seen.get(f, 0) < per_family:
            seen[f] = seen.get(f, 0) + 1
            take.append(int(i))
    return np.asarray(sorted(take), dtype=np.int64)
