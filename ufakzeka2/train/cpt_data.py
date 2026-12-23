"""Pre-tokenised CPT shards and the deterministic, exactly resumable sequence loader.

On disk (written by `cpt_pack.py`): a directory with `index.json` and shard files of uint16 token ids (the
vocabulary is 65,536, so every id fits), each document followed by <|endoftext|>. `index.json`:

    {"vocab_size": 65536, "eot": 65503, "shards": [
        {"path": "tr/000123.bin", "tokens": 268435456, "use": 268435456, "repeat": 1, "domain": "tr",
         "sha256": "..."}, ...], "mix": {...}}

`use` is the prefix of the shard that the mix takes (the last shard of a source is cut at a document boundary)
and `repeat` how many times its windows appear per epoch (a replay source smaller than its share). Each used
prefix is cut into windows of seq + 1 tokens with stride seq, so every token is a target once per repeat.

The loader lists all windows of an epoch (shard by shard, repeat by repeat) and visits them in the order of a
seeded permutation: numpy PCG64(seed, epoch). The position is (epoch, cursor), so a resume is exact by
construction; the batch at a cursor depends on nothing else. With world > 1 each rank takes its own contiguous
slice of every global batch (ready for DDP, not used by the single-GPU trainer).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

import numpy as np


def load_index(root: str) -> dict:
    with open(os.path.join(root, "index.json"), encoding="utf-8") as f:
        idx = json.load(f)
    if int(idx.get("vocab_size", 65536)) > 65536:
        raise ValueError("uint16 shards need a vocabulary of at most 65,536")
    return idx


@dataclass
class LoaderState:
    seed: int
    seq: int
    epoch: int = 0
    cursor: int = 0  # windows of this epoch already handed out (global, all ranks)

    def to_dict(self) -> dict:
        return {"seed": self.seed, "seq": self.seq, "epoch": self.epoch, "cursor": self.cursor}


class ShardLoader:
    """Global batches of `gbs` windows of seq + 1 tokens; `next_batch()` returns this rank's rows as int64."""

    def __init__(self, root: str, seq: int, gbs: int, seed: int = 0, rank: int = 0, world: int = 1,
                 state: dict | None = None):
        if gbs % world:
            raise ValueError("global batch must divide by world size")
        self.root, self.seq, self.gbs, self.rank, self.world = root, seq, gbs, rank, world
        self.index = load_index(root)
        self.maps: list[np.memmap] = []
        counts = []
        for sh in self.index["shards"]:
            mm = np.memmap(os.path.join(root, sh["path"]), dtype=np.uint16, mode="r")
            use = int(sh.get("use", sh["tokens"]))
            if use > len(mm):
                raise ValueError(f"{sh['path']}: index says {use} tokens, file has {len(mm)}")
            self.maps.append(mm)
            nwin = max(0, (use - 1) // seq)
            counts += [nwin] * int(sh.get("repeat", 1))
        self.vshard = np.repeat(np.arange(len(self.maps)), [int(s.get("repeat", 1)) for s in self.index["shards"]])
        self.cum = np.concatenate([[0], np.cumsum(np.asarray(counts, dtype=np.int64))])
        self.n_windows = int(self.cum[-1])
        if self.n_windows < gbs:
            raise ValueError(f"only {self.n_windows} windows of {seq + 1} tokens, global batch is {gbs}")
        st = state or {}
        if st and (st["seq"] != seq or st["seed"] != seed):
            raise ValueError(f"resume state was made with seq {st['seq']} seed {st['seed']}, now {seq} {seed}")
        self.state = LoaderState(seed=seed, seq=seq, epoch=int(st.get("epoch", 0)), cursor=int(st.get("cursor", 0)))
        self._perm_epoch, self._perm = -1, None

    @property
    def tokens_per_epoch(self) -> int:
        return self.n_windows * self.seq

    def _permutation(self) -> np.ndarray:
        if self._perm_epoch != self.state.epoch:
            rng = np.random.Generator(np.random.PCG64([self.state.seed, self.state.epoch]))
            self._perm = rng.permutation(self.n_windows)
            self._perm_epoch = self.state.epoch
        return self._perm

    def window(self, gid: int) -> np.ndarray:
        """Tokens of global window id `gid` (seq + 1 of them)."""
        v = int(np.searchsorted(self.cum, gid, side="right") - 1)
        off = (gid - int(self.cum[v])) * self.seq
        return self.maps[int(self.vshard[v])][off:off + self.seq + 1].astype(np.int64)

    def where(self) -> dict:
        """The position for logs and checkpoints: epoch, cursor and the shard and offset of the next window."""
        d = self.state.to_dict()
        if self.state.cursor < self.n_windows:
            gid = int(self._permutation()[self.state.cursor])
            v = int(np.searchsorted(self.cum, gid, side="right") - 1)
            d.update(next_shard=self.index["shards"][int(self.vshard[v])]["path"],
                     next_offset=(gid - int(self.cum[v])) * self.seq)
        return d

    def next_batch(self) -> np.ndarray:
        if self.state.cursor + self.gbs > self.n_windows:  # drop the ragged tail, next epoch
            self.state.epoch += 1
            self.state.cursor = 0
        perm = self._permutation()
        per = self.gbs // self.world
        c0 = self.state.cursor + self.rank * per
        ids = perm[c0:c0 + per]
        out = np.empty((per, self.seq + 1), dtype=np.int64)
        for r, gid in enumerate(ids):
            out[r] = self.window(int(gid))
        self.state.cursor += self.gbs
        return out


def lr_mult(step: int, warmup: int, total: int, min_frac: float, decay_start: int | None = None) -> float:
    """LR multiplier of optimiser step `step` (0-based). Linear warm-up, then either a cosine to min_frac over the
    rest (decay_start None), or constant 1.0 for steps below decay_start and a 1 - sqrt(progress) cooldown to
    min_frac from decay_start to total (warm-up, stable, decay)."""
    if step < warmup:
        return (step + 1) / warmup
    if decay_start is None:
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * p))
    if step < decay_start:
        return 1.0
    p = min(1.0, (step - decay_start + 1) / max(1, total - decay_start))
    return min_frac + (1 - min_frac) * (1 - math.sqrt(p))
