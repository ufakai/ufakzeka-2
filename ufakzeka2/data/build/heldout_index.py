"""The evaluation and benchmark sets held out of training, by hub id and split (`heldout_index.tsv`).

Two uses:
- the held-out index registers every entry (`required_sets`), so an item found in crawled or other training text is
  removed wherever it occurs (`decontam.HELDOUT_REQUIRED`);
- no training-side reader may take an entry as a training source (`refuse_training`): the pretraining registry, the
  post-training registry and the stage 1 hub listings call it, and only the held-out role (`ROLE_HELDOUT`, written
  under the `eval/` prefix on the object store) may fetch one.

An entry with splits `*` is held out whole; otherwise only the named splits are (`test*` matches every split whose
name starts with `test`), and the other splits of that repository may be a training set's (When2Call `train_sft`,
guardrail-tr `train`, megazeka `train`).
"""

from __future__ import annotations

import fnmatch
import os
from dataclasses import dataclass

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heldout_index.tsv")
ROLE_HELDOUT = "heldout"
EVAL_PREFIX = "eval"          # the object store: ufakzeka-2/eval/<source>/<revision>/<path>, never under raw/


class HeldOut(RuntimeError):
    """An evaluation or benchmark set asked for as a training source."""


@dataclass(frozen=True)
class Entry:
    hub_id: str
    splits: tuple[str, ...]
    hash_only: bool
    where: tuple[str, ...]
    label: str

    @property
    def whole(self) -> bool:
        return self.splits == ("*",)

    def covers(self, split: str | None) -> bool:
        if self.whole:
            return True
        if split is None:            # a reader that names no split: refused only for a set held out whole; a
            return False             # repository with held-out splits is read by split (its readers name them)
        return any(fnmatch.fnmatch(split, s) for s in self.splits)


def load(path: str = PATH) -> tuple[Entry, ...]:
    out = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip() or ln.startswith("hub_id\t"):
                continue
            hub_id, splits, hash_only, where, label = ln.rstrip("\n").split("\t")
            out.append(Entry(hub_id, tuple(s.strip() for s in splits.split(",")), hash_only == "Y",
                             tuple(where.split(",")), label))
    return tuple(out)


ENTRIES: tuple[Entry, ...] = load()
BY_ID = {e.hub_id.lower(): e for e in ENTRIES}


def entry(hub_id: str) -> Entry | None:
    return BY_ID.get(str(hub_id).lower())


def is_held_out(hub_id: str, split: str | None = None) -> bool:
    e = entry(hub_id)
    return e is not None and e.covers(split)


def refuse_training(hub_id: str, split: str | None = None, what: str = "a training source") -> None:
    """Raise `HeldOut` when `hub_id` (at `split`, or as a whole when None) is held out of training."""
    e = entry(hub_id)
    if e is not None and e.covers(split):
        raise HeldOut(f"{hub_id}{'' if split is None else ' split ' + split} is an evaluation set ({e.label}, "
                      f"{','.join(e.where)}): never {what}; only the held-out index may read it")


def required_sets():
    """Every hub entry as a `decontam.RequiredSet` of the held-out index (URL entries are read on the day by hand)."""
    from .decontam import ALL_SPLITS, RequiredSet
    out = []
    for e in ENTRIES:
        if e.hub_id.startswith("url:"):
            continue
        for s in e.splits:
            out.append(RequiredSet(e.hub_id, ALL_SPLITS if s == "*" else s))
    return tuple(out)
