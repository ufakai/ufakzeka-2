"""Decontamination hashes and passes of the decontamination rule that this code owns.

- 13-gram (web tiers, ufakzeka-1's matcher with its 8-word floor) and 8-gram hashes, computed on the
  text of the documents selected for the mix (`web_pass`, `tulu_rule`); stage1 stores no n-gram hashes, the same functions on the same text give the same result.
- The eval index: n-gram hashes of every eval item (both sides of every translation), with safety
  sets entering as salted hashes only.
- The number-sequence pass for GSM8K-style items and the Tulu 3 rule for SFT-like rows.
- Words are lower-cased letter runs and digit runs (`records.word_runs`), ufakzeka-1's split.
- `decon` itself (allenai/decon, pinned commit) and LaBSE are external: `DeconRunner` and
  `Embedder` are the interfaces; `calibrate_threshold` implements both threshold rules.
- The manifest `data/decontam_index.yaml` (decon's evals.yaml plus the entries the other passes
  need) and its assertions: every named id and split present, indexed count equal to set size,
  every row decon skipped covered by another pass.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .records import word_runs

_NUM = re.compile(r"\d+(?:[.,]\d+)*")
NGRAM_WEB = 13
NGRAM_SFT = 8
WORD_FLOOR = 8


def norm_words(text: str) -> list[str]:
    return word_runs(text)


def _h(s: str, salt: str = "") -> int:
    return int.from_bytes(hashlib.blake2b((salt + s).encode("utf-8"), digest_size=8).digest(), "little")


def ngram_hashes(text: str, n: int, floor: int | None = None, salt: str = "") -> list[int]:
    """Sorted unique n-gram hashes. With a floor, a text of floor..n-1 words yields one hash of the
    whole text (so a short item can still be matched); a text under the floor yields none."""
    return ngram_hashes_of_words(norm_words(text), n, floor, salt)


def ngram_hashes_of_words(w: Sequence[str], n: int, floor: int | None = None, salt: str = "") -> list[int]:
    """`ngram_hashes` on words already split (`norm_words`), so one split serves several uses; the hash is `_h`
    written out inline (called once per word position)."""
    if len(w) >= n:
        grams = {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    elif floor is not None and len(w) >= floor:
        grams = {" ".join(w)}
    else:
        return []
    store, fb = hashlib.blake2b, int.from_bytes
    return sorted({fb(store((salt + g).encode("utf-8"), digest_size=8).digest(), "little") for g in grams})


def short_item_grams(text: str, n: int, floor: int) -> set[int]:
    """Training-side counterpart of the floor rule: every floor..n-1-word window, so a short eval
    item (hashed whole) is found inside a long training text."""
    return short_item_grams_of_words(norm_words(text), n, floor)


def short_item_grams_of_words(w: Sequence[str], n: int, floor: int) -> set[int]:
    out = set()
    for k in range(floor, n):
        out |= {_h(" ".join(w[i:i + k])) for i in range(len(w) - k + 1)}
    return out


def number_sequence(text: str) -> tuple[str, ...]:
    return tuple(m.group().replace(",", ".") for m in _NUM.finditer(text))


@dataclass
class EvalSet:
    id: str                    # hub id or our suite name
    split: str
    config: str | None
    items: list[str]           # texts (questions, answers, passages as separate items)
    safety: bool = False       # enters as salted hashes only
    numeric: bool = False      # GSM8K-style: also matched on the ordered number sequence
    side: str = "tr"           # "tr", "en" or the translation side


@dataclass
class EvalIndex:
    salt: str
    grams13: dict[int, set[str]] = field(default_factory=dict)  # hash -> eval item ids
    short_items: dict[int, set[str]] = field(default_factory=dict)
    grams8: dict[int, set[str]] = field(default_factory=dict)
    numseq: dict[tuple, set[str]] = field(default_factory=dict)
    item_grams8: dict[str, list[list[int]]] = field(default_factory=dict)
    indexed: dict[str, int] = field(default_factory=dict)
    sizes: dict[str, int] = field(default_factory=dict)

    @staticmethod
    def set_key(s: EvalSet) -> str:
        return f"{s.id}|{s.config or ''}|{s.split}|{s.side}"

    @classmethod
    def build(cls, sets: Iterable[EvalSet], salt: str) -> "EvalIndex":
        idx = cls(salt)
        for s in sets:
            k = cls.set_key(s)
            idx.sizes[k] = len(s.items)
            n_indexed = 0
            idx.item_grams8[k] = []
            for i, it in enumerate(s.items):
                item = f"{k}#{i}"
                g13 = ngram_hashes(it, NGRAM_WEB)
                gshort = [] if g13 else ngram_hashes(it, NGRAM_WEB, WORD_FLOOR)
                g8 = ngram_hashes(it, NGRAM_SFT)
                for g in g13:
                    idx.grams13.setdefault(g, set()).add(item)
                for g in gshort:
                    idx.short_items.setdefault(g, set()).add(item)
                for g in g8:
                    idx.grams8.setdefault(g, set()).add(item)
                idx.item_grams8[k].append(g8)
                if s.numeric:
                    ns = number_sequence(it)
                    if len(ns) >= 3:
                        idx.numseq.setdefault(ns, set()).add(item)
                if g13 or gshort or g8:
                    n_indexed += 1
            idx.indexed[k] = n_indexed
        return idx


    def to_bytes(self) -> bytes:
        """The index as canonical JSON (keys sorted), so a session reads the index built locally, digest-checked."""
        def m(d):
            return {str(k): sorted(v) for k, v in d.items()}
        return json.dumps({"salt": self.salt, "grams13": m(self.grams13), "short_items": m(self.short_items),
                           "grams8": m(self.grams8), "numseq": [[list(k), sorted(v)] for k, v in self.numseq.items()],
                           "item_grams8": self.item_grams8, "indexed": self.indexed, "sizes": self.sizes},
                          sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, b: bytes) -> "EvalIndex":
        d = json.loads(b)
        def m(x):
            return {int(k): set(v) for k, v in x.items()}
        return cls(d["salt"], m(d["grams13"]), m(d["short_items"]), m(d["grams8"]),
                   {tuple(k): set(v) for k, v in d["numseq"]}, d["item_grams8"], d["indexed"], d["sizes"])


def set_of(item: str) -> str:
    return item.rsplit("#", 1)[0]


@dataclass
class Hit:
    pass_name: str
    items: set[str]  # "<set key>#<item index>"

    @property
    def eval_sets(self) -> set[str]:
        return {set_of(i) for i in self.items}


def web_pass(text: str, idx: EvalIndex) -> Hit | None:
    """v1's 13-gram matcher with the 8-word floor, on the document's text (its 13-gram hashes computed here, as
    `ngram_hashes` gives them)."""
    w = norm_words(text)
    sets: set[str] = set()
    for g in ngram_hashes_of_words(w, NGRAM_WEB):
        sets |= idx.grams13.get(g, set())
    if idx.short_items:
        for g in short_item_grams_of_words(w, NGRAM_WEB, WORD_FLOOR):
            sets |= idx.short_items.get(g, set())
    return Hit("13gram", sets) if sets else None


def number_pass(text: str, idx: EvalIndex) -> Hit | None:
    ns = number_sequence(text)
    sets: set[str] = set()
    for L in {len(k) for k in idx.numseq}:
        for i in range(len(ns) - L + 1):
            sets |= idx.numseq.get(tuple(ns[i:i + L]), set())
    return Hit("numseq", sets) if sets else None


def tulu_rule(user_turns_text: str, idx: EvalIndex) -> Hit | None:
    """An eval item is contaminated when over 50% of its 8-grams lie in 8-grams shared with the
    user turns of one training row; items under 8 tokens are left to decon and LaBSE."""
    row = set(ngram_hashes(user_turns_text, NGRAM_SFT))
    sets = set()
    for k, items in idx.item_grams8.items():
        for i, g8 in enumerate(items):
            if g8 and sum(1 for g in g8 if g in row) / len(g8) > 0.5:
                sets.add(f"{k}#{i}")
    return Hit("tulu8", sets) if sets else None


def salted_digest(text: str, salt: str) -> str:
    """Safety eval items leave the ephemeral session only as salted digests."""
    return hashlib.sha256((salt + "\x00" + " ".join(norm_words(text))).encode("utf-8")).hexdigest()


# --- external passes --------------------------------------------------------------------------

class DeconRunner(Protocol):
    commit: str

    def run(self, rows: Iterable[tuple[str, str]], evals_yaml: str, settings: dict) -> dict:
        """Returns {'contaminated': {row_id: [eval ids]}, 'skipped_short': [row_id, ...],
        'indexed': {eval key: count}}."""


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """L2-normalised vectors."""


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b)))


def calibrate_threshold(pos_scores: Sequence[float], neg_scores: Sequence[float], min_recall: float,
                        max_flag_rate: float) -> float | None:
    """The highest threshold whose recall on known positives is at least min_recall, if it flags
    under max_flag_rate of the negatives; None if no threshold satisfies both.
    LaBSE: 200 known translation pairs, 95%, under 1% of 2,000 random non-pairs.
    decon: 200 planted items, 95% in each length half (call once per half), under 0.1% of 100k."""
    cands = sorted(set(pos_scores), reverse=True)
    for t in cands:
        rec = sum(1 for s in pos_scores if s >= t) / len(pos_scores)
        if rec >= min_recall:
            flag = sum(1 for s in neg_scores if s >= t) / max(len(neg_scores), 1)
            return t if flag < max_flag_rate else None
    return None


def decon_coverage(skipped: Iterable[str], covered_by_other_passes: set[str]) -> list[str]:
    """Every training row decon skipped as too short must be covered by the 13-gram, 8-gram or
    LaBSE pass."""
    miss = [r for r in skipped if r not in covered_by_other_passes]
    return [f"{len(miss)} rows skipped by decon are covered by no other pass"] if miss else []


# --- the index manifest -----------------------------------------------------------------------

ALL_CONFIGS = "*"  # every config the hub serves, read on the day


@dataclass(frozen=True)
class RequiredSet:
    id: str
    split: str
    config: str | None = None


# The English evaluation sets, by hub id, read on the hub on 2026-11-22 and pinned to the commit
# sha read at download; splits are re-read on the day. The last three are for decontamination
# only, because maths sources of the decay slot sit near them.
ENGLISH_REQUIRED: tuple[RequiredSet, ...] = (
    RequiredSet("cais/mmlu", "test", "all"),
    RequiredSet("Rowan/hellaswag", "validation"),
    RequiredSet("allenai/ai2_arc", "test", "ARC-Challenge"),
    RequiredSet("allenai/ai2_arc", "test", "ARC-Easy"),
    RequiredSet("openai/gsm8k", "test", "main"),
    RequiredSet("google/IFEval", "train"),          # its one split
    RequiredSet("evalplus/humanevalplus", "test"),
    RequiredSet("evalplus/mbppplus", "test"),
    RequiredSet("EleutherAI/hendrycks_math", "test", ALL_CONFIGS),
    RequiredSet("HuggingFaceH4/MATH-500", "test"),
    RequiredSet("juletxara/mgsm", "test", ALL_CONFIGS),
)


# Added sets: the held-out splits of the new training sets and the
# evaluation-only CrisisLineBench. Split names marked with TEST_SPLITS or ALL_SPLITS are read on
# the day (`served_splits`). The BFCL sets that When2Call's test split draws on are added by id
# once read on the day.
TEST_SPLITS = "test*"   # every split whose name starts with "test" (megazeka: `test_gercek` included)
ALL_SPLITS = "**"       # every split the hub serves
ROUND_Z_REQUIRED: tuple[RequiredSet, ...] = (
    RequiredSet("nvidia/When2Call", "test"),
    RequiredSet("pandakingpunc/megazeka-kesir-tr-steps", TEST_SPLITS),
    RequiredSet("pandakingpunc/megazeka-denklem-tr-steps", TEST_SPLITS),
    RequiredSet("realoleg/CrisisLineBench", ALL_SPLITS),
)


def heldout_required() -> tuple[RequiredSet, ...]:
    """ Every evaluation and benchmark set we listed by hub id and
    split (`heldout_index.tsv`), indexed so their items are removed from training text wherever they occur."""
    from .heldout_index import required_sets
    return required_sets()


def all_required() -> tuple[RequiredSet, ...]:
    """The whole held-out index requirement: the English sets, the added sets' splits and the held-out index."""
    seen, out = set(), []
    for r in ENGLISH_REQUIRED + ROUND_Z_REQUIRED + heldout_required():
        if (r.id, r.split, r.config) not in seen:
            seen.add((r.id, r.split, r.config))
            out.append(r)
    return tuple(out)


# the abstain-weight preflight's development prompts, written from
# the knowledge families' descriptions with the scenario suite before deduplication, are an own held-out suite of the
# held-out index: the named-entity candidate pool and the fictitious-entity twins, by our suite names, every item
# indexed, so no pretraining document, fine-tuning row or preference pair carries one.
ABSTAIN_DEV_REQUIRED: tuple[RequiredSet, ...] = (
    RequiredSet("ufakzeka2/abstain_dev_candidates", "heldout"),
    RequiredSet("ufakzeka2/abstain_dev_twins", "heldout"),
)


def expand_splits(required: Iterable[RequiredSet], served_splits: dict[str, Sequence[str]] | None
                  ) -> tuple[list[RequiredSet], list[str]]:
    """Replace a split marker by the splits read on the day; a marker with no reading is a failure."""
    out, bad = [], []
    for r in required:
        if r.split not in (TEST_SPLITS, ALL_SPLITS):
            out.append(r)
            continue
        got = list((served_splits or {}).get(r.id) or ())
        if r.split == TEST_SPLITS:
            got = [s for s in got if s.startswith("test")]
        if not got:
            bad.append(f"{r.id}: the splits the hub serves were not read")
        out += [RequiredSet(r.id, s, r.config) for s in got]
    return out, bad


def write_index_manifest(path: str, sets: Sequence[EvalSet], decon_commit: str, settings: dict,
                         extra: dict | None = None) -> dict:
    """`data/decontam_index.yaml`, written as JSON (a subset of YAML 1.2) so no YAML library is
    needed; config and split exactly as served."""
    m = {
        "decon_commit": decon_commit,
        "decon_settings": settings,
        "evals": [{"id": s.id, "config": s.config, "split": s.split, "side": s.side, "n_items": len(s.items),
                   "safety_salted": s.safety, "numeric": s.numeric} for s in sets],
        **(extra or {}),
    }
    with open(path, "w") as f:
        json.dump(m, f, indent=1, sort_keys=True, ensure_ascii=False)
    return m


def check_index_manifest(manifest: dict, required: Iterable[RequiredSet], indexed: dict[str, int],
                         served_configs: dict[str, Sequence[str]] | None = None,
                         served_splits: dict[str, Sequence[str]] | None = None) -> list[str]:
    """The check fails if any required id or split is missing, or if an indexed count differs from the
    set size. A required set with every config (`ALL_CONFIGS`) needs the configs the hub serves,
    read on the day (`served_configs`), each present; a split marker (`TEST_SPLITS`,
    `ALL_SPLITS`) needs the splits read on the day (`served_splits`)."""
    required, bad = expand_splits(required, served_splits)
    have = {(e["id"], e["split"], e.get("config")) for e in manifest["evals"]}
    have_loose = {(e["id"], e["split"]) for e in manifest["evals"]}
    for r in required:
        if r.config == ALL_CONFIGS:
            cfgs = (served_configs or {}).get(r.id)
            if not cfgs:
                bad.append(f"{r.id}: the configs the hub serves were not read")
                continue
            for c in cfgs:
                if (r.id, r.split, c) not in have:
                    bad.append(f"missing from the index manifest: {r.id} {c} {r.split}")
            continue
        if (r.id, r.split, r.config) not in have and not (r.config is None and (r.id, r.split) in have_loose):
            bad.append(f"missing from the index manifest: {r.id} {r.config or ''} {r.split}".rstrip())
    for e in manifest["evals"]:
        k = f"{e['id']}|{e.get('config') or ''}|{e['split']}|{e['side']}"
        if indexed.get(k) != e["n_items"]:
            bad.append(f"{k}: indexed {indexed.get(k)} of {e['n_items']} items")
    if not manifest.get("decon_commit"):
        bad.append("decon commit not recorded")
    return bad


def unexposed_list(raw_texts: Iterable[str], idx: EvalIndex) -> dict[str, int]:
    """Eval items with a 13-gram hit in the raw, pre-decontamination Turkish sources (for the
    web-unexposed subsets): item id -> number of hitting raw documents."""
    out: dict[str, int] = {}
    for t in raw_texts:
        hit = web_pass(t, idx)
        for k in (hit.items if hit else ()):
            out[k] = out.get(k, 0) + 1
    return out
