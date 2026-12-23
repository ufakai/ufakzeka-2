"""Generated Turkish maths for the gold cooldown pack: plain-text rendering, cleaning against the GSM8K test split
in English and Turkish, and near-duplicate removal inside the generated set.

Rendering. A row (`soru`, `cozum` as a list of step strings, `cevap` with the Turkish decimal comma) becomes the
problem, a line "Çözüm:", one step per line and a last line "Cevap: N". No chat markup.

GSM8K test cleaning (`Gsm8kIndex`), on every maths text of the pack:
- 13-gram: `decontam.web_pass` over an `EvalIndex` of every test question and answer (English and Turkish), the
  ufakzeka-1 matcher with its 8-word floor.
- near-duplicate (short problems only, the generated rows): number-masked word 5-gram shingles of the problem, Jaccard
  with any test question at least `TEST_JACCARD` (0.5), the rule the generator already used against the English test
  split; same-language only, since shingles do not cross languages.
- number sequence (generated rows only): the ordered numbers of a test question, at least `NUMSEQ_MIN` of them,
  found in the same order in the problem. This is the cross-language check: a Turkish adaptation of an English test
  problem keeps its numbers in order. Three-number sequences match too many fresh problems, so the floor is four.
Long web maths documents (FineMath) take the 13-gram pass only: a test problem inside a page is containment, which
the 13-gram pass finds and a document-level near-duplicate key does not.

Near-duplicates inside the generated set. The fresh set comes from 36 skills x 65 settings, so problems that differ
only in their numbers are expected. Key: the problem's words (`records.word_runs` on NFC text) with every digit run
masked to "0" and runs of masked numbers collapsed, so "1,5", "1.250" and "7" all read "0"; MinHash over word
5-grams (`dedup.minhash_of_words`, 112 permutations); candidates are rows sharing one of 37 bands of 3 values;
similarity is the MinHash estimate (share of equal values, standard error about 0.047 at 0.5). Clusters by
union-find over pairs at or above the threshold; the keeper prefers fresh rows (no GSM8K lineage), then the lowest
seeded hash of the id.

Threshold. `choose_threshold` reads the fresh rows' own labels: two fresh rows with different skills were asked for
different mathematics, so a flagged pair with different skills is a false positive. The threshold is the lowest
value of `GRID` at which at least `MIN_SAME_SKILL` (90%) of the flagged fresh pairs share their skill; 0.5 is the
floor, so near-duplicate means the same inside the set as against the test split. The build report keeps the whole
sweep (pairs, rows dropped and same-skill share per grid value) and sample pairs around the chosen value for a read.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np

from ..data.build import decontam as D
from ..data.build import dedup
from ..data.build.records import nfc, seeded_u64, word_runs

TEST_JACCARD = 0.5
NUMSEQ_MIN = 4
GRID = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
MIN_SAME_SKILL = 0.9
LSH_BANDS, LSH_ROWS = 37, 3          # 111 of the 112 MinHash values; P(candidate) 0.99 at J 0.5, 0.26 at J 0.2
MAX_BUCKET = 2000                    # a larger bucket is paired star-wise (each with its first member)
SEED = "gold_pack_v1-maths"
_CHAT = re.compile(r"<\|[a-z_]+\|>|<tool_call>|<think>|^\s*(user|assistant|system)\s*:", re.I | re.M)


# ---------------------------------------------------------------- rendering
def fmt_tr(x: float) -> str:
    """A number as the rows write it: an integer plainly, else at most two decimals with a comma."""
    if abs(x - round(x)) <= 1e-6 * max(1.0, abs(x)):
        return str(int(round(x)))
    return f"{x:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def render(row: dict) -> str:
    """Plain training text of one generated row; ValueError on a row that cannot be rendered cleanly."""
    soru = " ".join(str(row.get("soru") or "").split())
    steps = [" ".join(str(s).split()) for s in (row.get("cozum") or [])]
    steps = [s for s in steps if s]
    cevap = row.get("cevap")
    if isinstance(cevap, (int, float)) and not isinstance(cevap, bool):
        cevap = fmt_tr(float(cevap))
    cevap = " ".join(str(cevap or "").split())
    if not soru or not steps or not cevap:
        raise ValueError("empty field")
    text = soru + "\nÇözüm:\n" + "\n".join(steps) + "\nCevap: " + cevap
    if _CHAT.search(text):
        raise ValueError("chat markup")
    return text


# ---------------------------------------------------------------- the near-duplicate key
def masked_words(text: str) -> list[str]:
    """Words with every digit run masked to "0" and runs of masked numbers collapsed to one."""
    out: list[str] = []
    for w in word_runs(nfc(text)):
        if w.isdecimal():
            if out and out[-1] == "0":
                continue
            w = "0"
        out.append(w)
    return out


def shingle_set(text: str) -> set[int]:
    return dedup.shingles_of_words(masked_words(text))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def signature(text: str) -> np.ndarray:
    return np.asarray(dedup.minhash_of_words(masked_words(text)), dtype=np.uint64)


def _band_keys(sigs: np.ndarray) -> np.ndarray:
    """(n, LSH_BANDS) uint64 keys, one per band of LSH_ROWS values."""
    n = len(sigs)
    s = sigs[:, :LSH_BANDS * LSH_ROWS].reshape(n, LSH_BANDS, LSH_ROWS)
    with np.errstate(over="ignore"):
        k = s[:, :, 0].copy()
        for j in range(1, LSH_ROWS):
            k = k * np.uint64(0x9E3779B97F4A7C15) + s[:, :, j]
            k ^= k >> np.uint64(29)
    return k


def candidate_pairs(sigs: np.ndarray) -> np.ndarray:
    """(m, 2) int64 index pairs i < j that share at least one band key, each pair once."""
    if len(sigs) < 2:
        return np.zeros((0, 2), np.int64)
    keys = _band_keys(sigs)
    out = []
    for b in range(LSH_BANDS):
        order = np.argsort(keys[:, b], kind="stable")
        kb = keys[order, b]
        cut = np.flatnonzero(np.diff(kb)) + 1
        for g in np.split(order, cut):
            if len(g) < 2:
                continue
            g = np.sort(g)
            if len(g) > MAX_BUCKET:
                out.append(np.stack([np.full(len(g) - 1, g[0]), g[1:]], 1))
            else:
                i, j = np.triu_indices(len(g), 1)
                out.append(np.stack([g[i], g[j]], 1))
    if not out:
        return np.zeros((0, 2), np.int64)
    return np.unique(np.concatenate(out).astype(np.int64), axis=0)


def est_jaccard(sigs: np.ndarray, pairs: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    out = np.empty(len(pairs), np.float64)
    for a in range(0, len(pairs), chunk):
        p = pairs[a:a + chunk]
        out[a:a + chunk] = (sigs[p[:, 0]] == sigs[p[:, 1]]).mean(axis=1)
    return out


def choose_threshold(sim: np.ndarray, same_skill: np.ndarray, fresh_pair: np.ndarray, grid: Sequence[float] = GRID,
                     min_same: float = MIN_SAME_SKILL) -> tuple[float, list[dict]]:
    """(threshold, sweep): the lowest grid value whose flagged fresh pairs share their skill in at least `min_same`
    of cases; the last grid value if none does. Every grid value is reported."""
    sweep, pick = [], None
    for t in grid:
        f = sim >= t
        nf = int((f & fresh_pair).sum())
        share = float((f & fresh_pair & same_skill).sum() / nf) if nf else 1.0
        sweep.append({"threshold": t, "pairs": int(f.sum()), "fresh_pairs": nf, "same_skill_share": round(share, 4)})
        if pick is None and share >= min_same:
            pick = t
    return (pick if pick is not None else grid[-1]), sweep


class _UF:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, i: int) -> int:
        p = self.p
        r = i
        while p[r] != r:
            r = p[r]
        while p[i] != r:
            p[i], i = r, p[i]
        return r

    def union(self, i: int, j: int) -> None:
        a, b = self.find(i), self.find(j)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def near_dup_keep(ids: Sequence[str], fresh: np.ndarray, pairs: np.ndarray, sim: np.ndarray, tau: float
                  ) -> tuple[np.ndarray, dict[int, int]]:
    """Keep mask over the rows and, for each dropped row, the index of its cluster's keeper. Keeper: fresh first, then
    the lowest seeded hash of the id."""
    n = len(ids)
    uf = _UF(n)
    for i, j in pairs[sim >= tau]:
        uf.union(int(i), int(j))
    roots = np.fromiter((uf.find(i) for i in range(n)), np.int64, n)
    rank = [(0 if fresh[i] else 1, seeded_u64(SEED, "keeper", ids[i]), ids[i]) for i in range(n)]
    best: dict[int, int] = {}
    for i in range(n):
        r = int(roots[i])
        if r not in best or rank[i] < rank[best[r]]:
            best[r] = i
    keep = np.zeros(n, bool)
    dropped = {}
    for i in range(n):
        k = best[int(roots[i])]
        if k == i:
            keep[i] = True
        else:
            dropped[i] = k
    return keep, dropped


# ---------------------------------------------------------------- GSM8K test cleaning
class Gsm8kIndex:
    """The GSM8K test split in English and Turkish (`items`: (set id, language, question, answer))."""

    def __init__(self, items: Iterable[tuple[str, str, str, str]], numseq_min: int = NUMSEQ_MIN,
                 test_jaccard: float = TEST_JACCARD):
        items = list(items)
        sets: dict[tuple[str, str], list[str]] = {}
        for sid, lang, q, a in items:
            sets.setdefault((sid, lang), []).extend(x for x in (q, a) if x)
        self.index = D.EvalIndex.build(
            [D.EvalSet(sid, "test", None, texts, numeric=False, side=lang) for (sid, lang), texts in sets.items()],
            salt="")
        self.numseq: dict[int, set[tuple[str, ...]]] = {}
        self.inv: dict[int, list[int]] = {}
        self.sizes: list[int] = []
        self.numseq_min, self.test_jaccard = numseq_min, test_jaccard
        for _, _, q, _ in items:
            ns = D.number_sequence(q)
            if len(ns) >= numseq_min:
                self.numseq.setdefault(len(ns), set()).add(ns)
            s = shingle_set(q)
            j = len(self.sizes)
            self.sizes.append(len(s))
            for x in s:
                self.inv.setdefault(x, []).append(j)
        self.n_items = len(items)

    def check_doc(self, text: str) -> str | None:
        """13-gram pass only (web maths documents)."""
        return "gsm8k_13gram" if D.web_pass(text, self.index) else None

    def check_problem(self, text: str, question: str) -> str | None:
        """All three passes for a generated row: 13-gram on the whole text, near-duplicate and number sequence on the
        problem."""
        if D.web_pass(text, self.index):
            return "gsm8k_13gram"
        s = shingle_set(question)
        if s:
            hits: dict[int, int] = {}
            for x in s:
                for j in self.inv.get(x, ()):
                    hits[j] = hits.get(j, 0) + 1
            if any(c / (len(s) + self.sizes[j] - c) >= self.test_jaccard for j, c in hits.items()):
                return "gsm8k_near_dup"
        ns = D.number_sequence(question)
        for L, seqs in self.numseq.items():
            for i in range(len(ns) - L + 1):
                if tuple(ns[i:i + L]) in seqs:
                    return "gsm8k_numseq"
        return None
