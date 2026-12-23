"""Exact and near-duplicate hashing and their order-independent resolution.

MinHash over word 5-grams of the lower-cased NFC text split into letter runs and digit runs
(`records.word_runs`, ufakzeka-1's decontamination split), 64-bit shingle hashes, 14 bands of 8
rows (112 permutations), which puts the collision threshold near the targeted ~0.75 Jaccard
((1/14)^(1/8) = 0.72). Hash functions are seeded and fixed, so a signature depends only on the
text.

Shingle hash (`shingle_hashes`): each distinct word is hashed once to 64 bits (blake2b, 8-byte
digest of its UTF-8 bytes); the hash of a window of m words (m = 5, or the whole word list when a
document has fewer than 5 words) chains them in order, acc = w1, then acc = fmix64(acc * K + w_j)
for j = 2..m with K = 0x9E3779B97F4A7C15 and fmix64 MurmurHash3's 64-bit finaliser (a bijection
with full avalanche), all modulo 2^64. The chain is order-sensitive and runs in numpy over all
windows at once. Permutations: h_i(x) = ((a_i * x + b_i) mod 2^64) mod (2^61 - 1), datatrove's
family, minimum over every window (a repeated shingle does not change a minimum, so no set is
built).

Band keys (`band_keys`): the 14 bands of a signature reduce to 14 unsigned 64-bit
values, kept in band order (the position is the band index). Band i's key is the 8-byte blake2b
digest, read as a big-endian integer, of the band's 8 values written in decimal and joined by
commas, the very digest the earlier string key "<i>:<16 hex digits>" carried, so a key value and
its position map one to one onto that string and equal keys are exactly equal strings: clusters
from stored keys equal clusters from full signatures, document for document. Stage1 stores these
14 keys (112 bytes) instead of the 112-value signature (896 bytes), since nothing downstream reads
more than a band's key. A 64-bit key can merge two different bands: with N documents the expected
number of such pairs is 14 * N^2 / 2 / 2^64, about 0.034 at N = 3e8 and 0.095 at N = 5e8, so at
most one pair of documents in the corpus is expected to join a cluster wrongly, far below the
MinHash false-positive rate itself (two documents at Jaccard 0.5 share a band with probability
1 - (1 - 0.5^8)^14, about 5%). The earlier string key had the same digest and the same bound.

Resolution: documents that share an exact hash (the sha256 of the text as written) or a band key
at the same band index form clusters through union-find with no pairwise Jaccard check (as
FineWeb's pipeline forms them), so the result does not depend on arrival order. Each cluster
keeps one document by the collision priority curated > FW2-HQ(-Plus) > edu-scored FW2 > HPLT >
mogan > Cosmos; inside one class the keeper is the document with the higher first-stage percentile, then the lower seeded id hash. Witnesses never train
unless unique and well scored: no near-duplicate in any non-witness source and placed in T1 or
T2 by the first stage's unscored rule.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .records import nfc, seeded_u64, word_runs

NGRAM = 5
BANDS = 14
ROWS = 8
NUM_PERM = BANDS * ROWS
_MERSENNE = (1 << 61) - 1
_MAX = (1 << 64) - 1
DEDUP_SEED = "ufakzeka2-dedup"


def _params(seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    # a*x + b wraps modulo 2^64 for 64-bit shingle hashes before the Mersenne reduction, as
    # datatrove's MinHash does; the arithmetic is deterministic, so a signature is a function of
    # the text alone
    rng = np.random.default_rng(seed)
    a = rng.integers(1, _MERSENNE, NUM_PERM, dtype=np.uint64)
    b = rng.integers(0, _MERSENNE, NUM_PERM, dtype=np.uint64)
    return a, b


_A, _B = _params()


def words(text: str) -> list[str]:
    return word_runs(nfc(text))


def shingles(text: str, n: int = NGRAM) -> set[int]:
    return shingles_of_words(words(text), n)


_WORD_HASHES: dict[str, int] = {}     # a word's hash depends on the word alone, so this cache changes no value
_WORD_CACHE_MAX = 1 << 18
_K = np.uint64(0x9E3779B97F4A7C15)
_F1, _F2, _S33 = np.uint64(0xFF51AFD7ED558CCD), np.uint64(0xC4CEB9FE1A85EC53), np.uint64(33)
_P = np.uint64(_MERSENNE)


def word_hash(word: str) -> int:
    return int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest(), "little")


def _word_hashes(w: Sequence[str]) -> np.ndarray:
    c = _WORD_HASHES
    missing = set(w).difference(c)
    if len(c) + len(missing) > _WORD_CACHE_MAX:
        c.clear()
        missing = set(w)
    for s in missing:
        c[s] = word_hash(s)
    return np.fromiter(map(c.__getitem__, w), dtype=np.uint64, count=len(w))


def _fmix64(x: np.ndarray) -> np.ndarray:
    """MurmurHash3's 64-bit finaliser, in place."""
    x ^= x >> _S33
    x *= _F1
    x ^= x >> _S33
    x *= _F2
    x ^= x >> _S33
    return x


def shingle_hashes(w: Sequence[str], n: int = NGRAM) -> np.ndarray:
    """The 64-bit hash of every word n-gram window of `w`, in order, repeats included; a list of
    fewer than n words is one window of all its words, an empty list none (see the module text)."""
    if not w:
        return np.zeros(0, dtype=np.uint64)
    h = _word_hashes(w)
    m = min(n, len(w))
    k = len(w) - m + 1
    acc = h[:k].copy()
    with np.errstate(over="ignore"):
        for j in range(1, m):
            acc *= _K
            acc += h[j:j + k]
            _fmix64(acc)
    return acc


def shingles_of_words(w: Sequence[str], n: int = NGRAM) -> set[int]:
    """`shingles` on words already split (`words`: the split of the NFC text)."""
    return {int(v) for v in shingle_hashes(w, n)}


def minhash(text: str) -> list[int]:
    return minhash_of_words(words(text))


def minhash_of_words(w: Sequence[str]) -> list[int]:
    """`minhash` on words already split (`words`: the split of the NFC text)."""
    x = shingle_hashes(w)
    if not len(x):
        return [_MAX] * NUM_PERM
    with np.errstate(over="ignore"):
        h = np.multiply.outer(_A, x)
        h += _B[:, None]
    h %= _P
    return h.min(axis=1).tolist()


def band_keys(sig: Sequence[int]) -> list[int]:
    """The 14 band keys of a signature, in band order (see the module text): band i's key is the big-endian value of
    the 8-byte blake2b digest of its 8 values in decimal, joined by commas."""
    if len(sig) != NUM_PERM:
        raise ValueError(f"a signature has {NUM_PERM} values, not {len(sig)}")
    keys = []
    for i in range(BANDS):
        chunk = ",".join(str(int(v)) for v in sig[i * ROWS:(i + 1) * ROWS])
        keys.append(int.from_bytes(hashlib.blake2b(chunk.encode(), digest_size=8).digest(), "big"))
    return keys


def bands(text: str) -> list[int]:
    """The band keys of a text: `band_keys(minhash(text))`, the stage1 `bands` column."""
    return band_keys(minhash(text))


@dataclass
class DedupDoc:
    key: str               # globally unique "<source>\t<doc_id>"
    text_sha256: str       # sha256 of the text as written to stage1: the exact-duplicate key
    bands: Sequence[int]   # the 14 band keys, in band order
    priority: int          # collision class, lower wins
    percentile: float      # first-stage percentile in the document's own signal, higher wins inside a class
    witness: bool = False
    tier: str | None = None  # a witness's placement by the first stage's unscored rule (T1 or T2 lets it train)


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            if ri < rj:
                self.p[rj] = ri
            else:
                self.p[ri] = rj


def clusters(docs: Sequence[DedupDoc]) -> dict[str, str]:
    """Map each doc key to its cluster id (the smallest key in the cluster): order independent."""
    order = sorted(range(len(docs)), key=lambda i: docs[i].key)
    d = [docs[i] for i in order]
    uf = _UF(len(d))
    first_exact: dict[str, int] = {}
    first_band: list[dict[int, int]] = [{} for _ in range(BANDS)]   # band index -> key -> first document
    for i, doc in enumerate(d):
        if len(doc.bands) != BANDS:
            raise ValueError(f"{doc.key}: {len(doc.bands)} band keys, not {BANDS}")
        for first, k in [(first_exact, doc.text_sha256)] + list(zip(first_band, doc.bands)):
            j = first.setdefault(k, i)
            if j != i:
                uf.union(j, i)
    root_min: dict[int, str] = {}
    for i, doc in enumerate(d):
        r = uf.find(i)
        root_min[r] = min(root_min.get(r, doc.key), doc.key)
    return {doc.key: root_min[uf.find(i)] for i, doc in enumerate(d)}


@dataclass
class DedupResult:
    keep: set[str]
    cluster_of: dict[str, str]
    dropped: dict[str, str]  # key -> reason


def keeper_key(m: DedupDoc, seed: str = DEDUP_SEED) -> tuple:
    return (m.priority, -m.percentile, seeded_u64(seed, "keeper", m.key), m.key)


def resolve(docs: Iterable[DedupDoc], seed: str = DEDUP_SEED) -> DedupResult:
    docs = list(docs)
    cl = clusters(docs)
    members: dict[str, list[DedupDoc]] = {}
    for doc in docs:
        members.setdefault(cl[doc.key], []).append(doc)
    keep, dropped = set(), {}
    for cid, ms in members.items():
        trainable = [m for m in ms if not m.witness]
        if not trainable:
            # no near-duplicate in any non-witness source: one witness may train if the first stage's unscored
            # rule placed it in T1 or T2
            placed = [m for m in ms if m.tier in ("T1", "T2")]
            best_w = min(placed, key=lambda m: keeper_key(m, seed)) if placed else None
            for m in ms:
                if best_w is not None and m.key == best_w.key:
                    keep.add(m.key)
                elif best_w is not None:
                    dropped[m.key] = f"duplicate_of:{best_w.key}"
                else:
                    dropped[m.key] = "witness_not_placed_in_t1_or_t2"
            continue
        best = min(trainable, key=lambda m: keeper_key(m, seed))
        keep.add(best.key)
        for m in ms:
            if m.key != best.key:
                dropped[m.key] = "witness" if m.witness else f"duplicate_of:{best.key}"
    return DedupResult(keep, cl, dropped)
