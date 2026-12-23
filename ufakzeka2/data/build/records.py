"""Record types, text normalisation, hashes and the source tag.

A raw record is one document as read from a source file. A stage1 row is the document after
the first-stage pass: masked text, tier label, kept quality columns, the text's sha256 and the 14 MinHash band keys
the deduplication clusters on (written as `stage1file`).
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def sha256_text(text: str) -> str:
    """sha256 of the NFC text, UTF-8 encoded (the membership-join key of the first-stage pass)."""
    return hashlib.sha256(nfc(text).encode("utf-8")).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


_RUN = re.compile(r"[^\W\d_]+|\d+")


def word_runs(text: str) -> list[str]:
    """Lower-cased letter runs and digit runs, the `\\p{L}+|\\d+` split of ufakzeka-1's
    decontamination (the MinHash deduplication and the n-gram passes use the same split). Python's `re` has no
    `\\p{L}`, so `[^\\W\\d_]+` finds the candidates and a run is split again wherever it holds a
    character outside the Unicode letter categories (`str.isalpha` is exactly category L*), such
    as a superscript digit or a vulgar fraction. A `\\d` run is category Nd throughout, which is
    `str.isdecimal`."""
    runs = _RUN.findall(text.lower())
    clean = [g for g in runs if g.isalpha() or g.isdecimal()]
    if len(clean) == len(runs):
        return clean               # the common case: no run to split again
    out = []
    for g in runs:
        if g.isalpha() or g.isdecimal():
            out.append(g)
            continue
        cur = []
        for c in g:
            if c.isalpha():
                cur.append(c)
            elif cur:
                out.append("".join(cur))
                cur = []
        if cur:
            out.append("".join(cur))
    return out


def seeded_u64(seed: str | int, *parts: str) -> int:
    """A 64-bit hash of (seed, parts) that depends on nothing else: no file order, no runtime."""
    h = hashlib.blake2b(digest_size=8, key=str(seed).encode("utf-8")[:64])
    for p in parts:
        b = p.encode("utf-8")
        h.update(struct.pack("<Q", len(b)))
        h.update(b)
    return int.from_bytes(h.digest(), "little")


def seeded_unit(seed: str | int, *parts: str) -> float:
    """seeded_u64 mapped to [0, 1)."""
    return seeded_u64(seed, *parts) / 2.0 ** 64


def url_host(url: str | None) -> str | None:
    """The URL's host in lower case without a leading 'www.' (source tags)."""
    if not url:
        return None
    try:
        host = urlsplit(url if "://" in url else "//" + url).hostname
    except ValueError:
        return None
    if not host:
        return None
    host = host.lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host or None


def source_tag(host: str | None) -> str:
    """'URL: <host>' and a blank line, or nothing for documents without a URL."""
    return f"URL: {host}\n\n" if host else ""


@dataclass
class RawRecord:
    source: str              # registry id
    file: str                # raw file name inside the source
    row: int                 # row index inside that file
    doc_id: str              # the source's own document id, or "<file>:<row>" when it has none
    text: str
    url: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)  # every column the registry keeps


@dataclass
class Stage1Row:
    source: str
    file: str
    row: int
    doc_id: str
    text: str                # NFC, masked; what the tokenizer and deduplication steps read
    tier: str
    host: str | None
    text_sha256: str         # sha256 of `text` as written
    raw_sha256: str          # sha256 of the NFC raw text (membership-join key)
    mask_counts: dict[str, int]
    quality: dict[str, Any]  # every kept quality column, plus the join results
    bands: list[int] = field(default_factory=list)   # the 14 MinHash band keys (`dedup.band_keys`), in band order

    HASH_COLUMNS = ("bands",)

    def to_bytes(self) -> bytes:
        """Canonical serialisation of the stage1 columns without the band-key column; its sha256 is the 'stage1
        bytes' of the equivalence check (the band keys are compared apart; the exact-duplicate key is `text_sha256`,
        inside these bytes)."""
        d = {k: v for k, v in asdict(self).items() if k not in self.HASH_COLUMNS}
        return json.dumps(d, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def stage1_sha256(self) -> str:
        return sha256_bytes(self.to_bytes())

    def key(self) -> str:
        return f"{self.source}\t{self.doc_id}"

    @classmethod
    def from_dict(cls, d: dict) -> "Stage1Row":
        return cls(**d)
