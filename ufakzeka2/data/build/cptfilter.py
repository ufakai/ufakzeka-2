"""Per-document filter for the CPT pack (Step 3): mojibake repair or drop, and spun-spam drop.

Pure functions over one document's text (and its host for the host rule). Deterministic, no model, no network.

Mojibake. Two clean, reversible mis-decodings are repaired in place:
- Latin-5 (ISO-8859-9 / cp1254) bytes read as Latin-1 / cp1252: the six letters that differ come out as
  ý þ ð Ý Þ Ð in place of ı ş ğ İ Ş Ğ (the other Turkish letters are the same in both code pages);
- UTF-8 bytes read as cp1252 (Latin-1 for the five bytes cp1252 leaves undefined), Ã¼ Ä± ÅŸ for ü ı ş, or read as
  the DOS code page cp852, ├╝ ─▒ ┼č; once or twice over (double encoding).
A repair is kept only when the result has no tell-tale sequence left, no replacement character, and Turkish-only
letters (ı İ ş Ş ğ Ğ). Lossy damage cannot be undone and drops: replacement characters or '?' standing in for letters,
and UTF-8 lead bytes left alone inside words after a proxy dropped the second byte (BaÅkan, dıÅı).

Spun spam: word salad, spun articles and spinner hosts (see the spun-spam section).

Measured on the Step 3 sample (5,591,546 documents from 7 Stage 1 pass outputs: FW2 filtered x3, HPLT 3.0 x2 incl.
hplt3_tur 10_1, FW2 removed x2; records on the object store under ufakzeka-2/step3/filter/). Read by an AI reader, 100
flagged and 100 unflagged documents per filter: mojibake 93 to 95 of 95 flagged correct (2 not decidable from the
snippet), 0 of 100 unflagged with codec damage; spam 93 of 100 flagged correct, 0 of 195 random unflagged spun.

Use: pass 1 runs `decide` with no hosts on every document and fills a `HostTable` from the salad and spun verdicts;
pass 2 drops every document of `HostTable.dropped()` (the per-document verdicts of pass 1 can be kept and joined, so
pass 2 needs no text). Measured cost of pass 1: 5.2 ms CPU per document (mean 5,793 characters).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ---- mojibake --------------------------------------------------------------------------------------------------

L5_BAD = "ýþðÝÞÐ"
_L5_FIX = str.maketrans(L5_BAD, "ışğİŞĞ")
TR_ONLY = "ıİşŞğĞ"
_L5_RE = re.compile(f"[{L5_BAD}]")
_TR_RE = re.compile(f"[{TR_ONLY}]")

def _byte_map(codec: str) -> dict[str, int]:
    """Character as `codec` shows it -> the byte it came from (cp1252 leaves five bytes undefined; Latin-1 shows
    them as C1 controls, so those map too)."""
    m: dict[str, int] = {}
    for b in range(256):
        try:
            m[bytes([b]).decode(codec)] = b
        except UnicodeDecodeError:
            m[chr(b)] = b
    for b in range(0x80, 0xA0):
        m.setdefault(chr(b), b)
    return m


def _seq_re(m: dict[str, int]) -> re.Pattern:
    """Two- and three-character runs whose bytes form one well-formed UTF-8 character."""
    def cls(lo: int, hi: int) -> str:
        return "[" + "".join(re.escape(c) for c, b in m.items() if lo <= b <= hi) + "]"
    cont = cls(0x80, 0xBF)
    return re.compile(f"(?:{cls(0xC2, 0xDF)}{cont}|{cls(0xE0, 0xEF)}{cont}{{2}})")


# UTF-8 read as cp1252 / Latin-1 (Ã¼ Ä± ÅŸ), and UTF-8 read as the DOS code page cp852 (├╝ ─▒ ┼č)
_CODECS = [(m := _byte_map(c), _seq_re(m)) for c in ("cp1252", "cp852")]
_QWORD_RE = re.compile(r"[a-zçöüA-ZÇÖÜ]\?[a-zçöü]")
_FFFD_RE = re.compile(r"[^\W\d_]\ufffd|\ufffd[^\W\d_]")
# a lone UTF-8 lead byte inside a Turkish word (the second byte was lost): BaÅkan, dıÅı. Word-initial ones are not
# counted, so German Äpfel or Swedish Åre never count.
_RESID_RE = re.compile(r"(?<=[a-zçğıöşüA-ZÇĞİÖŞÜ])[ÃÅÄ][a-zçğıöşü]")


def _plausible(ch: str) -> bool:
    o = ord(ch)
    return 0xA0 <= o <= 0x24F or 0x2010 <= o <= 0x203A or o in (0x20AC, 0x2122)


def _fix_seq_once(text: str, m: dict[str, int], rx: re.Pattern) -> tuple[str, int]:
    n = 0

    def sub(mt: re.Match) -> str:
        nonlocal n
        s = mt.group(0)
        try:
            d = bytes(m[c] for c in s).decode("utf-8")
        except UnicodeDecodeError:
            return s
        if len(d) != 1 or not _plausible(d):
            return s
        n += 1
        return d
    return rx.sub(sub, text), n


def _count_seq(text: str) -> int:
    n = 0
    for m, rx in _CODECS:
        for s in rx.findall(text):
            try:
                d = bytes(m[c] for c in s).decode("utf-8")
            except UnicodeDecodeError:
                continue
            n += len(d) == 1 and _plausible(d)
    return n


@dataclass(frozen=True)
class MojiStats:
    l5: int        # ý þ ð Ý Þ Ð
    u8: int        # UTF-8-as-cp1252 or -as-cp852 runs that decode to one plausible character
    tr: int        # ı İ ş Ş ğ Ğ
    fffd: int      # U+FFFD replacement characters next to a letter
    qword: int     # '?' between two letters
    resid: int     # Ã Å Ä followed by a Turkish lowercase letter


def _qwords(text: str) -> int:
    """'?' between two letters, outside URL-like tokens (index.php?id=, haber?p=)."""
    if "?" not in text:
        return 0
    return sum(len(_QWORD_RE.findall(t)) for t in text.split() if "?" in t and not any(c in t for c in "/=&"))


def moji_stats(text: str) -> MojiStats:
    return MojiStats(l5=len(_L5_RE.findall(text)), u8=_count_seq(text), tr=len(_TR_RE.findall(text)),
                     fffd=len(_FFFD_RE.findall(text)), qword=_qwords(text),
                     resid=len(_RESID_RE.findall(text)))


def repair(text: str) -> str:
    """UTF-8 runs first, cp1252 then cp852 (two rounds each, for double encoding), then the Latin-5 letters."""
    t = text
    for m, rx in _CODECS:
        t, n = _fix_seq_once(t, m, rx)
        if n:
            t, _ = _fix_seq_once(t, m, rx)
    if _L5_RE.search(t):
        t = t.translate(_L5_FIX)
    return t


# thresholds (measured on the Step 3 sample, see the module docstring)
MOJI_MIN = 3            # at least this many tell-tale characters or sequences
MOJI_SHARE = 0.2        # and at least this share of the Turkish-only letters they stand for
LOSSY_MIN = 10          # this many '?'-for-letter or in-word U+FFFD hits, outnumbering the Turkish-only letters, drop
RESID_MAX = 2           # more lone lead bytes than this (after any repair) drop: the damage is lossy
RESID_SHARE = 0.01      # ... when they are at least this share of the Turkish-only letters (a few slips in a long
                        # clean page do not drop it)

OK, REPAIRED, DROP_MOJIBAKE = "ok", "repaired", "drop_mojibake"


def mojibake(text: str) -> tuple[str, str]:
    """Return (verdict, text): ok (unchanged), repaired (fixed text) or drop_mojibake (text unchanged)."""
    s = moji_stats(text)
    lossy = s.qword + s.fffd
    if lossy >= LOSSY_MIN and lossy > s.tr:
        return DROP_MOJIBAKE, text
    bad = s.l5 + s.u8
    if bad < MOJI_MIN or bad < MOJI_SHARE * (bad + s.tr):
        lost = s.resid > RESID_MAX and s.resid >= RESID_SHARE * (s.tr + s.resid)
        return (DROP_MOJIBAKE, text) if lost else (OK, text)
    fixed = repair(text)
    after = moji_stats(fixed)
    if after.l5 or after.u8 or after.fffd > s.fffd or after.resid > RESID_MAX or after.tr == 0:
        return DROP_MOJIBAKE, text
    return REPAIRED, fixed


# ---- spun spam ---------------------------------------------------------------------------------------------------
#
# Two kinds were found in the T1 rows (Step 3 sample, 5.59M documents):
# - word salad: gambling SEO pages, a click-through line then hundreds of real Turkish words in random order. They
#   carry almost no function words and end every line with a full stop;
# - spun articles: a Turkish article spinner replaces words by dictionary synonyms. Its strongest tell is 'gibi'
#   replaced by 'üzere' after a noun ("Almanca, Rusça üzere"), where Turkish only allows 'üzere' after an infinitive
#   (gitmek üzere) or a -DIğI participle (bilindiği üzere); the other replacements are dated or rare synonyms
#   (yahut, şayet, lakin, nazaran, ekseriyetle, sıhhat, müsabaka, ...). Spinner farms (one operator, many hosts)
#   also break suffixes (vowel harmony), which the host rule catches.

_WORD_RE = re.compile(r"[a-zçğıöşüâîû]+")
STOP = frozenset("""ve bir bu da de için ile ne o en çok daha gibi kadar olarak olan ama veya ya her şey sonra önce
ancak çünkü ise hem mi mı mu mü değil var yok ben sen biz siz onlar şu bunu bunun şekilde ayrıca böylece""".split())
_UZ_OK = re.compile(r"(m[ae]k|[dt][ıiuü]ğ[ıiuü]\w*|[ıiuü]ğ[ıiuü]\w*|c[ae]ğ[ıi]\w*|ş[ae]rt[ıi]yl[ae]|kayd[ıi]yl[ae])$")
SPIN_LEX = frozenset("""yahut şayet lakin nazaran ekseriyetle ekseri çoklukla süratli süratle misal lisan sıhhat
sıhhati müddet müddetli teneffüs müellif müellifi başşehir gaye gayesi gayesiyle müsabaka müsabakada mevzu mevzuyu
mevzuya mevzuda mevzular mevzuları mevzularda hakeza vesair kâin içre ika behemehâl müteveccih sabık muvaffakiyet
muvaffakiyetli tetkikat hassaten bilcümle alelumum münhasıran icabında amade istimal salık ehliyetli kifayetli yekten
takkadak hoppadak böylecene yeğleme çağcıl tecim erke dizge izlence zevat eşhas müstelzim mukteza
evleviyetle""".split())
_SALAD_LINE = "Yazıyı Okumak İçin Tıklayın"


def _lower(t: str) -> str:
    return t.replace("İ", "i").replace("I", "ı").lower()


@dataclass(frozen=True)
class SpamSignals:
    nwords: int
    stop: float        # share of words in STOP
    punct_end: float   # share of non-empty lines ending in . ! ? : ; " ' )
    uz_bad: int        # 'üzere' not after an infinitive or a -DIğI participle
    gibi: int
    lex: int           # words in SPIN_LEX
    salad_line: bool


def spam_signals(text: str) -> SpamSignals:
    w = _WORD_RE.findall(_lower(text))
    uz_bad = gibi = lex = 0
    for j, x in enumerate(w):
        if x == "gibi":
            gibi += 1
        elif x == "üzere":
            if j == 0 or not _UZ_OK.search(w[j - 1]):
                uz_bad += 1
        elif x in SPIN_LEX:
            lex += 1
    lines = [ln.rstrip() for ln in text.split("\n") if ln.strip()]
    pe = sum(ln[-1] in ".!?:;\"')" for ln in lines) / len(lines) if lines else 0.0
    n = len(w)
    return SpamSignals(nwords=n, stop=(sum(x in STOP for x in w) / n) if n else 0.0, punct_end=pe, uz_bad=uz_bad,
                       gibi=gibi, lex=lex, salad_line=_SALAD_LINE in text)


# thresholds (Step 3 measurement)
SALAD_MIN_WORDS = 100
SALAD_MAX_STOP = 0.02
SALAD_MIN_PUNCT_END = 0.9
SPIN_MIN_HITS = 3          # uz_bad + lex
SPIN_MIN_RATE = 0.004      # hits per word
HOST_MIN_DOCS = 10         # host rule: at least this many documents seen for the host
HOST_MIN_SHARE = 0.3       # and at least this share of them flagged as spam

SALAD, SPUN = "drop_salad", "drop_spun"


def spam(sig: SpamSignals) -> str | None:
    if sig.salad_line or (sig.nwords >= SALAD_MIN_WORDS and sig.stop < SALAD_MAX_STOP
                          and sig.punct_end >= SALAD_MIN_PUNCT_END):
        return SALAD
    hits = sig.uz_bad + sig.lex
    if hits >= SPIN_MIN_HITS and hits >= SPIN_MIN_RATE * sig.nwords and sig.uz_bad >= sig.gibi:
        return SPUN
    return None


class HostTable:
    """Pass 1 of the host rule: count documents and spam verdicts per host over all Stage 1 pass outputs (the counts
    of every worker are merged with `merge`); `dropped` lists the hosts whose every document is dropped in pass 2."""

    def __init__(self) -> None:
        self.n: dict[str, int] = {}
        self.spam: dict[str, int] = {}

    def add(self, host: str | None, is_spam: bool) -> None:
        if not host:
            return
        self.n[host] = self.n.get(host, 0) + 1
        if is_spam:
            self.spam[host] = self.spam.get(host, 0) + 1

    def merge(self, other: "HostTable") -> None:
        for h, c in other.n.items():
            self.n[h] = self.n.get(h, 0) + c
        for h, c in other.spam.items():
            self.spam[h] = self.spam.get(h, 0) + c

    def dropped(self, min_docs: int = HOST_MIN_DOCS, min_share: float = HOST_MIN_SHARE) -> frozenset[str]:
        return frozenset(h for h, c in self.n.items() if c >= min_docs and self.spam.get(h, 0) >= min_share * c)


HOST = "drop_host"


def decide(text: str, host: str | None, dropped_hosts: frozenset[str] = frozenset()) -> tuple[str, str]:
    """One document's verdict and the text to keep: ok, repaired, drop_mojibake, drop_salad, drop_spun or drop_host.
    Pass 1 calls it with no hosts to fill a HostTable (`verdict in (SALAD, SPUN)`), pass 2 with `dropped_hosts`."""
    v, t = mojibake(text)
    if v == DROP_MOJIBAKE:
        return v, text
    s = spam(spam_signals(t))
    if s:
        return s, text
    if host and host in dropped_hosts:
        return HOST, text
    return v, t
