"""Mojibake detection and repair for Turkish text, the version the measurement used; the tested module is
ufakzeka2/data/build/cptfilter.py."""
import re

# Latin-5 (ISO-8859-9 / cp1254) bytes read as Latin-1 / cp1252: the six letters that differ.
L5_BAD = "ýþðÝÞÐ"
L5_FIX = str.maketrans(L5_BAD, "ışğİŞĞ")
TR_ONLY = "ıİşŞğĞ"          # letters only Turkish (or Azerbaijani) text has
TR_SHARED = "çÇöÖüÜ"
L5_RE = re.compile(f"[{L5_BAD}]")
TR_RE = re.compile(f"[{TR_ONLY}]")
TRS_RE = re.compile(f"[{TR_SHARED}]")

# UTF-8 bytes read as cp1252 (Latin-1 for the five bytes cp1252 leaves undefined): char -> byte
_BYTE = {}
for _b in range(256):
    try:
        _c = bytes([_b]).decode("cp1252")
    except UnicodeDecodeError:
        _c = chr(_b)
    _BYTE[_c] = _b
for _b in range(0x80, 0xA0):
    _BYTE.setdefault(chr(_b), _b)


def _cls(lo, hi):
    return "[" + "".join(re.escape(c) for c, b in _BYTE.items() if lo <= b <= hi) + "]"


_CONT = _cls(0x80, 0xBF)
U8_RE = re.compile(f"(?:{_cls(0xC2, 0xDF)}{_CONT}|{_cls(0xE0, 0xEF)}{_CONT}{{2}})")


def _plausible(ch):
    o = ord(ch)
    return 0xA0 <= o <= 0x24F or 0x2010 <= o <= 0x203A or o in (0x20AC, 0x2122)


def _fix_u8_once(text):
    n = 0

    def sub(m):
        nonlocal n
        s = m.group(0)
        try:
            d = bytes(_BYTE[c] for c in s).decode("utf-8")
        except UnicodeDecodeError:
            return s
        if len(d) != 1 or not _plausible(d):
            return s
        n += 1
        return d
    return U8_RE.sub(sub, text), n


QWORD_RE = re.compile(r"[a-zçöüA-ZÇÖÜ]\?[a-zçöü]")
ENT_RE = re.compile(r"&#\d{2,5};|&(?:[a-z]{2,8});")


def stats(text):
    """Cheap counts on one document."""
    return {"l5": len(L5_RE.findall(text)), "tr": len(TR_RE.findall(text)), "trs": len(TRS_RE.findall(text)),
            "u8": len(U8_RE.findall(text)), "fffd": text.count("�"), "qword": len(QWORD_RE.findall(text)),
            "ent": len(ENT_RE.findall(text))}


def repair(text):
    """Return (fixed_text, n_l5, n_u8). UTF-8-as-cp1252 runs first (twice, for double encoding), then Latin-5."""
    t, n1 = _fix_u8_once(text)
    n2 = 0
    if n1:
        t, n2 = _fix_u8_once(t)
    k = len(L5_RE.findall(t))
    if k:
        t = t.translate(L5_FIX)
    return t, k, n1 + n2
