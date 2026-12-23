"""Shared text helpers for the generation modules (grounded_qa_spec, structured_spec, spoken_spec): Turkish case
folding, sentence splitting, markup and emoji tests, number extraction, Turkish number words both ways, and JSON
extraction from a raw reply. Pure Python, no dependencies, so the same checks run anywhere."""
from __future__ import annotations

import json
import re
import unicodedata

# ---------------------------------------------------------------- folding and spans
_QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'", "“": '"', "”": '"', "«": '"',
                         "»": '"', "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def fold(s: str) -> str:
    """Turkish-aware case folding: I to ı and İ to i before lower(), quotes and spaces unified, whitespace collapsed."""
    s = unicodedata.normalize("NFC", s or "").translate(_QUOTES)
    s = s.replace("I", "ı").replace("İ", "i").lower().replace("̇", "")
    return re.sub(r"\s+", " ", s).strip()


_EDGE = " .,;:!?\"'()[]«»-"


def norm_span(s: str) -> str:
    return fold(s).strip(_EDGE)


def has_span(text: str, span: str) -> bool:
    """span (folded, edge punctuation dropped) occurs verbatim in text (folded)."""
    sp = norm_span(span)
    return bool(sp) and sp in fold(text)


def words(s: str) -> list:
    return re.findall(r"[0-9a-zçğıöşüâîû]+", fold(s))


def has_span_loose(text: str, span: str) -> bool:
    """Verbatim, or the span's words match a contiguous run of the text's words where each span word may carry a
    suffix in the text ("İngilizce kursu" in "İngilizce kursuna")."""
    if has_span(text, span):
        return True
    sw, tw = words(span), words(text)
    if not sw:
        return False
    for i in range(len(tw) - len(sw) + 1):
        if all(tw[i + j] == w or (len(w) >= 3 and tw[i + j].startswith(w)) for j, w in enumerate(sw)):
            return True
    return False


def token_f1(a: str, b: str) -> float:
    x, y = words(a), words(b)
    if not x or not y:
        return 0.0
    common = sum(min(x.count(w), y.count(w)) for w in set(x))
    if not common:
        return 0.0
    p, r = common / len(x), common / len(y)
    return 2 * p * r / (p + r)


# ---------------------------------------------------------------- form tests
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
MARKUP = re.compile(r"(^|\n)\s*(#{1,6}\s|[-*•]\s|\d+[.)]\s)|\*\*|__|`|\|.*\||<[a-z/][^>]*>|\[[^\]]*\]\(", re.I)
DIGIT = re.compile(r"\d")
EM_DASH = "\u2014"


def bad_form(s: str, newlines: bool = False) -> str | None:
    """None when s has no emoji, markup, em dash or (unless allowed) line breaks; else the reason."""
    if EMOJI.search(s):
        return "emoji"
    if MARKUP.search(s):
        return "markup"
    if EM_DASH in s:
        return "em_dash"
    if not newlines and "\n" in s.strip():
        return "newline"
    return None


# ---------------------------------------------------------------- sentences
ABBR = {"dr", "prof", "doç", "doc", "av", "op", "yrd", "sn", "no", "vb", "vs", "bkz", "örn", "st", "mah", "cad", "sok",
        "apt", "sf", "yy", "age", "ltd", "şti", "sti", "mr", "mrs", "ms", "tel", "km", "kg", "vd", "bl", "md", "gn", "org",
        "alb", "yzb", "tğm", "ord", "uzm", "müh", "öğr", "gör", "sa", "ss", "çev", "haz", "der", "yay", "ed", "jr", "inc"}
_END = re.compile(r"[.!?…]+[\"'”’)]*(?=\s+[\"'“‘(]?[A-ZÇĞİÖŞÜ0-9])")


def sentence_spans(text: str) -> list:
    """(start, end) of each sentence. A boundary is terminal punctuation followed by space and a capital letter or
    digit; not after a known abbreviation, a single capital letter (an initial) or a bare number ("2. Dünya")."""
    out, start = [], 0
    for m in _END.finditer(text):
        before = text[start:m.start()].split()
        last = before[-1] if before else ""
        core = last.rstrip(".").lower()
        if text[m.start()] == "." and (core in ABBR or re.fullmatch(r"[A-ZÇĞİÖŞÜ]", last.rstrip(".")) or
                                       re.fullmatch(r"\d+", core) or "." in core):
            continue
        out.append((start, m.end()))
        start = m.end()
        while start < len(text) and text[start].isspace():
            start += 1
    if text[start:].strip():
        out.append((start, len(text.rstrip())))
    return out


def sentences(text: str) -> list:
    return [text[a:b].strip() for a, b in sentence_spans(text) if text[a:b].strip()]


def ends_clean(s: str) -> bool:
    return bool(re.search(r"[.!?…][\"'”’)]*$", s.strip()))


# ---------------------------------------------------------------- numbers written with digits
def digit_numbers(t: str) -> set:
    """Numbers written with digits, each read both ways where Turkish and English separators disagree."""
    out = set()
    for m in re.findall(r"\d[\d.,]*", t or ""):
        m = m.rstrip(".,")
        for cand in {m.replace(".", "").replace(",", "."), m.replace(",", ""), m.replace(",", ".")}:
            try:
                out.add(round(float(cand), 6))
            except ValueError:
                pass
    return out


# ---------------------------------------------------------------- Turkish number words
ONES = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
TENS = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
BIG = [(10 ** 12, "trilyon"), (10 ** 9, "milyar"), (10 ** 6, "milyon"), (1000, "bin")]


def _under_thousand(n: int) -> list:
    w = []
    h, rest = divmod(n, 100)
    if h:
        w += ([] if h == 1 else [ONES[h]]) + ["yüz"]
    t, u = divmod(rest, 10)
    if t:
        w.append(TENS[t])
    if u:
        w.append(ONES[u])
    return w


def int_words(n: int) -> str:
    """Integer in Turkish words, written apart as TDK has it: 1250 -> 'bin iki yüz elli', 100 -> 'yüz'."""
    if n < 0:
        return "eksi " + int_words(-n)
    if n == 0:
        return "sıfır"
    w = []
    for v, name in BIG:
        q, n = divmod(n, v)
        if q:
            w += ([] if (q == 1 and v == 1000) else _under_thousand(q) if q < 1000 else int_words(q).split()) + [name]
    w += _under_thousand(n)
    return " ".join(w)


def say_number(x: float, half: str = "buçuk") -> str:
    """A number as it is said: 2.5 -> 'iki buçuk' (or 'iki virgül beş' with half=''), 1.25 -> 'bir virgül yirmi beş',
    0.5 -> 'yarım'."""
    if abs(x - round(x)) < 1e-9:
        return int_words(int(round(x)))
    neg, x = x < 0, abs(x)
    i, frac = int(x), round(x - int(x), 6)
    if half and abs(frac - 0.5) < 1e-9:
        s = "yarım" if i == 0 else int_words(i) + " " + half
    else:
        digits = f"{frac:.6f}".split(".")[1].rstrip("0")
        lead = len(digits) - len(digits.lstrip("0"))
        s = int_words(i) + " virgül " + " ".join(["sıfır"] * lead + ([int_words(int(digits))] if digits.lstrip("0") else []))
    return ("eksi " if neg else "") + s


_P = ["", "ı", "i", "u", "ü", "sı", "si", "su", "sü"]
_C = ["", "a", "e", "ya", "ye", "da", "de", "ta", "te", "dan", "den", "tan", "ten", "la", "le", "yla", "yle", "ı", "i",
      "u", "ü", "yı", "yi", "yu", "yü", "ın", "in", "un", "ün", "nın", "nin", "nun", "nün", "na", "ne", "nda", "nde",
      "ndan", "nden", "nı", "ni", "nu", "nü", "dır", "dir", "dur", "dür", "tır", "tir", "tur", "tür", "ki", "yken"]
ORD = ["ıncı", "inci", "uncu", "üncü", "ncı", "nci", "ncu", "ncü"]
SUFFIX = {p + c for p in _P for c in _C} | {o + c for o in ORD for c in _C} | {"ar", "er", "şar", "şer", "lık", "lik",
          "luk", "lük", "lı", "li", "lu", "lü"} | {l + c for l in ("lık", "lik", "luk", "lük") for c in _C}
_WORDVAL = {w: i for i, w in enumerate(ONES)} | {w: 10 * i for i, w in enumerate(TENS) if w} | {"yüz": 100} | \
    {name: v for v, name in BIG}
_STEMS = sorted([(w, w) for w in _WORDVAL] + [("dörd", "dört"), ("dörtt", "dört")], key=lambda x: -len(x[0]))
NOT_NUMBER = {"yüzde", "yüzden", "onu", "onun", "ona", "ondan", "onlar", "biri", "birinin", "birine", "birini",
              "altında", "altına", "altından", "binde"}


def num_token(tok: str):
    """(value, suffix, ordinal) when the folded token is a number word with an optional suffix, else None.
    'buçuk', 'yarım', 'çeyrek' and 'virgül' come back as their own markers."""
    tok = tok.replace("'", "")
    for marker in ("buçuk", "yarım", "çeyrek", "virgül"):
        if tok.startswith(marker) and tok[len(marker):] in SUFFIX:
            return marker, tok[len(marker):], False
    if tok in NOT_NUMBER:
        return None
    for stem, base in _STEMS:
        if tok.startswith(stem) and tok[len(stem):] in SUFFIX:
            suf = tok[len(stem):]
            return _WORDVAL[base], suf, any(suf.startswith(o) for o in ORD)
    return None


def number_runs(text: str) -> list:
    """Every number said in words: a list of {value, next, ordinal}, where next is the folded word after the number
    (for unit checks). Runs follow Turkish order (yüz, on, bir; bin and milyon as multipliers); a word that cannot
    continue the run starts a new one; a suffix, 'buçuk' or punctuation ends it."""
    toks = re.findall(r"[a-zçğıöşüâîû']+|[^\sa-zçğıöşüâîû']", fold(text))
    runs, i = [], 0
    while i < len(toks):
        nt = num_token(toks[i])
        if nt is None or nt[0] in ("buçuk", "virgül"):
            i += 1
            continue
        if nt[0] in ("yarım", "çeyrek"):
            runs.append({"value": 0.5 if nt[0] == "yarım" else 0.25, "next": toks[i + 1] if i + 1 < len(toks) else "",
                         "ordinal": False})
            i += 1
            continue
        total, group, last_big, ordinal = 0, 0, None, False
        f_h = f_t = f_u = False
        j = i
        while j < len(toks):
            nt = num_token(toks[j])
            if nt is None or nt[0] in ("yarım", "çeyrek", "buçuk", "virgül"):
                break
            v, suf, ordn = nt
            if v == 0:
                if j > i:
                    break
                j += 1
                break
            if v < 10:
                if f_u:
                    break
                group += v; f_u = True
            elif v < 100:
                if f_t or f_u:
                    break
                group += v; f_t = True
            elif v == 100:
                if f_h or f_t:
                    break
                group = group * 100 if f_u else 100
                f_h, f_u = True, False
            else:
                if last_big is not None and v >= last_big:
                    break
                total += (group or 1) * v
                group, f_h, f_t, f_u, last_big = 0, False, False, False, v
            j += 1
            if suf:
                ordinal = ordn
                break
        value = total + group
        if j < len(toks) and not ordinal:
            nt = num_token(toks[j])
            if nt and nt[0] == "buçuk" and j > i and not num_token(toks[j - 1])[1]:
                value += 0.5; j += 1
            elif nt and nt[0] == "virgül" and j + 1 < len(toks):
                k, zeros = j + 1, 0
                while k < len(toks) and num_token(toks[k]) and num_token(toks[k])[0] == 0:  # "iki virgül sıfır beş"
                    zeros, k = zeros + 1, k + 1
                sub = number_runs(" ".join(toks[k:k + 6])) if k < len(toks) and num_token(toks[k]) else []
                if (sub or zeros) and not (sub and sub[0]["ordinal"]):
                    frac = int(sub[0]["value"]) if sub else 0
                    value += frac / (10 ** (len(str(frac)) + zeros)) if frac else 0
                    while k < len(toks) and num_token(toks[k]) and num_token(toks[k])[0] not in ("buçuk", "virgül", "yarım", "çeyrek"):
                        k += 1
                    j = k
        if j == i:
            j = i + 1
        runs.append({"value": value, "next": toks[j] if j < len(toks) else "", "ordinal": ordinal})
        i = j
    return runs


def word_numbers(text: str, min_value: float = 2) -> set:
    return {round(r["value"], 6) for r in number_runs(text) if not r["ordinal"] and r["value"] >= min_value}


def all_numbers(text: str, min_word_value: float = 2) -> set:
    return digit_numbers(text) | word_numbers(text, min_word_value)


def has_word(text: str, aliases) -> bool:
    """One of the alias words (folded) occurs as a word of text, with an optional suffix."""
    al = [fold(a) for a in aliases]
    for t in re.findall(r"[a-zçğıöşüâîû']+", fold(text)):
        t = t.replace("'", "")
        for a in al:
            if " " in a:
                continue
            if t.startswith(a) and t[len(a):] in SUFFIX | {"lar", "ler", "ları", "leri", "larda", "lerde"}:
                return True
    f = fold(text)
    return any(" " in a and a in f for a in al)


def has_value(text: str, value: float, units=None) -> bool:
    """A number run equal to value, not an ordinal, followed by one of the unit words when units are given."""
    for r in number_runs(text):
        if r["ordinal"] or abs(r["value"] - value) > 1e-9:
            continue
        if not units:
            return True
        if has_word(r["next"], units):
            return True
    return False


# ---------------------------------------------------------------- JSON from a raw reply
def extract_json(raw: str):
    """(object, had_fence). The first {...} block of raw parsed as JSON; raises ValueError when there is none."""
    fence = "```" in (raw or "")
    m = re.search(r"\{.*\}", raw or "", flags=re.S)
    if not m:
        raise ValueError("no json")
    d = json.loads(m.group(0))
    if not isinstance(d, dict):
        raise ValueError("not an object")
    return d, fence
