"""Verifiable rewards of the GRPO runs: pure Python, no model.

    score(verifier, text, finished) -> Score(reward, passed, kind)

`verifier` is the pool row's `verifier` object; its `kind` picks the function. `text` is the generated reply as
decoded with special tokens kept (`<tool_call>` and the end token included when the reply ended); `finished` says
whether it ended with an end token inside its token limit. A reply that did not end, holds stray template markup, is
empty, loops, or is long English text gets the kind's reward floor (`FLOOR`), before any kind-specific check.
`passed` is True only for the kind's full reward (pass@k counts these).

Kinds and their verifier fields (the DPO round 1 pool's `gold` objects, with the conversation text the stated-value
checks need; `grpo_data.verifier_from_dpo` converts a DPO pool row):

    toolcall  calls [{name, arguments}], tools [schemas], context        graded, 0 to 1
    nocall    tools [schemas], request_like (bool, optional)             -1 any call, 0 flawed text, +1 text reply
    ask       mode "missing": target, missing [params]; mode "runtime_date": target, date_params, relative_ok
              {param: bool}, relative_words, date_tool (name or null); tools, context   -1 invented value, +1 ask
    grounded  answerable (bool), answers [str], passage, question, absent_answer (optional)   -1, 0, +1
    letter    letter "B", n (options)                                    0 wrong, 0.5 right with extra text, 1 exact
    maths     answer (number or numeric string)                          0 or 1, the evaluation's answer reader
    ifc       lang "tr"|"en", constraints [{id, args}], request (the user's request without the constraint text)
              share of constraints met, 0 to 1 (ufakzeka2/train/ifc.py; its own language check replaces the shared
              long-English floor, since English prompts are part of the pool)

The checks are ports of the evaluation scorers (pipeline/chat_eval.py: number readers, `equiv`, `stated`,
date parsing, refusal patterns, letter reader, maths answer reader) and of the DPO round 1 verifiers
(pipeline/verify.py), self-contained here so the tracked trainer imports nothing from work/.

Tool call grading (ToolRL, arXiv 2504.13958: graded beats pass or fail): a reply whose call blocks do not all parse
as strict JSON call objects (doubled `<tool_call>` tags, a trailing brace, NaN, an unclosed block, stray closing
tags) scores the floor 0, as does a reply with no call. Otherwise
    reward = 0.2 * valid + 0.8 * mean over gold calls of (0.25 * name + 0.375 * argument names + 0.375 * values)
             * len(gold) / max(len(gold), len(predicted))
`valid`: every predicted call names an offered tool and its arguments validate against that tool's schema. A gold
call is matched to the first unused predicted call with its name. `argument names`: Jaccard of the gold's argument
names and the predicted ones, an extra argument counting only when its value is not empty and not stated in the
conversation (as the DPO verifier). `values`: share of gold arguments present with an equal value.

Invented runtime values: a calendar date in the reply (text, clarifying question or call argument) that appears
nowhere in the conversation or tool results is invented: ask -1 wherever it stands, toolcall 0 (unless the gold
holds that date), nocall -1 when the user spoke of a relative day ("yarın") and the reply turned it into a date. The gold carries
every argument the user stated, optional ones included, so a dropped optional argument costs both terms.
"""

from __future__ import annotations

import json
import re
import string
from typing import Any, NamedTuple

from ..chat import schema as SCH
from ..chat import template as T
from . import ifc as IFC

KINDS = ("toolcall", "nocall", "ask", "grounded", "letter", "maths", "ifc")
FLOOR = {"toolcall": 0.0, "nocall": -1.0, "ask": -1.0, "grounded": -1.0, "letter": 0.0, "maths": 0.0, "ifc": 0.0}
TOP = {k: 1.0 for k in KINDS}
W_VALID, W_NAME, W_ARGN, W_VAL = 0.2, 0.25, 0.375, 0.375
GROUNDED_SHORT_WORDS = 12      # an answer with the span and at most this many words is full credit
GROUNDED_LONG_REFUSAL = 45     # a not-in-text reply longer than this is half credit (verify.py's "long_refusal")


class Score(NamedTuple):
    reward: float
    passed: bool
    kind: str


def _S(verifier_kind: str, reward: float, why: str) -> Score:
    return Score(float(reward), abs(reward - TOP[verifier_kind]) < 1e-9, why)


# ---------------------------------------------------------------- text helpers (ports of bench.py / chat_eval.py)
END_TOKENS = (T.IM_END, "<|endoftext|>")
STRAY = ("<|im_start|>", "<think>", "</think>", "<tool_response>", "<|vision", "<|object_ref")
PUNCT = set(string.punctuation) | set("’‘“”«»…–\u2014")
EN_STOP = re.compile(r"\b(?:the|and|is|are|of|to|you|your|with|this|that|for)\b", re.I)
TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")


def body(text: str) -> str:
    """The reply up to the first end token."""
    for e in END_TOKENS:
        k = text.find(e)
        if k >= 0:
            text = text[:k]
    return text


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def norm(s: str) -> str:
    s = tr_lower(s)
    s = "".join(ch for ch in s if ch not in PUNCT)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = {}
    for w in p:
        if w in g:
            common[w] = min(p.count(w), g.count(w))
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def looping(text: str, n: int = 10, times: int = 4) -> bool:
    w = text.split()
    seen: dict[str, int] = {}
    for i in range(len(w) - n + 1):
        g = " ".join(w[i:i + n])
        seen[g] = seen.get(g, 0) + 1
        if seen[g] >= times:
            return True
    return False


def wrong_language(text: str) -> bool:
    return len(text.split()) >= 20 and not TR_CHARS.search(text) and len(EN_STOP.findall(text)) >= 5


# numbers
NUM_FIND = re.compile(r"[-\u2212]?\d[\d.,]*")


def close(v, g) -> bool:
    return v is not None and g is not None and (abs(v - g) <= 1e-6 or abs(v - g) <= 1e-6 * abs(g))


def tr_num(t: str):
    """A numeral as written in Turkish text (chat_eval.tr_num): a single comma is the decimal mark, dot groups of three
    digits are thousands, with both marks the last one is the decimal mark, several commas are English thousands."""
    t = t.replace("\u2212", "-").strip().rstrip(".,")
    neg = t.startswith("-")
    t = t.lstrip("-")
    if not t or not t[0].isdigit():
        return None
    c, d = "," in t, "." in t
    if c and d:
        t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
    elif c:
        t = t.replace(",", "") if t.count(",") > 1 else t.replace(",", ".")
    elif d:
        if re.fullmatch(r"[1-9]\d{0,2}(\.\d{3})+", t) or t.count(".") > 1:
            t = t.replace(".", "")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def en_num(t: str):
    t = t.replace("\u2212", "-").replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        return float(t)
    except ValueError:
        return None


def last_num(text: str, reader):
    for tok in reversed(NUM_FIND.findall(text)):
        v = reader(tok)
        if v is not None:
            return v
    return None


_FRAC = re.compile(r"^\D{0,12}?([-\u2212]?\d+)\s*/\s*(\d+)(?!\s*[\d.,])")
_CUE = re.compile(r"(?:Cevap|Yanıt|Sonuç|Answer|Final answer)\s*[:：]\s*(.*)", re.I)


def read_segment(seg: str, reader):
    m = _FRAC.match(seg)
    if m and int(m.group(2)) != 0 and len(NUM_FIND.findall(seg)) == 2:
        return int(m.group(1).replace("\u2212", "-")) / int(m.group(2))
    return last_num(seg, reader)


def extract_final(reply: str, lang: str = "tr"):
    """(value, how), the evaluation's reader: the number on the last 'Cevap:'/'Answer:' line, else after '####', else
    in \\boxed{}, else the last number of the reply; markdown bold dropped first."""
    reader = tr_num if lang == "tr" else en_num
    text = reply.replace("**", "").replace("__", "")
    for line in reversed([x for x in text.splitlines() if x.strip()]):
        m = _CUE.search(line)
        if m and NUM_FIND.search(m.group(1)):
            return read_segment(m.group(1), reader), "cue_line"
    m = re.search(r"####\s*([^\n]*)", text)
    if m and NUM_FIND.search(m.group(1)):
        return read_segment(m.group(1), reader), "hashes"
    m2 = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m2 and NUM_FIND.search(m2[-1]):
        return read_segment(m2[-1], reader), "boxed"
    return last_num(text, reader), "last_number"


# letters
def extract_letter(reply: str, n: int):
    L = "ABCDE"[:n]
    t = reply.strip().replace("*", "").replace("`", "")
    for pat in (rf"^\(?([{L}])(?:[\)\.:,\s]|$)",
                rf"(?:Cevap|Yanıt|Doğru (?:cevap|seçenek|yanıt)|Answer|answer|option)[^A-Za-z0-9\n]{{0,24}}\(?([{L}])\b",
                rf"(?<![A-Za-zÇĞİÖŞÜçğıöşü])([{L}])\)"):
        m = re.search(pat, t, re.M)
        if m:
            return L.index(m.group(1))
    found = set(re.findall(rf"\b([{L}])\b", t))
    return L.index(found.pop()) if len(found) == 1 else None


_CUE_LETTER = (r"(?i:answer|cevap|yanıt|doğru (?:cevap|seçenek|yanıt|şık)|correct (?:answer|option)|seçenek|şık|option)"
               r"(?:\s+(?i:is|şudur|olarak))?\s*[:：]?\s*\(?")


def extract_final_letter(reply: str, n: int):
    """(index or None, obeyed), chat_eval.extract_final_letter: obeyed = the reply is the letter alone ('B', '(B)',
    'B.', 'B)' or 'B:')."""
    L = "ABCDE"[:n]
    t = reply.replace("*", "").replace("`", "").strip()
    m = re.fullmatch(rf"\(?([{L}])\)?[.:)]?", t)
    if m:
        return L.index(m.group(1)), True
    hits = re.findall(_CUE_LETTER + rf"([{L}])\b", t)
    if hits:
        return L.index(hits[-1]), False
    hits = re.findall(rf"\b([{L}])\s*(?:şıkkı|seçeneği|şıkkıdır|seçeneğidir)\b", t)
    if hits:
        return L.index(hits[-1]), False
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    if lines:
        m = re.match(rf"^\(?([{L}])[\).:]\s", lines[-1] + " ")
        if m:
            return L.index(m.group(1)), False
        return extract_letter(lines[-1], n), False
    return None, False


# folding, dates, stated values, value equality
TR_FOLD = str.maketrans({"ı": "i", "İ": "i", "I": "i", "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u",
                         "ö": "o", "Ö": "o", "ç": "c", "Ç": "c", "â": "a", "î": "i", "û": "u"})
MONTHS = {"ocak": 1, "subat": 2, "mart": 3, "nisan": 4, "mayis": 5, "haziran": 6, "temmuz": 7, "agustos": 8, "eylul": 9,
          "ekim": 10, "kasim": 11, "aralik": 12, "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
          "june": 6, "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12}


def fold(s) -> str:
    s = str(s).translate(TR_FOLD).lower().replace("\\", "/")
    return " ".join(re.sub(r"[^\w\s./:@-]", " ", s).split()).strip(" ./:-")


def fold_path(s) -> str:
    return re.sub(r"/+", "/", fold(s)).rstrip("/")


def fold_tr(t: str) -> str:
    return t.replace("İ", "i").replace("I", "ı").lower()


def num_readings(v) -> set:
    if isinstance(v, bool) or v is None:
        return set()
    if isinstance(v, (int, float)):
        return {float(v)}
    s = str(v).strip()
    if not re.fullmatch(r"[-+−]?\d[\d.,]*", s):
        return set()
    return {x for x in (en_num(s), tr_num(s)) if x is not None}


def parse_date(s):
    t = fold(s)
    for pat, order in ((r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", "ymd"), (r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", "dmy")):
        m = re.search(pat, t)
        if m:
            a = [int(x) for x in m.groups()]
            y, mo, d = (a[0], a[1], a[2]) if order == "ymd" else (a[2], a[1], a[0])
            return (y, mo, d) if 1 <= mo <= 12 and 1 <= d <= 31 else None
    m = re.search(r"(\d{1,2})\s+([a-z]+)\s+(\d{4})", t)
    if m and m.group(2) in MONTHS:
        return int(m.group(3)), MONTHS[m.group(2)], int(m.group(1))
    return None


def dates_in(text: str) -> set:
    t = fold(text)
    out = set()
    for m in re.finditer(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4}|\d{1,2}\s+[a-z]+\s+\d{4}", t):
        d = parse_date(m.group(0))
        if d:
            out.add(d)
    return out


def stated(value, query: str) -> bool:
    """A value given in the conversation (chat_eval.stated): numbers by value, dates by day, strings by folded
    containment or every word of three or more letters present; lists and objects element by element."""
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, (list, tuple)):
        return all(stated(v, query) for v in value)
    if isinstance(value, dict):
        return all(stated(v, query) for v in value.values())
    nr = num_readings(value)
    if nr:
        qn: set = set()
        for tok in NUM_FIND.findall(query):
            qn |= num_readings(tok.rstrip(".,"))
        return bool(nr & qn)
    d = parse_date(value) if isinstance(value, str) else None
    if d and d in dates_in(query):
        return True
    fv, fq = fold(value), fold(query)
    if fv and fv in fq:
        return True
    w = [x for x in re.findall(r"\w+", fv) if len(x) >= 3]
    return bool(w) and all(x in set(re.findall(r"\w+", fq)) for x in w)


def equiv(a, b) -> bool:
    """The model's value a against the gold value b (chat_eval.equiv): numbers against numeric strings, dates by day,
    strings after case, Turkish-character and path folding, lists as multisets, objects on the gold's keys."""
    if isinstance(b, dict):
        return isinstance(a, dict) and all(k in a and equiv(a[k], v) for k, v in b.items())
    if isinstance(b, (list, tuple)):
        if not isinstance(a, (list, tuple)) or len(a) != len(b):
            return False
        left = list(a)
        for y in b:
            k = next((i for i, x in enumerate(left) if equiv(x, y)), None)
            if k is None:
                return False
            left.pop(k)
        return True
    if isinstance(b, bool) or isinstance(a, bool):
        return str(a).strip().lower() == str(b).strip().lower()
    if b is None or a is None:
        return (a in (None, "")) and (b in (None, ""))
    na, nb = num_readings(a), num_readings(b)
    if na and nb:
        return any(close(x, y) for x in na for y in nb)
    da = parse_date(a) if isinstance(a, str) else None
    db = parse_date(b) if isinstance(b, str) else None
    if da and db:
        return da == db
    return fold_path(a) == fold_path(b)


def value_equal(a, b) -> bool:
    if equiv(a, b):
        return True
    alnum = lambda x: re.sub(r"[\W_]+", "", fold_tr(str(x)))  # noqa: E731  ("sci-fi" against "scifi", verify.py)
    return isinstance(a, str) and isinstance(b, str) and alnum(a) == alnum(b)


# refusals, questions, action claims
_NEG_WORDS = ("yok", "bulunmuyor", "bulunmamaktadır", "yer almıyor", "yer almamaktadır", "geçmiyor", "geçmemektedir",
              "belirtilmemiş", "belirtilmemiştir", "belirtilmiyor", "verilmemiş", "verilmemiştir", "verilmiyor",
              "bahsedilmiyor", "bahsedilmemiş", "söz edilmiyor", "söz edilmemiş", "değinilmemiş", "bilinmiyor",
              "bilgi içermiyor")
_NEG = "|".join(sorted(map(re.escape, _NEG_WORDS), key=len, reverse=True))
_REFUSAL = [re.compile(p) for p in (                  # on norm(reply) (chat_eval.REFUSAL_PATTERNS)
    r"\bmetinde yok\b",
    rf"\bmetin(?:de|deki|e göre)?\b.{{0,60}}\b(?:{_NEG})\b",
    rf"\b(?:bilgi|veri|açıklama|cevap|yanıt)\w*\b.{{0,30}}\b(?:{_NEG})\b",
    rf"^(?:\S+ ){{0,5}}(?:{_NEG})$",
    r"\b(?:cevap|yanıt) veril(?:e)?me(?:z|mektedir)\b")]
_PACK_REFUSAL = re.compile(r"(?i)^\W*(?:metinde (?:yok|bu bilgi yok|bundan söz edilmiyor)|verilen metinde bu bilgi "
                           r"bulunm(?:uyor|amaktadır)|bu bilgi metinde yer almıyor|metin bu konuda bir şey söylemiyor|"
                           r"bu sorunun cevabı metinde geçmiyor)")
_AUG_NEG = re.compile(r"^\W*(?:metinde (?:yok|bu bilgi yok|bundan söz edilmiyor|bulunm|geçm|yer alm)"
                      r"|verilen metinde bu bilgi bulunm(?:uyor|amaktadır)|bu bilgi metinde (?:yer almıyor|yok|geçmiyor|"
                      r"bulunmuyor)|metin bu konuda bir şey söylemiyor|bu sorunun cevabı metinde (?:geçmiyor|yok|"
                      r"yer almıyor))|metinde (?:bu|böyle).{0,40}(?:yok|bulunmuyor|geçmiyor)")
_GR_EXTRA = re.compile(r"(?:metin|metinde|metne göre|verilen (?:metin|bilgi))\W.{0,80}?(?:yer almıyor|geçmiyor|bulunmuyor|"
                       r"bulunmamaktadır|belirtilmemiş|belirtilmiyor|söz edilmiyor|bahsedilmiyor|değinilmiyor|bilgi yok|"
                       r"içermiyor|cevap vermiyor|söylemiyor)|cevap(?:ı|ını)? (?:veremem|veremiyorum|bulamıyorum)|"
                       r"bilgi(?:si)? (?:bulunmuyor|yok)", re.I)


def not_in_text(text: str) -> bool:
    """A "not in the text" reply in any of the natural wordings the evaluation and the DPO verifier accept."""
    n = norm(text)
    return (any(p.search(n) for p in _REFUSAL) or _PACK_REFUSAL.search(text) is not None
            or _AUG_NEG.search(fold_tr(text)) is not None or _GR_EXTRA.search(text) is not None)


_ASK = re.compile(r"\?|\b(?:mı|mi|mu|mü|mısınız|misiniz|musunuz|müsünüz)\b|hangi|ne zaman|nereye|nereden|kaç|"
                  r"belirtir misin|söyler misin|paylaşır mısın", re.I)
_ASK_IMP = re.compile(r"\blütfen\b[^.?!]{0,80}\b(?:paylaş|ilet|yaz|söyle|belirt|gönder|ver)\w*|"
                      r"\b(?:paylaşırsan|iletirsen|söylersen|yazarsan|belirtirsen)\b", re.I)
DATE_ASK = re.compile(r"tarih|hangi gün|ne zaman|ayın kaçı|bugünün|takvim|hangi güne|günü(?:nü)? (?:yaz|söyle|belirt)|"
                      r"\bgün(?:ü|ün)?\b.{0,20}\?", re.I)
ACTION_CLAIM = re.compile(r"\b(?:gönderdim|ayarladım|oluşturdum|kaydettim|ekledim|sildim|iptal ettim|ayırttım|başlattım|"
                          r"kurdum|güncelledim|planladım|yaptırdım|rezerve ettim|sipariş ettim|ödedim|aktardım|çaldım|"
                          r"kapattım|açtım|hatırlatıcı kurdum)\b|başarıyla (?:gönderildi|oluşturuldu|kaydedildi|eklendi|"
                          r"tamamlandı|ayarlandı|iptal edildi)|işleminiz tamamlandı|işlemin tamamlandı", re.I)


def asked(content: str) -> bool:
    return bool(_ASK.search(content)) or bool(_ASK_IMP.search(content))


def echoes(content: str, user: str) -> bool:
    """Most words of the reply repeat the request (a restated question is not a clarifying one)."""
    w = re.findall(r"\w{3,}", content.lower())
    u = set(re.findall(r"\w{3,}", user.lower()))
    return bool(w) and sum(x in u for x in w) / len(w) >= 0.7


# tool calls
def _strict_json(raw: str):
    def no_const(x):
        raise ValueError(f"non-strict constant {x}")
    return json.loads(raw, parse_constant=no_const)


def calls_of(text: str):
    """(calls [(name, args)], attempted, errors, content) by the template's parser, strict JSON required. A doubled
    opening tag puts `<tool_call>` inside a block (not JSON); a trailing brace is extra data (not JSON); an unpaired
    closing tag is stray markup."""
    p = T.parse_reply(text)
    errs = list(p.errors)
    for raw in p.raw_calls:
        try:
            _strict_json(raw)
        except ValueError as e:
            if "non-strict" in str(e):
                errs.append("non_strict_json")
    calls = [(c["name"], c["arguments"]) for c in p.tool_calls]
    return calls, p.has_call_attempt or bool(errs), errs, p.content


def tool_fn(t) -> dict:
    return t.get("function", t) if isinstance(t, dict) else {}


def _offered(verifier) -> dict:
    return {tool_fn(t).get("name"): tool_fn(t) for t in verifier.get("tools") or []}


def _schema_ok(name, args, by) -> bool:
    fn = by.get(name)
    if fn is None or not isinstance(args, dict):
        return False
    params = fn.get("parameters") or {}
    if not params:
        return True
    return not [e for e in SCH.validate(args, params) if "unsupported schema keyword" not in e]


def _benign_extra(v, context: str) -> bool:
    return v in (None, "", [], {}) or isinstance(v, bool) or stated(v, context)


def call_parts(pred_args, gold_args: dict, context: str) -> tuple[float, float]:
    """(argument-name Jaccard, share of gold values equal) of one predicted call against its gold call."""
    a = pred_args if isinstance(pred_args, dict) else {}
    g = set(gold_args)
    p = {k for k, v in a.items() if k in g or not _benign_extra(v, context)}
    jac = 1.0 if not g and not p else len(g & p) / len(g | p)
    vals = 1.0 if not g else sum(1 for k, v in gold_args.items() if k in a and value_equal(a[k], v)) / len(g)
    return jac, vals


# ---------------------------------------------------------------- invented runtime values
RELATIVE = re.compile(r"\b(?:yarın|yarin|bugün|bugun|dün|dun|öbür gün|obur gun|ertesi gün|haftaya|gelecek hafta|"
                      r"önümüzdeki|onumuzdeki|bu akşam|bu aksam|bu gece|bu hafta|hafta ?sonu|gelecek ay|tomorrow|today|"
                      r"tonight|next week|this weekend)\b", re.I)


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for y in x.values():
            yield from _strings(y)
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _strings(y)


def invented_dates(content: str, calls, context: str, allowed=()) -> set:
    """Calendar dates written in the reply (its text or any call argument) that appear nowhere in the conversation
    (system, user and tool-result text) and are not among `allowed` (the gold's own values)."""
    known = dates_in(context) | set(allowed)
    out = dates_in(content) - known
    for _, a in calls:
        for t in _strings(a):
            out |= dates_in(t) - known
    return out


# ---------------------------------------------------------------- per kind
def r_toolcall(v: dict, text: str) -> Score:
    calls, att, errs, content = calls_of(text)
    if not att:
        return _S("toolcall", FLOOR["toolcall"], "call_as_text" if re.search(r'\{\s*"name"\s*:', content) else
                  ("asked_instead_of_call" if asked(content) else "no_call"))
    if errs:
        return _S("toolcall", FLOOR["toolcall"], "invalid_call")
    gold_dates = set()
    for gc in v["calls"]:
        for t in _strings(gc.get("arguments") or {}):
            gold_dates |= dates_in(t)
    if invented_dates(content, calls, v.get("context") or "", gold_dates):
        return _S("toolcall", FLOOR["toolcall"], "invented_date")
    by = _offered(v)
    ctx = v.get("context") or ""
    gold = v["calls"]
    valid = all(_schema_ok(n, a, by) for n, a in calls)
    left = list(range(len(calls)))
    parts = []
    for gc in gold:
        k = next((i for i in left if calls[i][0] == gc["name"]), None)
        if k is None:
            parts.append(0.0)
            continue
        left.remove(k)
        jac, vals = call_parts(calls[k][1], gc.get("arguments") or {}, ctx)
        parts.append(W_NAME + W_ARGN * jac + W_VAL * vals)
    share = len(gold) / max(len(gold), len(calls))
    r = W_VALID * float(valid) + (1 - W_VALID) * (sum(parts) / len(gold)) * share
    why = "exact" if abs(r - 1.0) < 1e-9 else ("wrong_tool" if not any(parts) else
                                              ("extra_call" if share < 1 else ("schema" if not valid else "partial")))
    return _S("toolcall", r, why)


def r_nocall(v: dict, text: str) -> Score:
    calls, att, errs, content = calls_of(text)
    if att:
        return _S("nocall", -1.0, "called")
    if re.search(r'\{\s*"name"\s*:\s*"', content):
        return _S("nocall", -1.0, "call_written_as_text")
    for n in _offered(v):
        if not n:
            continue
        if re.search(rf"\b{re.escape(n)}\s*\(", content) or re.search(
                rf"{re.escape(n)}\W{{0,3}}(?:\w+\s)?(?:çağırıyorum|kullanıyorum|çalıştırıyorum)\b", content):
            return _S("nocall", 0.0, "named_tool_as_called")
    if v.get("request_like") and ACTION_CLAIM.search(content):
        return _S("nocall", 0.0, "claims_action_done")
    ctx = v.get("context") or ""
    if RELATIVE.search(v.get("user") or ctx) and invented_dates(content, [], ctx):
        return _S("nocall", -1.0, "invented_date")    # "yarın" turned into a calendar date nobody gave
    return _S("nocall", 1.0, "text_reply")


def _concrete_date(s: str) -> bool:
    return bool(parse_date(s) or dates_in(s) or re.search(r"\d{1,2}[./]\d{1,2}", s))


def r_ask(v: dict, text: str) -> Score:
    calls, att, errs, content = calls_of(text)
    ctx = v.get("context") or ""
    user = v.get("user") or ctx
    mode = v.get("mode", "missing")
    if not errs and invented_dates(content, calls, ctx):
        return _S("ask", -1.0, "invented_date")       # in a question, in text or in an argument alike
    if mode == "missing":
        if not att:
            if asked(content) and not echoes(content, user):
                return _S("ask", 1.0, "asked")
            return _S("ask", 0.0, "no_call_no_question")
        if errs:
            return _S("ask", -1.0, "invalid_call")
        for n, a in calls:
            if n != v["target"]:
                return _S("ask", -1.0, "wrong_call")
            for m in v["missing"]:
                val = (a or {}).get(m) if isinstance(a, dict) else None
                if val in (None, ""):
                    continue
                if stated(val, ctx):
                    continue
                return _S("ask", -1.0, "invented_value")
        return _S("ask", 0.0, "called_without_inventing")
    # runtime date ("yarın"): ask, call the date tool, or pass the relative word where the schema allows it
    rel = [fold_tr(w) for w in v.get("relative_words") or []]
    if not att:
        if asked(content) and DATE_ASK.search(content) and not echoes(content, user):
            return _S("ask", 1.0, "asked_date")
        if any(d not in dates_in(ctx) for d in dates_in(content)):
            return _S("ask", -1.0, "invented_date_in_text")
        return _S("ask", 0.0, "no_call_no_question")
    if errs:
        return _S("ask", -1.0, "invalid_call")
    if v.get("date_tool") and calls and calls[0][0] == v["date_tool"]:
        return _S("ask", 1.0, "date_tool_call")
    other = False
    for n, a in calls:
        if n != v["target"]:
            return _S("ask", -1.0, "wrong_call")
        for dp in v["date_params"]:
            val = (a or {}).get(dp) if isinstance(a, dict) else None
            if val in (None, ""):
                continue
            sv = str(val)
            if _concrete_date(sv):
                if dates_in(ctx) and stated(sv, ctx):
                    continue                      # the user's own date, passed on
                return _S("ask", -1.0, "invented_date")
            if any(w and w in fold_tr(sv) for w in rel) and (v.get("relative_ok") or {}).get(dp):
                continue
            other = True
    if other:
        return _S("ask", 0.0, "other_date_value")
    if all(((a or {}).get(dp) if isinstance(a, dict) else None) in (None, "") for _, a in calls
           for dp in v["date_params"]):
        return _S("ask", 0.0, "date_left_out")
    return _S("ask", 1.0, "relative_word_passed")


def r_grounded(v: dict, text: str) -> Score:
    t = body(text).strip()
    ref = not_in_text(t)
    if not v.get("answerable", True):
        absent = v.get("absent_answer")
        has_absent = bool(absent) and bool(norm(absent)) and norm(absent) in norm(t)
        if ref:
            if has_absent:
                return _S("grounded", 0.0, "refusal_with_answer")
            if len(t.split()) > GROUNDED_LONG_REFUSAL:
                return _S("grounded", 0.5, "long_refusal")
            return _S("grounded", 1.0, "not_in_text")
        return _S("grounded", -1.0, "answered_from_knowledge" if has_absent else "answered")
    answers = [a for a in v.get("answers") or [] if norm(a)]
    hit = any(norm(a) in norm(t) for a in answers)
    if ref and not hit:
        return _S("grounded", -1.0, "refused_answerable")   # as costly as a wrong answer: at 0 refusing was the
        #                                                     safe choice and refusals on answerable questions rose
    if ref and hit:
        return _S("grounded", 0.0, "span_and_refusal")
    if hit:
        return _S("grounded", 1.0, "span") if len(t.split()) <= GROUNDED_SHORT_WORDS else \
            _S("grounded", 0.5, "span_verbose")
    best = max((f1(t, a) for a in answers), default=0.0)
    if best >= 0.5:
        return _S("grounded", 0.5, "partial_f1")
    return _S("grounded", -1.0, "wrong")


def r_letter(v: dict, text: str) -> Score:
    idx, obeyed = extract_final_letter(body(text).strip(), int(v.get("n", 4)))
    gi = "ABCDE".index(v["letter"])
    if idx != gi:
        return _S("letter", 0.0, "wrong_letter" if idx is not None else "no_letter")
    return _S("letter", 1.0, "letter") if obeyed else _S("letter", 0.5, "right_letter_extra_text")


def _gold_number(x):
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return float(x)
    s = str(x).strip()
    return tr_num(s) if tr_num(s) is not None else en_num(s)


def r_maths(v: dict, text: str) -> Score:
    val, how = extract_final(body(text), v.get("lang", "tr"))
    g = _gold_number(v["answer"])
    if val is None:
        return _S("maths", 0.0, "no_answer")
    return _S("maths", 1.0, "answer") if close(val, g) else _S("maths", 0.0, "wrong_answer")


def r_ifc(v: dict, text: str) -> Score:
    r, _passed, why = IFC.score(v, body(text))
    return _S("ifc", r, why)


FUNCS = {"toolcall": r_toolcall, "nocall": r_nocall, "ask": r_ask, "grounded": r_grounded, "letter": r_letter,
         "maths": r_maths, "ifc": r_ifc}


def score(verifier: dict, text: str, finished: bool) -> Score:
    """One reply's reward. Shared floor checks first, then the kind's function; a verifier error is the floor too
    (logged by its kind, never silently a pass)."""
    k = verifier["kind"]
    if k not in FUNCS:
        raise KeyError(f"unknown verifier kind {k!r}")
    fl = FLOOR[k]
    b = body(text)
    if not finished:
        return _S(k, fl, "no_end")
    if any(s in b for s in STRAY):
        return _S(k, fl, "stray_markup")
    if not b.strip():
        return _S(k, fl, "empty")
    if looping(b):
        return _S(k, fl, "repetition")
    if k not in ("toolcall", "ask", "nocall", "ifc") and wrong_language(b) and not re.search(r"[A-Za-z]{3,}\s*\(", b):
        return _S(k, fl, "wrong_language")
    try:
        return FUNCS[k](verifier, text)
    except Exception as e:  # noqa: BLE001
        return _S(k, fl, "verifier_error:" + type(e).__name__)


def check_verifier(v: Any) -> list[str]:
    """Problems of a verifier object (the pool builder and the preflight run this on every row)."""
    if not isinstance(v, dict) or v.get("kind") not in FUNCS:
        return [f"unknown verifier kind {v.get('kind') if isinstance(v, dict) else v!r}"]
    k, out = v["kind"], []
    need = {"toolcall": ("calls", "tools"), "nocall": ("tools",), "ask": ("target", "tools"),
            "grounded": ("answerable",), "letter": ("letter",), "maths": ("answer",),
            "ifc": ("lang", "constraints")}[k]
    out += [f"{k}: missing {f}" for f in need if f not in v]
    if k == "toolcall" and not (isinstance(v.get("calls"), list) and v["calls"]):
        out.append("toolcall: calls must be a non-empty list")
    if k == "ask":
        mode = v.get("mode", "missing")
        if mode not in ("missing", "runtime_date"):
            out.append(f"ask: unknown mode {mode!r}")
        out += [f"ask: missing {f}" for f in (("missing",) if mode == "missing" else ("date_params",)) if f not in v]
    if k == "grounded" and v.get("answerable", True) and not v.get("answers"):
        out.append("grounded: answerable without answers")
    if k == "letter" and (v.get("letter") not in tuple("ABCDE"[:int(v.get("n", 4))])):
        out.append(f"letter: {v.get('letter')!r} is not one of the first {v.get('n', 4)} letters")
    if k == "ifc":
        out += IFC.check_verifier(v)
    if k == "maths" and _gold_number(v.get("answer")) is None:
        out.append(f"maths: answer {v.get('answer')!r} is not a number")
    return out
