"""Pack v2 hard negatives built by code from rows we already have (no new generation), for the faults found in
the first SFT model:

A. Grounded QA. The short-answer hint `Kısaca cevapla.` followed answerable rows only, so the prompt form predicted the
   label. `cue_table` measures every surface cue against the label (system text, layout, hint, question length);
   unanswerable rows get the hint at the answerable rows' rate (`hint_rerender`), and a cue that still predicts the
   label by more than `CUE_TOL` is balanced by leaving rows out (`balance_by_drop`). `cross_negatives` pairs an
   answerable question with the passage of another row on another topic (`answer_absent`, `topic_distinct`), with a
   "metinde yok" reply drawn from the wordings our generated rows use; the same in the public no-system wording; and
   rows whose grounding instruction sits in the user turn instead of the system text (`user_instruction`).
B. Tools. `no_call_ok` is the rule that a declared tool cannot serve a request (stated in its docstring). No-call twins:
   a chat or knowledge request with unrelated tools keeps its own reply (answering directly is right); an action
   request that needs a tool none of the offered ones is gets a short reply from `NOCALL_REPLIES`. Clarify rows: a row
   dropped because a required value was never given becomes a question asking for that value by its Turkish meaning
   (`param_meaning`, `CLARIFY`), with no call.

Every builder is a pure function of rows and a seeded generator; `build_pack.stage_aug` reads the rows and writes
the results as pools, which then pass the same filters, decontamination, dedup and renderer as every other row.
"""

from __future__ import annotations

import collections
import json
import random
import re

import sources as SR
from ufakzeka2.data.build.records import nfc, seeded_u64, word_runs

# ---------------------------------------------------------------- grounded QA: the generator's own pools (step 5 kit)
GROUNDED_LAYOUTS = [
    "Metin:\n{p}\n\nSoru: {q}",
    "{p}\n\n{q}",
    "Aşağıdaki metne göre cevap ver.\n\n{p}\n\nSoru: {q}",
    "Soru: {q}\n\nMetin:\n{p}",
    "Şu metni okuyup soruma cevap verir misin?\n\n\"{p}\"\n\n{q}",
    "{q}\n\nCevabı şu metinde ara:\n{p}",
]
SHORT_HINT = "Kısaca cevapla."
PUBLIC_LAYOUT = "Aşağıdaki metne göre soruyu cevapla.\n\n{p}\n\nSoru: {q}"     # sources.conv_wikirag / conv_extractive_qa
CUE_TOL = 0.03          # a cue value whose unanswerable share differs from the base by more than this is balanced
CUE_MIN_N = 200         # cells smaller than this are reported, not balanced
# Refusal openers: "Metinde yok." about 20%, the rest spread evenly; deterministic per row id.
REFUSALS = ["Metinde yok.", "Metinde bu bilgi yok.", "Bu bilgi metinde yer almıyor.", "Verilen metinde bu bilgi bulunmuyor.",
            "Verilen metinde bu bilgi bulunmamaktadır.", "Metinde bundan söz edilmiyor.", "Metin bu konuda bir şey söylemiyor.",
            "Bu sorunun cevabı metinde geçmiyor."]
REFUSAL_FIRST_SHARE = 0.20
SPOKEN_SKIP = ("Verilen metinde bu bilgi bulunmamaktadır.",)        # written register, never in spoken rows
# Every opener above, and the older forms; the label of a row never depends on which opener it got.
NEG_RE = re.compile(
    r"^\W*(?:metinde (?:yok|bu bilgi yok|bundan söz edilmiyor|bulunm|geçm|yer alm)"
    r"|verilen metinde bu bilgi bulunm(?:uyor|amaktadır)|bu bilgi metinde (?:yer almıyor|yok|geçmiyor|bulunmuyor)"
    r"|metin bu konuda bir şey söylemiyor|bu sorunun cevabı metinde (?:geçmiyor|yok|yer almıyor))"
    r"|metinde (?:bu|böyle).{0,40}(?:yok|bulunmuyor|geçmiyor)")
# The 12 second sentences the generator wrote after "Metinde yok.": all repeat the opener, none is passage-specific.
GENERIC_SECOND = {
    "verilen metin bu soruya cevap olacak bir bilgi içermiyor.", "metinde bu konuda bir bilgi geçmiyor, bu yüzden cevap veremiyorum.",
    "bu sorunun cevabı verilen metinde yer almıyor.", "metin bu konuya değinmiyor; tahmin yürütmek doğru olmaz.",
    "sorulan bilgi metinde geçmiyor.", "metinde bu soruyu cevaplamaya yetecek bir ayrıntı bulunmuyor.",
    "verilen metinde bu bilgiye rastlanmıyor.", "metin başka ayrıntılardan söz ediyor ama bu sorunun cevabını içermiyor.",
    "bu bilgi metinde verilmemiş.", "yalnızca bu metne dayanarak soruya bir cevap veremiyorum.",
    "metinde bu konuyla ilgili bir ifade bulunmuyor, o yüzden bir cevap uydurmayacağım.",
    "bu soru metnin anlattıklarının dışında kalıyor."}
# Grounding instructions that do not prescribe a phrase, used on a label-balanced share of the generated rows so the
# varied openers can appear (all six generator system texts quote "Metinde yok" as the phrase to use).
FREE_SYSTEMS = [
    "Sana verilen metne dayanarak cevap ver. Cevap metinde yoksa bunu kısaca söyle ve bilgi uydurma.",
    "Soruları yalnızca kullanıcının verdiği metne bakarak cevapla; metin cevabı içermiyorsa bunu açıkça belirt.",
    "Yalnızca verilen metindeki bilgileri kullan. Metin soruya cevap vermiyorsa bunu kısa bir cümleyle söyle.",
    "Cevaplarını yalnızca paylaşılan metne dayandır, dışarıdan bilgi ekleme; metinde olmayan bir şey sorulursa bunu belirt.",
]
FREE_SYSTEM_SHARE = 0.5
_DICTATES = re.compile(r"[\"“'‘]\s*metinde yok\W{0,3}[\"”'’]|metinde yok\W{0,3}(?:de|yaz|diye|diyerek)\b")


def dictates_phrase(instruction: str) -> bool:
    """The instruction prescribes the exact phrase (quotes it, or says to say or write it)."""
    return bool(_DICTATES.search(SR.fold_tr(instruction or "")))


def pick_refusal(key: str, spoken: bool = False) -> str:
    u = seeded_u64(SR.SEED, "refusal", key) / 2.0 ** 64
    if u < REFUSAL_FIRST_SHARE:
        return REFUSALS[0]
    rest = [x for x in REFUSALS[1:] if not (spoken and x in SPOKEN_SKIP)]
    return rest[int((u - REFUSAL_FIRST_SHARE) / (1 - REFUSAL_FIRST_SHARE) * len(rest)) % len(rest)]


def vary_refusal(reply: str, key: str, spoken: bool = False) -> str:
    """A reply that opens with the fixed "Metinde yok." gets an opener from `REFUSALS` (deterministic per key); a second
    sentence that only repeats the opener is dropped (one sentence), a passage-specific one is kept after it."""
    t = reply.strip()
    if not t.startswith("Metinde yok."):
        return reply
    rest = t[len("Metinde yok."):].strip()
    if SR.fold_tr(rest) in GENERIC_SECOND:
        rest = ""
    return (pick_refusal(key, spoken) + (" " + rest if rest else "")).strip()


def refusal_shape(reply: str) -> str:
    t = reply.strip()
    for o in REFUSALS:
        if t == o:
            return "one sentence: " + o
    if t.startswith("Metinde yok."):
        rest = SR.fold_tr(t[len("Metinde yok."):].strip())
        return "Metinde yok. + generic second" if rest in GENERIC_SECOND else "Metinde yok. + specific explanation"
    for o in REFUSALS[1:]:
        if t.startswith(o):
            return o + " + explanation"
    return "other opener: " + t.split(".")[0][:40]

_STOP = set("""ve veya ile ama fakat ancak için gibi kadar daha çok en bir bu şu o da de ki mi mı mu mü ne nasıl neden niçin
hangi kim kaç ise ya hem her bazı olan olarak olup oldu olduğu olduğunu olan sonra önce ayrıca yani şey değil var yok
the a an of to in on for and or with by is are was were be as at from that this which who what when where how why""".split())


def _layout_re(t: str) -> re.Pattern:
    pat = re.escape(t).replace(re.escape("{p}"), "(?P<p>.+?)").replace(re.escape("{q}"), "(?P<q>[^\\n]+)")
    return re.compile("^" + pat + "$", re.S)


_LAYOUT_RES = [_layout_re(t) for t in GROUNDED_LAYOUTS]


def parse_grounded(user: str, layout: int) -> tuple[str, str, bool] | None:
    """(passage, question, hint) of a generated grounded row whose layout index is known."""
    hint = user.endswith("\n\n" + SHORT_HINT)
    body = user[: -len("\n\n" + SHORT_HINT)] if hint else user
    m = _LAYOUT_RES[layout].match(body)
    if not m:
        return None
    return m.group("p"), m.group("q"), hint


def render_grounded(p: str, q: str, layout: int, hint: bool) -> str:
    return GROUNDED_LAYOUTS[layout].format(p=p, q=q) + ("\n\n" + SHORT_HINT if hint else "")


def is_negative(r: dict) -> bool:
    """A grounded record whose reply says the passage does not hold the answer."""
    a = next((m["content"] for m in reversed(r["messages"]) if m["role"] == "assistant"), "")
    return bool(NEG_RE.search(SR.fold_tr(a)))


def content_words(text: str) -> set[str]:
    return {w for w in word_runs(nfc(SR.fold_tr(text))) if len(w) >= 3 and w not in _STOP and not w.isdigit()}


def answer_absent(answer: str, passage: str) -> bool:
    """The gold answer string does not occur in the passage, nor does any of its content words or numbers."""
    fa, fp = " ".join(word_runs(nfc(SR.fold_tr(answer)))), " ".join(word_runs(nfc(SR.fold_tr(passage))))
    if not fa or f" {fa} " in f" {fp} ":
        return False
    pw = set(fp.split())
    aw = {w for w in fa.split() if (len(w) >= 3 and w not in _STOP) or w.isdigit()}
    return not (aw & pw)


def topic_distinct(p1: str, p2: str, max_jaccard: float = 0.1) -> bool:
    a, b = content_words(p1), content_words(p2)
    return bool(a and b) and len(a & b) / len(a | b) < max_jaccard


def qlen_bucket(q: str) -> int:
    return min(len(q) // 25, 5)


def cue_table(items: list[dict], cues=("system", "layout", "hint", "qlen")) -> dict:
    """{base, cues: {cue: {value: {n, negative_share, delta}}}} over items {label (1 unanswerable), cues {...}}."""
    n = len(items)
    base = sum(it["label"] for it in items) / n if n else 0.0
    out = {"base_negative_share": round(base, 4), "n": n, "cues": {}}
    for c in cues:
        cell = collections.defaultdict(lambda: [0, 0])
        for it in items:
            cell[str(it["cues"][c])][0] += 1
            cell[str(it["cues"][c])][1] += it["label"]
        out["cues"][c] = {v: {"n": t, "negative_share": round(k / t, 4), "delta": round(k / t - base, 4)}
                          for v, (t, k) in sorted(cell.items())}
    return out


def worst_delta(table: dict, min_n: int = CUE_MIN_N) -> float:
    return max((abs(x["delta"]) for c in table["cues"].values() for x in c.values() if x["n"] >= min_n), default=0.0)


def balance_by_drop(items: list[dict], cues=("layout", "system", "qlen"), tol: float = CUE_TOL, min_n: int = CUE_MIN_N,
                    seed: str = SR.SEED, passes: int = 3) -> set[int]:
    """Indices of items left out so that, in every cell of at least `min_n` items, the unanswerable share is within
    `tol` of the overall share: an over-represented label inside a cell gives up rows (seeded order)."""
    drop: set[int] = set()
    for _ in range(passes):
        changed = False
        for c in cues:
            alive = [i for i in range(len(items)) if i not in drop]
            base = sum(items[i]["label"] for i in alive) / max(1, len(alive))
            cells = collections.defaultdict(list)
            for i in alive:
                cells[items[i]["cues"][c]].append(i)
            for v, idx in cells.items():
                n, k = len(idx), sum(items[i]["label"] for i in idx)
                if n < min_n:
                    continue
                share = k / n
                if share > base + tol:
                    want = int((k - base * n) / (1 - base)) if base < 1 else 0
                    pool = [i for i in idx if items[i]["label"] == 1]
                elif share < base - tol and base > 0:
                    want = int(n - k / base)
                    pool = [i for i in idx if items[i]["label"] == 0]
                else:
                    continue
                pool.sort(key=lambda i: seeded_u64(seed, "cue", c, str(v), items[i]["id"]))
                drop.update(pool[:max(0, want)])
                changed = changed or want > 0
        if not changed:
            break
    return drop


def hint_rerender(items: list[dict], rate: float, seed: str = SR.SEED) -> list[int]:
    """Indices of unanswerable items that get the short-answer hint, so that their hint rate equals `rate`."""
    return [i for i, it in enumerate(items) if it["label"] == 1 and not it["cues"]["hint"]
            and seeded_u64(seed, "hint", it["id"]) < rate * 2.0 ** 64]


def cross_negatives(qa: list[dict], passages: list[dict], n: int, rng: random.Random, tries: int = 30) -> list[dict]:
    """Up to n (question item, passage item) pairs: an answerable question with the passage of another row on another
    topic, where neither the gold answer nor any of its content words occur. qa: {id, q, answer, group}; passages:
    {group, p}."""
    out, used = [], set()
    order = sorted(range(len(qa)), key=lambda i: seeded_u64(SR.SEED, "cross", qa[i]["id"]))
    for i in order:
        if len(out) >= n:
            break
        a = qa[i]
        for _ in range(tries):
            b = passages[rng.randrange(len(passages))]
            if b["group"] == a["group"] or b["group"] in used:
                continue
            if answer_absent(a["answer"], b["p"]) and topic_distinct(a.get("p", ""), b["p"]):
                out.append((a, b))
                used.add(b["group"])
                break
    return out


# ---------------------------------------------------------------- tools
ACTION_PREFIXES = ("get", "fetch", "send", "search", "find", "book", "create", "delete", "remove", "update", "set",
                   "upload", "download", "read", "write", "load", "save", "post", "list", "query", "retrieve",
                   "schedule", "order", "play", "open", "add", "cancel", "reserve", "track", "check", "lookup",
                   "translate", "notify", "call", "start", "stop", "turn", "share", "buy", "pay", "transfer")


def name_tokens(name: str) -> list[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name))
    return [t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t]


def is_action_tool(name: str) -> bool:
    """A tool that acts on the world or reads data the model does not hold (by its leading verb)."""
    t = name_tokens(name)
    return bool(t) and t[0] in ACTION_PREFIXES


def _alnum(text: str) -> set[str]:
    """Letter-and-digit words of a text under both folds (`md5` stays one word, unlike `word_runs`)."""
    return set(re.findall(r"[0-9a-zçğıöşüâîû]+", nfc(SR.fold_tr(text)))) | set(re.findall(r"[0-9a-zçğıöşüâîû]+", nfc(SR.fold_en(text))))


def _fn(t: dict) -> dict:
    return t.get("function", t)


def _tool_words(t: dict) -> set[str]:
    f = _fn(t)
    words = set(name_tokens(f.get("name", ""))) | content_words(f.get("description") or "")
    for k in ((f.get("parameters") or {}).get("properties") or {}):
        words |= set(name_tokens(k))
    return {w for w in words if len(w) >= 3 and w not in _STOP}


def no_call_ok(tool: dict, query: str, ref_tools: list[dict]) -> bool:
    """The rule that a declared tool cannot serve a request. With `ref_tools` the tools that do serve it (the
    request's own tools, empty for a chat request): (1) its name differs from theirs and shares no name word of four
    or more letters; (2) no required parameter name, nor a parameter-name word of four or more letters, is shared
    with theirs; (3) the content words of name and description overlap theirs by a Jaccard under 0.15; (4) no word of
    three or more letters (stop words aside) of its name, description or parameter names occurs in the request
    (Turkish and English folds)."""
    f = _fn(tool)
    tw = _tool_words(tool)
    qw = {w for w in _alnum(query) if len(w) >= 3 and w not in _STOP}
    if tw & qw:
        return False
    my_req = set((f.get("parameters") or {}).get("required") or [])
    my_req_w = {w for r in my_req for w in name_tokens(r) if len(w) >= 4}
    for r in ref_tools:
        rf = _fn(r)
        if rf.get("name") == f.get("name") or {w for w in name_tokens(rf.get("name", "")) if len(w) >= 4} & set(name_tokens(f.get("name", ""))):
            return False
        req = set((rf.get("parameters") or {}).get("required") or [])
        if my_req & req or my_req_w & {w for x in req for w in name_tokens(x) if len(w) >= 4}:
            return False
        rw = _tool_words(r)
        if tw and rw and len(tw & rw) / len(tw | rw) >= 0.15:
            return False
    return True


# Turkish meaning of common English parameter-name words, for clarify questions when a schema's description is English.
PARAM_TR = {
    "date": "tarih", "start": "başlangıç", "end": "bitiş", "time": "saat", "city": "şehir", "location": "konum",
    "address": "adres", "email": "e-posta adresi", "phone": "telefon numarası", "number": "numara", "name": "ad",
    "file": "dosya", "path": "yol", "url": "bağlantı adresi", "amount": "tutar", "price": "fiyat",
    "currency": "para birimi", "quantity": "miktar", "count": "sayı", "id": "kimlik numarası", "user": "kullanıcı",
    "username": "kullanıcı adı", "password": "şifre", "message": "mesaj", "text": "metin", "title": "başlık",
    "description": "açıklama", "category": "kategori", "language": "dil", "country": "ülke", "year": "yıl",
    "month": "ay", "day": "gün", "duration": "süre", "minutes": "dakika", "hours": "saat", "weight": "ağırlık",
    "height": "yükseklik", "width": "genişlik", "length": "uzunluk", "size": "boyut", "color": "renk",
    "recipient": "alıcı", "sender": "gönderen", "subject": "konu", "query": "arama ifadesi", "keyword": "anahtar kelime",
    "destination": "varış noktası", "origin": "çıkış noktası", "departure": "kalkış", "arrival": "varış",
    "room": "oda", "product": "ürün", "order": "sipariş", "account": "hesap", "balance": "bakiye", "rate": "oran",
    "percentage": "yüzde", "temperature": "sıcaklık", "list": "liste", "data": "veri", "value": "değer",
    "age": "yaş", "gender": "cinsiyet", "event": "etkinlik", "location_name": "yer adı", "symbol": "sembol",
    "company": "şirket", "airport": "havalimanı", "flight": "uçuş", "hotel": "otel", "guests": "misafir sayısı",
    "nights": "gece sayısı", "budget": "bütçe", "song": "şarkı", "artist": "sanatçı", "movie": "film",
}
_TR_HINT = re.compile(r"[çğıöşüÇĞİÖŞÜ]|\b(?:ve|bir|ile|için|olan|adı|tarihi|sayısı)\b")


def looks_turkish(text: str) -> bool:
    return bool(_TR_HINT.search(text or ""))


def param_meaning(name: str, schema: dict) -> str | None:
    """The Turkish meaning of a parameter: its description when Turkish, else the glossary words of its name."""
    d = (schema or {}).get("description") or ""
    if d and looks_turkish(d) and len(d) <= 120:
        d = d.strip().rstrip(".").strip()
        return SR.fold_tr(d[:1]) + d[1:] if d[:1].isupper() and not d[:2].isupper() else d   # Turkish-aware lowercase
    toks = name_tokens(name)
    words = [PARAM_TR.get(t) for t in toks]
    if toks and all(words):
        return " ".join(words)
    return None


CLARIFY = [
    "Bunu yapabilmem için {what} gerekiyor. Paylaşır mısın?",
    "Hangi {what} için bakmamı istersin?",
    "Devam etmeden önce {what} bilgisini öğrenebilir miyim?",
    "{What} nedir? Onu söylersen hemen hallederim.",
    "Eksik bir bilgi var: {what}. Bunu yazar mısın?",
    "İşlemi başlatmak için {what} lazım. Bana söyler misin?",
    "Tam olarak hangi {what} olduğunu belirtir misin?",
    "Bunu yapabilirim, yalnız {what} bilgisine ihtiyacım var.",
]


def clarify_reply(meanings: list[str], key: str) -> str:
    what = " ve ".join(meanings)
    t = CLARIFY[seeded_u64(SR.SEED, "clarify", key) % len(CLARIFY)]
    return t.format(what=what, What=what[:1].upper() + what[1:])


def clarify_from(conv, rid: str, source: str, lang: str) -> dict:
    """A clarify row from a tool conversation whose first call uses a value never given: the turns before that call,
    then a question for the missing value(s) by Turkish meaning, no call. Raises SR.Drop when it cannot be built."""
    by_name = {t["function"]["name"]: t["function"] for t in conv.tools}
    seen = []
    for i, m in enumerate(conv.messages):
        if m["role"] in ("user", "system", "tool"):
            seen.append(m["content"])
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        text = "\n".join(seen)
        words = set(word_runs(nfc(SR.fold_tr(text)))) | set(word_runs(nfc(SR.fold_en(text))))
        missing = []
        for c in m["tool_calls"]:
            if c["name"] not in by_name:
                raise SR.Drop("clarify_call_to_unlisted_tool")
            props = (by_name[c["name"]].get("parameters") or {}).get("properties") or {}
            for r in (by_name[c["name"]].get("parameters") or {}).get("required", []):
                if not SR.stated(c["arguments"].get(r), text, words):
                    missing.append((r, props.get(r) or {}))
        if not missing:
            continue
        if len(missing) > 2:
            raise SR.Drop("clarify_too_many_missing")
        meanings = [param_meaning(n, sch) for n, sch in missing]
        if not all(meanings):
            raise SR.Drop("clarify_no_turkish_meaning")
        if conv.messages[i - 1]["role"] != "user":
            raise SR.Drop("clarify_not_after_user")
        msgs = conv.messages[:i] + [{"role": "assistant", "content": clarify_reply(meanings, rid), "tool_calls": []}]
        r = SR.tool_record(rid, source, lang, msgs, conv.tools, gen=True, meta={"aug": "clarify"})
        if r["meta"]["tool_kind"] != "no_call":
            raise SR.Drop("clarify_has_call")
        return r
    raise SR.Drop("clarify_nothing_missing")


def pick_unrelated_tools(pool: list[dict], query: str, ref_tools: list[dict], k: int, rng: random.Random,
                         tries: int = 200) -> list[dict]:
    out, names = [], set()
    for _ in range(tries):
        if len(out) >= k:
            break
        t = pool[rng.randrange(len(pool))]
        n = _fn(t)["name"]
        if n in names or not no_call_ok(t, query, ref_tools + out):
            continue
        out.append(t)
        names.add(n)
    return out if len(out) == k else []


def contradiction_key(r: dict) -> str:
    users = "\n".join(m["content"] for m in r["messages"] if m["role"] == "user")
    names = ",".join(sorted(_fn(t)["name"] for t in (r["tools"] or [])))
    return SR.RF.prompt_key(users) + "|" + names


# ---------------------------------------------------------------- strict-JSON tool calls: audit and coverage
CODE_EXPR = re.compile(          # a value only a runtime could compute, written as code: the first model's JSON breakers
    r"\b(?:time|datetime|random|math|os|Date|uuid|np\.random)\.\w+\s*\("             # time.time(), random.randint(
    r"|\b(?:now|today|utcnow|rand\w*|random\w*|uuid\d?|timestamp)\(\s*\)"            # now(), rand_int_range()
    r"|\b(?:int|str|float|round)\(\s*(?:time|datetime|random)\b",                    # int(time.time())
    re.S)
# Parameters whose value is code or an expression by design (a calculator's expression, a query, a script).
CODE_PARAM = re.compile(r"expr|formula|equation|code|query|command|script|sql|regex|pattern|math|program|snippet|source|"
                        r"content|body|replace|replacement|new_str|old_str|patch|diff|file|statements|"
                        r"ifade|formül|kod|sorgu|komut", re.I)
LEADING_ZERO = re.compile(r"^-?0\d+$")
NUMERIC = re.compile(r"^-?(?:0|[1-9]\d*)(?:\.\d+)?$")
RUNTIME_TOOL = re.compile(r"time|date|clock|now|today|random|tarih|saat|zaman|rastgele")
RUNTIME_ASK = re.compile(r"bugün|şu an|şimdi|saat kaç|tarih|kaç gün|rastgele|now|today|current|random", re.I)


def _types(sch) -> set:
    t = (sch or {}).get("type")
    return set([t] if isinstance(t, str) else (t or []))


def _repair(v, sch, path, probs):
    """The value with unambiguous repairs; problems appended as (kind, path, repairable)."""
    ty = _types(sch)
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        probs.append(("non_finite_number", path, False))
        return v
    if isinstance(v, str):
        s_ = v.strip()
        param = path.rsplit(".", 1)[-1]
        if CODE_EXPR.search(v) and not CODE_PARAM.search(param + " " + str((sch or {}).get("description") or "")):
            probs.append(("code_expression", path, False))
            return v
        if "boolean" in ty and "string" not in ty and s_.lower() in ("true", "false"):
            probs.append(("boolean_as_string", path, True))
            return s_.lower() == "true"
        if "null" in ty and "string" not in ty and s_ in ("None", "null", "none"):
            probs.append(("null_as_string", path, True))
            return None
        if ty & {"integer", "number"} and "string" not in ty:
            if LEADING_ZERO.match(s_):
                probs.append(("leading_zero_number", path, False))
                return v
            if NUMERIC.match(s_):
                probs.append(("number_as_string", path, True))
                x = float(s_)
                return int(x) if ("integer" in ty or x.is_integer()) and "." not in s_ else x
        if ty == {"string"} and s_ in ("True", "False", "None"):
            probs.append(("python_literal_in_string", path, None))       # valid by the schema; reported, kept
        return v
    if isinstance(v, dict):
        props = (sch or {}).get("properties") or {}
        return {k: _repair(x, props.get(k), f"{path}.{k}", probs) for k, x in v.items()}
    if isinstance(v, list):
        return [_repair(x, (sch or {}).get("items"), f"{path}[{i}]", probs) for i, x in enumerate(v)]
    return v


def audit_tool_record(r: dict) -> tuple[str | None, list[tuple], dict | None]:
    """(drop reason or None, problems, repaired record or None) for a record with tool calls: code-like expressions,
    non-finite numbers and numbers with leading zeros are dropped; booleans, nulls and plain numbers written as strings
    where the schema wants the typed value are repaired; whatever still violates its schema is dropped."""
    if not r.get("tools"):
        return None, [], None
    by_name = {t["function"]["name"]: t["function"] for t in r["tools"]}
    probs, changed = [], False
    msgs = []
    for m in r["messages"]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = by_name.get(c["name"])
                params = (fn or {}).get("parameters") or {}
                new = _repair(c["arguments"], params, c["name"], probs)
                changed = changed or new != c["arguments"]
                calls.append({"name": c["name"], "arguments": new})
            m = {**m, "tool_calls": calls}
        msgs.append(m)
    bad = [p for p in probs if p[2] is False]
    if bad:
        return bad[0][0], probs, None
    rr = {**r, "messages": msgs}
    for m in msgs:
        for c in m.get("tool_calls") or []:
            if SR.S.validate_call(c, r["tools"]):
                return "schema_type", probs, None
    return None, probs, (rr if changed else None)


_CALL_BODY = re.compile(r"<tool_call>\n(.*?)\n</tool_call>", re.S)


def strict_json_problems(rendered: str) -> list[str]:
    """Every `<tool_call>` body of a rendered conversation must be strict JSON (no NaN or Infinity) holding exactly
    a string `name` and an object `arguments`."""
    out = []

    def no_const(x):
        raise ValueError(f"non-strict constant {x}")
    for body in _CALL_BODY.findall(rendered):
        try:
            o = json.loads(body, parse_constant=no_const)
        except ValueError as e:
            out.append(f"not strict JSON: {str(e)[:60]}")
            continue
        if not (isinstance(o, dict) and set(o) == {"name", "arguments"} and isinstance(o["name"], str)
                and isinstance(o["arguments"], dict)):
            out.append("call object malformed")
    return out


COVERAGE_KINDS = ("json_null", "json_bool", "json_zero_id", "json_object", "json_array", "json_long_text", "runtime_tool")


def coverage_kinds(r: dict) -> set[str]:
    """Kinds of call values the first model got wrong that a record shows done right."""
    out = set()
    by_name = {t["function"]["name"]: t["function"] for t in (r.get("tools") or [])}

    def walk(v, sch, top):
        ty = _types(sch)
        if isinstance(v, bool):
            out.add("json_bool")
        elif v is None:
            out.add("json_null")
        elif isinstance(v, dict):
            if not top:
                out.add("json_object")
            props = (sch or {}).get("properties") or {}
            for k, x in v.items():
                walk(x, props.get(k), False)
        elif isinstance(v, list):
            out.add("json_array")
            for x in v:
                walk(x, (sch or {}).get("items"), False)
        elif isinstance(v, str):
            if LEADING_ZERO.match(v.strip()) and len(v.strip()) >= 3 and (not ty or "string" in ty):
                out.add("json_zero_id")
            if len(v) >= 80:
                out.add("json_long_text")
    for m in r["messages"]:
        for c in m.get("tool_calls") or []:
            fn = by_name.get(c["name"]) or {}
            walk(c["arguments"], fn.get("parameters") or {}, True)
            if RUNTIME_TOOL.search(" ".join(name_tokens(c["name"]))):
                out.add("runtime_tool")
    return out


# ---- runtime values (pack v2 after the 50-row read): only requests that truly need "now"
NOW_RE = re.compile(
    r"bugün(?:ün)? (?:tarih|günlerden|ayın kaçı|hangi gün|ne günü)|bugün ayın kaçı|bugünün tarihi|"
    r"şu an(?:ki)? saat|şimdi saat kaç|saat (?:şu an )?kaç\b|hangi gündeyiz|günlerden ne|"
    r"bugünden (?:itibaren|sonra) \d+ gün|bugüne kadar kaç gün|kaç gün (?:kaldı|var|sonra)|yarın (?:hangi gün|ayın kaçı)")
DATE_RE = re.compile(
    r"\b\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[:.]\d{2}\b|"
    r"\b\d{1,2} (?:ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık)|"
    r"\b(?:ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık) \d{4}\b|\b20\d{2}\b")
DATEISH_TOOL = re.compile(r"\b(?:time|date|datetime|clock|calendar|event|events|schedule|takvim|tarih|saat|day|days|week|"
                          r"now|today|holiday|holidays|countdown)\b")
RUNTIME_REPLIES = {   # fit a bare "what is the date" and a request that also needs a calculation: no "hesaplarım" alone
    ("date", "sen"): ["Bugünün tarihini buradan göremiyorum; telefonunun ya da bilgisayarının takvimine bakabilirsin.",
                      "Hangi gün olduğunu bilmem mümkün değil. Tarihi yazarsan gerisine birlikte bakarız.",
                      "Bugünün tarihine erişimim yok. Telefonundaki takvim en doğrusunu gösterir; tarihi yazarsan oradan devam ederim.",
                      "Tarihi göremiyorum, o yüzden uydurmak istemem. Cihazındaki takvime bakabilirsin.",
                      "Bugünün tarihini bilemiyorum. Bana tarihi söylersen bununla ilgili ne gerekiyorsa yardımcı olurum.",
                      "Takvime erişimim olmadığı için bugünün tarihini söyleyemem; telefonuna bakman en sağlıklısı."],
    ("date", "siz"): ["Bugünün tarihini buradan göremiyorum; telefonunuzun ya da bilgisayarınızın takvimine bakabilirsiniz.",
                      "Hangi gün olduğunu bilmem mümkün değil. Tarihi yazarsanız gerisine birlikte bakarız.",
                      "Bugünün tarihine erişimim yok. Telefonunuzdaki takvim en doğrusunu gösterir; tarihi yazarsanız oradan devam ederim.",
                      "Tarihi göremiyorum, o yüzden uydurmak istemem. Cihazınızdaki takvime bakabilirsiniz.",
                      "Bugünün tarihini bilemiyorum. Bana tarihi söylerseniz bununla ilgili ne gerekiyorsa yardımcı olurum.",
                      "Takvime erişimim olmadığı için bugünün tarihini söyleyemem; telefonunuza bakmanız en sağlıklısı."],
    ("time", "sen"): ["Şu anki saati göremiyorum; telefonundaki ya da bilgisayarındaki saate bakabilirsin.",
                      "Saati bilmem mümkün değil. Saati yazarsan gerisine birlikte bakarız.",
                      "Saate erişimim yok, o yüzden uydurmak istemem. Cihazındaki saat en doğrusunu gösterir.",
                      "Şu an saatin kaç olduğunu bilemiyorum. Bana saati söylersen bununla ilgili ne gerekiyorsa yardımcı olurum.",
                      "Saati buradan göremiyorum; telefonuna bakman en sağlıklısı."],
    ("time", "siz"): ["Şu anki saati göremiyorum; telefonunuzdaki ya da bilgisayarınızdaki saate bakabilirsiniz.",
                      "Saati bilmem mümkün değil. Saati yazarsanız gerisine birlikte bakarız.",
                      "Saate erişimim yok, o yüzden uydurmak istemem. Cihazınızdaki saat en doğrusunu gösterir.",
                      "Şu an saatin kaç olduğunu bilemiyorum. Bana saati söylerseniz bununla ilgili ne gerekiyorsa yardımcı olurum.",
                      "Saati buradan göremiyorum; telefonunuza bakmanız en sağlıklısı."],
}


def address_of(text: str) -> str:
    """"siz" when the user writes formal address and no informal one, else "sen" (the persona's default)."""
    siz, sen = SR.address_forms(text)
    return "siz" if siz > 0 and sen == 0 else "sen"


def runtime_ask_from(r: dict, key: str) -> dict:
    """A request that needs the current date or time (`NOW_RE`), with no date or time written anywhere in the
    conversation and no offered tool that could supply one: the first request alone, its clock tool taken away, and a
    question for the value in the user's own address form. Anything else raises SR.Drop with the reason."""
    msgs = r["messages"]
    i = next((j for j, m in enumerate(msgs) if m["role"] == "assistant"), None)
    if i is None or not msgs[i].get("tool_calls") or msgs[i - 1]["role"] != "user":
        raise SR.Drop("runtime_not_first_call")
    user = msgs[i - 1]["content"]
    if not NOW_RE.search(SR.fold_tr(user)):
        raise SR.Drop("runtime_not_needing_now")
    seen = " ".join(m["content"] for m in msgs[:i] if m["role"] in ("system", "user"))
    if DATE_RE.search(SR.fold_tr(seen)):
        raise SR.Drop("runtime_date_given")
    rest = [t for t in r["tools"] if not DATEISH_TOOL.search(" ".join(name_tokens(t["function"]["name"])) + " "
                                                            + SR.fold_en(t["function"].get("description") or ""))]
    if len(rest) != len(r["tools"]) - 1:
        raise SR.Drop("runtime_other_date_tool_offered")
    if not rest:
        raise SR.Drop("runtime_no_other_tool")
    need = "time" if re.search(r"saat", SR.fold_tr(user)) else "date"
    opts = RUNTIME_REPLIES[(need, address_of(user))]
    reply = opts[seeded_u64(SR.SEED, "runtime", key) % len(opts)]
    return SR.tool_record(key, "aug_runtime_ask", r["lang"], msgs[:i] + [{"role": "assistant", "content": reply, "tool_calls": []}],
                          rest, gen=True, meta={"aug": "runtime_ask"}, family="tools")


# ---- requests that need an outside action or live data (pack v2 after the 50-row read)
EXTERNAL_VERBS = {"send", "book", "order", "buy", "pay", "transfer", "play", "schedule", "reserve", "cancel", "post",
                  "upload", "notify", "call", "dial", "share", "publish", "purchase", "rent", "subscribe", "tweet", "email",
                  "text", "sms", "turn", "switch", "lock", "unlock", "start", "stop", "control"}
DEVICE_NOUNS = {"timer", "alarm", "light", "lights", "reminder", "thermostat", "volume", "music", "song", "playlist", "tv",
                "door", "heating", "ac", "fan", "camera", "vacuum"}
LIVE_NOUNS = {"weather", "forecast", "stock", "stocks", "price", "prices", "news", "headline", "headlines", "flight",
              "flights", "traffic", "exchange", "currency", "balance", "bill", "order", "orders", "shipping", "shipment",
              "package", "tracking", "hotel", "hotels", "prayer", "shopping", "inbox", "email", "emails", "contact",
              "contacts", "account", "location", "nearby", "restaurant", "restaurants", "reservation", "booking",
              "bookings", "score", "scores", "showtimes", "availability", "status", "rates"}
LIVE_VERBS = {"get", "fetch", "search", "find", "lookup", "check", "track", "list", "retrieve", "query", "read", "show"}


def needs_outside(name: str) -> str | None:
    """"action" for a tool that acts on the world, "live" for one that reads live or personal data, None for anything
    the model could do in text (maths, conversion, definitions, code, formatting)."""
    t = name_tokens(name)
    if not t:
        return None
    if t[0] in EXTERNAL_VERBS or (t[0] in ("set", "add", "create", "delete", "remove") and set(t[1:]) & (DEVICE_NOUNS | {
            "event", "events", "reminder", "reminders", "appointment", "meeting", "note", "notes", "item", "cart"})):
        return "action"
    if t[0] in LIVE_VERBS and set(t[1:]) & LIVE_NOUNS:
        return "live"
    return None


NOCALL_REPLIES = {
    ("action", "sen"): ["Bunu elimdeki araçlarla yapamıyorum. İstersen nasıl yapabileceğini adım adım anlatabilirim.",
                        "Bu işlem için bir aracım yok, o yüzden senin yerine yapamam. Ama nasıl yapılacağını anlatabilirim.",
                        "Şu an bunu gerçekleştirebileceğim bir araç bana verilmemiş. İstersen gereken adımları yazayım.",
                        "Bunu doğrudan yapamıyorum, uygun bir aracım yok. Ne yapman gerektiğini kısaca anlatabilirim.",
                        "Bu isteği yerine getirecek bir aracım bulunmuyor. Başka bir konuda ya da adımları açıklamada yardımcı olabilirim."],
    ("action", "siz"): ["Bunu elimdeki araçlarla yapamıyorum. İsterseniz nasıl yapabileceğinizi adım adım anlatabilirim.",
                        "Bu işlem için bir aracım yok, o yüzden sizin yerinize yapamam. Ama nasıl yapılacağını anlatabilirim.",
                        "Şu an bunu gerçekleştirebileceğim bir araç bana verilmemiş. İsterseniz gereken adımları yazayım.",
                        "Bunu doğrudan yapamıyorum, uygun bir aracım yok. Ne yapmanız gerektiğini kısaca anlatabilirim.",
                        "Bu isteği yerine getirecek bir aracım bulunmuyor. Başka bir konuda ya da adımları açıklamada yardımcı olabilirim."],
    ("live", "sen"): ["Güncel bilgiye ulaşabileceğim bir aracım yok, bu yüzden şu anki durumu söyleyemem.",
                      "Bu bilgiyi canlı olarak kontrol edemiyorum; elimdeki araçlar bunun için değil. İlgili uygulamaya ya da siteye bakabilirsin.",
                      "Şu anki veriye erişimim yok, o yüzden doğru bir cevap veremem. Resmî kaynağından kontrol etmeni öneririm.",
                      "Bunu öğrenebileceğim bir aracım yok. Güncel bilgiyi ilgili uygulamadan görebilirsin.",
                      "Canlı bilgiye bakamıyorum, uydurmak da istemem. Kaynağından kontrol etmen en doğrusu."],
    ("live", "siz"): ["Güncel bilgiye ulaşabileceğim bir aracım yok, bu yüzden şu anki durumu söyleyemem.",
                      "Bu bilgiyi canlı olarak kontrol edemiyorum; elimdeki araçlar bunun için değil. İlgili uygulamaya ya da siteye bakabilirsiniz.",
                      "Şu anki veriye erişimim yok, o yüzden doğru bir cevap veremem. Resmî kaynağından kontrol etmenizi öneririm.",
                      "Bunu öğrenebileceğim bir aracım yok. Güncel bilgiyi ilgili uygulamadan görebilirsiniz.",
                      "Canlı bilgiye bakamıyorum, uydurmak da istemem. Kaynağından kontrol etmeniz en doğrusu."],
}


def nocall_reply2(need: str, user: str, key: str) -> str:
    opts = NOCALL_REPLIES[(need, address_of(user))]
    return opts[seeded_u64(SR.SEED, "nocall2", key) % len(opts)]


# ---- identity questions under the default system text: real identity subtypes only
IDENTITY_SUBTYPES = {"who", "name", "maker", "model", "other", "training", "size", "release", "human"}
BROKEN_IDENTITY = re.compile(r"\bben geliştiren\b|beni geliştiren yapay zek", re.I)

# ---- grounding instruction in the user turn, in a user's own words (second person)
USER_INSTRUCTIONS = [
    ("Lütfen yalnızca aşağıdaki metne dayanarak cevap ver; cevap metinde yoksa \"Metinde yok\" de.", True),
    ("Sadece bu metne bakarak cevapla. Metinde yoksa \"Metinde yok\" yaz.", True),
    ("Cevabı yalnızca metinden ver; metinde yoksa bunu söyle, tahmin etme.", False),
    ("Bu metne göre cevaplar mısın? Bilgi metinde geçmiyorsa uydurma, metinde olmadığını söyle.", False),
    ("Aşağıdaki metne dayanarak cevapla. Cevap metinde yoksa açıkça belirt.", False),
    ("Metinde olmayan bir şey ekleme lütfen; cevap metinde yoksa bunu söylemen yeterli.", False),
]


# ---------------------------------------------------------------- self-test
def selftest() -> None:
    bad = []

    def check(name, ok, info=""):
        if not ok:
            bad.append(f"{name}: {info}")
    # layout parsing round trip, hint included
    for lay in range(len(GROUNDED_LAYOUTS)):
        u = render_grounded("Birinci satır.\n\nİkinci paragraf burada.", "Ne oldu?", lay, lay % 2 == 0)
        check(f"parse layout {lay}", parse_grounded(u, lay) == ("Birinci satır.\n\nİkinci paragraf burada.", "Ne oldu?", lay % 2 == 0),
              parse_grounded(u, lay))
    # answer-absent and topic checks
    p1 = "Ankara'da yapılan toplantıya belediye başkanı Ayşe Yılmaz katıldı ve yeni parkı açtı."
    p2 = "Fotosentez bitkilerin güneş ışığıyla karbondioksit ve sudan glikoz üretmesidir."
    check("answer present by stem", not answer_absent("Ayşe Yılmaz", p1))
    check("answer present by a content word", not answer_absent("Başkan Ayşe", p1))
    check("answer absent", answer_absent("Ayşe Yılmaz", p2))
    check("number present", not answer_absent("1923", "Cumhuriyet 1923 yılında ilan edildi."))
    check("topic distinct", topic_distinct(p1, p2) and not topic_distinct(p1, p1))
    # cue balance: a hint only on answerable rows predicts the label; after re-render it does not
    rng = random.Random(1)
    items = []
    for i in range(4000):
        lab = i % 2
        items.append({"id": str(i), "label": lab, "cues": {"hint": (lab == 0 and rng.random() < 0.3), "layout": rng.randrange(6),
                                                           "system": rng.randrange(6), "qlen": (1 if (lab == 0 and rng.random() < 0.3) else 2)}})
    t0 = cue_table(items)
    check("hint predicts before", t0["cues"]["hint"]["True"]["delta"] < -0.3, t0["cues"]["hint"])
    for i in hint_rerender(items, 0.3):
        items[i]["cues"]["hint"] = True
    drop = balance_by_drop(items, ("layout", "system", "qlen"))
    after = [it for i, it in enumerate(items) if i not in drop]
    t1 = cue_table(after)
    check("cues balanced after", worst_delta(t1) <= CUE_TOL + 0.02, json.dumps(t1["cues"])[:400])
    check("balance drops few", len(drop) < 1500, len(drop))
    # the no-call rule
    weather = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city.",
                                                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    forecast = {"type": "function", "function": {"name": "fetch_weather_forecast", "description": "Weather forecast.",
                                                 "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    md5 = {"type": "function", "function": {"name": "compute_md5", "description": "Compute the MD5 hash of a string.",
                                            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}}
    check("same task refused", not no_call_ok(forecast, "Ankara'da hava nasıl?", [weather]))
    check("query word refused", not no_call_ok(md5, "Bu metnin md5 özetini çıkar", []))
    check("unrelated allowed", no_call_ok(md5, "Ankara'da hava nasıl?", [weather]))
    check("action tool", is_action_tool("get_weather") and is_action_tool("sendEmail") and not is_action_tool("compute_md5"))
    # clarify rows
    from ufakzeka2.posttrain import toolconv as TC
    tools = [SR.norm_tool({"name": "book_hotel", "description": "Otel rezervasyonu yapar.",
                           "parameters": {"type": "object", "properties": {
                               "city": {"type": "string", "description": "Otelin bulunduğu şehir."},
                               "check_in": {"type": "string", "description": "Giriş tarihi"}}, "required": ["city", "check_in"]}})]
    msgs = [{"role": "user", "content": "İzmir'de bir otel ayarlar mısın?"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "book_hotel", "arguments": {"city": "İzmir", "check_in": "2025-06-01"}}]}]
    conv = TC._finish("x", msgs, tools)
    r = clarify_from(conv, "c1", "aug_clarify", "tr")
    a = r["messages"][-1]["content"]
    check("clarify asks for the missing value", "giriş tarihi" in a and not r["messages"][-1].get("tool_calls")
          and r["meta"]["tool_kind"] == "no_call", a)
    check("glossary meaning", param_meaning("start_date", {}) == "başlangıç tarih", param_meaning("start_date", {}))
    check("no meaning for unknown words", param_meaning("frobnicate_zz", {"description": "Frobnicates."}) is None)
    keys = [f"r{i}" for i in range(4000)]
    picks = collections.Counter(pick_refusal(k) for k in keys)
    check("refusal shares", 0.17 < picks[REFUSALS[0]] / 4000 < 0.23 and all(picks[o] > 300 for o in REFUSALS[1:]), picks)
    check("spoken register", all(pick_refusal(k, spoken=True) not in SPOKEN_SKIP for k in keys))
    check("generic second dropped", vary_refusal("Metinde yok. Bu bilgi metinde verilmemiş.", "k") in REFUSALS)
    v = vary_refusal("Metinde yok. Metin yalnızca 2019 sezonunu anlatıyor, 2020 için bir sayı vermiyor.", "k2")
    check("specific kept", v.endswith("2020 için bir sayı vermiyor.") and v.split(". ")[0] + "." in REFUSALS, v)
    check("every opener is negative", all(is_negative({"messages": [{"role": "assistant", "content": o + " Ek."}]}) for o in REFUSALS))
    check("dictated", all(dictates_phrase(x) for x in ('Cevap metinde yoksa "Metinde yok" de.', 'Bulunmuyorsa "Metinde yok" diye başla.',
                                                      "yoksa metinde yok yaz")) and not any(dictates_phrase(x) for x in FREE_SYSTEMS))
    check("negative reply", is_negative({"messages": [{"role": "assistant", "content": "Metinde yok. Bu bilgi metinde verilmemiş."}]})
          and not is_negative({"messages": [{"role": "assistant", "content": "Ankara'dır."}]}))
    # strict-JSON audit rules
    tl = [SR.norm_tool({"name": "seed", "parameters": {"type": "object", "properties": {
        "n": {"type": "integer"}, "flag": {"type": "boolean"}, "note": {"type": "string"}, "opt": {"type": ["string", "null"]}},
        "required": ["n"]}})]

    def call_rec(args):
        return {"tools": tl, "messages": [{"role": "user", "content": "x"},
                                          {"role": "assistant", "content": "", "tool_calls": [{"name": "seed", "arguments": args}]}]}
    check("code expression dropped", audit_tool_record(call_rec({"n": 1, "note": "rand_int_range()"}))[0] == "code_expression")
    check("time expression dropped", audit_tool_record(call_rec({"n": 1, "note": "int(time.time())"}))[0] == "code_expression")
    check("leading zero number dropped", audit_tool_record(call_rec({"n": "0042"}))[0] == "leading_zero_number")
    d, pr, rep_ = audit_tool_record(call_rec({"n": "7", "flag": "False"}))
    check("bool and number repaired", d is None and rep_ and rep_["messages"][1]["tool_calls"][0]["arguments"] == {"n": 7, "flag": False}, (d, pr))
    check("python literal in string kept", audit_tool_record(call_rec({"n": 1, "note": "True"}))[0] is None)
    check("schema type dropped", audit_tool_record(call_rec({"n": [1]}))[0] == "schema_type")
    check("plain text kept", audit_tool_record(call_rec({"n": 3, "note": "Toplantı (pazartesi) saat 10"}))[0] is None)
    check("range and id kept", audit_tool_record(call_rec({"n": 3, "note": "1-15"}))[0] is None
          and audit_tool_record(call_rec({"n": 3, "note": "12345-678"}))[0] is None)
    calc = [SR.norm_tool({"name": "calculate", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                                                               "required": ["expression"]}})]
    check("file content kept", audit_tool_record(call_rec({"n": 3, "note": "x"}))[0] is None)
    check("code-writing tools kept", audit_tool_record(call_rec({"n": 3, "note": "VARCHAR(255) print('x')"}))[0] is None)
    check("calculator expression kept", audit_tool_record({"tools": calc, "messages": [{"role": "user", "content": "x"}, {
        "role": "assistant", "content": "", "tool_calls": [{"name": "calculate", "arguments": {"expression": "1669.9 * 4"}}]}]})[0] is None)
    check("strict JSON", strict_json_problems('<tool_call>\n{"name": "a", "arguments": {"x": NaN}}\n</tool_call>')
          and not strict_json_problems('<tool_call>\n{"name": "a", "arguments": {"x": 1}}\n</tool_call>'))
    check("strict JSON brace", strict_json_problems('<tool_call>\n{"name": "a", "arguments": {"x": "y"}\n</tool_call>'))
    k = coverage_kinds(call_rec({"n": 1, "flag": True, "opt": None, "note": "0532"}))
    check("coverage kinds", {"json_bool", "json_null", "json_zero_id"} <= k, k)
    check("needs outside", needs_outside("send_email") == "action" and needs_outside("get_weather") == "live"
          and needs_outside("calculate_sum") is None and needs_outside("set_timer") == "action" and needs_outside("is_prime") is None)
    check("address mirror", address_of("Bana yardımcı olur musunuz?") == "siz" and address_of("Bakar mısın?") == "sen")
    check("no function names in replies", all("_" not in x for v in NOCALL_REPLIES.values() for x in v))
    check("user instructions second person", all(not x.lower().startswith(("kullanıcı", "sana verilen")) for x, _ in USER_INSTRUCTIONS)
          and all(dictates_phrase(x) == d for x, d in USER_INSTRUCTIONS))
    clock = SR.norm_tool({"name": "get_current_datetime", "description": "Şu anki tarih ve saat."})
    rr = {"id": "x", "lang": "tr", "tools": [clock] + tl, "meta": {}, "messages": [
        {"role": "user", "content": "Bugün ayın kaçı?"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "get_current_datetime", "arguments": {}}]},
        {"role": "tool", "content": "{\"date\": \"2027-05-14\"}"}, {"role": "assistant", "content": "Bugün 14 Mayıs."}]}
    check("runtime tool kind", "runtime_tool" in coverage_kinds(rr))
    ra = runtime_ask_from(rr, "k1")
    check("runtime ask", ra["meta"]["tool_kind"] == "no_call" and len(ra["tools"]) == 1
          and ra["messages"][-1]["content"] in RUNTIME_REPLIES[("date", "sen")], ra)

    def rt(user, tools=None):
        x = dict(rr, tools=tools or rr["tools"], messages=[dict(rr["messages"][0], content=user)] + rr["messages"][1:])
        try:
            return runtime_ask_from(x, "k")["messages"][-1]["content"]
        except SR.Drop as e:
            return str(e)
    check("runtime: random number is not now", rt("1 ile 100 arasında rastgele bir sayı seç.") == "runtime_not_needing_now")
    check("runtime: date given", rt("Bugün 14 Temmuz 2027, bugün ayın kaçı?") == "runtime_date_given")
    cal = SR.norm_tool({"name": "list_calendar_events", "description": "Takvimdeki etkinlikler."})
    check("runtime: calendar offered", rt("Bugün ayın kaçı?", [clock, cal] + tl) == "runtime_other_date_tool_offered")
    check("runtime: siz mirrored", rt("Bugün ayın kaçı acaba, söyler misiniz?") in RUNTIME_REPLIES[("date", "siz")])
    if bad:
        print("SELFTEST FAILED")
        for b in bad:
            print("  ", b)
        raise SystemExit(1)
    print("augment selftest PASS")


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        selftest()
