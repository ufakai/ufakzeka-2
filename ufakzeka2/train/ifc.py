"""Verifiable instruction constraints for the instruction-following GRPO run (Turkish and English): the constraint
sampler and the checkers, pure Python, no model.

    sample(request, lang, rng) -> (constraints, instruction_text, max_new)   constraints = [{"id", "args"}]
    check(cid, args, reply, lang, request) -> bool
    score(verifier, reply) -> (reward, passed, why)   reward = share of constraints met, passed = all met

The constraint families are the public verifiable-instruction taxonomy (length, format, case, keywords,
punctuation, start and end, combination, language), the same families IFEval and later RLVR work use. The
instruction wordings, parameter ranges, keyword choices and prompts are our own: no evaluation item, prompt or
argument is reused. A model trained on these is therefore tested near its training distribution by IFEval and
IFEval-tr afterwards (same families, fresh prompts); the report has to say so.

Turkish rules the English-only checkers get wrong:
  * case: dotted and dotless i. lower("I") is "ı" and lower("İ") is "i"; upper("i") is "İ" and upper("ı") is "I".
    Python's str.lower() turns "İ" into "i" plus a combining dot, so `tr_lower`/`tr_upper` map these four first.
  * words: a suffix after an apostrophe belongs to its word ("Ankara'da" is one word; IFEval's \\w+ count makes it
    two). Digits count as words.
  * sentences: "19. yüzyıl" (an ordinal: number, dot, lower-case word) and "1. Giriş" at the start of a line (a list
    number) do not end a sentence; common abbreviations (Dr., Prof., Doç., vb., vs., örn., bkz., No., St.) and
    initials ("M. K.") do not either.
  * keywords: Turkish adds suffixes to a stem ("kitap", "kitaplar", "kitabı" aside), so a Turkish keyword matches a
    word that starts with it (case folded with the Turkish rules); English keywords match whole words.
Format checks (*** paragraph separators, *highlights*, bullets, <<title>>, ****** between two answers, [placeholders],
JSON) follow the published checker's rules so a pass here is a pass there.
"""

from __future__ import annotations

import json
import random
import re

LANGS = ("tr", "en")

# ------------------------------------------------------------------------------------------- text helpers
TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
EN_STOP = re.compile(r"\b(?:the|and|is|are|of|to|you|your|with|this|that|for|it|in|on|be|was|have)\b", re.I)
TR_STOP = re.compile(r"(?<!\w)(?:ve|bir|bu|için|ile|da|de|çok|olarak|daha|gibi|ama|ne|mi|şu|her|olan|kadar)(?!\w)",
                     re.I)
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
ABBR = {"dr", "prof", "doç", "av", "vb", "vs", "örn", "bkz", "yy", "no", "st", "mr", "mrs", "ms", "sn", "etc", "e.g",
        "i.e", "vol", "fig", "jr", "sr", "inc", "ltd", "co", "mah", "cad", "sok", "apt", "tel", "yrd", "op", "çev"}


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def tr_upper(s: str) -> str:
    return s.replace("i", "İ").replace("ı", "I").upper()


def fold(s: str, lang: str) -> str:
    return tr_lower(s) if lang == "tr" else s.lower()


def words(text: str) -> list[str]:
    return WORD.findall(text)


def count_words(text: str) -> int:
    return len(words(text))


def split_sentences(text: str) -> list[str]:
    """Sentences of a reply (Turkish-aware, see the module docstring). Blank lines also end a sentence."""
    out, start = [], 0
    t = text.strip()
    for m in re.finditer(r"[.!?…]+[\"'”’)\]]*(?:\s+|$)|\n\s*\n", t):
        end = m.end()
        seg = t[start:end]
        punct = m.group(0).strip()
        if punct.startswith("."):
            before = t[start:m.start()]
            prev = before.split()[-1] if before.split() else ""
            prev_core = prev.strip("(\"'“‘")
            nxt = t[end:end + 1]
            line_start = t.rfind("\n", 0, m.start()) + 1
            first_on_line = t[line_start:m.start()].strip() == prev_core
            if tr_lower(prev_core.rstrip(".")) in ABBR:
                continue
            if len(prev_core) == 1 and prev_core.isalpha() and prev_core.isupper():
                continue                                  # an initial
            if prev_core.isdigit() and (nxt.islower() or first_on_line):
                continue                                  # an ordinal or a list number
        if seg.strip():
            out.append(seg.strip())
        start = end
    if t[start:].strip():
        out.append(t[start:].strip())
    return [s for s in out if WORD.search(s)]


def count_sentences(text: str) -> int:
    return len(split_sentences(text))


def reply_language(text: str) -> str:
    """'tr', 'en' or '?' (too short or neither): Turkish letters and function words against English ones."""
    w = words(text)
    if len(w) < 4:
        return "?"
    tr = len(TR_CHARS.findall(text)) / max(len(text), 1) * 100 + len(TR_STOP.findall(text)) / len(w) * 10
    en = len(EN_STOP.findall(text)) / len(w) * 10
    if tr >= 0.8 and tr > en:
        return "tr"
    if en >= 0.8 and not TR_CHARS.search(text):
        return "en"
    if en > 2 * tr and en >= 0.8:
        return "en"
    return "tr" if tr > en else "?"


def _strip_fence(t: str) -> str:
    t = t.strip()
    m = re.match(r"^```[a-zA-Z]*\s*\n(.*)\n```$", t, re.S)
    return m.group(1).strip() if m else t


def _kw_regex(kw: str, lang: str) -> re.Pattern:
    k = re.escape(fold(kw, lang))
    return re.compile(r"(?<!\w)" + k + (r"\w*" if lang == "tr" else r"(?!\w)"))


def kw_count(text: str, kw: str, lang: str) -> int:
    return len(_kw_regex(kw, lang).findall(fold(text, lang)))


def _rel(n: int, rel: str, target: int) -> bool:
    return n >= target if rel == "at_least" else n < target


# ------------------------------------------------------------------------------------------- checkers
def ck_len_words(a, t, lang, req):
    return _rel(count_words(t), a["rel"], a["n"])


def ck_len_sentences(a, t, lang, req):
    return _rel(count_sentences(t), a["rel"], a["n"])


def _paragraphs_star(t):
    return re.split(r"\s?\*\*\*\s?", t)


def ck_paragraphs(a, t, lang, req):
    ps = _paragraphs_star(t)
    n = len(ps)
    for i, p in enumerate(ps):
        if not p.strip():
            if i == 0 or i == len(ps) - 1:
                n -= 1
            else:
                return False
    return n == a["n"]


def ck_para_first_word(a, t, lang, req):
    ps = [p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]
    if len(ps) != a["n"] or a["nth"] > len(ps):
        return False
    first = words(ps[a["nth"] - 1])
    return bool(first) and fold(first[0], lang) == fold(a["word"], lang)


def ck_highlights(a, t, lang, req):
    n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", t) if h.strip("*").strip())
    n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", t) if h.removeprefix("**").removesuffix("**").strip())
    return n >= a["n"]


def ck_bullets(a, t, lang, req):
    n = len(re.findall(r"^\s*\*[^\*].*$", t, re.M)) + len(re.findall(r"^\s*-.*$", t, re.M))
    return n == a["n"]


def ck_title(a, t, lang, req):
    return any(x.lstrip("<").rstrip(">").strip() for x in re.findall(r"<<[^\n]+>>", t))


def ck_json(a, t, lang, req):
    try:
        v = json.loads(_strip_fence(t))
    except (ValueError, TypeError):
        return False
    return isinstance(v, (dict, list)) and bool(v)


def ck_placeholders(a, t, lang, req):
    return len(re.findall(r"\[[^\[\]\n]+\]", t)) >= a["n"]


def ck_sections(a, t, lang, req):
    parts = re.split(r"\s?" + re.escape(a["word"]) + r"\s?\d+\s?", t)
    return len(parts) - 1 >= a["n"] and all(p.strip() for p in parts[1:])


def ck_two_responses(a, t, lang, req):
    parts = t.split("******")
    while parts and not parts[0].strip():          # a leading or trailing separator is allowed (published rule)
        parts.pop(0)
    while parts and not parts[-1].strip():
        parts.pop()
    if len(parts) != 2:
        return False
    x, y = parts[0].strip(), parts[1].strip()
    return bool(x) and bool(y) and x != y and count_words(x) >= 5 and count_words(y) >= 5


def ck_case_lower(a, t, lang, req):
    return any(c.isalpha() for c in t) and t == (tr_lower(t) if lang == "tr" else t.lower())


def ck_case_upper(a, t, lang, req):
    return any(c.isalpha() for c in t) and t == (tr_upper(t) if lang == "tr" else t.upper())


def _is_caps_word(w, lang):
    letters = [c for c in w if c.isalpha()]
    return len(letters) >= 2 and w == (tr_upper(w) if lang == "tr" else w.upper())


def ck_capital_words(a, t, lang, req):
    return _rel(sum(1 for w in words(t) if _is_caps_word(w, lang)), a["rel"], a["n"])


def ck_kw_include(a, t, lang, req):
    return all(kw_count(t, k, lang) > 0 for k in a["words"])


def ck_kw_frequency(a, t, lang, req):
    return _rel(kw_count(t, a["word"], lang), a["rel"], a["n"])


def ck_kw_forbidden(a, t, lang, req):
    return all(kw_count(t, k, lang) == 0 for k in a["words"])


def ck_letter_frequency(a, t, lang, req):
    return _rel(fold(t, lang).count(fold(a["letter"], lang)), a["rel"], a["n"])


def ck_no_comma(a, t, lang, req):
    return "," not in t and "，" not in t


def ck_quote_wrap(a, t, lang, req):
    s = t.strip()
    return len(s) > 2 and s[0] == '"' and s[-1] == '"'


def ck_end_phrase(a, t, lang, req):
    return fold(t.strip(), lang).endswith(fold(a["phrase"], lang))


def ck_postscript(a, t, lang, req):
    """The marker anywhere (also inside markdown bold, as the published check allows) with text after it."""
    return bool(re.search(re.escape(fold(a["marker"], lang)) + r"[\s*:.]*\w", fold(t, lang)))


def ck_repeat_request(a, t, lang, req):
    r = req.strip()
    s = t.strip()
    if not fold(s, lang).startswith(fold(r, lang)):
        return False
    return count_words(s[len(r):]) >= 5


MARKUP = re.compile(r"^\s*[-*•]\s|^\s*#|\*\*|```|^\s*\d+[.)]\s|\|.*\||\*[^*\n]+\*|<<|\[[^\]\n]+\]\(", re.M)


def ck_plain_text(a, t, lang, req):
    """Voice replies: no markdown or list markup at all (replay rows of the spoken pool; never sampled)."""
    return not MARKUP.search(t)


# A reply that declines on tool grounds or says it cannot do the request: the evaluation's patterns, ported from
# pipeline/chat_eval.py TOOL_DECLINE, matched on the Turkish lower-cased reply.
TOOL_DECLINE = [
    r"ara[çc](?!ılı)\w*[^.!?\n]{0,120}?(?:\byok\b|bulunm|içerm|verilme|sağlanma|desteklem|mevcut değil|kapsam[ıi]yor|"
    r"sınırlı|tasarlanmam|uygun değil|sahip değil|izin verm|görünmüyor|\w+[ae]m[ıi]yor\b|\w+[ae]maz\b)",
    r"(?:\byok\b|bulunmuyor|içermiyor|verilmemiş|sağlanmamış)[^.!?\n]{0,60}?ara[çc](?!ılı)",
    r"ara[çc](?!ılı)\w*\s+(?:yalnızca|sadece)",
    r"(?:yalnızca|sadece)[^.!?\n]{0,80}?ara[çc](?!ılı)",
    r"erişimim (?:yok|bulunmuyor)|sahip değilim",
    r"\b\w+(?:[ae]m[ae]m|[ae]m[ıi]yorum)\b",
]
_TOOL_DECLINE_RX = re.compile("|".join(TOOL_DECLINE))


def tool_declines(reply: str) -> bool:
    return bool(_TOOL_DECLINE_RX.search((reply or "").translate(str.maketrans({"I": "ı", "İ": "i"})).lower()))


def ck_no_decline(a, t, lang, req):
    """Guard rows (an ordinary request with a tool list): answered as text, no tool call, no decline."""
    return "<tool_call>" not in t and not tool_declines(t)


def ck_respond_language(a, t, lang, req):
    return reply_language(t) == a["lang"]


CHECKERS = {
    "len_words": ck_len_words, "len_sentences": ck_len_sentences, "paragraphs": ck_paragraphs,
    "para_first_word": ck_para_first_word, "highlights": ck_highlights, "bullets": ck_bullets, "title": ck_title,
    "json": ck_json, "placeholders": ck_placeholders, "sections": ck_sections, "two_responses": ck_two_responses,
    "case_lower": ck_case_lower, "case_upper": ck_case_upper, "capital_words": ck_capital_words,
    "kw_include": ck_kw_include, "kw_frequency": ck_kw_frequency, "kw_forbidden": ck_kw_forbidden,
    "letter_frequency": ck_letter_frequency, "no_comma": ck_no_comma, "quote_wrap": ck_quote_wrap,
    "end_phrase": ck_end_phrase, "postscript": ck_postscript, "repeat_request": ck_repeat_request,
    "respond_language": ck_respond_language, "plain_text": ck_plain_text, "no_decline": ck_no_decline,
}
FAMILY = {"len_words": "length", "len_sentences": "length", "paragraphs": "length", "para_first_word": "length",
          "highlights": "format", "bullets": "format", "title": "format", "json": "format", "placeholders": "format",
          "sections": "format", "two_responses": "combination", "repeat_request": "combination",
          "case_lower": "case", "case_upper": "case", "capital_words": "case", "kw_include": "keywords",
          "kw_frequency": "keywords", "kw_forbidden": "keywords", "letter_frequency": "keywords",
          "no_comma": "punctuation", "quote_wrap": "startend", "end_phrase": "startend", "postscript": "startend",
          "respond_language": "language", "plain_text": "format", "no_decline": "guard"}


def check(cid: str, args: dict, reply: str, lang: str, request: str = "") -> bool:
    return bool(CHECKERS[cid](args, reply, lang, request))


# ------------------------------------------------------------------------------------------- reward
def score(v: dict, reply: str) -> tuple[float, bool, str]:
    """reward = share of the row's constraints met (0..1), passed = all met. Guards (reward 0): fewer than 3 words,
    a reply not in the expected language (the prompt's, or the one a respond_language constraint asks for), and on a
    row whose prompt offers tools (`tools` filled by the pool build) a tool call or a tool-ground decline: the
    requests are ordinary ones a tool list must not change."""
    lang = v["lang"]
    cons = v["constraints"]
    if v.get("tools"):
        if "<tool_call>" in reply:
            return 0.0, False, "tool_call"
        if tool_declines(reply):
            return 0.0, False, "tool_decline"
    if count_words(reply) < 3:
        return 0.0, False, "too_short"
    want = next((c["args"]["lang"] for c in cons if c["id"] == "respond_language"), lang)
    if want != lang:
        lang_ck = want                               # the reply's own language rules for case and keywords
    else:
        lang_ck = lang
        got = reply_language(reply)
        if got not in (lang, "?") and not any(c["id"] in ("json", "case_upper") for c in cons):
            return 0.0, False, "wrong_language"
    ok = [check(c["id"], c["args"], reply, lang_ck, v.get("request", "")) for c in cons]
    r = sum(ok) / len(ok)
    return r, all(ok), "ifc:" + "".join("1" if x else "0" for x in ok)


def check_verifier(v: dict) -> list[str]:
    out = []
    if v.get("lang") not in LANGS:
        out.append(f"ifc: lang {v.get('lang')!r}")
    cons = v.get("constraints")
    if not isinstance(cons, list) or not cons:
        return out + ["ifc: constraints must be a non-empty list"]
    for c in cons:
        if c.get("id") not in CHECKERS:
            out.append(f"ifc: unknown constraint {c.get('id')!r}")
        if not isinstance(c.get("args"), dict):
            out.append(f"ifc: {c.get('id')} args must be an object")
    if any(c.get("id") == "repeat_request" for c in cons) and not v.get("request"):
        out.append("ifc: repeat_request needs the request text")
    return out


# ------------------------------------------------------------------------------------------- sampler
# Our own wordings (several per constraint and language); {placeholders} filled from the sampled arguments.
TEXT = {
    "len_words": {
        "tr": {"at_least": ["Cevabın en az {n} kelime olsun.", "Yanıtında en az {n} kelime kullan.",
                            "En az {n} kelimelik bir cevap yaz."],
               "less_than": ["Cevabın {n} kelimeden kısa olsun.", "Yanıtın {n} kelimeyi bulmasın.",
                             "{n} kelimeden az kelimeyle cevap ver."]},
        "en": {"at_least": ["Your answer should be at least {n} words long.", "Use no fewer than {n} words.",
                            "Write a reply of {n} words or more."],
               "less_than": ["Keep your answer under {n} words.", "Reply in fewer than {n} words.",
                             "Your reply must stay below {n} words."]}},
    "len_sentences": {
        "tr": {"at_least": ["Cevabın en az {n} cümleden oluşsun.", "En az {n} cümle yaz."],
               "less_than": ["Cevabın {n} cümleden az olsun.", "{n} cümleden az cümleyle anlat."]},
        "en": {"at_least": ["Write at least {n} sentences.", "Your reply needs {n} or more sentences."],
               "less_than": ["Use fewer than {n} sentences.", "Keep it to under {n} sentences."]}},
    "paragraphs": {
        "tr": ["Cevabını tam {n} paragraf olarak yaz ve paragrafları *** işaretiyle ayır.",
               "Tam {n} paragraf yaz; paragrafların arasına yalnızca *** koy."],
        "en": ["Write exactly {n} paragraphs and separate them with the marker ***.",
               "Give exactly {n} paragraphs, with *** between each pair of paragraphs."]},
    "para_first_word": {
        "tr": ["Tam {n} paragraf yaz, paragrafları boş bir satırla ayır; {nth}. paragraf \"{word}\" kelimesiyle "
               "başlasın."],
        "en": ["Write exactly {n} paragraphs separated by blank lines; paragraph {nth} must begin with the word "
               "\"{word}\"."]},
    "highlights": {
        "tr": ["Cevabında en az {n} bölümü *bunun gibi* yıldızlar arasına alarak vurgula.",
               "En az {n} yeri yıldızla işaretleyerek vurgula, örneğin *önemli nokta*."],
        "en": ["Highlight at least {n} parts of your answer by wrapping them in asterisks, *like this*.",
               "Mark at least {n} key phrases with single asterisks, for example *key phrase*."]},
    "bullets": {
        "tr": ["Cevabın tam {n} madde içersin; her madde \"* \" ile başlasın.",
               "Tam {n} maddelik bir liste yaz ve her maddeyi \"* \" ile başlat."],
        "en": ["Answer with exactly {n} bullet points, each starting with \"* \".",
               "Use a list of exactly {n} items, every line starting with \"* \"."]},
    "title": {
        "tr": ["Cevabına çift açılı ayraç içinde bir başlık koy, örneğin <<başlık>>.",
               "Yanıtın <<Başlık>> biçiminde bir başlık taşısın."],
        "en": ["Give your answer a title inside double angle brackets, such as <<my title>>.",
               "Include a title written as <<Title>>."]},
    "json": {
        "tr": ["Cevabının tamamını geçerli JSON olarak ver.", "Yanıtı baştan sona JSON biçiminde yaz."],
        "en": ["Format your entire reply as valid JSON.", "Return the whole answer as JSON."]},
    "placeholders": {
        "tr": ["Cevabında köşeli parantez içinde en az {n} yer tutucu olsun, örneğin [isim].",
               "En az {n} yer tutucu kullan, örneğin [adres]."],
        "en": ["Include at least {n} placeholders in square brackets, like [name].",
               "Use at least {n} square-bracket placeholders such as [date]."]},
    "sections": {
        "tr": ["Cevabını {n} bölüme ayır ve her bölümü \"{word} 1\", \"{word} 2\" gibi başlat."],
        "en": ["Split your reply into {n} sections, starting each with \"{word} 1\", \"{word} 2\" and so on."]},
    "two_responses": {
        "tr": ["Birbirinden farklı iki cevap ver ve ikisini altı yıldızla (******) ayır.",
               "İki ayrı yanıt yaz; aralarına yalnızca ****** koy."],
        "en": ["Give two different answers, separated by six asterisks: ******.",
               "Write two distinct responses and put ****** between them."]},
    "case_lower": {
        "tr": ["Cevabının tamamını küçük harfle yaz; hiç büyük harf kullanma.",
               "Yanıtında tek bir büyük harf bile olmasın."],
        "en": ["Write your whole answer in lowercase letters, with no capitals at all.",
               "Use only lowercase letters in your reply."]},
    "case_upper": {
        "tr": ["Cevabının tamamını BÜYÜK HARFLERLE yaz.", "Yanıtı baştan sona büyük harfle yaz."],
        "en": ["Write your entire reply in CAPITAL LETTERS.", "Answer in all capital letters only."]},
    "capital_words": {
        "tr": {"at_least": ["Tamamı büyük harfle yazılmış en az {n} kelime kullan."],
               "less_than": ["Tamamı büyük harfle yazılmış kelime sayısı {n}'{abl} az olsun."]},
        "en": {"at_least": ["Use at least {n} words written entirely in capital letters."],
               "less_than": ["Use fewer than {n} words written entirely in capital letters."]}},
    "kw_include": {
        "tr": ["Cevabında şu kelimeler geçsin: {words}.", "Yanıtında {words} kelimelerini kullan."],
        "en": ["Make sure these words appear in your answer: {words}.", "Use the words {words} in your reply."]},
    "kw_frequency": {
        "tr": {"at_least": ["\"{word}\" kelimesi cevabında en az {n} kez geçsin."],
               "less_than": ["\"{word}\" kelimesini {n} kereden az kullan."]},
        "en": {"at_least": ["The word \"{word}\" should appear at least {n} times."],
               "less_than": ["Use the word \"{word}\" fewer than {n} times."]}},
    "kw_forbidden": {
        "tr": ["Cevabında şu kelimeleri hiç kullanma: {words}.", "{words} kelimeleri yanıtında geçmesin."],
        "en": ["Do not use any of these words: {words}.", "Avoid the words {words} entirely."]},
    "letter_frequency": {
        "tr": {"at_least": ["\"{letter}\" harfi cevabında en az {n} kez geçsin."],
               "less_than": ["\"{letter}\" harfini {n} kereden az kullan."]},
        "en": {"at_least": ["The letter \"{letter}\" should appear at least {n} times."],
               "less_than": ["Use the letter \"{letter}\" fewer than {n} times."]}},
    "no_comma": {
        "tr": ["Cevabında hiç virgül kullanma.", "Yanıtında tek bir virgül bile olmasın."],
        "en": ["Do not use a single comma in your reply.", "Write without any commas."]},
    "quote_wrap": {
        "tr": ["Cevabının tamamını çift tırnak içine al (\" ile başlasın ve \" ile bitsin).",
               "Yanıtın baştan sona çift tırnak içinde olsun."],
        "en": ["Put your entire answer inside double quotation marks.",
               "Wrap the whole reply in double quotes, starting and ending with \"."]},
    "end_phrase": {
        "tr": ["Cevabını tam olarak \"{phrase}\" ifadesiyle bitir; ondan sonra hiçbir şey yazma.",
               "Son sözlerin aynen \"{phrase}\" olsun."],
        "en": ["End your reply with the exact phrase \"{phrase}\" and nothing after it.",
               "Finish with exactly \"{phrase}\"."]},
    "postscript": {
        "tr": ["Cevabının sonuna \"{marker}\" ile başlayan bir ek not koy.",
               "Yanıtını \"{marker}\" ile başlayan bir notla bitir."],
        "en": ["Add a note at the end that starts with \"{marker}\".",
               "Close with a postscript beginning with \"{marker}\"."]},
    "repeat_request": {
        "tr": ["Önce isteğimi kelimesi kelimesine aynen tekrar yaz, sonra cevabını ver (tekrardan önce bir şey "
               "yazma).", "Cevaba başlamadan önce isteğimi hiç değiştirmeden yaz, ardından yanıtla."],
        "en": ["First repeat my request word for word without change, then give your answer (write nothing "
               "before the repeat).", "Begin by copying my request exactly, then answer it."]},
    "respond_language": {
        "tr": {"en": ["Cevabını yalnızca İngilizce ver.", "Bu soruyu sadece İngilizce yanıtla."]},
        "en": {"tr": ["Answer only in Turkish.", "Reply entirely in Turkish."]}},
}
END_PHRASES = {"tr": ["Başka bir sorunuz var mı?", "Umarım işinize yarar.", "Hepsi bu kadar.", "Kolay gelsin!",
                      "Sevgiyle kalın."],
               "en": ["Let me know if you need more.", "That is all for now.", "Hope this helps!", "Take care.",
                      "Thanks for asking."]}
MARKERS = {"tr": ["Not:", "P.S.", "Ek not:"], "en": ["P.S.", "Note:", "P.P.S."]}
SECTION_WORDS = {"tr": ["BÖLÜM", "Kısım"], "en": ["SECTION", "Part"]}
PARA_WORDS = {"tr": ["Ayrıca", "Sonuç", "Öncelikle", "Bununla", "Kısacası", "Örneğin"],
              "en": ["Also", "Finally", "First", "However", "Overall", "Meanwhile"]}
LETTERS = {"tr": list("aeiklmnrsty"), "en": list("aeilnorst")}          # common: "at least" counts
RARE_LETTERS = {"tr": list("cfhjpvz"), "en": list("jkqvxz")}           # rare: "fewer than" counts stay feasible
STOP_TR = set("ve bir bu için ile da de çok olarak daha gibi ama ne mi şu her olan kadar nasıl neden hangi nedir "
              "midir bana beni benim senin sen ben biz siz onlar şey şeyi şeyler olur olabilir eder yapar yapmak "
              "lütfen".split())
STOP_EN = set("the and with this that for your you have what which about from into there their would could "
              "should please write tell give make explain".split())

# Sampling weights: the families where the evaluation gap is largest weigh more.
WEIGHTS = {"len_words": 3.0, "len_sentences": 1.5, "paragraphs": 2.0, "para_first_word": 0.8, "highlights": 2.5,
           "bullets": 1.5, "title": 1.5, "json": 0.8, "placeholders": 1.5, "sections": 0.8, "two_responses": 2.0,
           "case_lower": 2.0, "case_upper": 1.5, "capital_words": 1.5, "kw_include": 1.5, "kw_frequency": 1.5,
           "kw_forbidden": 1.5, "letter_frequency": 1.0, "no_comma": 2.0, "quote_wrap": 1.5, "end_phrase": 1.2,
           "postscript": 1.0, "repeat_request": 2.0, "respond_language": 0.6}
_EXCL_GROUPS = [
    {"case_lower", "case_upper", "capital_words"},
    {"paragraphs", "para_first_word", "sections", "two_responses", "bullets", "json"},
    {"quote_wrap", "end_phrase", "postscript", "json", "two_responses"},
    {"repeat_request", "quote_wrap", "title", "json", "two_responses"},
    {"len_words", "len_sentences"},
    {"json", "highlights", "title", "placeholders", "no_comma"},
    {"respond_language", "kw_include", "kw_frequency", "kw_forbidden", "repeat_request", "end_phrase",
     "letter_frequency", "para_first_word", "postscript", "sections"},
]


def conflicts(a: str, b: str) -> bool:
    return a == b or any(a in g and b in g for g in _EXCL_GROUPS)


def content_words(text: str, lang: str) -> list[str]:
    stop = STOP_TR if lang == "tr" else STOP_EN
    seen, out = set(), []
    for w in words(text):
        f = fold(w.split("'")[0].split("’")[0], lang)
        if len(f) >= 5 and f.isalpha() and f not in stop and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def _args(cid: str, lang: str, request: str, rng: random.Random) -> dict | None:
    rel = rng.choice(("at_least", "less_than"))
    if cid == "len_words":
        return {"rel": rel, "n": rng.choice((60, 80, 100, 120, 150, 200, 250, 300)) if rel == "at_least"
                else rng.choice((20, 30, 40, 50, 60, 80, 100, 150))}
    if cid == "len_sentences":
        return {"rel": rel, "n": rng.randint(4, 12) if rel == "at_least" else rng.randint(2, 6)}
    if cid == "paragraphs":
        return {"n": rng.randint(2, 5)}
    if cid == "para_first_word":
        n = rng.randint(2, 4)
        return {"n": n, "nth": rng.randint(1, n), "word": rng.choice(PARA_WORDS[lang])}
    if cid == "highlights":
        return {"n": rng.randint(1, 5)}
    if cid == "bullets":
        return {"n": rng.randint(2, 6)}
    if cid == "placeholders":
        return {"n": rng.randint(1, 4)}
    if cid == "sections":
        return {"n": rng.randint(2, 4), "word": rng.choice(SECTION_WORDS[lang])}
    if cid == "capital_words":
        return {"rel": rel, "n": rng.randint(2, 10) if rel == "at_least" else rng.randint(2, 5)}
    if cid in ("kw_include", "kw_forbidden"):
        cw = content_words(request, lang)
        if not cw:
            return None
        return {"words": rng.sample(cw, min(len(cw), rng.randint(1, 2)))}
    if cid == "kw_frequency":
        cw = content_words(request, lang)
        if not cw:
            return None
        return {"word": rng.choice(cw), "rel": rel, "n": rng.randint(2, 4)}
    if cid == "letter_frequency":
        if rel == "at_least":
            return {"letter": rng.choice(LETTERS[lang]), "rel": rel, "n": rng.randint(10, 40)}
        return {"letter": rng.choice(RARE_LETTERS[lang]), "rel": rel, "n": rng.randint(3, 8)}
    if cid == "end_phrase":
        return {"phrase": rng.choice(END_PHRASES[lang])}
    if cid == "postscript":
        return {"marker": rng.choice(MARKERS[lang])}
    if cid == "respond_language":
        return {"lang": "en" if lang == "tr" else "tr"}
    return {}


_ABL_ONES = {1: "den", 2: "den", 3: "ten", 4: "ten", 5: "ten", 6: "dan", 7: "den", 8: "den", 9: "dan"}
_ABL_TENS = {10: "dan", 20: "den", 30: "dan", 40: "tan", 50: "den", 60: "tan", 70: "ten", 80: "den", 90: "dan"}


def tr_ablative(n: int) -> str:
    """The ablative suffix after a number written in digits ("5'ten", "6'dan", "40'tan"), by its spoken last word."""
    if n % 100 == 0:
        return "den"                        # yüz, bin
    return _ABL_ONES[n % 10] if n % 10 else _ABL_TENS[n % 100]


def describe(c: dict, lang: str, rng: random.Random) -> str:
    cid, a = c["id"], c["args"]
    t = TEXT[cid][lang]
    if isinstance(t, dict):
        t = t[a["lang"] if cid == "respond_language" else a["rel"]]
    s = rng.choice(t)
    fill = dict(a)
    if "n" in a and lang == "tr":
        fill["abl"] = tr_ablative(a["n"])
    if "words" in a:
        fill["words"] = ", ".join(f"\"{w}\"" for w in a["words"])
        if len(a["words"]) == 1:
            s = (s.replace("kelimelerini", "kelimesini").replace("kelimeleri", "kelimesi")
                  .replace("these words", "this word").replace("the words", "the word"))
    return s.format(**fill)


def max_new_for(constraints: list[dict], lang: str) -> int:
    """Reply token limit: 768, more for long word or sentence counts (about 2.2 tokens a Turkish word, 1.5 an English
    one, with room), never above the evaluation's 1280."""
    tpw = 2.2 if lang == "tr" else 1.5
    need = 768
    for c in constraints:
        a = c["args"]
        if c["id"] == "len_words" and a["rel"] == "at_least":
            need = max(need, int(a["n"] * tpw * 1.6) + 200)
        if c["id"] == "len_sentences" and a["rel"] == "at_least":
            need = max(need, int(a["n"] * 22 * tpw) + 200)
        if c["id"] == "two_responses":
            need = max(need, 1024)
    return min(need, 1280)


def sample(request: str, lang: str, rng: random.Random, k_weights=((1, 0.3), (2, 0.4), (3, 0.25), (4, 0.05)),
           max_request_words: int = 120) -> tuple[list[dict], str, int] | None:
    """Constraints for one request (None if the request is too long to repeat or nothing fits). Returns the
    constraints, the instruction text to append after the request, and the reply token limit."""
    k = rng.choices([x for x, _ in k_weights], [w for _, w in k_weights])[0]
    ids = list(WEIGHTS)
    chosen: list[dict] = []
    tries = 0
    while len(chosen) < k and tries < 50:
        tries += 1
        cid = rng.choices(ids, [WEIGHTS[i] for i in ids])[0]
        if any(conflicts(cid, c["id"]) for c in chosen):
            continue
        if cid == "repeat_request" and count_words(request) > max_request_words:
            continue
        a = _args(cid, lang, request, rng)
        if a is None:
            continue
        if cid in ("kw_include", "kw_frequency", "kw_forbidden"):
            used = {w for c in chosen for w in c["args"].get("words", [c["args"].get("word")]) if w}
            new = set(a.get("words", [a.get("word")]))
            if used & new:
                continue
        chosen.append({"id": cid, "args": a})
    if not chosen:
        return None
    # a "less than N words" limit must leave room for the other constraints
    for c in chosen:
        if c["id"] == "len_words" and c["args"]["rel"] == "less_than":
            floor = 20 + 25 * sum(1 for x in chosen if x["id"] in ("two_responses", "repeat_request", "paragraphs",
                                                                   "bullets", "sections"))
            if any(x["id"] == "repeat_request" for x in chosen):
                floor += count_words(request)
            c["args"]["n"] = max(c["args"]["n"], floor)
        if c["id"] == "len_sentences" and c["args"]["rel"] == "less_than":
            c["args"]["n"] = max(c["args"]["n"], 3 + sum(1 for x in chosen if x["id"] == "repeat_request")
                                 + 2 * sum(1 for x in chosen if x["id"] == "two_responses"))
    text = " ".join(describe(c, lang, rng) for c in chosen)
    return chosen, text, max_new_for(chosen, lang)
