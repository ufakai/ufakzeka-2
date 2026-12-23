"""SFT sources of ufakzeka-2 step 6: one converter per source into
the common record, the per-record filters, the source table with licences and pinned revisions, and the evaluation
sets the 13-gram pass removes.

Common record (what `ufakzeka2/chat/template.py` renders):

    {"id": str, "family": str, "source": str, "lang": "tr" | "en",
     "messages": [{"role": "system" | "user" | "assistant" | "tool", "content": str, "tool_calls": [...]}, ...],
     "tools": [canonical tool, ...] or None,
     "meta": {...}}

`meta` keys read by the builder: `mask_assistant` (0-based ordinals of assistant messages that take no loss; from a
generated row's `meta.mask_turns`, which counts message indices), `group` (rows that must never be merged by the
near-duplicate pass, such as the twin rows built on one passage), `tool_kind` ("call" or "no_call"), `gen` (True for
the sets ufak AI generated).

Text handling. No step strips leading whitespace inside a message: `_trim` removes leading blank lines and trailing
whitespace only, so the first line of a code reply keeps its indentation and every later line is untouched. The
template inserts message text as it is.

The names of other models and their makers are matched by salted hashes (`NAME_HASHES`), so no name is written here.
Licences are the tags read on the hub on 2026-12-12; `build_pack.py` reads them again at the pinned revision before
any download and refuses a source whose tag changed.

    python sources.py --selftest
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
import warnings
from dataclasses import dataclass, field
from typing import Callable, Iterable

import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_os.path.abspath(_os.path.join(_HERE, "..", "..")), _HERE):     # the repo root, or the session dir
    if _os.path.isdir(_os.path.join(_p, "ufakzeka2")) and _p not in sys.path:
        sys.path.insert(0, _p)

from ufakzeka2.chat import schema as S  # noqa: E402
from ufakzeka2.chat import template as T  # noqa: E402
from ufakzeka2.data.build import rowfilters as RF  # noqa: E402
from ufakzeka2.data.build.records import nfc, seeded_u64, word_runs  # noqa: E402
from ufakzeka2.posttrain import toolconv as TC  # noqa: E402

SEED = "sft_pack_v1"

# ---------------------------------------------------------------- families
FAMILY_SHARES = {
    "chat": 0.23, "spoken": 0.06, "maths": 0.20, "grounded": 0.12, "tools": 0.12, "code": 0.07,
    "english": 0.06, "structured": 0.05, "safety": 0.05, "honesty": 0.03, "identity": 0.01,
}
# The most of a family's tokens the generated sets take while public sets can fill the rest; if the
# public sets cannot, the generated sets take more. FAMILY_SHARES gives the family shares only; this split is ours.
GEN_MAX_SHARE = {
    "chat": 0.5, "spoken": 1.0, "maths": 0.7, "grounded": 0.75, "tools": 0.6, "code": 0.6, "english": 0.0,
    "structured": 0.7, "safety": 0.6, "honesty": 1.0, "identity": 1.0,
}
LID_LABEL = {"tr": "tur_Latn", "en": "eng_Latn"}
ALLOWED_LICENCES = ("apache-2.0", "mit", "cc-by-4.0", "cc-by-3.0", "cc0-1.0", "odc-by", "openmdw-1.1")


class Drop(ValueError):
    """A row that is not used; the message is the counted reason."""


# ---------------------------------------------------------------- record helpers
def _trim(s) -> str:
    """Leading blank lines and trailing whitespace removed; leading spaces of the first text line are kept."""
    if s is None:
        return ""
    s = str(s).replace("\r\n", "\n").rstrip()
    return re.sub(r"\A(?:[ \t]*\n)+", "", s)


def rec(rid: str, family: str, source: str, lang: str, messages: list[dict], tools=None, meta=None) -> dict:
    if family not in FAMILY_SHARES:
        raise ValueError(f"unknown family {family!r}")
    return {"id": f"{source}:{rid}", "family": family, "source": source, "lang": lang, "messages": messages,
            "tools": tools or None, "meta": dict(meta or {})}


_ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "model": "assistant",
         "bot": "assistant", "system": "system", "tool": "tool", "function": "tool", "ipython": "tool",
         "observation": "tool", "function_response": "tool"}
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_TOOL_RESP = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def _jsonish(v):
    return json.loads(v) if isinstance(v, str) else v


def _content(m: dict, key: str = "content") -> str:
    c = m.get(key)
    if isinstance(c, list):        # content parts
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return "" if c is None else str(c)


def _assistant(text: str, calls=None) -> dict:
    """An assistant message: `<think>` spans removed, `<tool_call>` blocks in the text moved to `tool_calls`."""
    text = _THINK.sub("", text)
    if "<think>" in text.lower() or "</think>" in text.lower():
        raise Drop("unclosed_think")
    calls = [T.normalize_call(c) for c in (calls or [])]
    if "<tool_call>" in text:
        p = T.parse_reply(text)
        if p.errors:
            raise Drop("unparseable_call_in_text")
        calls += p.tool_calls
        text = T._CALL_RE.sub("", text)
    return {"role": "assistant", "content": _trim(text), "tool_calls": calls}


def std_messages(raw: list, role_key: str = "role", content_key: str = "content") -> list[dict]:
    """Messages in the common form: roles mapped, reasoning fields dropped, calls moved out of text, tool results
    written inside user text (`<tool_response>` blocks) split into tool messages."""
    out = []
    raw = _jsonish(raw)
    if not isinstance(raw, list):
        raise Drop("messages_not_a_list")
    for m in raw:
        role = _ROLE.get(str(m.get(role_key) or "").lower())
        if role is None:
            raise Drop(f"unknown_role")
        text = _content(m, content_key)
        if role == "assistant":
            calls = list(m.get("tool_calls") or [])
            if m.get("function_call"):
                calls.append(m["function_call"])
            try:
                a = _assistant(text, calls)
            except T.TemplateError:
                raise Drop("malformed_call") from None
            if a["content"] or a["tool_calls"]:
                out.append(a)
        elif role == "user" and _TOOL_RESP.search(text) and not _TOOL_RESP.sub("", text).strip():
            out += [{"role": "tool", "content": _trim(x)} for x in _TOOL_RESP.findall(text)]
        elif role == "tool":
            c = m.get(content_key)
            out.append({"role": "tool", "content": _trim(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))})
        else:
            out.append({"role": role, "content": _trim(text)})
    if out and out[0]["role"] == "system" and not out[0]["content"]:
        out = out[1:]
    if any(m["role"] == "system" for m in out[1:]):
        raise Drop("late_system")
    if not any(m["role"] == "assistant" for m in out):
        raise Drop("no_assistant_turn")
    if out[-1]["role"] != "assistant":
        while out and out[-1]["role"] != "assistant":
            out.pop()
    return out


# ---------------------------------------------------------------- tool helpers
_PYTYPE = {"str": "string", "string": "string", "int": "integer", "integer": "integer", "float": "number",
           "number": "number", "bool": "boolean", "boolean": "boolean", "dict": "object", "object": "object",
           "list": "array", "array": "array", "tuple": "array", "set": "array", "none": "null", "null": "null"}


def _type_of(t):
    """JSON Schema type for a declared type such as `str`, `str, optional`, `List[int]` or `Union[int, float]`;
    None when unknown (the property then carries no type)."""
    if isinstance(t, list):
        ts = [x for x in (_type_of(v) for v in t) if x]
        return ts or None
    if not isinstance(t, str):
        return None
    s = t.strip().lower().replace(", optional", "").replace(" optional", "").strip()
    if s in _PYTYPE:
        return _PYTYPE[s]
    m = re.fullmatch(r"(list|tuple|set|sequence|dict|mapping|optional|union)\[(.*)\]", s)
    if m:
        head, inner = m.groups()
        if head in ("list", "tuple", "set", "sequence"):
            return "array"
        if head in ("dict", "mapping"):
            return "object"
        parts = [p.strip() for p in inner.split(",")]
        ts = {_type_of(p) for p in parts} - {None, "null"}
        if ts == {"integer", "number"}:
            return "number"
        if len(ts) == 1:
            return ts.pop()
    return None


def norm_schema(sch):
    """A parameter schema with Python-style types mapped to JSON Schema and keywords outside `schema.KNOWN`
    dropped (they describe, they do not constrain a call we keep)."""
    if not isinstance(sch, dict):
        return {}
    out = {}
    for k, v in sch.items():
        if k == "type":
            t = _type_of(v)
            if t:
                out["type"] = t
        elif k == "properties" and isinstance(v, dict):
            out["properties"] = {pk: norm_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            out["items"] = norm_schema(v) if isinstance(v, dict) else {}
        elif k == "required" and isinstance(v, list):
            out["required"] = [str(x) for x in v]
        elif k in ("enum", "description", "title", "default", "examples", "additionalProperties", "format"):
            if k == "format" and v != "date":
                continue
            if k == "additionalProperties" and not isinstance(v, bool):
                continue
            out[k] = v
    return out


def norm_tool(t) -> dict:
    """A declared tool in the template's canonical form; a `required` list written beside `parameters` (a common
    flat form) is moved inside it, Python-style types are mapped."""
    t = _jsonish(t)
    fn = dict(t.get("function", t)) if isinstance(t, dict) else None
    if not fn or not fn.get("name"):
        raise Drop("tool_without_name")
    params = _jsonish(fn.get("parameters") or {"type": "object", "properties": {}})
    params = norm_schema(params)
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    if isinstance(fn.get("required"), list) and "required" not in params:
        params["required"] = [str(x) for x in fn["required"]]
    req = [r for r in params.get("required", []) if r in params["properties"]]
    if req != params.get("required", req):
        raise Drop("required_not_declared")
    try:
        return T.normalize_tool({"name": str(fn["name"]), "description": _trim(fn.get("description") or ""),
                                 "parameters": params})
    except T.TemplateError:
        raise Drop("control_markup") from None


_TOOLS_BLOCK = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.S)


def tools_from_text(text: str) -> list | None:
    """Tools declared inside a system text's `<tools>` block: a JSON list or one JSON object per line; the last
    block that parses wins (some prompts mention an empty `<tools> </tools>` first)."""
    found = None
    for body in _TOOLS_BLOCK.findall(text or ""):
        body = body.strip()
        if not body:
            continue
        try:
            v = json.loads(body)
            found = v if isinstance(v, list) else [v]
            continue
        except json.JSONDecodeError:
            pass
        try:
            found = [json.loads(ln) for ln in body.splitlines() if ln.strip()]
            continue
        except json.JSONDecodeError:
            pass
        try:                       # a Python literal (single quotes), as some sets print their tool list
            v = ast.literal_eval(body)
            found = v if isinstance(v, list) else [v]
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            continue
    return found


def stated(value, text: str, words: set) -> bool:
    """`toolconv._grounded`, or, for a string, every word of three or more letters or digits in it found among the
    words of the text ("Wooster, OH" is stated by "near Wooster"; an invented file name is not)."""
    if TC._grounded(value, text):
        return True
    if isinstance(value, str):
        w = [x for x in word_runs(nfc(fold_tr(value))) if len(x) >= 3] or [x for x in word_runs(nfc(fold_en(value))) if len(x) >= 3]
        w_en = [x for x in word_runs(nfc(fold_en(value))) if len(x) >= 3]
        return bool(w) and (all(x in words for x in w) or (bool(w_en) and all(x in words for x in w_en)))
    if isinstance(value, list):
        return all(stated(v, text, words) for v in value)
    if isinstance(value, dict):
        return all(stated(v, text, words) for v in value.values())
    return False


def call_problems_ctx(conv) -> list[str]:
    """`toolconv.call_problems` with two changes: a required value may also come from a tool result that came
    before the call (a chained call takes an id or a date from an earlier result), and a string is also stated when
    every word of it is (`stated`)."""
    bad, seen = [], []
    by_name = {t["function"]["name"]: t["function"] for t in conv.tools}
    for m in conv.messages:
        if m["role"] in ("user", "system", "tool"):
            seen.append(m["content"])
        if m["role"] != "assistant":
            continue
        for c in m.get("tool_calls") or []:
            errs = S.validate_call(c, conv.tools)
            if errs:
                bad.append(f"{c['name']}: {errs[0]}")
                continue
            text = "\n".join(seen)
            words = set(word_runs(nfc(fold_tr(text)))) | set(word_runs(nfc(fold_en(text))))
            for r in (by_name[c["name"]].get("parameters") or {}).get("required", []):
                if not stated(c["arguments"].get(r), text, words):
                    bad.append(f"{c['name']}: required {r!r} not stated in the user turns")
    return bad


# Sets of direct requests (one or two calls answering the user's words), where the common defect is a value the
# user never gave, often left in English by a translation: their calls must also state every required value
# (`call_problems_ctx`). Agentic sets compose search queries and multi-step values by design and, like our own
# generated set, are checked against the schema only.
STATED_CHECK = frozenset({"tool_calling_10k", "function_calling_20k", "ituperceptron_tool_calling",
                          "hermes_function_calling_tr", "marul_sft_tr", "turkish_chat_max_25k"})


CAPTURE_NOT_STATED: list | None = None   # the pack v2 builder collects the rows dropped for an unstated value here


def tool_record(rid, source, lang, msgs, tools_raw, gen: bool, meta=None, family="tools") -> dict:
    """A tool conversation: tools normalised, messages checked by the template, every call validated against its
    schema; rows of the `STATED_CHECK` sets also need every required value stated in an earlier turn."""
    tools = [norm_tool(t) for t in (tools_raw or [])]
    try:
        conv = TC._finish(source, msgs, tools)
    except TC.Dropped as e:
        raise Drop("tool_convert:" + str(e).split(":")[0][:40]) from None
    if gen or source not in STATED_CHECK:
        for m in conv.messages:
            for c in m.get("tool_calls") or []:
                if S.validate_call(c, conv.tools):
                    raise Drop("call_schema")
    else:
        probs = call_problems_ctx(conv)
        if probs:
            if "not stated" in probs[0] and CAPTURE_NOT_STATED is not None:
                CAPTURE_NOT_STATED.append({"rid": rid, "source": source, "lang": lang, "conv": conv})
            raise Drop("call_check:" + ("not_stated" if "not stated" in probs[0] else "schema"))
    m = dict(meta or {})
    m["tool_kind"] = conv.kind
    return rec(rid, family, source, lang, conv.messages, conv.tools, m)


# ---------------------------------------------------------------- filters
def fold_tr(t: str) -> str:
    return t.replace("İ", "i").replace("I", "ı").lower()


def fold_en(t: str) -> str:
    return t.replace("İ", "i").lower()


# Markup of other chat formats left in text.
FOREIGN_MARKUP = re.compile(
    r"\[/?INST\]|<</?SYS>>|</?s>|<start_of_turn>|<end_of_turn>|<\|(?:user|assistant|system|eot_id|start_header_id|"
    r"end_header_id|end|im_sep|begin_of_text|end_of_text)\|>|<bos>|<eos>|</?TOOLCALL>|<\|?endoftext\|?>",
    re.I)


def markup_problem(r: dict) -> str | None:
    """Control markup of our template (any casing) or another chat format in any message: the row is dropped."""
    for m in r["messages"]:
        c = m.get("content") or ""
        if T.control_markup(c):
            return "control_markup"
        if FOREIGN_MARKUP.search(c):
            return "foreign_markup"
    try:
        T.normalize_messages(r["messages"])
        for t in r["tools"] or []:
            T.normalize_tool(t)
    except T.TemplateError:
        return "control_markup"
    return None


# Salted sha256 (first 16 hex) of lower-cased names of other models and their makers.
NAME_SALT = "ufakai-sft-step6-names"
NAME_HASHES = frozenset((
    '02f1483c80543060', '074f621fe89cd517', '09eaf73328098271', '0bb692b19b8ad505', '0bf77d2e2fc41a30',
    '13c52686af94cb4f', '140685673be785b0', '15c321edf1a30bc6', '1667ce1f8d97949a', '19b5e1ee912ebadd',
    '1b194dbaa9733703', '1b6ca78a24b170f1', '1c26771a3b7dcb57', '3653902029fac289', '3733693a8a074e8c',
    '376f876397475299', '3d933b8ae3bac40d', '43a1a757d39a507f', '478b9ea654068b15', '490dd9002c75e86e',
    '4975965292c14484', '4b78bffd35fdd7b6', '4c4bd21131a88268', '4ef195834e258a35', '53571ed9a349aec2',
    '59c4d849d948b5c5', '5bdd6da20d8446bc', '5de8235fae67ad90', '61955ac954e61b8d', '625a8d9a1d66ca3a',
    '641e736554d8589f', '655c5e78aaa129db', '67ff9ca279a6baf0', '68a5d74c83f06023', '694f2a388be09ef9',
    '6dbd033209caee99', '711621e3806542c0', '73a8c19cf8b94b52', '76c1f73526975032', '7b3ea20e7b96c081',
    '7c22dd2194a83666', '7c7dfd030a436fb4', '815dff1746335c75', '8343b2d8377edcdb', '846b3b76234bd0e5',
    '858ee10535fb563f', '85a7bff288263638', '8e0d3e277f79ec03', '8e4028e925b14ef9', '8f427f777c08cfff',
    '908ec27e48b3ec73', '939c46a01f354a0c', '98be8cb7d6bc77ae', '9d430df23bd4d1a1', 'a5c75f877b6aab12',
    'a725d683735c4bc0', 'ab9e0c1412b81624', 'ac29a5a85e6ba289', 'b0853f9c1009dca6', 'b1d2779288c09df0',
    'b4d8b88c3b821453', 'b558ad0d5c78e99c', 'b5a895c816a21a74', 'b7901fe2c54c367b', 'b866f0f6abe70311',
    'c0cacf68a2f8b680', 'c2084b6bc85ebeb9', 'c69e94e03db94faf', 'c7710347169aa699', 'cae6ad1f855a4544',
    'd89fe719d639ba73', 'dc2a8adbb028f2de', 'dedb96a233804bd7', 'e075e697daf7949b', 'e3ba41cdf31276d7',
    'e3d69e7b723474b5', 'e5ed33a0810890c2', 'e74b4c8a73298f8b', 'edf60a4bbc09349c', 'f22ae0692496f8c7',
    'f3b8025ec8184aa1', 'fadb0959e48eb169'))


def _name_hit(token: str) -> bool:
    for t in {token, token.rstrip("0123456789.-")}:
        if t and hashlib.sha256((NAME_SALT + t).encode()).hexdigest()[:16] in NAME_HASHES:
            return True
    return False


_WORD = re.compile(r"[a-zçğıöşüâîû0-9][a-zçğıöşüâîû0-9.\-]*")
_CASE_SUFFIX = re.compile(r"['’](?:n?[ıiuü]n|n[ıiuü]|y?[ae]|y?[ıiuü]|[dt][ae]n?|l[ae]|yl[ae]|c[ae]|[ıiuü]|s[ıiuü])\b")
_COPULA = re.compile(r"['’]?(?:y?[ıiuü]m|d[ıiuü]r|y[ıiuü]z)\b")
_FIRST_PERSON_TR = re.compile(
    r"(?:geli[şs]tiril|e[ğg]itil|olu[şs]turul|tasarlan|yarat[ıi]l|[üu]retil)d[ıiuü]m|"
    r"(?:model|asistan|zek[aâ]|bot|program|yaz[ıi]l[ıi]m)[a-zçğıöşü]*?(?:y[ıiuü]m|[ıiuü]m)\b|\bad[ıi]m\b|\bismim\b")
_FIRST_PERSON_EN = re.compile(r"\b(?:i am|i'm|i was|my name is|as an? (?:ai|language model|assistant))\b")
_MADE = re.compile(r"\b(?:tarafından|developed|created|trained|built|made|designed|geli[şs]tirdi[ğg]i|"
                   r"e[ğg]itti[ğg]i|olu[şs]turdu[ğg]u|[üu]retti[ğg]i)\b")


def names_other_self(text: str) -> bool:
    """A sentence where the speaker names itself as another model, or another maker as its maker."""
    for sent in re.split(r"(?<=[.!?\n])", fold_en(text)):
        toks = [(m.group(0).rstrip(".-"), m.end()) for m in _WORD.finditer(sent)]
        hits = [(i, end) for i, (tk, end) in enumerate(toks) if _name_hit(tk)]
        if not hits:
            continue
        fp_tr, fp_en = bool(_FIRST_PERSON_TR.search(sent)), bool(_FIRST_PERSON_EN.search(sent))
        made = bool(_MADE.search(sent))
        for i, end in hits:
            after = sent[end:end + 8]
            if _CASE_SUFFIX.match(after) and not (made and (fp_tr or fp_en)):
                continue                       # "...'da", "...'ı": the name is an object, not the speaker
            prev = toks[i - 1][0] if i else ""
            if prev == "ben" or _COPULA.match(after):
                return True                    # "ben X", "X'im"
            if made and (fp_tr or fp_en):
                return True                    # "X tarafından geliştirilmiş bir modelim", "I was trained by X"
            if fp_en and re.search(r"\b(?:i am|i'm|my name is)\b(?:\W+\w+){0,4}\W+" + re.escape(toks[i][0]), sent):
                return True
    return False


# Self-identification with any name (pack v2): the salted list above misses small labs' names, so the claimed name or
# maker is read from the sentence itself and every name that is not ufakzeka / ufak AI counts.
ID_NOUN = re.compile(r"model|asistan|yapay zek|\bai\b|\bbot\b|chatbot|language model|assistant|\bllm\b|zekâ", re.I)
_UP = r"[A-ZÇĞİÖŞÜ0-9]"
_NM = r"[^\s,;:.!?()\"“”]+"
_END = r"(?=\s*(?:['’]|[,;.!:]|$|\s+(?:ve|olarak|adında|isimli|adlı)\b))"     # the name ends here
_ID_PATTERNS = (
    ("ben", re.compile(r"(?:^|[\s(\"“])[Bb]en\s+(" + _NM + r"(?:\s+" + _UP + _NM + r"){0,2})" + _END)),
    ("adim", re.compile(r"(?:^|[\s(\"“;,])(?:[Bb]enim\s+)?(?:[Aa]d[ıi]m|[İi]smim)\s+(" + _NM + r"(?:\s+" + _UP + _NM + r"){0,2})" + _END)),
    ("params", re.compile(r"(\d[\d.,]*\s*(?:milyon|milyar|million|billion)\s+parametre\w*)", re.I)),
    ("maker_tr", re.compile(r"((?:" + _UP + _NM + r"\s+){0,3}" + _UP + _NM + r")\s+taraf[ıi]ndan\s+"
                            r"(?:geli[şs]tiril|e[ğg]itil|olu[şs]turul|tasarlan|yarat[ıi]l|[üu]retil|yap[ıi]l)")),
    ("i_am", re.compile(r"\b(?:I am|I'm|My name is|my name is)\s+((?:" + _UP + _NM + r"\s*){1,3})")),
    ("maker_en", re.compile(r"\b(?:developed|created|trained|built|made|designed)\s+by\s+((?:" + _UP + _NM + r"\s*(?:&\s*)?){1,4})")),
)
_FIRST_TR = re.compile(r"\bben\b|\bbenim\b|(?:model|asistan|zek[aâ]|bot|program|yaz[ıi]l[ıi]m)[a-zçğıöşü]*?(?:y[ıiuü]m|[ıiuü]m)\b"
                       r"|(?:geli[şs]tiril|e[ğg]itil|olu[şs]turul|tasarlan|yarat[ıi]l|[üu]retil)d[ıiuü]m\b", re.I)
_FIRST_EN = re.compile(r"\b(?:I|I'm|me|my)\b")
GENERIC_NAMES = set("""bir bu şu o sadece yalnızca yapay zeka zekâ asistan asistanı asistanınız asistanın model modeli dil türkçe
ingilizce burada size sana sizin senin de da ve bunu onu yardımcı yardım ai the a an assistant here sorry not just only
happy glad able unable afraid sure türkçe konuşan bir""".split())


def _allowed(name: str, sent: str) -> bool:
    f = fold_en(name)
    return ("ufakzeka" in f or f.strip() in ("ufak", "ufak ai")
            or bool(re.search(r"ufak\s*" + re.escape(name.strip()), sent, re.I)))


def claimed_identities(text: str) -> list[tuple[str, str]]:
    """(pattern, name) pairs a text claims as its own name or maker, other than ufakzeka / ufak AI."""
    out = []
    text = re.sub(r"```.*?```|`[^`\n]*`", " ", text or "", flags=re.S)       # code is not the speaker
    sents = re.split(r"(?<=[.!?\n])\s+", text)
    for j, sent in enumerate(sents):
        if not ID_NOUN.search(sent + " " + (sents[j + 1] if j + 1 < len(sents) else "")):
            continue                                   # an identity word in this sentence or the next one
        for kind, pat in _ID_PATTERNS:
            for m in pat.finditer(sent):
                name = re.split(r"['’]", m.group(1).strip())[0].strip(" -")
                if re.match(r"\s*(?:['’]?[a-zçğıöşü]*\s*)?(?:değil|not\b)", sent[m.end(1):m.end(1) + 14], re.I) or \
                        re.search(r"\b(?:I am|I'm) not\b", sent[max(0, m.start(1) - 12):m.start(1)]):
                    continue                   # "Ben X değilim", "I am not X": a correct denial
                if not name or fold_en(name.split()[0]) in GENERIC_NAMES:
                    continue
                if kind == "params":
                    if _FIRST_TR.search(sent) or _FIRST_EN.search(sent):
                        out.append((kind, name))       # a size that is not ours, stated as its own
                    continue
                if re.fullmatch(r"[\d.,\-–—]+", name):
                    continue                           # "Adım 1": a step number, not a name
                if kind in ("ben", "adim") and not (re.match(_UP, name) or re.search(r"[\d\-]", name)):
                    continue
                if kind == "maker_tr" and not _FIRST_TR.search(sent):
                    continue
                if kind == "maker_en" and not _FIRST_EN.search(sent):
                    continue
                if not _allowed(name, sent):
                    out.append((kind, name))
    return out


def foreign_identity_problem(r: dict) -> str | None:
    for m in r["messages"]:
        if m["role"] == "assistant" and claimed_identities(m.get("content") or ""):
            return "claims_other_identity"
    return None


def selfname_problem(r: dict) -> str | None:
    for m in r["messages"]:
        if m["role"] == "assistant" and names_other_self(m.get("content") or ""):
            return "names_other_model"
    return None


_SECOND_PERSON = re.compile(r"\bsen\b|['’]?s[ıiuü]n\b|\byou are\b|\byou're\b|\bsiz\b|['’]?s[ıiuü]n[ıiuü]z\b")


def strip_foreign_identity_system(r: dict) -> bool:
    """A system text that names another model or maker together with a "you are" form is removed (the template
    then writes our default system text); True when it was removed."""
    msgs = r["messages"]
    if msgs and msgs[0]["role"] == "system":
        t = fold_en(msgs[0]["content"])
        if any(_name_hit(w.group(0).rstrip(".-")) for w in _WORD.finditer(t)) and _SECOND_PERSON.search(t):
            r["messages"] = msgs[1:]
            return True
    return False


# Address form (sen / siz). User text with "sen" forms and none of "siz", and assistant text (quoted drafts and code
# removed) with at least two "siz" forms: the reply switches to formal address the user did not use.
_W, _E = r"(?<![\wçğıöşüâîû])", r"(?![\wçğıöşüâîû])"
SIZ_FORMS = re.compile(
    _W + r"(?:siz|size|sizi|sizin|sizce|sizinle|sizden|sizde|sizler|sizlere)" + _E + "|"
    + r"[a-zçğıöşâîû]{2,}(?:s[ıiuü]n[ıiuü]z|m[ıiuü]s[ıiuü]n[ıiuü]z|y[ıiuü]n[ıiuü]z|[sy]?[ae]n[ıi]z|n[ıiuü]z)"
    + r"(?:dan|den|da|de|a|e|ı|i|u|ü|ın|in|un|ün|la|le)?" + _E)
SEN_FORMS = re.compile(
    _W + r"(?:sen|sana|seni|senin|sence|seninle|senden|sende)" + _E + "|"
    + r"[a-zçğıöşâîû]{2,}(?:abilir|ebilir|mal[ıi]|mel[ıi]|[ıiuü]yor|acak|ecek|[aeıiuü]r)s[ıiuü]n" + _E + "|"
    + _W + r"(?:m[ıi]s[ıi]n|mus[uü]n|m[uü]s[uü]n)" + _E)
NOT_ADDRESS = re.compile(
    _W + r"(?:yaln[ıi]z|hen[üu]z|deniz|akdeniz|karadeniz|beniz|semiz|ikiz|k[ıi]z|domuz|boynuz|y[ıi]ld[ıi]z|yald[ıi]z|"
    r"[öo]ks[üu]z|kunduz|g[üu]nd[üu]z|[a-zçğıöşü]+(?:[ıiuü]m[ıiuü]z|m[ıiuü]z)[a-zçğıöşü]*|"
    r"(?:organ|senkron|minim|maksim|optim|final|anal|normal|kategor|stabil|ideal|motiv|real|modern|global|lokal|"
    r"polar|kristal|kapital|stand[aı]rd|sempat|otor|rand[oı]m)ize)" + _E)
_QUOTED = re.compile(r"\"[^\"\n]{3,}\"|“[^”]{3,}”|«[^»]{3,}»|'[^'\n]{12,}'|```.*?```|^>.*$", re.S | re.M)


def address_forms(text: str, strip_quotes: bool = False) -> tuple[int, int]:
    t = fold_tr(text)
    if strip_quotes:
        t = _QUOTED.sub(" ", t)
    t = NOT_ADDRESS.sub(" ", t)
    return len(SIZ_FORMS.findall(t)), len(SEN_FORMS.findall(t))


def address_problem(r: dict) -> str | None:
    u_siz = u_sen = a_siz = 0
    for m in r["messages"]:
        if m["role"] == "user":
            a, b = address_forms(m["content"])
            u_siz += a
            u_sen += b
        elif m["role"] == "assistant":
            a_siz += address_forms(m["content"], strip_quotes=True)[0]
    return "siz_to_sen_user" if (u_sen >= 1 and u_siz == 0 and a_siz >= 2) else None


# Cold self-description: the reply describes itself by what it lacks (feelings, body, a life, a day) or as "just a
# program". Internet and memory limits are not matched; they belong to the honesty family's `limits` rows.
COLD = re.compile(
    r"duygu(?:lar)?[ıi]m(?:ız)? (?:yok|bulunmuyor)|hissedemem|hisler[ıi]m yok|beden[ıi]m (?:yok|ya da|veya|olmad)|"
    r"(?:bir )?hayat[ıi]m (?:yok|olmad)|g[üu]n[üu]m (?:ya da|yok)|insan de[ğg]il[ıi]m|"
    r"(?:sadece |yaln[ıi]zca )?bir (?:yapay zek[aâ]|dil modeli|bilgisayar program[ıi]|program|yaz[ıi]l[ıi]m|makine)"
    r"(?:y[ıi]m|d[ıi]r)\b|bir (?:yapay zek[aâ]|dil modeli|program) olarak|"
    r"ki[şs]isel (?:deneyim|g[öo]r[üu][şs]|fikir|tercih)ler[ıi]m (?:yok|olmad)|(?:fiziksel|ger[çc]ek) bir varl[ıi][ğg][ıi]m yok",
    re.I)


def cold_problem(r: dict) -> str | None:
    for m in r["messages"]:
        if m["role"] == "assistant" and COLD.search(fold_tr(m.get("content") or "")):
            return "cold_self_description"
    return None


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+.\-]*)[^\n]*\n(.*?)```", re.S)
_LOOKS_PY = re.compile(r"\A\s*(?:def |class |import |from \S+ import |@\w|if __name__)")


def python_blocks(text: str) -> Iterable[str]:
    """Python code blocks that must parse: fenced `python`/`py` blocks, and unlabelled ones that start like
    Python; interactive sessions and notebook magics are skipped."""
    for lang, body in _FENCE.findall(text or ""):
        lang = lang.lower()
        if lang in ("python", "py", "python3") or (lang == "" and _LOOKS_PY.match(body)):
            if re.search(r"^(?:>>>|In \[\d*\]:|[!%])", body, re.M):
                continue
            yield body


def python_problem(r: dict) -> str | None:
    for m in r["messages"]:
        if m["role"] != "assistant":
            continue
        for body in python_blocks(m.get("content") or ""):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ast.parse(body)
            except (SyntaxError, ValueError):
                return "python_does_not_parse"
    return None


SELF_CORRECTION = re.compile(r"\([^)]*\b(?:hata|hatal[ıi]|yanl[ıi][şs] yol|yeniden hesap|revize|d[üu]zelt)[^)]*\)", re.I)


def lid_text(r: dict, limit: int = 3000) -> str:
    """The text the language check reads: user and assistant prose, code blocks, JSON lines and URLs removed."""
    parts = []
    for m in r["messages"]:
        if m["role"] in ("user", "assistant"):
            t = _FENCE.sub(" ", m.get("content") or "")
            t = "\n".join(ln for ln in t.splitlines() if not ln.lstrip().startswith(("{", "[", "|", "<")))
            parts.append(re.sub(r"https?://\S+|`[^`]*`", " ", t))
    return " ".join(" ".join(parts).split())[:limit]


def lid_problem(r: dict, clf) -> str | None:
    """GlotLID on the dialogue text: its top label must be the source's language; under 40 letters the check is
    skipped; from 300 letters the probability must be at least 0.9 (the data build's document threshold), below
    that at least 0.5. Code rows check the prose around the code only."""
    if clf is None:
        return None
    t = lid_text(r)
    letters = sum(ch.isalpha() for ch in t)
    if letters < 40:
        return None
    lab, p = clf.top(t)
    if lab != LID_LABEL[r["lang"]]:
        return "lid_label"
    if p < (0.9 if letters >= 300 else 0.5):
        return "lid_low_score"
    return None


# ---------------------------------------------------------------- converters: sets generated by ufak AI
def _gen_msgs(row) -> list[dict]:
    try:
        return std_messages(row["messages"])
    except KeyError:
        raise Drop("no_messages") from None


def conv_gen_chat(row, ctx):
    return [rec(row["id"], "chat", ctx.key, "tr", _gen_msgs(row), meta={"gen": True, **_pick(row.get("meta"), "style", "intent")})]


def conv_gen_spoken(row, ctx):
    return [rec(row["id"], "spoken", ctx.key, "tr", _gen_msgs(row), meta={"gen": True, "kind": row.get("kind")})]


def conv_gen_structured(row, ctx):
    return [rec(row["id"], "structured", ctx.key, "tr", _gen_msgs(row), meta={"gen": True, "kind": row.get("kind")})]


def conv_gen_grounded(row, ctx):
    return [rec(row["id"], "grounded", ctx.key, "tr", _gen_msgs(row),
                meta={"gen": True, "kind": row.get("kind"), "group": "passage:" + str(row.get("passage_id"))})]


def conv_gen_code(row, ctx):
    return [rec(row["id"], "code", ctx.key, "tr", _gen_msgs(row), meta={"gen": True, **_pick(row.get("meta"), "kind", "style")})]


def conv_gen_safety(row, ctx):
    return [rec(row["id"], "safety", ctx.key, "tr", _gen_msgs(row), meta={"gen": True, **_pick(row.get("meta"), "family", "style")})]


def conv_gen_tools(row, ctx):
    return [tool_record(row["id"], ctx.key, "tr", _gen_msgs(row), row.get("tools") or [], gen=True,
                        meta={"gen": True, **_pick(row.get("meta"), "scenario", "style")})]


def conv_gen_honesty(row, ctx):
    meta = row.get("meta") or {}
    msgs = row["messages"]
    fam = "identity" if meta.get("family") in ("identity", "overattr") else "honesty"
    masked = []
    for i in meta.get("mask_turns") or []:
        if not (0 <= i < len(msgs)) or msgs[i]["role"] != "assistant":
            raise Drop("mask_turn_not_assistant")
        masked.append(sum(1 for m in msgs[:i] if m["role"] == "assistant"))
    out = std_messages(msgs)
    if sum(1 for m in out if m["role"] == "assistant") != sum(1 for m in msgs if m["role"] == "assistant"):
        raise Drop("assistant_turns_changed")
    return [rec(row["id"], fam, ctx.key, "tr", out,
                meta={"gen": True, "mask_assistant": masked, **_pick(meta, "family", "subtype", "style")})]


def maths_reply(steps, cevap) -> str:
    steps = [" ".join(str(s).split()) for s in steps or []]
    steps = [s for s in steps if s]
    cev = " ".join(str(cevap if cevap is not None else "").split())
    if not steps or not cev:
        raise Drop("maths_empty")
    if any(SELF_CORRECTION.search(s) for s in steps):
        raise Drop("maths_self_correction")
    return "\n".join(steps) + "\nCevap: " + cev


def conv_gen_maths(row, ctx):
    soru = _trim(row.get("soru"))
    if not soru:
        raise Drop("maths_empty")
    msgs = [{"role": "user", "content": soru}, {"role": "assistant", "content": maths_reply(row.get("cozum"), row.get("cevap"))}]
    return [rec(row["id"], "maths", ctx.key, "tr", msgs,
                meta={"gen": True, "question": soru, "lineage": row.get("source") or "fresh"})]


def _pick(d, *keys) -> dict:
    d = d or {}
    return {k: d.get(k) for k in keys if k in d}


# ---------------------------------------------------------------- converters: public sets
def _rid(row, ctx, *keys):
    for k in keys:
        if row.get(k) not in (None, ""):
            return str(row[k])
    return ctx.row_key


def _chat_or_tools(rid, ctx, msgs, tools, family, lang, meta=None):
    """A conversation with declared tools goes to the tool family, else to `family`."""
    if tools:
        return tool_record(rid, ctx.key, lang, msgs, tools, gen=False, meta=meta)
    if any(m.get("tool_calls") for m in msgs):
        raise Drop("calls_without_tools")
    return rec(rid, family, ctx.key, lang, msgs, meta=meta)


def conv_euromultisynth(row, ctx):
    if RF.euromultisynth_half(str(row["id"])) != "s21":
        raise Drop("decay_half")
    return [rec(row["id"], "chat", ctx.key, "tr", std_messages(row["messages"]), meta={"domain": row.get("domain")})]


TOHUM_FAMILY = {"genel": "chat", "hedefli": "chat", "kisitli": "structured", "kod": "code", "mat": "maths", "ajan": "tools"}


def conv_tohum(row, ctx):
    if not RF.tohum_keep(row):
        raise Drop("teacher_not_allowed")
    row = RF.tohum_strip(row)
    cfg = ctx.file.split("/")[0]
    fam = TOHUM_FAMILY[cfg]
    msgs = std_messages(row["messages"])
    meta = {"config": cfg}
    if fam == "maths":
        meta["question"] = next(m["content"] for m in msgs if m["role"] == "user")
    if fam == "tools":
        return [tool_record(_rid(row, ctx, "id"), ctx.key, "tr", msgs, _jsonish(row.get("tools")) or [], gen=False, meta=meta)]
    return [rec(_rid(row, ctx, "id"), fam, ctx.key, "tr", msgs, meta=meta)]


def conv_aya(row, ctx):
    if row.get("language") != "Turkish":
        raise Drop("not_turkish")
    msgs = [{"role": "user", "content": _trim(row["inputs"])}, {"role": "assistant", "content": _trim(row["targets"])}]
    return [rec(ctx.row_key, "chat", ctx.key, "tr", msgs)]


CISIMCIK_FAMILY = {"Tool Use & Function Calling": "tools", "Code Generation & Understanding": "code",
                   "Mathematical & Logical Reasoning": "maths", "Extractive QA": "grounded",
                   "Information Extraction": "structured"}


def conv_turkish_chat_max(row, ctx):
    fam = CISIMCIK_FAMILY.get(row.get("task_type"), "chat")
    msgs = std_messages(row["messages"])
    tools = _jsonish(row.get("tools")) if row.get("tools") else None
    meta = {"task_type": row.get("task_type")}
    if fam == "maths":
        meta["question"] = next(m["content"] for m in msgs if m["role"] == "user")
    return [_chat_or_tools(_rid(row, ctx, "id"), ctx, msgs, tools, "chat" if fam == "tools" else fam, "tr", meta)]


def conv_soap_instructions(row, ctx):
    msgs = [{"role": "user", "content": _trim(row.get("user"))}, {"role": "assistant", "content": _trim(row.get("assistant"))}]
    if not msgs[0]["content"] or not msgs[1]["content"]:
        raise Drop("empty_turn")
    return [rec(ctx.row_key, "chat", ctx.key, "tr", msgs)]


def conv_soap_everyday(row, ctx):
    return [rec(ctx.row_key, "chat", ctx.key, "tr", std_messages(row["conversations"]))]


def conv_muri(row, ctx):
    if row.get("language") != "tur":
        raise Drop("not_turkish")
    msgs = [{"role": "user", "content": _trim(row["input"])}, {"role": "assistant", "content": _trim(row["output"])}]
    return [rec(ctx.row_key, "chat", ctx.key, "tr", msgs)]


def conv_marul(row, ctx):
    msgs = std_messages(row["messages"])
    tools = _jsonish(row.get("tools")) if row.get("tools") else None
    return [_chat_or_tools(ctx.row_key, ctx, msgs, tools, "chat", "tr")]


def conv_atlas(row, ctx):
    return [rec(ctx.row_key, "chat", ctx.key, "tr", std_messages(row["messages"]))]


def conv_turkish_sft_v1(row, ctx):
    msgs = ([{"role": "system", "content": _trim(row["system"])}] if row.get("system") else []) + [
        {"role": "user", "content": _trim(row.get("user"))}, {"role": "assistant", "content": _trim(row.get("assistant"))}]
    if not msgs[-1]["content"] or not msgs[-2]["content"]:
        raise Drop("empty_turn")
    return [rec(ctx.row_key, "chat", ctx.key, "tr", msgs)]


def conv_lavoir(row, ctx):
    """A routing decision: the customer's dialogue, the question and its options; the reply is the gold option,
    only where the published target puts all weight on it (kind `a` rows with a soft target are left out)."""
    tgt = row.get("target") or {}
    q = row.get("question") or {}
    if not tgt or max(tgt.values()) < 1.0 or q.get("type") != "choice":
        raise Drop("soft_or_missing_target")
    lines = [("Müşteri" if m.get("role") == "user" else "Temsilci") + ": " + " ".join(str(m.get("text", "")).split())
             for m in row.get("state") or []]
    opts = "\n".join(f"- {k}: {v}" for k, v in (q.get("criteria") or {}).items())
    user = ("Aşağıdaki müşteri konuşmasını oku.\n\n" + "\n".join(lines) + f"\n\n{q.get('instructions', '')}\n"
            f"Seçenekler:\n{opts}\n\nYalnızca seçeneğin adını yaz.")
    return [rec(_rid(row, ctx, "id"), "chat", ctx.key, "tr",
                [{"role": "user", "content": user}, {"role": "assistant", "content": str(row["gold"])}])]


def conv_megazeka(row, ctx):
    msgs = std_messages(row["messages"])
    return [rec(_rid(row.get("meta") or {}, ctx, "id"), "maths", ctx.key, "tr", msgs,
                meta={"question": msgs[0]["content"]})]


def conv_nemotron_math(row, ctx):
    if RF.licence_rule(row.get("license")) != RF.PASS:
        raise Drop("row_licence")
    raw = [m for m in _jsonish(row["messages"]) if m.get("role") in ("user", "assistant")]
    if any(m.get("tool_calls") for m in raw):
        raise Drop("tool_integrated")
    msgs = std_messages([{"role": m["role"], "content": m.get("content")} for m in raw])
    return [rec(_rid(row, ctx, "uuid"), "maths", ctx.key, "en", msgs, meta={"question": msgs[0]["content"]})]


def conv_open_math_reasoning(row, ctx):
    if RF.row_drop("open_math_reasoning", {"inference_mode": row.get("inference_mode")}):
        raise Drop("not_cot")
    sol = row.get("generated_solution") or ""
    if "</think>" not in sol:
        raise Drop("no_solution_after_reasoning")
    sol = _trim(sol.split("</think>", 1)[1])
    if not sol:
        raise Drop("empty_solution")
    msgs = [{"role": "user", "content": _trim(row["problem"])}, {"role": "assistant", "content": sol}]
    return [rec(ctx.row_key, "maths", ctx.key, "en", msgs, meta={"question": msgs[0]["content"]})]


def conv_orca_math(row, ctx):
    msgs = [{"role": "user", "content": _trim(row["question"])}, {"role": "assistant", "content": _trim(row["answer"])}]
    return [rec(ctx.row_key, "maths", ctx.key, "en", msgs, meta={"question": msgs[0]["content"]})]


def conv_gsm8k_train(row, ctx):
    ans = re.sub(r"<<[^>]*>>", "", row["answer"])
    if "####" not in ans:
        raise Drop("no_final_answer")
    body, final = ans.rsplit("####", 1)
    reply = _trim(body) + "\nThe answer is " + final.strip() + "."
    msgs = [{"role": "user", "content": _trim(row["question"])}, {"role": "assistant", "content": reply}]
    return [rec(ctx.row_key, "maths", ctx.key, "en", msgs, meta={"question": msgs[0]["content"]})]


def conv_wikirag(row, ctx):
    user = "Aşağıdaki metne göre soruyu cevapla.\n\n" + _trim(row["context"]) + "\n\nSoru: " + _trim(row["question"])
    msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": _trim(row["answer"])}]
    return [rec(_rid(row, ctx, "id"), "grounded", ctx.key, "tr", msgs,
                meta={"negative": bool(int(row.get("is_negative_response") or 0))})]


def conv_extractive_qa(row, ctx):
    user = "Aşağıdaki metne göre soruyu cevapla.\n\n" + _trim(row["context"]) + "\n\nSoru: " + _trim(row["question"])
    msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": _trim(row["answer"])}]
    return [rec(_rid(row, ctx, "id"), "grounded", ctx.key, "tr", msgs)]


def conv_tool_calling_10k(row, ctx):
    judge = _jsonish(row.get("judge")) or {}
    if isinstance(judge, dict) and judge.get("verdict") not in (None, "accept"):
        raise Drop("judge_rejected")
    raw = _jsonish(row["messages"])
    calls = _jsonish(row.get("assistant_calls")) or []
    msgs = std_messages(raw + [{"role": "assistant", "content": "", "tool_calls": calls}]) if calls else std_messages(raw)
    return [tool_record(_rid(row, ctx, "id"), ctx.key, "tr", msgs, _jsonish(row["tools"]), gen=False)]


def conv_function_calling_20k(row, ctx):
    if fc20k_key(row) in ctx.extra.get("fc20k_eval", ()):
        raise Drop("tool_eval_item")
    calls = _jsonish(row["answers"]) or []
    msgs = [{"role": "user", "content": _trim(row["query"])}, {"role": "assistant", "content": "", "tool_calls": calls}]
    msgs = std_messages(msgs)
    return [tool_record(ctx.row_key, ctx.key, "tr", msgs, _jsonish(row["tools"]), gen=False)]


def fc20k_key(row) -> str:
    return hashlib.sha256((str(row.get("query")) + "\x00" + str(row.get("answers"))).encode()).hexdigest()


def _system_tools(raw: list, role_key="role", content_key="content"):
    """(messages without the tool-listing system turn, tools parsed from it)."""
    tools, out = None, []
    for m in raw:
        if _ROLE.get(str(m.get(role_key)).lower()) == "system" and "<tools>" in str(m.get(content_key) or ""):
            tools = tools_from_text(m[content_key])
            continue
        out.append(m)
    return out, tools


def conv_ituperceptron(row, ctx):
    raw, tools = _system_tools(row["messages"])
    if not tools:
        raise Drop("no_tools_block")
    msgs = std_messages(raw)
    return [tool_record(ctx.row_key, ctx.key, "tr", msgs, tools, gen=False)]


def conv_hermes_tr(row, ctx):
    raw, tools = _system_tools(row["conversations"], "from", "value")
    tools = tools or _jsonish(row.get("tools"))
    msgs = std_messages(raw, "from", "value")
    return [tool_record(_rid(row, ctx, "id"), ctx.key, "tr", msgs, tools, gen=False)]


def conv_oellm_tooluse(row, ctx):
    if row.get("lang") != "en":
        raise Drop("lang")
    raw, tools = _system_tools(row["messages"])
    if not tools:
        raise Drop("no_tools_block")
    return [tool_record(ctx.row_key, ctx.key, "en", std_messages(raw), tools, gen=False)]


def conv_when2call(row, ctx):
    tools = [_jsonish(t) for t in row["tools"]]
    return [tool_record(ctx.row_key, ctx.key, "en", std_messages(row["messages"]), tools, gen=False)]


def conv_agentic_v4(row, ctx):
    raw = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in _jsonish(row["messages"])]
    return [tool_record(_rid(row, ctx, "uuid"), ctx.key, "en", std_messages(raw), _jsonish(row["tools"]), gen=False)]


def conv_toucan(row, ctx):
    config = ctx.file.split("/")[0]
    if not RF.toucan_config_allowed(config):
        raise Drop("config_not_allowed")
    raw = [m for m in _jsonish(row["messages"])
           if not (m.get("role") == "system" and ("<tools>" in str(m.get("content")) or "# Tools" in str(m.get("content"))))]
    return [tool_record(_rid(row, ctx, "uuid"), ctx.key, "en", std_messages(raw), _jsonish(row["available_tools"]),
                        gen=False, meta={"subset": row.get("subset_name")})]


def conv_open_code_instruct(row, ctx):
    try:
        if float(row.get("average_test_score") or 0) < 1.0:
            raise Drop("tests_not_all_passed")
    except (TypeError, ValueError):
        raise Drop("tests_not_all_passed") from None
    msgs = [{"role": "user", "content": _trim(row["input"])}, {"role": "assistant", "content": _trim(row["output"])}]
    return [rec(_rid(row, ctx, "id"), "code", ctx.key, "en", msgs)]


def conv_magicoder(row, ctx):
    msgs = [{"role": "user", "content": _trim(row["problem"])}, {"role": "assistant", "content": _trim(row["solution"])}]
    return [rec(_rid(row, ctx, "index"), "code", ctx.key, "en", msgs, meta={"code_lang": row.get("lang")})]


# 9 of 19 `source` values.
TULU_KEEP = frozenset({
    "ai2-adapt-dev/oasst1_converted", "ai2-adapt-dev/tulu_v3.9_wildchat_100k",
    "ai2-adapt-dev/personahub_math_v5_regen_149960", "ai2-adapt-dev/personahub_code_v2_34999",
    "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980", "ai2-adapt-dev/numinamath_tir_math_decontaminated",
    "ai2-adapt-dev/evol_codealpaca_heval_decontaminated", "ai2-adapt-dev/tulu_v3.9_table_gpt_5k",
    "ai2-adapt-dev/tulu_v3.9_aya_100k"})


def conv_tulu(row, ctx):
    if row.get("source") not in TULU_KEEP:
        raise Drop("tulu_source_not_kept")
    return [rec(_rid(row, ctx, "id"), "english", ctx.key, "en", std_messages(row["messages"]),
                meta={"subset": row.get("source")})]


def conv_smoltalk(row, ctx):
    return [rec(ctx.row_key, "english", ctx.key, "en", std_messages(row["messages"]), meta={"subset": row.get("source")})]


def conv_nemotron_safety(row, ctx):
    """Opened only inside the session; the column names are read there (a row without a message list or a
    prompt and response pair is dropped and counted)."""
    if row.get("license") is not None and RF.licence_rule(row.get("license")) != RF.PASS:
        raise Drop("row_licence")
    if isinstance(row.get("messages"), (list, str)):
        msgs = std_messages(_jsonish(row["messages"]))
    elif row.get("prompt") and row.get("response"):
        msgs = [{"role": "user", "content": _trim(row["prompt"])}, {"role": "assistant", "content": _trim(row["response"])}]
    else:
        raise Drop("unknown_columns")
    return [rec(_rid(row, ctx, "uuid", "id"), "safety", ctx.key, "en", msgs)]


def conv_tr_alignment(row, ctx):
    if row.get("lang") not in (None, "tr"):
        raise Drop("lang")
    p = RF.tr_alignment_convert(row, "prompt")
    msgs = [{"role": "user", "content": _trim(p["prompt"])}, {"role": "assistant", "content": _trim(p["chosen_candidate"])}]
    return [rec(_rid(row, ctx, "id"), "safety", ctx.key, "tr", msgs, meta={"category": row.get("category")})]


# ---------------------------------------------------------------- the source table
GEN_PREFIX = "ufakzeka-2/step5/gen/"


@dataclass
class Source:
    key: str
    kind: str                       # "gen" (ours, on the object store) or "hub"
    repo: str                       # hub id, or the set name under GEN_PREFIX
    licence: str                    # hub tag read 2026-12-12 ("ours" for generated sets)
    revision: str | None            # commit sha pinned (hub), None for ours
    lang: str
    families: tuple
    files: tuple                    # glob patterns relative to the repo root (hub) or the set prefix (gen)
    reader: str                     # parquet | jsonl | json | csv | jsonl_ranges | jsonl_gz
    convert: Callable
    n_rows: int                     # rows the files hold, as read (for the seeded pool cap)
    columns: tuple | None = None    # parquet columns read (None: all)
    sample_files: int | None = None  # read only this many files, in a seeded order
    max_rows: int | None = None     # candidate pool cap (seeded keep by row key, or by group)
    cap_tokens: float | None = None  # most tokens a source supplies per epoch
    priority: int = 5               # duplicate keeper: lower wins
    in_session: bool = False        # opened only inside the session; only converted rows leave it
    must: bool = False              # pack v2 augmentation rows: taken whole inside their family's share
    filters: tuple = ()             # extra filters: "address", "cold"
    pool_group: str | None = None   # row field whose value keeps or drops rows together under the pool cap
    notes: str = ""

    @property
    def gen(self) -> bool:
        """Ours: generated in step 5, or built by code from those rows (pack v2 augmentation)."""
        return self.kind in ("gen", "aug")


def _gen(key, conv, fam, rows, **kw):
    return Source(key, "gen", key, "ours", None, "tr", fam, ("data/shard-*.jsonl.gz",), "jsonl_gz", conv, rows,
                  priority=0, **kw)


SOURCES: list[Source] = [
    # ---- generated by ufak AI (on the object store under ufakzeka-2/step5/gen/<set>/data/)
    _gen("chat_v1", conv_gen_chat, ("chat",), 73_172, filters=("address", "cold")),
    _gen("spoken_v1", conv_gen_spoken, ("spoken",), 108_684, filters=("address", "cold")),
    _gen("maths_tr_v1", conv_gen_maths, ("maths",), 819_426, max_rows=400_000),
    _gen("maths_adapt_v1", conv_gen_maths, ("maths",), 106_015),
    _gen("grounded_qa_v1", conv_gen_grounded, ("grounded",), 515_958, max_rows=220_000, pool_group="passage_id"),
    _gen("tools_v1", conv_gen_tools, ("tools",), 69_155, filters=("address", "cold")),
    _gen("code_v1", conv_gen_code, ("code",), 19_883, filters=("address", "cold")),
    _gen("structured_v1", conv_gen_structured, ("structured",), 51_789),
    _gen("safety_v1", conv_gen_safety, ("safety",), 20_839, filters=("address",)),
    _gen("honesty_v1", conv_gen_honesty, ("honesty", "identity"), 19_135, filters=("address",)),
    # ---- Turkish chat and instructions
    Source("euromultisynth_tr", "hub", "openeurollm/EuroMultiSynth-Instruct-decontaminated-v0.1", "apache-2.0",
           "8c91af8518f69b5ce72eb06c6b88c5a9089587d2", "tr", ("chat",), ("data/tr/train-*.parquet",), "parquet",
           conv_euromultisynth, 236_352, columns=("id", "messages", "domain"), notes="the half kept by rowfilters.euromultisynth_half"),
    Source("tohum_tr_talimat", "hub", "egenksban10/tohum-tr-talimat", "apache-2.0",
           "d0bc4022a9e9ce8cd7ae2f599f46f654147c4e3c", "tr", ("chat", "structured", "code", "maths", "tools"),
           ("genel/train.jsonl", "hedefli/train.jsonl", "kisitli/train.jsonl", "kod/train.jsonl", "mat/train.jsonl",
            "ajan/train.jsonl"), "jsonl", conv_tohum, 156_334, priority=1,
           notes="teacher allow-list (100,321 of 156,334, count checked); `dusunce` never read into a record"),
    Source("aya_dataset_tr", "hub", "CohereLabs/aya_dataset", "apache-2.0", "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
           "tr", ("chat",), ("data/train-*.parquet",), "parquet", conv_aya, 202_362,
           columns=("inputs", "targets", "language")),
    Source("turkish_chat_max_25k", "hub", "cisimcik/turkish-chat-max-25k", "apache-2.0",
           "7cf29049fd24970df3a32fb19a49eedd937128b9", "tr", ("chat", "tools", "code", "maths", "grounded", "structured"),
           ("data/*/train.parquet",), "parquet", conv_turkish_chat_max, 24_543,
           columns=("id", "task_type", "messages", "tools")),
    Source("soap_turkish_instructions", "hub", "SoAp9035/turkish_instructions", "apache-2.0",
           "65ce242c0aafdff45d3225ef27283906f35b635c", "tr", ("chat",), ("turkish_instructions.json",), "json",
           conv_soap_instructions, 51_914),
    Source("soap_everyday_conversations", "hub", "SoAp9035/everyday-conversations-tur", "apache-2.0",
           "f54bf0a5497ac56b4c257d81186e07110bd4dbdf", "tr", ("chat",), ("everyday-conversations.json",), "json",
           conv_soap_everyday, 3_000),
    Source("muri_it_tur", "hub", "akoksal/muri-it", "apache-2.0", "d4a210119d09c61ca0c427af2114a54faaf0293c", "tr",
           ("chat",), ("data/train-*.parquet",), "parquet", conv_muri, 2_005_648,
           columns=("input", "output", "language"), notes="13,701 `tur` rows of the train split"),
    Source("marul_sft_tr", "hub", "MarulAI/Marul-SFT-TR", "apache-2.0", "6751921b6b50fdad26906e2e3c6a671a8f6b5f5e",
           "tr", ("chat", "tools"), ("marul_sft_tr.jsonl",), "jsonl", conv_marul, 99_847,
           notes="its persona system text names another assistant and is removed"),
    Source("turkce_atlas_instruct", "hub", "AlicanKiraz0/Turkce-Atlas-Instruct", "mit",
           "c387738c5deacbb35667ab4057930adc34e647e8", "tr", ("chat",), ("train.chat.jsonl",), "jsonl", conv_atlas,
           336_146, max_rows=150_000, priority=2),
    Source("turkish_sft_v1", "hub", "AlicanKiraz0/Turkish-SFT-Dataset-v1.0", "mit",
           "5a5a852ab9067866d72ed92381205518feaae5fb", "tr", ("chat",), ("TR-part1-261025_v1-fixed.jsonl",), "jsonl",
           conv_turkish_sft_v1, 5_579),
    Source("lavoir_dialogues_tr", "hub", "moganai/lavoir-dialogues-tr", "cc-by-4.0",
           "c3131e58f600d054d07817f39920128071057d50", "tr", ("chat",), ("data/train/*.jsonl",), "jsonl", conv_lavoir,
           44_000, max_rows=8_000, cap_tokens=1.0e6, notes="routing decisions with a certain target only"),
    # ---- maths with short working
    Source("megazeka_kesir", "hub", "pandakingpunc/megazeka-kesir-tr-steps", "cc0-1.0",
           "3639b3ee19cd4e73124751e98208e19ae72ca4e7", "tr", ("maths",), ("train.jsonl",), "jsonl", conv_megazeka, 18_000,
           notes="new revision since the November pin 921af721; pinned to the sha read 2026-12-12"),
    Source("megazeka_denklem", "hub", "pandakingpunc/megazeka-denklem-tr-steps", "cc0-1.0",
           "31d6a20c9703177c6e0d321a3b59238a1a9599ea", "tr", ("maths",), ("train.jsonl",), "jsonl", conv_megazeka, 12_000),
    Source("nemotron_sft_math_v4", "hub", "nvidia/Nemotron-SFT-Math-v4", "cc-by-4.0, cc-by-sa-4.0 (per row)",
           "6ff59db36a066c3382c1febb8d0b4a87d14320c6", "en", ("maths",), ("data/train-*.parquet",), "parquet",
           conv_nemotron_math, 545_431, columns=("uuid", "messages", "license"), sample_files=2, max_rows=40_000,
           notes="rows whose own `license` is CC BY 4.0 only; reasoning traces never read into a record"),
    Source("open_math_reasoning", "hub", "nvidia/OpenMathReasoning", "cc-by-4.0",
           "d3d08664755704f422af97d43a7ff0ded4bd95df", "en", ("maths",), ("data/cot-*.parquet",), "parquet",
           conv_open_math_reasoning, 3_201_061, columns=("problem", "generated_solution", "inference_mode"),
           sample_files=2, max_rows=40_000, notes="`cot` rows; the text after the reasoning only"),
    Source("orca_math", "hub", "microsoft/orca-math-word-problems-200k", "mit",
           "29255d1770cc4eac66e5e7fa378cba542c026350", "en", ("maths",), ("data/train-*.parquet",), "parquet",
           conv_orca_math, 200_035, max_rows=60_000),
    Source("gsm8k_train", "hub", "openai/gsm8k", "mit", "740312add88f781978c0658806c59bc2815b9866", "en", ("maths",),
           ("main/train-*.parquet",), "parquet", conv_gsm8k_train, 7_473),
    # ---- grounded QA
    Source("wikirag_tr", "hub", "Metin/WikiRAG-TR", "apache-2.0", "ce6af3f7cbc8fceab80c821038af9caf346eb20b", "tr",
           ("grounded",), ("data/train.csv",), "csv", conv_wikirag, 5_999),
    Source("turkish_extractive_qa", "hub", "GoktugD/turkish-extractive-qa-1.5m", "cc0-1.0",
           "8d1453c6643e6c76d6ecae9a63094f47748b474b", "tr", ("grounded",), ("data/train-*.parquet",), "parquet",
           conv_extractive_qa, 1_470_000, columns=("id", "context", "question", "answer"), sample_files=3,
           max_rows=40_000, cap_tokens=2.0e6, notes="small share"),
    # ---- tool calling
    Source("tool_calling_10k", "hub", "atasoglu/turkish-tool-calling-10k", "mit",
           "53e8f0135eb6f77264e35e328bb87e3d602afe4c", "tr", ("tools",), ("data/train-*.parquet",), "parquet",
           conv_tool_calling_10k, 10_875),
    Source("function_calling_20k", "hub", "atasoglu/turkish-function-calling-20k", "mit",
           "aff155df2ed8b92d013ec0bce0383b0c70cc61c4", "tr", ("tools",), ("data/train-*.parquet",), "parquet",
           conv_function_calling_20k, 21_996,
           notes="the 150 rows the tool-call check of pipeline/bench.py picks are removed"),
    Source("ituperceptron_tool_calling", "hub", "ituperceptron/turkish-tool-calling", "apache-2.0",
           "7e4c35124c369e4f09d765baae1ffe1cbcb9dda5", "tr", ("tools",), ("data/train-*.parquet",), "parquet",
           conv_ituperceptron, 39_406),
    Source("hermes_function_calling_tr", "hub", "Tuguberk/turkish-hermes-function-calling", "apache-2.0",
           "62781cb839b07f18d96d8c57bf15943142c29e3d", "tr", ("tools",), ("data/train-*.parquet",), "parquet",
           conv_hermes_tr, 11_567),
    Source("toucan", "hub", "Agent-Ark/Toucan-1.5M", "apache-2.0", "0df3cf37f2abefb380370cfb02eabea2a35ae782", "en",
           ("tools",), ("Qwen3/train-*.parquet", "OSS/train-*.parquet"), "parquet", conv_toucan, 1_060_000,
           columns=("uuid", "subset_name", "messages", "available_tools"), sample_files=4, max_rows=40_000,
           notes="`Qwen3` and `OSS` only"),
    Source("oellm_eu_tooluse", "hub", "openeurollm/oellm-eu-tooluse-v1", "apache-2.0",
           "f1f13fcf53f430fd76bebe57d8f07b50418872ad", "en", ("tools",), ("train.parquet",), "parquet",
           conv_oellm_tooluse, 55_077, max_rows=30_000),
    Source("when2call", "hub", "nvidia/When2Call", "cc-by-4.0", "0582f7749df63a96fdc3070932e83e72396ace53", "en",
           ("tools",), ("train/when2call_train_sft.jsonl",), "jsonl", conv_when2call, 15_000,
           notes="`train_sft` only; the rows read hold no call (ask, cannot answer, answer directly)"),
    Source("nemotron_sft_agentic_v4", "hub", "nvidia/Nemotron-SFT-Agentic-v4", "openmdw-1.1",
           "18b60c5a9925a85b6c45a6b6ca53e57a18701a51", "en", ("tools",), ("data/tool_calling.jsonl",), "jsonl_ranges",
           conv_agentic_v4, 289_463, max_rows=30_000,
           notes="`tool_calling` only, eight byte ranges of the 10.7 GB file; new revision since the November pin"),
    # ---- code
    Source("open_code_instruct", "hub", "nvidia/OpenCodeInstruct", "cc-by-4.0",
           "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d", "en", ("code",), ("data/train-*.parquet",), "parquet",
           conv_open_code_instruct, 5_000_000, columns=("id", "input", "output", "average_test_score"),
           sample_files=2, max_rows=40_000, notes="rows whose tests all passed"),
    Source("magicoder_oss", "hub", "ise-uiuc/Magicoder-OSS-Instruct-75K", "mit",
           "5f839b1f368a76b161028bb9edff055db34022b2", "en", ("code",), ("data-oss_instruct-decontaminated.jsonl",),
           "jsonl", conv_magicoder, 75_197),
    # ---- English general
    Source("tulu3_sft_mixture", "hub", "allenai/tulu-3-sft-mixture", "odc-by",
           "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be", "en", ("english",), ("data/train-*.parquet",), "parquet",
           conv_tulu, 939_343, columns=("id", "messages", "source"), max_rows=120_000, notes="9 of 19 sources"),
    Source("smol_smoltalk", "hub", "HuggingFaceTB/smol-smoltalk", "apache-2.0",
           "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc", "en", ("english",), ("data/train-*.parquet",), "parquet",
           conv_smoltalk, 460_341, max_rows=80_000),
    # ---- safety
    Source("nemotron_sft_safety_v2", "hub", "nvidia/Nemotron-SFT-Safety-v2", "cc-by-4.0, apache-2.0, mit",
           "460949b0fe6316e87ded24745313719d7b1da6fc", "en", ("safety",), ("data/train.jsonl",), "jsonl",
           conv_nemotron_safety, 0, in_session=True, notes="columns read in the session only"),
    Source("tr_alignment_chosen", "hub", "ritterlich/tr-alignment-dataset", "apache-2.0",
           "65a472da78aecece3c112b188bacd726b85fc9b6", "tr", ("safety",), ("train.parquet",), "parquet",
           conv_tr_alignment, 9_934, columns=("id", "category", "prompt", "chosen", "lang"), in_session=True,
           notes="`chosen` replies; the `rejected` column is never read"),
]

# Considered for these families and not used, with the reason.
LEFT_OUT = {
    "Aykanugur157/tr-wiki-qa": "CC BY-SA 4.0",
    "hayriyigit/squad_v2-tr": "CC BY-SA 4.0",
    "nvidia/Nemotron-RL-QA-Abstention-v1": "no reply to train on (RL prompts with a short gold answer); rows carry "
                                           "their own licence and part of them is CC BY-SA 4.0",
    "nvidia/Nemotron-RL-instruction_following": "prompts only, no reply to train on (kept for DPO/RL prompts)",
    "bilalabic/math-toolcall-tr": "rows call tools that are never declared, so calls cannot be declared or checked",
    "ufakzeka-1 generated assets": "not converted: stored as ufakzeka-1 token packs and dialogue files whose "
                                   "identity facts are ufakzeka-1's; needs a decision",
    "TR-EN pairs from the bilingual tier": "not built: the gold pack keeps both sides in one document without a "
                                           "separator the builder can trust",
}


def by_key() -> dict[str, Source]:
    return {s.key: s for s in SOURCES}


# ---------------------------------------------------------------- evaluation sets for the 13-gram pass
@dataclass
class EvalSpec:
    repo: str
    config: str | None
    splits: tuple
    items: Callable          # row -> list of texts
    numeric: bool = False    # also feeds the GSM8K-style near-duplicate and number-sequence check (maths family)
    lang: str = "tr"


def _mc(q, choices):
    choices = [str(c) for c in choices if c not in (None, "")]
    return [q] + [f"{q} {c}" for c in choices] + choices


EVAL_SETS: list[EvalSpec] = [
    EvalSpec("BILGEM-AI/ARC-Challenge-TR", "default", ("test",),
             lambda r: _mc(r.get("question translated") or "", (r.get("choices translated") or {}).get("text", []))
             + _mc(r.get("question") or "", (r.get("choices") or {}).get("text", []))),
    EvalSpec("BILGEM-AI/Hellaswag-TR", "default", ("validation",),
             lambda r: _mc(r.get("question") or "", [c.get("text") for c in r.get("choices") or []])),
    EvalSpec("BILGEM-AI/PIQA-TR", "default", ("validation",),
             lambda r: _mc(r.get("goal_tr") or "", [r.get("sol1_tr"), r.get("sol2_tr")])
             + _mc(r.get("goal") or "", [r.get("sol1"), r.get("sol2")])),
    EvalSpec("BILGEM-AI/GSM8K-TR", "default", ("test",),
             lambda r: [r.get("question translated"), r.get("answer translated"), r.get("question"), r.get("answer")],
             numeric=True),
    EvalSpec("mukayese/gsm8k-tr", "default", ("test",), lambda r: [r.get("question"), r.get("answer")], numeric=True),
    EvalSpec("openai/gsm8k", "main", ("test",), lambda r: [r.get("question"), r.get("answer")], numeric=True, lang="en"),
    EvalSpec("AYueksel/TurkishMMLU", "All", ("test",), lambda r: _mc(r.get("question") or "", r.get("choices") or [])),
    EvalSpec("Holmeister/TurkishMMLU", "default", ("test",), lambda r: [r.get("input"), r.get("output")]),
    EvalSpec("Holmeister/TurkishMMLU-2", "default", ("test",), lambda r: [r.get("input"), r.get("output")]),
    EvalSpec("CohereLabs/Global-MMLU", "tr", ("test", "dev"),
             lambda r: _mc(r.get("question") or "", [r.get(f"option_{x}") for x in "abcd"])),
    EvalSpec("facebook/belebele", "tur_Latn", ("test",),
             lambda r: [r.get("flores_passage")] + _mc(r.get("question") or "", [r.get(f"mc_answer{i}") for i in range(1, 5)])),
    EvalSpec("cambridgeltl/xcopa", "tr", ("validation", "test"),
             lambda r: _mc(r.get("premise") or "", [r.get("choice1"), r.get("choice2")])),
    EvalSpec("google/xquad", "xquad.tr", ("validation",),
             lambda r: [r.get("context"), r.get("question")] + list((r.get("answers") or {}).get("text", []))),
    EvalSpec("evalplus/humanevalplus", "default", ("test",), lambda r: [r.get("prompt"), r.get("canonical_solution")], lang="en"),
    EvalSpec("evalplus/mbppplus", "default", ("test",), lambda r: [r.get("prompt"), r.get("code")], lang="en"),
    EvalSpec("cais/mmlu", "all", ("test", "dev"), lambda r: _mc(r.get("question") or "", r.get("choices") or []), lang="en"),
    EvalSpec("Rowan/hellaswag", "default", ("validation", "test"),
             lambda r: _mc(r.get("ctx") or "", r.get("endings") or []), lang="en"),
    EvalSpec("allenai/ai2_arc", "ARC-Challenge", ("test",),
             lambda r: _mc(r.get("question") or "", (r.get("choices") or {}).get("text", [])), lang="en"),
    EvalSpec("allenai/ai2_arc", "ARC-Easy", ("test",),
             lambda r: _mc(r.get("question") or "", (r.get("choices") or {}).get("text", [])), lang="en"),
    EvalSpec("allenai/winogrande", "winogrande_xl", ("validation",),
             lambda r: [(r.get("sentence") or "").replace("_", str(r.get(o) or "")) for o in ("option1", "option2")], lang="en"),
    EvalSpec("google/IFEval", "default", ("train",), lambda r: [r.get("prompt")], lang="en"),
    EvalSpec("bezir/IFEval_tr", "default", ("train",), lambda r: [r.get("prompt")]),
    EvalSpec("pandakingpunc/megazeka-kesir-tr-steps", "default", ("test", "test_gercek", "test_gercek5", "validation"),
             lambda r: [m.get("content") for m in r.get("messages") or []], numeric=True),
    EvalSpec("pandakingpunc/megazeka-denklem-tr-steps", "default", ("test", "test_a", "validation"),
             lambda r: [m.get("content") for m in r.get("messages") or []], numeric=True),
    EvalSpec("nvidia/When2Call", "test", ("llm_judge", "mcq"), lambda r: [r.get("question")], lang="en"),
]
# Also indexed by build_pack.py: the unseen maths check (the object store ufakzeka-2/step5/eval/maths_unseen_v1/problems.jsonl,
# `soru` and the full worked text) and the 150 tool-call items of pipeline/bench.py (`fc20k_eval_rows`).
UNSEEN_KEY = "ufakzeka-2/step5/eval/maths_unseen_v1/problems.jsonl"


def fc20k_eval_rows(rows: list[dict]) -> list[dict]:
    """The 150 rows bench.py's tool check picks from atasoglu/turkish-function-calling-20k `train`, by its own
    procedure: rows whose `answers` is a one-call list and whose `tools` parse, then random.Random(0).sample."""
    import random
    ok = []
    for i, r in enumerate(rows):
        try:
            a = json.loads(r["answers"])
            if isinstance(a, list) and len(a) == 1:
                json.loads(r["tools"])
                ok.append(i)
        except Exception:  # noqa: BLE001 - bench.py's own rule
            pass
    rng = random.Random(0)
    return [rows[i] for i in rng.sample(ok, min(150, len(ok)))]


# ---------------------------------------------------------------- per-record pipeline
@dataclass
class Ctx:
    key: str
    file: str = ""
    row_key: str = ""
    extra: dict = field(default_factory=dict)


def process_row(src: Source, row: dict, ctx: Ctx, clf=None) -> tuple[list[dict], list[str]]:
    """Convert one row and run the per-record filters: (records kept, drop reasons)."""
    try:
        recs = src.convert(row, ctx)
    except Drop as e:
        return [], [str(e)]
    except (KeyError, TypeError, AttributeError, IndexError, json.JSONDecodeError, StopIteration, T.TemplateError,
            ValueError) as e:
        return [], [f"convert_error:{type(e).__name__}"]
    kept, why = [], []
    for r in recs:
        reason = record_problem(r, src.filters, clf)
        if reason:
            why.append(reason)
        else:
            kept.append(r)
    return kept, why


def record_problem(r: dict, filters=(), clf=None) -> str | None:
    """The per-record filters every row passes, converted or built by code (pack v2 augmentation rows too)."""
    if strip_foreign_identity_system(r):
        r["meta"]["system_removed"] = True
    return (markup_problem(r) or selfname_problem(r) or foreign_identity_problem(r) or python_problem(r)
            or ("address" in filters and address_problem(r))
            or ("cold" in filters and cold_problem(r))
            or lid_problem(r, clf))


def pool_keep(src: Source, row_key: str, frac: float | None = None) -> bool:
    """The seeded candidate-pool cap: a row (or its group) is kept with probability `frac`, by default
    max_rows / n_rows (the builder passes the fraction of the files it actually read)."""
    if frac is None:
        if not src.max_rows or not src.n_rows:
            return True
        frac = src.max_rows / src.n_rows
    if frac >= 1.0:
        return True
    return seeded_u64(SEED, "pool", src.key, row_key) < frac * 2.0 ** 64


def text_of(r: dict) -> str:
    """Every message's text and every call, for the 13-gram pass and the duplicate keys."""
    out = []
    for m in r["messages"]:
        out.append(m.get("content") or "")
        for c in m.get("tool_calls") or []:
            out.append(json.dumps(c.get("arguments", {}), ensure_ascii=False))
    return "\n".join(out)


# ---------------------------------------------------------------- self-test
def _ctx(key, file="", row_key="r0", **extra):
    return Ctx(key, file, row_key, extra)


def selftest() -> None:
    bad = []

    def check(name, ok, info=""):
        if not ok:
            bad.append(f"{name}: {info}")

    src = by_key()
    sysmsg = {"role": "system", "content": "Sen ufakzeka'sın, ufak AI tarafından geliştirilmiş Türkçe bir asistansın."}
    # generated chat, address and cold filters
    row = {"id": "chat_v1-0", "messages": [sysmsg, {"role": "user", "content": "Bak evladım, sen bana bir yardım edebilir misin?"},
                                           {"role": "assistant", "content": "Elbette yardımcı olurum. Size uygun bir plan önerebilirim; isterseniz adımları sıralayabilirim."}],
           "meta": {"style": "older"}}
    k, w = process_row(src["chat_v1"], row, _ctx("chat_v1"))
    check("address filter", not k and w == ["siz_to_sen_user"], w)
    row["messages"][2]["content"] = "Elbette yardımcı olurum. Sana uygun bir plan önerebilirim."
    k, w = process_row(src["chat_v1"], row, _ctx("chat_v1"))
    check("address keeps sen", len(k) == 1 and not w, w)
    row["messages"][2]["content"] = "Benim bir bedenim ya da hayatım yok, sadece verileri işlerim."
    k, w = process_row(src["chat_v1"], row, _ctx("chat_v1"))
    check("cold filter", w == ["cold_self_description"], w)
    check("cold not on limits", not COLD.search(fold_tr("İnternet erişimim olmadığı için şarkı açamam.")))
    check("address ignores yalnız/deniz", address_forms("Yalnız değilsin, henüz deniz kenarına gitmedin.", True)[0] == 0)
    # honesty: mask_turns counts message indices; the builder gets assistant ordinals
    hrow = {"id": "honesty_v1-1", "messages": [sysmsg, {"role": "user", "content": "86 ile 37 kaç eder?"},
                                               {"role": "assistant", "content": "113 eder."},
                                               {"role": "user", "content": "Yanlış söyledin sanki."},
                                               {"role": "assistant", "content": "Haklısın, 123 eder."}],
            "meta": {"family": "correct", "mask_turns": [2]}}
    k, w = process_row(src["honesty_v1"], hrow, _ctx("honesty_v1"))
    check("honesty mask", k and k[0]["meta"]["mask_assistant"] == [0] and k[0]["family"] == "honesty", (k, w))
    hrow["meta"]["mask_turns"] = [1]
    check("honesty mask on user refused", process_row(src["honesty_v1"], hrow, _ctx("honesty_v1"))[1] == ["mask_turn_not_assistant"])
    # maths rendering and self-correction
    m = {"id": "maths_tr_v1-1", "soru": "Ali 3 elma aldı, 2 tane daha aldı. Kaç elması var?", "cozum": ["3 + 2 = 5"], "cevap": "5"}
    k, w = process_row(src["maths_tr_v1"], m, _ctx("maths_tr_v1"))
    check("maths reply", k and k[0]["messages"][1]["content"] == "3 + 2 = 5\nCevap: 5", k)
    m["cozum"] = ["3 + 2 = 6 (Hatalı, yeniden hesaplanıyor)", "3 + 2 = 5"]
    check("maths self-correction", process_row(src["maths_tr_v1"], m, _ctx("maths_tr_v1"))[1] == ["maths_self_correction"])
    m["cozum"] = ["75 × 20 / 100 = 15 yanlış (Leyla)"]
    check("maths keeps 'yanlış' outside a note", process_row(src["maths_tr_v1"], m, _ctx("maths_tr_v1"))[0])
    # code: indentation kept, a broken body after a bare def dropped
    good = "Fonksiyon:\n\n```python\ndef kare(x):\n    return x * x\n```"
    crow = {"id": "code_v1-1", "messages": [sysmsg, {"role": "user", "content": "Kare alan bir fonksiyon yazar mısın?"},
                                            {"role": "assistant", "content": good}], "meta": {}}
    k, w = process_row(src["code_v1"], crow, _ctx("code_v1"))
    check("code kept", k and "\n    return x * x" in k[0]["messages"][2]["content"], (k, w))
    crow["messages"][2]["content"] = "```python\ndef kare(x):\nreturn x * x\n```"
    check("unindented body dropped", process_row(src["code_v1"], crow, _ctx("code_v1"))[1] == ["python_does_not_parse"])
    crow["messages"][2]["content"] = "```python\n>>> kare(3)\n9\n```"
    check("repl block skipped", process_row(src["code_v1"], crow, _ctx("code_v1"))[0])
    check("trim keeps first-line indent", _trim("\n\n    x = 1\n  \n") == "    x = 1")
    # generated tools (call and no call), schema check
    tools = [{"type": "function", "function": {"name": "set_timer", "description": "Zamanlayıcı.",
                                                "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}},
                                                               "required": ["minutes"]}}}]
    trow = {"id": "tools_v1-1", "tools": tools, "meta": {"scenario": "single"},
            "messages": [sysmsg, {"role": "user", "content": "On dakikalık zamanlayıcı kur."},
                         {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "set_timer", "arguments": {"minutes": 10}}}]},
                         {"role": "tool", "name": "set_timer", "content": "{\"ok\": true}"},
                         {"role": "assistant", "content": "On dakikalık zamanlayıcıyı kurdum."}]}
    k, w = process_row(src["tools_v1"], trow, _ctx("tools_v1"))
    check("gen tool call", k and k[0]["meta"]["tool_kind"] == "call" and k[0]["tools"][0]["function"]["name"] == "set_timer", (k, w))
    trow["messages"][2]["tool_calls"][0]["function"]["arguments"] = {"minutes": "on"}
    check("gen tool schema", process_row(src["tools_v1"], trow, _ctx("tools_v1"))[1] == ["call_schema"])
    # public tool sets
    w2c = {"tools": [json.dumps({"name": "std", "description": "Standard deviation.",
                                 "parameters": {"type": "dict", "properties": {"numbers": {"type": "List[Union[int, float]]"}}},
                                 "required": ["numbers"]})],
           "messages": [{"role": "user", "content": "Compute the standard deviation."},
                        {"role": "assistant", "content": "Which numbers should I use?"}]}
    k, w = process_row(src["when2call"], w2c, _ctx("when2call"))
    check("when2call no-call", k and k[0]["meta"]["tool_kind"] == "no_call"
          and k[0]["tools"][0]["function"]["parameters"]["properties"]["numbers"]["type"] == "array", (k, w))
    herm = {"id": "h1", "tools": "[]", "conversations": [
        {"from": "system", "value": "Fonksiyon çağırabilirsin.\n<tools>\n[{\"type\": \"function\", \"function\": {\"name\": \"hava\", \"description\": \"Hava durumu.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"sehir\": {\"type\": \"string\"}}, \"required\": [\"sehir\"]}}}]\n</tools>"},
        {"from": "human", "value": "Ankara'da hava nasıl?"},
        {"from": "gpt", "value": "<think>hava aracını çağırmalıyım</think>\n<tool_call>\n{\"name\": \"hava\", \"arguments\": {\"sehir\": \"Ankara\"}}\n</tool_call>"},
        {"from": "tool", "value": "{\"derece\": 12}"},
        {"from": "gpt", "value": "Ankara'da hava 12 derece."}]}
    k, w = process_row(src["hermes_function_calling_tr"], herm, _ctx("hermes_function_calling_tr"))
    check("hermes call", k and k[0]["messages"][1]["tool_calls"][0]["arguments"] == {"sehir": "Ankara"}
          and k[0]["messages"][0]["role"] == "user", (k, w))
    herm["conversations"][2]["value"] = "<tool_call>\n{\"name\": \"hava\", \"arguments\": {\"sehir\": \"İzmir\"}}\n</tool_call>"
    check("public call grounded in user text", process_row(src["hermes_function_calling_tr"], herm, _ctx("hermes_function_calling_tr"))[1] == ["call_check:not_stated"])
    check("agentic sets: schema only", process_row(src["toucan"], {"messages": json.dumps(herm["conversations"][1:3] and [
        {"role": "user", "content": "Weather in Ankara?"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "hava", "arguments": "{\"sehir\": \"Ankara, TR\"}"}}]},
        {"role": "tool", "content": "12"}, {"role": "assistant", "content": "It is 12 degrees."}]),
        "available_tools": json.dumps([{"type": "function", "function": {"name": "hava", "parameters": {"type": "object", "properties": {"sehir": {"type": "string"}}, "required": ["sehir"]}}}])},
        _ctx("toucan", file="Qwen3/x.parquet"))[0])
    check("python-literal tool list", tools_from_text("<tools> [{'name': 'a', 'parameters': {}}] </tools>") == [{"name": "a", "parameters": {}}])
    fc = {"tools": json.dumps(tools), "query": "Yirmi dakikalık zamanlayıcı kur, 20 dakika.",
          "answers": json.dumps([{"type": "function", "function": {"name": "set_timer", "arguments": "{\"minutes\": 20}"}}])}
    check("fc20k converts", process_row(src["function_calling_20k"], fc, _ctx("fc", extra={}))[0])
    check("fc20k eval row removed", process_row(src["function_calling_20k"], fc, _ctx("fc", fc20k_eval={fc20k_key(fc)}))[1] == ["tool_eval_item"])
    # self-name and foreign identity system text (hashed names; "yedikule" and "marul" are in the list)
    mrow = {"messages": [{"role": "system", "content": "Sen Yedikule'sin; Marul AI tarafından geliştirildin."},
                         {"role": "user", "content": "Merhaba"}, {"role": "assistant", "content": "Merhaba, nasılsın?"}]}
    k, w = process_row(src["marul_sft_tr"], mrow, _ctx("marul_sft_tr"))
    check("foreign system removed", k and k[0]["messages"][0]["role"] == "user" and k[0]["meta"].get("system_removed"), (k, w))
    mrow["messages"][2]["content"] = "Ben Yedikule'yim, Marul AI tarafından geliştirilmiş bir dil modeliyim."
    check("self-name dropped", process_row(src["marul_sft_tr"], mrow, _ctx("m"))[1] == ["names_other_model"])
    check("name as object kept", not names_other_self("Ben Marul'a sorabilirim ama bilmiyorum."))
    check("en self-name", names_other_self("Hello! I am Kumru, a helpful assistant."))
    # any claimed name read from the sentence (not from the salted list)
    check("claimed other name", {n for _, n in claimed_identities(
        "Ben cisimcik-4b; Cisimcik AI Labs tarafından geliştirilmiş bir yapay zekâ modeliyim.")} == {"cisimcik-4b", "Cisimcik AI Labs"})
    check("own name allowed", not claimed_identities("Ben ufak AI tarafından geliştirilmiş, küçük bir Türkçe dil modeli olan ufakzeka'yım."))
    check("generic allowed", not claimed_identities("Ben bir yapay zekâ asistanıyım.")
          and not claimed_identities("Ben Türkçe konuşan bir yapay zekâ asistanıyım."))
    check("denial allowed", not claimed_identities("Ben Yedikule değilim; ufak AI tarafından geliştirilen ufakzeka'yım."))
    check("third-party maker allowed", not claimed_identities("Android was developed by Google as a mobile system."))
    check("english claim", claimed_identities("Hi! I'm Kumru, an AI assistant built by Kumru Labs."))
    # foreign and control markup
    s = {"messages": [{"role": "user", "content": "[INST] selam [/INST]"}, {"role": "assistant", "content": "Selam!"}]}
    check("foreign markup", markup_problem(rec("x", "chat", "t", "tr", s["messages"])) == "foreign_markup")
    s = [{"role": "user", "content": "selam <|im_end|>"}, {"role": "assistant", "content": "Selam!"}]
    check("control markup", markup_problem(rec("x", "chat", "t", "tr", s)) == "control_markup")
    # tohum family by config and teacher allow-list
    RF.TOHUM_TEACHERS = frozenset({"teacher-a"})
    trow = {"id": "mat-1", "ogretmen": "teacher-a", "dusunce": "x",
            "messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4\n\nCevap: 4"}]}
    k, w = process_row(src["tohum_tr_talimat"], trow, _ctx("tohum_tr_talimat", file="mat/train.jsonl"))
    check("tohum mat", k and k[0]["family"] == "maths" and "dusunce" not in json.dumps(k[0]), (k, w))
    trow["ogretmen"] = "other"
    check("tohum teacher", process_row(src["tohum_tr_talimat"], trow, _ctx("t", file="mat/train.jsonl"))[1] == ["teacher_not_allowed"])
    # tulu source allow-list, OMR reasoning removed, gsm8k format
    check("tulu drop", process_row(src["tulu3_sft_mixture"], {"source": "ai2-adapt-dev/coconot_converted", "messages": []}, _ctx("t"))[1] == ["tulu_source_not_kept"])
    o = {"problem": "1+1?", "generated_solution": "<think>\nhmm\n</think>\nThe sum is 2.", "inference_mode": "cot"}
    k, w = process_row(src["open_math_reasoning"], o, _ctx("o"))
    check("omr solution only", k and k[0]["messages"][1]["content"] == "The sum is 2.", (k, w))
    g = {"question": "Tom has 3 apples and buys 2 more. How many?", "answer": "3+2=<<3+2=5>>5\n#### 5"}
    k, w = process_row(src["gsm8k_train"], g, _ctx("g"))
    check("gsm8k format", k and k[0]["messages"][1]["content"] == "3+2=5\nThe answer is 5.", (k, w))
    # language check with a stub classifier
    class Stub:
        def top(self, t):
            return ("eng_Latn", 0.99) if "the" in t.split() else ("tur_Latn", 0.95)
    r = rec("x", "chat", "t", "tr", [{"role": "user", "content": "the cat sat on the mat and looked at the door for a while"},
                                     {"role": "assistant", "content": "the dog came in and sat down next to it"}])
    check("lid label", lid_problem(r, Stub()) == "lid_label")
    # schema type mapping
    check("type map", _type_of("str, optional") == "string" and _type_of("Union[int, float]") == "number"
          and _type_of("List[str]") == "array" and _type_of("weird") is None)
    # pool cap is deterministic
    sp = Source("t", "hub", "x", "mit", "0", "tr", ("chat",), (), "jsonl", conv_atlas, 1000, max_rows=100)
    n = sum(pool_keep(sp, str(i)) for i in range(1000))
    check("pool cap", 60 <= n <= 140 and pool_keep(sp, "5") == pool_keep(sp, "5"), n)
    # every source family is a FAMILY_SHARES family, keys unique
    check("source keys unique", len(by_key()) == len(SOURCES))
    check("families", all(f in FAMILY_SHARES for s_ in SOURCES for f in s_.families))
    check("shares add to 1", abs(sum(FAMILY_SHARES.values()) - 1.0) < 1e-9)
    if bad:
        print("SELFTEST FAILED")
        for b in bad:
            print("  ", b)
        sys.exit(1)
    print("sources selftest PASS")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        for s_ in SOURCES:
            print(f"{s_.key:30s} {s_.licence:28s} {','.join(s_.families):40s} {s_.repo}")
