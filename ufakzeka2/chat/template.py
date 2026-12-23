"""The one chat template and tool-call format of ufakzeka-2.

`chat_template.jinja` beside this file is the single source: the data build, the SFT, DPO and
GRPO drivers, the evaluation harness and every exporter (HF `chat_template.jinja`, GGUF
`tokenizer.chat_template`, transformers.js) read it through this module, so the training renderer
and the shipped template are the same text. Format:

    <|im_start|>system\n{system}[tools block]<|im_end|>\n
    <|im_start|>user\n{text}<|im_end|>\n
    <|im_start|>assistant\n{text}[\n]<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call><|im_end|>\n
    <|im_start|>user\n<tool_response>\n{result}\n</tool_response><|im_end|>\n

`<think>` and `</think>` are never emitted. The template is rendered with the
environment transformers uses: `tojson` without ASCII escaping and with Python's default
separators, and the `{% generation %}` block, which here marks the assistant spans that take
loss (assistant text, tool calls and the closing `<|im_end|>`; tool responses are user-side and
masked).

Control markup in untrusted fields. User text, tool definitions, tool results and call arguments
can never produce the template's role or tool markup: a tool definition (every key and string of the
function object) and a call (its name, every argument key and string value) holding any `<|...|>`
form, a tool tag (`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`), `<tools>`,
`</tools>` or a think tag is refused, matched after folding case the Turkish way and the English way
(`I`, `İ` and `ı` all read as `i`); assistant text holding any of them is refused (a call is written
only from `tool_calls`); system text holding a tool tag or the tools block markup is refused; user and
tool-result text keeps such strings as text, and `render(..., untrusted_text=True)`, the evaluation prompts'
path, refuses them. `parse_reply` reports stray markup in a reply (a tool response, a turn marker, the tools
block, a lone closing tag).

Serving. The shipped template itself makes every untrusted field inert, because llama-server and
transformers tokenise the rendered prompt with special strings parsed: a `replace` chain (`inert` here)
puts a word joiner after the `<` of every exact special token and template tag (whole strings only, so
ordinary text such as `<tooltip>` or `a <|> b` is never changed) in the system, user, assistant and tool text,
in the tool definitions' JSON, in call names and in call arguments, string or object. Training renders through the same file, so `encode` gives the ids that a special-parsing tokenizer
gives on the rendered text. What the template cannot do: check that string arguments are JSON (neither
engine parses JSON in a template), refuse a tool definition (only `raise_exception`, which stops the whole
request), or protect a prompt sent to a raw completion endpoint, which never passes through it.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from ..tokenizer.train import EOS_TOKEN, NAMED_SPECIALS, NON_SPECIAL_ADDED, SPECIALS

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOL_CALL_OPEN, TOOL_CALL_CLOSE = "<tool_call>", "</tool_call>"
TOOL_RESP_OPEN, TOOL_RESP_CLOSE = "<tool_response>", "</tool_response>"
THINK_TAGS = ("<think>", "</think>")
ROLES = ("system", "user", "assistant", "tool")

TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "chat_template.jinja")
# Markup the template itself writes; the agreement check holds it against the tokenizer list.
TEMPLATE_SPECIALS = (IM_START, IM_END)
TEMPLATE_ADDED = (TOOL_CALL_OPEN, TOOL_CALL_CLOSE, TOOL_RESP_OPEN, TOOL_RESP_CLOSE)

_GEN_OPEN, _GEN_CLOSE = "\x1e", "\x1f"   # private markers around assistant spans while tracking


def template_text() -> str:
    with open(TEMPLATE_PATH, encoding="utf-8") as f:
        return f.read()


# The default system text; a test pins it.
SETTLED_DEFAULT_SYSTEM = "Sen ufakzeka'sın, ufak AI tarafından geliştirilmiş Türkçe bir asistansın."
# The tools block is markup only: the system
# text, then "\n\n<tools>", one JSON line per tool, "\n</tools>", and nothing else; no sentence in any language.
# The English and Turkish preamble texts and their switch are gone; a test fails if preamble prose reappears in
# any file, the template included, and `tools_block_problems` checks a rendered system turn.
TOOLS_OPEN, TOOLS_CLOSE = "<tools>", "</tools>"


def tools_block_problems(rendered: str, system_text: str, tools: list) -> list[str]:
    """What a rendered conversation's system turn holds beyond the markup-only tools block: it must be
    exactly `<|im_start|>system\n` + system text + `\n\n<tools>` + the tool JSON lines + `\n</tools><|im_end|>`."""
    lines = "".join("\n" + _tojson(normalize_tool(t)) for t in tools)
    want = f"{IM_START}system\n{system_text}\n\n{TOOLS_OPEN}{lines}\n{TOOLS_CLOSE}{IM_END}\n"
    return [] if rendered.startswith(want) else [f"system turn is not the markup-only tools block: {rendered[:200]!r}"]


def render_text(text: str, messages: list[dict], tools: list | None = None, add_generation_prompt: bool = False) -> str:
    """Render a given template text with the same environment as `render`."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_GenerationExt],
                                        undefined=jinja2.Undefined)
    env.ufz_track = False
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    t = [normalize_tool(x) for x in tools] if tools else None
    return env.from_string(text).render(messages=normalize_messages(messages), tools=t,
                                        add_generation_prompt=add_generation_prompt)


def default_system_text() -> str:
    m = re.search(r'set default_system = "([^"]*)"', template_text())
    if not m:
        raise RuntimeError("chat template has no default system text")
    return m.group(1)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # transformers' chat-template tojson: no HTML escaping, no ASCII escaping.
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def _raise_exception(message: str):
    """transformers' `raise_exception` global, which the template calls on a late system message."""
    raise TemplateError(message)


class _GenerationExt(Extension):
    """`{% generation %}...{% endgeneration %}` as transformers implements it: a pass-through
    that, while tracking, brackets its output so the assistant spans can be recovered."""
    tags = {"generation"}

    def __init__(self, environment):
        super().__init__(environment)
        environment.extend(ufz_track=False)

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_wrap"), [], [], body).set_lineno(lineno)

    def _wrap(self, caller):
        out = caller()
        return _GEN_OPEN + out + _GEN_CLOSE if self.environment.ufz_track else out


@lru_cache(maxsize=2)
def _compiled(track: bool):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_GenerationExt],
                                        undefined=jinja2.Undefined)
    env.ufz_track = track
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    return env.from_string(template_text())


# ---- normalisation --------------------------------------------------------------------------------

class TemplateError(ValueError):
    pass


# Control markup after Turkish and English case folding every `<|...|>` form (the named specials and
# the reserved ids), the tool tags, the tools block and the think tags.
_CONTROL_RE = re.compile(r"<\|[^<>|\s]{1,64}\|>|</?(?:tool_call|tool_response|tools|think)>")
_STRUCTURE_RE = re.compile(r"</?(?:tool_call|tool_response|tools)>")


def _fold_i(text: str) -> str:
    """Case folding that reads `I`, `İ`, `ı` and `i` alike (both languages' casing), one character for one."""
    return text.replace("İ", "i").replace("I", "i").replace("ı", "i").lower()


def control_markup(text: str, pattern=_CONTROL_RE) -> list[str]:
    """The control markup a text holds, in any casing (dotted and dotless i included)."""
    if not isinstance(text, str):
        return []
    folded = _fold_i(text)
    return [text[m.start():m.end()] for m in pattern.finditer(folded)] + (
        ["reserved control character"] if any(c in text for c in (_GEN_OPEN, _GEN_CLOSE, "\ue000", "\ue001")) else [])


def _strings(obj, path="$"):
    """Every key and string value inside a JSON-like object, with its path."""
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{path}.<key>", str(k)
            yield from _strings(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")


def _refuse_markup(obj, what: str) -> None:
    for path, text in _strings(obj):
        found = control_markup(text)
        if found:
            raise TemplateError(f"{what} {path} holds control markup {found[0]!r}")


def normalize_tool(tool: dict | str) -> dict:
    """A declared tool in the canonical form {"type": "function", "function": {name,
    description, parameters}}; accepts the bare function object and JSON strings."""
    if isinstance(tool, str):
        tool = json.loads(tool)
    fn = tool.get("function", tool) if isinstance(tool, dict) else None
    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
        raise TemplateError(f"tool without a name: {tool!r}")
    out = {"name": fn["name"], "description": fn.get("description", "")}
    params = fn.get("parameters", {"type": "object", "properties": {}})
    if isinstance(params, str):
        params = json.loads(params)
    out["parameters"] = params
    _refuse_markup(out, "tool definition")
    return {"type": "function", "function": out}


def normalize_call(call: dict) -> dict:
    """A tool call as {"name": str, "arguments": dict}; accepts the `function` wrapper shape and string
    arguments."""
    fn = call.get("function", call)
    name, args = fn.get("name"), fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as e:
            raise TemplateError(f"call arguments are not JSON: {args!r}") from e
    if not isinstance(name, str) or not name or not isinstance(args, dict):
        raise TemplateError(f"malformed tool call: {call!r}")
    _refuse_markup({"name": name, "arguments": args}, "tool call")
    return {"name": name, "arguments": args}


def normalize_messages(messages: list[dict]) -> list[dict]:
    out = []
    for i, m in enumerate(messages):
        role = m.get("role")
        if role not in ROLES:
            raise TemplateError(f"message {i}: unknown role {role!r}")
        if role == "system" and i != 0:
            raise TemplateError("a system message is allowed only first")
        content = m.get("content") or ""
        if not isinstance(content, str):
            raise TemplateError(f"message {i}: content must be text")
        if _GEN_OPEN in content or _GEN_CLOSE in content:
            raise TemplateError(f"message {i}: content holds a reserved control character")
        for tag in THINK_TAGS:
            if tag in content and role == "assistant":
                raise TemplateError(f"message {i}: assistant text carries {tag} (no thinking text in any target)")
        if role == "assistant" and control_markup(content):
            raise TemplateError(f"message {i}: assistant text holds control markup {control_markup(content)[0]!r}; "
                                "calls go in tool_calls")
        if role == "system" and control_markup(content, _STRUCTURE_RE):
            raise TemplateError(f"message {i}: system text holds tool markup {control_markup(content, _STRUCTURE_RE)[0]!r}")
        nm = {"role": role, "content": content}
        if role == "assistant":
            calls = [normalize_call(c) for c in (m.get("tool_calls") or [])]
            if not content and not calls:
                raise TemplateError(f"message {i}: empty assistant turn")
            nm["tool_calls"] = calls
        elif m.get("tool_calls"):
            raise TemplateError(f"message {i}: tool calls outside an assistant turn")
        out.append(nm)
    return out


# ---- rendering -----------------------------------------------------------------------------------

def render(messages: list[dict], tools: list | None = None, add_generation_prompt: bool = False,
           untrusted_text: bool = False) -> str:
    """The rendered conversation. With `untrusted_text` (the evaluation prompts sent to a tokenizer that
    parses special strings) any control markup in any message text is refused."""
    msgs = normalize_messages(messages)
    if untrusted_text:
        for i, m in enumerate(msgs):
            if control_markup(m["content"]):
                raise TemplateError(f"message {i}: text holds control markup {control_markup(m['content'])[0]!r}")
    t = [normalize_tool(x) for x in tools] if tools else None
    return _compiled(False).render(messages=msgs, tools=t, add_generation_prompt=add_generation_prompt)


def serving_render(messages: list[dict], tools: list | None = None, add_generation_prompt: bool = False) -> str:
    """The shipped template on raw inputs, as llama-server or transformers renders them for a client: no
    normalisation and no refusal, only what the template itself does."""
    return _compiled(False).render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)


SPECIAL_STRINGS = tuple(sorted(set(SPECIALS) | set(NON_SPECIAL_ADDED), key=len, reverse=True))


def control_counts(rendered: str) -> dict[str, int]:
    """How many times each special or added token string occurs in a rendered prompt: what a tokenizer that
    parses special strings turns into control ids (the tokenizer has no normaliser, so only exact strings
    form them)."""
    out: dict[str, int] = {}
    pat = re.compile("|".join(re.escape(x) for x in SPECIAL_STRINGS))
    for m in pat.finditer(rendered):
        out[m.group(0)] = out.get(m.group(0), 0) + 1
    return out


def render_segments(messages: list[dict], tools: list | None = None,
                    add_generation_prompt: bool = False) -> list[tuple[str, bool]]:
    """The rendered conversation as (text, takes_loss) pieces whose concatenation is `render`."""
    msgs = normalize_messages(messages)
    t = [normalize_tool(x) for x in tools] if tools else None
    s = _compiled(True).render(messages=msgs, tools=t, add_generation_prompt=add_generation_prompt)
    out, pos = [], 0
    while pos < len(s):
        a = s.find(_GEN_OPEN, pos)
        if a < 0:
            out.append((s[pos:], False))
            break
        if a > pos:
            out.append((s[pos:a], False))
        b = s.find(_GEN_CLOSE, a)
        out.append((s[a + 1:b], True))
        pos = b + 1
    return [(x, y) for x, y in out if x]


# ---- tokenisation for training -------------------------------------------------------------------

_SPECIAL_SET = frozenset(x for x in SPECIALS if x not in NON_SPECIAL_ADDED)
WORD_JOINER = "\u2060"
# What the template neutralises in every untrusted field: the EXACT control strings only, each special
# token of the tokenizer and each tag of the template, longest first; a word joiner goes after the `<` (after the
# `</` of a closing tag). broke every `<|`, `<tool`, `</tool`, `<think` and `</think` prefix, which
# changed ordinary text (`<tooltip>`, `<thinking>`, `a <|> b`, `f <| x`), assistant targets included.
INERT_STRINGS = tuple(sorted(set(SPECIALS) | set(NON_SPECIAL_ADDED) | {"<tools>", "</tools>"},
                             key=lambda x: (-len(x), x)))


def _inert_one(x: str) -> str:
    k = 2 if x.startswith("</") else 1
    return x[:k] + WORD_JOINER + x[k:]


INERT_PAIRS = tuple((x, _inert_one(x)) for x in INERT_STRINGS)


def inert(text: str) -> str:
    """The template's loop over its `inert` list in Python, for tests and the card's statement of what is
    neutralised: exact control strings only, in the template's order."""
    for a, b in INERT_PAIRS:
        text = text.replace(a, b)
    return text


def template_inert_pairs() -> tuple:
    """The `inert` list the shipped template holds (a test holds it equal to `INERT_PAIRS`)."""
    m = re.search(r"\{%- set inert = (\[.*?\]\]) -%\}", template_text())
    return tuple(tuple(x) for x in json.loads(m.group(1).replace("'", '"'))) if m else ()


def encode(tokenizer, messages: list[dict], tools: list | None = None,
           add_generation_prompt: bool = False) -> tuple[list[int], list[int]]:
    """Token ids and the loss mask (1 on assistant spans). The template's markup is encoded as its ids; the
    template's `replace` chain has already made every untrusted field inert, so the ids equal those of a
    tokenizer that parses special strings on the rendered text (llama-server, transformers), and training sees
    the same tokens as serving. `<|im_start|>` typed as text arrives as `<`, a word joiner, `|im_start|>`."""
    split = re.compile("(" + "|".join(re.escape(x) for x in sorted(_SPECIAL_SET | set(TEMPLATE_ADDED), key=len,
                                                                   reverse=True)) + ")")
    ids: list[int] = []
    mask: list[int] = []
    old = tokenizer.encode_special_tokens
    tokenizer.encode_special_tokens = True
    try:
        for seg, loss in render_segments(messages, tools, add_generation_prompt):
            for part in split.split(seg):
                if not part:
                    continue
                if part in _SPECIAL_SET or part in TEMPLATE_ADDED:
                    tid = tokenizer.token_to_id(part)
                    if tid is None:
                        raise TemplateError(f"tokenizer lacks {part}")
                    new = [tid]
                else:
                    new = tokenizer.encode(part, add_special_tokens=False).ids
                ids += new
                mask += [int(loss)] * len(new)
    finally:
        tokenizer.encode_special_tokens = old
    return ids, mask


def agreement_problems(named=NAMED_SPECIALS, non_special=NON_SPECIAL_ADDED, specials=SPECIALS) -> list[str]:
    """The tokenizer special-token list and the template agree: every markup string the template
    writes is a named special, the four tool tags are added tokens with `special: false`, the
    turn markers are special, `<think>` is reserved and never written, and the end-of-turn
    and end-of-text tokens exist."""
    text = re.sub(r"\{#.*?#\}", "", template_text(), flags=re.S)   # comments are not output
    text = re.sub(r"\{%- set inert = \[.*?\]\] -%\}", "", text)       # the strings it neutralises, not output
    bad = []
    for t in TEMPLATE_SPECIALS + TEMPLATE_ADDED:
        if t not in named:
            bad.append(f"{t} written by the template but not a named special")
    for t in TEMPLATE_ADDED:
        if t not in non_special:
            bad.append(f"{t} must be an added token with special: false")
    for t in TEMPLATE_SPECIALS:
        if t in non_special:
            bad.append(f"{t} must be special")
    for t in THINK_TAGS:
        if t not in named:
            bad.append(f"{t} must stay reserved")
        if t in text:
            bad.append(f"the template writes {t}")
    for t in re.findall(r"<\|[a-z_0-9]+\|>|</?[a-z_]+>", text):
        if t in (TOOLS_OPEN, TOOLS_CLOSE):
            continue          # plain text of the markup-only tools block, not tokens
        if t not in specials:
            bad.append(f"{t} in the template is not in the tokenizer list")
    if EOS_TOKEN not in named or IM_END not in named:
        bad.append("end tokens missing")
    return bad


# ---- parsing (free generation) ------------------------------------

@dataclass
class ParsedReply:
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)   # one entry per invalid call block
    raw_calls: list[str] = field(default_factory=list)

    @property
    def has_call_attempt(self) -> bool:
        return bool(self.tool_calls or self.errors)


_CALL_RE = re.compile(re.escape(TOOL_CALL_OPEN) + r"(.*?)" + re.escape(TOOL_CALL_CLOSE), re.S)


def parse_reply(text: str) -> ParsedReply:
    """Parses an assistant reply or a raw completion (no grammar): text up to the first
    `<|im_end|>` or `<|endoftext|>`, every `<tool_call>` block decoded as one JSON object with
    a string `name` and an object `arguments`."""
    for stop in (IM_END, EOS_TOKEN):
        k = text.find(stop)
        if k >= 0:
            text = text[:k]
    calls, errors, raws = [], [], []
    for m in _CALL_RE.finditer(text):
        raw = m.group(1).strip()
        raws.append(raw)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            errors.append(f"not JSON: {raw[:80]!r}")
            continue
        if not isinstance(obj, dict) or set(obj) - {"name", "arguments"}:
            errors.append(f"not a call object: {raw[:80]!r}")
            continue
        try:
            calls.append(normalize_call(obj))
        except TemplateError as e:
            errors.append(str(e))
    rest = _CALL_RE.sub("", text)
    if TOOL_CALL_OPEN in rest:
        errors.append("unclosed <tool_call>")
        rest = rest[:rest.find(TOOL_CALL_OPEN)]
    for stray in (TOOL_CALL_CLOSE, TOOL_RESP_OPEN, TOOL_RESP_CLOSE, IM_START, TOOLS_OPEN, TOOLS_CLOSE):
        if stray in rest:                 # markup no reply may hold outside a call block
            errors.append(f"stray markup {stray}")
    return ParsedReply(content=rest.strip(), tool_calls=calls, errors=errors, raw_calls=raws)


def tool_call_text(name: str, arguments: dict[str, Any]) -> str:
    """One call exactly as the template writes it."""
    return (TOOL_CALL_OPEN + '\n{"name": ' + _tojson(name) + ', "arguments": ' + _tojson(arguments)
            + "}\n" + TOOL_CALL_CLOSE)
