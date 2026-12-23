"""Converters from the added tool-calling sets into the one chat template, with the checks every training call passes.

Sources: `nvidia/When2Call` (`train_sft`; `train_pref` gives prompts to preference tuning only),
`nvidia/Nemotron-SFT-Agentic-v4` (`tool_calling` part, reasoning dropped) and
`Agent-Ark/Toucan-1.5M` (`Qwen3` and `OSS` configs). Pure functions on one row each. The field
names come from the dataset cards as read on 2026-11-23; the ones the cards do not show are
assumptions, confirmed by the column
preflight before any row is converted.

Every converted conversation is checked: each call validates against its declared schema,
every required argument value is stated in, or derivable by rule from, the user turns (a number
in either notation, or the text itself), and no function name, schema hash or held-out domain of
the function-calling check appears. A row that fails is dropped with its reason, never
repaired.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from ..chat import schema as S
from ..chat.template import THINK_TAGS, TemplateError, normalize_call, normalize_messages, normalize_tool, parse_reply
from ..data.build.rowfilters import toucan_config_allowed

# Field names. Confirmed on the cards: When2Call `tools`, `messages` (train_sft and train_pref),
# `chosen_response`, `rejected_response` (train_pref); Toucan `messages`, `available_tools`,
# `subset_name` (strings); Agentic-v4 `reasoning_content` on assistant messages.
# Assumed: every other key below.
W2C_TOOLS, W2C_MESSAGES = "tools", "messages"
AGV4_TOOLS, AGV4_MESSAGES, AGV4_REASONING = "tools", "messages", "reasoning_content"
TOUCAN_MESSAGES, TOUCAN_TOOLS, TOUCAN_SUBSET = "messages", "available_tools", "subset_name"
W2C_CALL_RE = re.compile(r"<TOOLCALL>(.*?)</TOOLCALL>", re.S)        # assumed When2Call call markup
_THINK_RE = re.compile(re.escape(THINK_TAGS[0]) + r".*?" + re.escape(THINK_TAGS[1]), re.S)


class Dropped(ValueError):
    pass


@dataclass
class ToolConversation:
    source: str
    messages: list[dict]
    tools: list[dict]
    kind: str                          # "call" or "no_call" (no assistant turn calls)
    schema_hashes: list[str] = field(default_factory=list)


def _jsonish(v):
    return json.loads(v) if isinstance(v, str) else v


def _calls_from_content(content: str) -> tuple[str, list[dict]]:
    """Calls written inside assistant text: When2Call's `<TOOLCALL>[...]</TOOLCALL>` list
    (assumed) or our own `<tool_call>` blocks."""
    calls: list[dict] = []
    for m in W2C_CALL_RE.finditer(content):      # every block, not only the first
        payload = json.loads(m.group(1))
        calls += [normalize_call(c) for c in (payload if isinstance(payload, list) else [payload])]
    content = W2C_CALL_RE.sub("", content)
    if "<TOOLCALL>" in content or "</TOOLCALL>" in content:
        raise Dropped("unclosed <TOOLCALL> block")
    if "<tool_call>" in content:
        p = parse_reply(content)
        if p.errors:
            raise Dropped(f"unparseable call in text: {p.errors[0]}")
        calls += p.tool_calls
        content = p.content
    return content.strip(), calls


def _assistant(m: dict) -> dict:
    content = m.get("content") or ""
    if isinstance(content, list):          # content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    content = _THINK_RE.sub("", content).strip()   # no thinking text in training
    calls = [normalize_call(c) for c in (m.get("tool_calls") or [])]
    if m.get("function_call"):
        calls.append(normalize_call(m["function_call"]))
    content, more = _calls_from_content(content)
    return {"role": "assistant", "content": content, "tool_calls": calls + more}


def _convert_messages(raw: list[dict], drop_system_with_tools: bool = False) -> list[dict]:
    out = []
    for m in raw:
        role = m.get("role")
        if role == "system":
            text = m.get("content") or ""
            if drop_system_with_tools and ("<tools>" in text or "tool_declare" in text):
                continue                   # the tool list comes from the declared tools instead
            out.append({"role": "system", "content": text})
        elif role == "user":
            out.append({"role": "user", "content": m.get("content") or ""})
        elif role == "assistant":
            a = _assistant(m)
            if a["content"] or a["tool_calls"]:
                out.append(a)
        elif role in ("tool", "function", "ipython"):
            c = m.get("content")
            out.append({"role": "tool", "content": c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)})
        else:
            raise Dropped(f"unknown role {role!r}")
    return out


def _finish(source: str, messages: list[dict], tools_raw: Iterable) -> ToolConversation:
    try:
        tools = [normalize_tool(t) for t in tools_raw]
        msgs = normalize_messages(messages)
    except (TemplateError, json.JSONDecodeError) as e:
        raise Dropped(str(e)) from e
    if not tools:
        raise Dropped("no tools declared")
    if not any(m["role"] == "assistant" for m in msgs):
        raise Dropped("no assistant turn")
    kind = "call" if any(m.get("tool_calls") for m in msgs if m["role"] == "assistant") else "no_call"
    return ToolConversation(source, msgs, tools, kind, [S.schema_hash(t["function"]) for t in tools])


def from_when2call(row: dict) -> ToolConversation:
    """When2Call `train_sft`: `tools` (a sequence of JSON strings or objects) and `messages`."""
    tools = [_jsonish(t) for t in row[W2C_TOOLS]]
    return _finish("when2call", _convert_messages(_jsonish(row[W2C_MESSAGES])), tools)


def when2call_pref_prompt(row: dict) -> dict:
    """When2Call `train_pref` for preference tuning: the conversation before the reply and its tools, never the
    stored `chosen_response` or `rejected_response` (prompts only)."""
    msgs = _convert_messages(_jsonish(row[W2C_MESSAGES]))
    while msgs and msgs[-1]["role"] == "assistant":
        msgs.pop()
    if not msgs or msgs[-1]["role"] not in ("user", "tool"):
        raise Dropped("no prompt before the reply")
    return {"prompt_messages": normalize_messages(msgs),
            "tools": [normalize_tool(_jsonish(t)) for t in row[W2C_TOOLS]]}


def from_agentic_v4(row: dict) -> ToolConversation:
    """Nemotron-SFT-Agentic-v4 `tool_calling`: chat-API style `messages` (assistant `tool_calls`
    with JSON-string arguments, role `tool` results) and `tools`; `reasoning_content` dropped."""
    msgs = []
    for m in _jsonish(row[AGV4_MESSAGES]):
        m = {k: v for k, v in m.items() if k != AGV4_REASONING}
        msgs.append(m)
    return _finish("nemotron_sft_agentic_v4", _convert_messages(msgs), _jsonish(row[AGV4_TOOLS]))


def from_toucan(row: dict, config: str) -> ToolConversation:
    """Toucan-1.5M `Qwen3` or `OSS`: `messages` and `available_tools` are JSON strings; the system
    message that repeats the tool list in the generator's own markup is dropped."""
    if not toucan_config_allowed(config):
        raise Dropped(f"Toucan config {config!r} is not allowed")
    msgs = _convert_messages(_jsonish(row[TOUCAN_MESSAGES]), drop_system_with_tools=True)
    return _finish("toucan_1_5m", msgs, _jsonish(row[TOUCAN_TOOLS]))


# ---- checks ---------------------------------------------------------------------------------------

def _user_text(messages: list[dict]) -> str:
    return "\n".join(m["content"] for m in messages if m["role"] in ("user", "system"))


def _grounded(value, user_text: str) -> bool:
    """A required argument value stated in, or derivable by rule from, the user turns: strings by
    Turkish-folded containment, numbers by exact value against any number written there, and
    containers element by element."""
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        target = S.normalize_value(value)
        # a number followed by sentence punctuation ("47." or "1.250,") is still the number stated
        return any(S.parse_number(tok.rstrip(".,")) == target for tok in re.findall(r"[+-]?\d[\d.,]*", user_text))
    if isinstance(value, str):
        n = S.parse_number(value)
        if n is not None:
            return _grounded(float(n) if n.denominator != 1 else int(n), user_text)
        return S.fold_contains(value, user_text)
    if isinstance(value, list):
        return all(_grounded(v, user_text) for v in value)
    if isinstance(value, dict):
        return all(_grounded(v, user_text) for v in value.values())
    return False


def call_problems(conv: ToolConversation) -> list[str]:
    bad = []
    seen_user = []
    for m in conv.messages:
        if m["role"] in ("user", "system"):
            seen_user.append(m)
        if m["role"] != "assistant":
            continue
        for c in m.get("tool_calls", []):
            errs = S.validate_call(c, conv.tools)
            if errs:
                bad.append(f"{c['name']}: {errs[0]}")
                continue
            fn = {t["function"]["name"]: t["function"] for t in conv.tools}[c["name"]]
            text = _user_text(seen_user)
            for r in (fn.get("parameters") or {}).get("required", []):
                if not _grounded(c["arguments"].get(r), text):
                    bad.append(f"{c['name']}: required {r!r} not stated in the user turns")
    return bad


@dataclass
class HeldOut:
    """The function-calling check's identifiers (written and hashed before approval)."""
    function_names: frozenset = frozenset()
    schema_hashes: frozenset = frozenset()
    domains: frozenset = frozenset()


def heldout_problems(conv: ToolConversation, held: HeldOut, domain_of=None) -> list[str]:
    bad = []
    for t, h in zip(conv.tools, conv.schema_hashes):
        name = t["function"]["name"]
        if name in held.function_names:
            bad.append(f"held-out function name {name!r}")
        if h in held.schema_hashes:
            bad.append(f"held-out schema {name!r}")
        if domain_of is not None and domain_of(t["function"]) in held.domains:
            bad.append(f"held-out domain of {name!r}")
    return bad


def convert_all(rows: Iterable[dict], converter, held: HeldOut, domain_of=None) -> tuple[list[ToolConversation], dict]:
    """Converts and checks rows; returns the kept conversations and counts by reason, with the
    row count asserted (read = kept + every drop)."""
    kept, reasons, n = [], {}, 0
    for row in rows:
        n += 1
        try:
            conv = converter(row)
        except (Dropped, TemplateError, KeyError, json.JSONDecodeError) as e:
            reasons[f"convert: {type(e).__name__}"] = reasons.get(f"convert: {type(e).__name__}", 0) + 1
            continue
        probs = call_problems(conv) + heldout_problems(conv, held, domain_of)
        if probs:
            key = probs[0].split(": ", 1)[-1].split(" '")[0]
            reasons[key] = reasons.get(key, 0) + 1
            continue
        kept.append(conv)
    if len(kept) + sum(reasons.values()) != n:
        raise AssertionError("row count does not add up")
    return kept, {"read": n, "kept": len(kept), "dropped": reasons}
