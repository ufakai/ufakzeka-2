"""Tool schemas: validation of a call against its declared JSON schema, the schema hash, and the
argument comparison of mark (ii) of the function-calling check of the final evaluation.

The training venv pins no JSON-schema library, so the subset the argument types of the tool-calling data need is
written here (string, enumeration, integer and number, date,
nested object, array, optional arguments): `type` (one or a list), `enum`, `properties`,
`required`, `additionalProperties: false`, `items`, `format: date` (YYYY-MM-DD). Keywords outside
the subset are reported, never ignored silently.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import unicodedata
from fractions import Fraction
from typing import Any

KNOWN = {"type", "enum", "properties", "required", "additionalProperties", "items", "format", "description",
         "title", "default", "examples"}
TYPES = {"string", "integer", "number", "boolean", "array", "object", "null"}


def schema_hash(function: dict) -> str:
    """sha256 over the canonical JSON of {name, parameters} (the description does not change
    what a call must look like, so a reworded description keeps its hash)."""
    canon = json.dumps({"name": function["name"], "parameters": function.get("parameters", {})},
                       sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _is_type(v: Any, t: str) -> bool:
    if t == "string":
        return isinstance(v, str)
    if t == "integer":
        # a JSON integer only: 3.0 is a number, not an integer, for schema validity (mark (i)); the value
        # comparison of mark (ii) still reads 3.0 as 3 (`normalize_value`)
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "boolean":
        return isinstance(v, bool)
    if t == "array":
        return isinstance(v, list)
    if t == "object":
        return isinstance(v, dict)
    if t == "null":
        return v is None
    return False


def validate(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Problems of `value` against `schema` (empty list: valid)."""
    if not isinstance(schema, dict):
        return [f"{path}: schema is not an object"]
    errs = [f"{path}: unsupported schema keyword {k!r}" for k in schema if k not in KNOWN]
    types = schema.get("type")
    if types is not None:
        tl = [types] if isinstance(types, str) else list(types)
        unknown = [t for t in tl if t not in TYPES]
        if unknown:
            return errs + [f"{path}: unknown type {unknown}"]
        if not any(_is_type(value, t) for t in tl):
            return errs + [f"{path}: expected {'/'.join(tl)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} not in enum")
    if schema.get("format") == "date" and isinstance(value, str):
        try:
            _dt.date.fromisoformat(value)
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise ValueError
        except ValueError:
            errs.append(f"{path}: {value!r} is not a YYYY-MM-DD date")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for r in schema.get("required", []):
            if r not in value:
                errs.append(f"{path}: missing required {r!r}")
        for k, v in value.items():
            if k in props:
                errs += validate(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected argument {k!r}")
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            errs += validate(v, schema["items"], f"{path}[{i}]")
    return errs


def validate_call(call: dict, tools: list[dict]) -> list[str]:
    """A parsed call {"name", "arguments"} against the declared tools (canonical form)."""
    by_name = {t["function"]["name"]: t["function"] for t in tools}
    fn = by_name.get(call.get("name"))
    if fn is None:
        return [f"call to undeclared function {call.get('name')!r}"]
    params = fn.get("parameters") or {"type": "object", "properties": {}}
    return validate(call.get("arguments", {}), params)


# ---- argument normalisation (mark (ii)) ----------------------------------------------------------

_TR_NUM = re.compile(r"^[+-]?\d{1,3}(\.\d{3})+(,\d+)?$|^[+-]?\d+,\d+$")
_PROG_NUM = re.compile(r"^[+-]?\d+(\.\d+)?$")


def parse_number(s: str) -> Fraction | None:
    """A number written in Turkish notation (thousands '.', decimal ',') or programming notation,
    as an exact Fraction; None if it is neither. '1.250' reads as 1250 (Turkish thousands) and
    '1.25' as 1.25 (programming), the parser's rule."""
    t = s.strip().replace(" ", "").replace(" ", "")
    if not t:
        return None
    if _TR_NUM.match(t):
        return Fraction(t.replace(".", "").replace(",", "."))
    if _PROG_NUM.match(t):
        return Fraction(t)
    return None


def _fold(s: str) -> str:
    """The Turkish case fold (I to ı, İ to i), NFC, whitespace collapsed."""
    s = unicodedata.normalize("NFC", s).replace("I", "ı").replace("İ", "i").lower()
    return re.sub(r"\s+", " ", s).strip()


def _fold_en(s: str) -> str:
    """The English case fold (I to i; İ to i, never i plus a combining dot), NFC, whitespace collapsed."""
    s = unicodedata.normalize("NFC", s).replace("İ", "i").lower()
    return re.sub(r"\s+", " ", s).strip()


class Folded:
    """A string compared under either case fold: equal when the Turkish folds or the English folds agree, so
    an English enumeration value such as "IBAN" equals "iban" while Turkish casing still reads "İSTANBUL" as
    "istanbul"."""
    __slots__ = ("tr", "en", "enum")

    def __init__(self, s: str, enum: bool = False):
        self.tr, self.en, self.enum = _fold(s), _fold_en(s), enum

    def __eq__(self, other) -> bool:
        return isinstance(other, Folded) and self.enum == other.enum and (self.tr == other.tr or self.en == other.en)

    def __hash__(self) -> int:
        return hash((self.enum, self.tr.replace("ı", "i")))

    def __repr__(self) -> str:
        return f"Folded({self.tr!r}{', enum' if self.enum else ''})"


def fold_contains(needle: str, hay: str) -> bool:
    """Containment under either case fold."""
    return _fold(needle) in _fold(hay) or _fold_en(needle) in _fold_en(hay)


def normalize_value(v: Any, schema: dict | None = None) -> Any:
    """Types normalised (an integral float equals its int, a numeric string equals its number in
    either notation, booleans stay booleans), enumeration case folded the Turkish way, strings
    NFC with whitespace collapsed."""
    schema = schema or {}
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return Fraction(v).limit_denominator(10**12) if isinstance(v, float) else Fraction(v)
    if isinstance(v, str):
        n = parse_number(v)
        if n is not None and schema.get("type") in ("number", "integer", None):
            return n
        return Folded(v, enum="enum" in schema)
    if isinstance(v, list):
        return [normalize_value(x, schema.get("items")) for x in v]
    if isinstance(v, dict):
        props = schema.get("properties", {})
        return {k: normalize_value(x, props.get(k)) for k, x in v.items()}
    return v


def arguments_match(pred: dict, gold: dict, params: dict | None = None) -> tuple[bool, list[str]]:
    """Mark (ii): every required argument present, each value equal after normalisation; an
    optional argument the reference does not give must, if present, still validate (checked by
    `validate_call`), and an optional argument the reference gives must match."""
    params = params or {}
    props = params.get("properties", {})
    why = []
    for r in params.get("required", []):
        if r not in pred:
            why.append(f"missing required {r!r}")
    for k, gv in gold.items():
        if k not in pred:
            if k not in params.get("required", []):
                why.append(f"missing argument {k!r}")
            continue
        if normalize_value(pred[k], props.get(k)) != normalize_value(gv, props.get(k)):
            why.append(f"wrong value for {k!r}")
    return (not why), why
