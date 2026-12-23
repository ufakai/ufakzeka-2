"""Values assembled from several columns of one row: a document text built from a QA list or a translation pair,
and a document score aggregated from a list.

A registry column written as `derived:<name>` names an entry of `DERIVATIONS` instead of a column of the file. The
entry lists the columns it reads (`inputs`, dotted paths as everywhere in the registry), which the column check
verifies against the file's schema and the parquet reader loads, and a function that builds the value from them.
The readers call `value` through `stage1.readers.get_path`, so the record's text, id, URL and `meta` roles look
the same whether a column is read as it is or assembled.

Set from each source's use in the pack and its dataset card:

- `qa_page`: `clips/mqa` page rows, every question of the page as `Soru: ...` and its answers as `Cevap: ...`
  (ufakzeka-1's question-answer text format), accepted answers first, questions separated by a blank line.
- `pair_dochplt`, `pair_finetranslations`: the bilingual slot's translation pairs, both sides of one document
  separated by a blank line, with no labels; which side comes first is a seeded hash of the row's id (half
  each way, the same on every run). FineTranslations rows marked `early_stop` are left out, because their
  card says the original and the translation may then not match.
- `turkish_side`: DocHPLT's Turkish document, the side whose language code is Turkish; the pass scores it
  with MoganBERT-TR (`registry.Source.pass_score`), since the file has no score column.
- `problem_solution_messages`: Nemotron-SFT-Math-v4, the problem and the final answer of the last assistant
  turn (the worked solution); the separate reasoning trace (`reasoning_content`) is not part of the text.
- `problem_solution`: OpenMathReasoning, the problem and `generated_solution`; a row without a solution (the
  `additional_problems` split holds only problems) gives empty text, which the pass drops.
- `max_fw_edu_scores`: FinePDFs, the document's edu label as the maximum of `fw_edu_scores`, which holds the
  score of the first 2,048 tokens and, for documents over 10,000 characters, of the last 2,048 tokens; the
  FinePDFs-Edu card scores a document as `max(top_score, bottom_score)`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from .records import seeded_unit

DERIVED = "derived:"
PAIR_SEED = "bilingual-pair-order-v1"
_THINK_TAG = re.compile(r"</?think>\s*")

Getter = Callable[[str], Any]


@dataclass(frozen=True)
class Derivation:
    inputs: tuple[str, ...]
    fn: Callable[[Getter], Any]


def _s(v: Any) -> str:
    return v.strip() if isinstance(v, str) else ""


def qa_page(get: Getter) -> str:
    blocks = []
    for q in get("questions") or []:
        if not isinstance(q, Mapping):
            continue
        name, body = _s(q.get("name")), _s(q.get("text"))
        answers = [a for a in (q.get("answers") or []) if isinstance(a, Mapping) and _s(a.get("text"))]
        if not answers or not (name or body):
            continue
        answers.sort(key=lambda a: not _accepted(a.get("is_accepted")))     # stable: accepted first
        lines = ["Soru: " + (name or body)]
        if name and body and body != name:
            lines.append(body)
        lines += ["Cevap: " + _s(a.get("text")) for a in answers]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _accepted(v: Any) -> bool:
    return v is True or (isinstance(v, str) and v.strip().lower() == "true")


def pair_text(english: str, turkish: str, key: str) -> str:
    """The bilingual slot's pair format: both sides, a blank line between them, the order by a seeded hash of
    `key`. Empty when either side is empty."""
    en, tr = _s(english), _s(turkish)
    if not en or not tr:
        return ""
    first, second = (en, tr) if seeded_unit(PAIR_SEED, key) < 0.5 else (tr, en)
    return f"{first}\n\n{second}"


def pair_dochplt(get: Getter) -> str:
    return pair_text(get("src_text"), get("tgt_text"), f"{get('src_doc')}|{get('tgt_doc')}")


TURKISH_CODES = ("tr", "tur", "tur_latn")


def _is_turkish(code: Any) -> bool:
    return isinstance(code, str) and code.strip().lower() in TURKISH_CODES


def turkish_side(get: Getter) -> str | None:
    """DocHPLT: the Turkish document of the pair, the side whose language code is Turkish (`tr`, `tur` or
    `tur_Latn`); None when neither side or both sides say Turkish."""
    src, tgt = _is_turkish(get("src_lang")), _is_turkish(get("tgt_lang"))
    if src == tgt:
        return None
    return _s(get("src_text") if src else get("tgt_text")) or None


def pair_finetranslations(get: Getter) -> str:
    if get("early_stop") is True:
        return ""
    return pair_text(get("translated_text"), get("og_full_text"), str(get("id")))


def _join_problem(problem: Any, solution: Any) -> str:
    p, s = _s(problem), _THINK_TAG.sub("", _s(solution)).strip()
    return f"{p}\n\n{s}" if p and s else ""


def problem_solution_messages(get: Getter) -> str:
    final = None
    for m in get("messages") or []:
        if isinstance(m, Mapping) and m.get("role") == "assistant" and _s(m.get("content")):
            final = m.get("content")
    return _join_problem(get("problem"), final)


def problem_solution(get: Getter) -> str:
    return _join_problem(get("problem"), get("generated_solution"))


def max_fw_edu_scores(get: Getter) -> float | None:
    vals = [float(v) for v in (get("fw_edu_scores") or []) if isinstance(v, (int, float))]
    return max(vals) if vals else None


DERIVATIONS: dict[str, Derivation] = {
    "qa_page": Derivation(("questions",), qa_page),
    "pair_dochplt": Derivation(("src_text", "tgt_text", "src_doc", "tgt_doc"), pair_dochplt),
    "turkish_side": Derivation(("src_text", "tgt_text", "src_lang", "tgt_lang"), turkish_side),
    "pair_finetranslations": Derivation(("translated_text", "og_full_text", "early_stop", "id"),
                                        pair_finetranslations),
    "problem_solution_messages": Derivation(("problem", "messages"), problem_solution_messages),
    "problem_solution": Derivation(("problem", "generated_solution"), problem_solution),
    "max_fw_edu_scores": Derivation(("fw_edu_scores",), max_fw_edu_scores),
}


def is_derived(col: str | None) -> bool:
    return isinstance(col, str) and col.startswith(DERIVED)


def derivation(col: str) -> Derivation:
    name = col[len(DERIVED):]
    if name not in DERIVATIONS:
        raise KeyError(f"unknown derivation {name!r}")
    return DERIVATIONS[name]


def inputs(col: str | None) -> tuple[str, ...]:
    """The columns a registry column reads: its inputs when derived, else itself."""
    if not col:
        return ()
    return derivation(col).inputs if is_derived(col) else (col,)


def value(row: Any, col: str, get_path: Callable[[Any, str], Any]) -> Any:
    d = derivation(col)
    return d.fn(lambda path: get_path(row, path))
