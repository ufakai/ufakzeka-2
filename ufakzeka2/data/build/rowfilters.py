"""Row filters and converters for the added sets, and the licence checks they rest on.
Pure functions over plain values: the column that holds each value is read on the day, so it is passed
in, never guessed here.

Every allow-list is matched exactly and fails closed: a value not on the list is dropped, and
the counts recorded in advance (tohum: 100,321 of 156,334 rows) are checked so that a spelling the
list does not know stops the build instead of silently shrinking the set.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .records import seeded_u64

# ---- the licence rule -------------------------------------------------------------

PASS, PASS_FLAGGED, FAIL = "pass", "pass_flagged_sa", "fail"


def _toks(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9.]+", " ", text.lower()).split()


def licence_rule(tag: str | None) -> str:
    """The licence rule on one licence tag: ODC-By, CC0, CC BY, Apache, MIT, BSD and public domain pass
    (OpenMDW too); CC BY-SA passes and is flagged; NC, ND, research-only, missing,
    `other`, modified and model licences fail. A tag outside these families fails ("and similar"
    is a read on the day, not a guess here)."""
    if not tag or not tag.strip():
        return FAIL
    toks = _toks(tag)
    norm = " ".join(toks)
    if set(toks) & {"nc", "nd", "noncommercial", "noderivatives", "modified", "other", "unknown", "none"}:
        return FAIL
    if any(w in norm for w in ("non commercial", "no derivatives", "research", "data agreement")):
        return FAIL
    if "cc0" in toks or norm.startswith("cc 0") or "public domain" in norm:
        return PASS
    if ("cc" in toks and "by" in toks) or "creative commons attribution" in norm:
        return PASS_FLAGGED if ("sa" in toks or "sharealike" in toks or "share alike" in norm) else PASS
    if ("odc" in toks and "by" in toks) or "apache" in toks or set(toks) & {"mit", "bsd", "isc", "openmdw"}:
        return PASS
    return FAIL


def licence_confirms_cc0(page_licence: str | None) -> bool:
    """MaCoCu's licence gate: True only when the licence read on the handle page is CC0 (for example
    "CC0-No Rights Reserved" or "Creative Commons CC0 1.0 Universal") and names nothing else."""
    if not page_licence:
        return False
    toks = set(_toks(page_licence))
    norm = " ".join(_toks(page_licence))
    if not ("cc0" in toks or "creative commons zero" in norm):
        return False
    return not toks & {"by", "nc", "nd", "sa", "attribution", "noncommercial", "research", "and", "or"}


# ---- egenksban10/tohum-tr-talimat ---------------------------------------------------------------

TOHUM_TEACHER_FIELD = "ogretmen"
TOHUM_TEACHERS = frozenset(t for t in __import__("os").environ.get("UFAKZEKA_TOHUM_TEACHERS", "").split(",") if t)  # the teacher names the dataset card allows, comma-separated
TOHUM_NEVER_TRAINED = ("dusunce",)
TOHUM_KEPT, TOHUM_TOTAL = 100_321, 156_334


def tohum_keep(row: Mapping[str, Any]) -> bool:
    """Keep a row only when its teacher is one of the teachers named in UFAKZEKA_TOHUM_TEACHERS (the three
    models whose outputs the dataset card allows); the other 56,013 rows fail."""
    return row.get(TOHUM_TEACHER_FIELD) in TOHUM_TEACHERS


def tohum_strip(row: Mapping[str, Any]) -> dict[str, Any]:
    """The row as it may be trained: the `dusunce` trace removed."""
    return {k: v for k, v in row.items() if k not in TOHUM_NEVER_TRAINED}


def tohum_count_check(kept: int, total: int) -> list[str]:
    """The recorded counts at the pinned revision; any other count stops the set for a read."""
    bad = []
    if total != TOHUM_TOTAL:
        bad.append(f"tohum: {total} rows read, the pinned revision holds {TOHUM_TOTAL}")
    if kept != TOHUM_KEPT:
        bad.append(f"tohum: {kept} rows kept, the plan keeps {TOHUM_KEPT}")
    return bad


# ---- tool sets ----------------------------------------------------------------------------------

TOUCAN_CONFIGS = frozenset({"Qwen3", "OSS"})
AGENTIC_V4_PARTS = frozenset({"tool_calling"})
WHEN2CALL_SPLITS = {"train_sft": "train", "train_pref": "prompts", "test": "decontam"}


def toucan_config_allowed(config: str) -> bool:
    """`Qwen3` and `OSS` only; `Kimi-K2` (display duty) and `SFT` are refused."""
    return config in TOUCAN_CONFIGS


def agentic_v4_part_allowed(part: str) -> bool:
    """Nemotron-SFT-Agentic-v4: the `tool_calling` part only (`knowledge_agent` not used)."""
    return part in AGENTIC_V4_PARTS


def when2call_split_use(split: str) -> str:
    if split not in WHEN2CALL_SPLITS:
        raise ValueError(f"When2Call split {split!r} has no planned use")
    return WHEN2CALL_SPLITS[split]


def megazeka_split_use(split: str) -> str:
    """The train split trains; every test split (`test_gercek` included) goes to the held-out index."""
    if split == "train":
        return "train"
    if split.startswith("test"):
        return "decontam"
    raise ValueError(f"megazeka split {split!r} has no planned use")


# ---- preference sets: prompts only ------------------------------------------------

PRELUDE_EXCLUDED = frozenset({"allenai/wildjailbreak", "allenai/wildguardmix", "allenai/coconot",
                              "allenai/IF_multi_constraints_upto5", "NASK-PIB/RefusEU"})


def _norm_set(name: str) -> str:
    return name.strip().lower().rsplit("/", 1)[-1]


def prelude_keep(source_licence: str | None, source_dataset: str | None, is_turkish: bool) -> bool:
    """`openeurollm/prelude-reward-modeling`: a Turkish prompt whose `source.license` passes
    the licence rule and whose `source.dataset` is not one of the excluded sets (matched by set name,
    with or without the lab prefix)."""
    if not is_turkish or not source_dataset:
        return False
    if _norm_set(source_dataset) in {_norm_set(x) for x in PRELUDE_EXCLUDED}:
        return False
    return licence_rule(source_licence) != FAIL


def prompts_only(row: Mapping[str, Any], prompt_key: str) -> dict[str, Any]:
    """A stored preference pair reduced to its prompt: no chosen or rejected text is written."""
    p = row.get(prompt_key)
    if not p:
        raise ValueError(f"no prompt in {prompt_key!r}")
    return {"prompt": p}


def prompt_key(text: str) -> str:
    """The cross-source dedup key of a fine-tuning prompt: case-folded (Turkish dotted and dotless i kept
    apart), whitespace collapsed, trailing punctuation dropped."""
    import hashlib
    import re
    t = text.replace("I", "ı").replace("İ", "i").lower()
    t = re.sub(r"\s+", " ", t).strip().rstrip(" .?!:;")
    return hashlib.sha256(t.encode()).hexdigest()


def tr_alignment_convert(row: Mapping[str, Any], prompt_key: str, chosen_key: str = "chosen") -> dict[str, Any]:
    """`ritterlich/tr-alignment-dataset`, inside the session: the prompt for preference tuning and the `chosen`
    reply as a candidate for the 200-row read; `rejected` is never written."""
    out = {"prompt": row.get(prompt_key), "chosen_candidate": row.get(chosen_key)}
    if not out["prompt"] or not out["chosen_candidate"]:
        raise ValueError("tr-alignment row without a prompt or a chosen reply")
    return out


# ---- other row rules ----------------------------------------------------------------------------

def if_chat_v3_licence_ok(row_licence: str | None, other_read_passed: bool = False) -> bool:
    """Nemotron IF-Chat-v3: rows tagged `other` are held until their own licence is read and passes
    the licence rule (`other_read_passed`); every other row by the licence rule on its tag."""
    if row_licence is not None and row_licence.strip().lower() == "other":
        return other_read_passed
    return licence_rule(row_licence) != FAIL


OPEN_MATH_REASONING_MODE = "cot"


def row_drop(source_id: str, meta: Mapping[str, Any]) -> str | None:
    """The row rules applied wherever a source's rows are read (the first-stage pass and the slot sampler): the reason a
    row is dropped, or None. OpenMathReasoning keeps its cot rows only: `inference_mode` must
    be exactly `cot`, so tir, genselect and a row with no mode are dropped."""
    if source_id == "open_math_reasoning" and meta.get("inference_mode") != OPEN_MATH_REASONING_MODE:
        return "not_cot"
    return None


EUROMULTISYNTH_SEED = "euromultisynth-half"


def euromultisynth_half(key: str, seed: str = EUROMULTISYNTH_SEED) -> str:
    """The disjoint 50/50 split of the Turkish rows: "decay" or "s21", by a seeded hash of the row
    key, so it does not depend on file order."""
    return "decay" if seeded_u64(seed, "half", key) % 2 == 0 else "s21"
