"""Instruction-following GRPO pool rows (Turkish and English), CPU only. Spec and builder.

    python pipeline/ifpool.py rows --chat chat.jsonl.gz [--nemotron nemotron_if.jsonl[.gz]] \
        --eval-json ifeval_v1.json [more evaluation data files ...] [--replay tools_train.jsonl.gz ...] \
        --out DIR [--tr 12000 --en 6000 --held-tr 300 --held-en 200 --seed 9]

then (CPU machine) `python -m ufakzeka2.train.grpo_data build --rows DIR/train.jsonl.gz DIR/heldout.jsonl.gz
--tokenizer tokenizer.json --out if` and the bridge to `pack/rlvr/if` on the storage volume.

Pool spec
* Turkish requests: rows of the DPO round 2 chat pool (the object store ufakzeka-2/step7/dpo_r2/prompts/pool/chat.jsonl.gz, held-in
  training prompts written for this project; 40,000 rows) with one user turn of 4 to 120 words in Turkish. The
  constraints are sampled by ufakzeka2/train/ifc.py (1 to 4 per request, our own wordings and parameters).
* English requests (Nemotron rows are also dropped when any word or phrase argument equals one an IFEval item uses,
  e.g. an end phrase or a keyword, so the English parameters are fresh too): the English rows of the same chat pool with sampled constraints, and `nvidia/Nemotron-RL-
  instruction_following` (ODC-By, prompts from WildChat-1M with
  their own constraint arguments): a row is kept only if every one of its constraint ids has a checker here (MAP),
  and its prompt is used as written. Its instruction sentences come from the public generator's templates, the same
  wording IFEval's prompts use (the requests themselves are WildChat's); say so wherever IFEval gains are reported.
* System prompt: half the rows keep the pool row's own system text, half use the template's settled default (the
  evaluation's form), chosen by a hash of the row id.
* Constraint text after the request (80%) or before it (20%), separated by a blank line.
* Exclusion (never train on evaluation items): a request is dropped if its normalised text equals any string of the
  evaluation data files given (--eval-json; give every file of eval_sft/data/ on the build machine) or shares a
  13-word sequence with any IFEval or IFEval-tr prompt. The constraint families are the public taxonomy, so IFEval
  is a near-distribution test after training.
* Splits: held-out rows are drawn by a hash of the base request, so no request is in both splits; held-out 300
  Turkish + 200 English by default (the trainer's pass@1 monitor; domains if_tr and if_en).
* Replay (optional, --replay): raw rows of the earlier RLVR pools (the object store ufakzeka-2/step7/rlvr/pools/{tools,maths}/
  {train,heldout}.jsonl.gz) are copied unchanged with their domains, so tools, abstention, letter-only and maths keep
  their rewards in every batch (weights at launch with --domain-weights).
* Voice guard (optional, --spoken): single-turn rows of the DPO round 2 spoken pool (the object store .../dpo_r2/prompts/pool/
  spoken.jsonl.gz) with their own voice system prompt and no added text, verifier ifc [plain_text] (no markdown or
  list markup), domain voice_tr, so the format training cannot leak markup into spoken replies (gate >= 98).
* Tool lists: 22% of the Turkish IF rows carry an everyday
  tool list in the tools slot (--tools-json, the r2c builder's training catalogue: never the eight held-out tools of
  the second probe, never a whole list of the chat_with_tools probe); on such a row a tool call or a tool-ground
  decline (the evaluation's TOOL_DECLINE patterns) scores 0. Guard domain chat_tools: unconstrained ordinary Turkish
  requests with a tool list (1,500 train + 100 held-out), reward 1 for a text answer.
* Voice guard rows also carry a hidden length cap (under 40 words; the voice gold averages 6.5).
* max_new: 768, more for long word or sentence counts, at most 1280 (the evaluation's limit).
"""
from __future__ import annotations

import argparse
import ast
import collections
import gzip
import hashlib
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ufakzeka2.chat import template as T  # noqa: E402
from ufakzeka2.train import ifc  # noqa: E402

REL = {"at least": "at_least", "less than": "less_than"}
# Nemotron (open-instruct) constraint ids that have a checker here, with their argument conversion
MAP = {
    "punctuation:no_comma": lambda k, p: ("no_comma", {}),
    "change_case:english_lowercase": lambda k, p: ("case_lower", {}),
    "change_case:english_capital": lambda k, p: ("case_upper", {}),
    "detectable_format:number_highlighted_sections": lambda k, p: ("highlights", {"n": k["num_highlights"]}),
    "detectable_format:number_bullet_lists": lambda k, p: ("bullets", {"n": k["num_bullets"]}),
    "detectable_format:title": lambda k, p: ("title", {}),
    "detectable_format:json_format": lambda k, p: ("json", {}),
    "detectable_content:number_placeholders": lambda k, p: ("placeholders", {"n": k["num_placeholders"]}),
    "combination:two_responses": lambda k, p: ("two_responses", {}),
    "length_constraints:number_paragraphs": lambda k, p: ("paragraphs", {"n": k["num_paragraphs"]}),
    "length_constraints:nth_paragraph_first_word": lambda k, p: (
        "para_first_word", {"n": k["num_paragraphs"], "nth": k["nth_paragraph"], "word": k["first_word"]}),
    "startend:quotation": lambda k, p: ("quote_wrap", {}),
    "startend:end_checker": lambda k, p: ("end_phrase", {"phrase": k["end_phrase"]}),
    "keywords:forbidden_words": lambda k, p: ("kw_forbidden", {"words": k["forbidden_words"]}),
    "keywords:frequency": lambda k, p: ("kw_frequency", {"word": k["keyword"], "rel": REL[k["relation"]],
                                                         "n": k["frequency"]}),
    "keywords:existence": lambda k, p: ("kw_include", {"words": k["keywords"]}),
    "keywords:letter_frequency": lambda k, p: ("letter_frequency", {"letter": k["letter"],
                                                                    "rel": REL[k["let_relation"]],
                                                                    "n": k["let_frequency"]}),
    "length_constraints:number_words": lambda k, p: ("len_words", {"rel": REL[k["relation"]], "n": k["num_words"]}),
    "length_constraints:number_sentences": lambda k, p: ("len_sentences", {"rel": REL[k["relation"]],
                                                                           "n": k["num_sentences"]}),
    "change_case:capital_word_frequency": lambda k, p: ("capital_words", {"rel": REL[k["capital_relation"]],
                                                                          "n": k["capital_frequency"]}),
    "detectable_format:multiple_sections": lambda k, p: ("sections", {"word": k["section_spliter"],
                                                                      "n": k["num_sections"]}),
    "detectable_content:postscript": lambda k, p: ("postscript", {"marker": k["postscript_marker"]}),
    "combination:repeat_prompt": lambda k, p: ("repeat_request", {}),
}


NON_LATIN = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u0900-\u097F\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")


def h(*parts) -> int:
    return int.from_bytes(hashlib.blake2b("\x1f".join(map(str, parts)).encode(), digest_size=8).digest(), "little")


def norm(s: str) -> str:
    return " ".join(re.findall(r"\w+", ifc.tr_lower(s)))


def ngrams(s: str, n: int = 13) -> set:
    w = norm(s).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def read_jsonl(p: str) -> list[dict]:
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_gz(p: str, rows: list[dict]):
    with gzip.GzipFile(p, "wb", mtime=0) as g:
        for r in rows:
            g.write((json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


ARG_FREE = ("detectable_content:postscript", "detectable_format:multiple_sections")   # generic markers (P.S., SECTION)


def eval_strings(paths: list[str]) -> tuple[set, set, set]:
    """All strings of the evaluation files (normalised, whole and per line), the 13-word sequences of the IFEval
    prompts (files that hold an "en"/"tr" list of prompt items) and the IFEval constraint arguments that are words
    or phrases, as (constraint id, folded value)."""
    whole, grams, args = set(), set(), set()

    def walk(x):
        if isinstance(x, str):
            if len(x) >= 12:
                whole.add(norm(x))
                for ln in x.splitlines():
                    if len(ln) >= 12:
                        whole.add(norm(ln))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for p in paths:
        d = json.load(open(p, encoding="utf-8"))
        walk(d)
        if isinstance(d, dict) and isinstance(d.get("en"), list):
            for lang in ("en", "tr"):
                for it in d.get(lang, []):
                    grams |= ngrams(it["prompt"])
                    for iid, kw in zip(it["instruction_id_list"], it["kwargs"]):
                        for v in (kw or {}).values():
                            for x in (v if isinstance(v, list) else [v]):
                                if isinstance(x, str) and iid not in ARG_FREE:
                                    args.add((iid, ifc.fold(x.strip(), "en")))
    whole.discard("")
    return whole, grams, args


def as_list(x):
    return ast.literal_eval(x) if isinstance(x, str) else (x or [])


def lang_of(text: str) -> str:
    return "tr" if ifc.TR_CHARS.search(text) or ifc.reply_language(text) == "tr" else ifc.reply_language(text)


def msgs_of(row) -> list[dict]:
    m = row["messages"]
    return json.loads(m) if isinstance(m, str) else m


def build_user(request: str, text: str, before: bool) -> str:
    return f"{text}\n\n{request}" if before else f"{request}\n\n{text}"


def render(system: str, user: str, tools=None) -> str:
    return T.render([{"role": "system", "content": system}, {"role": "user", "content": user}], tools or None,
                    add_generation_prompt=True)


# Tool lists for rows that carry one (the r2c pair builder's rules, pipeline/r2c.py): names
# from its training catalogue (the object store ufakzeka-2/step7/dpo_r2c/prompts/tools_r2c.json "train_tools", which leaves out the
# eight held-out tools of the second probe and the knowledge tools), 2 to 5 per list, never a whole list of the
# chat_with_tools probe inside.
PROBE_LISTS = (("get_weather", "set_alarm", "create_reminder"), ("add_calendar_event", "list_calendar_events", "set_timer"),
               ("play_music", "set_lights", "set_thermostat"), ("get_news_headlines", "get_exchange_rate", "get_gold_price"),
               ("search_restaurants", "get_route", "get_transit_arrivals"))
HELD = ("get_prayer_times", "find_pharmacy_on_duty", "search_hotels", "get_flight_status", "track_order", "get_bill_balance",
        "list_earthquakes", "search_recipes")


def pick_tools(key: str, defs: dict, seed: int) -> list[dict]:
    names = sorted(defs)
    rng = random.Random(h(seed, "tools", key))
    for _ in range(50):
        pick = rng.sample(names, rng.randint(2, 5))
        if not any(set(L) <= set(pick) for L in PROBE_LISTS):
            return [defs[n] for n in pick]
    raise RuntimeError("no tool list without a probe list")


def rows_cmd(a) -> int:
    rng_seed = a.seed
    whole, grams, ev_args = eval_strings(a.eval_json)
    tool_defs = {}
    if a.tools_json:
        tool_defs = json.load(open(a.tools_json, encoding="utf-8"))["train_tools"]
        bad = set(tool_defs) & set(HELD)
        if bad:
            raise SystemExit(f"held-out probe tools in the training catalogue: {sorted(bad)}")
    rep = collections.Counter()
    default_sys = T.SETTLED_DEFAULT_SYSTEM
    cand = {"tr": [], "en": []}
    seen = set()                     # one copy of a request (the same text under two ids would sit in both splits)
    for r in read_jsonl(a.chat):
        ms = msgs_of(r)
        users = [m for m in ms if m["role"] == "user"]
        if len(users) != 1 or any(m["role"] not in ("system", "user") for m in ms) or r.get("tools") not in (None, "None"):
            rep["chat|not_single_user_turn"] += 1
            continue
        req = users[0]["content"].strip()
        nw = ifc.count_words(req)
        if not 4 <= nw <= 120 or "```" in req:
            rep["chat|length_or_code"] += 1
            continue
        lang = lang_of(req)
        if lang not in ("tr", "en"):
            rep["chat|language_unclear"] += 1
            continue
        if norm(req) in whole or ngrams(req) & grams:
            rep[f"chat|eval_overlap"] += 1
            continue
        if norm(req) in seen:
            rep["chat|duplicate_request"] += 1
            continue
        seen.add(norm(req))
        sys_own = next((m["content"] for m in ms if m["role"] == "system"), default_sys)
        cand[lang].append({"src": r["id"], "request": req, "system_own": sys_own, "nem": None})
    if a.nemotron:
        nem = read_jsonl(a.nemotron)
        # Nemotron prompts end in instruction sentences written from the public generator's templates, which IFEval's
        # prompts also use; a 13-word sequence found in 5 or more Nemotron prompts is such a template phrase and does
        # not count as overlap. Any other sequence shared with an IFEval prompt drops the row.
        df = collections.Counter(g for r in nem for g in ngrams(r.get("prompt") or "") & grams)
        template = {g for g, n in df.items() if n >= 5}
        rep["nemotron|template_13grams_ignored"] = len(template)
        for r in nem:
            ids, kws = as_list(r.get("instruction_id_list")), as_list(r.get("kwargs"))
            if not ids or any(i not in MAP for i in ids):
                rep["nemotron|unsupported_constraint"] += 1
                continue
            prompt = (r.get("prompt") or "").strip()
            if NON_LATIN.search(prompt) or ifc.reply_language(prompt) != "en":
                rep["nemotron|not_english"] += 1             # WildChat prompts in Chinese, Russian, Spanish ...
                continue
            if not prompt or norm(prompt) in whole or (ngrams(prompt) & grams) - template:
                rep["nemotron|empty_or_eval_overlap"] += 1
                continue
            if norm(prompt) in seen:
                rep["nemotron|duplicate_prompt"] += 1
                continue
            seen.add(norm(prompt))
            if any((i, ifc.fold(x.strip(), "en")) in ev_args for i, k in zip(ids, kws) for v in (k or {}).values()
                   for x in (v if isinstance(v, list) else [v]) if isinstance(x, str)):
                rep["nemotron|ifeval_argument"] += 1        # a phrase or word an IFEval item also uses: fresh only
                continue
            cons = []
            for i, k in zip(ids, kws):
                cid, args = MAP[i](k or {}, prompt)
                cons.append({"id": cid, "args": args})
            reqtxt = next(((k or {}).get("prompt_to_repeat") for i, k in zip(ids, kws) if i == "combination:repeat_prompt"), "")
            cand["en"].append({"src": f"nemotron_if:{r['id']}", "request": reqtxt, "system_own": default_sys,
                               "nem": {"prompt": prompt, "constraints": cons}})
    out = {"train": [], "heldout": []}
    want = {"tr": a.tr, "en": a.en}
    held = {"tr": a.held_tr, "en": a.held_en}
    used = set()
    for lang in ("tr", "en"):
        pool = sorted(cand[lang], key=lambda c: h(rng_seed, "order", c["src"]))
        n_held = n_train = 0
        for c in pool:
            split = "heldout" if n_held < held[lang] and h(rng_seed, "split", c["src"]) % 10 == 0 else "train"
            if split == "train" and n_train >= want[lang]:
                if n_held >= held[lang]:
                    break
                continue
            rng = random.Random(h(rng_seed, "sample", c["src"]))
            if c["nem"]:
                cons, user, request = c["nem"]["constraints"], c["nem"]["prompt"], c["request"]
                max_new = ifc.max_new_for(cons, lang)
                if any(x["id"] == "repeat_request" for x in cons) and not request:
                    rep["nemotron|repeat_without_text"] += 1
                    continue
            else:
                s = ifc.sample(c["request"], lang, rng)
                if s is None:
                    rep[f"{lang}|nothing_sampled"] += 1
                    continue
                cons, text, max_new = s
                request = c["request"]
                user = build_user(request, text, before=rng.random() < 0.2)
            system = c["system_own"] if h(rng_seed, "sys", c["src"]) % 2 == 0 else default_sys
            tools = (pick_tools(c["src"], tool_defs, rng_seed)
                     if tool_defs and lang == "tr" and h(rng_seed, "withtools", c["src"]) % 100 < a.tools_share * 100
                     else None)
            v = {"kind": "ifc", "lang": lang, "constraints": cons, "request": request}
            bad = ifc.check_verifier(v)
            if bad:
                rep[f"{lang}|bad_verifier"] += 1
                continue
            out[split].append({"id": f"if:{c['src']}", "domain": f"if_{lang}", "split": split,
                               "prompt_text": render(system, user, tools), "max_new": max_new, "verifier": v,
                               "meta": {"src": c["src"], "families": sorted({ifc.FAMILY[x["id"]] for x in cons}),
                                        "n_constraints": len(cons), "system": "own" if system != default_sys else "default",
                                        "tools": [t["function"]["name"] for t in tools] if tools else []}})
            used.add(c["src"])
            n_held += split == "heldout"
            n_train += split == "train"
    # guard domain chat_tools: unconstrained ordinary Turkish requests (chat pool rows no IF row took) with a tool list;
    # reward 1 for a text answer, 0 for a tool call or a tool-ground decline (ifc no_decline)
    if tool_defs and a.guard_n:
        n_g = {"train": 0, "heldout": 0}
        for c in sorted(cand["tr"], key=lambda c: h(rng_seed, "guard", c["src"])):
            if c["src"] in used:
                continue
            split = "heldout" if n_g["heldout"] < a.guard_held and h(rng_seed, "gsplit", c["src"]) % 5 == 0 else "train"
            if split == "train" and n_g["train"] >= a.guard_n:
                if n_g["heldout"] >= a.guard_held:
                    break
                continue
            system = c["system_own"] if h(rng_seed, "sys", c["src"]) % 2 == 0 else default_sys
            tools = pick_tools(c["src"], tool_defs, rng_seed)
            out[split].append({"id": f"if:guard:{c['src']}", "domain": "chat_tools", "split": split,
                               "prompt_text": render(system, c["request"], tools), "max_new": 768,
                               "verifier": {"kind": "ifc", "lang": "tr", "request": c["request"],
                                            "constraints": [{"id": "no_decline", "args": {}}]},
                               "meta": {"src": c["src"], "families": ["guard"], "n_constraints": 1,
                                        "tools": [t["function"]["name"] for t in tools]}})
            used.add(c["src"])
            n_g[split] += 1
    if a.spoken:
        n_sp = {"train": 0, "heldout": 0}
        for r in sorted(read_jsonl(a.spoken), key=lambda r: h(rng_seed, "spoken", r["id"])):
            ms = msgs_of(r)
            users = [m for m in ms if m["role"] == "user"]
            if len(users) != 1 or any(m["role"] not in ("system", "user") for m in ms):
                continue
            req = users[0]["content"].strip()
            if norm(req) in whole or norm(req) in seen:
                rep["spoken|eval_overlap_or_duplicate"] += 1
                continue
            seen.add(norm(req))
            split = "heldout" if n_sp["heldout"] < 100 and h(rng_seed, "spsplit", r["id"]) % 10 == 0 else "train"
            if split == "train" and n_sp["train"] >= a.spoken_n:
                if n_sp["heldout"] >= 100:
                    break
                continue
            system = next((m["content"] for m in ms if m["role"] == "system"), default_sys)
            out[split].append({"id": f"if:{r['id']}", "domain": "voice_tr", "split": split,
                               "prompt_text": render(system, req), "max_new": 192,
                               "verifier": {"kind": "ifc", "lang": "tr", "request": req,
                                            "constraints": [{"id": "plain_text", "args": {}},
                                                            {"id": "len_words", "args": {"rel": "less_than", "n": 40}}]},
                               "meta": {"src": r["id"], "families": ["format", "length"], "n_constraints": 2,
                                        "system": "own"}})
            n_sp[split] += 1
    for p in a.replay or []:
        for r in read_jsonl(p):
            out[r["split"]].append(r)
            rep[f"replay|{r['domain']}|{r['split']}"] += 1
    os.makedirs(a.out, exist_ok=True)
    for s in out:
        write_gz(os.path.join(a.out, f"{s}.jsonl.gz"), out[s])
    fam = collections.Counter(f for r in out["train"] if r["domain"].startswith("if_") for f in r["meta"]["families"])
    ids = collections.Counter(c["id"] for r in out["train"] if r["domain"].startswith("if_")
                              for c in r["verifier"]["constraints"])
    report = {"rows": {s: collections.Counter(r["domain"] for r in out[s]) for s in out}, "skipped": dict(rep),
              "candidates": {k: len(v) for k, v in cand.items()}, "families_train": dict(fam),
              "constraints_train": dict(ids), "eval_strings": len(whole), "ifeval_13grams": len(grams),
              "ifeval_arguments": len(ev_args),
              "args": {k: v for k, v in vars(a).items() if k != "func"}}
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps({"rows": report["rows"], "skipped": report["skipped"], "candidates": report["candidates"]},
                     ensure_ascii=False, default=str))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rows")
    r.add_argument("--chat", required=True)
    r.add_argument("--nemotron")
    r.add_argument("--eval-json", nargs="+", required=True)
    r.add_argument("--replay", nargs="*")
    r.add_argument("--spoken")
    r.add_argument("--tools-json", help="tools_r2c.json of the r2c pair builder (train_tools)")
    r.add_argument("--tools-share", type=float, default=0.22, help="share of Turkish IF rows rendered with a tool list")
    r.add_argument("--guard-n", type=int, default=1500)
    r.add_argument("--guard-held", type=int, default=100)
    r.add_argument("--spoken-n", type=int, default=1500)
    r.add_argument("--out", required=True)
    r.add_argument("--tr", type=int, default=12000)
    r.add_argument("--en", type=int, default=3500)
    r.add_argument("--held-tr", type=int, default=300)
    r.add_argument("--held-en", type=int, default=150)
    r.add_argument("--seed", type=int, default=9)
    a = ap.parse_args()
    sys.exit(rows_cmd(a))


if __name__ == "__main__":
    main()
