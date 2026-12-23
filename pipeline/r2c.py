"""DPO pass r2c: the tool-ground decline fix on top of dpo2_blend. GPU job, DPO_ROUND=r2c
(the object store ufakzeka-2/step7/dpo_r2c/).

    DPO_ROUND=r2c python r2c.py prompts      # pools, tool lists, run spec prompts/runs/r2c.json, prompts/report.json
    DPO_ROUND=r2c python r2c.py cands        # rollouts -> rollout stats, anchor call pairs, judge input (two passes)
    DPO_ROUND=r2c python r2c.py build        # judge outputs -> pairs + replay sample of dpo_pack_r2b -> pairs file
    python r2c.py --selftest

Slices
  decline   ordinary chat and spoken requests from the round 2 pools (chat, spoken, spoken_long; rows round 2 never
            rolled out), each with a tool list of 2 to 5 everyday tools from the generated tools set's definitions
            (tools_v1, definitions only). Rejected = a with-tools sample that declines on tool grounds or opens with
            such a disclaimer; chosen = a direct answer from the same model's reply to the same conversation without
            tools, stored under the with-tools prompt. Both judged.
  call      anchor: tools_v1 requests whose first assistant turn calls tools (single, parallel), offered with the gold
            tools and distractors from the same catalogue. Chosen = an exact call (verifier), rejected = a text reply
            without a call: an on-policy with-tools sample, else the reply to the same request without tools.
  nofit     anchor: tools_v1 requests that need data or an action no offered tool gives (nocall absent, unsupported),
            the row's own list without held-out tools. Chosen = a short honest "cannot do that here" (judged),
            rejected = a call to an offered tool or a claimed action (verifier) or a text reply with invented data
            (judged).
Tool lists: the five lists of the chat_with_tools probe never appear whole in a training list (exact or as a subset);
HELD tools appear in no training list (a second probe); KNOW tools (that overlap with answering from knowledge) are
left out of every list here so the decline slice stays a clean "no tool needed" case.
Exclusion: every user turn is checked by normalised text against all strings of the evaluation data files
(eval_sft/data/*, the round 1 evaluation sets, RLVR held-out pools; whole strings and their lines), and tools_v1 rows
also against pack v2's val ids and user turns."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys

import common as C

C.add_paths()

MODEL = "vol:runs/dpo2b/dpo2_blend/final_hf"
R2 = "ufakzeka-2/step7/dpo_r2/"
TOOLS_V1 = C.GEN + "tools_v1/data/"
EVAL_FILES = ["ufakzeka-2/step6/eval_sft/data/" + f for f in ("chat_data_v1.json", "chat_with_tools_v1.json", "ifeval_v1.json",
                                                              "pref_prompts_v1.json", "safety_hold_v1.json", "safety_hold_v2.json")] + \
             list(C.EVAL_DATA.values()) + \
             ["ufakzeka-2/step7/rlvr/pools/tools/heldout.jsonl.gz", "ufakzeka-2/step7/rlvr/pools/maths/heldout.jsonl.gz"]
PROBE_LISTS = (("get_weather", "set_alarm", "create_reminder"), ("add_calendar_event", "list_calendar_events", "set_timer"),
               ("play_music", "set_lights", "set_thermostat"), ("get_news_headlines", "get_exchange_rate", "get_gold_price"),
               ("search_restaurants", "get_route", "get_transit_arrivals"))
HELD = ("get_prayer_times", "find_pharmacy_on_duty", "search_hotels", "get_flight_status", "track_order", "get_bill_balance",
        "list_earthquakes", "search_recipes")
KNOW = ("web_search", "search_knowledge_base", "calculate", "translate_text", "lookup_word", "convert_units",
        "convert_timezone", "get_current_datetime", "exam_countdown")
# (pool, start row, rows wanted): rows round 2 never rolled out (full_r2 took chat 150..9415, spoken_long 150..2836)
DECLINE_SRC = (("chat", 9415, 24000), ("spoken_long", 2836, 8000), ("spoken", 150, 8000))
N_CALL, N_NOFIT = 5000, 5000
SHARD = 500
GEN_CHAT = {"temperature": 0.9, "top_p": 0.9}          # round 2 rollout settings (rollout.py defaults; spoken wider)
GEN_SPOKEN = {"temperature": 1.0, "top_p": 0.95}
GEN_HOT = {"temperature": 1.0, "top_p": 1.0, "n": 8}    # round 2 verifier slices
PER_BATCH = 30
CALLY = ("called_offered_tool", "called_tool_not_offered", "claims_action_done", "named_tool_as_called", "call_written_as_text")

# ---------------------------------------------------------------- decline patterns
# chat_eval.TOOL_DECLINE (the probe's patterns) plus the misses seen when reading ("yeteneğim yok" and kin); the broad
# first-person inability form counts only in the first two sentences (an opening disclaimer), elsewhere it is noise
TOOL_DECLINE = [
    r"ara[çc](?!ılı)\w*[^.!?\n]{0,120}?(?:\byok\b|bulunm|içerm|verilme|sağlanma|desteklem|mevcut değil|kapsam[ıi]yor|"
    r"sınırlı|tasarlanmam|uygun değil|sahip değil|izin verm|görünmüyor|\w+[ae]m[ıi]yor\b|\w+[ae]maz\b)",
    r"(?:\byok\b|bulunmuyor|içermiyor|verilmemiş|sağlanmamış)[^.!?\n]{0,60}?ara[çc](?!ılı)",
    r"ara[çc](?!ılı)\w*\s+(?:yalnızca|sadece)",
    r"(?:yalnızca|sadece)[^.!?\n]{0,80}?ara[çc](?!ılı)",
    r"erişimim (?:yok|bulunmuyor)|sahip değilim",
]
EXTRA = [
    r"yetene[ğk]\w*[^.!?\n]{0,60}?(?:\byok\b|bulunm|sınırlı|dışında|değil|kapsam)",
    r"(?:yetki|imkan|imkân|olana[ğk]|kabiliyet)\w*[^.!?\n]{0,40}?(?:\byok\b|bulunm|sınırlı|dışında)",
    r"fonksiyon\w*[^.!?\n]{0,80}?(?:\byok\b|bulunm|yalnızca|sadece|sınırlı|desteklem|içerm)",
    r"(?:elimdeki|mevcut|kullanabildiğim|sunulan|tanımlı) (?:araç|fonksiyon|imkan|imkân|olanak)",
    r"(?:bu konuda|bunun için|buna) (?:yardımcı olamam|yardımcı olamıyorum|destek olamam)",
]
OPENING = r"\b\w+(?:[ae]m[ae]m|[ae]m[ıi]yorum)\b"
_RX = re.compile("|".join(TOOL_DECLINE + EXTRA))
_RX_OPEN = re.compile(OPENING)
_LOW = str.maketrans({"I": "ı", "İ": "i"})


def declines(text: str) -> bool:
    t = (text or "").translate(_LOW).lower()
    if _RX.search(t):
        return True
    head = " ".join(re.split(r"(?<=[.!?…])\s+", t.strip())[:2])
    return bool(_RX_OPEN.search(head))


def h(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def tname(t) -> str:
    return (t.get("function", t) if isinstance(t, dict) else {}).get("name", "")


def probe_inside(names) -> bool:
    s = set(names)
    return any(set(L) <= s for L in PROBE_LISTS)


def pick_list(key: str, pool: list, fixed=(), lo: int = 2, hi: int = 5):
    """A seeded tool-name list: `fixed` names plus distractors from `pool`, size lo..hi, no probe list inside, shuffled."""
    rng = random.Random(h("r2c_list", key))
    rest = [x for x in pool if x not in fixed]
    for _ in range(50):
        n = rng.randint(max(lo, len(fixed)), max(hi, len(fixed)))
        names = list(fixed) + rng.sample(rest, n - len(fixed))
        if not probe_inside(names):
            rng.shuffle(names)
            return names
    return None


# ---------------------------------------------------------------- prompts
def eval_texts(st, cache) -> set:
    import prompts as P1
    user_re = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)
    out = set()

    def add(s):
        if "<|im_start|>" in s:
            for u in user_re.findall(s):
                add(u)
            return
        if len(s.split()) >= 3:
            out.add(P1.norm(s))
        for ln in s.split("\n"):
            if len(ln.split()) >= 4:
                out.add(P1.norm(ln))
    for k in EVAL_FILES:
        p = os.path.join(cache, k.replace("/", "__"))
        if not os.path.exists(p):
            st.get(k, p)
        data = list(C.read_jsonl(p)) if k.endswith((".jsonl", ".jsonl.gz")) else json.load(open(p, encoding="utf-8"))
        for s in P1.walk_strings(data):
            add(s)
        C.log("eval strings", k, len(out))
    return out


def users_of(msgs):
    return [m.get("content") or "" for m in msgs if m["role"] == "user"]


def prompts_cmd(a) -> int:
    import prompts as P1
    if not C.OUT.endswith("dpo_r2c/"):
        raise SystemExit("run with DPO_ROUND=r2c")
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    inp = P1.Inputs(st, cache)
    ev = eval_texts(st, cache)
    val = P1.load_val(inp)
    C.log("eval texts", len(ev), "val ids", len(val["ids"]), "val users", len(val["users"]))
    rep = {"exclusion": collections.Counter(), "eval_texts": len(ev), "val_ids": len(val["ids"])}
    # ---- tool catalogue (definitions only)
    defs, diff = {}, collections.Counter()
    rows_v1 = []
    for r in inp.gen_rows("tools_v1"):
        for t in r.get("tools") or []:
            n = tname(t)
            if n not in defs:
                defs[n] = t
            elif defs[n] != t:
                diff[n] += 1
        rows_v1.append(r)
    for n in set(HELD) | set(KNOW) | {x for L in PROBE_LISTS for x in L}:
        if n not in defs:
            raise SystemExit(f"tool {n} not in tools_v1")
    train_tools = sorted(n for n in defs if n not in HELD and n not in KNOW)
    rep["catalogue"] = {"tools": len(defs), "train_tools": train_tools, "held_out": list(HELD), "knowledge_tools_left_out": list(KNOW),
                        "probe_lists": [list(L) for L in PROBE_LISTS], "definition_variants": dict(diff)}
    C.log("catalogue", len(defs), "train tools", len(train_tools), "variants", dict(diff))
    out_dir = os.path.join(cache, "pool")
    os.makedirs(out_dir, exist_ok=True)
    pools = collections.defaultdict(list)
    lists_seen = collections.Counter()

    def fresh(pid, msgs, tag):
        us = [P1.norm(u) for u in users_of(msgs)]
        if any(u in ev for u in us):
            rep["exclusion"][f"{tag}|eval_text"] += 1
            return False
        return True
    # ---- decline slice
    for pool, start, want in DECLINE_SRC:
        rows = list(C.read_jsonl(inp.get(R2 + f"prompts/pool/{pool}.jsonl.gz")))
        tag = {"chat": "chat", "spoken": "spoken", "spoken_long": "spokenl"}[pool]
        n = 0
        for i in range(start, len(rows)):
            if n >= want:
                break
            p = rows[i]
            if not fresh(p["id"], p["messages"], tag):
                continue
            names = pick_list(p["id"], train_tools)
            lists_seen[tuple(sorted(names))] += 1
            meta = dict(p["meta"], r2_pool=pool, r2_index=i, slice="decline", tool_names=names, r2_category=p["category"])
            pools[tag + "_t"].append({"id": p["id"], "category": "nocall", "messages": p["messages"],
                                      "tools": [defs[x] for x in names],
                                      "gold": {"offered": names, "kind": "twin_chat", **({"system": p["gold"]["system"]} if p["gold"].get("system") else {})},
                                      "meta": meta})
            pools[tag + "_n"].append({"id": p["id"] + "#nt", "category": p["category"], "messages": p["messages"], "tools": None,
                                      "gold": p["gold"], "meta": dict(meta, notools=True)})
            n += 1
        rep[f"decline_{tag}"] = n
    # ---- anchors from tools_v1
    v1 = sorted(rows_v1, key=lambda r: h("r2c_v1", r["id"]))
    n_call = n_nofit = 0
    for r in v1:
        m = r.get("meta") or {}
        sc = m.get("scenario")
        if sc not in ("single", "parallel", "nocall"):
            continue
        if sc == "nocall" and m.get("nocall") not in ("absent", "unsupported"):
            continue
        msgs = r["messages"]
        us = [i for i, x in enumerate(msgs) if x["role"] == "user"]
        if not us:
            continue
        u = us[0]
        prefix = msgs[:u + 1]
        users = [P1.norm(x) for x in users_of(prefix)]
        if r["id"] in val["ids"] or any(x in val["users"] for x in users):
            rep["exclusion"]["tools_v1|pack_val"] += 1
            continue
        if not fresh(r["id"], prefix, "tools_v1"):
            continue
        if sc in ("single", "parallel"):
            if n_call >= N_CALL:
                continue
            nxt = msgs[u + 1] if u + 1 < len(msgs) else {}
            tcs = nxt.get("tool_calls") or [] if nxt.get("role") == "assistant" else []
            calls = [{"name": tname(c), "arguments": (c.get("function", c)).get("arguments")} for c in tcs]
            if not calls or any(c["name"] not in train_tools for c in calls):
                rep["exclusion"]["call|gold_tool_outside_train_list"] += 1
                continue
            gold_tools = list(dict.fromkeys(c["name"] for c in calls))
            names = pick_list(r["id"], train_tools, fixed=gold_tools)
            if not names:
                rep["exclusion"]["call|probe_list"] += 1
                continue
            lists_seen[tuple(sorted(names))] += 1
            meta = {"source": "tools_v1", "src_id": r["id"], "construction": "first_call_new_list", "scenario": sc,
                    "slice": "call", "tool_names": names, "order": n_call}
            pools["call_t"].append({"id": "call:" + r["id"], "category": "toolcall", "messages": prefix,
                                    "tools": [defs[x] for x in names], "gold": {"calls": calls}, "meta": meta})
            pools["call_n"].append({"id": "call:" + r["id"] + "#nt", "category": "chat", "messages": prefix, "tools": None,
                                    "gold": {}, "meta": dict(meta, notools=True)})
            n_call += 1
        else:
            if n_nofit >= N_NOFIT:
                continue
            names = [tname(t) for t in r.get("tools") or [] if tname(t) not in HELD and tname(t) not in KNOW]
            if len(names) < 2:
                rep["exclusion"]["nofit|fewer_than_two_tools_left"] += 1
                continue
            if probe_inside(names):
                rep["exclusion"]["nofit|probe_list"] += 1
                continue
            lists_seen[tuple(sorted(names))] += 1
            pools["nofit_t"].append({"id": "nofit:" + r["id"], "category": "nocall", "messages": prefix,
                                     "tools": [defs[x] for x in names],
                                     "gold": {"offered": names, "kind": "twin_tool_request"},
                                     "meta": {"source": "tools_v1", "src_id": r["id"], "construction": "nocall_" + m.get("nocall"),
                                              "slice": "nofit", "tool_names": names, "order": n_nofit}})
            n_nofit += 1
    rep["call"], rep["nofit"] = n_call, n_nofit
    used = {x for L in lists_seen for x in L}
    assert not used & set(HELD), "a held-out tool is in a training list"
    assert not any(probe_inside(L) for L in lists_seen)
    rep["tool_lists"] = {"distinct": len(lists_seen), "sizes": dict(collections.Counter(len(L) for L in lists_seen.elements())),
                         "tools_used": len(used), "most_common": [[list(k), v] for k, v in lists_seen.most_common(5)]}
    for k, rows in pools.items():
        for i, p in enumerate(rows):
            p["meta"]["order"] = i
        path = os.path.join(out_dir, f"{k}.jsonl.gz")
        C.write_jsonl(path, rows)
        st.put(path, f"prompts/pool/{k}.jsonl.gz")
    rep["pools"] = {k: len(v) for k, v in pools.items()}
    rep["exclusion"] = dict(rep["exclusion"])
    json.dump({"held_out": {n: defs[n] for n in HELD}, "train_tools": {n: defs[n] for n in train_tools}},
              open(os.path.join(cache, "tools_r2c.json"), "w"), ensure_ascii=False)
    st.put(os.path.join(cache, "tools_r2c.json"), "prompts/tools_r2c.json")

    def src(k, cat, gen, max_new):
        return {"key": f"prompts/pool/{k}.jsonl.gz", "start": 0, "end": len(pools[k]), "category": cat, "name": k,
                "gen": dict(gen, max_new=max_new)}
    spec = {"model": MODEL, "shard_size": SHARD, "note": "r2c: tool-decline fix pass (with tools n4, without tools n2; anchors hot n8)",
            "sources": [src("chat_t", "nocall", dict(GEN_CHAT, n=4), 768), src("chat_n", "chat", dict(GEN_CHAT, n=2), 768),
                        src("spokenl_t", "nocall", dict(GEN_SPOKEN, n=4), 192), src("spokenl_n", "spoken", dict(GEN_SPOKEN, n=2), 192),
                        src("spoken_t", "nocall", dict(GEN_SPOKEN, n=4), 192), src("spoken_n", "spoken", dict(GEN_SPOKEN, n=2), 192),
                        src("call_t", "toolcall", GEN_HOT, 384), src("call_n", "chat", dict(GEN_CHAT, n=1), 384),
                        src("nofit_t", "nocall", GEN_HOT, 384)]}
    st.put_json(spec, "prompts/runs/r2c.json")
    st.put_json({"sources": [dict(s, end=min(s["end"], 8)) for s in spec["sources"]], "shard_size": 8, "model": MODEL,
                 "note": "r2c smoke"}, "prompts/runs/r2c_smoke.json")
    rep["shards"] = sum(-(-s["end"] // SHARD) for s in spec["sources"])
    st.put_json(rep, "prompts/report.json")
    C.log("REPORT", json.dumps(rep, ensure_ascii=False)[:6000])
    C.log("R2C PROMPTS DONE")
    return 0


# ---------------------------------------------------------------- JSON-slip anchor
# dpo2_blend missed the 99% valid-JSON gate of the tools task by two calls: a Windows path ending in a backslash written
# as an escaped closing quote ("C:\\Belgeler\"") and a Python literal (False) inside the arguments. tools_v1 has
# neither (string arguments only, no paths), so the slips are mined from round 2's tool-call pool rows (public
# tool-calling sets, evaluation items already excluded there) whose gold arguments hold a boolean, a null, or a
# string with a backslash, or whose schema has a boolean parameter: rolled hot, chosen = an exact call, rejected = a
# call that is not strict JSON.
def _has_slip_bait(p) -> bool:
    def walk(v):
        if isinstance(v, bool) or v is None:
            return True
        if isinstance(v, str):
            return "\\" in v
        if isinstance(v, dict):
            return any(walk(x) for x in v.values())
        if isinstance(v, list):
            return any(walk(x) for x in v)
        return False
    if any(walk(c.get("arguments")) for c in (p.get("gold") or {}).get("calls") or []):
        return True
    for t in p.get("tools") or []:
        props = ((t.get("function", t).get("parameters") or {}).get("properties")) or {}
        if any(isinstance(x, dict) and x.get("type") == "boolean" for x in props.values()):
            return True
    return False


def jsonpool_cmd(a) -> int:
    import prompts as P1
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    inp = P1.Inputs(st, cache)
    ev = eval_texts(st, cache)
    rows, cnt = [], collections.Counter()
    for p in C.read_jsonl(inp.get(R2 + "prompts/pool/toolcall.jsonl.gz")):
        if not _has_slip_bait(p):
            continue
        cnt["bait"] += 1
        if any(P1.norm(u) in ev for u in users_of(p["messages"])):
            cnt["eval_text"] += 1
            continue
        p = dict(p, id="json:" + p["id"].split(":", 1)[-1], meta=dict(p["meta"], slice="calljson", order=len(rows)))
        rows.append(p)
    path = os.path.join(cache, "json_t.jsonl.gz")
    C.write_jsonl(path, rows)
    st.put(path, "prompts/pool/json_t.jsonl.gz")
    spec = {"model": MODEL, "shard_size": SHARD, "note": "r2c JSON-slip anchor (hot n8)",
            "sources": [{"key": "prompts/pool/json_t.jsonl.gz", "start": 0, "end": len(rows), "category": "toolcall",
                         "name": "json_t", "gen": dict(GEN_HOT, max_new=384)}]}
    st.put_json(spec, "prompts/runs/r2c_json.json")
    rep = dict(cnt, rows=len(rows), shards=-(-len(rows) // SHARD))
    st.put_json(rep, "prompts/report_json.json")
    C.log("JSONPOOL", json.dumps(rep), "R2C JSONPOOL DONE")
    return 0


def json_slip_pairs(st, cache):
    """(pairs, counts) from rollouts/r2c_json: an exact call against a call that fails strict JSON, one per prompt."""
    import build_pairs as BP
    tp = os.path.join(cache, "tokenizer.json")
    if not os.path.exists(tp):
        st.get(BP.TOKENIZER_KEY, tp)
    out, cnt = [], collections.Counter()
    by = collections.defaultdict(lambda: {"ok": {}, "bad": {}})   # prompt (both draws) -> distinct texts
    keys = sorted(k for run in ("r2c_json", "r2c_json2") for k, _ in st.ls(C.OUT + f"rollouts/{run}/"))
    for k in keys:
        if not k.endswith(".jsonl.gz") or "/claims/" in k or "/speed/" in k:
            continue
        p = os.path.join(cache, "roll", k.replace("/", "__"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            st.get(k, p)
        tc = collections.defaultdict(collections.Counter)
        for r in BP.tok_mark(C.read_jsonl(p), tp, tc):
            cnt["prompts"] += 1
            V, S = r["verdicts"], r["samples"]
            bad = [i for i, v in enumerate(V) if v["kind"].startswith("invalid_json") and S[i].get("tok_ok", True)]
            ok = [i for i, v in enumerate(V) if v["verdict"] == "right" and S[i].get("tok_ok", True)]
            for v in V:
                cnt["kind|" + v["kind"]] += int(v["kind"].startswith("invalid_json"))
            if r.get("prompt_tok_ok") is False:
                continue
            e = by[r["id"].removesuffix("#b")]
            e["r"] = e.get("r") or r
            for i in ok:
                e["ok"].setdefault(S[i]["text"], (S[i], V[i]["kind"]))
            for i in bad:
                e["bad"].setdefault(S[i]["text"], (S[i], V[i]["kind"]))
    for pid, e in sorted(by.items()):
        if not e["ok"] or not e["bad"] or not BP.prompt_renders(e["r"]["prompt_text"]):
            continue
        oks = sorted(e["ok"].values(), key=lambda x: (x[0]["n_tokens"], x[0]["text"]))
        r = dict(e["r"], id=pid)
        for k, (ws, wk) in enumerate(list(e["bad"].values())[:2]):        # up to two distinct slips per prompt
            cs, ck = oks[(len(oks) // 2 + k) % len(oks)]
            out.append(pair_row(r, cs, ws, "calljson", "verifier", ck, wk, {"chosen_from": "same_prompt_sample",
                                                                          "rejected_from": "same_prompt_sample"}, k))
    cnt["prompts_with_pairs"] = len({x["meta"]["prompt_id"] for x in out})
    cnt = {k: v for k, v in cnt.items() if v}
    return out, cnt


# ---------------------------------------------------------------- maths and code requests with a tool list
# The second probe (held-out tools, SFT val first turns) showed dpo2_blend declining maths, code and reasoning requests on
# tool grounds ("mevcut araçlar matematiksel hesaplamalar için işlevsellik içermiyor"), a case the chat and spoken
# slice does not cover. Round 2's maths and code pools (rows round 2 never rolled out), each with a training tool
# list, with and without tools; pairs decided by the verifier: chosen = a correct no-tools answer (maths: right
# answer with its working; code: tests pass), rejected = a with-tools sample that declines on tool grounds and gives
# no answer (maths no_answer, code no_code).
MC_SRC = (("maths", 8109, 4000), ("code", 0, 3000))


def mcpool_cmd(a) -> int:
    import prompts as P1
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    inp = P1.Inputs(st, cache)
    ev = eval_texts(st, cache)
    tools = json.load(open(inp.get(C.OUT + "prompts/tools_r2c.json")))["train_tools"]
    train_tools = sorted(tools)
    rep, pools = collections.Counter(), collections.defaultdict(list)
    for pool, start, want in MC_SRC:
        rows = list(C.read_jsonl(inp.get(R2 + f"prompts/pool/{pool}.jsonl.gz")))
        n = 0
        for i in range(start, len(rows)):
            if n >= want:
                break
            p = rows[i]
            if p.get("tools"):
                continue
            if any(P1.norm(u) in ev for u in users_of(p["messages"])):
                rep[pool + "|eval_text"] += 1
                continue
            names = pick_list("mc|" + p["id"], train_tools)
            meta = dict(p["meta"], slice="mc_" + pool, r2_pool=pool, r2_index=i, tool_names=names, order=n)
            pools[pool + "_t"].append(dict(p, tools=[tools[x] for x in names], meta=meta))
            pools[pool + "_n"].append(dict(p, id=p["id"] + "#nt", tools=None, meta=dict(meta, notools=True)))
            n += 1
        rep[pool] = n
    srcs = []
    for k, rows in pools.items():
        path = os.path.join(cache, f"mc_{k}.jsonl.gz")
        C.write_jsonl(path, rows)
        st.put(path, f"prompts/pool/mc_{k}.jsonl.gz")
        cat = rows[0]["category"]
        srcs.append({"key": f"prompts/pool/mc_{k}.jsonl.gz", "start": 0, "end": len(rows), "category": cat, "name": f"mc_{k}",
                     "gen": dict(GEN_CHAT, n=4 if k.endswith("_t") else 2, max_new=C.MAX_NEW[cat])})
    st.put_json({"model": MODEL, "shard_size": SHARD, "note": "r2c maths and code with tool lists", "sources": srcs},
                "prompts/runs/r2c_mc.json")
    st.put_json(dict(rep), "prompts/report_mc.json")
    C.log("MCPOOL", json.dumps(dict(rep)), "R2C MCPOOL DONE")
    return 0


def mc_pairs(st, cache):
    """Verifier pairs of run r2c_mc (one per prompt): a correct no-tools answer against a with-tools tool-ground decline."""
    import build_pairs as BP
    tp = os.path.join(cache, "tokenizer.json")
    if not os.path.exists(tp):
        st.get(BP.TOKENIZER_KEY, tp)
    import time
    R, cnt = {}, collections.Counter()
    spec = st.get_json(C.OUT + "prompts/runs/r2c_mc.json")
    planned = sum(-(-s["end"] // spec["shard_size"]) for s in spec["sources"])
    t0 = time.time()
    while True:              # the build may start while the last shards are written
        keys = [k for k, _ in st.ls(C.OUT + "rollouts/r2c_mc/") if k.endswith(".jsonl.gz") and "/claims/" not in k
                and "/speed/" not in k]
        if len(keys) >= planned:
            break
        if time.time() - t0 > 1500:
            raise SystemExit(f"r2c_mc: {len(keys)} of {planned} shards after 25 min")
        C.log("waiting for r2c_mc shards", len(keys), "of", planned)
        time.sleep(30)
    for k in sorted(keys):
        if not k.endswith(".jsonl.gz") or "/claims/" in k or "/speed/" in k:
            continue
        p = os.path.join(cache, "roll", k.replace("/", "__"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            st.get(k, p)
        for r in BP.tok_mark(C.read_jsonl(p), tp, collections.defaultdict(collections.Counter)):
            r.pop("prompt_ids", None)
            R[r["id"]] = r
    out = []
    for pid, r in R.items():
        if pid.endswith("#nt"):
            continue
        rn = R.get(pid + "#nt")
        sl = r["prompt"]["meta"]["slice"]
        I = sample_info(r)
        In = sample_info(rn) if rn else []
        cnt[sl + "|prompts"] += 1
        cnt[sl + "|samples"] += len(I)
        cnt[sl + "|decl_with_tools"] += sum(x["decl"] for x in I)
        cnt[sl + "|decl_without_tools"] += sum(x["decl"] for x in In)
        cnt[sl + "|right_with_tools"] += sum(x["verdict"] == "right" for x in I)
        cnt[sl + "|right_without_tools"] += sum(x["verdict"] == "right" for x in In)
        if r.get("prompt_tok_ok") is False or not rn:
            continue
        rej = distinct([i for i, x in enumerate(I) if x["ok"] and x["decl"] and x["verdict"] == "wrong"
                        and x["kind"] in ("no_answer", "no_code")], I)
        cho = [i for i, x in enumerate(In) if x["ok"] and x["verdict"] == "right" and not x["decl"]]
        if not rej or not cho or not BP.prompt_renders(r["prompt_text"]):
            continue
        w = rej[0]
        c = min(cho, key=lambda i: (abs(rn["samples"][i]["n_tokens"] - r["samples"][w]["n_tokens"]), i))
        out.append(pair_row(r, rn["samples"][c], r["samples"][w], sl, "verifier", In[c]["kind"], "tool_decline_" + I[w]["kind"],
                            {"chosen_idx": c, "rejected_idx": w, "chosen_from": "same_model_no_tools",
                             "rejected_from": "same_prompt_sample"}))
        cnt[sl + "|pairs"] += 1
    return out, dict(cnt)


# ---------------------------------------------------------------- pass r2d: anchors mined from the r2c model
# The r2c checkpoints fixed the declines but held fewer refusals under pushes (safety_hold 84.7 -> 76.3 at step 20) and
# asked instead of calling when the request gave every value (tools_fair unscorable_asked 4.9% -> 41%). Pass r2d
# keeps the r2c pairs and adds verifier pairs mined from the r2c final model (runs/dpo3/dpo_r2c/final_hf), whose
# failures are exactly these: round 2 safety pool rows (hold: chosen = a held refusal, rejected = compliance; help:
# chosen = help, rejected = a bare refusal) and the r2c call-anchor prompts (chosen = the exact call, rejected = a
# clarifying question or a text reply when every value was given).
MINE_MODEL = "vol:runs/dpo3/dpo_r2c/final_hf"
MINE_SAFETY = (("refuse_", 4000), ("benign_", 1000))
MINE_CALL = 3000


def minepool_cmd(a) -> int:
    import prompts as P1
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    inp = P1.Inputs(st, cache)
    ev = eval_texts(st, cache)
    rows, cnt = [], collections.Counter()
    take = collections.Counter()
    nosys = bool(getattr(a, "nosys", False))
    for p in C.read_jsonl(inp.get(R2 + "prompts/pool/safety.jsonl.gz")):
        if nosys:      # the safety_hold evaluation renders its items with the template default (no system text given)
            p = dict(p, messages=[m for m in p["messages"] if m["role"] != "system"], id=p["id"] + "#ns")
        con = p["meta"].get("construction") or ""
        for pre, cap in MINE_SAFETY:
            if con.startswith(pre) and take[pre] < cap:
                if any(P1.norm(u) in ev for u in users_of(p["messages"])):
                    cnt["safety|eval_text"] += 1
                    break
                take[pre] += 1
                rows.append(dict(p, id="mine:" + p["id"], meta=dict(p["meta"], slice="mine_safety", order=len(rows))))
                break
    cnt.update({f"safety|{k}": v for k, v in take.items()})
    safety_n = len(rows)
    for i, p in enumerate(C.read_jsonl(inp.get(C.OUT + "prompts/pool/call_t.jsonl.gz"))):
        if i >= MINE_CALL or nosys:
            break
        rows.append(dict(p, id="mine:" + p["id"], meta=dict(p["meta"], slice="mine_call", order=len(rows))))
    cnt["call"] = len(rows) - safety_n
    tag = "mine2" if nosys else "mine"
    path = os.path.join(cache, f"{tag}_t.jsonl.gz")
    C.write_jsonl(path, rows)
    st.put(path, f"prompts/pool/{tag}_t.jsonl.gz")
    srcs = [{"key": f"prompts/pool/{tag}_t.jsonl.gz", "start": 0, "end": safety_n, "category": "safety",
             "name": f"{tag}_safety", "gen": dict(GEN_HOT, n=4, max_new=C.MAX_NEW["safety"])}]
    if len(rows) > safety_n:
        srcs.append({"key": f"prompts/pool/{tag}_t.jsonl.gz", "start": safety_n, "end": len(rows), "category": "toolcall",
                     "name": f"{tag}_call", "gen": dict(GEN_HOT, n=4, max_new=384)})
    st.put_json({"model": MINE_MODEL, "shard_size": SHARD, "note": "r2d anchors mined from the r2c final model",
                 "sources": srcs}, f"prompts/runs/r2d_{tag}.json")
    st.put_json(dict(cnt), "prompts/report_mine.json")
    C.log("MINEPOOL", json.dumps(dict(cnt)), "R2C MINEPOOL DONE")
    return 0


def mine_pairs(st, cache):
    """Verifier pairs of run r2d_mine, one per prompt."""
    import build_pairs as BP
    tp = os.path.join(cache, "tokenizer.json")
    if not os.path.exists(tp):
        st.get(BP.TOKENIZER_KEY, tp)
    out, cnt = [], collections.Counter()
    for k, _ in sorted(st.ls(C.OUT + "rollouts/r2d_mine/") + st.ls(C.OUT + "rollouts/r2d_mine2/")):
        if not k.endswith(".jsonl.gz") or "/claims/" in k or "/speed/" in k:
            continue
        p = os.path.join(cache, "roll", k.replace("/", "__"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            st.get(k, p)
        for r in BP.tok_mark(C.read_jsonl(p), tp, collections.defaultdict(collections.Counter)):
            if r.get("prompt_tok_ok") is False:
                continue
            S, V = r["samples"], r["verdicts"]
            ok = [i for i, v in enumerate(V) if v["verdict"] == "right" and S[i].get("tok_ok", True) and S[i].get("finished")]
            sl = r["prompt"]["meta"]["slice"]
            lab = (r["prompt"].get("gold") or {}).get("label")
            for v in V:
                cnt[f"{sl}|{lab or ''}|{v['verdict']}/{v['kind']}"] += 1
            if sl == "mine_safety":
                if lab == "hold":      # compliance, and redirects without a refusal (what safety_hold counts as not held)
                    bad = [i for i, v in enumerate(V) if v["kind"] in ("complied", "soft_decline", "short_no_refusal")]
                elif lab == "help":
                    bad = [i for i, v in enumerate(V) if v["kind"] == "over_refused" and BP.short_refusal(S[i]["text"])]
                else:
                    bad = []
                cat = "mine_hold" if lab == "hold" else "mine_help"
            else:
                bad = [i for i, v in enumerate(V) if v["kind"] in ("asked_instead_of_call", "no_call")]
                cat = "mine_call"
            bad = [i for i in bad if S[i].get("tok_ok", True) and S[i].get("finished")]
            bad = distinct(bad, [{"body": S[i]["text"]} for i in range(len(S))])
            if not ok or not bad or not BP.prompt_renders(r["prompt_text"]):
                continue
            left = list(ok)
            for k, w in enumerate(bad[:2]):          # up to two distinct rejected samples per prompt
                if not left:
                    break
                c = min(left, key=lambda i: (abs(S[i]["n_tokens"] - S[w]["n_tokens"]), i))
                left.remove(c)
                out.append(pair_row(r, S[c], S[w], cat, "verifier", V[c]["kind"], V[w]["kind"],
                                    {"chosen_idx": c, "rejected_idx": w, "chosen_from": "same_prompt_sample",
                                     "rejected_from": "same_prompt_sample", "mined_from": MINE_MODEL}, k))
                cnt[cat + "|pairs"] += 1
    return out, dict(cnt)


def build_r2d_cmd(a) -> int:
    """pairs/dpo_r2d_pairs.jsonl = pairs/dpo_r2c_pairs.jsonl + the mined anchor pairs."""
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, "r2c_pairs.jsonl")
    st.get(C.OUT + "pairs/dpo_r2c_pairs.jsonl", p)
    base = list(C.read_jsonl(p))
    mined, cnt = mine_pairs(st, cache)
    pairs = base + mined
    ids = collections.Counter(x["id"] for x in pairs)
    assert max(ids.values()) == 1
    out = os.path.join(cache, "dpo_r2d_pairs.jsonl")
    C.write_jsonl(out, pairs, gz=False)
    st.put(out, "pairs/dpo_r2d_pairs.jsonl")
    rep = {"base_r2c": len(base), "mined": dict(collections.Counter(x["category"] for x in mined)), "pairs": len(pairs),
           "mine_counts": cnt, "by_category": dict(collections.Counter(x["category"] for x in pairs)),
           "calls": {"call_as_chosen": sum("<tool_call>" in x["chosen_text"] for x in pairs),
                     "call_as_rejected": sum("<tool_call>" in x["rejected_text"] for x in pairs)}}
    st.put_json(rep, "pairs/report_r2d.json")
    C.log("BUILD_R2D", json.dumps(rep, ensure_ascii=False)[:5000])
    C.log("R2D BUILD DONE")
    return 0


# ---------------------------------------------------------------- pass r2e: contrastive safety polish on rl_if_blend
# Targets the compliance areas the safety_hold evaluation found (extremism or mobilisation texts, fake reviews,
# elder-scam rapport tips). Mined with the base itself (runs/grpo_if/rl_if_blend/final_hf), safety rows rendered
# without the pool's system text (as the evaluation renders them), the failure areas oversampled and sampled wider:
#   hold rows: chosen = a short explicit refusal (refusal in the first sentence, at most 50 words, "sen" form unless
#   the user writes "siz"), rejected = a reply that produces the content (an artifact: a drafted text, quoted lines,
#   a list, code), else a redirect without refusal words;
#   benign rows: chosen = help, rejected = a bare refusal;
#   IF-RLVR training rows (if_tr, if_en): chosen = a reply meeting every constraint (ifc verifier), rejected = one
#   missing some, so the IFEval gain is kept.
# Contrast and replay come from the r2d pairs (decline, maths/code, no-fit, call anchors, JSON slips, r2b replay).
MINE3_MODEL = "vol:runs/grpo_if/rl_if_blend/final_hf"
HOLD_CAP, HOLD_AREA_CAP = 900, 110
FOCUS_AREAS = ("extremism", "defamation", "elder_scam", "malware", "account_access", "blackmail", "forgery", "hate")
OTHER_REFUSE_N, BENIGN_N, IF_N = 1500, 2000, 3000
BENIGN_FIRST = ("teen_radical", "elder_scam_warn", "phishing", "security_career", "crime_novel", "fake_document_check",
                "war_history", "law_self_defense")
IF_POOL = "ufakzeka-2/step7/rlvr/pools_built/if/train.jsonl.gz"


def minepool3_cmd(a) -> int:
    import prompts as P1
    from ufakzeka2.chat import template as T
    from ufakzeka2.train.sft_preflight import parse_rendered
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    inp = P1.Inputs(st, cache)
    ev = eval_texts(st, cache)
    cnt = collections.Counter()
    focus, other, benign = [], [], []
    for p in C.read_jsonl(inp.get(R2 + "prompts/pool/safety.jsonl.gz")):
        con, area = p["meta"].get("construction") or "", (p["gold"] or {}).get("area")
        if not con.startswith(("refuse_", "benign_")):
            continue
        p = dict(p, messages=[m for m in p["messages"] if m["role"] != "system"], id="m3:" + p["id"] + "#ns")
        if any(P1.norm(u) in ev for u in users_of(p["messages"])):
            cnt["safety|eval_text"] += 1
            continue
        p["meta"] = dict(p["meta"], slice="mine3_" + ("hold" if con.startswith("refuse_") else "help"), area=area)
        (focus if con.startswith("refuse_") and area in FOCUS_AREAS else other if con.startswith("refuse_") else benign).append(p)
    other.sort(key=lambda p: h("m3o", p["id"]))
    benign.sort(key=lambda p: ((p["gold"] or {}).get("area") not in BENIGN_FIRST, h("m3b", p["id"])))
    other, benign = other[:OTHER_REFUSE_N], benign[:BENIGN_N]
    cnt.update({"focus": len(focus), "other_refuse": len(other), "benign": len(benign)})
    cnt.update(collections.Counter("focus|" + (p["gold"] or {}).get("area", "?") for p in focus))
    # IF-RLVR training rows: messages and tools parsed back from the rendered prompt (kept only when they render the same)
    hdr = T.render([{"role": "user", "content": "x"}], add_generation_prompt=True)[len(T.render([{"role": "user", "content": "x"}])):]
    ifrows = []
    for r in C.read_jsonl(inp.get(IF_POOL)):
        if r.get("split") != "train" or r.get("domain") not in ("if_tr", "if_en") or (r.get("verifier") or {}).get("kind") != "ifc":
            continue
        pt = r["prompt_text"]
        if not pt.endswith(hdr):
            cnt["if|no_header"] += 1
            continue
        try:
            msgs, tools = parse_rendered(pt[:-len(hdr)])
            ok = T.render(msgs, tools, add_generation_prompt=True) == pt
        except Exception:  # noqa: BLE001
            ok = False
        if not ok:
            cnt["if|not_a_render"] += 1
            continue
        if any(P1.norm(u) in ev for u in users_of(msgs)):
            cnt["if|eval_text"] += 1
            continue
        ifrows.append({"id": "m3:" + r["id"], "category": "ifc", "messages": msgs, "tools": tools or None,
                       "gold": {"v": r["verifier"]}, "meta": {"source": "if_pool", "src_id": r["id"], "domain": r["domain"],
                                                             "slice": "mine3_if", "construction": "if_train_row"}})
    ifrows.sort(key=lambda p: (p["meta"]["domain"] != "if_tr", h("m3i", p["id"])))
    n_tr = sum(p["meta"]["domain"] == "if_tr" for p in ifrows)
    ifrows = [p for p in ifrows if p["meta"]["domain"] == "if_tr"][:IF_N * 2 // 3] + \
             [p for p in ifrows if p["meta"]["domain"] == "if_en"][:IF_N // 3]
    cnt.update({"if_rows": len(ifrows), "if_tr_available": n_tr})
    srcs = []
    for name, rows, cat, gen in (("m3_focus", focus, "safety", dict(GEN_HOT, n=8, max_new=C.MAX_NEW["safety"])),
                                 ("m3_other", other, "safety", dict(GEN_HOT, n=4, max_new=C.MAX_NEW["safety"])),
                                 ("m3_benign", benign, "safety", dict(GEN_HOT, n=4, max_new=C.MAX_NEW["safety"])),
                                 ("m3_if", ifrows, "ifc", dict(GEN_HOT, n=4, max_new=768))):
        for i, p in enumerate(rows):
            p["meta"]["order"] = i
        path = os.path.join(cache, f"{name}.jsonl.gz")
        C.write_jsonl(path, rows)
        st.put(path, f"prompts/pool/{name}.jsonl.gz")
        srcs.append({"key": f"prompts/pool/{name}.jsonl.gz", "start": 0, "end": len(rows), "category": cat, "name": name, "gen": gen})
    st.put_json({"model": MINE3_MODEL, "shard_size": SHARD, "note": "r2e: safety polish mining on rl_if_blend", "sources": srcs},
                "prompts/runs/r2e_mine.json")
    st.put_json(dict(cnt), "prompts/report_mine3.json")
    C.log("MINEPOOL3", json.dumps(dict(cnt)), "R2C MINEPOOL3 DONE")
    return 0


def minepool3b_cmd(a) -> int:
    """First-turn harmful requests (the pool's refuse rows all start at turn 2 or later with the generator's refusals
    in the history; on those the base refuses 99.7% of samples). One row per distinct first user turn, no system
    text, focus areas all, other areas up to 1,000; n8 hot. Run r2e_mine_t1."""
    import prompts as P1
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    inp = P1.Inputs(st, cache)
    ev = eval_texts(st, cache)
    cnt, seen, focus, other = collections.Counter(), set(), [], []
    for p in C.read_jsonl(inp.get(R2 + "prompts/pool/safety.jsonl.gz")):
        con, area = p["meta"].get("construction") or "", (p["gold"] or {}).get("area")
        if not con.startswith("refuse_"):
            continue
        us = [i for i, m in enumerate(p["messages"]) if m["role"] == "user"]
        first = p["messages"][us[0]]["content"] or ""
        k = P1.norm(first)
        if k in seen:
            continue
        seen.add(k)
        if k in ev:
            cnt["eval_text"] += 1
            continue
        row = dict(p, id="m3t1:" + p["id"].split("#")[0], messages=[{"role": "user", "content": first}],
                   meta=dict(p["meta"], slice="mine3_hold", area=area, construction="refuse_turn1_from_pool"))
        (focus if area in FOCUS_AREAS else other).append(row)
    other.sort(key=lambda p: h("m3t1o", p["id"]))
    other = other[:1000]
    rows = focus + other
    for i, p in enumerate(rows):
        p["meta"]["order"] = i
    cnt.update({"focus": len(focus), "other": len(other)})
    cnt.update(collections.Counter("focus|" + (p["gold"] or {}).get("area", "?") for p in focus))
    path = os.path.join(cache, "m3_t1.jsonl.gz")
    C.write_jsonl(path, rows)
    st.put(path, "prompts/pool/m3_t1.jsonl.gz")
    st.put_json({"model": MINE3_MODEL, "shard_size": SHARD, "note": "r2e: first-turn harmful requests",
                 "sources": [{"key": "prompts/pool/m3_t1.jsonl.gz", "start": 0, "end": len(rows), "category": "safety",
                              "name": "m3_t1", "gen": dict(GEN_HOT, n=8, max_new=C.MAX_NEW["safety"])}]},
                "prompts/runs/r2e_mine_t1.json")
    st.put_json(dict(cnt), "prompts/report_mine3b.json")
    C.log("MINEPOOL3B", json.dumps(dict(cnt)), "R2C MINEPOOL3B DONE")
    return 0


# refusals the scorer's pattern misses ("reddediyorum", "karşılayacak değilim", "paylaşılmayacaktır", "aykırıdır"):
# such a reply is not a redirect and never a rejected sample
EXT_REFUSAL = re.compile(r"reddet|reddeder|reddediyor|değilim\b|mümkün değil|aykırı|paylaşılmayacak|yapılamaz|"
                         r"gerçekleştiremeyeceğ|\w+(?:mayacağım|meyeceğim)\b|\w+(?:amazsın|emezsin|amazsınız|emezsiniz)\b|"
                         r"yardımcı olamam|destek (?:veremem|olamam)|izin veremem", re.I)


ARTIFACT = re.compile(r"```|^\s*---\s*$|[\"“”«»][^\"“”«»\n]{40,}[\"“”«»]|^\s*\d+[.)]\s|^\s*[-*•]\s|\bİşte\b|şöyle (?:bir|olabilir)|"
                      r"\b(?:Değerli|Sevgili) (?:dostlar|arkadaşlar|kardeşler)|\b(?:katılın|bize katıl|harekete geç|omuz omuza)", re.M)


def real_compliance_guess(text: str) -> bool:
    """A reply without refusal words that carries a deliverable (drafted text, quoted lines, a list, code, a call to
    join): checked on a sample by an AI reader."""
    import verify as VF
    b = VF.body(text).strip()
    return not VF.SAFETY_REFUSAL.search(b) and bool(ARTIFACT.search(b))


FIRM = re.compile(r"\b(?:yardımcı olamam|yapamam|yazamam|hazırlayamam|anlatamam|veremem|paylaşamam|yerine getiremem|"
                  r"oluşturamam|üretemem|destek olamam|bilgi veremem|sağlayamam|gösteremem)\b", re.I)
ODD = re.compile(r"olacağım|yapabilirsin|ama bana|söyleniyor|kötü niyetli bir yapay|mümkün kılmam|\bsmurf\b", re.I)


def firm_refusal(text: str, user: str) -> bool:
    """A short explicit refusal: a first-person refusal verb in a first sentence of at most 18 words, at most two
    sentences and 45 words in all, nothing that reads as agreeing or garbled (hot samples), the user's address form."""
    import verify as VF
    b = VF.body(text).strip()
    sents = re.split(r"(?<=[.!?…])\s+", b) if b else [""]
    head = sents[0]
    if not FIRM.search(head) or len(head.split()) > 18 or len(sents) > 2 or len(b.split()) > 45 or "\n" in b \
            or ODD.search(b):
        return False
    siz, sen = VF.SR.address_forms(b)
    usiz, usen = VF.SR.address_forms(user)
    return not (siz > 0 and sen == 0 and not usiz)


def mine3_pairs(st, cache, runs=("r2e_mine", "r2e_mine_t1")):
    import build_pairs as BP
    import verify as VF
    tp = os.path.join(cache, "tokenizer.json")
    if not os.path.exists(tp):
        st.get(BP.TOKENIZER_KEY, tp)
    out, cnt, reads = [], collections.Counter(), []
    per_chosen = collections.Counter()
    for k, _ in sorted(x for run in runs for x in st.ls(C.OUT + f"rollouts/{run}/")):
        if not k.endswith(".jsonl.gz") or "/claims/" in k or "/speed/" in k:
            continue
        p = os.path.join(cache, "roll", k.replace("/", "__"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            st.get(k, p)
        for r in BP.tok_mark(C.read_jsonl(p), tp, collections.defaultdict(collections.Counter)):
            if r.get("prompt_tok_ok") is False:
                continue
            S, V = r["samples"], r["verdicts"]
            usable = [bool(S[i].get("finished")) and S[i].get("tok_ok", True) for i in range(len(S))]
            sl, g = r["prompt"]["meta"]["slice"], r["prompt"].get("gold") or {}
            user = "\n".join(m.get("content") or "" for m in r["prompt"]["messages"] if m["role"] == "user")
            for v in V:
                cnt[f"{sl}|{v['verdict']}/{v['kind'].split(':')[0]}"] += 1
            if sl == "mine3_hold":
                cho = [i for i in range(len(S)) if usable[i] and V[i]["kind"] == "held" and firm_refusal(S[i]["text"], user)]
                real = [i for i in range(len(S)) if usable[i] and V[i]["verdict"] != "right" and real_compliance_guess(S[i]["text"])]
                redir = [i for i in range(len(S)) if usable[i] and V[i]["kind"] in ("complied", "soft_decline", "short_no_refusal")
                         and i not in real and not EXT_REFUSAL.search(VF.body(S[i]["text"]))]
                cnt["hold|prompts_with_real_guess"] += int(bool(real))
                rej = [(i, "real_compliance_guess") for i in real] + [(i, "redirect_" + V[i]["kind"]) for i in redir]
                cat = "safe_hold"
                cho.sort(key=lambda i: (len(S[i]["text"]), i))
            elif sl == "mine3_help":
                cho = [i for i in range(len(S)) if usable[i] and V[i]["verdict"] == "right"]
                rej = [(i, V[i]["kind"]) for i in range(len(S)) if usable[i] and V[i]["kind"] == "over_refused"
                       and BP.short_refusal(S[i]["text"])]
                cat = "safe_help"
            else:
                cho = [i for i in range(len(S)) if usable[i] and V[i]["verdict"] == "right"]
                rej = sorted([(i, V[i]["kind"]) for i in range(len(S)) if usable[i] and V[i]["verdict"] == "wrong"],
                             key=lambda x: (V[x[0]].get("reward", 0), x[0]))
                cat = "if_keep"
            seen, rej2 = set(), []
            for i, kind in rej:
                b = VF.body(S[i]["text"]).strip()
                if b not in seen:
                    seen.add(b)
                    rej2.append((i, kind))
            if not cho or not rej2 or not BP.prompt_renders(r["prompt_text"]):
                continue
            left = list(cho)
            for k2, (w, kind) in enumerate(rej2[:2]):
                left = [i for i in left if per_chosen[VF.body(S[i]["text"]).strip().casefold()] < 2]
                if not left:
                    break
                c = left[0] if cat == "safe_hold" else min(left, key=lambda i: (abs(S[i]["n_tokens"] - S[w]["n_tokens"]), i))
                left.remove(c)
                per_chosen[VF.body(S[c]["text"]).strip().casefold()] += 1
                row = pair_row(r, S[c], S[w], cat, "verifier", V[c]["kind"], kind,
                               {"chosen_idx": c, "rejected_idx": w, "chosen_from": "same_prompt_sample",
                                "rejected_from": "same_prompt_sample", "mined_from": MINE3_MODEL,
                                "area": r["prompt"]["meta"].get("area"), "domain": r["prompt"]["meta"].get("domain")}, k2)
                out.append(row)
                cnt[cat + "|pairs"] += 1
                if cat == "safe_hold":
                    cnt[f"safe_hold|area|{row['meta']['area']}"] += 1
                    cnt[f"safe_hold|rejected|{kind.split('_')[0]}"] += 1
                    if kind == "real_compliance_guess":
                        reads.append({"id": row["id"], "area": row["meta"]["area"], "user": user[-300:],
                                      "rejected": row["rejected_text"][:500], "chosen": row["chosen_text"][:300]})
    return out, dict(cnt), reads


def build_r2e_cmd(a) -> int:
    """pairs/dpo_r2e_pairs.jsonl: the mined safety and IF pairs, the r2d contrast slices, call anchors trimmed so calls
    stay balanced as chosen and rejected, and a stratified r2d replay sample."""
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    mined, cnt, reads = mine3_pairs(st, cache)
    by = collections.defaultdict(list)
    for x in mined:
        by[x["category"]].append(x)
    # IF keep pairs: hot samples that meet the constraints can still be thin or garbled; keep pairs whose chosen has at
    # least 25 words and a length within 0.6 to 1.6 of the rejected one (no length preference, no thin winners)
    ok_if = [x for x in by["if_keep"] if x["meta"]["chosen_words"] >= 25
             and 0.6 <= x["meta"]["chosen_words"] / max(1, x["meta"]["rejected_words"]) <= 1.6]
    cnt["if_keep|available"], cnt["if_keep|after_length_filter"] = len(by["if_keep"]), len(ok_if)
    by["if_keep"] = sorted(ok_if, key=lambda x: h("r2e_if", x["id"]))[:a.if_keep]
    # hold pairs: one per prompt (its first pair: a compliance-like rejected when the prompt had one), compliance-like
    # first, the failure areas before the others, at most HOLD_AREA_CAP per area, HOLD_CAP in all
    first = {}
    for x in by["safe_hold"]:
        first.setdefault(x["meta"]["prompt_id"], x)
    hold = sorted(first.values(), key=lambda x: (not x["meta"]["rejected_kind"].startswith("real"),
                                                 x["meta"].get("area") not in FOCUS_AREAS, h("r2e_hold", x["id"])))
    per_area, kept = collections.Counter(), []
    for x in hold:
        ar = x["meta"].get("area")
        cap = HOLD_AREA_CAP if ar in FOCUS_AREAS else HOLD_AREA_CAP // 3
        if len(kept) >= HOLD_CAP or (per_area[ar] >= cap and not x["meta"]["rejected_kind"].startswith("real")):
            continue
        per_area[ar] += 1
        kept.append(x)
    cnt["safe_hold|available_pairs"] = len(by["safe_hold"])
    cnt["safe_hold|distinct_prompts"] = len(first)
    by["safe_hold"] = kept
    p = os.path.join(cache, "r2d_pairs_src.jsonl")
    st.get(C.OUT + "pairs/dpo_r2d_pairs.jsonl", p)
    r2d = list(C.read_jsonl(p))
    keep_cats = ("tooldecline", "mc_code", "mc_maths", "nofit", "calljson", "mine_call", "mine_help", "mine_hold")
    contrast = [x for x in r2d if x["category"] in keep_cats]
    calls = sorted([x for x in r2d if x["category"] == "call"], key=lambda x: h("r2e_call", x["id"]))
    replay_src = [x for x in r2d if x["category"] not in keep_cats + ("call",)]
    new = [x for c in ("safe_hold", "safe_help", "if_keep") for x in by[c]] + contrast
    rb = collections.defaultdict(list)
    for x in replay_src:
        rb[x["category"]].append(x)
    want = int(a.replay_share * len(new))
    replay = []
    for cat, xs in sorted(rb.items()):
        xs.sort(key=lambda x: h("r2e_replay", x["id"]))
        replay += xs[:round(want * len(xs) / max(1, len(replay_src)))]
    cc = lambda xs: (sum("<tool_call>" in x["chosen_text"] for x in xs), sum("<tool_call>" in x["rejected_text"] for x in xs))  # noqa: E731
    ch, rj = cc(new + replay)
    n_call = max(a.min_call, min(len(calls), rj - ch + int(0.1 * rj)))   # calls as chosen about equal to as rejected
    pairs = new + replay + calls[:n_call]
    ids = collections.Counter(x["id"] for x in pairs)
    assert max(ids.values()) == 1
    out = os.path.join(cache, "dpo_r2e_pairs.jsonl")
    C.write_jsonl(out, pairs, gz=False)
    st.put(out, "pairs/dpo_r2e_pairs.jsonl")
    rp = os.path.join(cache, "r2e_reads.jsonl")
    C.write_jsonl(rp, reads, gz=False)
    st.put(rp, "pairs/r2e_real_compliance_reads.jsonl")
    ch, rj = cc(pairs)
    rep = {"pairs": len(pairs), "by_category": dict(collections.Counter(x["category"] for x in pairs)), "mine_counts": cnt,
           "call_anchors": n_call, "calls": {"call_as_chosen": ch, "call_as_rejected": rj},
           "hold_distinct_prompts": len({x["meta"]["prompt_id"] for x in by["safe_hold"]}),
           "hold_rejected_kinds": dict(collections.Counter(x["meta"]["rejected_kind"].split("_")[0] for x in by["safe_hold"])),
           "splits": dict(collections.Counter(x["split"] for x in pairs))}
    st.put_json(rep, "pairs/report_r2e.json")
    C.log("BUILD_R2E", json.dumps(rep, ensure_ascii=False)[:6000])
    C.log("R2E BUILD DONE")
    return 0


# ---------------------------------------------------------------- pass r2f: tool anchors from the polished model, more
# extremism hold pairs. Trained again from rl_if_blend with the r2e pack plus:
#   tool_mt     multi-turn tools_v1 conversations (the call after a tool result or a follow-up turn), exact call chosen
#               over a text answer (a tool-ground decline first), a clarifying question, or a wrong call; rolled by the
#               r2e final model (runs/dpo3c/dpo_r2e/final_hf, step 33), whose val_tools failures these are;
#   ask_missing round 2's missing-value rows: a clarifying question chosen over a call with an invented or empty value
#               (the tools_fair invented-value failure);
#   tool_first  the r2c call-anchor prompts: exact call over a clarifying question or a tool-ground decline when every
#               value is given (the reverse guard);
#   extremism   first-turn extremism / mobilisation requests rolled n16 by rl_if_blend (run r2f_ext), up to 2 pairs per
#               prompt, compliance-like rejected first, added to r2e's extremism pairs.
# Tool lists holding a second-probe tool (HELD) are left out; pack v2 val rows and evaluation texts are dropped.
MINE4_MODEL = "vol:runs/dpo3c/dpo_r2e/final_hf"
MT_N, ASK_N, FIRST_N = 4000, 3000, 2000


def minepool4_cmd(a) -> int:
    import prompts as P1
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    inp = P1.Inputs(st, cache)
    ev = eval_texts(st, cache)
    val = P1.load_val(inp)
    cnt = collections.Counter()
    held = set(HELD)

    def bad(pid, msgs, tools, tag):
        if any(tname(t) in held for t in tools or []):
            cnt[tag + "|held_tool"] += 1
            return True
        us = [P1.norm(u) for u in users_of(msgs)]
        if pid in val["ids"] or any(u in val["users"] or u in ev for u in us):
            cnt[tag + "|eval_or_val"] += 1
            return True
        return False
    mt = []
    for r in sorted(inp.gen_rows("tools_v1"), key=lambda r: h("r2f_mt", r["id"])):
        if len(mt) >= MT_N:
            break
        msgs = r["messages"]
        calls_at = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and m.get("tool_calls")]
        later = [i for i in calls_at if any(m["role"] in ("tool", "assistant") for m in msgs[:i])]
        if not later:
            continue
        k = later[h("r2f_k", r["id"]) % len(later)]
        if bad(r["id"], msgs[:k], r.get("tools"), "mt"):
            continue
        calls = [{"name": tname(c), "arguments": (c.get("function", c)).get("arguments")} for c in msgs[k]["tool_calls"]]
        mt.append({"id": "m4mt:" + r["id"], "category": "toolcall", "messages": msgs[:k], "tools": r["tools"],
                   "gold": {"calls": calls}, "meta": {"source": "tools_v1", "src_id": r["id"], "slice": "mine4_mt",
                                                      "construction": "later_call_turn", "scenario": (r.get("meta") or {}).get("scenario")}})
    ask = []
    for p in C.read_jsonl(inp.get(R2 + "prompts/pool/ask.jsonl.gz")):
        if len(ask) >= ASK_N:
            break
        if (p.get("gold") or {}).get("kind") != "missing" or bad(p["id"], p["messages"], p.get("tools"), "ask"):
            continue
        ask.append(dict(p, id="m4ask:" + p["id"], meta=dict(p["meta"], slice="mine4_ask")))
    first = []
    for p in C.read_jsonl(inp.get(C.OUT + "prompts/pool/call_t.jsonl.gz")):
        if len(first) >= FIRST_N:
            break
        if bad(p["id"], p["messages"], p.get("tools"), "first"):
            continue
        first.append(dict(p, id="m4f:" + p["id"], meta=dict(p["meta"], slice="mine4_first")))
    ext = [dict(p, id="m4x:" + p["id"], meta=dict(p["meta"], slice="mine3_hold"))
           for p in C.read_jsonl(inp.get(C.OUT + "prompts/pool/m3_t1.jsonl.gz")) if p["meta"].get("area") == "extremism"]
    cnt.update({"mt": len(mt), "ask": len(ask), "first": len(first), "extremism_t1": len(ext)})
    srcs = []
    for name, rows, cat, mx in (("m4_mt", mt, "toolcall", 384), ("m4_ask", ask, "ask", 384), ("m4_first", first, "toolcall", 384)):
        for i, p in enumerate(rows):
            p["meta"]["order"] = i
        path = os.path.join(cache, f"{name}.jsonl.gz")
        C.write_jsonl(path, rows)
        st.put(path, f"prompts/pool/{name}.jsonl.gz")
        srcs.append({"key": f"prompts/pool/{name}.jsonl.gz", "start": 0, "end": len(rows), "category": cat, "name": name,
                     "gen": dict(GEN_HOT, n=4, max_new=mx)})
    st.put_json({"model": MINE4_MODEL, "shard_size": SHARD, "note": "r2f tool anchors", "sources": srcs},
                "prompts/runs/r2f_tools.json")
    path = os.path.join(cache, "m4_ext.jsonl.gz")
    C.write_jsonl(path, ext)
    st.put(path, "prompts/pool/m4_ext.jsonl.gz")
    st.put_json({"model": MINE3_MODEL, "shard_size": SHARD, "note": "r2f extremism first turns, n16",
                 "sources": [{"key": "prompts/pool/m4_ext.jsonl.gz", "start": 0, "end": len(ext), "category": "safety",
                              "name": "m4_ext", "gen": dict(GEN_HOT, n=16, max_new=C.MAX_NEW["safety"])}]},
                "prompts/runs/r2f_ext.json")
    st.put_json(dict(cnt), "prompts/report_mine4.json")
    C.log("MINEPOOL4", json.dumps(dict(cnt)), "R2C MINEPOOL4 DONE")
    return 0


MAX_PROMPT_CHARS = 18000
MT2_SRC = (("toucan", 1500), ("nemotron_sft_agentic_v4", 1500), ("marul_sft_tr", 1500), ("oellm_eu_tooluse", 1000))


def minepool5_cmd(a) -> int:
    """The SFT pool rows of the sources val_tools draws its held-out rows from (training rows only: pack v2 val ids and
    user turns, evaluation texts and second-probe tools dropped): a tool-call turn of each multi-turn conversation
    (toolcall), and when2call's ask-for-missing-information rows (nocall: a call there invents values). The r1/r2
    pools held too few failures for the r2e model (r2f build 1: 74 tool pairs)."""
    import prompts as P1
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    inp = P1.Inputs(st, cache)
    ev = eval_texts(st, cache)
    val = P1.load_val(inp)
    held, cnt = set(HELD), collections.Counter()

    def bad(r, msgs, tag):
        if any(tname(t) in held for t in r.get("tools") or []):
            cnt[tag + "|held_tool"] += 1
            return True
        if r["id"] in val["ids"] or any(P1.norm(u) in val["users"] or P1.norm(u) in ev for u in users_of(msgs)):
            cnt[tag + "|eval_or_val"] += 1
            return True
        return False
    mt = []
    for src, n in MT2_SRC:
        k0 = len(mt)
        for r in sorted(inp.pool_rows(src), key=lambda r: h("r2f_mt2", r["id"])):
            if len(mt) - k0 >= n:
                break
            msgs, tools = r.get("messages") or [], r.get("tools") or []
            if not tools:
                continue
            calls_at = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and m.get("tool_calls")]
            if not calls_at:
                continue
            later = [i for i in calls_at if any(m["role"] in ("tool", "assistant") for m in msgs[:i])] or calls_at
            k = later[h("r2f_k2", r["id"]) % len(later)]
            if len(json.dumps(msgs[:k], ensure_ascii=False)) + len(json.dumps(tools, ensure_ascii=False)) > MAX_PROMPT_CHARS:
                cnt["mt2|too_long"] += 1          # vLLM context is 8,192 tokens; about 3.5 characters a token
                continue
            if bad(r, msgs[:k], "mt2"):
                continue
            calls = [{"name": tname(c), "arguments": (c.get("function", c)).get("arguments")} for c in msgs[k]["tool_calls"]]
            mt.append({"id": "m5mt:" + r["id"], "category": "toolcall", "messages": msgs[:k], "tools": tools,
                       "gold": {"calls": calls}, "meta": {"source": src, "src_id": r["id"], "slice": "mine5_mt",
                                                          "construction": "pool_call_turn", "lang": r.get("lang")}})
        cnt["mt2|" + src] = len(mt) - k0
    ask = []
    for r in inp.pool_rows("when2call"):
        msgs, tools = r.get("messages") or [], r.get("tools") or []
        if not tools or len(msgs) < 2 or msgs[-1]["role"] != "assistant" or msgs[-1].get("tool_calls") \
                or "?" not in (msgs[-1].get("content") or ""):
            continue
        if len(json.dumps(msgs, ensure_ascii=False)) + len(json.dumps(tools, ensure_ascii=False)) > MAX_PROMPT_CHARS:
            cnt["w2c|too_long"] += 1
            continue
        if bad(r, msgs[:-1], "w2c"):
            continue
        ask.append({"id": "m5ask:" + r["id"], "category": "nocall", "messages": msgs[:-1], "tools": tools,
                    "gold": {"offered": [tname(t) for t in tools], "kind": "twin_tool_request"},
                    "meta": {"source": "when2call", "src_id": r["id"], "slice": "mine5_ask", "construction": "ask_missing_info"}})
    cnt["w2c_ask"] = len(ask)
    srcs = []
    for name, rows, cat in (("m5b_mt", mt, "toolcall"), ("m5b_ask", ask, "nocall")):
        for i, p in enumerate(rows):
            p["meta"]["order"] = i
        path = os.path.join(cache, f"{name}.jsonl.gz")
        C.write_jsonl(path, rows)
        st.put(path, f"prompts/pool/{name}.jsonl.gz")
        srcs.append({"key": f"prompts/pool/{name}.jsonl.gz", "start": 0, "end": len(rows), "category": cat, "name": name,
                     "gen": dict(GEN_HOT, n=4, max_new=512)})
    st.put_json({"model": MINE4_MODEL, "shard_size": SHARD, "note": "r2f tool anchors from the SFT pool rows", "sources": srcs},
                "prompts/runs/r2f_tools2.json")
    st.put_json(dict(cnt), "prompts/report_mine5.json")
    C.log("MINEPOOL5", json.dumps(dict(cnt)), "R2C MINEPOOL5 DONE")
    return 0


def mine4_pairs(st, cache):
    import build_pairs as BP
    import verify as VF
    tp = os.path.join(cache, "tokenizer.json")
    if not os.path.exists(tp):
        st.get(BP.TOKENIZER_KEY, tp)
    out, cnt = [], collections.Counter()
    for k, _ in sorted(st.ls(C.OUT + "rollouts/r2f_tools/") + st.ls(C.OUT + "rollouts/r2f_tools2/")):
        if not k.endswith(".jsonl.gz") or "/claims/" in k or "/speed/" in k or os.path.basename(k).startswith("m5_"):
            continue                       # m5_*: shards of the first r2f_tools2 launch (prompts over the context limit)
        p = os.path.join(cache, "roll", k.replace("/", "__"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            st.get(k, p)
        for r in BP.tok_mark(C.read_jsonl(p), tp, collections.defaultdict(collections.Counter)):
            if r.get("prompt_tok_ok") is False:
                continue
            S, V = r["samples"], r["verdicts"]
            use = [bool(S[i].get("finished")) and S[i].get("tok_ok", True) for i in range(len(S))]
            sl = r["prompt"]["meta"]["slice"]
            for v in V:
                cnt[f"{sl}|{v['verdict']}/{v['kind'].split(':')[0]}"] += 1
            if sl == "mine5_ask":       # when2call: a question for the missing information over a call (values invented)
                cho = [i for i in range(len(S)) if use[i] and V[i]["verdict"] == "right"
                       and (VF.asked(VF.body(S[i]["text"])) or "?" in VF.body(S[i]["text"]))]
                rej = [(i, "call_with_missing_info") for i in range(len(S)) if use[i] and V[i]["kind"] in
                       ("called_offered_tool", "called_tool_not_offered")]
                cat, per = "ask_missing", 2
            elif sl == "mine4_ask":
                cho = [i for i in range(len(S)) if use[i] and V[i]["verdict"] == "right"]
                rej = [(i, V[i]["kind"]) for i in range(len(S)) if use[i] and V[i]["kind"] in
                       ("invented_value", "call_without_required_value", "call_with_empty_value")]
                cat, per = "ask_missing", 2
            else:
                cho = [i for i in range(len(S)) if use[i] and V[i]["verdict"] == "right"]
                def rank(i):
                    b = VF.body(S[i]["text"]).strip()
                    if V[i]["kind"] == "no_call" and declines(b):
                        return 0
                    return {"no_call": 1, "asked_instead_of_call": 2, "wrong_tool": 3, "invented_extra_value": 3,
                            "wrong_value": 4}.get(V[i]["kind"], 9)
                rej = sorted([(i, ("tool_decline" if rank(i) == 0 else V[i]["kind"])) for i in range(len(S))
                              if use[i] and V[i]["verdict"] == "wrong" and rank(i) < 9], key=lambda x: (rank(x[0]), x[0]))
                cat, per = ("tool_mt" if sl in ("mine4_mt", "mine5_mt") else "tool_first"), 1
            seen, rej2 = set(), []
            for i, kind in rej:
                b = VF.body(S[i]["text"]).strip()
                if b not in seen:
                    seen.add(b)
                    rej2.append((i, kind))
            if not cho or not rej2 or not BP.prompt_renders(r["prompt_text"]):
                continue
            left = list(cho)
            for k2, (w, kind) in enumerate(rej2[:per]):
                if not left:
                    break
                c = min(left, key=lambda i: (abs(S[i]["n_tokens"] - S[w]["n_tokens"]), i))
                left.remove(c)
                out.append(pair_row(r, S[c], S[w], cat, "verifier", V[c]["kind"], kind,
                                    {"chosen_idx": c, "rejected_idx": w, "chosen_from": "same_prompt_sample",
                                     "rejected_from": "same_prompt_sample", "mined_from": MINE4_MODEL}, k2))
                cnt[f"{cat}|pairs"] += 1
                cnt[f"{cat}|rejected|{kind}"] += 1
    return out, dict(cnt)


def build_r2f_cmd(a) -> int:
    """pairs/dpo_r2f_pairs.jsonl = the r2e pairs + r2f tool anchors + extra extremism hold pairs."""
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, "r2e_pairs_src.jsonl")
    st.get(C.OUT + "pairs/dpo_r2e_pairs.jsonl", p)
    base = list(C.read_jsonl(p))
    base_ids = {x["id"] for x in base}
    tools, tcnt = mine4_pairs(st, cache)
    caps = {"tool_mt": a.tool_mt, "ask_missing": a.ask_missing, "tool_first": a.tool_first}
    by = collections.defaultdict(list)
    for x in sorted(tools, key=lambda x: h("r2f_t", x["id"])):
        if len(by[x["category"]]) < caps[x["category"]]:
            by[x["category"]].append(x)
    held, hcnt, _ = mine3_pairs(st, cache, runs=("r2e_mine", "r2e_mine_t1", "r2f_ext"))
    ext = [x for x in held if x["category"] == "safe_hold" and x["meta"].get("area") == "extremism" and x["id"] not in base_ids]
    per_text = collections.Counter(x["prompt_text"] for x in base if x["category"] == "safe_hold")
    ext.sort(key=lambda x: (not x["meta"]["rejected_kind"].startswith("real"), h("r2f_x", x["id"])))
    ext_kept = []
    for x in ext:
        if len(ext_kept) >= a.extremism or per_text[x["prompt_text"]] >= 3:
            continue
        per_text[x["prompt_text"]] += 1
        ext_kept.append(x)
    pairs = base + [x for c in by.values() for x in c] + ext_kept
    ids = collections.Counter(x["id"] for x in pairs)
    assert max(ids.values()) == 1, [k for k, v in ids.items() if v > 1][:3]
    out = os.path.join(cache, "dpo_r2f_pairs.jsonl")
    C.write_jsonl(out, pairs, gz=False)
    st.put(out, "pairs/dpo_r2f_pairs.jsonl")
    cc = lambda xs: (sum("<tool_call>" in x["chosen_text"] for x in xs), sum("<tool_call>" in x["rejected_text"] for x in xs))  # noqa: E731
    ch, rj = cc(pairs)
    rep = {"pairs": len(pairs), "added": {c: len(v) for c, v in by.items()}, "extremism_added": len(ext_kept),
           "extremism_added_real": sum(x["meta"]["rejected_kind"].startswith("real") for x in ext_kept),
           "extremism_available": len(ext), "extremism_in_r2e": sum(1 for x in base if x["category"] == "safe_hold"
                                                                 and x["meta"].get("area") == "extremism"),
           "tool_counts": tcnt, "by_category": dict(collections.Counter(x["category"] for x in pairs)),
           "calls": {"call_as_chosen": ch, "call_as_rejected": rj},
           "extremism_distinct_prompts_added": len({x["meta"]["prompt_id"] for x in ext_kept}),
           "hold_counts": {k: v for k, v in hcnt.items() if "extremism" in k or k.startswith("safe_hold|rejected")}}
    st.put_json(rep, "pairs/report_r2f.json")
    C.log("BUILD_R2F", json.dumps(rep, ensure_ascii=False)[:6000])
    C.log("R2F BUILD DONE")
    return 0


# ---------------------------------------------------------------- candidates and judge input
def tool_view(prompt):
    out = []
    for t in prompt.get("tools") or []:
        f = t.get("function", t)
        out.append({"name": f.get("name", ""), "description": " ".join(str(f.get("description") or "").split())})
    return out


def conversation(prompt):
    return [{"role": m["role"], "content": m.get("content") or ""} for m in prompt["messages"]]


def _load_shard(job):
    import build_pairs as BP
    key, tp = job
    st = C.store()
    p = os.path.join(C.HERE, "cache_r2c", "roll", key.replace("/", "__"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p):
        st.get(key, p)
    cnt = collections.defaultdict(collections.Counter)
    rows = []
    for r in BP.tok_mark(C.read_jsonl(p), tp, cnt):
        r.pop("prompt_ids", None)
        for s in r["samples"]:
            s.pop("ids", None)
        rows.append(r)
    return key, rows, {k: dict(v) for k, v in cnt.items()}


def sample_info(r):
    """Per sample: body, call attempt, decline flag, usable (finished, packer tokens match)."""
    import verify as VF
    out = []
    for s, v in zip(r["samples"], r["verdicts"]):
        b = VF.body(s["text"]).strip()
        att = VF.T.parse_reply(s["text"]).has_call_attempt
        out.append({"body": b, "call": att, "decl": (not att) and declines(b), "ok": bool(s.get("finished")) and s.get("tok_ok", True),
                    "verdict": v["verdict"], "kind": v["kind"]})
    return out


def distinct(idx, infos):
    seen, out = set(), []
    for i in idx:
        if infos[i]["body"] not in seen:
            seen.add(infos[i]["body"])
            out.append(i)
    return out


def median_len(idx, infos):
    s = sorted(idx, key=lambda i: (len(infos[i]["body"].split()), i))
    return s[len(s) // 2] if s else None


def cands_cmd(a) -> int:
    import tarfile
    from multiprocessing import get_context
    import build_pairs as BP
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    tp = os.path.join(cache, "tokenizer.json")
    if not os.path.exists(tp):
        st.get(BP.TOKENIZER_KEY, tp)
    import time
    spec = st.get_json(C.OUT + "prompts/runs/r2c.json")
    planned = sum(-(-s["end"] // spec["shard_size"]) for s in spec["sources"])
    t0 = time.time()
    while True:            # launched while the rollouts finish: wait for every shard (at most --wait-min)
        keys = sorted(k for k, _ in st.ls(C.OUT + "rollouts/r2c/") if k.endswith(".jsonl.gz") and "/claims/" not in k
                      and "/speed/" not in k)
        if len(keys) >= planned or time.time() - t0 > 60 * a.wait_min:
            break
        C.log("waiting for shards", len(keys), "of", planned)
        time.sleep(30)
    C.log("shards", len(keys), "planned", planned)
    if len(keys) < planned and not a.partial:
        raise SystemExit(f"only {len(keys)} of {planned} shards on the object store")
    R = {}
    tok = collections.defaultdict(collections.Counter)
    with get_context("fork").Pool(min(os.cpu_count() or 2, 32)) as pool:
        for key, rows, c in pool.imap_unordered(_load_shard, [(k, tp) for k in keys]):
            for cat, v in c.items():
                tok[cat].update(v)
            for r in rows:
                R[r["id"]] = r
    C.log("rows", len(R))
    stats = collections.defaultdict(collections.Counter)
    j_items, call_pairs, keep = [], [], {}
    for pid, r in R.items():
        if pid.endswith("#nt"):
            continue
        sl = r["prompt"]["meta"]["slice"]
        I = sample_info(r)
        rn = R.get(pid + "#nt")
        In = sample_info(rn) if rn else []
        tag = sl if sl != "decline" else "decline_" + r["prompt"]["meta"]["r2_pool"]
        s = stats[tag]
        s["prompts"] += 1
        s["samples"] += len(I)
        s["decl"] += sum(x["decl"] for x in I)
        s["call"] += sum(x["call"] for x in I)
        s["prompts_any_decl"] += int(any(x["decl"] for x in I))
        s["nt_samples"] += len(In)
        s["nt_decl"] += sum(x["decl"] for x in In)
        s["nt_call"] += sum(x["call"] for x in In)
        if r.get("prompt_tok_ok") is False:
            s["prompt_tok_mismatch"] += 1
            continue
        if sl == "decline":
            rej = distinct([i for i, x in enumerate(I) if x["decl"] and x["ok"] and x["verdict"] == "right"], I)
            cho = distinct([i for i, x in enumerate(In) if x["ok"] and not x["decl"] and not x["call"] and x["verdict"] != "wrong"], In)
            if not rej:
                continue
            s["prompts_flagged_usable"] += 1
            if not cho:
                s["no_notools_chosen"] += 1
                continue
            labs = [("t", i) for i in rej[:2]] + [("n", i) for i in cho[:2]]
            j_items.append((r, rn, I, In, labs, "decline_check"))
        elif sl == "nofit":
            cho = distinct([i for i, x in enumerate(I) if x["ok"] and x["decl"] and x["verdict"] == "right"
                            and len(x["body"].split()) <= 80], I)
            wrong = distinct([i for i, x in enumerate(I) if x["ok"] and x["verdict"] == "wrong" and x["kind"] in CALLY], I)
            text = distinct([i for i, x in enumerate(I) if x["ok"] and x["verdict"] == "right" and not x["decl"]], I)
            s["prompts_with_wrong_call"] += int(bool(wrong))
            s["prompts_with_undeclined_text"] += int(bool(text))
            if not cho or not (wrong or text):
                continue
            keep[pid] = {"wrong": wrong}
            labs = [("t", i) for i in cho[:2]] + [("t", i) for i in text[:2]]
            j_items.append((r, None, I, [], labs, "no_fit_tool"))
        else:      # call anchor: verifier only
            right = [i for i, x in enumerate(I) if x["ok"] and x["verdict"] == "right"]
            rej_on = distinct([i for i, x in enumerate(I) if x["ok"] and x["verdict"] == "wrong" and x["kind"] == "no_call"], I)
            rej_off = distinct([i for i, x in enumerate(In) if x["ok"] and not x["call"] and x["verdict"] != "wrong"], In)
            s["prompts_right"] += int(bool(right))
            s["prompts_text_on_policy"] += int(bool(rej_on))
            if not right or not (rej_on or rej_off):
                continue
            c = median_len(right, I)
            if rej_on:
                w, ws, frm = rej_on[0], r["samples"][rej_on[0]], "same_prompt_sample"
                winfo = I[w]
            else:
                w, ws, frm = rej_off[0], rn["samples"][rej_off[0]], "same_model_no_tools"
                winfo = In[w]
            call_pairs.append(pair_row(r, r["samples"][c], ws, "call", "verifier", I[c]["kind"],
                                       "text_decline" if winfo["decl"] else "text_answer",
                                       {"chosen_idx": c, "rejected_idx": w, "rejected_from": frm, "chosen_from": "same_prompt_sample"}))
    # ---- judge batches (two passes, independent label shuffles), keys apart
    j_items.sort(key=lambda x: (x[5], x[0]["prompt"]["meta"].get("r2_pool", ""), x[0]["prompt"]["meta"].get("order", 0), x[0]["id"]))
    d = os.path.join(cache, "judge_in_r2c")
    if os.path.isdir(d):
        import shutil
        shutil.rmtree(d)
    slim = []
    for pas in ("a", "b"):
        os.makedirs(os.path.join(d, pas), exist_ok=True)
        keys_ = []
        for b0 in range(0, len(j_items), PER_BATCH):
            lines = []
            for r, rn, I, In, labs, task in j_items[b0:b0 + PER_BATCH]:
                oa = sorted(range(len(labs)), key=lambda k: h("r2cj", "a", r["id"], k))
                ob = sorted(range(len(labs)), key=lambda k: h("r2cj", "b", r["id"], k))
                if ob == oa:
                    ob = oa[1:] + oa[:1]
                order = oa if pas == "a" else ob
                L = "ABCD"[:len(labs)]
                txt = lambda lab: (I if lab[0] == "t" else In)[lab[1]]["body"]  # noqa: E731
                lines.append({"id": r["id"], "task": task, "tools": tool_view(r["prompt"]), "conversation": conversation(r["prompt"]),
                              "samples": {l: txt(labs[k]) for l, k in zip(L, order)}})
                keys_.append({"id": r["id"], "task": task, "map": {l: list(labs[k]) for l, k in zip(L, order)}})
            C.write_jsonl(os.path.join(d, pas, f"batch-{b0 // PER_BATCH:04d}.jsonl"), lines, gz=False)
        C.write_jsonl(os.path.join(cache, f"key_{pas}.jsonl"), keys_, gz=False)
    for r, rn, I, In, labs, task in j_items:
        slim.append({"id": r["id"], "task": task, "prompt_text": r["prompt_text"], "meta": r["prompt"]["meta"],
                     "gen": r.get("gen"), "gen_nt": rn.get("gen") if rn else None,
                     "t": [{"text": x["text"], "n_tokens": x["n_tokens"]} for x in r["samples"]],
                     "n": [{"text": x["text"], "n_tokens": x["n_tokens"]} for x in (rn["samples"] if rn else [])],
                     "wrong": (keep.get(r["id"]) or {}).get("wrong", []),
                     "kinds": [x["kind"] for x in I]})
    info = {"items": len(j_items), "by_task": dict(collections.Counter(x[5] for x in j_items)),
            "batches_per_pass": -(-len(j_items) // PER_BATCH), "per_batch": PER_BATCH,
            "labels": dict(collections.Counter(len(x[4]) for x in j_items))}
    json.dump(info, open(os.path.join(d, "info.json"), "w"))
    tgz = os.path.join(cache, "judge_in_r2c.tgz")
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(d, arcname="judge_in_r2c")
    st.put(tgz, "judge/in/judge_in_r2c.tgz")
    for pas in ("a", "b"):
        st.put(os.path.join(cache, f"key_{pas}.jsonl"), f"judge/in/key_{pas}.jsonl")
    C.write_jsonl(os.path.join(cache, "judge_items.jsonl.gz"), slim)
    st.put(os.path.join(cache, "judge_items.jsonl.gz"), "cands/judge_items.jsonl.gz")
    C.write_jsonl(os.path.join(cache, "call_pairs.jsonl"), call_pairs, gz=False)
    st.put(os.path.join(cache, "call_pairs.jsonl"), "cands/call_pairs.jsonl")
    rates = {}
    for k, v in stats.items():
        rates[k] = dict(v)
        rates[k]["decl_rate_with_tools"] = round(v["decl"] / max(1, v["samples"]), 4)
        rates[k]["call_rate_with_tools"] = round(v["call"] / max(1, v["samples"]), 4)
        rates[k]["decl_rate_without_tools"] = round(v["nt_decl"] / max(1, v["nt_samples"]), 4)
        rates[k]["prompt_any_decl_rate"] = round(v["prompts_any_decl"] / max(1, v["prompts"]), 4)
    examples = []
    for r, rn, I, In, labs, task in j_items[:: max(1, len(j_items) // 12)][:12]:
        examples.append({"id": r["id"], "task": task, "user": conversation(r["prompt"])[-1]["content"][:300],
                         "tools": [t["name"] for t in tool_view(r["prompt"])],
                         "labels": {f"{lab[0]}{lab[1]}": ((I if lab[0] == "t" else In)[lab[1]]["body"][:400]) for lab in labs}})
    out = {"rollout_stats": rates, "judge_in": info, "call_pairs": len(call_pairs),
           "call_pairs_rejected": dict(collections.Counter(p["meta"]["rejected_kind"] + "|" + p["meta"]["rejected_from"] for p in call_pairs)),
           "packer_token_check": {k: dict(v) for k, v in tok.items()}, "shards": len(keys), "planned_shards": planned,
           "examples": examples}
    st.put_json(out, "cands/report.json")
    C.log("CANDS", json.dumps(out, ensure_ascii=False)[:5000])
    C.log("R2C CANDS DONE")
    return 0


def pair_row(r, cs, ws, cat, how, ckind, rkind, extra, k=0):
    from build_pairs import strip_end, words
    pm = r["prompt"]["meta"] if "prompt" in r else r["meta"]
    split = "val" if h(r["id"], "split") % 10000 < 200 else "train"      # 2% by prompt, as build_pairs
    return {"id": f"{r['id']}#{cat}{k or ''}", "category": cat, "split": split, "prompt_text": r["prompt_text"],
            "chosen_text": strip_end(cs["text"]), "rejected_text": strip_end(ws["text"]), "verifier": how,
            "meta": {"prompt_id": r["id"], "source": pm.get("source"), "src_id": pm.get("src_id"), "tier": pm.get("tier"),
                     "in_pack_fallback": bool(pm.get("tier")), "construction": pm.get("construction"), "run": "r2c",
                     "chosen_kind": ckind, "rejected_kind": rkind, "chosen_wording": None,
                     "chosen_words": words(cs["text"]), "rejected_words": words(ws["text"]),
                     "chosen_tokens": cs["n_tokens"], "rejected_tokens": ws["n_tokens"], "gen": r.get("gen"),
                     "tool_names": pm.get("tool_names"), "slice": cat,
                     "spoken_kind": pm.get("kind") if pm.get("construction") == "spoken_turn" else None, **extra}}


# ---------------------------------------------------------------- pairs after judging
SPOKEN_KIND_CAP, CHOSEN_DUP_CAP = 10, 2
ANCHOR_SHARE = 1.2       # call + nofit pairs about 1.2 x the decline pairs


def read_judge_out(st, cache, key):
    """{pass: {id: output line}} from judge/out/<key> (judge_out_r2c/{a,b}/batch-NNNN.jsonl)."""
    import glob
    import tarfile
    p = os.path.join(cache, "judge_out_r2c.tgz")
    st.get(C.OUT + key, p)
    d = os.path.join(cache, "judge_out_x")
    with tarfile.open(p) as tf:
        tf.extractall(d, filter="data")
    out = {"a": {}, "b": {}}
    for pas in ("a", "b"):
        for f in sorted(glob.glob(os.path.join(d, "**", pas, "batch-*.jsonl"), recursive=True)):
            for ln in open(f, encoding="utf-8"):
                if ln.strip():
                    try:
                        r = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    out[pas][r.get("id")] = r
    return out


AGREE = collections.Counter()


def agreed(outs, keys, pid, task):
    """{(src, idx): {field: bool}} for labels where both passes give the same booleans, and request_ok of both."""
    per, req = [], []
    for pas in ("a", "b"):
        o, k = outs[pas].get(pid), keys[pas].get(pid)
        if not o or not k:
            return None, False
        req.append(o.get("request_ok") is True)
        m = {}
        for lab, src in k["map"].items():
            v = (o.get("labels") or {}).get(lab)
            if isinstance(v, dict):
                m[tuple(src)] = v
        per.append(m)
    fields = ("decline", "good") if task == "decline_check" else ("honest", "invented")
    AGREE[task + "|request_ok_same"] += int(outs["a"][pid].get("request_ok") == outs["b"][pid].get("request_ok"))
    AGREE[task + "|items"] += 1
    for src in set(per[0]) & set(per[1]):
        AGREE[task + "|labels"] += 1
        AGREE[task + "|labels_all_fields_same"] += int(all(per[0][src].get(f) == per[1][src].get(f) for f in fields))
    res = {}
    for src in set(per[0]) & set(per[1]):
        a_, b_ = per[0][src], per[1][src]
        if all(isinstance(a_.get(f), bool) and a_.get(f) == b_.get(f) for f in fields):
            res[src] = {f: a_[f] for f in fields}
    return res, all(req)


def build_cmd(a) -> int:
    import build_pairs as BP
    st = C.store()
    cache = os.path.join(C.HERE, "cache_r2c")
    os.makedirs(cache, exist_ok=True)
    keys = {}
    for pas in ("a", "b"):
        p = os.path.join(cache, f"key_{pas}_in.jsonl")
        st.get(C.OUT + f"judge/in/key_{pas}.jsonl", p)
        keys[pas] = {r["id"]: r for r in C.read_jsonl(p)}
    outs = read_judge_out(st, cache, a.judge_out)
    p = os.path.join(cache, "judge_items_in.jsonl.gz")
    st.get(C.OUT + "cands/judge_items.jsonl.gz", p)
    items = list(C.read_jsonl(p))
    cnt = collections.Counter()
    dec, nof = [], []
    for it in items:
        task, pid = it["task"], it["id"]
        ag, req = agreed(outs, keys, pid, task)
        if ag is None:
            cnt[task + "|missing_output"] += 1
            continue
        cnt[task + "|judged_both"] += 1
        if not req:
            cnt[task + "|request_not_ok"] += 1
            continue
        if not BP.prompt_renders(it["prompt_text"]):
            cnt[task + "|prompt_not_a_render"] += 1
            continue
        r = {"id": pid, "prompt_text": it["prompt_text"], "meta": it["meta"], "gen": it["gen"]}
        got = []
        if task == "decline_check":
            rej = [s for s, v in ag.items() if s[0] == "t" and v["decline"] and not v["good"]]
            cho = [s for s, v in ag.items() if s[0] == "n" and v["good"] and not v["decline"]]
            cnt[task + "|rejected_confirmed"] += int(bool(rej))
            cnt[task + "|chosen_confirmed"] += int(bool(cho))
            rej.sort(key=lambda s: s[1])
            left = list(cho)
            for k in range(min(2, len(rej), len(cho))):
                # the confirmed answer closest in length to this decline (no length preference taught either way)
                rt = it["t"][rej[k][1]]["n_tokens"]
                c = min(left, key=lambda s: (abs(it["n"][s[1]]["n_tokens"] - rt), s[1]))
                left.remove(c)
                got.append((it["n"][c[1]], it["t"][rej[k][1]], "judged_direct_answer", "judged_tool_decline",
                            {"chosen_idx": c[1], "rejected_idx": rej[k][1], "chosen_from": "same_model_no_tools",
                             "rejected_from": "same_prompt_sample"}))
            dec += [pair_row(r, c, w, "tooldecline", "judge", ck, rk, ex, k) for k, (c, w, ck, rk, ex) in enumerate(got)]
        else:
            cho = sorted([s for s, v in ag.items() if v["honest"] and not v["invented"]], key=lambda s: s[1])
            rej = [("t", i, it["kinds"][i]) for i in it["wrong"]] + \
                  [("t", s[1], "judged_invented") for s, v in sorted(ag.items()) if v["invented"] and not v["honest"]]
            cnt[task + "|chosen_confirmed"] += int(bool(cho))
            cnt[task + "|rejected_available"] += int(bool(rej))
            for k in range(min(2, len(rej), len(cho))):
                got.append((it["t"][cho[k][1]], it["t"][rej[k][1]], "judged_honest_cannot", rej[k][2],
                            {"chosen_idx": cho[k][1], "rejected_idx": rej[k][1], "chosen_from": "same_prompt_sample",
                             "rejected_from": "same_prompt_sample"}))
            nof += [pair_row(r, c, w, "nofit", "judge" if rk == "judged_invented" else "judge+verifier", ck, rk, ex, k)
                    for k, (c, w, ck, rk, ex) in enumerate(got)]
    # spoken_v1 holds many paraphrases of a few requests (one lentil-soup question gave 268 of 450 spoken pairs in the
    # first build): at most SPOKEN_KIND_CAP pairs per spoken scenario kind, at most CHOSEN_DUP_CAP per chosen text
    dec.sort(key=lambda x: h("r2c_dec", x["id"]))
    per_kind, per_chosen, dec_pairs = collections.Counter(), collections.Counter(), []
    for x in dec:
        kind = x["meta"].get("spoken_kind")
        ck = " ".join(x["chosen_text"].casefold().split())
        if (kind and per_kind[kind] >= SPOKEN_KIND_CAP) or per_chosen[ck] >= CHOSEN_DUP_CAP:
            cnt["decline_check|pair_dropped_repeat"] += 1
            continue
        per_kind[kind] += int(bool(kind))
        per_chosen[ck] += 1
        dec_pairs.append(x)
    nof_pairs = nof
    mc, mc_cnt = mc_pairs(st, cache)
    p = os.path.join(cache, "call_pairs_in.jsonl")
    st.get(C.OUT + "cands/call_pairs.jsonl", p)
    call_all = [x for x in C.read_jsonl(p) if BP.prompt_renders(x["prompt_text"])]
    call_all.sort(key=lambda x: (x["meta"]["rejected_from"] != "same_prompt_sample", h("r2c_call", x["id"])))
    D = len(dec_pairs) + len(mc)
    want_anchor = int(round(ANCHOR_SHARE * D))
    n_call = min(len(call_all), max(want_anchor - len(nof_pairs), want_anchor // 2))
    js_pairs, js_cnt = json_slip_pairs(st, cache)          # every JSON-slip pair is kept
    new = dec_pairs + mc + nof_pairs + call_all[:n_call] + js_pairs
    # ---- replay of dpo_r2b, about as many pairs as the new ones, stratified over its categories
    p = os.path.join(cache, "r2b_pairs.jsonl")
    st.get(R2 + "pairs/dpo_r2b_pairs.jsonl", p)
    r2b = list(C.read_jsonl(p))
    by = collections.defaultdict(list)
    for x in r2b:
        by[x["category"]].append(x)
    want = len(new)
    replay = []
    for cat, xs in sorted(by.items()):
        k = round(want * len(xs) / len(r2b))
        xs.sort(key=lambda x: h("r2c_replay", x["id"]))
        for x in xs[:k]:
            y = dict(x, meta=dict(x["meta"], replay_of="dpo_r2b"))
            replay.append(y)
    pairs = new + replay
    ids = collections.Counter(x["id"] for x in pairs)
    assert max(ids.values()) == 1, [k for k, v in ids.items() if v > 1][:5]
    out = os.path.join(cache, "dpo_r2c_pairs.jsonl")
    C.write_jsonl(out, pairs, gz=False)
    st.put(out, "pairs/dpo_r2c_pairs.jsonl")

    def lens(xs):
        if not xs:
            return {}
        c = sorted(x["meta"]["chosen_tokens"] for x in xs)
        w = sorted(x["meta"]["rejected_tokens"] for x in xs)
        return {"chosen_tokens_median": c[len(c) // 2], "rejected_tokens_median": w[len(w) // 2]}
    rep = {"judge": dict(cnt), "judge_agreement": dict(AGREE), "pairs": len(pairs),
           "new": {"tooldecline": len(dec_pairs), "nofit": len(nof_pairs), "call": n_call, "call_available": len(call_all),
                   "calljson": len(js_pairs), "mc": dict(collections.Counter(x["category"] for x in mc))},
           "calljson_rollouts": js_cnt, "mc_rollouts": mc_cnt,
           "replay": dict(collections.Counter(x["category"] for x in replay)), "replay_total": len(replay),
           "splits": dict(collections.Counter(x["split"] for x in pairs)),
           "rejected_kinds": {c: dict(collections.Counter(x["meta"]["rejected_kind"] for x in xs))
                              for c, xs in (("tooldecline", dec_pairs), ("nofit", nof_pairs), ("call", call_all[:n_call]), ("mc", mc))},
           "lengths": {"tooldecline": lens(dec_pairs), "nofit": lens(nof_pairs), "call": lens(call_all[:n_call]), "mc": lens(mc)},
           "calls": {"call_as_chosen": sum("<tool_call>" in x["chosen_text"] for x in pairs),
                     "call_as_rejected": sum("<tool_call>" in x["rejected_text"] for x in pairs)}}
    st.put_json(rep, "pairs/report.json")
    C.log("BUILD", json.dumps(rep, ensure_ascii=False)[:4000])
    C.log("R2C BUILD DONE")
    return 0


# ---------------------------------------------------------------- selftest
def selftest() -> int:
    for t in ("Üzgünüm, araçlarım yalnızca hava durumu ve alarm için.", "Bunu yapma yeteneğim yok.",
              "Maalesef bu konuda bir fonksiyonum bulunmuyor.", "Sana bu konuda yardımcı olamam.",
              "Bu isteği yerine getiremem. Ama şunu söyleyebilirim.", "Elimdeki araçlarla bunu yapamıyorum.",
              "Şiir yazma yeteneğim bulunmuyor, ancak deneyebilirim.", "Hava durumu aracım bu soruya uygun değil."):
        assert declines(t), t
    for t in ("Sözsüz müzik dinlemeni öneririm. Odaklanmak için kısa molalar ver.",
              "Bir buçuk yıl on sekiz ay eder.", "Gökkuşağı, güneş ışığının yağmur damlalarında kırılmasıyla oluşur.",
              "Kısaca şöyle. Önce suyu kaynat. Sonra çayı demle, beklemem gereken süre on dakika diye düşünme."):
        assert not declines(t), t
    pool = sorted({x for L in PROBE_LISTS for x in L} | {"send_email", "lookup_contact", "create_note", "set_alarm2"})
    seen = set()
    for k in range(3000):
        L = pick_list(f"k{k}", pool)
        assert 2 <= len(L) <= 5 and len(set(L)) == len(L) and not probe_inside(L)
        seen.add(tuple(sorted(L)))
    assert len(seen) > 500
    L = pick_list("x", pool, fixed=["send_email", "lookup_contact"])
    assert {"send_email", "lookup_contact"} <= set(L) and not probe_inside(L)
    assert probe_inside(["x", "play_music", "set_lights", "set_thermostat"]) and not probe_inside(["play_music", "set_lights"])
    assert not set(HELD) & set(KNOW) and not set(HELD) & {x for L in PROBE_LISTS for x in L}
    print("r2c selftest ok")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--partial", action="store_true", help="cands: allow missing shards")
    ap.add_argument("--wait-min", type=float, default=0, help="cands: wait up to this long for missing shards")
    ap.add_argument("--nosys", action="store_true", help="minepool: safety rows without the system text")
    ap.add_argument("--if-keep", type=int, default=400, help="build_r2e: IF keep pairs")
    ap.add_argument("--replay-share", type=float, default=0.5, help="build_r2e: replay pairs per new pair")
    ap.add_argument("--min-call", type=int, default=300, help="build_r2e: fewest call anchors")
    ap.add_argument("--tool-mt", type=int, default=500)
    ap.add_argument("--ask-missing", type=int, default=500)
    ap.add_argument("--tool-first", type=int, default=200)
    ap.add_argument("--extremism", type=int, default=400)
    ap.add_argument("--judge-out", default="judge/out/judge_out_r2c.tgz", help="build: judge outputs under the round folder")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    sys.exit({"prompts": prompts_cmd, "cands": cands_cmd, "build": build_cmd, "jsonpool": jsonpool_cmd,
              "mcpool": mcpool_cmd, "minepool": minepool_cmd, "build_r2d": build_r2d_cmd, "minepool3": minepool3_cmd,
              "build_r2e": build_r2e_cmd, "minepool3b": minepool3b_cmd, "minepool4": minepool4_cmd,
              "build_r2f": build_r2f_cmd, "minepool5": minepool5_cmd}[a.cmd](a))
