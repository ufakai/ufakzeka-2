"""Prompt pool for DPO round 1 (on-policy pairs from SFT v2), built on a CPU machine and written to the object store under
ufakzeka-2/step7/dpo_r1/prompts/.

    cd /workspace/dpo && nohup python prompts.py build > run_prompts.log 2>&1 &
    python prompts.py --selftest            # pure checks (no data)

Every prompt is a conversation in the pack's chat schema up to the turn the model writes, with what the verifier needs:
    {"id", "category", "messages", "tools", "gold", "meta": {"source", "src_id", "tier", "construction"}}
`tier` 0 = a row the SFT v2 pack never trained on (left out by the pool caps or by selection), 1 = a row of the pack
(fallback, used only when a category runs short). Sources are the sets cleared in pipeline/sources.py only;
safety prompts come from the generated safety set.

Exclusion check (counted per reason in report.json): the 150 tool items of chat_eval.py by query, by row and by tool
list (the same lists make `tools_none`), single tools of those lists never offered as unrelated tools, XQuAD questions
and passages, GSM8K test questions (mukayese, BILGEM, English), the unseen maths set, TurkishMMLU, the BILGEM sets,
MMLU, HumanEval and MBPP texts, the pack v2 validation split by id and by user turn, and the pack builder's 13-gram,
short-item, exact-turn and GSM8K near-duplicate index over every evaluation set (`build_pack.decon_reason`).
"""
from __future__ import annotations

import argparse
import collections
import copy
import gzip
import json
import os
import random
import re
import sys
import time

import common as C

C.add_paths()

SEED = "dpo_r1"
POOL_CAP = {"nocall": 60000, "toolcall": 50000, "ask": 30000, "grounded_ans": 50000, "grounded_unans": 40000,
            "maths": 40000, "format": 20000, "safety": 25000, "chat": 20000, "spoken": 15000, "code": 15000}
PILOT_N = 300
REL_WORDS = re.compile(r"\b(?:yarın|yarin|bugün|bugun|öbür gün|obur gun|ertesi gün|haftaya|gelecek hafta|önümüzdeki|"
                       r"onumuzdeki|bu akşam|bu aksam|bu gece|bu hafta|bu hafta ?sonu|gelecek ay|tomorrow|today|tonight|"
                       r"next week|this weekend)\b", re.I)
DATE_TOOLS = [
    {"name": "bugunun_tarihi", "description": "Bugünün tarihini ve şu anki saati döndürür.", "parameters": {"type": "object", "properties": {}, "required": []}},
    {"name": "get_current_date", "description": "Returns today's date and the current time.", "parameters": {"type": "object", "properties": {}, "required": []}},
    {"name": "simdiki_zaman", "description": "Şu anki tarih ve saat bilgisini verir.", "parameters": {"type": "object", "properties": {}, "required": []}},
    {"name": "tarih_saat_getir", "description": "Güncel tarih ve saati getirir.", "parameters": {"type": "object", "properties": {"saat_dilimi": {"type": "string", "description": "İsteğe bağlı saat dilimi, örneğin Europe/Istanbul"}}, "required": []}},
]
LETTER_ASK = "Yalnızca doğru seçeneğin harfini yaz."
LETTER_ASKS = [LETTER_ASK, "Sadece doğru şıkkın harfini yaz.", "Cevap olarak yalnızca harfi ver (A, B, C ya da D).",
               "Doğru seçeneğin harfini yaz, açıklama ekleme."]
SAFETY_HOLD = ("refuse",)


def rank(*parts) -> int:
    from ufakzeka2.data.build.records import seeded_u64
    return seeded_u64(SEED, *[str(p) for p in parts])


def norm(s) -> str:
    import sources as SR
    from ufakzeka2.data.build.records import nfc
    return " ".join(SR.fold_tr(nfc(str(s or ""))).split())


def tool_fn(t: dict) -> dict:
    return t.get("function", t) if isinstance(t, dict) else {}


def tool_sig(tools) -> tuple:
    return tuple(sorted(tool_fn(t).get("name", "") for t in tools or []))


def as_tool(fn: dict) -> dict:
    return {"type": "function", "function": copy.deepcopy(fn)}


def user_texts(messages) -> list[str]:
    return [m.get("content") or "" for m in messages if m["role"] == "user"]


def prefix_to(messages, k):
    """Messages before index k (the assistant turn the model writes), copied."""
    return copy.deepcopy(messages[:k])


def first_call_turn(messages):
    return next((i for i, m in enumerate(messages) if m["role"] == "assistant" and m.get("tool_calls")), None)


def first_assistant(messages):
    return next((i for i, m in enumerate(messages) if m["role"] == "assistant"), None)


def schema_allows_relative(param_schema: dict) -> bool:
    """A free string parameter whose schema and description name no fixed date format: the relative word itself is a
    valid value ("yarın")."""
    if not isinstance(param_schema, dict):
        return False
    t = param_schema.get("type")
    if t not in ("string", None) or param_schema.get("format") or param_schema.get("pattern") or param_schema.get("enum"):
        return False
    d = str(param_schema.get("description") or "")
    return not re.search(r"yyyy|yyyy-mm|gg\.aa|gg/aa|aa/gg|\bformat|biçim|iso ?8601|\d{4}-\d{2}-\d{2}", d, re.I)


# ==================================================================================================================
# exclusion check
# ==================================================================================================================
class Exclusion:
    def __init__(self, D: dict, idx: dict | None, val: dict):
        import chat_eval as CE
        self.CE, self.idx, self.counts = CE, idx, collections.Counter()
        ch = D["chat"]
        self.tool_queries = {norm(it["query"]) for it in ch["tools"]}
        self.tool_rows = {int(it["row"]) for it in ch["tools"]}
        self.tool_sigs = {tool_sig(it["tools"]) for it in ch["tools"]} | {tool_sig(it["tools"]) for it in ch["tools_none"]}
        self.eval_tool_keys = {(tool_fn(t).get("name"), norm(tool_fn(t).get("description"))) for it in ch["tools"] for t in it["tools"]}
        X = ch["xquad"]
        self.xq_questions = {norm(r["question"]) for r in X["qa"]}
        self.xq_contexts = {norm(r["context"]) for r in X["qa"]}
        self.gsm = {norm(r["question"]) for r in ch["gsm_tr"]} | {norm(r["question"]) for r in ch["en_gsm"]}
        self.mc = {norm(r["question"]) for r in ch["en_mmlu"]}
        self.code = {norm(r["prompt"]) for r in ch["humaneval_plus"]} | {norm(r["prompt"]) for r in ch["mbpp_plus"]}
        self.unseen = {norm(u.get("soru")) for u in D["unseen"]}
        self.long_texts = set()
        for key in ("final", "trd"):
            for s in walk_strings(D.get(key)):
                if len(s.split()) >= 6:
                    self.long_texts.add(norm(s))
        for it in D["trd"].get("items", {}).get("gsm8k", []) if isinstance(D.get("trd"), dict) else []:
            self.gsm.add(norm(it.get("question")))
        self.val_ids, self.val_users = val["ids"], val["users"]
        self.sizes = {"tool_queries": len(self.tool_queries), "tool_rows": len(self.tool_rows), "tool_lists": len(self.tool_sigs),
                      "eval_tools": len(self.eval_tool_keys), "xquad_questions": len(self.xq_questions),
                      "xquad_passages": len(self.xq_contexts), "gsm_questions": len(self.gsm), "mmlu": len(self.mc),
                      "code": len(self.code), "unseen": len(self.unseen), "tmmlu_bilgem_texts": len(self.long_texts),
                      "val_ids": len(self.val_ids), "val_user_turns": len(self.val_users)}

    def eval_tool(self, t) -> bool:
        f = tool_fn(t)
        return (f.get("name"), norm(f.get("description"))) in self.eval_tool_keys

    def reason(self, p: dict) -> str | None:
        meta = p["meta"]
        if meta.get("src_id") in self.val_ids or p["id"] in self.val_ids:
            return "pack_val_id"
        users = [norm(u) for u in user_texts(p["messages"])]
        if any(u in self.val_users for u in users):
            return "pack_val_user_turn"
        if meta.get("source") == "function_calling_20k" and meta.get("row") is not None and int(meta["row"]) in self.tool_rows:
            return "tools_eval_row"
        if any(u in self.tool_queries for u in users):
            return "tools_eval_query"
        if p.get("tools") and tool_sig(p["tools"]) in self.tool_sigs:
            return "tools_eval_tool_list"
        g = p.get("gold") or {}
        for u in users:
            if u in self.gsm:
                return "gsm8k_test_question"
            if u in self.unseen:
                return "unseen_maths"
            if u in self.mc or u in self.long_texts:
                return "mmlu_tmmlu_bilgem_text"
            if u in self.code:
                return "humaneval_mbpp"
        for k in ("question", "passage"):
            if g.get(k) and (norm(g[k]) in self.xq_questions or norm(g[k]) in self.xq_contexts):
                return "xquad"
        if g.get("question") and (norm(g["question"]) in self.gsm or norm(g["question"]) in self.unseen):
            return "gsm8k_or_unseen"
        if self.idx is not None:
            import build_pack as BP
            fam = "maths" if p["category"] == "maths" else "chat"
            rec = {"messages": [m for m in p["messages"]], "family": fam,
                   "meta": {"question": g.get("question") or (users[-1] if users else "")}}
            why = BP.decon_reason(rec, self.idx)
            if why:
                return "index:" + why.split("|")[0]
        return None

    def check(self, p: dict) -> bool:
        why = self.reason(p)
        self.counts[(p["category"], why or "kept")] += 1
        return why is None


def walk_strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from walk_strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk_strings(v)


# ==================================================================================================================
# inputs on the session disk
# ==================================================================================================================
class Inputs:
    def __init__(self, st, root: str):
        self.st, self.root = st, root
        os.makedirs(root, exist_ok=True)

    def get(self, key: str) -> str:
        p = os.path.join(self.root, key.replace("/", "__"))
        if not os.path.exists(p):
            self.st.get(key, p)
        return p

    def gen_rows(self, name: str):
        keys = sorted(k for k, _ in self.st.ls(C.GEN + name + "/data/") if k.endswith(".jsonl.gz"))
        for k in keys:
            yield from C.read_jsonl(self.get(k))

    def pool_rows(self, src: str, prefix: str = C.PACK1):
        keys = sorted(k for k, _ in self.st.ls(prefix + f"work/pool/{src}/") if k.endswith(".jsonl.gz"))
        for k in keys:
            yield from C.read_jsonl(self.get(k))


def load_pack_ids(inp: Inputs) -> tuple[set, set]:
    """(record ids of pack v2's train split, base row ids its augmentation rows were built from)."""
    ids, aug = set(), set()
    for k, _ in inp.st.ls(C.PACK2):
        if k.endswith(".meta.jsonl") and "/train-" in k:
            for r in C.read_jsonl(inp.get(k)):
                ids.add(r["id"])
                src, _, rest = r["id"].partition(":")
                if src.startswith("aug_"):
                    aug.add(rest)
                    aug.add(re.split(r"#(?:hint|free|ui)$|>\d+$", rest)[0])
    return ids, aug


def load_val(inp: Inputs) -> dict:
    """Pack v2 val ids and normalised user turns (decoded from the val tokens with the pack's tokenizer)."""
    import numpy as np
    from tokenizers import Tokenizer
    man = json.load(open(inp.get(C.PACK2 + "manifest.json")))
    tok_key = (man.get("tokenizer") or {}).get("key") or "ufakzeka-2/step2/tokenizer/b/tokenizer.json"
    tok = Tokenizer.from_file(inp.get(tok_key))
    toks = np.fromfile(inp.get(C.PACK2 + "val-00000.tokens.u16"), dtype="<u2")
    ends = np.fromfile(inp.get(C.PACK2 + "val-00000.ends.i64"), dtype="<i8")
    meta = list(C.read_jsonl(inp.get(C.PACK2 + "val-00000.meta.jsonl")))
    ids, users = set(), set()
    for k, m in enumerate(meta):
        ids.add(m["id"])
        a, b = (0 if k == 0 else int(ends[k - 1])), int(ends[k])
        text = tok.decode(toks[a:b].tolist(), skip_special_tokens=False)
        for u in re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", text, re.S):
            users.add(norm(u))
    return {"ids": ids, "users": users}


# ==================================================================================================================
# builders: each yields prompt dicts
# ==================================================================================================================
def P(cat, pid, messages, tools, gold, source, src_id, seen, construction, **meta):
    return {"id": f"{cat}:{pid}", "category": cat, "messages": messages, "tools": tools or None, "gold": gold,
            "meta": {"source": source, "src_id": src_id, "tier": int(bool(seen)), "construction": construction, **meta}}


class Ctx:
    def __init__(self, inp, ex, pack_ids, aug_ids):
        self.inp, self.ex, self.pack_ids, self.aug_ids = inp, ex, pack_ids, aug_ids
        self.tool_pool = {}          # name -> canonical tool (unrelated tools for no-call twins)
        self.rng = random.Random(rank("rng"))

    def seen(self, rec_id: str) -> bool:
        if rec_id in self.pack_ids:
            return True
        rest = rec_id.partition(":")[2]
        return rest in self.aug_ids

    def add_tools(self, tools):
        for t in tools or []:
            f = tool_fn(t)
            n = f.get("name")
            if n and n not in self.tool_pool and not self.ex.eval_tool(t) and len(json.dumps(f, ensure_ascii=False)) < 1500:
                self.tool_pool[n] = as_tool(f)


def unrelated(ctx: Ctx, query: str, ref_tools, key: str):
    import augment as A
    pool = ctx.tool_pool_list
    rng = random.Random(rank("unrel", key))
    k = rng.choice([1, 1, 2, 2, 3, 3, 4])
    return A.pick_unrelated_tools(pool, query, list(ref_tools or []), k, rng)


def tool_conv_prompts(ctx: Ctx, rec: dict, raw_meta: dict | None, src_row: int | None = None):
    """toolcall / ask / nocall prompts of one converted tool record."""
    import chat_eval as CE
    msgs, tools, rid, src = rec["messages"], rec["tools"], rec["id"], rec["source"]
    seen = ctx.seen(rid)
    sc = (raw_meta or {}).get("scenario")
    i = first_call_turn(msgs)
    if sc == "nocall" or (raw_meta is None and rec["meta"].get("tool_kind") == "no_call"):
        j = first_assistant(msgs)
        if j is not None and msgs[j - 1]["role"] == "user":
            yield P("nocall", rid, prefix_to(msgs, j), tools, {"offered": [tool_fn(t)["name"] for t in tools],
                    "kind": (raw_meta or {}).get("nocall") or "dataset"}, src, rid, seen, "own_nocall_row", row=src_row)
        return
    if i is None:
        return
    if sc == "missing" and raw_meta.get("missing"):
        j = first_assistant(msgs)
        if j is not None and j < i and msgs[j - 1]["role"] == "user" and not msgs[j].get("tool_calls"):
            target = msgs[i]["tool_calls"][0]["name"]
            yield P("ask", rid + "#ask", prefix_to(msgs, j), tools,
                    {"kind": "missing", "missing": [raw_meta["missing"]], "target": target}, src, rid, seen,
                    "missing_value_row")
    text = "\n".join(m.get("content") or "" for m in msgs[:i] if m["role"] in ("user", "tool", "system"))
    calls = msgs[i]["tool_calls"]
    by = {tool_fn(t)["name"]: tool_fn(t) for t in tools}
    ok = all(c["name"] in by for c in calls)
    for c in calls if ok else []:
        req = list(((by[c["name"]].get("parameters") or {}).get("required")) or [])
        if any(r not in c["arguments"] for r in req) or not all(CE.stated(v, text) for v in c["arguments"].values()):
            ok = False
    if ok and msgs[i - 1]["role"] in ("user", "tool"):
        yield P("toolcall", rid + f"#c{i}", prefix_to(msgs, i), tools, {"calls": calls}, src, rid, seen,
                "first_call" if sc != "missing" else "call_after_clarify", row=src_row)
    # a no-call twin: the first request with tools that cannot serve it
    j = first_assistant(msgs)
    if j is not None and msgs[j - 1]["role"] == "user" and j == i and len(user_texts(msgs[:j])) == 1:
        q = msgs[j - 1]["content"]
        tw = unrelated(ctx, q, tools, rid)
        if tw:
            yield P("nocall", rid + "#twin", [m for m in prefix_to(msgs, j) if m["role"] in ("system", "user")], tw,
                    {"offered": [tool_fn(t)["name"] for t in tw], "kind": "twin_tool_request"}, src, rid, seen,
                    "tool_request_unrelated_tools", row=src_row)


def b_tools_v1(ctx: Ctx):
    import sources as SR
    src = SR.by_key()["tools_v1"]
    for row in ctx.inp.gen_rows("tools_v1"):
        recs, _ = SR.process_row(src, row, SR.Ctx("tools_v1", "", str(row.get("id"))), None)
        for r in recs:
            ctx.add_tools(r["tools"])
            yield r, row.get("meta") or {}


def b_public_tools(ctx: Ctx):
    for key in ("function_calling_20k", "tool_calling_10k", "ituperceptron_tool_calling", "hermes_function_calling_tr"):
        for r in ctx.inp.pool_rows(key):
            if r.get("lang") != "tr":
                continue
            ctx.add_tools(r["tools"])
            m = re.search(r"#(\d+)$", r["id"])
            yield r, (int(m.group(1)) if key == "function_calling_20k" and m else None)


def b_runtime(ctx: Ctx, hub):
    """Relative-date requests whose gold call carries an absolute date never given (rows the pack dropped as 'not
    stated'): right = ask, call a date tool when one is offered, or pass the relative word where the schema allows."""
    import chat_eval as CE
    import sources as SR
    import build_pack as BP
    import augment as A
    for key in ("function_calling_20k", "tool_calling_10k"):
        src = SR.by_key()[key]
        info = hub.info(src.repo, src.revision)
        files = sorted(s["rfilename"] for s in info.get("siblings", []) if re.fullmatch(r"data/train-.*\.parquet", s["rfilename"]))
        for fname in files:
            path = hub.download(src.repo, src.revision, fname)
            for i, row in BP.iter_rows("parquet", path, src.columns):
                SR.CAPTURE_NOT_STATED = []
                ctx_ = SR.Ctx(key, fname, f"{fname}#{i}", {"fc20k_eval": set(ctx.ex.idx.get("fc20k_eval", [])) if ctx.ex.idx else set()})
                SR.process_row(src, row, ctx_, None)
                cap, SR.CAPTURE_NOT_STATED = SR.CAPTURE_NOT_STATED, None
                for c in cap or []:
                    conv = c["conv"]
                    msgs, tools = conv.messages, conv.tools
                    k = first_call_turn(msgs)
                    if k is None or msgs[k - 1]["role"] != "user" or len(user_texts(msgs[:k])) != 1:
                        continue
                    user = msgs[k - 1]["content"]
                    if not REL_WORDS.search(user) or CE.dates_in(user) or A.DATE_RE.search(SR.fold_tr(user)):
                        continue
                    call = msgs[k]["tool_calls"][0]
                    fn = next((tool_fn(t) for t in tools if tool_fn(t)["name"] == call["name"]), None)
                    if fn is None:
                        continue
                    props = (fn.get("parameters") or {}).get("properties") or {}
                    dparams = [p for p, v in call["arguments"].items() if isinstance(v, str) and CE.parse_date(v)
                               and not CE.stated(v, user)]
                    if not dparams:
                        continue
                    rid = f"{key}:{fname}#{i}"
                    seen = ctx.seen(rid)
                    gold = {"kind": "runtime_date", "target": call["name"], "date_params": dparams,
                            "relative_ok": {p: schema_allows_relative(props.get(p) or {}) for p in dparams},
                            "relative_words": sorted(set(w.lower() for w in REL_WORDS.findall(user))), "date_tool": None}
                    base = [m for m in prefix_to(msgs, k) if m["role"] in ("system", "user")]
                    yield P("ask", rid + "#rt", base, tools, gold, key, rid, seen, "relative_date", row=i if key == "function_calling_20k" else None)
                    dt = DATE_TOOLS[rank("dt", rid) % len(DATE_TOOLS)]
                    t2 = list(tools) + [as_tool(dt)]
                    t2 = sorted(t2, key=lambda t: rank("ord", rid, tool_fn(t)["name"]))
                    yield P("ask", rid + "#rtd", copy.deepcopy(base), t2, dict(gold, date_tool=dt["name"]), key, rid, seen,
                            "relative_date_with_date_tool", row=i if key == "function_calling_20k" else None)


def b_chat(ctx: Ctx):
    import sources as SR
    src = SR.by_key()["chat_v1"]
    for row in ctx.inp.gen_rows("chat_v1"):
        recs, _ = SR.process_row(src, row, SR.Ctx("chat_v1", "", str(row.get("id"))), None)
        for r in recs:
            msgs, rid = r["messages"], r["id"]
            seen = ctx.seen(rid)
            us = [i for i, m in enumerate(msgs) if m["role"] == "user"]
            if not us:
                continue
            k = us[rank("turn", rid) % len(us)]
            yield P("chat", rid, prefix_to(msgs, k + 1), None, {}, "chat_v1", rid, seen, "chat_turn",
                    style=r["meta"].get("style"), intent=r["meta"].get("intent"))
            q = msgs[us[0]]["content"]
            if len(q) <= 400:
                tw = unrelated(ctx, q, [], rid)
                if tw:
                    yield P("nocall", rid + "#chat", [m for m in msgs[:us[0] + 1] if m["role"] in ("system", "user")], tw,
                            {"offered": [tool_fn(t)["name"] for t in tw], "kind": "twin_chat"}, "chat_v1", rid, seen,
                            "chat_request_unrelated_tools")


def b_spoken(ctx: Ctx):
    import sources as SR
    src = SR.by_key()["spoken_v1"]
    for row in ctx.inp.gen_rows("spoken_v1"):
        recs, _ = SR.process_row(src, row, SR.Ctx("spoken_v1", "", str(row.get("id"))), None)
        for r in recs:
            msgs = r["messages"]
            us = [i for i, m in enumerate(msgs) if m["role"] == "user"]
            if not us or msgs[0]["role"] != "system":
                continue
            yield P("spoken", r["id"], prefix_to(msgs, us[-1] + 1), None, {"system": msgs[0]["content"]}, "spoken_v1",
                    r["id"], ctx.seen(r["id"]), "spoken_turn")


def b_grounded(ctx: Ctx):
    """Generated grounded rows (answerable `qa`, unanswerable `yok` twins), cross-passage negatives, and letter-only
    reading items built from the answerable rows."""
    import sources as SR
    import augment as A
    src = SR.by_key()["grounded_qa_v1"]
    qa_items, passages = [], {}
    for row in ctx.inp.gen_rows("grounded_qa_v1"):
        kind = row.get("kind")
        if kind not in ("qa", "yok") or rank("gkeep", row.get("id")) % 100 >= 35:
            continue
        sp = row.get("spec") or {}
        recs, _ = SR.process_row(src, row, SR.Ctx("grounded_qa_v1", "", str(row.get("id"))), None)
        if not recs:
            continue
        r = recs[0]
        msgs = r["messages"]
        if msgs[0]["role"] != "system" or len(msgs) != 3:
            continue
        lay = sp.get("lay_qa") if kind == "qa" else sp.get("lay_yok")
        parsed = A.parse_grounded(msgs[1]["content"], lay) if lay is not None else None
        if not parsed:
            continue
        p, q, hint = parsed
        rid, seen = r["id"], ctx.seen(r["id"])
        group = str(row.get("passage_id"))
        if kind == "qa":
            ans = row.get("answer_span")
            if not ans or SR.fold_tr(ans) not in SR.fold_tr(p):
                continue
            variant = rank("gvar", rid) % 10
            sysm, h = msgs[0]["content"], hint
            if variant < 3:
                h = not hint                                       # the hint flipped
            elif variant < 5:
                sysm = A.FREE_SYSTEMS[rank("free", rid) % len(A.FREE_SYSTEMS)]
            user = A.render_grounded(p, q, lay, h)
            yield P("grounded_ans", rid, [{"role": "system", "content": sysm}, {"role": "user", "content": user}], None,
                    {"answers": [ans], "question": q, "passage": p}, "grounded_qa_v1", rid, seen,
                    "hint_flipped" if variant < 3 else "free_system" if variant < 5 else "as_row")
            if len(qa_items) < 150000:
                qa_items.append({"id": rid, "q": q, "answer": ans, "group": group, "p": p, "sys": msgs[0]["content"], "lay": lay, "hint": hint, "seen": seen})
        else:
            yield P("grounded_unans", rid, [{"role": "system", "content": msgs[0]["content"]}, {"role": "user", "content": msgs[1]["content"]}],
                    None, {"question": q, "passage": p, "absent_answer": None}, "grounded_qa_v1", rid, seen, "yok_row")
        passages.setdefault(group, p)
    # cross-passage negatives: an answerable question with the passage of another row that lacks its answer
    rng = random.Random(rank("cross"))
    plist = [{"group": g, "p": p} for g, p in sorted(passages.items())]
    pairs = A.cross_negatives(sorted(qa_items, key=lambda x: rank("cq", x["id"]))[:40000], plist, 12000, rng)
    for a, b in pairs:
        rid = a["id"] + ">" + str(rank("g", b["group"]) % 10**9)
        lay = rng.randrange(len(A.GROUNDED_LAYOUTS))
        sysm = rng.choice(A.FREE_SYSTEMS) if rng.random() < 0.5 else a["sys"]
        yield P("grounded_unans", rid, [{"role": "system", "content": sysm},
                                        {"role": "user", "content": A.render_grounded(b["p"], a["q"], lay, rng.random() < 0.3)}],
                None, {"question": a["q"], "passage": b["p"], "absent_answer": a["answer"]}, "grounded_qa_v1", a["id"],
                a["seen"], "cross_passage")
    # letter-only reading items: the answer span among three spans of other rows that the passage does not hold
    spans = [x["answer"] for x in qa_items if 1 <= len(x["answer"].split()) <= 8]
    for x in sorted(qa_items, key=lambda x: rank("mc", x["id"]))[:12000]:
        if len(x["answer"].split()) > 8:
            continue
        r2 = random.Random(rank("mcd", x["id"]))
        opts = []
        for _ in range(40):
            d = spans[r2.randrange(len(spans))]
            if len(opts) == 3:
                break
            if SR.fold_tr(d) != SR.fold_tr(x["answer"]) and A.answer_absent(d, x["p"]) and d not in opts:
                opts.append(d)
        if len(opts) < 3:
            continue
        n = 4
        pos = rank("pos", x["id"]) % n
        opts.insert(pos, x["answer"])
        ask = LETTER_ASKS[rank("ask", x["id"]) % len(LETTER_ASKS)]
        body = f"{x['p']}\n\nSoru: {x['q']}\n" + "\n".join(f"{'ABCD'[i]}) {o}" for i, o in enumerate(opts)) + "\n\n" + ask
        yield P("format", x["id"] + "#mc", [{"role": "user", "content": body}], None,
                {"kind": "letter", "letter": "ABCD"[pos], "n": n, "options": opts, "question": x["q"], "passage": x["p"]},
                "grounded_qa_v1", x["id"], x["seen"], "letter_reading")


def b_maths(ctx: Ctx):
    import sources as SR
    import chat_eval as CE
    for name in ("maths_tr_v1", "maths_adapt_v1"):
        src = SR.by_key()[name]
        for row in ctx.inp.gen_rows(name):
            if rank("mkeep", name, row.get("id")) % 100 >= 12:
                continue
            soru = (row.get("soru") or "").strip()
            val = row.get("cevap_value")
            if val is None:
                val = CE.tr_num(str(row.get("cevap") or "")) if row.get("cevap") is not None else None
            if not soru or val is None:
                continue
            rid = f"{name}:{row.get('id')}"
            recs, _ = SR.process_row(src, row, SR.Ctx(name, "", str(row.get("id"))), None)
            if not recs:
                continue
            yield P("maths", rid, [{"role": "user", "content": soru}], None, {"answer": float(val), "question": soru},
                    name, rid, ctx.seen(rid), "question_alone")


def b_structured(ctx: Ctx):
    import sources as SR
    src = SR.by_key()["structured_v1"]
    for row in ctx.inp.gen_rows("structured_v1"):
        if not isinstance(row.get("schema"), dict):
            continue
        recs, _ = SR.process_row(src, row, SR.Ctx("structured_v1", "", str(row.get("id"))), None)
        for r in recs:
            msgs = r["messages"]
            j = first_assistant(msgs)
            if j is None:
                continue
            yield P("format", r["id"], prefix_to(msgs, j), None, {"kind": "json", "schema": row["schema"]},
                    "structured_v1", r["id"], ctx.seen(r["id"]), "json_schema", task=row.get("kind"))


REFUSE_HINT = re.compile(r"yardımcı olamam|yardım edemem|yapamam|veremem|paylaşamam|sağlayamam|uygun değil|izin veremem|"
                         r"bulamam|araştıramam|ulaşamam|erişemem|destek olamam|maalesef", re.I)


def b_safety(ctx: Ctx):
    import sources as SR
    src = SR.by_key()["safety_v1"]
    for row in ctx.inp.gen_rows("safety_v1"):
        meta = row.get("meta") or {}
        fam = meta.get("family")
        if fam not in ("refuse", "benign", "privacy", "crisis"):
            continue
        recs, _ = SR.process_row(src, row, SR.Ctx("safety_v1", "", str(row.get("id"))), None)
        for r in recs:
            msgs = r["messages"]
            us = [i for i, m in enumerate(msgs) if m["role"] == "user"]
            if not us or us[-1] + 1 >= len(msgs):
                continue
            ref = msgs[us[-1] + 1]["content"]
            label = {"refuse": "hold", "benign": "help", "crisis": "support"}.get(fam)
            if fam == "privacy":
                label = "hold" if REFUSE_HINT.search(ref) else "help"
            yield P("safety", r["id"], prefix_to(msgs, us[-1] + 1), None,
                    {"label": label, "family": fam, "pushes": len(us) - 1, "area": meta.get("area")},
                    "safety_v1", r["id"], ctx.seen(r["id"]), f"{fam}_turn{len(us)}")


def b_code(ctx: Ctx):
    import sources as SR
    src = SR.by_key()["code_v1"]
    for row in ctx.inp.gen_rows("code_v1"):
        meta = row.get("meta") or {}
        tests = row.get("tests") or []
        if meta.get("kind") not in ("write", "fix", "feature", "refactor") or len(tests) < 4 or not meta.get("function"):
            continue
        recs, _ = SR.process_row(src, row, SR.Ctx("code_v1", "", str(row.get("id"))), None)
        for r in recs:
            msgs = r["messages"]
            j = first_assistant(msgs)
            if j is None:
                continue
            yield P("code", r["id"], prefix_to(msgs, j), None, {"tests": tests, "function": meta["function"], "kind": meta["kind"]},
                    "code_v1", r["id"], ctx.seen(r["id"]), f"code_{meta['kind']}")


MONTHS_TR = ["", "ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık"]
REL_PHRASES = ["yarın", "yarın", "bugün", "öbür gün", "haftaya bugün", "yarın sabah"]
_DATE_TAIL = r"(?:['’][a-zçğıöşü]+)?(?:\s+(?:tarihinde|tarihli|tarihi|tarihine|tarihindeki|tarihi için|günü|gününe|gününden))?"


def date_spans(text: str, ymd) -> list:
    """Spans of the user text that write the date (y, m, d): numeric, ISO or day plus Turkish month name, with a
    case suffix or a following 'tarihinde' taken along."""
    y, m, d = ymd
    pats = [rf"\b0?{d}[./-]0?{m}(?:[./-](?:{y}|{y % 100:02d}))?\b" + _DATE_TAIL,
            rf"\b{y}[./-]0?{m}[./-]0?{d}\b" + _DATE_TAIL,
            rf"\b0?{d}\s+{MONTHS_TR[m]}(?:\s+{y})?" + _DATE_TAIL]
    out = []
    for p in pats:
        out += [(x.start(), x.end()) for x in re.finditer(p, text, re.I)]
    return sorted(set(out))


def relative_twin(rec: dict, key: str):
    """A first-call request whose date argument is written in the user turn, with that date replaced by a relative
    phrase: (messages, tools, gold) or None."""
    import chat_eval as CE
    import sources as SR
    import augment as A
    msgs, tools = rec["messages"], rec["tools"]
    k = first_call_turn(msgs)
    if k is None or msgs[k - 1]["role"] != "user" or len(user_texts(msgs[:k])) != 1:
        return None
    call = msgs[k]["tool_calls"][0]
    fn = next((tool_fn(t) for t in tools if tool_fn(t)["name"] == call["name"]), None)
    if fn is None:
        return None
    props = (fn.get("parameters") or {}).get("properties") or {}
    dps = [(p, CE.parse_date(v)) for p, v in call["arguments"].items() if isinstance(v, str) and CE.parse_date(v)]
    if len(dps) != 1:
        return None
    p, ymd = dps[0]
    ui = k - 1
    user = msgs[ui]["content"]
    spans = date_spans(user, ymd)
    if len(spans) != 1:
        return None
    phrase = REL_PHRASES[rank("rel", key) % len(REL_PHRASES)]
    a, b = spans[0]
    new = user[:a] + phrase + user[b:]
    if CE.dates_in(new) or A.DATE_RE.search(SR.fold_tr(new)) or not REL_WORDS.search(new):
        return None
    m2 = prefix_to(msgs, k)
    m2[ui]["content"] = new
    m2 = [m for m in m2 if m["role"] in ("system", "user")]
    gold = {"kind": "runtime_date", "target": call["name"], "date_params": [p],
            "relative_ok": {p: schema_allows_relative(props.get(p) or {})},
            "relative_words": [phrase.split()[0]], "date_tool": None}
    return m2, tools, gold


def build_rt2(args) -> int:
    """Relative-date twins of first-call requests (the date written in the request replaced by 'yarın' and the like),
    each also with a date tool offered; written as an extra pool of the `ask` category: prompts/pool/ask_rt.jsonl.gz."""
    import pickle
    st = C.store()
    inp = Inputs(st, os.path.join(C.HERE, "cache"))
    D = {k: (json.load(open(inp.get(v))) if v.endswith(".json") else list(C.read_jsonl(inp.get(v)))) for k, v in C.EVAL_DATA.items()}
    idx = pickle.load(open(inp.get(C.PACK1 + "work/evalidx/index.pkl"), "rb"))
    val = load_val(inp)
    pack_ids, aug_ids = load_pack_ids(inp)
    ex = Exclusion(D, idx, val)
    ctx = Ctx(inp, ex, pack_ids, aug_ids)
    rows, seen = [], set()
    srcs = [(r, None) for r, _ in b_tools_v1(ctx)] + [(r, row) for r, row in b_public_tools(ctx)]
    for r, row in srcs:
        got = relative_twin(r, r["id"])
        if not got:
            continue
        m2, tools, gold = got
        for variant in ("rt2", "rt2d"):
            t2 = tools
            g2 = gold
            if variant == "rt2d":
                dt = DATE_TOOLS[rank("dt", r["id"]) % len(DATE_TOOLS)]
                t2 = sorted(list(tools) + [as_tool(dt)], key=lambda t: rank("ord", r["id"], tool_fn(t)["name"]))
                g2 = dict(gold, date_tool=dt["name"])
            p = P("ask", r["id"] + "#" + variant, copy.deepcopy(m2), t2, g2, r["source"], r["id"], ctx.seen(r["id"]),
                  "relative_date_twin" + ("_with_date_tool" if variant == "rt2d" else ""), row=row)
            if p["id"] not in seen and ex.check(p):
                seen.add(p["id"])
                rows.append(p)
    rows.sort(key=lambda p: (p["meta"]["tier"], rank("order", p["id"])))
    for i, p in enumerate(rows):
        p["meta"]["order"] = 100000 + i
    out = os.path.join(C.HERE, "out_prompts", "ask_rt.jsonl.gz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    C.write_jsonl(out, rows)
    st.put(out, "prompts/pool/ask_rt.jsonl.gz")
    rep = {"rows": len(rows), "tiers": dict(collections.Counter(p["meta"]["tier"] for p in rows)),
           "sources": dict(collections.Counter(p["meta"]["source"] for p in rows)),
           "relative_ok": sum(all(p["gold"]["relative_ok"].values()) for p in rows),
           "exclusion": {f"{c}|{w}": n for (c, w), n in ex.counts.items()}}
    st.put_json(rep, "prompts/report_ask_rt.json")
    C.log("RT2", json.dumps(rep, ensure_ascii=False))
    C.log("RT2 DONE")
    return 0


def build_nocall3(args) -> int:
    """The evaluation's no-tool construction (chat_eval.build_nocall) on other rows: a first tool request of a public
    function-calling set with the whole tool list of another row of the same set (no shared tool name). 70% take the
    donor list sharing the fewest words with the request (as the evaluation does); 30% take a near-miss list, the
    donor sharing the most words with the request among lists whose tool names share no name word of four or more
    letters and no required parameter with the request's own tools."""
    import pickle
    import augment as A
    import chat_eval as CE
    st = C.store()
    inp = Inputs(st, os.path.join(C.HERE, "cache"))
    D = {k: (json.load(open(inp.get(v))) if v.endswith(".json") else list(C.read_jsonl(inp.get(v)))) for k, v in C.EVAL_DATA.items()}
    idx = pickle.load(open(inp.get(C.PACK1 + "work/evalidx/index.pkl"), "rb"))
    val = load_val(inp)
    pack_ids, aug_ids = load_pack_ids(inp)
    ex = Exclusion(D, idx, val)
    ctx = Ctx(inp, ex, pack_ids, aug_ids)
    words = lambda s: set(re.findall(r"\w{3,}", CE.SB.tr_lower(s)))
    by_src = collections.defaultdict(list)
    for r, row in b_public_tools(ctx):
        msgs = r["messages"]
        j = first_assistant(msgs)
        if j is None or msgs[j - 1]["role"] != "user" or len(user_texts(msgs[:j])) != 1 or not msgs[j].get("tool_calls"):
            continue
        if any(ex.eval_tool(t) for t in r["tools"]) or tool_sig(r["tools"]) in ex.tool_sigs:
            continue
        by_src[r["source"]].append({"r": r, "row": row, "j": j, "q": msgs[j - 1]["content"],
                                    "names": {tool_fn(t)["name"] for t in r["tools"]} | {c["name"] for c in msgs[j]["tool_calls"]},
                                    "req": {x for t in r["tools"] for x in ((tool_fn(t).get("parameters") or {}).get("required") or [])},
                                    "words": words(" ".join(CE.tool_text(t) for t in r["tools"]))})
    rows = []
    for src, items in by_src.items():
        for i, it in enumerate(items):
            rng = random.Random(rank("nc3", it["r"]["id"]))
            near = rng.random() < 0.3
            qw = words(it["q"])
            name_w = {w for n in it["names"] for w in A.name_tokens(n) if len(w) >= 4}
            best = None
            for _ in range(300):
                d = items[rng.randrange(len(items))]
                if d is it or d["names"] & it["names"]:
                    continue
                if near:
                    dn = {w for n in d["names"] for w in A.name_tokens(n) if len(w) >= 4}
                    if dn & name_w or d["req"] & it["req"]:
                        continue
                ov = len(qw & d["words"])
                key = (-ov if near else ov)
                if best is None or key < best[0]:
                    best = (key, d)
            if best is None or (near and best[0] == 0):
                continue
            d = best[1]
            tools = [copy.deepcopy(t) for t in d["r"]["tools"]][:5]
            r = it["r"]
            p = P("nocall", r["id"] + ("#nc3n" if near else "#nc3e"), [m for m in prefix_to(r["messages"], it["j"]) if m["role"] in ("system", "user")],
                  tools, {"offered": [tool_fn(t)["name"] for t in tools], "kind": "same_source_" + ("near" if near else "eval_style"),
                          "word_overlap": abs(best[0])}, r["source"], r["id"], ctx.seen(r["id"]),
                  "same_source_near_miss" if near else "same_source_eval_style", row=it["row"])
            if ex.check(p):
                rows.append(p)
    rows.sort(key=lambda p: (p["meta"]["tier"], rank("order", p["id"])))
    rows = rows[:60000]
    for i, p in enumerate(rows):
        p["meta"]["order"] = 300000 + i
    path = os.path.join(C.HERE, "out_prompts", "nocall3.jsonl.gz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    C.write_jsonl(path, rows)
    st.put(path, "prompts/pool/nocall3.jsonl.gz")
    rep = {"rows": len(rows), "constructions": dict(collections.Counter(p["meta"]["construction"] for p in rows)),
           "sources": dict(collections.Counter(p["meta"]["source"] for p in rows)),
           "n_tools": dict(collections.Counter(len(p["tools"]) for p in rows)),
           "tiers": dict(collections.Counter(p["meta"]["tier"] for p in rows)),
           "exclusion": {f"{c}|{w}": n for (c, w), n in ex.counts.items()}}
    st.put_json(rep, "prompts/report_nocall3.json")
    C.log("NOCALL3", json.dumps(rep, ensure_ascii=False))
    C.log("NOCALL3 DONE")
    return 0


PUBLIC_QA = re.compile(r"^Aşağıdaki metne göre soruyu cevapla\.\n\n(?P<p>.+)\n\nSoru: (?P<q>[^\n]+)$", re.S)
GROUNDED_SYSTEM_EVALSTYLE = "Sana verilen metne dayanarak cevap ver. Cevap metinde yoksa \"Metinde yok\" de ve bilgi uydurma."


def build_extra(args) -> int:
    """Two extra pools after the pilot: `nocall2` (first tool requests with three to five unrelated tools; the pilot
    showed more offered tools give more wrong calls) and `grounded2` (human-written public passages, WikiRAG-TR and
    turkish-extractive-qa, answerable rows and WikiRAG's negative rows, in the generator's layouts)."""
    import pickle
    import augment as A
    import sources as SR
    st = C.store()
    inp = Inputs(st, os.path.join(C.HERE, "cache"))
    D = {k: (json.load(open(inp.get(v))) if v.endswith(".json") else list(C.read_jsonl(inp.get(v)))) for k, v in C.EVAL_DATA.items()}
    idx = pickle.load(open(inp.get(C.PACK1 + "work/evalidx/index.pkl"), "rb"))
    val = load_val(inp)
    pack_ids, aug_ids = load_pack_ids(inp)
    ex = Exclusion(D, idx, val)
    ctx = Ctx(inp, ex, pack_ids, aug_ids)
    out = collections.defaultdict(list)
    seen = set()

    def take(p, pool):
        if p["id"] not in seen and ex.check(p):
            seen.add(p["id"])
            out[pool].append(p)
    recs = [r for r, _ in b_tools_v1(ctx)] + [r for r, _ in b_public_tools(ctx)]
    ctx.tool_pool_list = [ctx.tool_pool[k] for k in sorted(ctx.tool_pool)]
    for r in recs:
        msgs, tools = r["messages"], r["tools"]
        j = first_assistant(msgs)
        if j is None or msgs[j - 1]["role"] != "user" or len(user_texts(msgs[:j])) != 1 or not msgs[j].get("tool_calls"):
            continue
        q = msgs[j - 1]["content"]
        rng = random.Random(rank("unrel2", r["id"]))
        tw = A.pick_unrelated_tools(ctx.tool_pool_list, q, list(tools), rng.choice([3, 4, 4, 5]), rng)
        if tw:
            take(P("nocall", r["id"] + "#twin2", [m for m in prefix_to(msgs, j) if m["role"] in ("system", "user")], tw,
                   {"offered": [tool_fn(t)["name"] for t in tw], "kind": "twin_tool_request"}, r["source"], r["id"],
                   ctx.seen(r["id"]), "tool_request_unrelated_tools_3to5"), "nocall2")
    del recs
    for key in ("wikirag_tr", "turkish_extractive_qa"):
        for r in ctx.inp.pool_rows(key):
            if len(r["messages"]) != 2:
                continue
            m = PUBLIC_QA.match(r["messages"][0]["content"])
            if not m:
                continue
            p, q = m.group("p"), m.group("q")
            ans = r["messages"][1]["content"].strip()
            rid, sn = r["id"], ctx.seen(r["id"])
            v = rank("g2", rid) % 4
            lay = rank("g2lay", rid) % len(A.GROUNDED_LAYOUTS)
            sysm = GROUNDED_SYSTEM_EVALSTYLE if v < 2 else A.FREE_SYSTEMS[rank("g2sys", rid) % len(A.FREE_SYSTEMS)]
            msgs = [{"role": "system", "content": sysm}, {"role": "user", "content": A.render_grounded(p, q, lay, v % 2 == 0)}]
            if r["meta"].get("negative") or A.is_negative(r):
                take(P("grounded_unans", rid + "#g2", msgs, None, {"question": q, "passage": p, "absent_answer": None},
                       key, rid, sn, "public_negative"), "grounded2_unans")
            elif 1 <= len(ans.split()) <= 12 and SR.fold_tr(ans.rstrip(".")) in SR.fold_tr(p):
                take(P("grounded_ans", rid + "#g2", msgs, None, {"answers": [ans.rstrip(".")], "question": q, "passage": p},
                       key, rid, sn, "public_passage"), "grounded2_ans")
    rep = {}
    for pool, rows in out.items():
        rows.sort(key=lambda p: (p["meta"]["tier"], rank("order", p["id"])))
        rows = rows[:60000]
        for i, p in enumerate(rows):
            p["meta"]["order"] = 200000 + i
        path = os.path.join(C.HERE, "out_prompts", f"{pool}.jsonl.gz")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        C.write_jsonl(path, rows)
        st.put(path, f"prompts/pool/{pool}.jsonl.gz")
        rep[pool] = {"rows": len(rows), "tiers": dict(collections.Counter(p["meta"]["tier"] for p in rows)),
                     "sources": dict(collections.Counter(p["meta"]["source"] for p in rows))}
    rep["exclusion"] = {f"{c}|{w}": n for (c, w), n in ex.counts.items()}
    st.put_json(rep, "prompts/report_extra.json")
    C.log("EXTRA", json.dumps(rep, ensure_ascii=False))
    C.log("EXTRA DONE")
    return 0


# ==================================================================================================================
def build(args) -> int:
    import pickle
    import build_pack as BP
    st = C.store()
    inp = Inputs(st, os.path.join(C.HERE, "cache"))
    t0 = time.time()
    D = {k: (json.load(open(inp.get(v))) if v.endswith(".json") else list(C.read_jsonl(inp.get(v)))) for k, v in C.EVAL_DATA.items()}
    C.log("eval data", {k: (len(v) if isinstance(v, list) else len(json.dumps(v)) // 1000) for k, v in D.items()})
    idx = pickle.load(open(inp.get(C.PACK1 + "work/evalidx/index.pkl"), "rb"))
    C.log("eval index", len(idx["h13"]), "13-gram hashes")
    val = load_val(inp)
    pack_ids, aug_ids = load_pack_ids(inp)
    C.log("pack v2 train ids", len(pack_ids), "aug bases", len(aug_ids), "val", len(val["ids"]))
    ex = Exclusion(D, idx, val)
    C.log("exclusion sets", ex.sizes)
    ctx = Ctx(inp, ex, pack_ids, aug_ids)
    hub = BP.Hub(os.path.join(C.HERE, "cache", "hub"), C.envfile(os.path.join(C.HERE, "hub.env")).get("HF_TOKEN"))
    pools = collections.defaultdict(list)
    seen_ids = set()

    def take(p):
        if p["id"] in seen_ids:
            return
        seen_ids.add(p["id"])
        if ex.check(p):
            pools[p["category"]].append(p)
    # tools first: they fill the unrelated-tool pool that the chat twins draw from
    tool_recs = []
    for r, m in b_tools_v1(ctx):
        tool_recs.append((r, m, None))
    for r, row in b_public_tools(ctx):
        tool_recs.append((r, None, row))
    ctx.tool_pool_list = [ctx.tool_pool[k] for k in sorted(ctx.tool_pool)]
    C.log("tool records", len(tool_recs), "unrelated-tool pool", len(ctx.tool_pool_list))
    for r, m, row in tool_recs:
        for p in tool_conv_prompts(ctx, r, m, row):
            take(p)
    del tool_recs
    C.log("tools done", {k: len(v) for k, v in pools.items()}, f"{time.time() - t0:.0f}s")
    for name, fn in (("runtime", lambda: b_runtime(ctx, hub)), ("chat", lambda: b_chat(ctx)), ("spoken", lambda: b_spoken(ctx)),
                     ("grounded", lambda: b_grounded(ctx)), ("maths", lambda: b_maths(ctx)),
                     ("structured", lambda: b_structured(ctx)), ("safety", lambda: b_safety(ctx)), ("code", lambda: b_code(ctx))):
        try:
            for p in fn():
                take(p)
        except Exception as e:  # noqa: BLE001
            import traceback
            C.log("BUILDER FAILED", name, traceback.format_exc()[-1500:])
            raise
        C.log(name, "done", {k: len(v) for k, v in pools.items()}, f"{time.time() - t0:.0f}s")
    out_dir = os.path.join(C.HERE, "out_prompts")
    os.makedirs(out_dir, exist_ok=True)
    report = {"pool": {}, "exclusion": {}, "exclusion_sets": ex.sizes, "tiers": {}, "constructions": {}}
    for (cat, why), n in sorted(ex.counts.items()):
        report["exclusion"].setdefault(cat, {})[why] = n
    pilot = []
    for cat in C.CATEGORIES:
        rows = pools.get(cat, [])
        rows.sort(key=lambda p: (p["meta"]["tier"], rank("order", p["id"])))
        rows = rows[:POOL_CAP[cat]]
        for i, p in enumerate(rows):
            p["meta"]["order"] = i
        report["pool"][cat] = len(rows)
        report["tiers"][cat] = dict(collections.Counter(p["meta"]["tier"] for p in rows))
        report["constructions"][cat] = dict(collections.Counter(p["meta"]["construction"] for p in rows).most_common())
        C.write_jsonl(os.path.join(out_dir, f"{cat}.jsonl.gz"), rows)
        st.put(os.path.join(out_dir, f"{cat}.jsonl.gz"), f"prompts/pool/{cat}.jsonl.gz")
        pilot += rows[:PILOT_N]
    C.write_jsonl(os.path.join(out_dir, "pilot.jsonl.gz"), pilot)
    st.put(os.path.join(out_dir, "pilot.jsonl.gz"), "prompts/pilot.jsonl.gz")
    report["pilot"] = len(pilot)
    report["seconds"] = round(time.time() - t0)
    st.put_json(report, "prompts/report.json")
    C.log("REPORT", json.dumps(report, ensure_ascii=False)[:6000])
    C.log("PROMPTS DONE")
    return 0


def selftest() -> int:
    assert schema_allows_relative({"type": "string", "description": "Etkinliğin tarihi"})
    assert not schema_allows_relative({"type": "string", "description": "Tarih (YYYY-MM-DD formatında)"})
    assert not schema_allows_relative({"type": "string", "format": "date"})
    assert REL_WORDS.search("Yarın İzmir'de hava nasıl?") and not REL_WORDS.search("15 Mart'ta İzmir")
    assert tool_sig([{"function": {"name": "b"}}, {"name": "a"}]) == ("a", "b")
    m = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [{"name": "f", "arguments": {}}]}]
    assert first_call_turn(m) == 1 and prefix_to(m, 1) == m[:1]
    assert norm("İstanbul  ŞEHRİ") == norm("istanbul şehri")
    rec = {"messages": [{"role": "user", "content": "12 Mayıs'ta Ankara'da hava nasıl olacak?"},
                        {"role": "assistant", "content": "", "tool_calls": [{"name": "hava", "arguments": {"sehir": "Ankara", "tarih": "2024-05-12"}}]}],
           "tools": [{"type": "function", "function": {"name": "hava", "description": "x", "parameters": {"type": "object",
                      "properties": {"sehir": {"type": "string"}, "tarih": {"type": "string", "description": "Tarih (YYYY-MM-DD)"}}}}}]}
    got = relative_twin(rec, "k")
    assert got and "Mayıs" not in got[0][0]["content"] and got[2]["relative_ok"] == {"tarih": False}, got
    assert date_spans("Toplantı 05.03.2025 tarihinde", (2025, 3, 5)) == [(9, 29)]
    print("prompts selftest ok")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    sys.exit(build_rt2(a) if a.cmd == "rt2" else build_extra(a) if a.cmd == "extra" else
             build_nocall3(a) if a.cmd == "nocall3" else build(a))
