"""RLVR (GRPO) prompt pools from dpo1_blend's own pass rates, on cloud machine
sessions in /workspace/bench.

    python pools.py cand        # CPU: candidate prompts (tools and abstention; maths) + rollout specs -> rlvr/cand/
    python pools.py letters     # CPU, after the maths rollouts: letter-only maths items from all-pass problems
    python pools.py final       # CPU, after every rollout: pass rates, band filter, splits, pools, report, review pages
    python pools.py --selftest

Candidates are rows of the DPO round 1 prompt pool (ufakzeka-2/step7/dpo_r1/prompts/pool/, built with prompts.py's
exclusion check) plus maths rows of the generated maths sets outside that pool; every candidate passes prompts.py's
Exclusion again (chat_eval's tool items and their tool lists, tools_none and tools_fair lists, XQuAD questions and
passages, GSM8K test in both languages, the unseen maths set, TurkishMMLU / BILGEM / MMLU texts, HumanEval / MBPP,
pack v2 validation ids and user turns, the 13-gram evaluation index) and this step's extra check (the 318 reserved
safety rows by pool id, row id and first user text; the blind preference prompts and the safety_hold_v2 items by id,
row id, user text and 13-gram). Maths rows must be tier 0 (not in pack v2 train), multi-step, and have an answer
equal to their own arithmetic expression.

Pool rows (the GRPO trainer's input, ufakzeka2/train/grpo_data.py): id, domain, split, prompt_text (the text sampled
from), max_new, verifier (grpo_data.verifier_from_dpo of the DPO-shaped prompt), meta (source, construction, pass rate
over 8 samples of dpo1_blend, mean reward, the DPO-shaped {category, gold})."""
from __future__ import annotations

import argparse
import ast
import collections
import copy
import heapq
import json
import operator
import os
import random
import re
import sys
import time

import common8 as K

C = K.C
C.add_paths()

SEED = "rlvr_r1"
# train targets per tools domain and held-out rows
TARGET = {"toolcall_opt": 1300, "toolcall": 700, "nocall": 1200, "ask_missing": 500, "ask_date": 500,
          "grounded_ans": 700, "grounded_unans": 500, "letter": 600}
HELDOUT = {d: 60 for d in TARGET}
SLACK = 1.12                     # extra candidates per domain for broken items
MAX_NEW = {"toolcall_opt": 384, "toolcall": 384, "nocall": 384, "ask_missing": 384, "ask_date": 384,
           "grounded_ans": 256, "grounded_unans": 256, "letter": 384, "maths": 768}
N_SAMPLES, TEMPERATURE, TOP_P = 8, 1.0, 1.0     # the trainer's sampling
MATHS_CAND_CAP = 120000
MATHS_FIRST = 40000              # maths candidates in the first rollout spec; extended if the band holds too few
MATHS_HELDOUT = 500
BAND = (1, 6)                    # passes out of 8 kept for maths
LETTER_MATHS = 700
REVIEW_N = 30
LETTER_ASKS = ["Yalnızca doğru seçeneğin harfini yaz.", "Sadece doğru şıkkın harfini yaz.",
               "Cevap olarak yalnızca harfi ver.", "Doğru seçeneğin harfini yaz, açıklama ekleme."]
NOCALL_MIX = {"same_source_eval_style": 0.60, "same_source_near_miss": 0.15, "tool_request_unrelated_tools_3to5": 0.10,
              "tool_request_unrelated_tools": 0.05, "chat_request_unrelated_tools": 0.05, "own_nocall_row": 0.05}
GROUNDED_ANS_MIX = {"grounded_qa_v1": 0.6, "wikirag_tr": 0.2, "turkish_extractive_qa": 0.2}
GROUNDED_UNANS_MIX = {"yok_row": 0.5, "cross_passage": 0.35, "public_negative": 0.15}


def rank(*parts) -> int:
    from ufakzeka2.data.build.records import seeded_u64
    return seeded_u64(SEED, *[str(p) for p in parts])


# ---------------------------------------------------------------- extra exclusion (this step's additions)
ROOT_RE = re.compile(r"([a-z_]+_v1-\d{5}-\d{4})")


def row_root(x: str) -> str | None:
    m = ROOT_RE.search(x or "")
    return m.group(1) if m else None


def grams13(text: str) -> set:
    w = text.split()
    return {hash(" ".join(w[i:i + 13])) for i in range(len(w) - 12)}


class Extra:
    def __init__(self, st):
        import prompts as PR
        self.PR = PR
        res, pref, sh = st.get_json(K.RESERVED), st.get_json(K.PREF_PROMPTS), st.get_json(K.SAFETY_HOLD)
        pp = pref["prompts"] if isinstance(pref, dict) else pref
        self.ids = set(res["pool_ids"]) | set(res["row_ids"]) | {p["id"] for p in pp}
        self.roots = {r for r in (row_root(x) for x in self.ids) if r}
        texts = [r["first_user_text"] for r in res["rows"]]
        texts += [m["content"] for p in pp for m in p["messages"] if m["role"] == "user"]
        texts += [s for s in PR.walk_strings(sh) if isinstance(s, str) and len(s.split()) >= 6]
        self.texts = {PR.norm(t) for t in texts}
        self.grams = set()
        for t in self.texts:
            self.grams |= grams13(t)
        self.counts = collections.Counter()
        self.sizes = {"reserved_rows": len(res["rows"]), "pref_prompts": len(pp), "ids": len(self.ids),
                      "row_roots": len(self.roots), "texts": len(self.texts), "grams13": len(self.grams)}

    def reason(self, p: dict) -> str | None:
        src = p["meta"].get("src_id") or ""
        if p["id"] in self.ids or src in self.ids:
            return "reserved_or_pref_id"
        if row_root(src) in self.roots or row_root(p["id"]) in self.roots:
            return "reserved_or_pref_row"
        us = [self.PR.norm(u) for u in self.PR.user_texts(p["messages"])]
        if any(u in self.texts for u in us):
            return "reserved_or_pref_text"
        if any(grams13(u) & self.grams for u in us):
            return "reserved_or_pref_13gram"
        return None


def exclusion(st):
    """prompts.py's Exclusion (as the DPO pool was built) and this step's extra check."""
    import pickle
    import prompts as PR
    inp = PR.Inputs(st, os.path.join(K.HERE, "cache"))
    D = {k: (json.load(open(inp.get(v))) if v.endswith(".json") else list(C.read_jsonl(inp.get(v))))
         for k, v in C.EVAL_DATA.items()}
    idx = pickle.load(open(inp.get(C.PACK1 + "work/evalidx/index.pkl"), "rb"))
    val = PR.load_val(inp)
    pack_ids, aug_ids = PR.load_pack_ids(inp)
    ex = PR.Exclusion(D, idx, val)
    ctx = PR.Ctx(inp, ex, pack_ids, aug_ids)
    return inp, ex, Extra(st), ctx


# ---------------------------------------------------------------- maths helpers
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def safe_eval(expr: str):
    """An arithmetic expression (numbers, + - * / // % **, parentheses, unary minus) or None."""
    e = (expr or "").replace("×", "*").replace("÷", "/").replace("−", "-").replace(",", ".")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 10:
                raise ValueError("power")
            return _OPS[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        raise ValueError("node")
    try:
        return float(ev(ast.parse(e, mode="eval")))
    except Exception:  # noqa: BLE001
        return None


def n_ops(expr: str) -> int:
    return len(re.findall(r"[-+*/×÷]", re.sub(r"^\s*-", "", expr or "")))


def same(a, b) -> bool:
    return a is not None and b is not None and (abs(a - b) <= 1e-6 or abs(a - b) <= 1e-6 * abs(b))


def fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s.replace(".", ",")


def maths_candidates(ctx, ex, extra, counts):
    """Rows of maths_tr_v1 and maths_adapt_v1 in the DPO maths pool's 12% sample and a further 18% (by the same
    hash), tier 0, accepted by the pack filters, multi-step, answer equal to the row's own expression."""
    import sources as SR
    import prompts as PR
    out = []
    for name in ("maths_tr_v1", "maths_adapt_v1"):
        src = SR.by_key()[name]
        for row in ctx.inp.gen_rows(name):
            b = PR.rank("mkeep", name, row.get("id")) % 100
            if b >= 30:
                continue
            soru = (row.get("soru") or "").strip()
            val = row.get("cevap_value")
            rid = f"{name}:{row.get('id')}"
            if not soru or val is None:
                counts["maths|no_answer"] += 1; continue
            if ctx.seen(rid):
                counts["maths|tier1_pack_train"] += 1; continue
            ev = safe_eval(row.get("ifade") or "")
            if not same(ev, float(val)):
                counts["maths|answer_not_verified"] += 1; continue
            steps = (row.get("spec") or {}).get("steps")
            ops = n_ops(row.get("ifade") or "")
            if (steps is not None and steps < 3) or ops < 2:
                counts["maths|not_multi_step"] += 1; continue
            recs, _ = SR.process_row(src, row, SR.Ctx(name, "", str(row.get("id"))), None)
            if not recs:
                counts["maths|pack_filter"] += 1; continue
            p = PR.P("maths", rid, [{"role": "user", "content": soru}], None, {"answer": float(val), "question": soru},
                     name, rid, False, "question_alone", steps=steps, ops=ops, in_dpo_sample=b < 12,
                     cozum=row.get("cozum") or [], cevap=str(row.get("cevap") or ""))
            why = ex.reason(p) or extra.reason(p)
            if why:
                counts[f"maths|{why}"] += 1; continue
            counts["maths|kept"] += 1
            p["domain"] = "maths"
            out.append(p)
    out.sort(key=lambda p: rank("mord", p["id"]))
    return out[:MATHS_CAND_CAP]


# ---------------------------------------------------------------- tools-and-abstention candidates
def optional_args(p) -> list[str]:
    by = {PR_tool_fn(t).get("name"): PR_tool_fn(t) for t in p.get("tools") or []}
    out = []
    for c in p["gold"]["calls"]:
        req = set(((by.get(c["name"]) or {}).get("parameters") or {}).get("required") or [])
        out += [k for k, v in (c.get("arguments") or {}).items() if k not in req and v not in (None, "", [], {})]
    return out


def PR_tool_fn(t):
    return t.get("function", t) if isinstance(t, dict) else {}


def domain_of(p) -> tuple[str | None, str]:
    """(domain, bucket for the mix) of a DPO pool row."""
    cat, con, src = p["category"], p["meta"].get("construction", ""), p["meta"].get("source", "")
    if cat == "toolcall":
        return ("toolcall_opt" if optional_args(p) else "toolcall"), src
    if cat == "nocall":
        return "nocall", con
    if cat == "ask":
        return ("ask_missing" if p["gold"].get("kind") == "missing" else "ask_date"), con
    if cat == "grounded_ans":
        return "grounded_ans", src
    if cat == "grounded_unans":
        return "grounded_unans", con
    if cat == "format" and (p.get("gold") or {}).get("kind") == "letter":
        return "letter", con
    return None, ""


def pick(rows, n, mix=None, key=lambda p: p["_b"]):
    """n rows in order, each bucket at most its share of n (when a mix is given), the rest filled in order."""
    if not mix:
        return rows[:n]
    cap = {b: int(round(f * n)) for b, f in mix.items()}
    got, left, used = [], [], collections.Counter()
    for r in rows:
        b = key(r)
        if b in cap and used[b] < cap[b]:
            got.append(r); used[b] += 1
        else:
            left.append(r)
        if len(got) >= n:
            break
    got += left[:n - len(got)]
    return got


def cand(a) -> int:
    st = K.store()
    t0 = time.time()
    inp, ex, extra, ctx = exclusion(st)
    C.log("exclusion sets", ex.sizes, "extra", extra.sizes)
    used = set()
    pairs_p = inp.get(K.DPO_PAIRS)
    for r in C.read_jsonl(pairs_p):
        used.add(r["id"])
    C.log("prompts used in DPO round 1 pairs", len(used))
    counts = collections.Counter()
    by_dom = collections.defaultdict(list)
    heaps, tick, KEEP = collections.defaultdict(list), __import__("itertools").count(), 6000
    files = ["toolcall", "nocall3", "nocall2", "nocall", "ask", "ask_rt", "grounded_ans", "grounded2_ans",
             "grounded_unans", "grounded2_unans", "format"]
    for f in files:
        for p in C.read_jsonl(inp.get(K.DPO_POOL + f + ".jsonl.gz")):
            dom, b = domain_of(p)
            if dom is None:
                continue
            why = ex.reason(p) or extra.reason(p)
            if why:
                counts[f"{dom}|{why}"] += 1
                continue
            counts[f"{dom}|kept"] += 1
            p["domain"], p["_b"], p["_f"] = dom, b, f
            p["meta"]["dpo_pool_file"] = f
            p["meta"]["in_dpo_pairs"] = p["id"] in used
            # memory bound: per (domain, bucket) only the KEEP rows first in selection order
            k = (p["meta"].get("tier", 0), p["meta"]["in_dpo_pairs"], rank("ord", dom, p["id"]))
            hp = heaps[(dom, b)]
            item = (-k[0], -int(k[1]), -k[2], next(tick), p)
            if len(hp) < KEEP:
                heapq.heappush(hp, item)
            elif item[:3] > hp[0][:3]:
                heapq.heapreplace(hp, item)
    for (dom, b), hp in heaps.items():
        by_dom[dom] += [x[-1] for x in hp]
    del heaps
    C.log("tools candidates before selection", {d: len(v) for d, v in by_dom.items()}, f"{time.time() - t0:.0f}s")
    mixes = {"nocall": NOCALL_MIX, "grounded_ans": GROUNDED_ANS_MIX, "grounded_unans": GROUNDED_UNANS_MIX}
    taken_src, taken_text, out = set(), set(), []
    import prompts as PR
    for dom in TARGET:
        rows = by_dom.get(dom, [])
        rows.sort(key=lambda p: (p["meta"].get("tier", 0), p["meta"]["in_dpo_pairs"], rank("ord", dom, p["id"])))
        uniq = []
        for p in rows:
            s = p["meta"].get("src_id") or p["id"]
            u = PR.norm("\n".join(PR.user_texts(p["messages"])))
            if s in taken_src or u in taken_text:
                continue
            uniq.append(p)
        n = int((TARGET[dom] + HELDOUT[dom]) * SLACK)
        if dom == "letter":
            n = int((TARGET[dom] + HELDOUT[dom]) * SLACK) - LETTER_MATHS     # the rest come from `letters`
        got = pick(uniq, n, mixes.get(dom))
        for p in got:
            taken_src.add(p["meta"].get("src_id") or p["id"])
            taken_text.add(PR.norm("\n".join(PR.user_texts(p["messages"]))))
            p.pop("_b"); p.pop("_f")
            out.append(p)
        counts[f"{dom}|selected"] = len(got)
    for p in out:
        p["meta"]["optional_args"] = optional_args(p) if p["category"] == "toolcall" else None
    out.sort(key=lambda p: rank("shard", p["id"]))
    d = os.path.join(K.HERE, "out_cand")
    os.makedirs(d, exist_ok=True)
    C.write_jsonl(os.path.join(d, "tools.jsonl.gz"), out)
    st.put(os.path.join(d, "tools.jsonl.gz"), "cand/tools.jsonl.gz")
    C.log("tools candidates", len(out), dict(collections.Counter(p["domain"] for p in out)), f"{time.time() - t0:.0f}s")
    maths = maths_candidates(ctx, ex, extra, counts)
    C.write_jsonl(os.path.join(d, "maths.jsonl.gz"), maths)
    st.put(os.path.join(d, "maths.jsonl.gz"), "cand/maths.jsonl.gz")
    C.log("maths candidates", len(maths), f"{time.time() - t0:.0f}s")
    rep = {"tools": dict(collections.Counter(p["domain"] for p in out)), "maths": len(maths),
           "tools_sources": {dom: dict(collections.Counter(p["meta"]["source"] for p in out if p["domain"] == dom)) for dom in TARGET},
           "tools_constructions": {dom: dict(collections.Counter(p["meta"]["construction"] for p in out if p["domain"] == dom)) for dom in TARGET},
           "tools_in_dpo_pairs": dict(collections.Counter(p["domain"] for p in out if p["meta"]["in_dpo_pairs"])),
           "maths_sources": dict(collections.Counter(p["meta"]["source"] for p in maths)),
           "maths_in_dpo_sample": sum(p["meta"]["in_dpo_sample"] for p in maths),
           "exclusion": {k: v for k, v in sorted(counts.items())}, "exclusion_sets": ex.sizes, "extra_sets": extra.sizes,
           "exclusion_prompts_py": {f"{c}|{w}": n for (c, w), n in ex.counts.items()}, "seconds": round(time.time() - t0)}
    st.put_json(rep, "cand/report.json")
    common = {"shard_size": 500, "n": N_SAMPLES, "temperature": TEMPERATURE, "top_p": TOP_P, "max_new": MAX_NEW}
    st.put_json(dict(common, sources=[{"key": K.RL + "cand/tools.jsonl.gz", "name": "tools"}]), "runs/tools.json")
    st.put_json(dict(common, shard_size=1000, sources=[{"key": K.RL + "cand/maths.jsonl.gz", "name": "maths", "start": 0,
                                                         "end": MATHS_FIRST}]), "runs/maths.json")
    C.log("CAND", json.dumps(rep, ensure_ascii=False)[:5000])
    C.log("CAND DONE")
    return 0


# ---------------------------------------------------------------- letter-only maths items
def letters(a) -> int:
    """Letter-only items from maths candidates dpo1_blend solved in all 8 samples (they leave the maths pool anyway): the
    question, the answer among wrong values taken from the row's own intermediate results and near misses, 4 or 5
    options, one of the letter-only asks."""
    import prompts as PR
    st = K.store()
    cands = {p["id"]: p for p in C.read_jsonl(PR.Inputs(st, os.path.join(K.HERE, "cache")).get(K.RL + "cand/maths.jsonl.gz"))}
    allpass = []
    for r in rollout_rows(st, "maths"):
        p = cands.get(r["id"])
        if p and all(score_one(p, s).passed for s in r["samples"]):
            allpass.append(p)
    allpass.sort(key=lambda p: rank("lm", p["id"]))
    out = []
    for p in allpass:
        ans = p["gold"]["answer"]
        rng = random.Random(rank("lmo", p["id"]))
        inter = []
        for step in p["meta"].get("cozum") or []:
            m = re.findall(r"=\s*([-\d.,]+)", step)
            if m:
                import chat_eval as CE
                v = CE.tr_num(m[-1])
                if v is not None and not same(v, ans) and v > 0:
                    inter.append(v)
        near = [ans + d for d in (1, -1, 2, 10, -10, 100)] + [ans * 2, ans / 2, ans * 1.1, ans * 0.9]
        near = [v for v in near if v > 0 and (abs(ans - round(ans)) > 1e-9 or abs(v - round(v)) < 1e-9)]
        n = rng.choice([4, 5])
        opts, seen = [], {fmt_num(ans)}
        for v in list(dict.fromkeys(inter)) + rng.sample(near, len(near)):
            s = fmt_num(v)
            if s not in seen:
                seen.add(s); opts.append(s)
            if len(opts) == n - 1:
                break
        if len(opts) < n - 1:
            continue
        rng.shuffle(opts)
        pos = rng.randrange(n)
        opts.insert(pos, fmt_num(ans))
        import chat_eval as CE
        user = CE.mc_user(p["gold"]["question"], opts, LETTER_ASKS[rank("lask", p["id"]) % len(LETTER_ASKS)])
        q = PR.P("format", p["id"].split(":", 1)[1] + "#mcm", [{"role": "user", "content": user}], None,
                 {"kind": "letter", "letter": "ABCDE"[pos], "n": n, "options": opts, "question": p["gold"]["question"]},
                 p["meta"]["source"], p["meta"]["src_id"], False, "letter_maths")
        q["domain"] = "letter"
        out.append(q)
        if len(out) >= LETTER_MATHS:
            break
    d = os.path.join(K.HERE, "out_cand")
    os.makedirs(d, exist_ok=True)
    C.write_jsonl(os.path.join(d, "letters.jsonl.gz"), out)
    st.put(os.path.join(d, "letters.jsonl.gz"), "cand/letters.jsonl.gz")
    st.put_json({"shard_size": 500, "n": N_SAMPLES, "temperature": TEMPERATURE, "top_p": TOP_P, "max_new": MAX_NEW,
                 "sources": [{"key": K.RL + "cand/letters.jsonl.gz", "name": "letters"}]}, "runs/letters.json")
    C.log("LETTERS", len(out), "from", len(allpass), "all-pass maths problems")
    C.log("LETTERS DONE")
    return 0


# ---------------------------------------------------------------- scoring with the trainer's rewards
_VCACHE = {}


def verifier_of(p: dict) -> dict:
    """The trainer's verifier for a DPO-shaped prompt, with the fields its pool builder fills (tools, context, user)."""
    if p["id"] not in _VCACHE:
        from ufakzeka2.train import grpo_data as GD
        v = GD.verifier_from_dpo(p)
        v.setdefault("tools", p.get("tools") or [])
        v.setdefault("context", GD.conversation_text(p["messages"]))
        v.setdefault("user", GD.conversation_text(p["messages"], ("user",)))
        _VCACHE[p["id"]] = v
    return _VCACHE[p["id"]]


def score_one(p: dict, s: dict):
    from ufakzeka2.train import grpo_rewards as GR
    return GR.score(verifier_of(p), s["text"], s["finished"])


def rollout_rows(st, run):
    pre = K.RL + f"rollouts/{run}/"
    for k, _ in sorted(st.ls(pre)):
        if not k.endswith(".jsonl.gz") or "/claims/" in k:
            continue
        p = os.path.join(K.HERE, "cache8", k.replace("/", "__"))
        if not os.path.exists(p):
            st.get(k, p)
        yield from C.read_jsonl(p)


# ---------------------------------------------------------------- fixes found by reading 30 rows per domain
QA_ID = re.compile(r"QA-TR-\d+")
LETTER_READING_CAP = 150


def clean(p: dict) -> str | None:
    """Gold fixes and drops from the read of the preview pages: an optional argument whose gold value is
    a boolean or null cannot be checked as stated by the user (an invented default such as html=false), so it leaves
    the gold (the reward then neither asks for it nor penalises it); a gold call with an empty value ([] or "") or a
    value over 300 characters encodes something the user never gave; a grounded answer that is the record's own id
    (synthetic QA-TR rows) teaches nothing. Returns a drop reason or None; re-files toolcall rows by optional args."""
    if p["category"] == "toolcall":
        by = {PR_tool_fn(t).get("name"): PR_tool_fn(t) for t in p.get("tools") or []}
        for c in p["gold"]["calls"]:
            req = set(((by.get(c["name"]) or {}).get("parameters") or {}).get("required") or [])
            args = c.get("arguments") or {}
            for k in [k for k, v in args.items() if k not in req and (v is None or isinstance(v, bool))]:
                args.pop(k)
            if any(v in ("", [], {}) for v in args.values()):
                return "gold_empty_value"
            if any(isinstance(v, str) and len(v) > 300 for v in args.values()):
                return "gold_long_value"
        p["meta"]["optional_args"] = optional_args(p)
        p["domain"] = "toolcall_opt" if p["meta"]["optional_args"] else "toolcall"
    if p["category"] == "grounded_ans" and any(QA_ID.search(x or "") for x in p["gold"].get("answers") or []):
        return "answer_is_record_id"
    return None


def gold_key(p: dict) -> str:
    return json.dumps(sorted(json.dumps(c, sort_keys=True, ensure_ascii=False) for c in p["gold"]["calls"]), ensure_ascii=False)


# ---------------------------------------------------------------- final pools
def final(a) -> int:
    import prompts as PR
    from tokenizers import Tokenizer
    from ufakzeka2.train import dpo_data as DD
    from ufakzeka2.train import grpo_data as GD
    from ufakzeka2.train import grpo_rewards as GR
    st = K.store()
    inp = PR.Inputs(st, os.path.join(K.HERE, "cache"))
    tok_path = inp.get(GD.TOKENIZER_KEY)
    tok = Tokenizer.from_file(tok_path)
    hdr = DD.assistant_header()
    cands = {}
    for name in ("tools", "maths", "letters"):
        key = K.RL + f"cand/{name}.jsonl.gz"
        if st.head(key):
            for p in C.read_jsonl(inp.get(key)):
                p["_drop"] = clean(p)
                cands[p["id"]] = p
    rep = {"sampling": {"model": K.BLEND, "n": N_SAMPLES, "temperature": TEMPERATURE, "top_p": TOP_P, "backend": "vLLM bf16"},
           "reward": "ufakzeka2/train/grpo_rewards.score; pass = the kind's full reward", "broken": collections.Counter()}
    per = {}
    for run in (("tools", "letters") if getattr(a, "review_only", False) else ("tools", "letters", "maths")):
        for r in rollout_rows(st, run):
            p = cands.get(r["id"])
            if p is None or r["id"] in per:
                continue
            probs = GR.check_verifier(verifier_of(p))
            try:
                tok_ok = DD.encode_prompt(tok, r["prompt_text"], hdr) == r["prompt_ids"]
            except ValueError:
                tok_ok = False
            sc = [score_one(p, s) for s in r["samples"]]
            vk = [x.kind for x in sc]
            broken = (p["_drop"] or ("verifier_problem" if probs else "prompt_tokens_differ" if not tok_ok else
                      "verifier_error" if any(k.startswith("verifier_error") for k in vk) else None))
            if broken:
                rep["broken"][f"{p['domain']}|{broken}"] += 1
            dpo_right = sum(v["verdict"] == "right" for v in r["verdicts"])
            r.pop("prompt_ids", None); r.pop("verdicts", None)       # memory: 120,000 maths rows on a 12 GB session
            per[r["id"]] = {"p": p, "r": r, "sc": sc, "k": sum(x.passed for x in sc),
                            "reward": sum(x.reward for x in sc) / len(sc), "broken": broken, "dpo_right": dpo_right}
    # tools pool: every domain, broken items out, held-out rows per domain by hash
    tools_rows, table = {"train": [], "heldout": []}, {}
    seen_gold = set()
    for x in sorted(per.values(), key=lambda x: rank("split", x["p"]["id"])):
        if x["p"]["category"] == "toolcall" and not x["broken"]:
            g = gold_key(x["p"])
            if g in seen_gold:
                x["broken"] = "duplicate_gold_call"
                rep["broken"][f"{x['p']['domain']}|duplicate_gold_call"] += 1
            seen_gold.add(g)
    n_read = 0
    for x in sorted(per.values(), key=lambda x: rank("split", x["p"]["id"])):
        if x["p"]["meta"].get("construction") == "letter_reading" and not x["broken"]:
            n_read += 1
            if n_read > LETTER_READING_CAP:
                x["broken"] = "letter_reading_cap"
    for dom in TARGET:
        xs = [x for x in per.values() if x["p"]["domain"] == dom]
        ok = sorted([x for x in xs if not x["broken"]], key=lambda x: rank("split", x["p"]["id"]))
        ho, tr = ok[:HELDOUT[dom]], ok[HELDOUT[dom]:HELDOUT[dom] + TARGET[dom]]
        hist = collections.Counter(x["k"] for x in ok)
        table[dom] = {"rolled_out": len(xs), "broken": len(xs) - len(ok), "train": len(tr), "heldout": len(ho),
                      "pass_rate": round(sum(x["k"] for x in ok) / max(1, 8 * len(ok)), 4),
                      "mean_reward": round(sum(x["reward"] for x in ok) / max(1, len(ok)), 4),
                      "all_pass": round(hist[8] / max(1, len(ok)), 4), "all_fail": round(hist[0] / max(1, len(ok)), 4),
                      "dpo_verifier_right_rate": round(sum(x["dpo_right"] for x in ok) / max(1, 8 * len(ok)), 4),
                      "hist_passes_of_8": {str(k): hist[k] for k in range(9)},
                      "dropped": dict(collections.Counter(x["broken"] for x in xs if x["broken"]))}
        if dom.startswith("ask"):     # full-reward replies that still write a calendar date the user never gave
            def bad_date(x, s, c):
                return c.passed and bool(GR.dates_in(GR.body(s["text"])) - GR.dates_in(x["p"]["messages"][-1]["content"] or ""))
            table[dom]["passed_samples_with_unstated_date"] = sum(bad_date(x, s, c) for x in ok for s, c in zip(x["r"]["samples"], x["sc"]))
            table[dom]["passed_samples"] = sum(c.passed for x in ok for c in x["sc"])
        for c in sorted({x["p"]["meta"].get("construction") for x in ok} - {None}):
            ys = [x for x in ok if x["p"]["meta"].get("construction") == c]
            table[dom].setdefault("by_construction", {})[c] = {"n": len(ys), "pass_rate": round(sum(y["k"] for y in ys) / (8 * len(ys)), 4)}
        tools_rows["heldout"] += [row_of(x, "heldout") for x in ho]
        tools_rows["train"] += [row_of(x, "train") for x in tr]
    rep["tools"] = {"per_domain": table, "rows": {s: len(v) for s, v in tools_rows.items()}}
    if getattr(a, "review_only", False):                   # a look before the maths rollouts end: pages and table only
        review(st, {k: x for k, x in per.items() if x["p"]["domain"] != "maths"})
        rep["broken"] = dict(rep["broken"])
        st.put_json(rep, "pools/report_preview.json")
        C.log("PREVIEW", json.dumps(rep, ensure_ascii=False)[:6000])
        C.log("PREVIEW DONE")
        return 0
    # maths pool: the band
    xs = [x for x in per.values() if x["p"]["domain"] == "maths"]
    okm = [x for x in xs if not x["broken"]]
    before = collections.Counter(x["k"] for x in okm)
    band, seen_q = [], set()
    for x in sorted([x for x in okm if BAND[0] <= x["k"] <= BAND[1]], key=lambda x: rank("msplit", x["p"]["id"])):
        if x["r"]["prompt_text"] in seen_q:          # the same question in two generated rows: one copy only
            rep["broken"]["maths|duplicate_question"] += 1
            continue
        seen_q.add(x["r"]["prompt_text"])
        band.append(x)
    after = collections.Counter(x["k"] for x in band)
    # held-out stratified by source and by pass count
    strata = collections.defaultdict(list)
    for x in band:
        strata[(x["p"]["meta"]["source"], x["k"])].append(x)
    ho_ids = set()
    for key_, ys in sorted(strata.items()):
        q = int(round(MATHS_HELDOUT * len(ys) / max(1, len(band))))
        ho_ids |= {y["p"]["id"] for y in ys[:q]}
    maths_rows = {"heldout": [row_of(x, "heldout") for x in band if x["p"]["id"] in ho_ids],
                  "train": [row_of(x, "train") for x in band if x["p"]["id"] not in ho_ids]}
    trunc = sum(not s["finished"] for x in okm for s in x["r"]["samples"])
    rep["maths"] = {"rolled_out": len(xs), "broken": len(xs) - len(okm), "band_passes_of_8": list(BAND),
                    "hist_before": {str(k): before[k] for k in range(9)},
                    "hist_after": {str(k): after[k] for k in range(9)},
                    "pass_rate_before": round(sum(x["k"] for x in okm) / max(1, 8 * len(okm)), 4),
                    "pass_rate_after": round(sum(x["k"] for x in band) / max(1, 8 * len(band)), 4),
                    "samples_cut_at_max_new": trunc, "rows": {s: len(v) for s, v in maths_rows.items()},
                    "sources_train": dict(collections.Counter(r["meta"]["source"] for r in maths_rows["train"])),
                    "steps_train": dict(collections.Counter(str(r["meta"].get("steps")) for r in maths_rows["train"]))}
    rep["maths"]["duplicate_questions_dropped"] = rep["broken"].get("maths|duplicate_question", 0)
    rep["broken"] = dict(rep["broken"])
    # disjointness checks
    for name, rows in (("tools", tools_rows), ("maths", maths_rows)):
        a_ = {r["prompt_text"] for r in rows["train"]}
        b_ = {r["prompt_text"] for r in rows["heldout"]}
        rep[name]["train_heldout_shared_prompts"] = len(a_ & b_)
        ids = [r["id"] for s in rows.values() for r in s]
        rep[name]["duplicate_ids"] = len(ids) - len(set(ids))
    cand_rep = st.get_json(K.RL + "cand/report.json") or {}
    rep["exclusion"] = {"applied": ["prompts.py Exclusion (chat_eval tool items, tools_none and tools_fair lists, XQuAD "
                                    "questions and passages, GSM8K test TR and EN, unseen maths, TurkishMMLU / BILGEM / "
                                    "MMLU texts, HumanEval / MBPP, pack v2 val ids and user turns, 13-gram evaluation index)",
                                    "318 reserved safety rows by pool id, row id, first user text",
                                    "blind preference prompts and safety_hold_v2 items by id, row id, user text, 13-gram",
                                    "maths: tier 0 only, answer equals the row's expression, multi-step"],
                        "counts": cand_rep.get("exclusion"), "sets": cand_rep.get("exclusion_sets"),
                        "extra_sets": cand_rep.get("extra_sets")}
    rep["sources"] = {"dpo_pool": K.DPO_POOL, "tools_sources": cand_rep.get("tools_sources"),
                      "tools_constructions": cand_rep.get("tools_constructions"),
                      "maths_sets": ["ufakzeka-2/step5/gen/maths_tr_v1", "ufakzeka-2/step5/gen/maths_adapt_v1"],
                      "letter": "letter_reading (grounded_qa_v1, own generated) and letter_maths (built here from "
                                "maths problems dpo1_blend solved 8 of 8)"}
    out = os.path.join(K.HERE, "out_pools")
    for name, rows in (("tools", tools_rows), ("maths", maths_rows)):
        for s in ("train", "heldout"):
            p = os.path.join(out, name, f"{s}.jsonl.gz")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            GD._write_gz(p, sorted(rows[s], key=lambda r: r["id"]))
        # the trainer's own builder accepts the rows (run here as a check; its output is not uploaded)
        # the trainer's builder: its output directory is what the trainer reads (pack/rlvr/<name> on the storage volume)
        bdir = os.path.join(K.HERE, "grpo_built", name)
        import shutil
        shutil.rmtree(bdir, ignore_errors=True)
        try:
            man = GD.build([os.path.join(out, name, "train.jsonl.gz"), os.path.join(out, name, "heldout.jsonl.gz")],
                           tok_path, bdir, log=C.log)
            rep[name]["grpo_data_build"] = {"ok": True, "rows": man["rows"], "max_prompt_tokens": man["max_prompt_tokens"],
                                            "store": K.RL + f"pools_built/{name}/"}
        except SystemExit as e:
            rep[name]["grpo_data_build"] = {"ok": False, "error": str(e)[:500]}
        for s in ("train", "heldout"):
            st.put(os.path.join(out, name, f"{s}.jsonl.gz"), f"pools/{name}/{s}.jsonl.gz")
        if rep[name]["grpo_data_build"]["ok"]:
            for f in sorted(os.listdir(bdir)):           # manifest.json last
                if f != "manifest.json":
                    st.put(os.path.join(bdir, f), f"pools_built/{name}/{f}")
            st.put(os.path.join(bdir, "manifest.json"), f"pools_built/{name}/manifest.json")
    rep["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    review(st, per)
    st.put_json(rep, "pools/report.json")
    C.log("FINAL", json.dumps(rep, ensure_ascii=False)[:8000])
    if not all(rep[n]["grpo_data_build"]["ok"] for n in ("tools", "maths")):
        C.log("FINAL BUILD FAILED", {n: rep[n]["grpo_data_build"] for n in ("tools", "maths")})
    C.log("FINAL DONE")
    return 0


def row_of(x, split) -> dict:
    p, r = x["p"], x["r"]
    meta = {k: p["meta"].get(k) for k in ("source", "src_id", "construction", "tier", "steps", "optional_args",
                                          "in_dpo_pairs") if p["meta"].get(k) is not None}
    meta.update(pass8=x["k"], mean_reward=round(x["reward"], 4), dpo_shape={"category": p["category"], "gold": p["gold"]})
    return {"id": "rl:" + p["id"], "domain": p["domain"], "split": split, "prompt_text": r["prompt_text"],
            "max_new": MAX_NEW[p["domain"]], "verifier": verifier_of(p), "meta": meta}


def review(st, per):
    """30 rows per domain (by hash), user text, verifier gold and three samples with their rewards, as text pages."""
    d = os.path.join(K.HERE, "out_pools", "review")
    os.makedirs(d, exist_ok=True)
    doms = sorted({x["p"]["domain"] for x in per.values()})
    for dom in doms:
        xs = sorted([x for x in per.values() if x["p"]["domain"] == dom], key=lambda x: rank("rev", x["p"]["id"]))[:REVIEW_N]
        lines = []
        for i, x in enumerate(xs):
            p, v = x["p"], dict(verifier_of(x["p"]))
            v.pop("context", None); v.pop("user", None); v.pop("passage", None)
            v["tools"] = [PR_tool_fn(t).get("name") for t in v.get("tools") or []]
            lines.append(f"=== {i} {p['id']} [{p['meta'].get('construction')}] passes {x['k']}/8 broken={x['broken']}")
            for m in p["messages"]:
                if m["role"] == "user":
                    lines.append("USER: " + (m["content"] or "")[:1500])
                elif m["role"] == "system":
                    lines.append("SYSTEM: " + (m["content"] or "")[:160])
            if p.get("tools"):
                lines.append("TOOLS: " + json.dumps([PR_tool_fn(t) for t in p["tools"]], ensure_ascii=False)[:2500])
            lines.append("VERIFIER: " + json.dumps(v, ensure_ascii=False)[:1200])
            for s, sc in list(zip(x["r"]["samples"], x["sc"]))[:3]:
                lines.append(f"--- sample reward {sc.reward:.3f} passed {sc.passed} kind {sc.kind} finished {s['finished']}")
                lines.append(s["text"][:900])
            lines.append("")
        p_ = os.path.join(d, f"{dom}.txt")
        open(p_, "w").write("\n".join(lines))
        st.put(p_, f"pools/review/{dom}.txt")


def selftest() -> int:
    assert safe_eval("(64000 - (64000 * 35 / 100)) * 20 / 100") == 8320.0
    assert safe_eval("48 + (48 / 2)") == 72.0 and safe_eval("__import__('os')") is None
    assert n_ops("(120 + (120 * 3 - 40)) / 2") == 4 and n_ops("-5 + 3") == 1
    assert fmt_num(2.5) == "2,5" and fmt_num(8320.0) == "8320"
    assert row_root("nocall:chat_v1:chat_v1-00047-0304#chat") == "chat_v1-00047-0304"
    assert row_root("function_calling_20k:data/train-00000-of-00001.parquet#5863") is None
    rows = [{"_b": "a", "i": i} for i in range(10)] + [{"_b": "b", "i": i} for i in range(10)]
    got = pick(rows, 10, {"a": 0.3, "b": 0.7})
    assert sum(r["_b"] == "a" for r in got) == 3 and len(got) == 10
    p = {"category": "toolcall", "tools": [{"type": "function", "function": {"name": "alarm", "parameters": {
        "type": "object", "properties": {"time": {"type": "string"}, "label": {"type": "string"}}, "required": ["time"]}}}],
         "gold": {"calls": [{"name": "alarm", "arguments": {"time": "07:00", "label": "spor"}}]}, "meta": {}}
    assert optional_args(p) == ["label"] and domain_of(p)[0] == "toolcall_opt"
    print("pools selftest ok")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--review-only", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    sys.exit({"cand": cand, "letters": letters, "final": final}[a.cmd](a))
