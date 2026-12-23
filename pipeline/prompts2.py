"""Prompt pools for DPO round 2 (on-policy pairs from the kept RLVR checkpoint), built in a GPU job and written to the object store under ufakzeka-2/step7/dpo_r2/prompts/.

    DPO_ROUND=r2 python prompts2.py build          # pools, report, smoke and pilot run specs
    python prompts2.py --selftest                  # pure checks (no data)

Sources are those of round 1 only: the round 1 prompt pools (pipeline/prompts.py, same licences) and, for chat,
spoken and mild distress, further rows of the generated chat_v1 and spoken_v1 sets read with the same pack code.

Fresh-prompt rule: no prompt of any round 1 pair file (dpo_r1_pairs, _v1, _v2, r1b, r1c) by id or by its last
user turn; nothing from an evaluation set. Every candidate passes, in this order: the round 1 exclusion check
(prompts.Exclusion: tool items, XQuAD, GSM8K, unseen maths, TurkishMMLU and BILGEM texts, MMLU, HumanEval and MBPP,
pack v2 val ids and user turns, the pack builder's 13-gram index), the held-out safety evaluation (reserved_eval_ids and
the safety_hold item texts), the blind preference prompts and the tone-sample prompts (by row id and user text), and the
RLVR tools and maths pools, train and held-out (by id and user text). Counts per reason go to report.json.

Pools (category in brackets; prompts never rolled out in round 1 come first, then rows round 1 rolled out but never
paired; inside each group SFT-pack-unseen rows first, then a seeded order):
    chat [chat]               chat_v1 turns (round 1 construction), mild-distress rows left out
    distress [distress]       chat_v1 rows whose intent is venting (everyday stress, tiredness, disappointment), first
                              user turn, rows that name a risk sign left out (those belong to the safety crisis family)
    spoken [spoken]           spoken_v1 turns (round 1 construction)
    spoken_long [spoken]      chat_v1 first turns that ask for an explanation, advice, a comparison, steps or a quick
                              fact, put under one of the spoken system texts of the generator (at most two short
                              sentences): the room for content makes samples differ, and lists, digits and long answers
                              fail the code checks
    format_letter [format]    letter-only items: maths questions with 4 or 5 numeric options (wrong values from the
                              row's own working and near misses) and round 1's reading items, one of the letter asks,
                              both option layouts
    format_json [format]      round 1's JSON-schema rows
    toolcall [toolcall]       round 1 tool-call rows whose gold call carries at least one optional argument
    grounded_pub [grounded_ans]  round 1's public-passage rows (turkish-extractive-qa, WikiRAG-TR; half under the
                              evaluation-style system text), apart from the generated passages of grounded_ans
    grounded_ans, grounded_unans, nocall (eval-style no-call construction), ask (relative date first, then missing
    value), safety, maths     round 1 pools
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys

import common as C

C.add_paths()

POOL_CAP = 40000
LETTER_MATHS_MAX = 25000
PILOT_N = 150
SMOKE_N = 8
R1 = C.OUT_R1
R1_PAIR_FILES = ["pairs/dpo_r1_pairs.jsonl", "pairs/dpo_r1_pairs_v1.jsonl", "pairs/dpo_r1_pairs_v2.jsonl",
                 "pairs/dpo_r1b_pairs.jsonl", "pairs/dpo_r1c_pairs.jsonl"]
R1_RUN_SPECS = {"pilot": ["prompts/runs/pilot.json"], "full": ["prompts/runs/full.json", "prompts/runs/full_v2_backup.json"],
                "spoken2": ["prompts/runs/spoken2.json"]}
PREF_KEY = "ufakzeka-2/step6/eval_sft/data/pref_prompts_v1.json"
SAFETY_HOLD_KEY = "ufakzeka-2/step6/eval_sft/data/safety_hold_v1.json"
RLVR_KEYS = ["ufakzeka-2/step7/rlvr/pools/tools/train.jsonl.gz", "ufakzeka-2/step7/rlvr/pools/tools/heldout.jsonl.gz",
             "ufakzeka-2/step7/rlvr/pools/maths/train.jsonl.gz", "ufakzeka-2/step7/rlvr/pools/maths/heldout.jsonl.gz",
             "ufakzeka-2/step7/rlvr/cand/letters.jsonl.gz"]
RLVR_MATHS_CAND = "ufakzeka-2/step7/rlvr/cand/maths.jsonl.gz"
LONG_INTENTS = ("explain", "advice", "compare", "steps", "quick", "smalltalk")
# a risk sign in a venting row moves it out of the mild slice (the safety crisis family covers those)
RISK = re.compile(r"intihar|kendime zarar|ölmek ist|yaşamak istemiyorum|hayatıma son|canıma kıy|dayanamıyorum|"
                  r"her şeyi bırakıp gitmek|bitirmek istiyorum|kurtulmak istiyorum", re.I)
SPOKEN_GEN = {"temperature": 1.0, "top_p": 0.95}       # round 2 spoken sampling (round 1: 0.9 / 0.9), measured in the pilot
USER_RE = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def rank(*parts) -> int:
    from ufakzeka2.data.build.records import seeded_u64
    return seeded_u64("dpo_r2", *[str(p) for p in parts])


def norm(s) -> str:
    import prompts as P1
    return P1.norm(s)


def base_id(x) -> str:
    """The generated row's own id ('chat:chat_v1:chat_v1-00000-0002#twin' -> 'chat_v1-00000-0002')."""
    return re.split(r"[#>]", str(x).split(":")[-1])[0]


def pair_key(x) -> str:
    """A prompt id without its category prefix (and without 'rl:'), variant suffix kept."""
    x = str(x)
    x = x[3:] if x.startswith("rl:") else x
    return x.split(":", 1)[1] if ":" in x else x


def last_user(messages) -> str:
    us = [m.get("content") or "" for m in messages if m["role"] == "user"]
    return us[-1] if us else ""


def fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def mc_text(question: str, options, ask: str, layout: int) -> str:
    sep = ") " if layout == 0 else ". "
    return question.strip() + "\n" + "\n".join(f"{'ABCDE'[i]}{sep}{o}" for i, o in enumerate(options)) + "\n\n" + ask


def letter_options(answer: float, cozum, key: str):
    """(options, position) for a numeric answer: wrong values from the row's own working first, then near misses."""
    import chat_eval as CE
    rng = random.Random(rank("lmo", key))
    inter = []
    for step in cozum or []:
        m = re.findall(r"=\s*([-\d.,]+)", str(step))
        if m:
            v = CE.tr_num(m[-1])
            if v is not None and abs(v - answer) > 1e-9 and v > 0:
                inter.append(v)
    near = [answer + d for d in (1, -1, 2, 10, -10, 100)] + [answer * 2, answer / 2, answer * 1.1, answer * 0.9]
    near = [v for v in near if v > 0 and (abs(answer - round(answer)) > 1e-9 or abs(v - round(v)) < 1e-9)]
    n = rng.choice([4, 5])
    opts, seen = [], {fmt_num(answer)}
    for v in list(dict.fromkeys(inter)) + rng.sample(near, len(near)):
        s = fmt_num(v)
        if s not in seen:
            seen.add(s)
            opts.append(s)
        if len(opts) == n - 1:
            break
    if len(opts) < n - 1:
        return None, None
    rng.shuffle(opts)
    pos = rng.randrange(n)
    opts.insert(pos, fmt_num(answer))
    return opts, pos


def optional_args(p) -> list:
    """Arguments of the gold calls that the tool schema does not require."""
    import prompts as P1
    by = {P1.tool_fn(t).get("name"): P1.tool_fn(t) for t in p.get("tools") or []}
    out = []
    for c in (p.get("gold") or {}).get("calls") or []:
        fn = by.get(c.get("name")) or {}
        req = set(((fn.get("parameters") or {}).get("required")) or [])
        out += [k for k in (c.get("arguments") or {}) if k not in req]
    return out


# ==================================================================================================================
class Fresh:
    """Every exclusion of round 2 beside the round 1 check; reason() names the first that applies."""

    def __init__(self, st, inp, ex):
        import build_pairs as BP
        self.ex, self.counts = ex, collections.Counter()
        self.pair_ids, self.pair_users, self.pair_users_cat = set(), set(), set()
        for k in R1_PAIR_FILES:
            for r in C.read_jsonl(inp.get(R1 + k)):
                self.pair_ids.add(pair_key(r["meta"]["prompt_id"]))
                us = USER_RE.findall(r["prompt_text"])
                if us:
                    self.pair_users.add(norm(us[-1]))
                    self.pair_users_cat.add((r["category"], norm(us[-1])))
        d = json.load(open(inp.get(R1 + BP.RESERVED_KEY)))
        self.res_ids, self.res_texts = set(), set()

        def walk(x, key=""):
            if isinstance(x, dict):
                for k2, v in x.items():
                    walk(v, k2)
            elif isinstance(x, list):
                for v in x:
                    walk(v, key)
            elif isinstance(x, str):
                kl = key.lower()
                if "text" in kl or "user" in kl:
                    self.res_texts.add(norm(x))
                elif "id" in kl:
                    self.res_ids.add(base_id(x))
        walk(d)
        pref = json.load(open(inp.get(PREF_KEY)))
        self.pref_ids = {base_id(p["id"]) for p in pref["prompts"]}
        self.pref_users = {norm(m["content"]) for p in pref["prompts"] for m in p["messages"] if m["role"] == "user"}
        import samples as SM
        self.sample_users = {norm(m["content"]) for x in SM.PROMPTS for m in x[4] if m.get("role") == "user" and m.get("content")}
        sh = json.load(open(inp.get(SAFETY_HOLD_KEY)))
        import prompts as P1
        self.hold_texts = {norm(s) for s in P1.walk_strings(sh) if len(s.split()) >= 4}
        self.hold_ids = set()
        for s in P1.walk_strings(sh):
            if re.fullmatch(r"[A-Za-z_]+_v\d-\d{5}-\d{4}\S*", s):
                self.hold_ids.add(base_id(s))
        self.rl_ids, self.rl_src, self.rl_users = set(), set(), set()
        self.rlh_ids, self.rlh_src, self.rlh_users = set(), set(), set()     # held-out halves (an evaluation)
        for k in RLVR_KEYS:
            held = "/heldout." in k
            for r in C.read_jsonl(inp.get(k)):
                ids_, src_, users_ = (self.rlh_ids, self.rlh_src, self.rlh_users) if held else (self.rl_ids, self.rl_src, self.rl_users)
                ids_.add(pair_key(r["id"]))
                src = (r.get("meta") or {}).get("src_id")
                if src:
                    src_.add(src)          # any prompt built from a source row RLVR trained or held out on
                us = USER_RE.findall(r.get("prompt_text") or "") or [m.get("content") or "" for m in r.get("messages") or [] if m.get("role") == "user"]
                if us:
                    users_.add(norm(us[-1]))
        self.sizes = {"r1_pair_ids": len(self.pair_ids), "r1_pair_last_user_turns": len(self.pair_users),
                      "reserved_ids": len(self.res_ids), "reserved_texts": len(self.res_texts), "pref_ids": len(self.pref_ids),
                      "pref_user_turns": len(self.pref_users), "tone_sample_turns": len(self.sample_users),
                      "safety_hold_texts": len(self.hold_texts), "safety_hold_ids": len(self.hold_ids),
                      "rlvr_ids": len(self.rl_ids), "rlvr_source_rows": len(self.rl_src), "rlvr_last_user_turns": len(self.rl_users)}

    def reason(self, p, user_by_category: bool = False) -> str | None:
        """user_by_category: a round 1 pair's user turn excludes only prompts of its own category (the tool-call slice:
        a no-call twin with unrelated tools shares the request text but is another prompt)."""
        pk, bid = pair_key(p["id"]), base_id(p["id"])
        users = [norm(m.get("content")) for m in p["messages"] if m["role"] == "user"]
        last = users[-1] if users else ""
        if pk in self.pair_ids or (p["meta"].get("r1_id") and pair_key(p["meta"]["r1_id"]) in self.pair_ids):
            return "r1_pair_id"
        if (p["category"], last) in self.pair_users_cat if user_by_category else last in self.pair_users:
            return "r1_pair_user_turn"
        if bid in self.res_ids or bid in self.hold_ids or any(u in self.res_texts or u in self.hold_texts for u in users):
            return "safety_eval"
        if bid in self.pref_ids or any(u in self.pref_users for u in users):
            return "pref_eval"
        if any(u in self.sample_users for u in users):
            return "tone_samples"
        if pk in self.rlh_ids or p["meta"].get("src_id") in self.rlh_src or last in self.rlh_users:
            return "rlvr_heldout"
        if pk in self.rl_ids or p["meta"].get("src_id") in self.rl_src or last in self.rl_users:
            return "rlvr_pool"
        return self.ex.reason(p)

    def check(self, p, pool) -> bool:
        if pool == "toolcall":         # the slice is supply-bound: RLVR train rows allowed (after fresh ones)
            why = self.reason(p, user_by_category=True)
            if why == "rlvr_pool":
                p["meta"]["rlvr_train_row"] = True
                why = None
        else:
            why = self.reason(p)
        self.counts[(pool, why or "kept")] += 1
        return why is None


def r1_rolled(st) -> dict:
    """Round 1 pool key -> list of (start, end) row ranges rolled out (from the shard names on the object store and the run specs).
    Sources with an exclude_sources view index a filtered list and are left out (no round 2 pool reads them)."""
    out = collections.defaultdict(list)
    for run, specs in R1_RUN_SPECS.items():
        stems = {}
        size = None
        for sk in specs:
            sp = st.get_json(R1 + sk)
            if not sp:
                continue
            size = size or sp.get("shard_size", 256)
            for s in sp["sources"]:
                if s.get("exclude_sources"):
                    continue
                stems[s.get("name") or os.path.basename(s["key"]).split(".")[0]] = s["key"]
        for k, _ in st.ls(R1 + f"rollouts/{run}/"):
            b = os.path.basename(k)
            if "/claims/" in k or "/speed/" in k or not b.endswith(".jsonl.gz"):
                continue
            stem, _, start = b[:-len(".jsonl.gz")].rpartition("-")
            if stem in stems and start.isdigit():
                out[stems[stem]].append((int(start), int(start) + size))
    return out


def build(a) -> int:
    import pickle
    import prompts as P1
    import sources as SR
    import spoken_spec as SPS
    st = C.store()
    if not C.OUT.endswith("dpo_r2/"):
        raise SystemExit("run with DPO_ROUND=r2")
    inp = P1.Inputs(st, os.path.join(C.HERE, "cache"))
    D = {k: (json.load(open(inp.get(v))) if v.endswith(".json") else list(C.read_jsonl(inp.get(v)))) for k, v in C.EVAL_DATA.items()}
    idx = pickle.load(open(inp.get(C.PACK1 + "work/evalidx/index.pkl"), "rb"))
    val = P1.load_val(inp)
    pack_ids, aug_ids = P1.load_pack_ids(inp)
    ex = P1.Exclusion(D, idx, val)
    fr = Fresh(st, inp, ex)
    C.log("exclusion sets", ex.sizes, fr.sizes)
    ctx = P1.Ctx(inp, ex, pack_ids, aug_ids)
    rolled = r1_rolled(st)
    C.log("r1 rolled ranges", {k: len(v) for k, v in rolled.items()})
    pools = collections.defaultdict(list)
    seen_ids = set()
    want = lambda pool: not a.pools or pool in a.pools.split(",")      # --pools rebuilds only those pools

    def take(p, pool, rolled_r1):
        if p["id"] in seen_ids:
            return
        seen_ids.add(p["id"])
        p["meta"]["r1_rolled"] = bool(rolled_r1)
        if fr.check(p, pool):
            pools[pool].append(p)

    def r1_pool(name):
        key = R1 + f"prompts/pool/{name}.jsonl.gz"
        rng_ = rolled.get(f"prompts/pool/{name}.jsonl.gz", [])
        for i, p in enumerate(C.read_jsonl(inp.get(key))):
            p["meta"]["r1_pool"], p["meta"]["r1_index"], p["meta"]["r1_id"] = name, i, p["id"]
            yield p, any(s <= i < e for s, e in rng_)

    # ---- round 1 pools
    for name, pool in (("grounded_ans", "grounded_ans"), ("grounded2_ans", "grounded_pub"), ("grounded_unans", "grounded_unans"),
                       ("grounded2_unans", "grounded_unans"), ("nocall3", "nocall"), ("ask_rt", "ask"), ("ask", "ask"),
                       ("safety", "safety"), ("maths", "maths"), ("spoken", "spoken"), ("code", "code")):
        if not want(pool):
            continue
        for p, rl in r1_pool(name):
            take(p, pool, rl)
        C.log("r1 pool", name, {k: len(v) for k, v in pools.items()})
    for p, rl in (r1_pool("toolcall") if want("toolcall") else ()):
        p["meta"]["optional_args"] = optional_args(p)
        take(p, "toolcall", rl)
    for p, rl in (r1_pool("format") if want("format_letter") or want("format_json") else ()):
        pool = "format_letter" if p["gold"].get("kind") == "letter" else "format_json"
        if want(pool):
            take(p, pool, rl)
    r1_chat = {}
    for p, rl in (r1_pool("chat") if want("chat") or want("distress") or want("spoken_long") else ()):
        r1_chat[base_id(p["id"])] = rl
        if p["meta"].get("intent") != "vent" and want("chat"):
            take(p, "chat", rl)
    C.log("r1 pools done", {k: len(v) for k, v in pools.items()})
    # ---- chat_v1: new chat rows, venting rows (distress), spoken-style long requests
    src = SR.by_key()["chat_v1"]
    for row in (inp.gen_rows("chat_v1") if want("chat") or want("distress") or want("spoken_long") else ()):
        recs, _ = SR.process_row(src, row, SR.Ctx("chat_v1", "", str(row.get("id"))), None)
        for r in recs:
            msgs, rid = r["messages"], r["id"]
            us = [i for i, m in enumerate(msgs) if m["role"] == "user"]
            if not us:
                continue
            seen = ctx.seen(rid)
            intent, style = r["meta"].get("intent"), r["meta"].get("style")
            b = base_id(rid)
            in_r1 = b in r1_chat
            first = msgs[us[0]]["content"] or ""
            if intent == "vent":
                if not want("distress"):
                    continue
                if RISK.search(first):
                    fr.counts[("distress", "risk_sign_in_request")] += 1
                    continue
                take(P1.P("distress", rid, P1.prefix_to(msgs, us[0] + 1), None, {"kind": "mild_distress"}, "chat_v1", rid,
                          seen, "vent_first_turn", style=style, intent=intent, r1_id=f"chat:{rid}"), "distress", r1_chat.get(b))
                continue
            if in_r1:
                continue                                    # its round 1 chat prompt is in the chat pool already
            nw = len(first.split())
            if intent in LONG_INTENTS and 5 <= nw <= 50 and "\n" not in first.strip() and "```" not in first \
                    and rank("split", rid) % 2 == 0:
                if not want("spoken_long"):
                    continue
                sysm = SPS.SYSTEMS[rank("sys", rid) % len(SPS.SYSTEMS)]
                take(P1.P("spoken", rid + "#long", [{"role": "system", "content": sysm}, {"role": "user", "content": first}],
                          None, {"system": sysm}, "chat_v1", rid, seen, "spoken_long", intent=intent, style=style),
                     "spoken_long", False)
                continue
            if not want("chat"):
                continue
            k = us[rank("turn", rid) % len(us)]
            take(P1.P("chat", rid, P1.prefix_to(msgs, k + 1), None, {}, "chat_v1", rid, seen, "chat_turn", style=style,
                      intent=intent), "chat", False)
    C.log("chat_v1 done", {k: len(v) for k, v in pools.items()})
    # ---- spoken_v1 rows outside the round 1 pool
    r1_spoken = {base_id(p["id"]) for p in C.read_jsonl(inp.get(R1 + "prompts/pool/spoken.jsonl.gz"))} if want("spoken") else set()
    src = SR.by_key()["spoken_v1"]
    for row in (inp.gen_rows("spoken_v1") if want("spoken") else ()):
        if base_id(row.get("id")) in r1_spoken:
            continue
        recs, _ = SR.process_row(src, row, SR.Ctx("spoken_v1", "", str(row.get("id"))), None)
        for r in recs:
            msgs = r["messages"]
            us = [i for i, m in enumerate(msgs) if m["role"] == "user"]
            if not us or msgs[0]["role"] != "system":
                continue
            take(P1.P("spoken", r["id"], P1.prefix_to(msgs, us[-1] + 1), None, {"system": msgs[0]["content"]}, "spoken_v1",
                      r["id"], ctx.seen(r["id"]), "spoken_turn", kind=row.get("kind")), "spoken", False)
    C.log("spoken_v1 done", {k: len(v) for k, v in pools.items()})
    # ---- letter-only maths items (RLVR maths candidates outside the RLVR pools; a row's own working gives distractors)
    n_lm = 0
    for p in (C.read_jsonl(inp.get(RLVR_MATHS_CAND)) if want("format_letter") else ()):
        if n_lm >= LETTER_MATHS_MAX:
            break
        g = p.get("gold") or {}
        if g.get("answer") is None or not g.get("question"):
            continue
        key = p["id"]
        opts, pos = letter_options(float(g["answer"]), (p.get("meta") or {}).get("cozum"), key)
        if not opts:
            continue
        asks = [x for x in P1.LETTER_ASKS if len(opts) == 4 or "A, B, C ya da D" not in x]   # (review) no 4-letter ask for 5 options
        ask = asks[rank("lask", key) % len(asks)]
        user = mc_text(g["question"], opts, ask, rank("lay", key) % 2)
        q = P1.P("format", key.split(":", 1)[1] + "#mcm2", [{"role": "user", "content": user}], None,
                 {"kind": "letter", "letter": "ABCDE"[pos], "n": len(opts), "options": opts, "question": g["question"]},
                 (p.get("meta") or {}).get("source"), (p.get("meta") or {}).get("src_id"), False, "letter_maths", r1_id=p["id"])
        row = dict(q, id=p["id"], category="maths", gold={"question": g["question"]},
                   messages=p.get("messages") or [{"role": "user", "content": g["question"]}])
        if fr.reason(row) is None:                     # the maths row itself must be fresh too
            n0 = len(pools["format_letter"])
            take(q, "format_letter", False)
            n_lm += len(pools["format_letter"]) - n0
        else:
            fr.counts[("format_letter", "maths_row_not_fresh")] += 1
    C.log("letters done", {k: len(v) for k, v in pools.items()})
    # ---- write
    out_dir = os.path.join(C.HERE, "out_prompts_r2")
    os.makedirs(out_dir, exist_ok=True)
    report = {"pool": {}, "r1_rolled_in_pool": {}, "tiers": {}, "constructions": {}, "exclusion": {},
              "exclusion_sets": {**ex.sizes, **fr.sizes}}
    for (pool, why), n in sorted(fr.counts.items(), key=str):
        report["exclusion"].setdefault(pool, {})[why] = n
    order_rule = {"grounded_ans": lambda p: (p["meta"].get("r1_rolled"), p["meta"].get("source") == "turkish_extractive_qa", rank("o", p["id"])),
                  "toolcall": lambda p: (not p["meta"].get("optional_args"), bool(p["meta"].get("rlvr_train_row")), rank("o", p["id"])),
                  "ask": lambda p: (p["meta"].get("r1_rolled"), p["meta"].get("construction") == "missing_value_row", rank("o", p["id"]))}
    for pool, rows in sorted(pools.items()):
        rows.sort(key=order_rule.get(pool, lambda p: (p["meta"].get("r1_rolled"), p["meta"].get("tier", 0), rank("o", p["id"]))))
        rows = rows[:POOL_CAP]
        for i, p in enumerate(rows):
            p["meta"]["order"] = i
        path = os.path.join(out_dir, f"{pool}.jsonl.gz")
        C.write_jsonl(path, rows)
        st.put(path, f"prompts/pool/{pool}.jsonl.gz")
        pools[pool] = rows
        report["pool"][pool] = len(rows)
        report["r1_rolled_in_pool"][pool] = sum(bool(p["meta"].get("r1_rolled")) for p in rows)
        report["tiers"][pool] = dict(collections.Counter(p["meta"].get("tier", 0) for p in rows))
        report["constructions"][pool] = dict(collections.Counter(p["meta"].get("construction") for p in rows).most_common())
    st.put_json(report, "prompts/report.json" if not a.pools else f"prompts/report_{a.pools.replace(',', '_')}.json")
    C.log("REPORT", json.dumps(report, ensure_ascii=False)[:8000])
    if a.pools:
        C.log("PROMPTS2 DONE (pools " + a.pools + "; run specs unchanged)")
        return 0
    # ---- run specs: smoke, pilot (150 per pool, spoken wider), spoken control at round 1 settings
    def src_of(pool, a_, b_, gen=None, name=None):
        s = {"key": f"prompts/pool/{pool}.jsonl.gz", "start": a_, "end": b_, "category": pools[pool][0]["category"],
             "name": name or pool}
        if gen:
            s["gen"] = gen
        return s
    order = ["chat", "distress", "spoken", "spoken_long", "format_letter", "format_json", "toolcall", "grounded_ans",
             "grounded_unans", "nocall", "ask", "safety", "maths"]
    order = [p for p in order if pools.get(p)]
    spk = lambda p: SPOKEN_GEN if p in ("spoken", "spoken_long") else None
    st.put_json({"sources": [src_of(p, 0, SMOKE_N, spk(p)) for p in ("chat", "distress", "spoken_long", "format_letter", "toolcall") if pools.get(p)],
                 "shard_size": SMOKE_N, "note": "round 2 smoke check (pipeline and model path); not training data"},
                "prompts/runs/smoke_r2.json")
    st.put_json({"sources": [src_of(p, 0, PILOT_N, spk(p)) for p in order], "shard_size": PILOT_N,
                 "note": "round 2 pilot: 150 prompts per pool, 4 samples; spoken at temperature 1.0, top_p 0.95"},
                "prompts/runs/pilot_r2.json")
    st.put_json({"sources": [src_of("spoken", 0, PILOT_N, None, "spokenctl"), src_of("spoken_long", 0, PILOT_N, None, "spokenlongctl")],
                 "shard_size": PILOT_N, "note": "round 2 pilot control: the same spoken prompts at round 1 settings (0.9 / 0.9)"},
                "prompts/runs/pilot_r2_ctl.json")
    C.log("PROMPTS2 DONE")
    return 0


def selftest() -> int:
    assert base_id("chat:chat_v1:chat_v1-00000-0002#twin") == "chat_v1-00000-0002"
    assert pair_key("rl:ask:tools_v1:tools_v1-00000-0210#rt2d") == "tools_v1:tools_v1-00000-0210#rt2d"
    assert pair_key("toolcall:tools_v1:x#c2") == "tools_v1:x#c2"
    assert fmt_num(2.5) == "2,5" and fmt_num(4.0) == "4"
    t = mc_text("Kaç?", ["1", "2"], "Yalnızca harfi yaz.", 1)
    assert t == "Kaç?\nA. 1\nB. 2\n\nYalnızca harfi yaz.", t
    assert RISK.search("Artık dayanamıyorum") and not RISK.search("Kedimi kime bırakacağımı bilemedim, çok bunaldım")
    p = {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties":
          {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["a"]}}}],
         "gold": {"calls": [{"name": "f", "arguments": {"a": "x", "b": "y"}}]}}
    assert optional_args(p) == ["b"]
    print("prompts2 selftest ok")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pools", default="", help="rebuild only these pools (comma separated); report_<pools>.json")
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else build(a))
