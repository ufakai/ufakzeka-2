"""Rebalanced DPO round 1 packs from the existing pairs (CPU machine session, /workspace/bench); no rollouts, no judging.

    python rebalance.py

r1b: toolcall all; ask = every pair whose chosen reply is a tool call plus 1,000 asking pairs (missing-value rows
first, then the relative-date twins); nocall = 2,000 (at most 1,000 `needs_tool`, at least 1,000 `answerable`,
with-tools picks before no-tools picks); then nocall and asking pairs trimmed until pairs with a call as rejected
exceed pairs with a call as chosen by at most 15%; maths only where the chosen reply's `Cevap:` equals the value
after its last `=` and the rejected answer differs from the chosen one (= gold, the chosen reply is verified), cap
3,000; every other category unchanged. r1c: r1b without maths. Splits kept; seeded subsampling.
Outputs: pairs/dpo_r1b_pairs.jsonl, pairs/dpo_r1c_pairs.jsonl, dpo_pack_r1b/, dpo_pack_r1c/ (packer build + check)."""
import collections
import hashlib
import json
import os
import re
import subprocess
import sys

import common as C

C.add_paths()
SEED = "dpo_r1b"
TOKENIZER_KEY = "ufakzeka-2/step2/tokenizer/b/tokenizer.json"


def rk(*p):
    return int(hashlib.sha256("|".join([SEED] + [str(x) for x in p]).encode()).hexdigest()[:12], 16)


def is_call(t):
    return "<tool_call>" in t


def maths_ok(p):
    import chat_eval as CE
    ch, rj = p["chosen_text"], p["rejected_text"]
    v, how = CE.extract_final(ch, "tr")
    if v is None or how != "cue_line":
        return False
    work = ch[:ch.rfind("Cevap")] if "Cevap" in ch else ch
    eqs = re.findall(r"=\s*([-−]?\d[\d.,]*)", work)
    if not eqs or not CE.same(CE.tr_num(eqs[-1]), v):
        return False
    rv, _ = CE.extract_final(rj, "tr")
    return rv is None or not CE.same(rv, v)


def counts(pairs):
    return {"call_as_chosen": sum(is_call(p["chosen_text"]) for p in pairs),
            "call_as_rejected": sum(is_call(p["rejected_text"]) for p in pairs)}


def main() -> int:
    import build_pairs as BP
    st = C.store()
    cache = os.path.join(C.HERE, "cache_rb")
    os.makedirs(cache, exist_ok=True)
    src = os.path.join(cache, "pairs.jsonl")
    st.get(C.OUT + "pairs/dpo_r1_pairs.jsonl", src)
    pairs = list(C.read_jsonl(src))
    by = collections.defaultdict(list)
    for p in pairs:
        by[p["category"]].append(p)
    log = {"source_pairs": len(pairs), "source_by_category": {k: len(v) for k, v in by.items()},
           "source_calls": counts(pairs)}
    # ask
    ask_call = [p for p in by["ask"] if is_call(p["chosen_text"])]
    ask_q = [p for p in by["ask"] if not is_call(p["chosen_text"])]
    mv = sorted([p for p in ask_q if p["meta"]["construction"] == "missing_value_row"], key=lambda p: rk("a", p["id"]))
    rd = sorted([p for p in ask_q if p["meta"]["construction"] != "missing_value_row"], key=lambda p: rk("a", p["id"]))
    ask_q_keep = (mv + rd)[:1000]
    # nocall kinds from the no-call judge
    kinds = {k: v["kind"] for k, v in BP.load_nc_judge(st, cache).items()}
    nc = by["nocall"]
    ans_w = sorted([p for p in nc if kinds.get(p["meta"]["prompt_id"]) == "answerable" and p["meta"].get("chosen_from") != "same_model_no_tools"],
                   key=lambda p: rk("n", p["id"]))
    ans_nt = sorted([p for p in nc if p["meta"].get("chosen_from") == "same_model_no_tools"], key=lambda p: rk("n", p["id"]))
    need = sorted([p for p in nc if kinds.get(p["meta"]["prompt_id"]) == "needs_tool" and p["meta"].get("chosen_from") != "same_model_no_tools"],
                  key=lambda p: rk("n", p["id"]))
    answerable = (ans_w + ans_nt)[:1000]
    needs = need[:1000]
    log["nocall_source"] = {"answerable_with_tools_pick": len(ans_w), "answerable_no_tools": len(ans_nt), "needs_tool": len(need),
                            "unknown_kind": len(nc) - len(ans_w) - len(ans_nt) - len(need)}
    # maths
    m_ok = sorted([p for p in by["maths"] if maths_ok(p)], key=lambda p: rk("m", p["id"]))
    log["maths_passing_rule"] = len(m_ok)
    maths = m_ok[:3000]
    fixed = [p for c in ("chat", "code", "grounded_ans", "grounded_unans", "safety", "spoken", "format") for p in by[c]]

    def assemble(ans, nd, aq, with_maths=True):
        return by["toolcall"] + ask_call + aq + ans + nd + fixed + (maths if with_maths else [])
    # trim nocall and asking pairs until rejected calls exceed chosen calls by at most 15%
    trims = 0
    while True:
        cur = counts(assemble(answerable, needs, ask_q_keep))
        if cur["call_as_rejected"] <= 1.15 * cur["call_as_chosen"]:
            break
        pools = [("nocall", len(answerable) + len(needs)), ("ask", len(ask_q_keep))]
        which = max(pools, key=lambda x: x[1])[0]
        if which == "ask" and ask_q_keep:
            ask_q_keep = ask_q_keep[:-1]
        elif len(answerable) >= len(needs) and answerable:
            answerable = answerable[:-1]
        elif needs:
            needs = needs[:-1]
        else:
            break
        trims += 1
    log["trimmed"] = trims
    out = {}
    for name, with_m in (("r1b", True), ("r1c", False)):
        sel = assemble(answerable, needs, ask_q_keep, with_m)
        path = os.path.join(cache, f"dpo_{name}_pairs.jsonl")
        C.write_jsonl(path, sel, gz=False)
        st.put(path, f"pairs/dpo_{name}_pairs.jsonl")
        info = {"pairs": len(sel), "by_category": dict(collections.Counter(p["category"] for p in sel)),
                "splits": dict(collections.Counter(p["split"] for p in sel)), **counts(sel),
                "nocall_kinds": {"answerable": len(answerable), "needs_tool": len(needs),
                                 "answerable_no_tools": sum(p["meta"].get("chosen_from") == "same_model_no_tools" for p in answerable)},
                "ask": {"chosen_call": len(ask_call), "asking": len(ask_q_keep),
                        "asking_missing_value": sum(p["meta"]["construction"] == "missing_value_row" for p in ask_q_keep)}}
        pk = os.path.join(cache, f"dpo_pack_{name}")
        tok = os.path.join(cache, "tokenizer.json")
        if not os.path.exists(tok):
            st.get(TOKENIZER_KEY, tok)
        if os.path.isdir(pk):
            import shutil
            shutil.rmtree(pk)
        env = dict(os.environ, PYTHONPATH=C.HERE)
        r = subprocess.run([sys.executable, "-m", "ufakzeka2.train.dpo_data", "build", "--pairs", path, "--tokenizer", tok,
                            "--out", pk, "--tokenizer-key", TOKENIZER_KEY], env=env, capture_output=True, text=True)
        C.log(name, "PACK BUILD rc", r.returncode, r.stdout[-1500:], r.stderr[-1500:])
        if r.returncode:
            return r.returncode
        r = subprocess.run([sys.executable, "-m", "ufakzeka2.train.dpo_data", "check", "--pack", pk], env=env,
                           capture_output=True, text=True)
        C.log(name, "PACK CHECK rc", r.returncode, r.stdout[-800:])
        if r.returncode:
            return r.returncode
        files = sorted(f for f in os.listdir(pk) if f != "manifest.json") + ["manifest.json"]
        for f in files:
            st.put(os.path.join(pk, f), f"dpo_pack_{name}/{f}")
        man = json.load(open(os.path.join(pk, "manifest.json")))
        info["manifest_pairs"] = man["pairs"]
        info["manifest_dropped"] = man.get("dropped")
        out[name] = info
    log["packs"] = out
    st.put_json(log, "pairs/report_r1b_r1c.json")
    C.log("REBALANCE", json.dumps(log, ensure_ascii=False))
    C.log("REBALANCE DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
