"""Final DPO round 2 pair selection from the uncapped judged build (GPU job, /workspace/bench); no rollouts, no judging.

    DPO_ROUND=r2 python rebalance_r2.py [--src pairs/dpo_r2_pairs_judged.jsonl]

1. The r1b call-balance rule (rebalance.py): while pairs with a tool call as the rejected reply exceed pairs with a
   call as the chosen reply by more than 15%, drop one pair from the larger of the no-call and the asking pools
   (pairs whose chosen reply asks instead of calling); seeded order, so the dropped ones are a random subset.
2. No category other than chat (judged only) above 20% of the selection: the largest offending category loses pairs
   (seeded order, second pairs of a prompt first) until every share is at most 20%.
Writes pairs/dpo_r2_pairs.jsonl (the pack_pairs.py default) and pairs/report_balance.json."""
import argparse
import collections
import hashlib
import json
import os
import sys

import common as C

C.add_paths()
SEED = "dpo_r2_balance"
CAP_SHARE = 0.20
UNCAPPED = ("chat",)


def rk(*p):
    return int(hashlib.sha256("|".join([SEED] + [str(x) for x in p]).encode()).hexdigest()[:12], 16)


def is_call(t):
    return "<tool_call>" in t


def counts(pairs):
    return {"call_as_chosen": sum(is_call(p["chosen_text"]) for p in pairs),
            "call_as_rejected": sum(is_call(p["rejected_text"]) for p in pairs)}


def order(ps):
    """Keep order: first pairs of a prompt before second ones, then seeded."""
    return sorted(ps, key=lambda p: (not p["id"].endswith("#p0"), rk(p["id"])))


def main(a) -> int:
    st = C.store()
    cache = os.path.join(C.HERE, "cache_rb2")
    os.makedirs(cache, exist_ok=True)
    src = os.path.join(cache, "src.jsonl")
    st.get(C.OUT + a.src, src)
    pairs = list(C.read_jsonl(src))
    by = collections.defaultdict(list)
    for p in pairs:
        by[p["category"]].append(p)
    by = {k: order(v) for k, v in by.items()}
    log = {"source": a.src, "source_pairs": len(pairs), "source_by_category": {k: len(v) for k, v in by.items()},
           "source_calls": counts(pairs)}
    # 1. call balance
    ask_call = [p for p in by.get("ask", []) if is_call(p["chosen_text"])]
    ask_q = [p for p in by.get("ask", []) if not is_call(p["chosen_text"])]
    nocall = list(by.get("nocall", []))
    rest = [p for c, v in by.items() if c not in ("ask", "nocall") for p in v]
    trims = collections.Counter()
    while True:
        cur = counts(rest + ask_call + ask_q + nocall)
        if cur["call_as_rejected"] <= 1.15 * cur["call_as_chosen"] or not (ask_q or nocall):
            break
        if len(ask_q) > len(nocall):
            ask_q.pop(); trims["ask_asking"] += 1
        else:
            nocall.pop(); trims["nocall"] += 1
    by["ask"], by["nocall"] = order(ask_call + ask_q), nocall
    log["call_balance"] = {"rule": "call as rejected <= 1.15 x call as chosen (r1b)", "trimmed": dict(trims),
                           "after": counts([p for v in by.values() for p in v])}
    # 2. share cap
    cut = collections.Counter()
    while True:
        tot = sum(len(v) for v in by.values())
        over = [(len(v) - CAP_SHARE * tot, c) for c, v in by.items() if c not in UNCAPPED and len(v) > CAP_SHARE * tot]
        if not over:
            break
        _, c = max(over)
        by[c].pop(); cut[c] += 1
    log["share_cap"] = {"cap": CAP_SHARE, "exempt": list(UNCAPPED), "cut": dict(cut)}
    sel = [p for c in sorted(by) for p in by[c]]
    tot = len(sel)
    log["final"] = {"pairs": tot, "by_category": {c: len(v) for c, v in sorted(by.items())},
                    "share": {c: round(len(v) / tot, 4) for c, v in sorted(by.items())},
                    "splits": dict(collections.Counter(p["split"] for p in sel)), **counts(sel),
                    "verifier": dict(collections.Counter(p["verifier"] for p in sel))}
    out = os.path.join(cache, f"dpo_{C.ROUND}_pairs.jsonl")
    C.write_jsonl(out, sel, gz=False)
    st.put(out, f"pairs/dpo_{C.ROUND}_pairs.jsonl")
    st.put_json(log, "pairs/report_balance.json")
    C.log("BALANCE", json.dumps(log, ensure_ascii=False))
    C.log("BALANCE DONE")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"pairs/dpo_{C.ROUND}_pairs_judged.jsonl")
    sys.exit(main(ap.parse_args()))
