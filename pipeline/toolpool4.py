"""Prompt pool of the dpo_self_v4 balancing groups, on a CPU server:

    cd $WORK && PYTHONPATH=. venv/bin/python dpo_self/tool4/toolpool4.py [--stats|--peek]

Source and guard as v3 (tool/toolpool.py: sft_pack_v2 TRAIN split, family tools; build_pack.EvalGuard, everyday_v1,
short-default and pref prompts, identity, the gate tool sets by id / row / exact and 8-gram text, the val split by id
and user turn); every target of the v3 pools (tool_pool*.jsonl.gz) is left out, and prompts equal to an r2f anchor
prompt. The gold reply is a label only: call / text, the gold call (name and arguments) the pair rule checks against.
At most one target per conversation. Groups (a target may sit in more than one):
  g1 call over skipped call: gold call at the first user turn (single-turn and first-turn tool requests);
  g2 valid nested-argument JSON: gold call whose arguments hold an object or a list (any turn type);
  g3 text over a no-fit call: gold text at the first user turn, from the no-call sources (NOFIT_SRC) where the offered
     tools do not fit the request (readers confirm the fit per pair).
Output dpo_self/tool4/pool/pool4.jsonl.gz (all targets) and per rollout model pool4_<tag>.jsonl.gz (r2f: all; trial3_s66:
g1 + g3; trial3_s30: g2 + g3; d2: g2), report.json."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os
import sys

HERE = "."
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "dpo_self"))
sys.path.insert(0, os.path.join(HERE, "dpo_self", "len"))
sys.path.insert(0, os.path.join(HERE, "dpo_self", "tool"))
import build_pack as BP  # noqa: E402
import toolpool as TP  # noqa: E402
from selfpool import EverydayGuard  # noqa: E402
from lenpool import GateGuard, IDENTITY, norm  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

D = os.path.join(HERE, "dpo_self", "tool4")
OUT = os.path.join(D, "pool")
QUOTA = {"g1": 4000, "g2": 2500, "g3": 2500}
TR_SHARE = {"g1": 0.6, "g2": 0.6, "g3": 0.6}
# no-call sources; ituperceptron, oellm_eu_tooluse and aug_json_cover left out (their first-turn text golds mostly ask
# for a missing argument of a fitting tool, not a no-fit case)
NOFIT_SRC = {"aug_nocall_tr", "aug_nocall_chat", "when2call", "tools_v1", "marul_sft_tr", "turkish_chat_max_25k"}
MODELS = {"r2f": ("g1", "g2", "g3"), "trial3_s66": ("g1", "g3"), "trial3_s30": ("g2", "g3"), "d2": ("g2",)}
# wave 2 (TOOL4_WAVE=2, after the wave-1 yield: Turkish g1 gave 50 candidates of 2,400 turns): fresh Turkish turns
# not in wave 1 -> pool/w2_pool4*.jsonl.gz, report_w2.json; models r2f, trial3_s66 (g1 + g3), trial3_s30 (g3)
WAVE = int(os.environ.get("TOOL4_WAVE", "1"))
if WAVE == 2:
    QUOTA, TR_SHARE = {"g1": 5000, "g3": 1500}, {"g1": 1.0, "g3": 1.0}
    MODELS = {"r2f": ("g1", "g3"), "trial3_s66": ("g1", "g3"), "trial3_s30": ("g3",)}


def nested(calls):
    return any(isinstance(v, (dict, list)) for _, a in calls if isinstance(a, dict) for v in a.values())


def h64(*p):
    return int.from_bytes(hashlib.sha256("|".join(map(str, p)).encode()).digest()[:8], "big")


def main(mode=""):
    os.makedirs(OUT, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(TP.SFT, "tokenizer.json"))
    guard, eguard, gguard, tguard = BP.EvalGuard(), EverydayGuard(), GateGuard(), TP.ToolEvalGuard(tok)
    anchors = TP.anchor_prompts()
    v3 = set()
    for fn in ("tool_pool.jsonl.gz", "tool_pool_w2.jsonl.gz"):
        with gzip.open(os.path.join(HERE, "dpo_self", "tool", "pool", fn), "rt", encoding="utf-8") as f:
            for ln in f:
                v3.add(json.loads(ln)["id"])
    if WAVE == 2:
        with gzip.open(os.path.join(OUT, "pool4.jsonl.gz"), "rt", encoding="utf-8") as f:
            for ln in f:
                v3.add(json.loads(ln)["id"])
    pack = BP.SftPack(TP.SFT)
    drops, cands, peek = collections.Counter(), collections.defaultdict(list), collections.defaultdict(list)
    seen = set()
    for i, (_, _, n, m) in enumerate(pack.rows):
        if m.get("family") != "tools":
            continue
        ids, mask = pack.example(i)
        turns = BP.split_text(tok, ids)
        users = [c for r, c in turns if r == "user"]
        why = (guard.hit({"messages": [{"role": "user", "content": u} for u in users]}) or eguard.hit(users)
               or gguard.hit(users) or tguard.hit(m, users))
        if not why and any(norm(u) in IDENTITY or norm(u).startswith("benim adım") for u in users):
            why = "identity"
        if why:
            drops[f"row:{why}"] += 1
            continue
        lang = "tr" if TP.is_tr(users) else "en"
        tl = []
        for k, (a, b) in enumerate(TP.spans_from_mask(mask.tolist())):
            if a > TP.MAX_PROMPT:
                continue
            ptxt = tok.decode(ids[:a].tolist(), skip_special_tokens=False)
            if not ptxt.endswith("<|im_start|>assistant\n"):
                continue
            gold = tok.decode(ids[a:b].tolist(), skip_special_tokens=False)
            kind = "call" if "<tool_call>" in gold else "text"
            hist = [(r, c) for r, c in BP.split_text(tok, ids[:a]) if r != "assistant" or c.strip()]
            prev = hist[-1] if hist else (None, "")
            nprev_asst = sum(1 for r, _ in hist if r == "assistant")
            if prev[0] == "tool":
                ttype = "after_tool_err" if TP.ERR.search(prev[1][:2000]) else "after_tool"
            elif prev[0] == "user":
                ttype = "first_user" if nprev_asst == 0 else "later_user"
            else:
                continue
            gcalls = TP.parse_calls(gold) if kind == "call" else []
            groups = []
            if kind == "call" and gcalls and ttype == "first_user":
                groups.append("g1")
            if kind == "call" and gcalls and nested(gcalls):
                groups.append("g2")
            if kind == "text" and ttype == "first_user" and m.get("source") in NOFIT_SRC and not TP.PROMISE.search(gold):
                groups.append("g3")
            if not groups:
                continue
            tid = f"tg:{m['id']}#t{k}"
            if tid in v3:
                drops["turn:in_v3_pool"] += 1
                continue
            hh = hashlib.sha256(ptxt.encode()).hexdigest()
            if hh in anchors:
                drops["turn:r2f_anchor_prompt"] += 1
                continue
            if hh in seen:
                drops["turn:duplicate_prompt"] += 1
                continue
            seen.add(hh)
            prev_calls = [c for r, t in hist if r == "assistant" for c in TP.parse_calls(t)]
            tl.append({"id": tid, "src_id": m["id"], "source": m.get("source"), "lang": lang, "ttype": ttype,
                       "gold_kind": kind, "gold_calls": gcalls, "prev_calls": prev_calls, "groups": groups,
                       "n_user": len(users), "tool_resp": prev[1][:4000] if prev[0] == "tool" else "",
                       "prompt_text": ptxt, "n_prompt_tokens": int(a), "turn": k})
            if mode == "--peek" and "g3" in groups and len(peek[m.get("source")]) < 3:
                peek[m.get("source")].append({"user": users[0][:300], "gold": gold[:300]})
        tl.sort(key=lambda t: h64("dself4tool", t["id"]))
        for t in tl[:1]:
            for g in t["groups"]:
                cands[(g, t["lang"])].append(t)
    if mode == "--peek":
        print(json.dumps(peek, ensure_ascii=False, indent=1))
        return
    rep = {"drops": dict(sorted(drops.items())), "supply": {"|".join(k): len(v) for k, v in sorted(cands.items())},
           "supply_by_source": {"|".join(k): dict(collections.Counter(t["source"] for t in v).most_common())
                                for k, v in sorted(cands.items())}}
    if mode == "--stats":
        print(json.dumps(rep, indent=1))
        return
    picked, got = {}, collections.Counter()
    for g, q in QUOTA.items():
        tr = sorted(cands[(g, "tr")], key=lambda t: h64("dself4pick", t["id"]))
        en = sorted(cands[(g, "en")], key=lambda t: h64("dself4pick", t["id"]))
        ntr = min(len(tr), round(q * TR_SHARE[g]))
        nen = min(len(en), q - ntr) if TR_SHARE[g] < 1 else 0
        ntr = min(len(tr), q - nen)
        for lang, pool, k in (("tr", tr, ntr), ("en", en, nen)):
            bysrc = collections.defaultdict(list)
            for t in pool:
                bysrc[t["source"]].append(t)
            take, lists = [], [bysrc[s] for s in sorted(bysrc)]
            while len(take) < k and any(lists):
                for li in lists:
                    if li and len(take) < k:
                        take.append(li.pop(0))
            for t in take:
                picked.setdefault(t["id"], dict(t, pick=[]))["pick"].append(g)
            got[f"{g}|{lang}"] += len(take)
    out = sorted(picked.values(), key=lambda t: h64("dself4order", t["id"]))
    rep["picked"] = dict(sorted(got.items()))
    rep["rows"] = len(out)
    rep["by_source"] = dict(collections.Counter(t["source"] for t in out).most_common())

    def write(p, rows):
        with gzip.open(p + ".tmp", "wt", encoding="utf-8") as f:
            for t in rows:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        os.replace(p + ".tmp", p)
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    pre = "w2_" if WAVE == 2 else ""
    rep["sha256"] = {"pool4": write(os.path.join(OUT, f"{pre}pool4.jsonl.gz"), out)}
    rep["per_model"] = {}
    for tag, gs in MODELS.items():
        rows = [t for t in out if set(t["pick"]) & set(gs)]
        rep["sha256"][tag] = write(os.path.join(OUT, f"{pre}pool4_{tag}.jsonl.gz"), rows)
        rep["per_model"][tag] = len(rows)
    json.dump(rep, open(os.path.join(OUT, "report_w2.json" if WAVE == 2 else "report.json"), "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("picked", "rows", "per_model", "by_source", "sha256")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
