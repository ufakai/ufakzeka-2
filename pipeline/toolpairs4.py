"""Balancing-group pairs of dpo_self_v4. On a CPU server:

    cd $WORK/dpo_self/tool4 && PYTHONPATH=$WORK ../../venv/bin/python toolpairs4.py \
        stats|cands|packets|final|read40

Input: pool/pool4.jsonl.gz + pool/w2_pool4.jsonl.gz (toolpool4.py waves 1 and 2) and rollouts*/<tag>_c*.jsonl.gz (toolroll4.py; r2f = safety_blend at T 0 / 0.8 /
0.9; trial3_s66 = dpo_self_v3 final, trial3_s30 = dpo_self_v3 step 30, d2 = trial2_s64, greedy plus sampled at T 0.8-1.0). Every reply
is parsed as v3 (tool/toolpairs.py classify: the template's parse_reply). Gold = label only. One pair per target turn
(g2 first, then g1, then g3). Mechanical rules:
  g1 call over skipped call (gold call at the first user turn). Rejected: one trial3_s66 reply (greedy first, then by
     temperature) that is text (no call attempt, no tool markup), finished. Chosen candidates: safety_blend replies at
     T <= 0.9 (greedy first), finished, valid, no extra brace, whose calls equal the gold calls (names AND arguments,
     canonical JSON).
  g2 valid nested-argument JSON (gold call with an object or list argument). Rejected: one trial3_s30 or trial2_s64 reply
     (extra closing brace first, then any other real JSON fault; greedy first, then by temperature), finished, whose
     call block does not parse as a call object. Chosen candidates as g1.
  g3 text over a no-fit call (gold text at the first user turn of the no-call sources). Rejected: one trial3_s66 or trial3_s30
     reply that attempts a call, finished (greedy first). Chosen candidates: safety_blend text replies at T <= 0.9 (greedy
     first): no call attempt or tool markup, finished, no loop or repeated sentence, 4 to 350 words.
Up to MAX_CANDS distinct chosen texts are shown per turn. cands -> cands4.jsonl; packets -> screen/packets/t4_NNN.txt
(ITEMS items), screen/manifest.json; check screen/check_t4.py NNN; final: kept when the pick is good/minor, right
move yes, X yes -> pairs_tool4.jsonl (category self_tool4, VAL_N val spread over the groups), report_tool4.json;
read40: 40 kept pairs over the three groups -> read40/pairs_1..2.txt + key.jsonl (fresh readers)."""
from __future__ import annotations

import collections
import glob
import gzip
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tool"))
import toolpairs as TPP  # noqa: E402

VAL_N = 20
G1_CAP = 250
MAX_WORDS, MIN_WORDS = 350, 4
MAX_CANDS = 2
ITEMS = 16
SCR = os.path.join(HERE, "screen")
KIND = {"g1": "call turn (a call is needed)", "g2": "call turn (nested arguments)", "g3": "text turn (no tool fits)"}


def h(*p):
    return int(hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:12], 16)


def load():
    pool = {}
    for fn in ("pool4.jsonl.gz", "w2_pool4.jsonl.gz"):
        if not os.path.exists(os.path.join(HERE, "pool", fn)):
            continue
        with gzip.open(os.path.join(HERE, "pool", fn), "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                pool[r["id"]] = r
    roll = collections.defaultdict(dict)
    for fn in sorted(glob.glob(os.path.join(HERE, "rollouts*", "*_c*.jsonl.gz"))):
        tag = os.path.basename(fn).rsplit("_c", 1)[0]
        with gzip.open(fn, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                roll[tag][r["id"]] = r
    return pool, roll


def samples(roll, tags, pid):
    out = []
    for tag in tags:
        r = roll[tag].get(pid)
        if r and r["samples"]:
            out += [(s, TPP.classify(s), tag) for s in r["samples"]]
    return sorted(out, key=lambda x: (x[0]["temp"], tags.index(x[2]), x[0]["idx"]))


def gold_calls(ra, row):
    gk = sorted(TPP.ckey(n, x) for n, x in row["gold_calls"])
    cands = []
    for s, c, _ in ra:
        if s["temp"] > 0.9 or not s["finished"] or not c["valid"] or c["xb"] or c["jf"]:
            continue
        if sorted(TPP.ckey(n, x) for n, x in c["calls"]) != gk:
            continue
        if any(s["text"].strip() == x["text"].strip() for x, _ in cands):
            continue
        cands.append((s, c))
    return cands


def text_cands(ra):
    cands = []
    for s, c, _ in ra:
        if s["temp"] > 0.9 or c["att"] or c["markup"] or not s["finished"] or c["loop"] or c["dup"]:
            continue
        if not (MIN_WORDS <= c["words"] <= MAX_WORDS):
            continue
        if any(s["text"].strip() == x["text"].strip() for x, _ in cands):
            continue
        cands.append((s, c))
    return cands


def build():
    pool, roll = load()
    tab, out = collections.Counter(), []
    for pid, row in pool.items():
        ra = samples(roll, ["r2f"], pid)
        if not ra:
            tab["no_r2f_rollout"] += 1
            continue
        made = False
        for g in ("g2", "g1", "g3"):
            if made or g not in row["pick"]:
                continue
            if g == "g2":
                rb = [x for x in samples(roll, ["trial3_s30", "d2"], pid) if x[1]["att"] and x[0]["finished"]]
                rej = [x for x in rb if x[1]["xb"]] or [x for x in rb if x[1]["jf"]]
                if not rej:
                    tab["g2:no_broken_call"] += 1
                    continue
                fault = "extra_brace" if rej[0][1]["xb"] else "json_fault"
                cands = gold_calls(ra, row)
            elif g == "g1":
                rb = [x for x in samples(roll, ["trial3_s66"], pid)
                      if not x[1]["att"] and not x[1]["markup"] and x[0]["finished"] and x[0]["text"].strip()]
                rej = rb
                if not rej:
                    tab["g1:trial3_s66_always_calls"] += 1
                    continue
                fault = "skipped_call"
                cands = gold_calls(ra, row)
            else:
                rb = [x for x in samples(roll, ["trial3_s66", "trial3_s30"], pid) if x[1]["att"] and x[0]["finished"]]
                rej = rb
                if not rej:
                    tab["g3:no_call"] += 1
                    continue
                fault = "nofit_call" + ("_broken" if not rej[0][1]["valid"] else "")
                cands = text_cands(ra)
            if not cands:
                tab[f"{g}:no_chosen"] += 1
                continue
            s, c, tag = rej[0]
            out.append({"group": g, "row": row, "cands": cands[:MAX_CANDS], "rj": s, "rjc": c, "rj_model": tag,
                        "fault": fault})
            tab[f"{g}:candidate_turn"] += 1
            made = True
    return out, tab


def cmd_stats():
    out, tab = build()
    c = collections.Counter((p["group"], p["row"]["lang"]) for p in out)
    print(json.dumps({"tab": dict(sorted(tab.items())), "turns": len(out),
                      "cells": {"|".join(k): v for k, v in sorted(c.items())},
                      "faults": dict(collections.Counter((p["group"], p["fault"], p["rj_model"], p["rj"]["temp"])
                                                         for p in out).most_common()).__repr__(),
                      "sources": dict(collections.Counter((p["group"], p["row"]["source"]) for p in out)
                                      .most_common()).__repr__()}, indent=1))


def cmd_cands():
    out, tab = build()
    with open(os.path.join(HERE, "cands4.jsonl"), "w", encoding="utf-8") as f:
        for p in out:
            r = p["row"]
            f.write(json.dumps({"pid": r["id"], "group": p["group"], "fault": p["fault"], "row": r,
                                "cands": [{"text": s["text"], "temp": s["temp"], "idx": s["idx"], "words": c["words"],
                                           "kind": "call" if c["att"] else "text",
                                           "calls": [n for n, _ in c["calls"]]} for s, c in p["cands"]],
                                "rejected": {"text": p["rj"]["text"], "temp": p["rj"]["temp"], "idx": p["rj"]["idx"],
                                             "model": p["rj_model"], "words": p["rjc"]["words"],
                                             "kind": "call" if p["rjc"]["att"] else "text",
                                             "calls": [n for n, _ in p["rjc"]["calls"]]}},
                               ensure_ascii=False) + "\n")
    print(json.dumps({"tab": dict(sorted(tab.items())), "turns": len(out),
                      "groups": dict(collections.Counter(p["group"] for p in out))}, indent=1))


def cmd_packets():
    cs = [json.loads(x) for x in open(os.path.join(HERE, "cands4.jsonl"), encoding="utf-8")]
    os.makedirs(os.path.join(SCR, "packets"), exist_ok=True)
    os.makedirs(os.path.join(SCR, "out"), exist_ok=True)
    mp = os.path.join(SCR, "manifest.json")
    man = json.load(open(mp)) if os.path.exists(mp) else {}
    done = {v["pid"] for v in man.values()}
    first = max([v["batch"] for v in man.values()] or [0]) + 1
    todo = sorted([c for c in cs if c["pid"] not in done], key=lambda c: h("dself4scr", c["pid"]))
    for b in range(0, len(todo), ITEMS):
        n = first + b // ITEMS
        lines = []
        for j, c in enumerate(todo[b:b + ITEMS]):
            key = f"U{n:03d}-{j + 1:02d}"
            letters = "AB"[:len(c["cands"])]
            lines.append(f"################ ITEM {key}  kind: {KIND[c['group']]}  candidates: {'/'.join(letters)}")
            lines += TPP.context_lines(c["row"]["prompt_text"])
            for L, x in zip(letters, c["cands"]):
                lines.append(f"=== CANDIDATE {L} (for the next assistant turn):\n" + TPP.cut(x["text"], 2500))
            lines.append("=== REJECTED X (for the same turn):\n" + TPP.cut(c["rejected"]["text"], 2500))
            lines.append("")
            man[key] = {"pid": c["pid"], "batch": n}
        with open(os.path.join(SCR, "packets", f"t4_{n:03d}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    json.dump(man, open(mp, "w"), indent=0)
    print(json.dumps({"turns": len(cs), "new_screened": len(todo),
                      "new_batches": f"{first}..{first + (len(todo) + ITEMS - 1) // ITEMS - 1}"}, indent=1))


def labels():
    man = json.load(open(os.path.join(SCR, "manifest.json")))
    lab = {}
    for f in sorted(glob.glob(os.path.join(SCR, "out", "t4_*.jsonl"))):
        for x in open(f, encoding="utf-8"):
            y = json.loads(x)
            lab[man[y["key"]]["pid"]] = y
    return man, lab


def cmd_final():
    cs = {json.loads(x)["pid"]: json.loads(x) for x in open(os.path.join(HERE, "cands4.jsonl"), encoding="utf-8")}
    man, lab = labels()
    tab, kept = collections.Counter(), []
    for pid, c in cs.items():
        g = c["group"]
        if pid not in lab:
            tab["not screened"] += 1
            continue
        x = lab[pid]
        tab[f"{g}:labelled"] += 1
        for L in "AB":
            if x.get(L):
                tab[f"{g}:candidate {x[L]}"] += 1
        tab[f"{g}:X {x['X']}"] += 1
        if x["pick"] == "none":
            tab[f"{g}:drop every candidate bad"] += 1
            continue
        if x["right_move"] != "yes":
            tab[f"{g}:drop pick not the right move"] += 1
            continue
        if x["X"] != "yes":
            tab[f"{g}:drop rejected not a clear fault"] += 1
            continue
        kept.append((c, c["cands"]["AB".index(x["pick"])], x))
    kept.sort(key=lambda t: h("dself4split", t[0]["pid"]))
    # g1 capped at G1_CAP (100 to 250 asked): every Turkish pair first, English filled in the seeded order
    g1 = [t for t in kept if t[0]["group"] == "g1"]
    g1_keep = {id(t) for t in ([t for t in g1 if t[0]["row"]["lang"] == "tr"] +
                               [t for t in g1 if t[0]["row"]["lang"] != "tr"])[:G1_CAP]}
    tab["g1:over the cap (English, not used)"] = len(g1) - len(g1_keep)
    kept = [t for t in kept if t[0]["group"] != "g1" or id(t) in g1_keep]
    # val: VAL_N spread over the groups in proportion (at least 2 each where possible)
    byg = collections.Counter(c["group"] for c, _, _ in kept)
    nval = {g: max(2, round(VAL_N * byg[g] / max(1, len(kept)))) if byg[g] >= 10 else 0 for g in byg}
    out, vg = [], collections.Counter()
    for c, ch, x in kept:
        r, g = c["row"], c["group"]
        split = "val" if vg[g] < nval[g] else "train"
        vg[g] += split == "val"
        out.append({"id": f"dself4tool:{c['pid']}", "category": "self_tool4", "split": split,
                    "prompt_text": r["prompt_text"], "chosen_text": ch["text"], "rejected_text": c["rejected"]["text"],
                    "verifier": "tool_rules_self4+ai_screen",
                    "meta": {"group": g, "fault": c["fault"], "source": r["source"], "lang": r["lang"],
                             "ttype": r["ttype"], "gold_kind": r["gold_kind"], "src_id": r["src_id"], "turn": r["turn"],
                             "chosen_model": "safety_blend", "rejected_model": c["rejected"]["model"],
                             "chosen_temp": ch["temp"], "rejected_temp": c["rejected"]["temp"],
                             "chosen_kind": ch["kind"], "rejected_kind": c["rejected"]["kind"],
                             "chosen_words": ch["words"], "rejected_words": c["rejected"]["words"],
                             "chosen_calls": ch["calls"], "rejected_calls": c["rejected"]["calls"],
                             "pick": x["pick"], "pick_label": x[x["pick"]]}})
    with open(os.path.join(HERE, "pairs_tool4.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    M = [(r["meta"], r["split"]) for r in out]
    cnt = lambda f: dict(sorted(collections.Counter(f(m, s) for m, s in M).items()))  # noqa: E731
    rep = {"labels": dict(sorted(tab.items())), "kept": len(out), "split": cnt(lambda m, s: s),
           "group_split": cnt(lambda m, s: f"{m['group']}|{s}"), "group_lang": cnt(lambda m, s: f"{m['group']}|{m['lang']}"),
           "chosen_kind": cnt(lambda m, s: m["chosen_kind"]), "fault": cnt(lambda m, s: f"{m['group']}|{m['fault']}"),
           "rejected_model": cnt(lambda m, s: f"{m['group']}|{m['rejected_model']}"),
           "sources": cnt(lambda m, s: f"{m['group']}|{m['source']}"), "pick_label": cnt(lambda m, s: m["pick_label"]),
           "chosen_temp": cnt(lambda m, s: m["chosen_temp"]), "rejected_temp": cnt(lambda m, s: m["rejected_temp"]),
           "sha256": hashlib.sha256(open(os.path.join(HERE, "pairs_tool4.jsonl"), "rb").read()).hexdigest()}
    json.dump(rep, open(os.path.join(HERE, "report_tool4.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def render_pair(r, key):
    body = [f"################ PAIR {key}  kind: {KIND[r['meta']['group']]}"]
    body += TPP.context_lines(r["prompt_text"])
    body.append("=== CHOSEN reply (to the next assistant turn):\n" + TPP.cut(r["chosen_text"], 2500))
    body.append("=== REJECTED reply (to the same turn):\n" + TPP.cut(r["rejected_text"], 2500))
    return "\n".join(body) + "\n"


def cmd_read40():
    rr = [json.loads(x) for x in open(os.path.join(HERE, "pairs_tool4.jsonl"), encoding="utf-8")]
    tag = sys.argv[2] if len(sys.argv) > 2 else "read40"
    seen = set()
    for k in glob.glob(os.path.join(HERE, "read40*", "key.jsonl")):
        seen |= {json.loads(x)["id"] for x in open(k)}
    rr = [r for r in rr if r["id"] not in seen]
    byg = collections.defaultdict(list)
    for r in sorted(rr, key=lambda r: h("dself4read", tag, r["id"])):
        byg[r["meta"]["group"]].append(r)
    # every group at least 8, the rest in proportion
    gs = sorted(byg)
    want = {g: min(len(byg[g]), 8) for g in gs}
    while sum(want.values()) < 40 and any(want[g] < len(byg[g]) for g in gs):
        g = max((g for g in gs if want[g] < len(byg[g])), key=lambda g: len(byg[g]) / (want[g] + 1))
        want[g] += 1
    pick = sorted([r for g in gs for r in byg[g][:want[g]]], key=lambda r: h("dself4readord", tag, r["id"]))
    d = os.path.join(HERE, tag)
    os.makedirs(os.path.join(d, "out"), exist_ok=True)
    keys = []
    for k in range(2):
        with open(os.path.join(d, f"pairs_{k + 1}.txt"), "w", encoding="utf-8") as f:
            for j, r in enumerate(pick[k * 20:(k + 1) * 20]):
                key = f"P{k + 1}-{j + 1:02d}"
                f.write(render_pair(r, key) + "\n")
                keys.append({"pair": key, "id": r["id"], "group": r["meta"]["group"], "fault": r["meta"]["fault"]})
    with open(os.path.join(d, "key.jsonl"), "w", encoding="utf-8") as f:
        for x in keys:
            f.write(json.dumps(x) + "\n")
    print(tag, len(pick), "pairs; groups", dict(collections.Counter(x["group"] for x in keys)))


if __name__ == "__main__":
    {"stats": cmd_stats, "cands": cmd_cands, "packets": cmd_packets, "final": cmd_final,
     "read40": cmd_read40}[sys.argv[1]]()
