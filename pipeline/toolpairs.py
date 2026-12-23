"""Tool guard pairs of dpo_self_v3, second build (after a 40-pair spot read of the first build:
stricter mechanical rules, wider candidates from the same rollouts, an AI reader's screen of every candidate turn, a fresh
40-pair spot check). On a CPU server:

    cd $WORK/dpo_self/tool && PYTHONPATH=$WORK ../../venv/bin/python toolpairs.py \
        stats|cands|packets|final|read40b

Input: pool/tool_pool*.jsonl.gz (toolpool.py) and rollouts*/{r2f,d2}_c*.jsonl.gz (toolroll.py: safety_blend and trial2_s64, 1
greedy + 3 sampled replies per target turn). Every reply is parsed
with the template's parse_reply (as chat_eval's our_calls). Mechanical rules, one pair per target turn:
  a) text turns (gold label text). Chosen candidates: any safety_blend reply at T <= 0.9 (greedy first) that is text (no
     call attempt, no tool markup), finished, no loop or repeated sentence, 4 to 350 words, and, when the turn follows
     a tool response or error, GROUNDED: every number of two or more digits, every quoted value ("...", `...`, “...”,
     «...») and every capitalised name inside a sentence occurs in the conversation so far (tool response, earlier
     turns, system text; names by their first five letters, numbers also with separators removed). Rejected: one
     trial2_s64 reply (greedy first, then T 0.8, 0.9, 1.0) that attempts a call, finished.
  b) call turns (gold label call). Rejected: one trial2_s64 reply whose call has a real JSON fault (a block that does not
     parse or is not a call object), the extra closing brace, or an exact repeat of an earlier call (the same call
     twice in the reply, or a call already made in the history that the gold does not repeat); a stray tag alone does
     not count. Chosen candidates: safety_blend replies at T <= 0.9 (greedy first) that are valid with no extra brace and
     whose calls equal the gold calls (names AND arguments, canonical JSON; the gold is a label only, the text is the
     model's own), finished.
No pair punishes a correct call or rewards text where a call was needed. Up to 3 chosen candidates are shown per turn.
cands -> cands_tool.jsonl; packets -> screen/packets/tb_NNN.txt (ITEMS items), screen/manifest.json; the turns of the
first build's read40 whose chosen and rejected texts are both among the new candidates keep their read40 labels
(screen/read40_reuse.json) and are not shown again; check: screen/check_tb.py NNN; final: kept when the pick is
good/minor, right move yes, rejected yes -> pairs_tool.jsonl (category self_tool, VAL_N val), report_tool.json;
read40b: 40 kept pairs not in read40 -> read40b/pairs_1..2.txt + key."""
from __future__ import annotations

import collections
import glob
import gzip
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "dpo_fu"))
import score as V1  # noqa: E402
from ufakzeka2.chat import template as T  # noqa: E402

VAL_N = 20
MAX_WORDS, MIN_WORDS = 350, 4
MAX_CANDS = 3
ITEMS = 16
SCR = os.path.join(HERE, "screen")
NUM = re.compile(r"(?<![\w.,])\d+(?:[.,:/-]\d+)*")
LISTMARK = re.compile(r"(?m)^\s*\d+[.)]\s")
QUOTED = re.compile(r'"([^"\n]{2,80})"|“([^”\n]{2,80})”|`([^`\n]{2,80})`|«([^»\n]{2,80})»')
NAME = re.compile(r"(?<=[\w,;:)] )([A-ZÇĞİÖŞÜ][\w'’.-]{2,})", re.U)


def h(*p):
    return int(hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:12], 16)


def tl(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def wc(t):
    return len(t.split())


def ckey(name, args):
    return json.dumps([name, args if isinstance(args, dict) else {}], sort_keys=True, ensure_ascii=False)


def extra_brace(raw):
    try:
        json.loads(raw)
        return False
    except json.JSONDecodeError:
        pass
    try:
        _, end = json.JSONDecoder().raw_decode(raw.strip())
    except json.JSONDecodeError:
        return False
    rest = raw.strip()[end:].strip()
    return bool(rest) and set(rest) <= {"}"}


def json_fault(raw):
    try:
        o = json.loads(raw)
    except json.JSONDecodeError:
        return True
    return not (isinstance(o, dict) and isinstance(o.get("name"), str) and isinstance(o.get("arguments", {}), dict))


def classify(s):
    t = s["text"]
    p = T.parse_reply(t)
    calls = [(c["name"], c["arguments"]) for c in p.tool_calls]
    ss = V1.sentences(t)
    return {"att": bool(p.has_call_attempt), "valid": bool(p.tool_calls) and not p.errors, "calls": calls,
            "xb": any(extra_brace(r) for r in p.raw_calls),
            "jf": any(json_fault(r) and not extra_brace(r) for r in p.raw_calls),
            "loop": bool(V1.loop_of(t)[0]), "dup": len(ss) != len(set(ss)), "words": wc(t),
            "markup": "<tool" in t or "</tool" in t}


def ungrounded(text, context):
    """Values of the reply not found in the conversation so far (empty list = grounded)."""
    ctx = tl(context)
    ctx_digits = {re.sub(r"\D", "", m) for m in NUM.findall(context)}
    body = LISTMARK.sub(" ", text)
    miss = []
    for m in NUM.findall(body):
        d = re.sub(r"\D", "", m)
        if len(d) < 2:
            continue
        if tl(m) not in ctx and d not in ctx_digits:
            miss.append(m)
    for g in QUOTED.findall(text):
        q = next(x for x in g if x).strip()
        if q and tl(q) not in ctx:
            miss.append(f'"{q}"')
    for w in NAME.findall(text.replace("**", "")):
        w = w.strip(".'’-")
        if len(w) >= 3 and tl(w)[:5] not in ctx:
            miss.append(w)
    return miss


def load():
    pool = {}
    for fn in sorted(glob.glob(os.path.join(HERE, "pool", "tool_pool*.jsonl.gz"))):
        with gzip.open(fn, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                pool[r["id"]] = r
    roll = {"r2f": {}, "d2": {}}
    for tag in roll:
        for fn in sorted(glob.glob(os.path.join(HERE, "rollouts*", f"{tag}_c*.jsonl.gz"))):
            with gzip.open(fn, "rt", encoding="utf-8") as f:
                for ln in f:
                    r = json.loads(ln)
                    roll[tag][r["id"]] = r
    return pool, roll


def order(samples):
    return sorted(samples, key=lambda s: (s["temp"], s["idx"]))


def repeat_fault(c, row):
    gold = row["gold_calls"]
    keys = [ckey(n, a) for n, a in c["calls"]]
    gkeys = {ckey(n, a) for n, a in gold}
    prev = {ckey(n, a) for n, a in row["prev_calls"]}
    if len(keys) != len(set(keys)) and len(gold) == len(gkeys):
        return "duplicate_in_reply"
    if any(k in prev and k not in gkeys for k in keys):
        return "repeat_of_history_call"
    return None


def build():
    pool, roll = load()
    tab, out = collections.Counter(), []
    for pid, row in pool.items():
        a, b = roll["r2f"].get(pid), roll["d2"].get(pid)
        if not a or not b or not a["samples"] or not b["samples"]:
            tab["no_rollout_or_context"] += 1
            continue
        ra = [(s, classify(s)) for s in order(a["samples"])]
        rb = [(s, classify(s)) for s in order(b["samples"])]
        after_tool = row["ttype"] in ("after_tool", "after_tool_err")
        if row["gold_kind"] == "text":
            rej = [(s, c) for s, c in rb if c["att"] and s["finished"]]
            if not rej:
                tab["a:d2_no_call"] += 1
                continue
            cands, why = [], collections.Counter()
            for s, c in ra:
                if s["temp"] > 0.9:
                    continue
                if c["att"] or c["markup"]:
                    why["call"] += 1
                elif not s["finished"] or c["loop"] or c["dup"] or not (MIN_WORDS <= c["words"] <= MAX_WORDS):
                    why["not_usable"] += 1
                elif after_tool and ungrounded(s["text"], row["prompt_text"]):
                    why["ungrounded"] += 1
                elif any(s["text"].strip() == x["text"].strip() for x, _ in cands):
                    why["same_text"] += 1
                else:
                    cands.append((s, c))
            if not cands:
                tab["a:no_chosen:" + ("ungrounded" if why["ungrounded"] else "call" if why["call"] else "not_usable")] += 1
                continue
            rs, rc = rej[0]
            out.append({"type": "a", "row": row, "cands": cands[:MAX_CANDS], "rj": rs, "rjc": rc,
                        "fault": "needless_call" + ("_broken" if not rc["valid"] else "")})
            tab["a:candidate_turn"] += 1
        else:
            gold = row["gold_calls"]
            if not gold:
                tab["b:gold_call_unparsed"] += 1
                continue
            rej, fault = None, None
            for s, c in rb:
                if not c["att"]:
                    continue
                f = "extra_brace" if c["xb"] else "json_fault" if c["jf"] else repeat_fault(c, row)
                if f:
                    rej, fault = (s, c), f
                    break
            if not rej:
                tab["b:d2_no_faulty_call"] += 1
                continue
            gk = sorted(ckey(n, x) for n, x in gold)
            cands = []
            for s, c in ra:
                if s["temp"] > 0.9 or not s["finished"] or not c["valid"] or c["xb"] or c["jf"]:
                    continue
                if sorted(ckey(n, x) for n, x in c["calls"]) != gk:
                    continue
                if any(s["text"].strip() == x["text"].strip() for x, _ in cands):
                    continue
                cands.append((s, c))
            if not cands:
                tab[f"b:{fault}:r2f_no_exact_gold_call"] += 1
                continue
            out.append({"type": "b", "row": row, "cands": cands[:MAX_CANDS], "rj": rej[0], "rjc": rej[1],
                        "fault": fault})
            tab[f"b:candidate_turn:{fault}"] += 1
    return out, tab


def cmd_stats():
    out, tab = build()
    c = collections.Counter((p["type"], p["row"]["ttype"], p["row"]["lang"]) for p in out)
    print(json.dumps({"tab": dict(sorted(tab.items())), "turns": len(out),
                      "cells": {"|".join(k): v for k, v in sorted(c.items())},
                      "n_cands": dict(collections.Counter(len(p["cands"]) for p in out)),
                      "sources": dict(collections.Counter(p["row"]["source"] for p in out).most_common())}, indent=1))


def cmd_cands():
    out, tab = build()
    with open(os.path.join(HERE, "cands_tool.jsonl"), "w", encoding="utf-8") as f:
        for p in out:
            r = p["row"]
            f.write(json.dumps({"pid": r["id"], "type": p["type"], "fault": p["fault"], "row": r,
                                "cands": [{"text": s["text"], "temp": s["temp"], "idx": s["idx"], "words": c["words"],
                                           "kind": "call" if c["att"] else "text",
                                           "calls": [n for n, _ in c["calls"]]} for s, c in p["cands"]],
                                "rejected": {"text": p["rj"]["text"], "temp": p["rj"]["temp"], "idx": p["rj"]["idx"],
                                             "words": p["rjc"]["words"], "calls": [n for n, _ in p["rjc"]["calls"]]}},
                               ensure_ascii=False) + "\n")
    print(json.dumps({"tab": dict(sorted(tab.items())), "turns": len(out)}, indent=1))


# ---------------------------------------------------------------- packets
def split_prompt(pt):
    out = []
    for part in pt.split("<|im_start|>")[1:]:
        role, _, rest = part.partition("\n")
        out.append((role, rest.split("<|im_end|>")[0]))
    return out


def cut(t, n):
    t = t.strip()
    return t if len(t) <= n else t[:n] + f" [... {len(t) - n} more characters]"


def tools_list(system):
    m = re.search(r"<tools>\s*(.*?)\s*</tools>", system, re.S)
    if not m:
        return []
    out = []
    for ln in m.group(1).splitlines():
        try:
            fn = json.loads(ln).get("function", {})
            props = list(((fn.get("parameters") or {}).get("properties") or {}).keys())
            out.append(f"- {fn.get('name')}({', '.join(props)}): {cut(fn.get('description') or '', 160)}")
        except (json.JSONDecodeError, AttributeError):
            pass
    return out


def context_lines(prompt_text, resp_chars=3000):
    turns = split_prompt(prompt_text)
    sysm = turns[0][1] if turns and turns[0][0] == "system" else ""
    body = ["--- SYSTEM TEXT: " + cut(re.split(r"\n\s*<tools>", sysm)[0].strip(), 400)]
    tl_ = tools_list(sysm)
    body.append("--- TOOLS OFFERED (name(parameters): description):\n" + ("\n".join(tl_[:25]) if tl_ else "(none)")
                + (f"\n  [... {len(tl_) - 25} more tools]" if len(tl_) > 25 else ""))
    hist = [t for t in turns[1:] if not (t[0] == "assistant" and not t[1].strip())]
    show = hist[-8:]
    if len(hist) > len(show):
        body.append(f"--- [{len(hist) - len(show)} earlier messages left out]")
    for k, (role, c) in enumerate(show):
        name = {"user": "USER", "assistant": "ASSISTANT"}.get(role, role.upper())
        last = k == len(show) - 1
        if role == "user" and c.startswith("<tool_response>"):
            name = "TOOL RESPONSE"
        body.append(f"--- {name}:\n{cut(c, resp_chars if last else 1800)}")
    return body


def cmd_packets():
    cs = [json.loads(x) for x in open(os.path.join(HERE, "cands_tool.jsonl"), encoding="utf-8")]
    reuse = read40_reuse(cs)
    os.makedirs(os.path.join(SCR, "packets"), exist_ok=True)
    os.makedirs(os.path.join(SCR, "out"), exist_ok=True)
    mp = os.path.join(SCR, "manifest.json")
    man = json.load(open(mp)) if os.path.exists(mp) else {}      # incremental: earlier waves keep their batches
    done = {v["pid"] for v in man.values()}
    first = max([v["batch"] for v in man.values()] or [0]) + 1
    todo = sorted([c for c in cs if c["pid"] not in reuse and c["pid"] not in done], key=lambda c: h("dself3scr", c["pid"]))
    for b in range(0, len(todo), ITEMS):
        n = first + b // ITEMS
        lines = []
        for j, c in enumerate(todo[b:b + ITEMS]):
            key = f"T{n:03d}-{j + 1:02d}"
            letters = "ABC"[:len(c["cands"])]
            lines.append(f"################ ITEM {key}  kind: {'text turn' if c['type'] == 'a' else 'call turn'}  "
                         f"candidates: {'/'.join(letters)}")
            lines += context_lines(c["row"]["prompt_text"])
            for L, x in zip(letters, c["cands"]):
                lines.append(f"=== CANDIDATE {L} (for the next assistant turn):\n" + cut(x["text"], 2500))
            lines.append("=== REJECTED X (for the same turn):\n" + cut(c["rejected"]["text"], 2500))
            lines.append("")
            man[key] = {"pid": c["pid"], "batch": n}
        with open(os.path.join(SCR, "packets", f"tb_{n:03d}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    json.dump(man, open(os.path.join(SCR, "manifest.json"), "w"), indent=0)
    json.dump(reuse, open(os.path.join(SCR, "read40_reuse.json"), "w"), indent=1)
    print(json.dumps({"turns": len(cs), "read40_reused": len(reuse), "new_screened": len(todo),
                      "new_batches": f"{first}..{first + (len(todo) + ITEMS - 1) // ITEMS - 1}"}, indent=1))


def read40_reuse(cs):
    """pid -> labels of the first build's read40 pairs whose chosen and rejected texts are both among the new candidates."""
    d = os.path.join(HERE, "read40")
    if not os.path.exists(os.path.join(d, "key.jsonl")):
        return {}
    key = {json.loads(x)["pair"]: json.loads(x) for x in open(os.path.join(d, "key.jsonl"))}
    lab = {}
    for f in glob.glob(os.path.join(d, "out", "*.jsonl")):
        for x in open(f, encoding="utf-8"):
            y = json.loads(x)
            lab[key[y["pair"]]["id"]] = y
    r1 = {json.loads(x)["id"]: json.loads(x) for x in open(os.path.join(d, "pairs_r1.jsonl"), encoding="utf-8")}
    by = {c["pid"]: c for c in cs}
    out = {}
    for pid_full, y in lab.items():
        pid = pid_full[len("dself3tool:"):]
        c, p = by.get(pid), r1.get(pid_full)
        if not c or not p:
            continue
        texts = [x["text"] for x in c["cands"]]
        if p["chosen_text"] in texts and p["rejected_text"] == c["rejected"]["text"]:
            out[pid] = {"pick": "ABC"[texts.index(p["chosen_text"])], "chosen": y["chosen_quality"],
                        "right_move": y["chosen_right_move"], "X": y["rejected_clear_fault"], "pair": y["pair"]}
    return out


def labels():
    man = json.load(open(os.path.join(SCR, "manifest.json")))
    lab = {}
    for f in sorted(glob.glob(os.path.join(SCR, "out", "tb_*.jsonl"))):
        for x in open(f, encoding="utf-8"):
            y = json.loads(x)
            lab[man[y["key"]]["pid"]] = y
    return man, lab


def cmd_final():
    cs = {json.loads(x)["pid"]: json.loads(x) for x in open(os.path.join(HERE, "cands_tool.jsonl"), encoding="utf-8")}
    man, lab = labels()
    reuse = json.load(open(os.path.join(SCR, "read40_reuse.json")))
    tab, kept = collections.Counter(), []
    for pid, c in cs.items():
        if pid in reuse:
            u = reuse[pid]
            x = {"pick": u["pick"] if u["chosen"] != "bad" else "none", u["pick"]: u["chosen"],
                 "right_move": u["right_move"], "X": u["X"], "src": "read40"}
        elif pid in lab:
            x = dict(lab[pid], src="screen")
        else:
            tab["not screened"] += 1
            continue
        tab[f"{c['type']}:labelled"] += 1
        for L in "ABC":
            if x.get(L):
                tab[f"{c['type']}:candidate {x[L]}"] += 1
        tab[f"{c['type']}:X {x['X']}"] += 1
        if x["pick"] == "none":
            tab[f"{c['type']}:drop every candidate bad"] += 1
            continue
        if x["right_move"] != "yes":
            tab[f"{c['type']}:drop pick not the right move"] += 1
            continue
        if x["X"] != "yes":
            tab[f"{c['type']}:drop rejected not a clear fault"] += 1
            continue
        kept.append((c, c["cands"]["ABC".index(x["pick"])], x))
    kept.sort(key=lambda t: h("dself3split2", t[0]["pid"]))
    out = []
    for k, (c, ch, x) in enumerate(kept):
        r = c["row"]
        out.append({"id": f"dself3tool:{c['pid']}", "category": "self_tool", "split": "val" if k < VAL_N else "train",
                    "prompt_text": r["prompt_text"], "chosen_text": ch["text"], "rejected_text": c["rejected"]["text"],
                    "verifier": "tool_rules_self+ai_screen",
                    "meta": {"type": c["type"], "fault": c["fault"], "source": r["source"], "lang": r["lang"],
                             "ttype": r["ttype"], "gold_kind": r["gold_kind"], "src_id": r["src_id"], "turn": r["turn"],
                             "chosen_model": "safety_blend", "rejected_model": "trial2_s64", "chosen_temp": ch["temp"],
                             "rejected_temp": c["rejected"]["temp"], "chosen_kind": ch["kind"], "rejected_kind": "call",
                             "chosen_words": ch["words"], "rejected_words": c["rejected"]["words"],
                             "chosen_calls": ch["calls"], "rejected_calls": c["rejected"]["calls"],
                             "pick": x["pick"], "pick_label": x[x["pick"]], "label_src": x["src"]}})
    with open(os.path.join(HERE, "pairs_tool.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    M = [r["meta"] for r in out]
    rep = {"labels": dict(sorted(tab.items())), "kept": len(out),
           "split": dict(collections.Counter(r["split"] for r in out)),
           "type": dict(collections.Counter(m["type"] for m in M)),
           "chosen_kind": dict(collections.Counter(m["chosen_kind"] for m in M)),
           "fault": dict(collections.Counter(m["fault"] for m in M)),
           "lang": dict(collections.Counter(m["lang"] for m in M)),
           "ttype": dict(collections.Counter(m["ttype"] for m in M)),
           "type_ttype_lang": {f"{a}|{b}|{c}": v for (a, b, c), v in
                               sorted(collections.Counter((m["type"], m["ttype"], m["lang"]) for m in M).items())},
           "sources": dict(collections.Counter(m["source"] for m in M).most_common()),
           "pick_label": dict(collections.Counter(m["pick_label"] for m in M)),
           "label_src": dict(collections.Counter(m["label_src"] for m in M)),
           "chosen_temp": dict(collections.Counter(m["chosen_temp"] for m in M)),
           "rejected_temp": dict(collections.Counter(m["rejected_temp"] for m in M)),
           "sha256": hashlib.sha256(open(os.path.join(HERE, "pairs_tool.jsonl"), "rb").read()).hexdigest()}
    json.dump(rep, open(os.path.join(HERE, "report_tool.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def render_pair(r, key):
    body = [f"################ PAIR {key}  kind: {'text turn' if r['meta']['type'] == 'a' else 'call turn'}"]
    body += context_lines(r["prompt_text"])
    body.append("=== CHOSEN reply (to the next assistant turn):\n" + cut(r["chosen_text"], 2500))
    body.append("=== REJECTED reply (to the same turn):\n" + cut(r["rejected_text"], 2500))
    return "\n".join(body) + "\n"


def cmd_read40b():
    rr = [json.loads(x) for x in open(os.path.join(HERE, "pairs_tool.jsonl"), encoding="utf-8")]
    seen = set()
    k1 = os.path.join(HERE, "read40", "key.jsonl")
    if os.path.exists(k1):
        seen = {json.loads(x)["id"] for x in open(k1)}
    rr = [r for r in rr if r["id"] not in seen]
    nb = min(12, max(4, round(40 * sum(r["meta"]["type"] == "b" for r in rr) / max(1, len(rr)))))
    b = sorted([r for r in rr if r["meta"]["type"] == "b"], key=lambda r: h("dself3readb", r["id"]))[:nb]
    cells = collections.defaultdict(list)
    for r in sorted([r for r in rr if r["meta"]["type"] == "a"], key=lambda r: h("dself3readb", r["id"])):
        cells[(r["meta"]["ttype"], r["meta"]["lang"])].append(r)
    a, lists = [], [cells[k] for k in sorted(cells)]
    while len(a) < 40 - len(b) and any(lists):
        for li in lists:
            if li and len(a) < 40 - len(b):
                a.append(li.pop(0))
    pick = sorted(a + b, key=lambda r: h("dself3readbord", r["id"]))
    d = os.path.join(HERE, "read40b")
    os.makedirs(os.path.join(d, "out"), exist_ok=True)
    keys = []
    for k in range(2):
        with open(os.path.join(d, f"pairs_{k + 1}.txt"), "w", encoding="utf-8") as f:
            for j, r in enumerate(pick[k * 20:(k + 1) * 20]):
                key = f"P{k + 1}-{j + 1:02d}"
                f.write(render_pair(r, key) + "\n")
                keys.append({"pair": key, "id": r["id"], "type": r["meta"]["type"], "fault": r["meta"]["fault"]})
    with open(os.path.join(d, "key.jsonl"), "w", encoding="utf-8") as f:
        for x in keys:
            f.write(json.dumps(x) + "\n")
    print("read40b:", len(pick), "pairs; type", dict(collections.Counter(x["type"] for x in keys)))


if __name__ == "__main__":
    {"stats": cmd_stats, "cands": cmd_cands, "packets": cmd_packets, "final": cmd_final,
     "read40b": cmd_read40b}[sys.argv[1]]()
