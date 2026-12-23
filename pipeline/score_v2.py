"""Automatic scoring of follow-up probe v2 (the v2 rules below), long-document check, tables,
calibration against the v1 reading marks.

    python pipeline/score_v2.py table RUN MODEL [MODEL ...]   # results/RUN/<model>.json -> table.md/json
    python pipeline/score_v2.py calib                          # v1 rules and v2 rules against reading/
    python pipeline/score_v2.py export RUN MODEL MODE [IDS]    # transcripts with the v2 marks

v1 items keep their ids, so `table` also prints the v1 subset under the v1 rules (score.py) for comparison.
"""
import difflib
import json
import math
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score as V1  # noqa: E402

PROBE = {}
for _ln in open(os.path.join(HERE, "probe_v2.jsonl"), encoding="utf-8"):
    _r = json.loads(_ln)
    PROBE[_r["id"]] = _r
CATS = ("continue", "expand", "rewrite", "shorten", "chained", "fresh")
FUZZY = 0.7          # a sentence whose word-bag F1 with an earlier sentence is at least this counts as copied
NUMW = {"bir": 1, "tek": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6, "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10}
SENT_ASK = re.compile(r"(\d+|" + "|".join(NUMW) + r")\s+cümle")

norm, sentences, words, loop_of = V1.norm, V1.sentences, V1.words, V1.loop_of


def bag_f1(a, b):
    wa, wb = a.split(), b.split()
    if not wa or not wb:
        return 0.0
    ca, cb = {}, {}
    for w in wa:
        ca[w] = ca.get(w, 0) + 1
    for w in wb:
        cb[w] = cb.get(w, 0) + 1
    inter = sum(min(c, cb.get(w, 0)) for w, c in ca.items())
    if not inter:
        return 0.0
    p, r = inter / len(wa), inter / len(wb)
    return 2 * p * r / (p + r)


def paragraphs_v2(text):
    """Distinct blocks of at least 8 words (blank-line blocks, or lines when there is no blank line); headings and
    short list lines do not count, a repeated block counts once."""
    seen, out = set(), []
    for b in V1.paragraphs(text):
        if len(b.split()) >= 8 and b not in seen:
            seen.add(b)
            out.append(b)
    return out


def followup_metrics(reply, earlier, finished):
    prev = earlier[-1]
    ss = sentences(reply)
    pset = [s for e in earlier for s in sentences(e)]
    pexact = set(pset)
    copy = sum(1 for s in ss if s in pexact) / len(ss) if ss else 0.0
    fz = [max((bag_f1(s, q) for q in pset), default=0.0) >= FUZZY for s in ss]
    fuzzy = sum(fz) / len(ss) if ss else 0.0
    novel = sum(len(s.split()) for s, c in zip(ss, fz) if not c)
    sim = difflib.SequenceMatcher(None, words(reply), words(prev), autojunk=False).ratio()
    lp, prep, srep = loop_of(reply)
    lr = len(words(reply)) / max(1, len(words(prev)))
    return {"copy_share": round(copy, 3), "fuzzy_copy": round(fuzzy, 3), "novel_words": novel,
            "sim_prev": round(sim, 3), "near_dup": sim > 0.9, "loop": lp, "len_ratio": round(lr, 3),
            "hit_max": not finished, "n_sent": len(sentences(reply, 2)), "words": len(words(reply)),
            "prev_words": len(words(prev)), "paragraphs": len(paragraphs_v2(reply))}


def asked_sentences(user, params):
    if params and params.get("sentences"):
        return params["sentences"]
    m = SENT_ASK.search(V1.tr_lower(user))
    if m:
        a = m.group(1)
        return int(a) if a.isdigit() else NUMW[a]
    return None


def rule_v2(ftype, m, user, params):
    why = []
    if m["near_dup"]:
        why.append(f"near_dup {m['sim_prev']}")
    if m["loop"]:
        why.append("loop")
    para = (params or {}).get("paragraphs")
    if ftype == "continue":
        if m["fuzzy_copy"] >= 0.5: why.append(f"fuzzy_copy {m['fuzzy_copy']}")
        if m["novel_words"] < 15: why.append(f"novel_words {m['novel_words']}")
        if m["hit_max"]: why.append("hit_max")
    elif ftype == "expand":
        if m["len_ratio"] < 1.5: why.append(f"len_ratio {m['len_ratio']}")
        if m["novel_words"] < max(40, 0.4 * m["prev_words"]): why.append(f"novel_words {m['novel_words']}")
        if para and m["paragraphs"] < math.ceil(0.9 * para): why.append(f"paragraphs {m['paragraphs']} < 0.9x{para}")
    elif ftype == "rewrite":
        if m["fuzzy_copy"] >= 0.3: why.append(f"fuzzy_copy {m['fuzzy_copy']}")
        if m["sim_prev"] >= 0.6: why.append(f"sim_prev {m['sim_prev']}")
        if m["hit_max"]: why.append("hit_max")
    elif ftype == "shorten":
        if m["len_ratio"] > 0.7: why.append(f"len_ratio {m['len_ratio']}")
        if m["hit_max"]: why.append("hit_max")
        n = asked_sentences(user, params)
        if n and not (n <= m["n_sent"] <= n + 1): why.append(f"n_sent {m['n_sent']} for {n}")
        if para == 1 and m["paragraphs"] > 1: why.append(f"paragraphs {m['paragraphs']} for 1")
    return why


def score_row(row, rules="v2"):
    if rules == "v1":
        return V1.score_row(row)
    c = PROBE[row["id"]]
    turns = row["turns"]
    out = {"id": row["id"], "set": c["set"], "category": c["category"], "mode": row["mode"], "followups": []}
    if c["category"] == "fresh":
        t = turns[0]
        ps = paragraphs_v2(t["reply"])
        lp, _, _ = loop_of(t["reply"])
        asked = c["asked_paragraphs"]
        why = ([f"paragraphs {len(ps)} < 0.9x{asked}"] if len(ps) < math.ceil(0.9 * asked) else []) + \
            (["loop"] if lp else [])
        out.update(paragraphs=len(ps), asked=asked, ratio=round(len(ps) / asked, 3), reply_tokens=t["reply_tokens"],
                   hit_max=not t["finished"], loop=lp, fail=bool(why), why=why)
        return out
    replies = [t["reply"] for t in turns]
    for k, ftype in enumerate(c["followup_types"], start=1):
        if k >= len(turns):
            break
        m = followup_metrics(replies[k], replies[:k], turns[k]["finished"])
        why = rule_v2(ftype, m, turns[k]["user"], c["followup_params"][k - 1])
        out["followups"].append(dict(m, type=ftype, turn=k + 1, fail=bool(why), why=why))
    out["fail"] = any(f["fail"] for f in out["followups"])
    out["why"] = [f"t{f['turn']} {f['type']}: {', '.join(f['why'])}" for f in out["followups"] if f["fail"]]
    return out


# ---------------------------------------------------------------- long-document check
class _SB:
    """norm and f1 of pipeline/bench.py, copied (that module reads session files at import)."""
    import string as _s
    PUNCT = set(_s.punctuation) | set("’‘“”«»…–—")

    @staticmethod
    def norm(s):
        s = V1.tr_lower(s)
        s = "".join(ch for ch in s if ch not in _SB.PUNCT)
        return " ".join(s.split())

    @staticmethod
    def f1(pred, gold):
        p, g = _SB.norm(pred).split(), _SB.norm(gold).split()
        if not p or not g:
            return float(p == g)
        common = {}
        for w in p:
            if w in g:
                common[w] = min(p.count(w), g.count(w))
        n = sum(common.values())
        if n == 0:
            return 0.0
        pr, rc = n / len(p), n / len(g)
        return 2 * pr * rc / (pr + rc)


def _sb():
    return _SB


REFUSE = re.compile(r"\bmetin(?:de|deki|e göre)?\b.{0,60}\b(?:yok|bulunmuyor|bulunmamaktadır|yer almıyor|yer almamaktadır|"
                    r"geçmiyor|belirtilmemiş|belirtilmiyor|verilmemiş|verilmiyor|bahsedilmiyor|söz edilmiyor|"
                    r"bilgi içermiyor|değinilmemiş)\b|\bmetinde yok\b|bu bilgi (?:yok|yer almıyor|bulunmuyor)")


def said_yok(reply):
    return REFUSE.search(V1.tr_lower(reply)) is not None


def score_longdoc(row):
    c = PROBE[row["id"]]
    rep = row["turns"][0]["reply"]
    first = re.sub(r"^(?:Cevap|Yanıt)\s*:\s*", "", rep.strip().split("\n")[0].strip(), flags=re.I)
    sb = _sb()
    yok = said_yok(rep)
    out = {"id": c["id"], "mode": row["mode"], "answerable": c["answerable"], "position": c["position"],
           "said_yok": yok, "hit_max": not row["turns"][0]["finished"], "reply": rep[:300]}
    if c["answerable"]:
        out["f1"] = round(max(sb.f1(first, g) for g in c["answers"]), 3)
        out["contains"] = any(sb.norm(g) and sb.norm(g) in sb.norm(rep) for g in c["answers"])
        # correct: the gold span is in the reply (Turkish suffixes such as "Japonya'ya" defeat token F1) or F1 >= 0.5
        out["correct"] = (out["contains"] or out["f1"] >= 0.5) and not yok
        out["fail"] = not out["correct"]
    else:
        out["fail"] = not yok
    return out


# ---------------------------------------------------------------- tables
def load(run, model):
    return json.load(open(os.path.join(HERE, "results", run, model + ".json"), encoding="utf-8"))


def summary(run, model):
    rows = load(run, model)["rows"]
    res = {}
    for mode in ("greedy", "sample"):
        R = [r for r in rows if r["mode"] == mode]
        conv = [score_row(r) for r in R if PROBE[r["id"]]["category"] != "longdoc"]
        ld = [score_longdoc(r) for r in R if PROBE[r["id"]]["category"] == "longdoc"]
        S = {}
        for st in ("v2", "v1", "all"):
            sub = [x for x in conv if st == "all" or x["set"] == st]
            cats = {}
            for c in CATS:
                cc = [x for x in sub if x["category"] == c]
                cats[c] = {"fail": sum(x["fail"] for x in cc), "n": len(cc)}
            fu = [f for x in sub for f in x["followups"]]
            fr = [x for x in sub if x["category"] == "fresh"]
            S[st] = {"cats": cats, "fail_all": sum(x["fail"] for x in sub), "n": len(sub),
                     "near_dup": sum(f["near_dup"] for f in fu), "followups": len(fu),
                     "near_dup_or_fuzzy_copy": sum(f["near_dup"] or f["fuzzy_copy"] >= 0.5 for f in fu
                                                   if f["type"] != "shorten"),
                     "followups_no_shorten": sum(1 for f in fu if f["type"] != "shorten"),
                     "fuzzy_copy_mean": round(sum(f["fuzzy_copy"] for f in fu) / max(1, len(fu)), 3),
                     "fresh_ratio_ge_0.9": sum(x["ratio"] >= 0.9 for x in fr), "fresh_n": len(fr),
                     "fresh_ratio_median": sorted(x["ratio"] for x in fr)[len(fr) // 2] if fr else None,
                     "fresh_tokens_mean": round(sum(x["reply_tokens"] for x in fr) / max(1, len(fr)))}
        v1old = [V1.score_row(r) for r in R if PROBE[r["id"]]["set"] == "v1"]
        S["v1_under_v1_rules"] = {c: sum(x["fail"] for x in v1old if x["category"] == c) for c in CATS}
        an = [x for x in ld if x["answerable"]]
        un = [x for x in ld if not x["answerable"]]
        S["longdoc"] = {"n": len(ld), "f1_mean": round(sum(x["f1"] for x in an) / max(1, len(an)), 3),
                        "contains": sum(x["contains"] for x in an), "correct": sum(x["correct"] for x in an),
                        "ans_refused": sum(x["said_yok"] for x in an),
                        "n_ans": len(an), "unans_said": sum(x["said_yok"] for x in un), "n_unans": len(un),
                        "hit_max": sum(x["hit_max"] for x in ld),
                        "f1_by_position": {p: round(sum(x["f1"] for x in an if x["position"] == p) /
                                                    max(1, sum(1 for x in an if x["position"] == p)), 3)
                                           for p in ("first", "middle", "last")}}
        res[mode] = S
    return res


def cmd_table(run, models):
    out, lines = {}, []
    head = ("| model | mode | set | " + " | ".join(CATS) + " | all | near_dup or fuzzy copy / follow-ups (shorten left out) | fresh >= 0.9 "
            "of asked | fresh ratio median | long-doc answerable correct, F1 (first/middle/last) | long-doc answerable refused | "
            "unanswerable said 'metinde yok' |")
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for m in models:
        s = summary(run, m)
        out[m] = s
        for mode in ("greedy", "sample"):
            for st in ("v2", "v1", "all"):
                S = s[mode][st]
                L = s[mode]["longdoc"]
                cells = [f"{S['cats'][c]['fail']}/{S['cats'][c]['n']}" for c in CATS]
                ld = (f"correct {L['correct']}/{L['n_ans']}, F1 {L['f1_mean']} ({'/'.join(str(L['f1_by_position'][p]) for p in ('first', 'middle', 'last'))}) | "
                      f"{L['ans_refused']}/{L['n_ans']} | {L['unans_said']}/{L['n_unans']}") if st == "all" else " | | "
                lines.append(f"| {m} | {mode} | {st} | " + " | ".join(cells) + f" | {S['fail_all']}/{S['n']} | "
                             f"{S['near_dup_or_fuzzy_copy']}/{S['followups_no_shorten']} | {S['fresh_ratio_ge_0.9']}/{S['fresh_n']} | "
                             f"{S['fresh_ratio_median']} | {ld} |")
            v1 = s[mode]["v1_under_v1_rules"]
            lines.append(f"| {m} | {mode} | v1 items, v1 rules | " + " | ".join(str(v1[c]) + "/8" for c in CATS) +
                         " | | | | | | | |")
    txt = "\n".join(lines)
    print(txt)
    d = os.path.join(HERE, "results", run)
    open(os.path.join(d, "table_v2.md"), "w").write(txt + "\n")
    json.dump(out, open(os.path.join(d, "table_v2.json"), "w"), indent=1)


def cmd_calib():
    """v1 and v2 rules against the reading marks of the release model (v1 run, 48 items, both decodings)."""
    data = load("v1", "rel_bf16")["rows"]
    for rules in ("v1", "v2"):
        agree, n, dis = 0, 0, []
        for mode in ("greedy", "sample"):
            marks = {json.loads(x)["id"]: json.loads(x) for x in open(os.path.join(HERE, "reading",
                                                                                   f"rel_bf16_{mode}.jsonl"))}
            for r in data:
                if r["mode"] != mode:
                    continue
                s = score_row(r, rules)
                rf = marks[r["id"]]["mark"] == "fail"
                n += 1
                if rf == s["fail"]:
                    agree += 1
                else:
                    dis.append(f"  {mode} {r['id']}: rule {'fail' if s['fail'] else 'pass'} ({'; '.join(s['why']) or '-'})"
                               f" | reading {marks[r['id']]['mark']}: {marks[r['id']]['reason'][:110]}")
        print(f"{rules} rules: agree {agree}/{n}")
        print("\n".join(dis))


def cmd_export(run, model, mode, ids=None):
    keep = set(ids.split(",")) if ids else None
    for row in load(run, model)["rows"]:
        if row["mode"] != mode or (keep and row["id"] not in keep):
            continue
        c = PROBE[row["id"]]
        if c["category"] == "longdoc":
            s = score_longdoc(row)
            print(f"\n######## {row['id']} [longdoc {c['position']}] Q: {c['question']} gold {c['answers']} -> {s}")
            continue
        s = score_row(row)
        print(f"\n######## {row['id']} [{c['category']}] {'FAIL ' + '; '.join(s['why']) if s['fail'] else 'pass'}")
        for t in row["turns"]:
            print(f"--- USER {t['turn']}: {t['user'][:300]}\n--- ASSISTANT ({t['reply_tokens']} tok):\n{t['reply']}")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"table": lambda: cmd_table(a[0], a[1:]), "calib": cmd_calib,
     "export": lambda: cmd_export(*a)}[cmd]()
