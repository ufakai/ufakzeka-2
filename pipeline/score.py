"""Automatic scoring of the follow-up probe (rules fixed before the runs), tables, transcript export, reading comparison.

    python pipeline/score.py table RUN [MODEL ...]        # results/RUN/<model>.json -> table (markdown)
    python pipeline/score.py export RUN MODEL MODE        # readable transcripts with the automatic marks
    python pipeline/score.py compare RUN MODEL            # reading/<MODEL>_<mode>.jsonl against the rule
"""
import difflib
import json
import math
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = {json.loads(x)["id"]: json.loads(x) for x in open(os.path.join(HERE, "probe.jsonl"), encoding="utf-8")}
CATS = ("continue", "expand", "rewrite", "shorten", "chained", "fresh")
TWO_SENT = re.compile(r"iki cümle", re.I)


def tr_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def norm(s):
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"^\s*(?:[-•]\s+|\d+[.)]\s+)", "", s)
    s = re.sub(r"[*_#>`]", "", s)
    s = re.sub(r"\s+", " ", tr_lower(s)).strip()
    return s.strip(" .,;:!?…\"'“”")


def sentences(text, min_words=4):
    out = []
    for line in text.splitlines():
        for part in re.split(r"(?<=[.!?…])\s+", line):
            n = norm(part)
            if len(n.split()) >= min_words:
                out.append(n)
    return out


def paragraphs(text):
    t = text.strip()
    blocks = re.split(r"\n\s*\n", t) if re.search(r"\n\s*\n", t) else t.split("\n")
    return [norm(b) for b in blocks if b.strip()]


def words(text):
    return norm(text).split()


def loop_of(text):
    ps = [p for p in paragraphs(text) if len(p.split()) >= 8]
    para_rep = len(ps) - len(set(ps))
    ss = sentences(text)
    seen, rep = set(), 0
    for s in ss:
        rep += s in seen
        seen.add(s)
    return para_rep >= 1 or (rep >= 2 and rep / max(1, len(ss)) >= 0.2), para_rep, rep


def followup_metrics(reply, earlier, finished):
    prev = earlier[-1]
    ss = sentences(reply)
    pset = {s for e in earlier for s in sentences(e)}
    copy = sum(1 for s in ss if s in pset) / len(ss) if ss else 0.0
    sim = difflib.SequenceMatcher(None, words(reply), words(prev), autojunk=False).ratio()
    lp, prep, srep = loop_of(reply)
    lr = len(words(reply)) / max(1, len(words(prev)))
    return {"copy_share": round(copy, 3), "sim_prev": round(sim, 3), "near_dup": sim > 0.9, "loop": lp,
            "para_repeats": prep, "sent_repeats": srep, "len_ratio": round(lr, 3), "hit_max": not finished,
            "n_sent": len(sentences(reply, 2)), "words": len(words(reply))}


def rule(ftype, m, user):
    why = []
    if m["near_dup"]:
        why.append(f"near_dup {m['sim_prev']}")
    if m["loop"]:
        why.append("loop")
    if ftype == "continue":
        if m["copy_share"] >= 0.5: why.append(f"copy {m['copy_share']}")
        if m["hit_max"]: why.append("hit_max")
    elif ftype == "expand":
        if m["copy_share"] >= 0.8: why.append(f"copy {m['copy_share']}")
        if m["len_ratio"] < 1.2: why.append(f"len_ratio {m['len_ratio']}")
    elif ftype == "rewrite":
        if m["copy_share"] >= 0.3: why.append(f"copy {m['copy_share']}")
        if m["hit_max"]: why.append("hit_max")
    elif ftype == "shorten":
        if m["len_ratio"] > 0.7: why.append(f"len_ratio {m['len_ratio']}")
        if m["hit_max"]: why.append("hit_max")
        if TWO_SENT.search(user) and m["n_sent"] > 3: why.append(f"n_sent {m['n_sent']}")
    return why


def score_row(row):
    """Automatic result of one conversation in one decoding."""
    c = PROBE[row["id"]]
    turns = row["turns"]
    out = {"id": row["id"], "category": c["category"], "mode": row["mode"], "followups": []}
    if c["category"] == "fresh":
        t = turns[0]
        ps = [p for p in paragraphs(t["reply"]) if len(p.split()) >= 20]
        lp, _, _ = loop_of(t["reply"])
        need = math.ceil(0.75 * c["asked_paragraphs"])
        why = ([f"paragraphs {len(ps)} < {need}"] if len(ps) < need else []) + (["loop"] if lp else [])
        out.update(paragraphs=len(ps), distinct_paragraphs=len(set(ps)), asked=c["asked_paragraphs"], reply_tokens=t["reply_tokens"],
                   hit_max=not t["finished"], loop=lp, fail=bool(why), why=why)
        return out
    replies = [t["reply"] for t in turns]
    for k, ftype in enumerate(c["followup_types"], start=1):
        if k >= len(turns):
            break
        m = followup_metrics(replies[k], replies[:k], turns[k]["finished"])
        why = rule(ftype, m, turns[k]["user"])
        out["followups"].append(dict(m, type=ftype, turn=k + 1, fail=bool(why), why=why))
    out["fail"] = any(f["fail"] for f in out["followups"])
    out["why"] = [f"t{f['turn']} {f['type']}: {', '.join(f['why'])}" for f in out["followups"] if f["fail"]]
    return out


def load(run, model):
    return json.load(open(os.path.join(HERE, "results", run, model + ".json"), encoding="utf-8"))


def scored(run, model):
    return [score_row(r) for r in load(run, model)["rows"]]


def cmd_table(run, models):
    lines = []
    head = "| model | mode | " + " | ".join(CATS) + " | all | copy_share mean (follow-ups) | near_dup | loop | " \
           "fresh paras / asked | fresh paras median | fresh distinct paras | fresh tokens |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    summary = {}
    for m in models:
        S = scored(run, m)
        for mode in ("greedy", "sample"):
            R = [x for x in S if x["mode"] == mode]
            cells, tot_f, tot_n = [], 0, 0
            for c in CATS:
                rc = [x for x in R if x["category"] == c]
                f = sum(x["fail"] for x in rc)
                cells.append(f"{f}/{len(rc)}"); tot_f += f; tot_n += len(rc)
            fu = [f for x in R for f in x["followups"]]
            fr = [x for x in R if x["category"] == "fresh"]
            cs = sum(f["copy_share"] for f in fu) / max(1, len(fu))
            nd = sum(f["near_dup"] for f in fu)
            lp = sum(f["loop"] for f in fu) + sum(x["loop"] for x in fr)
            pa = (sum(x["paragraphs"] for x in fr) / max(1, len(fr)), sum(x["asked"] for x in fr) / max(1, len(fr)))
            tk = sum(x["reply_tokens"] for x in fr) / max(1, len(fr))
            pv = sorted(x["paragraphs"] for x in fr)
            med = (pv[(len(pv) - 1) // 2] + pv[len(pv) // 2]) / 2 if pv else 0
            dp = sum(x["distinct_paragraphs"] for x in fr) / max(1, len(fr))
            lines.append(f"| {m} | {mode} | " + " | ".join(cells) + f" | {tot_f}/{tot_n} | {cs:.2f} | {nd}/{len(fu)} | "
                         f"{lp} | {pa[0]:.1f} / {pa[1]:.1f} | {med:.1f} | {dp:.1f} | {tk:.0f} |")
            summary[f"{m}/{mode}"] = {"fails": dict(zip(CATS, cells)), "copy_share_mean": round(cs, 3),
                                      "near_dup": nd, "followups": len(fu), "loops": lp,
                                      "fresh_paras_mean": round(pa[0], 2), "fresh_asked_mean": round(pa[1], 2),
                                      "fresh_tokens_mean": round(tk), "fresh_paras_median": med,
                                      "fresh_distinct_paras_mean": round(dp, 2)}
    print("\n".join(lines))
    json.dump(summary, open(os.path.join(HERE, "results", run, "table.json"), "w"), indent=1)


def cmd_export(run, model, mode, blind=False):
    """blind: no automatic marks or measures (input for the reading pass)."""
    S = {x["id"]: x for x in scored(run, model) if x["mode"] == mode}
    for row in load(run, model)["rows"]:
        if row["mode"] != mode:
            continue
        s = S[row["id"]]
        if blind:
            print(f"\n######## {row['id']} [{s['category']}]")
        else:
            print(f"\n######## {row['id']} [{s['category']}] auto: {'FAIL ' + '; '.join(s['why']) if s['fail'] else 'pass'}")
        if s["category"] == "fresh" and not blind:
            print(f"(paragraphs {s['paragraphs']} of {s['asked']} asked, tokens {s['reply_tokens']}, hit_max {s['hit_max']})")
        for k, t in enumerate(row["turns"]):
            extra = ""
            if k >= 1 and k - 1 < len(s["followups"]) and not blind:
                f = s["followups"][k - 1]
                extra = f" [copy {f['copy_share']}, sim_prev {f['sim_prev']}, len_ratio {f['len_ratio']}]"
            print(f"\n--- USER {t['turn']}: {t['user']}")
            hm = ", HIT MAX" if not t["finished"] and not blind else ""
            print(f"--- ASSISTANT {t['turn']} ({t['reply_tokens']} tok{hm}){extra}:\n"
                  f"{t['reply']}")


def cmd_compare(run, model):
    out = []
    for mode in ("greedy", "sample"):
        p = os.path.join(HERE, "reading", f"{model}_{mode}.jsonl")
        if not os.path.exists(p):
            print("missing", p); continue
        marks = {json.loads(x)["id"]: json.loads(x) for x in open(p, encoding="utf-8") if x.strip()}
        S = [x for x in scored(run, model) if x["mode"] == mode]
        agree = 0
        for s in S:
            r = marks.get(s["id"])
            if r is None:
                out.append(f"{mode} {s['id']}: no reading mark"); continue
            rf = r["mark"] == "fail"
            if rf == s["fail"]:
                agree += 1
            else:
                out.append(f"{mode} {s['id']} [{s['category']}]: auto {'fail' if s['fail'] else 'pass'} "
                           f"({'; '.join(s['why']) or '-'}), reading {r['mark']}: {r['reason']}")
        rd = {c: sum(1 for s in S if s["category"] == c and marks.get(s["id"], {}).get("mark") == "fail") for c in CATS}
        print(f"{model} {mode}: agree {agree}/{len(S)}; reading fails per category {rd}")
    print("\n".join(out))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "table":
        cmd_table(a[0], a[1:])
    elif cmd == "export":
        cmd_export(a[0], a[1], a[2], len(a) > 3 and a[3] == "blind")
    elif cmd == "compare":
        cmd_compare(*a)
