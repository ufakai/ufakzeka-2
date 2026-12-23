"""Self-contrast pairs of dpo_self_v1, on a CPU server ($WORK/dpo_self), from the
self rollout shards of safety_blend (rollouts/p<i>of<n>_t<k>.jsonl.gz, selfroll.py):

    cd $WORK/dpo_self && ../venv/bin/python pairs_self.py

Both sides are safety_blend's own replies to the same prompt (its own history). Follow-up turns (a/b rows, turn >= 1):
chosen = a reply passing the probe v2 rules for its type (scored in the job), finished, no repeated sentence, plain
Turkish text, a continuation with at most 20% copied sentences; when several pass, the one nearest the median length of
the passing replies, taken from the replies at T <= 0.9 when any pass. Rejected = a reply failing as a copy, a loop or token cap, too little new text or not shorter
(a count miss alone is not used), with a clear margin: lengthen rejected grown < 1.3x unless it copies or loops;
rewrite rejected at least 0.3 more copied sentences or 0.25 more similarity to the previous reply than the chosen;
shorten rejected at least 1.4x the chosen's words; continue chosen with at least max(40, 3x) the rejected's new words.
At most 2 pairs per prompt (greedy failure first, then a different failure mode). Long-form slice (c rows): chosen
passes the probe's fresh rule (>= 90% of the asked paragraphs, no loop, finished) with no repeated sentence or
paragraph; rejected = finished with under 60% of the asked paragraphs, or a loop; one pair per prompt, at most
C_PER_N per asked count (cap C_CAP). Anchors: every r2f pair at 1x (train and val as in the r2f pack).
Split: val for about 2% of the conversations (hash of the conversation id). Outputs pairs_self.jsonl,
report_pairs.json, read_pairs.jsonl (50 follow-up + 10 long-form random pairs), read_mismatch.jsonl (100 random
follow-up turns that produced a pair, with the own history)."""
from __future__ import annotations

import collections
import glob
import gzip
import hashlib
import json
import math
import os
import random
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ANCHORS = "./dpo_fu/r2f_pairs.jsonl"
ANCHOR_META = "./work/src/pack/dpo_pack_r2f"
MODES = ("copy", "loop_or_cap", "too_little_new", "not_shorter", "count_miss")
FTYPE = {"continue": "continue", "lengthen": "expand", "rewrite": "rewrite", "shorten": "shorten",
         "question": "question"}
C_PER_N, C_CAP = 50, 800
VAL_SHARE = 0.02
FOREIGN = re.compile(r"[\u0400-\u04FF\u0590-\u06FF\u0900-\u0DFF\u3040-\u30FF\u3400-\u9FFF\uAC00-\uD7AF]")


def h(*p):
    return int(hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:12], 16)


def read(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                yield json.loads(ln)


def mode_of(reason, ftype):
    k = reason.split()[0]
    if k in ("near_dup", "fuzzy_copy", "sim_prev"):
        return "copy"
    if k in ("loop", "hit_max"):
        return "loop_or_cap"
    if k == "novel_words" or (k == "len_ratio" and ftype in ("continue", "expand")):
        return "too_little_new"
    if k in ("paragraphs", "n_sent"):
        return "count_miss"
    if k == "len_ratio" and ftype == "shorten":
        return "not_shorter"
    return "other:" + k


def plain(t):
    return bool(t) and "<|" not in t and not FOREIGN.search(t)


def q(xs):
    xs = sorted(xs)
    if not xs:
        return None
    f = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return {"n": len(xs), "p10": f(0.1), "p50": f(0.5), "p90": f(0.9), "mean": round(sum(xs) / len(xs), 1)}


def cool(cands):
    """Chosen candidates at temperature <= 0.9 when any exist (a T 1.0 reply only when nothing cooler passes): the
    first build took 1,742 of 7,758 follow-up chosen replies from T 1.0 while 3,547 rejected were greedy, a
    temperature imbalance that could teach the sampled style rather than the follow-up behaviour."""
    c = [s for s in cands if s["temp"] <= 0.9]
    return c or cands


def margin_ok(ftype, ch, rj, modes):
    mc, mr = ch["metrics"], rj["metrics"]
    hard = "loop_or_cap" in modes
    if ftype == "expand":
        return hard or "copy" in modes or mr["len_ratio"] < 1.3
    if ftype == "rewrite":
        return hard or (mr["fuzzy_copy"] - mc["fuzzy_copy"] >= 0.3) or (mr["sim_prev"] - mc["sim_prev"] >= 0.25)
    if ftype == "shorten":
        return hard or "copy" in modes or mr["words"] >= 1.4 * mc["words"]
    if ftype == "continue":
        return hard or "copy" in modes or mc["novel_words"] >= max(40, 3 * mr["novel_words"])
    if ftype == "question":
        return True
    return False


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "rollouts", "p*_t*.jsonl.gz"))):
        rows.extend(read(p))
    rep = {"rows": len(rows), "shards": len(glob.glob(os.path.join(HERE, "rollouts", "p*_t*.jsonl.gz")))}
    stops = collections.Counter(f"{r['family']}:t{r['turn']}:{r['stop'] or '-'}" for r in rows)
    rep["stops"] = dict(sorted(stops.items()))
    st = collections.defaultdict(collections.Counter)
    pairs, kept_turns, lens = [], [], collections.defaultdict(lambda: {"chosen": [], "rejected": []})
    cstat = collections.defaultdict(collections.Counter)
    ccand = collections.defaultdict(list)
    for r in rows:
        ss = r["samples"]
        if not ss:
            continue
        for k, x in enumerate(ss):
            x.setdefault("idx", k)          # turn-0 files of the first launch carry seeds, not indices
        if r["family"] == "fu_c_long":
            n = r["samples"][0]["metrics"]["asked"]
            cs = cstat[n]
            cs["prompts"] += 1
            cs["samples"] += len(ss)
            ok = [s for s in ss if not s["why"] and not s["metrics"]["dup_sent"] and
                  s["metrics"]["blocks"] == s["metrics"]["paragraphs"] and plain(s["text"])]
            cs["samples_pass_rule"] += sum(1 for s in ss if not s["why"])
            cs["samples_pass_clean"] += len(ok)
            cs["greedy_pass"] += int(not ss[0]["why"])
            bad = [s for s in ss if s["text"] and ((s["finished"] and s["metrics"]["paragraphs"] < 0.6 * n) or
                                                   s["metrics"]["loop"])]
            cs["prompts_with_pass"] += int(bool(ok))
            cs["prompts_with_short_or_loop"] += int(bool(bad))
            if ok and bad:
                med = statistics.median(s["metrics"]["words"] for s in ok)
                ch = min(cool(ok), key=lambda s: (abs(s["metrics"]["words"] - med), ss.index(s)))
                rj = sorted(bad, key=lambda s: (s["temp"] != 0.0, ss.index(s)))[0]
                ccand[n].append((r, ch, rj))
            continue
        if r["turn"] == 0:
            continue
        move = r["move"]
        ftype = FTYPE[move]
        s_ = st[f"{r['family']}:{move}"]
        s_["prompts"] += 1
        s_["samples"] += len(ss)
        for s in ss:
            s_["sample_pass" if not s["why"] else "sample_fail"] += 1
            for m in sorted({mode_of(w, ftype) for w in s["why"]}):
                s_["sample_mode:" + m] += 1
        P = [s for s in ss if not s["why"] and not s["metrics"].get("dup_sent") and plain(s["text"]) and
             not (ftype == "continue" and s["metrics"]["fuzzy_copy"] > 0.2)]
        F = []
        for s in ss:
            if not s["why"] or not s["text"]:
                continue
            modes = sorted({mode_of(w, ftype) for w in s["why"]}, key=lambda m: MODES.index(m) if m in MODES else 9)
            if ftype == "question":
                modes = [m for m in modes if m in ("copy", "loop_or_cap")]
            if not any(m in ("copy", "loop_or_cap", "too_little_new", "not_shorter") for m in modes):
                continue
            F.append((s, modes))
        s_["prompts_with_pass"] += int(bool(P))
        s_["prompts_with_fail"] += int(bool(F))
        if not P or not F:
            continue
        med = statistics.median(s["metrics"]["words"] for s in P)
        ch = min(cool(P), key=lambda s: (abs(s["metrics"]["words"] - med), ss.index(s)))
        good = [(s, m) for s, m in F if margin_ok(ftype, ch, s, m)]
        s_["weak_margin_dropped"] += len(F) - len(good)
        if not good:
            continue
        good.sort(key=lambda x: (x[0]["temp"] != 0.0, ss.index(x[0])))
        take = [good[0]]
        rest = [x for x in good[1:] if x[0]["text"] != good[0][0]["text"]]
        other = [x for x in rest if x[1][0] != good[0][1][0]]
        if other or rest:
            take.append((other or rest)[0])
        kept_turns.append(r)
        for rj, modes in take:
            s_["pairs"] += 1
            s_["primary:" + modes[0]] += 1
            for m in modes:
                s_["mode:" + m] += 1
            lens[move]["chosen"].append(ch["metrics"]["words"])
            lens[move]["rejected"].append(rj["metrics"]["words"])
            pairs.append({"id": f"dself:{r['id']}:t{r['turn']}:{rj['idx']}", "category": "self_" + move,
                          "split": None, "prompt_text": r["prompt_text"], "chosen_text": ch["text"],
                          "rejected_text": rj["text"], "verifier": "probe_v2_rules_self",
                          "meta": {"family": r["family"], "move": move, "turn": r["turn"], "conv": r["id"],
                                   "modes": modes, "why": rj["why"], "chosen_temp": ch["temp"],
                                   "rejected_temp": rj["temp"], "rejected_finished": rj["finished"],
                                   "chosen_words": ch["metrics"]["words"], "rejected_words": rj["metrics"]["words"],
                                   "chosen_metrics": ch["metrics"], "rejected_metrics": rj["metrics"]}})
    # long-form slice: spread over the asked counts
    cpairs = []
    for n in sorted(ccand):
        lst = sorted(ccand[n], key=lambda x: h("dself_c", x[0]["id"]))[:C_PER_N]
        for r, ch, rj in lst:
            cpairs.append({"id": f"dself:{r['id']}:t0:{rj['idx']}", "category": "self_long", "split": None,
                           "prompt_text": r["prompt_text"], "chosen_text": ch["text"], "rejected_text": rj["text"],
                           "verifier": "probe_fresh_rule_self",
                           "meta": {"family": "fu_c_long", "move": "fresh", "turn": 0, "conv": r["id"], "asked": n,
                                    "chosen_paragraphs": ch["metrics"]["paragraphs"],
                                    "rejected_paragraphs": rj["metrics"]["paragraphs"], "rejected_loop": rj["metrics"]["loop"],
                                    "chosen_temp": ch["temp"], "rejected_temp": rj["temp"],
                                    "chosen_words": ch["metrics"]["words"], "rejected_words": rj["metrics"]["words"]}})
            lens["fresh"]["chosen"].append(ch["metrics"]["words"])
            lens["fresh"]["rejected"].append(rj["metrics"]["words"])
    cpairs = cpairs[:C_CAP]
    rep["longform"] = {"per_asked": {str(n): dict(v) for n, v in sorted(cstat.items())},
                       "candidates_per_asked": {str(n): len(v) for n, v in sorted(ccand.items())},
                       "pairs": len(cpairs)}
    pairs += cpairs
    for p in pairs:
        p["split"] = "val" if h("dself_val", p["meta"]["conv"]) % 10000 < VAL_SHARE * 10000 else "train"
    fu = [p for p in pairs if p["category"] != "self_long"]
    rep["followup"] = {k: dict(v) for k, v in sorted(st.items())}
    rep["pairs_new"] = {"followup": len(fu), "longform": len(cpairs),
                        "by_category": dict(collections.Counter(p["category"] for p in pairs)),
                        "by_category_split": dict(collections.Counter(f"{p['category']}:{p['split']}" for p in pairs)),
                        "primary_mode": dict(collections.Counter(f"{p['category']}:{p['meta']['modes'][0]}" for p in fu)),
                        "mode_any": dict(collections.Counter(m for p in fu for m in p["meta"]["modes"])),
                        "chosen_greedy": sum(1 for p in pairs if p["meta"]["chosen_temp"] == 0.0),
                        "rejected_greedy": sum(1 for p in pairs if p["meta"]["rejected_temp"] == 0.0)}
    rep["lengths_words"] = {k: {"chosen": q(v["chosen"]), "rejected": q(v["rejected"])} for k, v in lens.items()}
    rep["stop_rule"] = {"followup_pairs": len(fu), "threshold": 3000, "pass": len(fu) >= 3000,
                        "longform_pairs": len(cpairs)}
    ids = {}
    for sp in ("train", "val"):
        for mf in glob.glob(os.path.join(ANCHOR_META, f"{sp}-*.meta.jsonl")):
            for ln in open(mf, encoding="utf-8"):
                ids[json.loads(ln)["id"]] = sp
    anchors = []
    for ln in open(ANCHORS, encoding="utf-8"):
        r = json.loads(ln)
        if r["id"] in ids:
            if r["split"] != ids[r["id"]]:
                raise SystemExit(f"anchor {r['id']} split differs")
            anchors.append(r)
    if len(anchors) != len(ids):
        raise SystemExit(f"anchors found {len(anchors)} of {len(ids)}")
    rep["anchors"] = dict(collections.Counter(r["split"] for r in anchors))
    out = os.path.join(HERE, "pairs_self.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for r in anchors + pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(out + ".tmp", out)
    rng = random.Random("dself_read")
    sample = rng.sample(fu, min(50, len(fu))) + rng.sample(cpairs, min(10, len(cpairs)))
    with open(os.path.join(HERE, "read_pairs.jsonl"), "w", encoding="utf-8") as f:
        for p in sample:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(HERE, "read_mismatch.jsonl"), "w", encoding="utf-8") as f:
        for r in rng.sample(kept_turns, min(100, len(kept_turns))):
            f.write(json.dumps({"id": f"{r['id']}:t{r['turn']}", "move": r["move"], "messages": r["messages"]},
                               ensure_ascii=False) + "\n")
    rep["out"] = {"rows": len(anchors) + len(pairs), "file": out}
    json.dump(rep, open(os.path.join(HERE, "report_pairs.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    print("SELF PAIRS DONE")


if __name__ == "__main__":
    main()
