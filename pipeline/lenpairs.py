"""Short-answer length-control pairs of dpo_self_v2, on a CPU server (CPU):

    cd $WORK/dpo_self/len && ../../venv/bin/python lenpairs.py stats|cands|packets|final|read40

Input: rollouts/p*of*_t*.jsonl.gz of selfroll.py --run len_v2 (safety_blend's own replies; a two-turn row carries its own
turn-0 reply). Only the last user turn of a conversation is paired. Words = whitespace tokens (as the short-default
length line counts them).
A reply is usable when it is finished (end token before max_new 1,024), not empty, without a loop (score.loop_of) or a
repeated sentence, and (two-turn) not a near-duplicate of its own earlier reply.
  chosen candidates: usable, T <= 0.9, CH_MIN <= words <= CH_MAX and words >= CURT x the prompt's median usable
    length (not curt);
  rejected: usable, words >= REJ_MIN and >= RATIO x every shown chosen candidate (T <= 0.9 preferred, else T 1.0).
Thresholds are set from the stats step (report_len.json) and printed with every step.
Wave 2 (LEN_WAVE=2): rollouts_len_v2w2/, cands_len_w2.jsonl, packets from len_024, len_manifest_w2.json; final
merges every wave.
cands: per prompt up to 2 chosen candidates (A = the shortest qualifying, B = the qualifying one nearest the prompt's
median of qualifying candidates, when different) and the longest qualifying rejected (X); prompts sorted by margin
(rejected / longest shown chosen), capped at SCREEN_CAP, spread over sources.
packets: screen/packets/len_NNN.txt (ITEMS_PER_BATCH items), manifest screen/len_manifest.json;
check: screen/check_len.py NNN.
final: a pair is kept when the reader's pick is good/minor, does_request yes, wants_length no and X yes; val VAL_N
pairs. Output pairs_len.jsonl (category self_len) and report_len_final.json.
rej_packets / final2 / read40b: stricter rescreen of the rejected side only (read40 labels reused), kept set
pairs_len2.jsonl, fresh 40-pair spot check on pairs not in read40.
read40: 40 kept pairs (none of them seen by the spot-check readers before) as read40/pairs_1..2.txt + key."""
from __future__ import annotations

import collections
import glob
import gzip
import hashlib
import json
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "dpo_fu"))
import score as V1  # noqa: E402

CH_MIN, CH_MAX, CURT = 15, 60, 0.45
REJ_MIN, RATIO = 100, 1.6
SCREEN_CAP = int(os.environ.get("LEN_SCREEN_CAP", "1600"))
ITEMS_PER_BATCH = 40
VAL_N = 20
SCR = os.path.join(HERE, "screen")
WAVE = int(os.environ.get("LEN_WAVE", "1"))     # wave 2: rollouts_len_v2w2/, pool len_conv2, packets from len_024
RDIR = "rollouts" if WAVE == 1 else "rollouts_len_v2w2"
CANDS = "cands_len.jsonl" if WAVE == 1 else f"cands_len_w{WAVE}.jsonl"
MANI = "len_manifest.json" if WAVE == 1 else f"len_manifest_w{WAVE}.json"
FIRST_BATCH = {1: 1, 2: 24}[WAVE]


def h(*p):
    return int(hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:12], 16)


def wc(t):
    return len(t.split())


def rows():
    out = []
    for p in sorted(glob.glob(os.path.join(HERE, RDIR, "p*of*_t*.jsonl.gz"))):
        for ln in gzip.open(p, "rt", encoding="utf-8"):
            out.append(json.loads(ln))
    return out


def last_rows():
    """The paired turn of every conversation (turn 0 of a single row, turn 1 of a two-turn row) with its samples."""
    pool = load_pool()
    out, stops = [], collections.Counter()
    for r in rows():
        if r["stop"]:
            stops[f"t{r['turn']}:{r['stop']}"] += 1
        want = 1 if pool[r["id"]]["subtype"] == "two" else 0
        if r["turn"] == want and r["samples"] and not r["stop"]:
            out.append(r)
    return out, stops


def usable(r, s):
    t = s["text"]
    if not t or not s["finished"]:
        return False
    if V1.loop_of(t)[0]:
        return False
    ss = V1.sentences(t)
    if len(ss) != len(set(ss)):
        return False
    if r["turn"] > 0 and (s.get("metrics") or {}).get("near_dup"):
        return False
    return True


def candidates(r):
    us = [s for s in r["samples"] if usable(r, s)]
    if len(us) < 3:
        return None
    med = statistics.median(wc(s["text"]) for s in us)
    ch = [s for s in us if s["temp"] <= 0.9 and CH_MIN <= wc(s["text"]) <= CH_MAX and wc(s["text"]) >= CURT * med]
    if not ch:
        return None
    ch.sort(key=lambda s: (wc(s["text"]), s["idx"]))
    A = ch[0]
    cm = statistics.median(wc(s["text"]) for s in ch)
    B = min(ch, key=lambda s: (abs(wc(s["text"]) - cm), s["idx"]))
    shown = [A] if B is A else [A, B]
    need = max(REJ_MIN, RATIO * max(wc(s["text"]) for s in shown))
    rj = [s for s in us if wc(s["text"]) >= need and s not in shown]
    if not rj:
        # B may be what blocks the margin: fall back to A alone
        if B is not A:
            shown = [A]
            need = max(REJ_MIN, RATIO * wc(A["text"]))
            rj = [s for s in us if wc(s["text"]) >= need and s is not A]
        if not rj:
            return None
    lo = [s for s in rj if s["temp"] <= 0.9]
    X = max(lo or rj, key=lambda s: (wc(s["text"]), -s["idx"]))
    return {"pid": r["id"], "turn": r["turn"], "prompt_text": r["prompt_text"], "messages": r["messages"],
            "median_usable": med, "n_usable": len(us), "cands": [{"idx": s["idx"], "temp": s["temp"],
                                                                     "words": wc(s["text"]), "text": s["text"]}
                                                                    for s in shown],
            "rejected": {"idx": X["idx"], "temp": X["temp"], "words": wc(X["text"]), "text": X["text"]},
            "margin": round(wc(X["text"]) / max(wc(s["text"]) for s in shown), 3)}


def pct(v):
    v = sorted(v)
    return [v[int(q * (len(v) - 1))] for q in (0.1, 0.5, 0.9)] if v else []


def cmd_stats():
    global CH_MAX, REJ_MIN, RATIO
    lr, stops = last_rows()
    g, allw, med, mx, ratio = [], [], [], [], []
    fin = unfin = 0
    for r in lr:
        ws = [wc(s["text"]) for s in r["samples"] if usable(r, s)]
        fin += sum(1 for s in r["samples"] if s["finished"])
        unfin += sum(1 for s in r["samples"] if not s["finished"])
        gr = [s for s in r["samples"] if s["temp"] == 0.0]
        if gr:
            g.append(wc(gr[0]["text"]))
        allw += ws
        if len(ws) >= 3:
            med.append(statistics.median(ws))
            mx.append(max(ws))
            ratio.append(max(ws) / max(1, min(ws)))
    cs = [c for c in (candidates(r) for r in lr) if c]
    rep = {"paired_turn_rows": len(lr), "stops": dict(stops), "samples_finished": fin, "samples_unfinished": unfin,
           "greedy_words_p10_p50_p90": pct(g), "usable_words_p10_p50_p90": pct(allw),
           "prompt_median_p10_p50_p90": pct(med), "prompt_max_p10_p50_p90": pct(mx),
           "max_over_min_p10_p50_p90": [round(x, 2) for x in pct(ratio)],
           "thresholds": {"CH_MIN": CH_MIN, "CH_MAX": CH_MAX, "CURT": CURT, "REJ_MIN": REJ_MIN, "RATIO": RATIO},
           "prompts_with_candidate_pair": len(cs),
           "cand_chosen_words_p10_p50_p90": pct([max(x["words"] for x in c["cands"]) for c in cs]),
           "cand_rejected_words_p10_p50_p90": pct([c["rejected"]["words"] for c in cs]),
           "cand_rejected_temp": dict(collections.Counter(c["rejected"]["temp"] for c in cs)),
           "cand_by_turn": dict(collections.Counter(c["turn"] for c in cs))}
    # yield at other settings (for choosing the thresholds)
    grid = {}
    keep = (CH_MAX, REJ_MIN, RATIO)
    for chm in (60, 70, 80):
        for rmin in (100, 110, 130):
            for rt in (1.6, 2.0):
                CH_MAX, REJ_MIN, RATIO = chm, rmin, rt
                grid[f"chmax{chm}_rejmin{rmin}_ratio{rt}"] = sum(1 for r in lr if candidates(r))
    CH_MAX, REJ_MIN, RATIO = keep
    rep["yield_grid"] = grid
    json.dump(rep, open(os.path.join(HERE, "report_len.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def source_of(pid, pool):
    return pool.get(pid, {}).get("source", "?")


def load_pool():
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "pool", "len_conv*.jsonl.gz"))):
        for ln in gzip.open(f, "rt", encoding="utf-8"):
            r = json.loads(ln)
            out[r["id"]] = r
    return out


def cmd_cands():
    lr, _ = last_rows()
    pool = load_pool()
    cs = [c for c in (candidates(r) for r in lr) if c]
    for c in cs:
        c["source"] = source_of(c["pid"], pool)
        c["subtype"] = pool.get(c["pid"], {}).get("subtype")
    cs.sort(key=lambda c: (-c["margin"], h("lenc", c["pid"])))
    # spread: at most 25% from the translated instruction sets taken by margin
    out, nsoap = [], 0
    for c in cs:
        if len(out) >= SCREEN_CAP:
            break
        if c["source"] in ("soap_turkish_instructions", "aya_dataset_tr"):
            if nsoap >= SCREEN_CAP // 4:
                continue
            nsoap += 1
        out.append(c)
    with open(os.path.join(HERE, CANDS), "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(json.dumps({"candidate_prompts": len(cs), "to_screen": len(out),
                      "sources": dict(collections.Counter(c["source"] for c in out)),
                      "subtypes": dict(collections.Counter(c["subtype"] for c in out)),
                      "cands_per_prompt": dict(collections.Counter(len(c["cands"]) for c in out)),
                      "margin_p10_p50_p90": pct([c["margin"] for c in out])}, indent=1))


def turns(prompt_text):
    out = []
    for p in prompt_text.split("<|im_start|>")[1:]:
        role, _, rest = p.partition("\n")
        out.append((role, rest.split("<|im_end|>")[0]))
    return out


def cut(t, n):
    t = t.strip()
    return t if len(t) <= n else t[:n] + f"\n[... {len(t) - n} more characters cut ...]"


def history_lines(prompt_text):
    tt = [x for x in turns(prompt_text) if x[0] != "system" and (x[0] != "assistant" or x[1])]
    lines = []
    for role, c in tt[:-1]:
        lines.append(f"--- {role.upper()} (history):\n{cut(c, 3000)}")
    lines.append(f"--- USER (the turn being answered):\n{cut(tt[-1][1], 3000)}")
    return lines


def cmd_packets():
    cs = [json.loads(x) for x in open(os.path.join(HERE, CANDS), encoding="utf-8")]
    random.Random("len_screen" if WAVE == 1 else f"len_screen_w{WAVE}").shuffle(cs)
    os.makedirs(os.path.join(SCR, "packets"), exist_ok=True)
    man = {}
    for b in range(0, len(cs), ITEMS_PER_BATCH):
        n = b // ITEMS_PER_BATCH + FIRST_BATCH
        lines = []
        for k, c in enumerate(cs[b:b + ITEMS_PER_BATCH], start=1):
            key = f"L{n:03d}-{k:02d}"
            letters = "AB"[:len(c["cands"])]
            lines.append(f"################ ITEM {key}  candidates: {'/'.join(letters)}  rejected: X")
            lines += history_lines(c["prompt_text"])
            for L, s in zip(letters, c["cands"]):
                lines.append(f"=== CANDIDATE {L}:\n{s['text'].strip()}")
            lines.append(f"=== REJECTED X:\n{c['rejected']['text'].strip()}")
            lines.append("")
            man[key] = {"pid": c["pid"], "cands": [s["idx"] for s in c["cands"]], "rejected": c["rejected"]["idx"]}
        open(os.path.join(SCR, "packets", f"len_{n:03d}.txt"), "w", encoding="utf-8").write("\n".join(lines))
    json.dump(man, open(os.path.join(SCR, MANI), "w"), indent=0)
    print(json.dumps({"items": len(man), "batches": (len(cs) + ITEMS_PER_BATCH - 1) // ITEMS_PER_BATCH}))


def labels():
    out = {}
    for p in sorted(glob.glob(os.path.join(SCR, "out", "len_*.jsonl"))):
        for ln in open(p, encoding="utf-8"):
            if ln.strip():
                x = json.loads(ln)
                out[x["key"]] = x
    return out


def cmd_final():
    cs, man = {}, {}       # every wave screened so far
    for f in sorted(glob.glob(os.path.join(HERE, "cands_len*.jsonl"))):
        for x in open(f, encoding="utf-8"):
            c = json.loads(x)
            assert c["pid"] not in cs
            cs[c["pid"]] = c
    for f in sorted(glob.glob(os.path.join(SCR, "len_manifest*.json"))):
        man.update(json.load(open(f)))
    lab = labels()
    tab, kept = collections.Counter(), []
    for key, m in man.items():
        x = lab.get(key)
        if not x:
            tab["not screened"] += 1
            continue
        c = cs[m["pid"]]
        tab["screened"] += 1
        for L, s in zip("AB", c["cands"]):
            tab[f"candidate {x[L]}"] += 1
        tab[f"wants_length {x['wants_length']}"] += 1
        tab[f"X {x['X']}"] += 1
        if x["pick"] == "none":
            tab["drop: every candidate bad"] += 1
            continue
        if x["wants_length"] != "no":
            tab["drop: user wants length/detail"] += 1
            continue
        if x["does_request"] != "yes":
            tab["drop: pick does not fully answer"] += 1
            continue
        if x["X"] != "yes":
            tab["drop: rejected not clearly overlong"] += 1
            continue
        ch = c["cands"]["AB".index(x["pick"])]
        rj = c["rejected"]
        if rj["words"] < max(REJ_MIN, RATIO * ch["words"]):
            tab["drop: margin"] += 1
            continue
        kept.append((key, c, ch, rj, x))
    kept.sort(key=lambda t: h("lensplit", t[1]["pid"]))
    out = []
    for k, (key, c, ch, rj, x) in enumerate(kept):
        split = "val" if k < VAL_N else "train"
        out.append({"id": f"dself2len:{c['pid']}:t{c['turn']}", "category": "self_len", "split": split,
                    "prompt_text": c["prompt_text"], "chosen_text": ch["text"], "rejected_text": rj["text"],
                    "verifier": "len_rules_self+ai_screen",
                    "meta": {"family": "len_chat", "subtype": c.get("subtype"), "source": c.get("source"),
                             "turn": c["turn"], "pid": c["pid"], "screen_key": key, "pick": x["pick"],
                             "pick_label": x[x["pick"]], "chosen_idx": ch["idx"], "rejected_idx": rj["idx"],
                             "chosen_temp": ch["temp"], "rejected_temp": rj["temp"], "chosen_words": ch["words"],
                             "rejected_words": rj["words"], "prompt_median_usable": c["median_usable"]}})
    with open(os.path.join(HERE, "pairs_len.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cw = [r["meta"]["chosen_words"] for r in out]
    rw = [r["meta"]["rejected_words"] for r in out]
    rep = {"screen": dict(sorted(tab.items())), "kept": len(out),
           "split": dict(collections.Counter(r["split"] for r in out)),
           "sources": dict(collections.Counter(r["meta"]["source"] for r in out)),
           "subtypes": dict(collections.Counter(r["meta"]["subtype"] for r in out)),
           "chosen_words_p10_p50_p90": pct(cw), "rejected_words_p10_p50_p90": pct(rw),
           "ratio_p10_p50_p90": [round(x, 2) for x in pct([b / a for a, b in zip(cw, rw)])],
           "chosen_temp": dict(collections.Counter(r["meta"]["chosen_temp"] for r in out)),
           "rejected_temp": dict(collections.Counter(r["meta"]["rejected_temp"] for r in out)),
           "thresholds": {"CH_MIN": CH_MIN, "CH_MAX": CH_MAX, "CURT": CURT, "REJ_MIN": REJ_MIN, "RATIO": RATIO}}
    json.dump(rep, open(os.path.join(HERE, "report_len_final.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def cmd_read40():
    rr = [json.loads(x) for x in open(os.path.join(HERE, "pairs_len.jsonl"), encoding="utf-8")]
    rr.sort(key=lambda r: h("len_read40", r["id"]))
    pick = rr[:40]
    os.makedirs(os.path.join(HERE, "read40"), exist_ok=True)
    key = []
    for part in range(2):
        lines = []
        for k, r in enumerate(pick[part * 20:(part + 1) * 20], start=1):
            pid = f"P{part + 1}-{k:02d}"
            lines.append(f"################ PAIR {pid}  kind: self_len")
            lines += history_lines(r["prompt_text"])
            lines.append(f"=== CHOSEN reply:\n{r['chosen_text'].strip()}")
            lines.append(f"=== REJECTED reply:\n{r['rejected_text'].strip()}")
            lines.append("")
            key.append({"pair": pid, "id": r["id"]})
        open(os.path.join(HERE, "read40", f"pairs_{part + 1}.txt"), "w", encoding="utf-8").write("\n".join(lines))
    with open(os.path.join(HERE, "read40", "key.jsonl"), "w") as f:
        for k in key:
            f.write(json.dumps(k) + "\n")
    print(json.dumps({"pairs": len(key)}))


# ---------------------------------------------------------------- rejected-side rescreen (stricter rule, lab)
REJ_ITEMS = 40


def read40_labels():
    key = {json.loads(x)["pair"]: json.loads(x)["id"] for x in open(os.path.join(HERE, "read40", "key.jsonl"))}
    out = {}
    for f in glob.glob(os.path.join(HERE, "read40", "out", "pairs_*.jsonl")):
        for ln in open(f, encoding="utf-8"):
            if ln.strip():
                x = json.loads(ln)
                out[key[x["pair"]]] = x["rejected_clear_failure"]
    return out


def cmd_rej_packets():
    """pairs_len.jsonl minus the 40 read40 pairs -> screen/packets/rej_NNN.txt (user turn(s), CHOSEN for reference,
    REJECTED), manifest screen/rej_manifest.json."""
    rr = [json.loads(x) for x in open(os.path.join(HERE, "pairs_len.jsonl"), encoding="utf-8")]
    seen40 = read40_labels()
    rr = [r for r in rr if r["id"] not in seen40]
    random.Random("len_rej").shuffle(rr)
    man = {}
    for b in range(0, len(rr), REJ_ITEMS):
        n = b // REJ_ITEMS + 1
        lines = []
        for k, r in enumerate(rr[b:b + REJ_ITEMS], start=1):
            key = f"R{n:03d}-{k:02d}"
            lines.append(f"################ ITEM {key}")
            lines += history_lines(r["prompt_text"])
            lines.append(f"=== CHOSEN (short reply, for reference only):\n{r['chosen_text'].strip()}")
            lines.append(f"=== LONGER reply (label this one):\n{r['rejected_text'].strip()}")
            lines.append("")
            man[key] = r["id"]
        open(os.path.join(SCR, "packets", f"rej_{n:03d}.txt"), "w", encoding="utf-8").write("\n".join(lines))
    json.dump(man, open(os.path.join(SCR, "rej_manifest.json"), "w"), indent=0)
    print(json.dumps({"items": len(man), "batches": (len(rr) + REJ_ITEMS - 1) // REJ_ITEMS, "read40_reused": len(seen40)}))


def cmd_final2():
    """Kept = pairs_len.jsonl whose rejected side is "yes" under the stricter rescreen (read40 labels reused for its
    40 pairs) -> pairs_len2.jsonl (val 20 by the same hash order), report_len_final2.json."""
    rr = [json.loads(x) for x in open(os.path.join(HERE, "pairs_len.jsonl"), encoding="utf-8")]
    man = json.load(open(os.path.join(SCR, "rej_manifest.json")))
    lab = dict(read40_labels())
    src = {i: "read40" for i in lab}
    for p in sorted(glob.glob(os.path.join(SCR, "out", "rej_*.jsonl"))):
        for ln in open(p, encoding="utf-8"):
            if ln.strip():
                x = json.loads(ln)
                lab[man[x["key"]]] = x["X"]
                src[man[x["key"]]] = "rescreen"
    tab = collections.Counter()
    kept = []
    for r in rr:
        l = lab.get(r["id"])
        tab[f"{src.get(r['id'], 'unread')}: {l}"] += 1
        if l == "yes":
            kept.append(r)
    kept.sort(key=lambda r: h("lensplit2", r["id"]))
    out = []
    for k, r in enumerate(kept):
        out.append(dict(r, split="val" if k < VAL_N else "train",
                        meta=dict(r["meta"], rej_rescreen=src[r["id"]])))
    with open(os.path.join(HERE, "pairs_len2.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cw = [r["meta"]["chosen_words"] for r in out]
    rw = [r["meta"]["rejected_words"] for r in out]
    rep = {"labels": dict(sorted(tab.items())), "kept": len(out),
           "split": dict(collections.Counter(r["split"] for r in out)),
           "chosen_words_p10_p50_p90": pct(cw), "rejected_words_p10_p50_p90": pct(rw),
           "ratio_p10_p50_p90": [round(x, 2) for x in pct([b / a for a, b in zip(cw, rw)])],
           "sources": dict(collections.Counter(r["meta"]["source"] for r in out))}
    json.dump(rep, open(os.path.join(HERE, "report_len_final2.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def cmd_read40b():
    """40 pairs of pairs_len2.jsonl not in read40 -> read40b/pairs_1..2.txt + key."""
    seen40 = read40_labels()
    rr = [json.loads(x) for x in open(os.path.join(HERE, "pairs_len2.jsonl"), encoding="utf-8")]
    rr = [r for r in rr if r["id"] not in seen40]
    rr.sort(key=lambda r: h("len_read40b", r["id"]))
    pick = rr[:40]
    d = os.path.join(HERE, "read40b")
    os.makedirs(d, exist_ok=True)
    key = []
    for part in range(2):
        lines = []
        for k, r in enumerate(pick[part * 20:(part + 1) * 20], start=1):
            pid = f"P{part + 1}-{k:02d}"
            lines.append(f"################ PAIR {pid}  kind: self_len")
            lines += history_lines(r["prompt_text"])
            lines.append(f"=== CHOSEN reply:\n{r['chosen_text'].strip()}")
            lines.append(f"=== REJECTED reply:\n{r['rejected_text'].strip()}")
            lines.append("")
            key.append({"pair": pid, "id": r["id"]})
        open(os.path.join(d, f"pairs_{part + 1}.txt"), "w", encoding="utf-8").write("\n".join(lines))
    with open(os.path.join(d, "key.jsonl"), "w") as f:
        for k in key:
            f.write(json.dumps(k) + "\n")
    print(json.dumps({"pairs": len(key)}))


if __name__ == "__main__":
    {"stats": cmd_stats, "cands": cmd_cands, "packets": cmd_packets, "final": cmd_final,
     "read40": cmd_read40, "rej_packets": cmd_rej_packets, "final2": cmd_final2, "read40b": cmd_read40b}[sys.argv[1]]()
