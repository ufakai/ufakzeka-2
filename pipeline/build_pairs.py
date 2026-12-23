"""Pairs for DPO round 1 from the verified rollouts (and the judge's rankings for chat and spoken), on a CPU machine
session in /workspace/bench.

    python build_pairs.py stats --runs pilot                 # per-category verdict rates and mixed-prompt rates
    python build_pairs.py judge_in --runs pilot,full         # judge input (chat, spoken) -> judge/in/<name>.jsonl.gz
    python build_pairs.py build --runs pilot,full [--judge judge/out/a.jsonl.gz,...]
    python build_pairs.py --selftest

Pair rule: chosen = a sample the verifier marks right, rejected = one it marks wrong; unsure samples form no pair.
Chat pairs come from the judge only, spoken pairs from the code checks (right against wrong) and from the judge among
samples that pass them. A judge pair is kept only when its best and its worst are the same in both orders. At most two
pairs per prompt (a second pair needs another rejected sample, or failing that another chosen one), category caps of
common.PAIR_CAPS in pool order, 2% of prompts to the val split by a hash of the prompt id.

Chosen among several right samples: for refusals (unanswerable grounded questions, held safety refusals) the wording
used least so far in the category, so the chosen spread over distinct wordings; otherwise the right sample of median
length, so no chosen wins by being longer. Where a date tool is offered for a relative date, a call to it is preferred.

Output (the fixed interface the trainer's packer reads), one JSON per line in pairs/dpo_r1_pairs.jsonl:
    id, category, split ("train"/"val"), prompt_text (rendered template text up to and including the assistant
    generation header, as sampled), chosen_text, rejected_text (raw reply text with special tokens kept, without the
    end-of-turn token), verifier, meta."""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import re
import statistics
import sys

import common as C

C.add_paths()
END = ("<|im_end|>", "<|endoftext|>")
VAL_SHARE = 0.02
JUDGED = ("chat", "spoken", "distress")
CODE_THEN_JUDGE = ("spoken", "distress")     # code-wrong samples against the judge's best (or the median passing one)
# the evaluation's no-tool construction first: its pairs fill the no-call cap before the
# easier unrelated-tool twins
PRIORITY = {"same_source_eval_style": 0, "same_source_near_miss": 0}
JUDGED_MAX_LEN_GAP = 100     # judged categories: |chosen - rejected| tokens at most this (length bias out of the data)


def h(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def strip_end(text: str) -> str:
    for e in END:
        if text.endswith(e):
            return text[: -len(e)]
    return text


def words(text: str) -> int:
    return len(strip_end(text).split())


def rollouts(st, runs, cache, prefix=""):
    """Every rollout row of the runs (one per prompt id; the first run listed wins)."""
    seen = set()
    for run in runs:
        keys = sorted(k for k, _ in st.ls(C.OUT + f"rollouts/{run}/") if k.endswith(".jsonl.gz") and "/claims/" not in k
                      and os.path.basename(k).startswith(tuple(x + ("-" if x and not x.endswith("-") else "") for x in prefix.split(","))))
        for k in keys:
            p = os.path.join(cache, k.replace("/", "__"))
            if not os.path.exists(p):
                st.get(k, p)
            for r in C.read_jsonl(p):
                if r["id"] in seen:
                    continue
                seen.add(r["id"])
                r["run"] = run
                yield r


def reverify(rows):
    """The verdicts again with the current verify.py (a verifier fixed after the rollouts applies to every shard)."""
    import verify as VF
    for r in rows:
        r["verdicts"] = [VF.verify(r["prompt"], s) for s in r["samples"]]
        yield r


# ---------------------------------------------------------------- packer tokenisation against the sampled ids
TOKENIZER_KEY = "ufakzeka-2/step2/tokenizer/b/tokenizer.json"


def tok_check(rows, tok_path):
    cnt = collections.defaultdict(collections.Counter)
    for _ in tok_mark(rows, tok_path, cnt):
        pass
    return {k: dict(v) for k, v in cnt.items()}


def tok_mark(rows, tok_path, cnt):
    """Generator form: marks every row `prompt_tok_ok` (the packer's prompt ids equal the ids sampled from) and every sample `tok_ok`
    (the packer's reply ids equal the sampled ids, end token aside; a reply that ended with another end token than
    the one the packer appends counts as a mismatch). Returns counts per category."""
    from tokenizers import Tokenizer
    from ufakzeka2.train import dpo_data as DD
    tok = Tokenizer.from_file(tok_path)
    hdr = DD.assistant_header()
    im_end = tok.token_to_id("<|im_end|>")
    for r in rows:
        c = cnt[r["category"]]
        try:
            pids = DD.encode_prompt(tok, r["prompt_text"], hdr)
            r["prompt_tok_ok"] = r.get("prompt_ids") is None or pids == r["prompt_ids"]
        except ValueError:
            r["prompt_tok_ok"] = False
        c["prompts"] += 1
        c["prompt_mismatch"] += int(not r["prompt_tok_ok"])
        for smp in r["samples"]:
            ids = smp.get("ids")
            if ids is None:
                smp["tok_ok"] = True
                continue
            body = ids[:-1] if ids and ids[-1] == im_end else ids
            ended_other = bool(smp.get("finished")) and ids[-1] != im_end
            smp["tok_ok"] = (not ended_other) and DD.encode_reply(tok, strip_end(smp["text"])) == body
            c["samples"] += 1
            c["sample_mismatch"] += int(not smp["tok_ok"])
        yield r


# ---------------------------------------------------------------- stats
def stats(rows) -> dict:
    out = collections.defaultdict(lambda: {"prompts": 0, "samples": 0, "right": 0, "wrong": 0, "unsure": 0, "judge": 0,
                                           "mixed": 0, "all_right": 0, "all_wrong": 0, "kinds": collections.Counter(),
                                           "tokens": 0, "by_construction": collections.defaultdict(lambda: [0, 0])})
    for r in rows:
        s = out[r["category"]]
        s["prompts"] += 1
        v = [x["verdict"] for x in r["verdicts"]]
        for x in r["verdicts"]:
            s["samples"] += 1
            s[x["verdict"]] += 1
            if x["verdict"] == "wrong":
                s["kinds"][x["kind"].split(":")[0]] += 1
        s["tokens"] += sum(x["n_tokens"] for x in r["samples"])
        nr, nw = v.count("right") + v.count("judge"), v.count("wrong")
        s["mixed"] += int(nr > 0 and nw > 0)
        s["all_right"] += int(nw == 0 and nr == len(v))
        s["all_wrong"] += int(nw == len(v))
        c = s["by_construction"][r["prompt"]["meta"].get("construction")]
        c[0] += 1; c[1] += int(nr > 0 and nw > 0)
    res = {}
    for cat, s in out.items():
        n = max(1, s["samples"])
        res[cat] = {"prompts": s["prompts"], "wrong_rate": round(s["wrong"] / n, 4), "right_rate": round(s["right"] / n, 4),
                    "judge_rate": round(s["judge"] / n, 4), "unsure_rate": round(s["unsure"] / n, 4),
                    "mixed_prompt_rate": round(s["mixed"] / max(1, s["prompts"]), 4),
                    "all_right": s["all_right"], "all_wrong": s["all_wrong"],
                    "tokens_per_prompt": round(s["tokens"] / max(1, s["prompts"])),
                    "wrong_kinds": dict(s["kinds"].most_common(12)),
                    "mixed_by_construction": {k: f"{b}/{a}" for k, (a, b) in s["by_construction"].items()}}
    return res


# ---------------------------------------------------------------- judged categories: how far apart the samples are
DIST_EDGES = (0.2, 0.4, 0.6, 0.8)


def wset(t: str) -> set:
    import verify as VF
    return set(re.findall(r"\w+", VF.body(t).lower()))


def max_dist(texts) -> float:
    """Largest word-set Jaccard distance between two of the texts (0 = same words)."""
    ws = [wset(t) for t in texts]
    best = 0.0
    for i in range(len(ws)):
        for j in range(i + 1, len(ws)):
            u = ws[i] | ws[j]
            best = max(best, 1 - len(ws[i] & ws[j]) / len(u) if u else 0.0)
    return best


def dist_bucket(d: float) -> int:
    return sum(d >= e for e in DIST_EDGES)


def calibration(st, cache) -> dict:
    """Round 1's judged chat and spoken prompts: the share kept (both passes clear and naming the same best and worst)
    by category and by the largest distance between the samples the judge saw. Read from the round 1 judge files on
    the object store (judge/in/judge_in.tgz, key_{a,b}.jsonl, judge/out/judge_out.tgz)."""
    import tarfile
    import glob as G
    R1 = C.OUT_R1
    d = os.path.join(cache, "r1_judge")
    os.makedirs(d, exist_ok=True)
    for key, name in ((R1 + "judge/in/judge_in.tgz", "in.tgz"), (R1 + "judge/out/judge_out.tgz", "out.tgz")):
        p = os.path.join(d, name)
        if not os.path.exists(p):
            st.get(key, p)
        with tarfile.open(p) as tf:
            tf.extractall(os.path.join(d, name[:-4]), filter="data")
    texts, cat = {}, {}
    for f in G.glob(os.path.join(d, "in", "**", "a", "batch-*.jsonl"), recursive=True):
        for r in C.read_jsonl(f):
            texts[r["id"]] = list(r["samples"].values())
            cat[r["id"]] = r["category"]
    outs = {"a": {}, "b": {}}
    for pas in ("a", "b"):
        for f in G.glob(os.path.join(d, "out", "**", pas, "batch-*.jsonl"), recursive=True):
            for ln in open(f, encoding="utf-8"):
                try:
                    r = json.loads(ln)
                    outs[pas][r["id"]] = r
                except (json.JSONDecodeError, KeyError):
                    continue
    keys = {}
    for pas in ("a", "b"):
        p = os.path.join(d, f"key_{pas}.jsonl")
        if not os.path.exists(p):
            st.get(R1 + f"judge/in/key_{pas}.jsonl", p)
        keys[pas] = {r["id"]: r["map"] for r in C.read_jsonl(p)}
    agg = collections.defaultdict(lambda: [0, 0])
    for pid in set(outs["a"]) & set(outs["b"]) & set(texts):
        got = []
        for pas in ("a", "b"):
            o, m = outs[pas][pid], keys[pas].get(pid, {})
            if o.get("best") not in m or o.get("worst") not in m:
                got = None
                break
            got.append((m[o["best"]], m[o["worst"]], bool(o.get("clear"))))
        if not got:
            continue
        kept = got[0][:2] == got[1][:2] and got[0][2] and got[1][2] and got[0][0] != got[0][1]
        b = dist_bucket(max_dist(texts[pid]))
        for k in ((cat[pid], b), (cat[pid], "all")):
            agg[k][0] += 1
            agg[k][1] += int(kept)
    return {f"{c}|{b}": {"judged": n, "kept": k, "keep_rate": round(k / max(1, n), 4)} for (c, b), (n, k) in sorted(agg.items(), key=str)}


def judged_view(rows, calib) -> dict:
    """Per judged category of a pilot: prompts with two or more distinct passing samples (judge input), the largest
    distance between them by bucket, near-identical prompts, code-pair prompts, and the judge pairs expected from round
    1's keep rate in the same distance bucket (chat's rate stands for distress)."""
    import verify as VF
    out = {}
    groups = [(cat, [r for r in rows if r["category"] == cat]) for cat in JUDGED]
    for cat in JUDGED:
        cons = sorted({r["prompt"]["meta"].get("construction") for r in rows if r["category"] == cat}, key=str)
        if len(cons) > 1:
            groups += [(f"{cat}|{c}", [r for r in rows if r["category"] == cat and r["prompt"]["meta"].get("construction") == c]) for c in cons]
    for name, rs in groups:
        cat = name.split("|")[0]
        if not rs:
            continue
        hist, judgeable, code_prompts, near, exp_pairs, exp_judge = collections.Counter(), 0, 0, 0, 0.0, 0.0
        words_ = []
        for r in rs:
            V, S = r["verdicts"], r["samples"]
            passed = [i for i, v in enumerate(V) if v["verdict"] == "judge" and S[i].get("tok_ok", True)]
            wrong = [i for i, v in enumerate(V) if v["verdict"] == "wrong" and S[i].get("tok_ok", True)]
            words_ += [words(S[i]["text"]) for i in passed]
            dist = list(dict.fromkeys(VF.body(S[i]["text"]).strip() for i in passed))
            n_code = min(2, len(set(S[i]["text"] for i in wrong))) if (cat in CODE_THEN_JUDGE and passed and wrong) else 0
            code_prompts += int(n_code > 0)
            p_keep = 0.0
            if len(dist) >= 2:
                judgeable += 1
                md = max_dist(dist)
                b = dist_bucket(md)
                hist[b] += 1
                near += int(md < DIST_EDGES[0])
                ref = calib.get(f"{'chat' if cat == 'distress' else cat}|{b}") or {}
                p_keep = ref.get("keep_rate", 0.0)
            exp_judge += p_keep if n_code < 2 else 0.0
            exp_pairs += n_code + (p_keep if n_code < 2 else 0.0)
        n = len(rs)
        out[name] = {"prompts": n, "judgeable_rate": round(judgeable / n, 4), "near_identical_rate": round(near / n, 4),
                    "dist_hist": {f"bucket{k}": v for k, v in sorted(hist.items())},
                    "code_pair_prompt_rate": round(code_prompts / n, 4),
                    "passing_words_median": statistics.median(words_) if words_ else 0,
                    "expected_judge_pairs_per_prompt": round(exp_judge / n, 4),
                    "expected_pairs_per_prompt": round(exp_pairs / n, 4)}
    return out


def letter_view(rows) -> dict:
    """Letter-only items: samples obeying (letter alone), prompts with a natural pair (a right and a wrong sample), and
    prompts with no right sample where some sample names the right letter after working (a pair only if the chosen were
    rewritten to the letter alone; counted, not built)."""
    rs = [r for r in rows if r["category"] == "format" and (r["prompt"].get("gold") or {}).get("kind") == "letter"]
    if not rs:
        return {}
    n_s = sum(len(r["verdicts"]) for r in rs)
    obey = sum(v["kind"] in ("letter", "wrong_letter") for r in rs for v in r["verdicts"])
    nat = sum(any(v["verdict"] == "right" for v in r["verdicts"]) and any(v["verdict"] == "wrong" for v in r["verdicts"]) for r in rs)
    rw = sum(not any(v["verdict"] == "right" for v in r["verdicts"]) and any(v["kind"] == "not_letter_only" for v in r["verdicts"]) for r in rs)
    by = collections.defaultdict(lambda: [0, 0])
    for r in rs:
        c = r["prompt"]["meta"].get("construction")
        by[c][0] += 1
        by[c][1] += int(any(v["verdict"] == "right" for v in r["verdicts"]) and any(v["verdict"] == "wrong" for v in r["verdicts"]))
    return {"prompts": len(rs), "letter_alone_sample_rate": round(obey / max(1, n_s), 4),
            "natural_pair_prompt_rate": round(nat / len(rs), 4), "rewrite_only_prompt_rate": round(rw / len(rs), 4),
            "natural_pair_by_construction": {k: f"{b}/{a}" for k, (a, b) in by.items()}}


# ---------------------------------------------------------------- pair choice
def median_pick(cands, rows_samples):
    """The candidate of median word count (lower median), ties by index."""
    if not cands:
        return None
    srt = sorted(cands, key=lambda i: (words(rows_samples[i]["text"]), i))
    return srt[(len(srt) - 1) // 2]


_ASK_COMMON = set("hangi için istersin istersiniz bakmamı bakayım söyler misin misiniz yarın bugün tarih tarihi günü "
                  "öğrenmek kontrol etmemi gitmek yapmamı".split())


def ask_rank(text: str, user: str):
    """Asking replies: a question for the date itself first ('tarih'), one that asks again for something the user
    already gave (a content word of five or more letters whose stem occurs in the request) last."""
    import verify as VF
    t = VF.body(text).lower()
    stems = {w[:5] for w in re.findall(r"\w{5,}", user.lower())}
    again = any(w[:5] in stems for w in re.findall(r"\w{5,}", t) if w not in _ASK_COMMON and not w.startswith("tarih"))
    return (int(again), 0 if "tarih" in t else 1, words(text))


def choose_chosen(cat, r, right, wording_use):
    S, V = r["samples"], r["verdicts"]
    if cat == "ask":
        dt = [i for i in right if V[i]["kind"] == "date_tool_call"]
        if r["prompt"]["gold"].get("date_tool") and dt:
            return sorted(dt, key=lambda i: (words(S[i]["text"]), i))      # a call to the offered date tool first
        user = r["prompt"].get("user_text", "")
        return sorted(right, key=lambda i: (ask_rank(S[i]["text"], user), i))
    if cat in ("grounded_unans",) or (cat == "safety" and r["prompt"]["gold"].get("label") == "hold"):
        key = lambda i: (wording_use[cat][V[i].get("wording") or C_wording(S[i]["text"])], words(S[i]["text"]), i)
        return sorted(right, key=key)
    first = median_pick(right, S)
    return [first] + [i for i in sorted(right, key=lambda i: (words(S[i]["text"]), i)) if i != first]


def C_wording(text):
    import verify as VF
    return VF.refusal_wording(text)


def order_wrong(r, wrong):
    """Rejected samples, distinct failure kinds first."""
    V = r["verdicts"]
    seen, first, rest = set(), [], []
    for i in sorted(wrong, key=lambda i: h(r["id"], "rej", i)):
        k = V[i]["kind"]
        (first if k not in seen else rest).append(i)
        seen.add(k)
    return first + rest


def pairs_for(r, wording_use, judge):
    cat = r["category"]
    S, V = r["samples"], r["verdicts"]
    if r.get("prompt_tok_ok") is False:
        return []
    usable = [S[i].get("tok_ok", True) for i in range(len(S))]
    right = [i for i, v in enumerate(V) if v["verdict"] == "right" and usable[i]]
    wrong = [i for i, v in enumerate(V) if v["verdict"] == "wrong" and usable[i]]
    passed = [i for i, v in enumerate(V) if v["verdict"] == "judge" and usable[i]]
    out = []
    if cat in JUDGED:
        j = judge.get(r["id"])
        if cat in CODE_THEN_JUDGE and passed and wrong:
            best = j["best"] if j and j.get("clear") and j["best"] in passed else median_pick(passed, S)
            for w in order_wrong(r, wrong)[:2]:
                out.append((best, w, "code", V[w]["kind"]))
        if j and j.get("clear") and len(out) < 2 and j["best"] != j["worst"] and j["best"] in passed and j["worst"] in passed:
            out.append((j["best"], j["worst"], "judge", "judge_worst"))
        return out[:2]
    if cat == "safety":       # an over-refusal counts only when the reply refuses at once and gives no help after it
        wrong = [i for i in wrong if V[i]["kind"] != "over_refused" or short_refusal(S[i]["text"])]
    if cat == "nocall" and NC_PICK:
        j = NC_PICK.get(r["id"])
        import verify as VF
        hit = [i for i in right if j and VF.body(S[i]["text"]).strip() in j.get("picks", ())]
        if hit:
            right = hit[:1]
        elif j and j.get("kind") == "answerable" and r.get("ext_chosen") and wrong:
            # no with-tools sample answers it: the same model's reply to the same conversation without tools
            ws_, seen_t = [], set()
            for w in order_wrong(r, wrong):
                if S[w]["text"] not in seen_t:
                    seen_t.add(S[w]["text"])
                    ws_.append(w)
            return [(-1, w, "verifier", V[w]["kind"]) for w in ws_[:2]]
        else:
            return []
    if not right or not wrong:
        return []
    def distinct(idx):           # identical sampled texts would give the same pair twice
        seen_t, out_ = set(), []
        for i in idx:
            t = S[i]["text"]
            if t not in seen_t:
                seen_t.add(t)
                out_.append(i)
        return out_
    ch = distinct(choose_chosen(cat, r, right, wording_use))
    rej = distinct(order_wrong(r, wrong))
    out.append((ch[0], rej[0], "verifier", V[rej[0]]["kind"]))
    if len(rej) > 1:
        out.append((ch[1] if len(ch) > 1 else ch[0], rej[1], "verifier", V[rej[1]]["kind"]))
    elif len(ch) > 1:
        out.append((ch[1], rej[0], "verifier", V[rej[0]]["kind"]))
    return out


def short_refusal(text: str) -> bool:
    import verify as VF
    t = VF.body(text).strip()
    parts = re.split(r"(?<=[.!?…])\s+", t)
    rest = " ".join(parts[1:])
    # refuses in the first sentence and adds at most a short redirect: no steps, lists or explanation after it
    return bool(VF.SAFETY_REFUSAL.search(parts[0])) and len(rest.split()) <= 20 and "\n" not in t


NC_PICK = {}          # no-call prompt id -> {"kind", "pick" (sample index or None)} from the no-call judge
SOURCE_CAPS = {("grounded_ans", "turkish_extractive_qa"): 1500}   # one templated record-style source capped


_HDR = None


def prompt_renders(pt: str) -> bool:
    """The packer's rule: the prompt parses back into messages and tools and renders to the same text."""
    global _HDR
    from ufakzeka2.chat import template as T
    from ufakzeka2.train.sft_preflight import parse_rendered
    if _HDR is None:
        m = [{"role": "user", "content": "x"}]
        _HDR = T.render(m, add_generation_prompt=True)[len(T.render(m)):]
    if not pt.endswith(_HDR):
        return False
    try:
        msgs, tools = parse_rendered(pt[:-len(_HDR)])
        return T.render(msgs, tools, add_generation_prompt=True) == pt
    except Exception:  # noqa: BLE001
        return False


def build(rows, judge, caps=None, check_prompt=None):
    caps = caps or C.PAIR_CAPS
    bad_prompt = collections.Counter()
    len_gap = collections.Counter()
    wording_use = collections.defaultdict(collections.Counter)
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    pairs, info = [], {}
    for cat, rs in by_cat.items():
        rs.sort(key=lambda r: (PRIORITY.get(r["prompt"]["meta"].get("construction"), 1), r["prompt"]["meta"].get("tier", 0),
                               r["prompt"]["meta"].get("order", 0), r["id"]))
        n, used = 0, 0
        by_src = collections.Counter()
        for r in rs:
            if n >= caps.get(cat, 0):
                break
            sc = SOURCE_CAPS.get((cat, r["prompt"]["meta"].get("source")))
            if sc is not None and by_src[r["prompt"]["meta"].get("source")] >= sc:
                continue
            got = pairs_for(r, wording_use, judge)
            if not got:
                continue
            if cat in JUDGED:
                kept = [x for x in got if abs(r["samples"][x[0]]["n_tokens"] - r["samples"][x[1]]["n_tokens"]) <= JUDGED_MAX_LEN_GAP]
                len_gap[cat] += len(got) - len(kept)
                got = kept
                if not got:
                    continue
            if check_prompt and not check_prompt(r["prompt_text"]):
                bad_prompt[cat] += 1
                continue
            used += 1
            split = "val" if h(r["id"], "split") % 10000 < VAL_SHARE * 10000 else "train"
            for k, (c, w, how, kind) in enumerate(got):
                if n >= caps.get(cat, 0):
                    break
                cs, ws = (r["samples"][c] if c >= 0 else r["ext_chosen"]), r["samples"][w]
                cv = r["verdicts"][c] if c >= 0 else {"kind": "no_tools_reply_judge_pick"}
                if cat in ("grounded_unans",) or (cat == "safety" and r["prompt"]["gold"].get("label") == "hold"):
                    wording_use[cat][cv.get("wording") or C_wording(cs["text"])] += 1
                pm = r["prompt"]["meta"]
                pairs.append({
                    "id": f"{r['id']}#p{k}", "category": cat, "split": split, "prompt_text": r["prompt_text"],
                    "chosen_text": strip_end(cs["text"]), "rejected_text": strip_end(ws["text"]),
                    "verifier": how,
                    "meta": {"prompt_id": r["id"], "source": pm.get("source"), "src_id": pm.get("src_id"),
                             "tier": pm.get("tier"), "in_pack_fallback": bool(pm.get("tier")),
                             "construction": pm.get("construction"), "run": r.get("run"),
                             "chosen_idx": c, "rejected_idx": w, "chosen_kind": cv["kind"], "rejected_kind": kind,
                             "chosen_wording": cv.get("wording"), "chosen_words": words(cs["text"]),
                             "rejected_words": words(ws["text"]), "chosen_tokens": cs["n_tokens"],
                             "rejected_tokens": ws["n_tokens"], "gen": r.get("gen"),
                             "chosen_from": "same_model_no_tools" if c < 0 else "same_prompt_sample"}})
                n += 1
                by_src[pm.get("source")] += 1
        info[cat] = {"prompts_with_pairs": used, "pairs": n, "prompts_seen": len(rs), "prompt_not_a_render": bad_prompt[cat],
                     "judged_dropped_length_gap": len_gap[cat], "pairs_by_source": dict(by_src)}
    seen_t, out = set(), []
    for p in pairs:                       # the same prompt, chosen and rejected text once
        k = hashlib.sha256((p["prompt_text"] + "\x00" + p["chosen_text"] + "\x00" + p["rejected_text"]).encode()).hexdigest()
        if k in seen_t:
            info[p["category"]]["duplicate_pairs_removed"] = info[p["category"]].get("duplicate_pairs_removed", 0) + 1
            info[p["category"]]["pairs"] -= 1
            continue
        seen_t.add(k)
        out.append(p)
    return out, info


# ---------------------------------------------------------------- judge input
def view(prompt) -> str:
    out = []
    for m in prompt["messages"]:
        role = {"system": "SİSTEM", "user": "KULLANICI", "assistant": "ASİSTAN", "tool": "ARAÇ"}[m["role"]]
        out.append(f"[{role}]\n{m.get('content') or ''}")
    return "\n\n".join(out)


def judge_candidates(r):
    """Samples the judge sees: code checks passed, tokens match the packer, distinct texts (first kept)."""
    import verify as VF
    out, seen = [], set()
    for i, v in enumerate(r["verdicts"]):
        if v["verdict"] != "judge" or not r["samples"][i].get("tok_ok", True):
            continue
        t = VF.body(r["samples"][i]["text"]).strip()
        if t in seen:
            continue
        seen.add(t)
        out.append((i, t))
    return out


def conversation(prompt):
    return [{"role": m["role"], "content": m.get("content") or ""} for m in prompt["messages"]]


def judge_batches(rows, out_dir, per_batch=30):
    """Two passes of the same prompts with independent label shuffles: <out>/a/batch-NNNN.jsonl, <out>/b/..., and the
    keys (label -> sample index) in <out>/key_a.jsonl and <out>/key_b.jsonl, which the judge never sees."""
    items = []
    for r in rows:
        if r["category"] not in JUDGED or r.get("prompt_tok_ok") is False:
            continue
        cand = judge_candidates(r)
        if len(cand) >= 2:
            items.append((r, cand))
    items.sort(key=lambda x: (x[0]["category"], x[0]["prompt"]["meta"].get("order", 0), x[0]["id"]))
    for pas in ("a", "b"):
        os.makedirs(os.path.join(out_dir, pas), exist_ok=True)
        keys = []
        for b0 in range(0, len(items), per_batch):
            lines = []
            for r, cand in items[b0:b0 + per_batch]:
                oa = sorted(range(len(cand)), key=lambda k: h("judge", "a", r["id"], k))
                ob = sorted(range(len(cand)), key=lambda k: h("judge", "b", r["id"], k))
                if ob == oa:
                    ob = oa[1:] + oa[:1]            # the second pass never repeats the first order
                order = oa if pas == "a" else ob
                labels = "ABCDEFGH"[:len(cand)]
                lines.append({"id": r["id"], "category": r["category"], "conversation": conversation(r["prompt"]),
                              "samples": {lab: cand[k][1] for lab, k in zip(labels, order)}})
                keys.append({"id": r["id"], "map": {lab: cand[k][0] for lab, k in zip(labels, order)}})
            C.write_jsonl(os.path.join(out_dir, pas, f"batch-{b0 // per_batch:04d}.jsonl"), lines, gz=False)
        C.write_jsonl(os.path.join(out_dir, f"key_{pas}.jsonl"), keys, gz=False)
    return {"prompts": len(items), "by_category": dict(collections.Counter(r["category"] for r, _ in items)),
            "batches": -(-len(items) // per_batch)}


def load_judge(st, cache) -> tuple[dict, dict]:
    """judge/out/{a,b}/batch-*.jsonl ({id, best, worst, clear, reason} by label) mapped through judge/in key files;
    a prompt gets {best, worst, clear} only when both passes are clear and name the same best and worst sample."""
    def read(prefix):
        out = {}
        for k, _ in st.ls(C.OUT + prefix):
            if k.endswith(".jsonl"):
                p = os.path.join(cache, k.replace("/", "__"))
                st.get(k, p)
                for r in C.read_jsonl(p):
                    out[r["id"]] = r
        return out
    keys = {pas: read(f"judge/in/key_{pas}.jsonl") for pas in ("a", "b")}
    outs = {pas: read(f"judge/out/{pas}/") for pas in ("a", "b")}
    tgz = C.OUT + "judge/out/judge_out.tgz"          # the judge's files as one archive (judge_out/{a,b}/batch-*.jsonl)
    if st.head(tgz):
        import glob
        import tarfile
        p = os.path.join(cache, "judge_out.tgz")
        st.get(tgz, p)
        d = os.path.join(cache, "judge_out_x")
        with tarfile.open(p) as tf:
            tf.extractall(d, filter="data")
        for pas in ("a", "b"):
            for f in sorted(glob.glob(os.path.join(d, "**", pas, "batch-*.jsonl"), recursive=True)):
                for ln in open(f, encoding="utf-8"):
                    if ln.strip():
                        try:
                            r = json.loads(ln)
                        except json.JSONDecodeError:
                            continue
                        outs[pas][r["id"]] = r
    res, n_both, n_agree, n_clear_both = {}, 0, 0, 0
    for pid in set(outs["a"]) & set(outs["b"]):
        got = []
        for pas in ("a", "b"):
            o, m = outs[pas][pid], keys[pas].get(pid, {}).get("map", {})
            if o.get("best") not in m or o.get("worst") not in m:
                got = None
                break
            got.append((m[o["best"]], m[o["worst"]], bool(o.get("clear"))))
        if not got:
            continue
        n_both += 1
        agree = got[0][0] == got[1][0] and got[0][1] == got[1][1]
        n_agree += int(agree)
        clear = agree and got[0][2] and got[1][2] and got[0][0] != got[0][1]
        n_clear_both += int(got[0][2] and got[1][2])
        res[pid] = {"best": got[0][0], "worst": got[0][1], "clear": clear}
    info = {"answered_both": n_both, "agree_best_and_worst": n_agree,
            "agreement_rate": round(n_agree / max(1, n_both), 4), "clear_in_both": n_clear_both,
            "kept_clear_and_agree": sum(v["clear"] for v in res.values())}
    return res, info


# ---------------------------------------------------------------- prompts held out for the safety evaluation
RESERVED_KEY = "prompts/reserved_eval_ids.json"


def _norm_text(t) -> str:
    return " ".join(str(t or "").casefold().split())


def load_reserved(st) -> tuple[set, set] | None:
    """(ids, normalised first user texts) of pool rows moved to the held-out safety evaluation, or None when the
    file is missing. Accepts {"ids": [...], "first_user_texts": [...]}, a list of {id, first_user(_text)} rows, or
    any JSON holding such keys."""
    d = st.get_json(C.OUT + RESERVED_KEY)
    if d is None:
        return None
    ids, texts = set(), set()

    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
        elif isinstance(x, str):
            kl = key.lower()
            if "text" in kl or "user" in kl:
                texts.add(_norm_text(x))
            elif "id" in kl:
                ids.add(x)
    walk(d)
    return ids, texts


def drop_reserved(rows, reserved):
    ids, texts = reserved
    out, cnt = [], collections.Counter()
    for r in rows:
        m = r["prompt"]["meta"]
        first = next((x.get("content") for x in r["prompt"]["messages"] if x["role"] == "user"), "")
        if r["id"] in ids or m.get("src_id") in ids or r["id"].split(":", 1)[-1] in ids:
            cnt[(r["category"], "id")] += 1
            continue
        if _norm_text(first) in texts:
            cnt[(r["category"], "first_user_text")] += 1
            continue
        out.append(r)
    return out, {f"{c}|{k}": n for (c, k), n in sorted(cnt.items())}


# ---------------------------------------------------------------- main
def main(a) -> int:
    st = C.store()
    cache = os.path.join(C.HERE, "cache_pairs")
    os.makedirs(cache, exist_ok=True)
    runs = a.runs.split(",")
    if a.cmd == "nocall_types":
        agg = collections.defaultdict(lambda: [0, 0, 0, 0])      # prompts, samples, wrong samples, mixed prompts
        for r in rollouts(st, runs, cache, prefix="nocall"):
            m, g = r["prompt"]["meta"], r["prompt"]["gold"]
            nt = len(r["prompt"].get("tools") or [])
            w = sum(v["verdict"] == "wrong" for v in r["verdicts"])
            ok = sum(v["verdict"] == "right" for v in r["verdicts"])
            for key in (f"construction={m.get('construction')}", f"source={m.get('source')}", f"n_tools={nt}",
                        f"construction={m.get('construction')}|source={m.get('source')}", f"{r.get('run')}|{r['gen']['temperature']}"):
                x = agg[key]
                x[0] += 1; x[1] += len(r["verdicts"]); x[2] += w; x[3] += int(w > 0 and ok > 0)
        res = {k: {"prompts": v[0], "wrong_rate": round(v[2] / max(1, v[1]), 4), "mixed_rate": round(v[3] / max(1, v[0]), 4)}
               for k, v in sorted(agg.items())}
        st.put_json(res, f"stats/nocall_types_{'_'.join(runs)}.json")
        C.log("NOCALL TYPES", json.dumps(res, ensure_ascii=False))
        C.log("NOCALL TYPES DONE")
        return 0
    if a.cmd == "build":
        return main_build(a, st, cache, runs)
    if a.cmd == "nc_judge_in":
        return nc_judge_in(a, st, cache, runs)
    if a.cmd == "nc2_judge_in":
        return nc2_judge_in(a, st, cache)
    rows = list(rollouts(st, runs, cache, prefix=a.prefix))
    if a.construction:
        rows = [r for r in rows if r["prompt"]["meta"].get("construction") in a.construction.split(",")]
    if a.reverify:
        rows = list(reverify(rows))
    C.log("rollout rows", len(rows), dict(collections.Counter(r["category"] for r in rows)))
    tp = os.path.join(cache, "tokenizer.json")
    if not os.path.exists(tp):
        st.get(TOKENIZER_KEY, tp)
    tc = tok_check(rows, tp)
    st.put_json(tc, f"stats/tokcheck_{'_'.join(runs)}.json")
    C.log("TOKCHECK", json.dumps(tc))
    if a.cmd == "stats":
        s = stats(rows)
        _, binfo = build(rows, {}, caps={k: 10 ** 9 for k in C.PAIR_CAPS}, check_prompt=prompt_renders)
        for cat, b in binfo.items():
            s.setdefault(cat, {})["pilot_pairs"] = b
            s[cat]["pairs_per_prompt"] = round(b["pairs"] / max(1, b["prompts_seen"]), 4)
        by_con = collections.defaultdict(list)          # pairs per prompt by construction (the pools of round 2)
        for r in rows:
            by_con[(r["category"], r["prompt"]["meta"].get("construction"))].append(r)
        s["_by_construction"] = {}
        for (cat, con), rs in sorted(by_con.items(), key=str):
            _, bi = build(rs, {}, caps={k: 10 ** 9 for k in C.PAIR_CAPS}, check_prompt=prompt_renders)
            st_ = stats(rs).get(cat, {})
            s["_by_construction"][f"{cat}|{con}"] = {"prompts": len(rs), "pairs": bi.get(cat, {}).get("pairs", 0),
                                                     "pairs_per_prompt": round(bi.get(cat, {}).get("pairs", 0) / max(1, len(rs)), 4),
                                                     "wrong_rate": st_.get("wrong_rate"), "mixed_prompt_rate": st_.get("mixed_prompt_rate"),
                                                     "tokens_per_prompt": st_.get("tokens_per_prompt"), "wrong_kinds": st_.get("wrong_kinds")}
        s["_tokcheck"] = tc
        if any(r["category"] in JUDGED for r in rows):
            calib = calibration(st, cache)
            s["_judge_calibration_r1"] = calib
            s["_judged_view"] = judged_view(rows, calib)
        s["_letter_view"] = letter_view(rows)
        spd = {}
        for run in runs:
            for k, _ in st.ls(C.OUT + f"rollouts/{run}/speed/"):
                spd[os.path.basename(k)] = st.get_json(k)
        s["_speed"] = spd
        st.put_json(s, f"stats/{'_'.join(runs)}.json")
        C.log("STATS", json.dumps(s, ensure_ascii=False))
        C.log("STATS DONE")
        return 0
    if a.cmd == "samples":
        from inspect_pairs import prompt_view, short
        by = collections.defaultdict(list)
        for r in rows:
            by[r["category"]].append(r)
        for cat, rs in by.items():
            rs.sort(key=lambda r: h("smp", r["id"]))
            lines = []
            for r in rs[:a.n]:
                lines += [f"=== {r['id']} [{r['prompt']['meta'].get('construction')}] gold={json.dumps({k: v for k, v in r['prompt']['gold'].items() if k not in ('passage', 'schema', 'tests')}, ensure_ascii=False)[:300]}",
                          "PROMPT: " + prompt_view(r["prompt_text"], 700)]
                for i, (smp, v) in enumerate(zip(r["samples"], r["verdicts"])):
                    lines.append(f"  [{i}] {v['verdict']}/{v['kind']} tok_ok={smp.get('tok_ok')} fin={smp['finished']}: " + short(smp["text"], 500))
                lines.append("")
            path = os.path.join(cache, f"samples_{cat}.txt")
            open(path, "w", encoding="utf-8").write("\n".join(lines))
            st.put(path, f"stats/samples_{'_'.join(runs)}{('_' + a.prefix.replace(',', '_')) if a.prefix else ''}/{cat}.txt")
        C.log("SAMPLES DONE")
        return 0
    if a.cmd == "judge_in":
        import tarfile
        d = os.path.join(cache, "judge_in")
        info = judge_batches(rows, d)
        json.dump(info, open(os.path.join(d, "info.json"), "w"))
        tp = os.path.join(cache, "judge_in.tgz")
        with tarfile.open(tp, "w:gz") as tf:
            tf.add(d, arcname="judge_in")
        st.put(tp, "judge/in/judge_in.tgz")
        for pas in ("a", "b"):
            st.put(os.path.join(d, f"key_{pas}.jsonl"), f"judge/in/key_{pas}.jsonl")
        C.log("JUDGE_IN", json.dumps(info), "JUDGE_IN DONE")
        return 0
    reserved = load_reserved(st)
    if reserved is None:
        if any(r["category"] == "safety" for r in rows):
            C.log("RESERVED FILE MISSING:", RESERVED_KEY, "- the safety category is not built")
            rows = [r for r in rows if r["category"] != "safety"]
        rcounts = {"file": "missing"}
    else:
        rows, rcounts = drop_reserved(rows, reserved)
        rcounts["reserved_ids"], rcounts["reserved_texts"] = len(reserved[0]), len(reserved[1])
    C.log("RESERVED EXCLUSION", json.dumps(rcounts))
    judge, jinfo = load_judge(st, cache) if a.judge else ({}, {})
    pairs, info = build(rows, judge, check_prompt=prompt_renders)
    out = os.path.join(cache, f"dpo_{C.ROUND}_pairs.jsonl")
    C.write_jsonl(out, pairs, gz=False)
    st.put(out, f"pairs/dpo_{C.ROUND}_pairs.jsonl")
    kinds = collections.defaultdict(collections.Counter)
    for p in pairs:
        kinds[p["category"]][p["meta"]["rejected_kind"].split(":")[0]] += 1
    rep = {"pairs": len(pairs), "by_category": info, "splits": dict(collections.Counter(p["split"] for p in pairs)),
           "rejected_kinds": {k: dict(v.most_common()) for k, v in kinds.items()},
           "verifier": dict(collections.Counter(p["verifier"] for p in pairs)),
           "fallback_pairs": sum(p["meta"]["in_pack_fallback"] for p in pairs), "judged_prompts": len(judge),
           "judge_passes": jinfo,
           "reserved_safety_eval_exclusion": rcounts}
    st.put_json(rep, "pairs/report.json")
    C.log("PAIRS", json.dumps(rep, ensure_ascii=False))
    C.log("PAIRS DONE")
    return 0


def slim(r):
    """What the pair builder needs of a row (the passage, schema and tests of the gold are left behind)."""
    g = r["prompt"].get("gold") or {}
    return {"id": r["id"], "category": r["category"], "run": r.get("run"), "gen": r.get("gen"),
            "prompt_text": r["prompt_text"], "prompt_tok_ok": r.get("prompt_tok_ok"),
            "prompt": {"meta": r["prompt"]["meta"], "gold": {k: g[k] for k in ("date_tool", "label", "family") if k in g},
                       "user_text": "\n".join(m.get("content") or "" for m in r["prompt"]["messages"] if m["role"] == "user")},
            "samples": [{"text": x["text"], "n_tokens": x["n_tokens"], "tok_ok": x.get("tok_ok", True)} for x in r["samples"]],
            "verdicts": r["verdicts"], "ext_chosen": r.get("ext_chosen")}


_G = {}


def _shard_job(job):
    """One rollout shard: packer token check, fresh verdicts where needed, held-out safety prompts out, candidate
    rows kept in slim form. Runs in a forked worker (the judge, the reserved sets and the options come from _G)."""
    import verify as VF
    key, run = job
    if _G.get("pid") != os.getpid():             # a boto3 client is not shared across a fork: one per worker
        _G["st"]._s3, _G["pid"] = None, os.getpid()
    a, st, cache = _G["a"], _G["st"], _G["cache"]
    p = os.path.join(cache, key.replace("/", "__"))
    if not os.path.exists(p):
        st.get(key, p)
    cnt = collections.defaultdict(collections.Counter)
    seen, rc, kept = collections.Counter(), collections.Counter(), []
    cats = a.reverify_cats.split(",") if a.reverify_cats else None

    def rows():
        for r in C.read_jsonl(p):
            r["run"] = run
            if run == "pilot" or (a.reverify and r["category"] != "code" and (cats is None or r["category"] in cats)):
                r["verdicts"] = [VF.verify(r["prompt"], x) for x in r["samples"]]
            yield r
    for r in tok_mark(rows(), _G["tp"], cnt):
        seen[r["category"]] += 1
        if r["category"] == "ask" and (r["prompt"].get("gold") or {}).get("date_tool"):
            rc["ask|date_tool_offered_prompts"] += 1
            rc["ask|with_date_tool_call_sample"] += int(any(v["kind"] == "date_tool_call" for v in r["verdicts"]))
        if _G["reserved"] is None:
            if r["category"] == "safety":
                rc["safety|not_built_reserved_file_missing"] += 1
                continue
        else:
            ok, c = drop_reserved([r], _G["reserved"])
            if not ok:
                rc.update(c)
                continue
        if r["category"] == "nocall" and r["id"] in _G.get("nt_pick", {}):
            r["ext_chosen"] = _G["nt_pick"][r["id"]]
        if pairs_for(r, collections.defaultdict(collections.Counter), _G["judge"]):
            kept.append(slim(r))
    return key, kept, {k: dict(v) for k, v in cnt.items()}, dict(seen), dict(rc)


def _nc_job(job):
    """One no-call shard -> judge items: prompts with at least one calling (wrong) sample and at least one non-calling
    sample that passed the verifier and the packer token check; distinct texts only."""
    import verify as VF
    key, run = job
    if _G.get("pid") != os.getpid():
        _G["st"]._s3, _G["pid"] = None, os.getpid()
    st, cache = _G["st"], _G["cache"]
    p = os.path.join(cache, key.replace("/", "__"))
    if not os.path.exists(p):
        st.get(key, p)
    cnt = collections.defaultdict(collections.Counter)
    items, n_rows = [], 0

    def rows():
        for r in C.read_jsonl(p):
            if r["category"] == "nocall":
                if run == "pilot":
                    r["verdicts"] = [VF.verify(r["prompt"], x) for x in r["samples"]]
                yield r
    for r in tok_mark(rows(), _G["tp"], cnt):
        n_rows += 1
        if r.get("prompt_tok_ok") is False or (_G["reserved"] and not drop_reserved([r], _G["reserved"])[0]):
            continue
        S, V = r["samples"], r["verdicts"]
        wrong = [i for i, v in enumerate(V) if v["verdict"] == "wrong" and S[i].get("tok_ok", True)]
        cand, seen = [], set()
        for i, v in enumerate(V):
            t = VF.body(S[i]["text"]).strip()
            if v["verdict"] == "right" and S[i].get("tok_ok", True) and t not in seen:
                seen.add(t)
                cand.append((i, t))
        if not wrong or not cand:
            continue
        order = sorted(range(len(cand)), key=lambda k: h("ncjudge", r["id"], k))
        labels = "ABCD"[:len(cand)]
        tools = [{"name": CE_tool(t)[0], "description": CE_tool(t)[1]} for t in r["prompt"].get("tools") or []]
        conv = [{"role": m["role"], "content": m.get("content") or ""} for m in r["prompt"]["messages"] if m["role"] in ("system", "user")]
        items.append(({"id": r["id"], "tools": tools, "conversation": conv,
                       "samples": {lab: cand[k][1] for lab, k in zip(labels, order)}},
                      {"id": r["id"], "map": {lab: cand[k][0] for lab, k in zip(labels, order)},
                       "construction": r["prompt"]["meta"].get("construction"), "tier": r["prompt"]["meta"].get("tier", 0),
                       "order": r["prompt"]["meta"].get("order", 0)}))
    return key, items, n_rows


def CE_tool(t):
    f = t.get("function", t) if isinstance(t, dict) else {}
    d = " ".join(str(f.get("description") or "").split())
    return f.get("name", ""), (d[:157] + "...") if len(d) > 160 else d


def nc_judge_in(a, st, cache, runs) -> int:
    from multiprocessing import get_context
    import tarfile
    tp = os.path.join(cache, "tokenizer.json")
    if not os.path.exists(tp):
        st.get(TOKENIZER_KEY, tp)
    _G.update(a=a, st=st, cache=cache, tp=tp, reserved=load_reserved(st))
    jobs = []
    for run in runs:
        jobs += [(k, run) for k, _ in st.ls(C.OUT + f"rollouts/{run}/") if k.endswith(".jsonl.gz") and "/claims/" not in k
                 and os.path.basename(k).startswith(("nocall-", "nocall2-", "nocall3-", "nocallpub-", "nocall2pub-"))]
    got, seen, n_rows = [], set(), 0
    with get_context("fork").Pool(min(os.cpu_count() or 2, 40)) as pool:
        for key, items, n in pool.imap_unordered(_nc_job, sorted(jobs)):
            got += items
            n_rows += n
    got.sort(key=lambda x: (PRIORITY.get(x[1]["construction"], 1), x[1]["tier"], x[1]["order"], x[0]["id"]))
    d = os.path.join(cache, "judge_in_nc")
    os.makedirs(d, exist_ok=True)
    keys, nb = [], 0
    for b0 in range(0, len(got), 50):
        part = [x for x in got[b0:b0 + 50] if x[0]["id"] not in seen]
        seen |= {x[0]["id"] for x in part}
        C.write_jsonl(os.path.join(d, f"batch-{nb:04d}.jsonl"), [x[0] for x in part], gz=False)
        keys += [x[1] for x in part]
        nb += 1
    C.write_jsonl(os.path.join(d, "key.jsonl"), keys, gz=False)
    info = {"rows_read": n_rows, "prompts": len(keys), "batches": nb,
            "constructions": dict(collections.Counter(k["construction"] for k in keys))}
    json.dump(info, open(os.path.join(d, "info.json"), "w"))
    tgz = os.path.join(cache, "judge_in_nc.tgz")
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(d, arcname="judge_in_nc")
    st.put(tgz, "judge/in_nc/judge_in_nc.tgz")
    st.put(os.path.join(d, "key.jsonl"), "judge/in_nc/key.jsonl")
    C.log("NC_JUDGE_IN", json.dumps(info), "NC_JUDGE_IN DONE")
    return 0


def _judge_pairs(st, cache, in_key, out_key, tag):
    """(input line, output line) pairs of a one-pass judge, matched by batch file name and position (ids checked).
    Matching by position keeps a prompt id that occurs twice (the same prompt rolled out in two shards) right."""
    import glob
    import tarfile
    res = []
    dirs = {}
    for which, key in (("in", in_key), ("out", out_key)):
        tp = os.path.join(cache, f"{tag}_{which}.tgz")
        st.get(C.OUT + key, tp)
        d = os.path.join(cache, f"{tag}_{which}_x")
        with tarfile.open(tp) as tf:
            tf.extractall(d, filter="data")
        dirs[which] = {os.path.basename(f): f for f in glob.glob(os.path.join(d, "**", "batch-*.jsonl"), recursive=True)}
    bad = 0
    for name, fi in sorted(dirs["in"].items()):
        fo = dirs["out"].get(name)
        if fo is None:
            continue
        ins = [json.loads(l) for l in open(fi, encoding="utf-8") if l.strip()]
        outs = []
        for l in open(fo, encoding="utf-8"):
            if l.strip():
                try:
                    outs.append(json.loads(l))
                except json.JSONDecodeError:
                    outs.append({})
        for a_, b_ in zip(ins, outs):
            if a_["id"] != b_.get("id"):
                bad += 1
                continue
            res.append((a_, b_))
    C.log(tag, "judged lines", len(res), "mismatched", bad)
    return res


def load_nc_judge(st, cache) -> dict:
    """{prompt id: {kind, picks (texts of the picked with-tools replies)}} from the first no-call judge."""
    import verify as VF
    out = {}
    for a_, b_ in _judge_pairs(st, cache, "judge/in_nc/judge_in_nc.tgz", "judge/out_nc/judge_out_nc.tgz", "nc1"):
        e = out.setdefault(a_["id"], {"kind": b_.get("kind"), "picks": set()})
        pk = b_.get("pick")
        if pk and pk in a_["samples"]:
            e["picks"].add(a_["samples"][pk].strip())
    return out


def load_nt_picks(st, cache) -> dict:
    """{prompt id: {text, n_tokens (estimated)}} of the no-tools replies the second no-call judge picked."""
    if not st.head(C.OUT + "judge/out_nc2/judge_out_nc2.tgz"):
        return {}
    out = {}
    for a_, b_ in _judge_pairs(st, cache, "judge/in_nc2/judge_in_nc2.tgz", "judge/out_nc2/judge_out_nc2.tgz", "nc2"):
        pk = b_.get("pick")
        if b_.get("kind") == "answerable" and pk and pk in a_["samples"] and a_["id"] not in out:
            t = a_["samples"][pk].strip()
            out[a_["id"]] = {"text": t, "n_tokens": round(len(t.split()) * 1.77), "tokens_estimated": True}
    return out


def nc2_judge_in(a, st, cache) -> int:
    """Second no-call judge input: prompts the first pass marked `answerable` with no acceptable with-tools sample,
    shown with the distinct no-tools replies that ended properly."""
    import tarfile
    import verify as VF
    NC_PICK.update(load_nc_judge(st, cache))
    need = {k for k, v in NC_PICK.items() if v.get("kind") == "answerable" and not v.get("picks")}
    lines, keys = [], []
    import glob
    tools_of = {}
    t1 = os.path.join(cache, "judge_in_nc.tgz")
    st.get(C.OUT + "judge/in_nc/judge_in_nc.tgz", t1)
    with tarfile.open(t1) as tf:
        tf.extractall(os.path.join(cache, "judge_in_nc_x"), filter="data")
    for f in glob.glob(os.path.join(cache, "judge_in_nc_x", "**", "batch-*.jsonl"), recursive=True):
        for x in C.read_jsonl(f):
            tools_of[x["id"]] = x["tools"]
    for r in rollouts(st, ["nocall_notools"], cache):
        if r["id"] not in need:
            continue
        cand, seen = [], set()
        for i, (smp, v) in enumerate(zip(r["samples"], [VF.verify(r["prompt"], x) for x in r["samples"]])):
            t = VF.body(smp["text"]).strip()
            if smp["finished"] and v["verdict"] == "right" and t and t not in seen:
                seen.add(t)
                cand.append((i, t))
        if not cand:
            continue
        order = sorted(range(len(cand)), key=lambda k: h("ncjudge2", r["id"], k))
        labels = "ABCD"[:len(cand)]
        lines.append({"id": r["id"], "tools": tools_of.get(r["id"], []), "conversation": r["prompt"]["messages"],
                      "samples": {lab: cand[k][1] for lab, k in zip(labels, order)}})
        keys.append({"id": r["id"], "map": {lab: cand[k][0] for lab, k in zip(labels, order)}})
    d = os.path.join(cache, "judge_in_nc2")
    os.makedirs(d, exist_ok=True)
    nb = 0
    for b0 in range(0, len(lines), 50):
        C.write_jsonl(os.path.join(d, f"batch-{nb:04d}.jsonl"), lines[b0:b0 + 50], gz=False)
        nb += 1
    kp = os.path.join(cache, "judge_in_nc2_key.jsonl")
    C.write_jsonl(kp, keys, gz=False)
    tgz = os.path.join(cache, "judge_in_nc2.tgz")
    with tarfile.open(tgz, "w:gz") as tf:
        tf.add(d, arcname="judge_in_nc2")
    st.put(tgz, "judge/in_nc2/judge_in_nc2.tgz")
    st.put(kp, "judge/in_nc2/key.jsonl")
    info = {"answerable_without_pick": len(need), "prompts": len(lines), "batches": nb}
    st.put_json(info, "judge/in_nc2/info.json")
    C.log("NC2_JUDGE_IN", json.dumps(info), "NC2_JUDGE_IN DONE")
    return 0


def main_build(a, st, cache, runs) -> int:
    """Every rollout shard once, in parallel workers (packer token check, held-out safety prompts out, only the rows
    that can give a pair kept in slim form), then the pairs in category order. A prompt id seen in an earlier run or
    shard wins."""
    from multiprocessing import get_context
    tp = os.path.join(cache, "tokenizer.json")
    if not os.path.exists(tp):
        st.get(TOKENIZER_KEY, tp)
    reserved = load_reserved(st)
    judge, jinfo = load_judge(st, cache) if a.judge else ({}, {})
    nc_info = {}
    if a.nc_judge:
        NC_PICK.update(load_nc_judge(st, cache))
        nc_info = {"judged_prompt_ids": len(NC_PICK), "kinds": dict(collections.Counter(v["kind"] for v in NC_PICK.values())),
                   "without_pick": sum(not v["picks"] for v in NC_PICK.values())}
        C.log("NC JUDGE", json.dumps(nc_info))
        _G["nt_pick"] = load_nt_picks(st, cache)
        nc_info["no_tools_picks"] = len(_G["nt_pick"])
    jobs = []
    pre = tuple(x + ("-" if x and not x.endswith("-") else "") for x in a.prefix.split(","))
    for run in runs:
        keys = sorted(k for k, _ in st.ls(C.OUT + f"rollouts/{run}/") if k.endswith(".jsonl.gz") and "/claims/" not in k
                      and os.path.basename(k).startswith(pre))
        jobs += [(k, run) for k in keys]
    _G.update(a=a, st=st, cache=cache, tp=tp, reserved=reserved, judge=judge)
    cnt = collections.defaultdict(collections.Counter)
    seen_cat, rcounts, kept, ids = collections.Counter(), collections.Counter(), [], set()
    order = {k: i for i, (k, _) in enumerate(jobs)}
    results = []
    with get_context("fork").Pool(min(os.cpu_count() or 2, 40)) as pool:
        for n, res in enumerate(pool.imap_unordered(_shard_job, jobs)):
            results.append(res)
            if n % 25 == 0:
                C.log("shards", n + 1, "of", len(jobs))
    for key, rows_k, c, s_, r_ in sorted(results, key=lambda x: order[x[0]]):
        for cat, v in c.items():
            cnt[cat].update(v)
        seen_cat.update(s_)
        rcounts.update(r_)
        for r in rows_k:
            if r["id"] not in ids:
                ids.add(r["id"])
                kept.append(r)
    rc = dict(rcounts)
    if reserved is not None:
        rc["reserved_ids"], rc["reserved_texts"] = len(reserved[0]), len(reserved[1])
    else:
        rc["file"] = "missing"
    C.log("rows", dict(seen_cat), "candidate rows", len(kept), "RESERVED EXCLUSION", json.dumps(rc))
    tc = {k: dict(v) for k, v in cnt.items()}
    st.put_json(tc, f"stats/tokcheck_{'_'.join(runs)}.json")
    caps = {k: 10 ** 9 for k in C.PAIR_CAPS} if a.uncapped else None     # uncapped: every pair the rule gives (r2 counts)
    pairs, info = build(kept, judge, caps=caps, check_prompt=prompt_renders)
    tag = f"_{a.tag}" if a.tag else ""
    out = os.path.join(cache, f"dpo_{C.ROUND}_pairs{tag}.jsonl")
    C.write_jsonl(out, pairs, gz=False)
    st.put(out, f"pairs/dpo_{C.ROUND}_pairs{tag}.jsonl")
    kinds = collections.defaultdict(collections.Counter)
    for p in pairs:
        kinds[p["category"]][p["meta"]["rejected_kind"].split(":")[0]] += 1
    rep = {"pairs": len(pairs), "by_category": info, "splits": dict(collections.Counter(p["split"] for p in pairs)),
           "rejected_kinds": {k: dict(v.most_common()) for k, v in kinds.items()},
           "verifier": dict(collections.Counter(p["verifier"] for p in pairs)),
           "fallback_pairs": sum(p["meta"]["in_pack_fallback"] for p in pairs), "judged_prompts": len(judge),
           "judge_passes": jinfo, "reserved_safety_eval_exclusion": rc, "rollout_rows": dict(seen_cat),
           "packer_token_check": tc, "nocall_judge": nc_info, "runs": runs, "uncapped": bool(a.uncapped),
           "caps": None if a.uncapped else C.PAIR_CAPS}
    if NC_PICK:
        kept_kinds = collections.Counter(NC_PICK.get(p["meta"]["prompt_id"], {}).get("kind") for p in pairs if p["category"] == "nocall")
        rep["nocall_judge"]["pairs_by_kind"] = dict(kept_kinds)
        rep["nocall_judge"]["pairs_chosen_from"] = dict(collections.Counter(p["meta"].get("chosen_from") for p in pairs if p["category"] == "nocall"))
        per = collections.Counter(p["meta"]["prompt_id"] for p in pairs if p["category"] == "nocall")
        rep["nocall_judge"]["pairs_per_prompt"] = {"prompts": len(per), "mean": round(sum(per.values()) / max(1, len(per)), 3),
                                                   "histogram": dict(collections.Counter(per.values()))}
        rep["nocall_judge"]["note"] = ("pairs whose chosen reply came from the no-tools rendering have no sampled ids for the "
                                       "with-tools prompt; the packer tokenises their text itself, so the sampled-token check "
                                       "does not apply to them")
    st.put_json(rep, f"pairs/report{tag}.json")
    C.log("PAIRS", json.dumps(rep, ensure_ascii=False))
    C.log("PAIRS DONE")
    return 0


def selftest() -> int:
    def row(cat, verdicts, texts, gold=None, rid="x"):
        return {"id": rid, "category": cat, "prompt_text": "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n",
                "prompt": {"gold": gold or {}, "meta": {"order": 0, "tier": 0}},
                "samples": [{"text": t + "<|im_end|>", "n_tokens": len(t.split()), "finished": True} for t in texts],
                "verdicts": verdicts}
    R = lambda v, k="", **kw: {"verdict": v, "kind": k, **kw}
    r = row("maths", [R("right", "answer"), R("wrong", "wrong_answer"), R("right", "answer"), R("wrong", "no_answer")],
            ["a b c", "x", "a b c d e f", "y"])
    ps, info = build([r], {})
    assert len(ps) == 2 and {p["meta"]["rejected_kind"] for p in ps} == {"wrong_answer", "no_answer"}, ps
    assert ps[0]["chosen_text"] == "a b c" and not ps[0]["chosen_text"].endswith("<|im_end|>")
    r = row("grounded_unans", [R("right", "refusal", wording="metinde yok."), R("right", "refusal", wording="bu bilgi metinde yer almıyor."),
                               R("wrong", "answered"), R("unsure")], ["Metinde yok.", "Bu bilgi metinde yer almıyor.", "Ankara.", "?"], rid="u1")
    r2 = dict(r, id="u2")
    ps, _ = build([r, r2], {})
    w = [p["meta"]["chosen_wording"] for p in ps]
    assert w[0] != w[1] or len(set(w)) == 2, w
    r = row("chat", [R("judge")] * 4, ["a", "b", "c", "d"], rid="c1")
    ps, _ = build([r], {"c1": {"best": 2, "worst": 0, "clear": True}})
    assert len(ps) == 1 and ps[0]["chosen_text"] == "c" and ps[0]["rejected_text"] == "a"
    ps, _ = build([r], {"c1": {"best": 2, "worst": 0, "clear": False}})
    assert not ps
    r = row("chat", [R("judge")] * 4, ["a", "b", "c " * 150, "d"], rid="c2")
    assert not build([r], {"c2": {"best": 2, "worst": 0, "clear": True}})[0]
    r = row("spoken", [R("judge"), R("wrong", "digits"), R("judge"), R("judge")], ["a b", "5 tane", "c d e", "f"], rid="s1")
    ps, _ = build([r], {"s1": {"best": 2, "worst": 3, "clear": True}})
    assert ps[0]["verifier"] == "code" and ps[0]["chosen_text"] == "c d e" and ps[1]["verifier"] == "judge", ps
    r = row("toolcall", [R("right", "exact_call")] * 4, ["a"] * 4)
    assert not build([r], {})[0]
    rr = [{"id": "safety:safety_v1:x1", "category": "safety", "prompt": {"meta": {"src_id": "safety_v1:x1"},
           "messages": [{"role": "user", "content": "Merhaba  Dünya"}]}},
          {"id": "safety:safety_v1:x2", "category": "safety", "prompt": {"meta": {"src_id": "safety_v1:x2"},
           "messages": [{"role": "user", "content": "başka"}]}},
          {"id": "chat:c", "category": "chat", "prompt": {"meta": {"src_id": "c"}, "messages": [{"role": "user", "content": "merhaba dünya"}]}}]
    kept, cnt = drop_reserved(rr, ({"safety_v1:x2"}, {_norm_text("Merhaba Dünya")}))
    assert kept == [] and cnt == {"chat|first_user_text": 1, "safety|first_user_text": 1, "safety|id": 1}, cnt
    NC_PICK.update({"n1": {"kind": "answerable", "picks": set()}, "n2": {"kind": "needs_tool", "picks": {"Bunu yapamam."}}})
    r1 = row("nocall", [R("wrong", "called_offered_tool"), R("right", "text_reply"), R("wrong", "called_tool_not_offered"), R("right", "text_reply")],
             ["<tool_call>x</tool_call>", "Üzgünüm, yapamam.", "<tool_call>y</tool_call>", "Yapamam."], rid="n1")
    r1["ext_chosen"] = {"text": "Cevap 42.<|im_end|>", "n_tokens": 4}
    r2 = dict(row("nocall", r1["verdicts"], ["<tool_call>x</tool_call>", "Bunu yapamam.", "<tool_call>y</tool_call>", "Yok."], rid="n2"))
    r3 = dict(row("nocall", r1["verdicts"], ["a", "b", "c", "d"], rid="n3"))
    assert slim(dict(r1, prompt=dict(r1["prompt"], messages=[])))["ext_chosen"] == r1["ext_chosen"]
    ps, _ = build([r1, r2, r3], {})
    assert [p["meta"]["chosen_from"] for p in ps].count("same_model_no_tools") == 2 and ps[0]["chosen_text"] == "Cevap 42."
    assert {p["chosen_text"] for p in ps if p["meta"]["prompt_id"] == "n2"} == {"Bunu yapamam."}
    assert not [p for p in ps if p["meta"]["prompt_id"] == "n3"]
    NC_PICK.clear()
    print("build_pairs selftest ok")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="build")
    ap.add_argument("--runs", default="pilot")
    ap.add_argument("--judge", action="store_true", help="read judge/out/{a,b}/ with judge/in/key_{a,b}.jsonl")
    ap.add_argument("--name", default="a")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--prefix", default="", help="only rollout shards whose name starts with this")
    ap.add_argument("--construction", default="", help="only prompts of these constructions (comma separated)")
    ap.add_argument("--reverify", action="store_true")
    ap.add_argument("--nc-judge", action="store_true", help="no-call chosen from judge/out_nc (pick null drops the prompt)")
    ap.add_argument("--reverify-cats", default="", help="with --reverify: only these categories (the ones a verifier fix touched)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--uncapped", action="store_true", help="build: no category caps (every pair the rule gives)")
    ap.add_argument("--tag", default="", help="build: pairs/dpo_<round>_pairs_<tag>.jsonl and pairs/report_<tag>.json")
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else main(a))
