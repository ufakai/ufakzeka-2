"""dpo_self_v1 on-policy self rollouts, a vLLM job in /workspace/bench beside rollout.py:

    DPO_OUT=ufakzeka-2/followup_v1/dpo_self/ python selfroll.py --run self_v1 --part 0/6 \
        --model vol:runs/dpo3d/safety_blend/final_hf

Conversations from prompts/conv.jsonl.gz (USER turns only, selfpool.py). Turn by turn, every history is the model's
own: turn 0 of a/b rows gets 1 greedy + 3 sampled replies and one finished, non-looping reply is carried forward; each
follow-up turn gets 1 greedy + 7 sampled replies (2 at T 0.8, 3 at 0.9, 2 at 1.0, top-p 0.95, max_new 2,048), every reply is scored with
the probe v2 rules (score_v2.followup_metrics / rule_v2, as pairs.py), and one rule-passing reply is carried forward to
the next turn. A follow-up turn whose specific stems (selfpool.py) are missing from the own earlier replies ends the
conversation there (stop "mismatch"), as does a turn with no passing reply to carry (stop "no_pass") or a prompt that
leaves under max_new tokens of the 8,192 context (stop "context"). c rows (single long-form request): 1 greedy + 7
sampled at max_new 4,096, scored with the probe's fresh rule.
v2 length slice (--pool len_v2.jsonl.gz, family len_chat from len/lenpool.py): the last user turn gets 1 greedy + 7
sampled replies at max_new 1,024 (a two-turn row carries its own turn-0 reply as above).
Output per part and turn: rollouts/<run>/p<i>of<n>_t<k>.jsonl.gz (every reply with its scores, the carried pick and the
stop reason). A rerun loads the turns already on the object store and goes on from the first missing one."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time

import common as C

C.add_paths()
import score_v2 as SV  # noqa: E402

TEMPS = [(0.80, 2), (0.90, 3), (1.00, 2)]          # 7 sampled replies over T 0.8..1.0
FIRST_TEMPS = [(0.80, 1), (0.90, 1), (1.00, 1)]
TOP_P = 0.95
CTX = 8192
FTYPE = {"continue": "continue", "lengthen": "expand", "rewrite": "rewrite", "shorten": "shorten",
         "question": "question"}
NUM = r"(\d+|bir|tek|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|on bir|on iki)"
PARA_ASK = re.compile(NUM + r"\s+paragraf")
NUMW = dict(SV.NUMW, **{"on bir": 11, "on iki": 12})
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
MUT = str.maketrans({"b": "p", "c": "ç", "d": "t", "ğ": "k", "g": "k"})
END = ("<|im_end|>", "<|endoftext|>")


def stems(text):
    out = set()
    for w in WORD.findall(SV.V1.tr_lower(text)):
        w = re.split(r"['’]", w)[0]
        if len(w) < 4 or w.isdigit():
            continue
        out.add(w.translate(MUT)[:5])
    return out


def body(t):
    for e in END:
        k = t.find(e)
        if k >= 0:
            t = t[:k]
    return t.strip()


def seed(*p):
    return int(hashlib.sha256("|".join(map(str, p)).encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


def asked_paragraphs(user):
    m = PARA_ASK.search(SV.V1.tr_lower(user))
    if not m:
        return None
    a = m.group(1)
    return int(a) if a.isdigit() else NUMW.get(a)


def params_of(move, kind, user):
    if (move == "lengthen" and kind in ("exact", "atleast")) or (move == "shorten" and kind == "count"):
        n = asked_paragraphs(user)
        return {"paragraphs": n} if n else None
    return None


def dup_sentences(reply):
    ss = SV.sentences(reply)
    return len(ss) - len(set(ss))


def judge_followup(move, kind, user, reply, earlier, finished):
    ftype = FTYPE[move]
    m = SV.followup_metrics(reply, earlier, finished)
    if ftype == "question":
        why = ([f"near_dup {m['sim_prev']}"] if m["near_dup"] else []) + (["loop"] if m["loop"] else [])
    else:
        why = SV.rule_v2(ftype, m, user, params_of(move, kind, user))
    if not finished and "hit_max" not in why:
        why.append("hit_max")
    if not reply:
        why.append("empty")
    m["dup_sent"] = dup_sentences(reply)
    return why, m


def judge_fresh(asked, reply, finished):
    ps = SV.paragraphs_v2(reply)
    blocks = [b for b in SV.V1.paragraphs(reply) if len(b.split()) >= 8]
    lp, _, _ = SV.loop_of(reply)
    why = []
    if asked and len(ps) < math.ceil(0.9 * asked):
        why.append(f"paragraphs {len(ps)} < 0.9x{asked}")
    if lp:
        why.append("loop")
    if not finished:
        why.append("hit_max")
    if not reply:
        why.append("empty")
    return why, {"paragraphs": len(ps), "blocks": len(blocks), "asked": asked, "words": len(reply.split()),
                 "loop": lp, "dup_sent": dup_sentences(reply), "hit_max": not finished}


def first_ok(reply, finished, ln):
    """A turn-0 reply that may be carried as history: finished, no loop, no repeated sentence, the asked paragraphs."""
    if not reply or not finished or SV.loop_of(reply)[0] or dup_sentences(reply):
        return False
    if (ln or {}).get("kind") == "para" and ln.get("n"):
        return len(SV.paragraphs_v2(reply)) >= math.ceil(0.9 * ln["n"])
    return True


def pick(cands, need):
    """Index to carry forward: among candidate (index, words) pairs, those whose text covers the stems `need`; the one
    nearest the median length of all candidates (ties: lower index, i.e. greedy first)."""
    if not cands:
        return None
    med = statistics.median(w for _, w, _ in cands)
    cov = [(i, w) for i, w, st in cands if need <= st]
    if not cov:
        return None
    return min(cov, key=lambda x: (abs(x[1] - med), x[0]))[0]


class Roller:
    def __init__(self, model):
        import rollout as R
        self.gen = R.Gen("vllm", model)
        self.model_info = self.gen.model_info

    def generate(self, reqs):
        """reqs: [(prompt_text, [(temperature, n)], max_new)] -> per request a list of sample dicts. No per-request
        seed: seeded requests make vLLM's sampler loop per request on the CPU (measured 8.8k tok/s at 23% GPU use on
        an H100 in the first launch); the texts and settings are recorded, which is what the pairs need."""
        from vllm import SamplingParams, TokensPrompt
        g = self.gen
        prompts, sps, owner = [], [], []
        for k, (txt, settings, max_new) in enumerate(reqs):
            ids = g.ids(txt)
            for t, n in settings:
                prompts.append(TokensPrompt(prompt_token_ids=ids))
                sps.append(SamplingParams(n=n, temperature=t, top_p=(TOP_P if t > 0 else 1.0), top_k=-1,
                                          max_tokens=max_new, stop_token_ids=g.eos, skip_special_tokens=False,
                                          detokenize=False))
                owner.append((k, t))
        outs = g.llm.generate(prompts, sps, use_tqdm=False)
        res = [[] for _ in reqs]
        for (k, t), o in zip(owner, outs):
            for c in o.outputs:
                toks = list(c.token_ids)
                fin = bool(toks) and toks[-1] in g.eos
                res[k].append({"text": body(g.decode(toks)), "finished": fin, "n_tokens": len(toks), "temp": t,
                               "idx": len(res[k])})
        return res


def main(a):
    st = C.store()
    cache = os.path.join(C.HERE, "cache_dpo")
    os.makedirs(cache, exist_ok=True)
    pp = os.path.join(cache, os.path.basename(a.pool))
    if not os.path.exists(pp):
        st.get(C.OUT + "prompts/" + a.pool, pp)
    convs = list(C.read_jsonl(pp))
    i, n = (int(x) for x in a.part.split("/"))
    convs = [c for k, c in enumerate(convs) if k % n == i]
    C.log("part", a.part, "conversations", len(convs))
    R = Roller(a.model)
    hist = {c["id"]: [] for c in convs}          # own messages so far
    alive = {c["id"] for c in convs}
    byid = {c["id"]: c for c in convs}
    maxt = max(len(c["users"]) for c in convs)
    tot_tok, tot_s = 0, 0.0
    for t in range(maxt):
        key = f"rollouts/{a.run}/p{i}of{n}_t{t}.jsonl.gz"
        local = os.path.join(C.HERE, "out_self", os.path.basename(key))
        os.makedirs(os.path.dirname(local), exist_ok=True)
        if st.head(C.OUT + key):
            st.get(C.OUT + key, local)
            rows = list(C.read_jsonl(local))
            C.log("turn", t, "loaded from the object store", len(rows))
        else:
            todo = [byid[cid] for cid in sorted(alive) if len(byid[cid]["users"]) > t]
            reqs, meta = [], []
            for c in todo:
                msgs = hist[c["id"]] + [{"role": "user", "content": c["users"][t]}]
                txt = R.gen.render(msgs, None)
                fam = c["family"]
                lenfam = fam.startswith("len_")       # v2 length slice: short chat, finished replies only
                max_new = 4096 if fam == "fu_c_long" else 1024 if lenfam else 2048
                if len(R.gen.ids(txt)) + max_new > CTX:
                    meta.append((c, msgs, txt, "context"))
                    continue
                last = t == len(c["users"]) - 1
                temps = TEMPS if (t > 0 or fam == "fu_c_long" or (lenfam and last)) else FIRST_TEMPS
                sets = [(0.0, 1)] + list(temps)
                reqs.append((txt, sets, max_new))
                meta.append((c, msgs, txt, None))
            t0 = time.time()
            outs = R.generate(reqs) if reqs else []
            dt = time.time() - t0
            ntok = sum(x["n_tokens"] for o in outs for x in o)
            tot_tok += ntok
            tot_s += dt
            rows, it = [], iter(outs)
            for c, msgs, txt, stop in meta:
                row = {"id": c["id"], "family": c["family"], "turn": t, "move": c["moves"][t],
                       "kind": c["kinds"][t], "messages": msgs, "prompt_text": txt, "samples": [], "pick": None,
                       "stop": stop}
                if stop:
                    rows.append(row)
                    continue
                ss = next(it)
                earlier = [m["content"] for m in hist[c["id"]] if m["role"] == "assistant"]
                for s in ss:
                    if c["family"] == "fu_c_long":
                        s["why"], s["metrics"] = judge_fresh((c.get("len") or {}).get("n"), s["text"], s["finished"])
                    elif t == 0:
                        s["why"] = [] if first_ok(s["text"], s["finished"], c.get("len")) else ["not_carryable"]
                        s["metrics"] = {"words": len(s["text"].split())}
                    else:
                        s["why"], s["metrics"] = judge_followup(c["moves"][t], c["kinds"][t], c["users"][t], s["text"],
                                                                earlier, s["finished"])
                row["samples"] = ss
                if c["family"] != "fu_c_long" and t + 1 < len(c["users"]):
                    need = set(c["specific"][t])          # stems the next user turn takes from earlier replies
                    own_prev = set().union(*(stems(e) for e in earlier)) if earlier else set()
                    cands = [(k, len(s["text"].split()), own_prev | stems(s["text"])) for k, s in enumerate(ss)
                             if not s["why"] and not s["metrics"].get("dup_sent")]
                    row["pick"] = pick(cands, need)
                    if row["pick"] is None:
                        row["stop"] = "no_pass" if not cands else "mismatch"
                        row["missing"] = sorted(need - set().union(*(x[2] for x in cands))) if cands else []
                rows.append(row)
            C.write_jsonl(local, rows)
            st.put(local, key)
            stops = {}
            for r in rows:
                stops[r["stop"] or "-"] = stops.get(r["stop"] or "-", 0) + 1
            C.log("turn", t, "rows", len(rows), "requests", len(reqs), "tokens", ntok, f"{dt:.0f}s",
                  f"{ntok / max(dt, 1e-6):.0f} tok/s", "stops", json.dumps(stops))
        for r in rows:
            c = byid[r["id"]]
            if r["pick"] is None or t + 1 >= len(c["users"]):
                alive.discard(r["id"])
                continue
            hist[r["id"]] = r["messages"] + [{"role": "assistant", "content": r["samples"][r["pick"]]["text"]}]
    st.put_json({"part": a.part, "model": R.model_info, "tokens": tot_tok, "seconds": round(tot_s),
                 "tok_per_s": round(tot_tok / max(tot_s, 1e-6)), "t": time.time()},
                f"rollouts/{a.run}/speed/p{i}of{n}.json")
    C.log(f"SELFROLL DONE {a.run} part {a.part} tokens {tot_tok} seconds {tot_s:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool", default="conv.jsonl.gz", help="file under prompts/ (v2 length slice: len_v2.jsonl.gz)")
    main(ap.parse_args())
