"""Prompt pool of the dpo_self_v2 short-answer length-control slice, on a CPU server:

    cd $WORK && PYTHONPATH=. venv/bin/python dpo_self/len/lenpool.py [--stats]

Source: sft_pack_v2 TRAIN split, family chat, sources of ordinary chat requests (LEN_SOURCES;
translated instruction sets capped by SRC_CAP). Only USER turns go
out; no assistant text. Two shapes:
  single: the first user turn of a row (any row length) as a one-turn conversation;
  two-turn: rows with at least two user turns, the first two user turns; the rollout carries the model's own reply to
    turn 0 and samples turn 1. "specific" = stems of user turn 1 that occur in the stored reply to turn 0, not in user
    turn 0 and not generic (df >= GENERIC_DF over all second turns); the rollout drops the row if its own turn-0 reply
    lacks them (the turn refers to something only the stored reply held). Single stems only, never reply text.
Prompt rules (the slice must not teach shortness where length is asked): 3 to 120 words; no length or detail request
(build_pack.LEN_REQ plus DETAIL); no long-form writing task (WRITE_TASK: story, essay, letter, list, plan, code ...);
no pasted text (a line break block over 40 words); no custom system prompt; no tool turn.
The stored reply's word count is used only as a brevity signal of the request (BRIEF_MAX), never its text.
Evaluation guard (a row with any hit is dropped): build_pack.EvalGuard (probe v1/v2, long-document check), every
everyday_v1 user turn (exact and 8-gram), the 400 prompts the short-default length line measures (chat_with_tools_v1 =
pref_prompts_v1 chat part, chat_with_tools_ho_v1 = SFT v2 val first turns) and all of pref_prompts_v1 (exact and
8-gram), the identity check's turns (exact, and any "benim adım ..." opener), WildChat-derived sources (none in
LEN_SOURCES). r2f anchor user turns (exact) are dropped so no anchor prompt is doubled; duplicates by normalised text.
Output dpo_self/len/pool/len_conv.jsonl.gz (selfroll.py conversation rows, family len_chat), report.json.
Wave 2 (LEN_WAVE=2 LEN_N_SINGLE=4700 LEN_N_TWO=0): new single-turn rows only -> len_conv2.jsonl.gz, report2.json."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))     # $WORK
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "dpo_self"))
import build_pack as BP  # noqa: E402
from selfpool import EverydayGuard, stems  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

SFT = os.path.join(BP.SRC, "pack/sft_pack_v2")
D = os.path.join(HERE, "dpo_self", "len")
OUT = os.path.join(D, "pool")
LEN_SOURCES = {"chat_v1", "soap_everyday_conversations", "turkish_chat_max_25k", "lavoir_dialogues_tr", "aya_dataset_tr",
               "turkce_atlas_instruct", "soap_turkish_instructions"}
SRC_CAP = {"soap_turkish_instructions": 700, "aya_dataset_tr": 300}   # translated instruction sets: a minority
N_SINGLE = int(os.environ.get("LEN_N_SINGLE", "3800"))
N_TWO = int(os.environ.get("LEN_N_TWO", "900"))
BRIEF_MAX = 150          # stored reply of the turn at most this many words (brevity signal of the request only)
GENERIC_DF = 60
DETAIL = re.compile(r"ayrıntı|detay|uzun uzun|uzunca|kapsamlı|derinlemesine|her şeyi|tüm (yönleri|detay)|adım adım|"
                    r"madde madde|maddeler halinde|liste(le|si)|tablo|açıkla(r mısın)? (detaylı|ayrıntılı)|genişlet|"
                    r"daha fazla (bilgi|detay|anlat)|devam et|uzat|örnekler(le)? (ver|açıkla)|birkaç örnek|"
                    r"\bstep by step\b|in detail|\bexplain\b")
WRITE_TASK = re.compile(r"(hikaye|hikâye|öykü|masal|makale|deneme|kompozisyon|şiir|şarkı sözü|mektup|e-?posta|mail|"
                        r"dilekçe|senaryo|diyalog|blog|yazı|metin|rapor|özgeçmiş|cv|sunum|konuşma metni|tanıtım|slogan(lar)?|"
                        r"plan(ı|ını)?|program(ı)?|menü|tarif|liste|kod|fonksiyon|script|python|javascript|sql|html|"
                        r"essay|story|poem|letter|code)\b")
WRITE_VERB = re.compile(r"\byaz|hazırla|oluştur|tasarla|kurgula|çevir|özetle|düzenle|write|draft|translate|summari")
IDENTITY = {"merhaba", "benim adim ne", "benim adım ne", "ben kimim", "adımı hatırlıyor musun", "bana adımla hitap et"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def norm(t):
    return " ".join(BP.words(t))


class GateGuard:
    """The short-default length line's 400 prompts and all of pref_prompts_v1: exact and 8-gram."""

    def __init__(self):
        self.turns, self.grams, self.n = set(), set(), 0
        g = os.path.join(D, "evalguard")
        for f, key in (("chat_with_tools_v1.json", "items"), ("chat_with_tools_ho_v1.json", "items"),
                       ("pref_prompts_v1.json", "prompts")):
            for it in json.load(open(os.path.join(g, f), encoding="utf-8"))[key]:
                for m in it["messages"]:
                    if m["role"] != "user":
                        continue
                    w = BP.words(m["content"])
                    self.n += 1
                    if len(w) >= 2:
                        self.turns.add(" ".join(w))
                    for k in range(len(w) - 7):
                        self.grams.add(" ".join(w[k:k + 8]))

    def hit(self, users):
        for u in users:
            w = BP.words(u)
            if len(w) >= 2 and " ".join(w) in self.turns:
                return "lengate_exact"
            if any(" ".join(w[k:k + 8]) in self.grams for k in range(len(w) - 7)):
                return "lengate_8gram"
        return None


def anchor_users():
    out = set()
    for ln in open(os.path.join(HERE, "dpo_fu", "r2f_pairs.jsonl"), encoding="utf-8"):
        pt = json.loads(ln)["prompt_text"]
        for p in pt.split("<|im_start|>user\n")[1:]:
            out.add(norm(p.split("<|im_end|>")[0]))
    return out


def prompt_ok(u, first):
    lu = BP.tr_lower(u)
    w = BP.words(u)
    if not (3 <= len(w) <= 120):
        return "words"
    if BP.LEN_REQ.search(lu) or DETAIL.search(lu):
        return "length_or_detail_request"
    if WRITE_TASK.search(lu) and WRITE_VERB.search(lu):
        return "writing_task"
    if any(len(b.split()) > 40 for b in u.split("\n\n")) and "\n" in u.strip():
        return "pasted_text"
    if "```" in u or "<tool" in u:
        return "code_or_tool"
    n = norm(u)
    if n in IDENTITY or n.startswith("benim adım") or n.startswith("benim adim"):
        return "identity"
    return None


def main(stats=False):
    os.makedirs(OUT, exist_ok=True)
    guard, eguard, gguard = BP.EvalGuard(), EverydayGuard(), GateGuard()
    anchors = anchor_users()
    pack = BP.SftPack(SFT)
    tok = Tokenizer.from_file(os.path.join(SFT, "tokenizer.json"))
    order = BP.seeded(list(range(len(pack.rows))), "dpo_self2_len")
    drops, src_c = collections.Counter(), collections.Counter()
    single, two, seen = [], [], set()
    wave = int(os.environ.get("LEN_WAVE", "1"))
    skip_ids = set()
    if wave > 1:      # later waves: single-turn only, rows of earlier waves left out (ids and prompt texts)
        for w in range(1, wave):
            f = os.path.join(OUT, "len_conv.jsonl.gz" if w == 1 else f"len_conv{w}.jsonl.gz")
            for ln in gzip.open(f, "rt", encoding="utf-8"):
                r = json.loads(ln)
                skip_ids.add(r["id"][len("len:"):])
                seen.add(tuple(norm(u) for u in r["users"]))
    brief_w = []
    for i in order:
        if len(single) >= N_SINGLE and len(two) >= N_TWO:
            break
        _, _, n, m = pack.rows[i]
        if m.get("id") in skip_ids:
            continue
        if m.get("family") != "chat" or m.get("source") not in LEN_SOURCES or n > 4096:
            continue
        if src_c[m["source"]] >= SRC_CAP.get(m["source"], 10 ** 9):
            continue
        ids, _ = pack.example(i)
        turns = BP.split_text(tok, ids)
        if any(r == "tool" for r, _ in turns) or any(r == "system" and c.strip() and "ufakzeka" not in c
                                                       for r, c in turns):
            drops["custom_system_or_tool"] += 1
            continue
        conv = [(r, c) for r, c in turns if r in ("user", "assistant")]
        if len(conv) < 2 or conv[0][0] != "user" or conv[1][0] != "assistant":
            drops["shape"] += 1
            continue
        users = [c for r, c in conv if r == "user"]
        asst = [c for r, c in conv if r == "assistant"]
        want_two = len(users) >= 2 and len(asst) >= 2 and len(two) < N_TWO and h64_pick(m["id"])
        k = 2 if want_two else 1
        if k == 1 and len(single) >= N_SINGLE:
            continue
        us = users[:k]
        why = None
        for j, u in enumerate(us):
            why = why or prompt_ok(u, j == 0)
        if not why and len(asst[k - 1].split()) > BRIEF_MAX:
            why = "stored_reply_long"
        why = why or guard.hit({"messages": [{"role": "user", "content": u} for u in us]}) or eguard.hit(us) \
            or gguard.hit(us)
        if not why and any(norm(u) in anchors for u in us):
            why = "r2f_anchor_prompt"
        key = tuple(norm(u) for u in us)
        if not why and key in seen:
            why = "duplicate"
        if why:
            drops[f"{'two' if k == 2 else 'single'}:{why}"] += 1
            continue
        seen.add(key)
        brief_w.append(len(asst[k - 1].split()))
        src_c[m["source"]] += 1
        row = {"id": f"len:{m['id']}", "family": "len_chat", "subtype": "two" if k == 2 else "single",
               "source": m["source"], "users": us, "moves": ["first", "question"][:k], "kinds": [None] * k,
               "len": None, "specific": [], "_teach0": asst[0] if k == 2 else None}
        (two if k == 2 else single).append(row)
    # specific stems of turn 1 of the two-turn rows (generic = df over all second turns)
    df = collections.Counter()
    for r in two:
        df.update(stems(r["users"][1]))
    generic = {s for s, c in df.items() if c >= GENERIC_DF}
    nspec = collections.Counter()
    for r in two:
        s = sorted((stems(r["users"][1]) & stems(r["_teach0"])) - stems(r["users"][0]) - generic)
        r["specific"] = [s]
        nspec["specific" if s else "generic"] += 1
    rows = single + two
    for r in rows:
        r.pop("_teach0", None)
    rows.sort(key=lambda r: BP.h64("len_order", r["id"]))
    rep = {"rows": len(rows), "single": len(single), "two": len(two), "two_specific": dict(nspec),
           "sources": dict(src_c), "drops": dict(drops), "generic_stems": len(generic),
           "eval_gate_turns": gguard.n, "r2f_anchor_user_turns": len(anchors),
           "stored_reply_words_p10_p50_p90": pct(brief_w)}
    if not stats:
        path = os.path.join(OUT, "len_conv.jsonl.gz" if wave == 1 else f"len_conv{wave}.jsonl.gz")
        with gzip.open(path + ".tmp", "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
        rep["sha256"] = sha(path)
        json.dump(rep, open(os.path.join(OUT, "report.json" if wave == 1 else f"report{wave}.json"), "w"), indent=1,
                  ensure_ascii=False)
    else:
        for r in rows[:25]:
            print(r["subtype"], r["source"], " || ".join(u.replace("\n", " ")[:160] for u in r["users"]))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    print("LEN POOL DONE")


def h64_pick(i):
    return BP.h64("len_two", i) % 3 == 0


def pct(v):
    v = sorted(v)
    return [v[int(q * (len(v) - 1))] for q in (0.1, 0.5, 0.9)] if v else []


if __name__ == "__main__":
    main("--stats" in sys.argv)
