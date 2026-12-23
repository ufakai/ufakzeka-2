"""Prompt pool of the dpo_self_v3 tool guard slice, on a CPU server:

    cd $WORK && PYTHONPATH=. venv/bin/python dpo_self/tool/toolpool.py [--stats]

Source: sft_pack_v2 TRAIN split, family tools (every source of the family). One target = one assistant turn of a row:
the prompt is the row's own history up to that turn, decoded from the pack's tokens (system text with the tool list,
user turns, earlier assistant turns and tool responses as stored), ending with the assistant header. The gold reply
at the target turn is used only as a label: "call" when it holds a <tool_call>, else "text"; for call turns the gold
tool names (and arguments) are kept as the label the pair rule checks a call against. No gold reply text goes out.
Turn types (by the message before the target): after_tool (a tool response), after_tool_err (a tool response that
reports an error), first_user (first user turn), later_user (a later user turn in a tool conversation).
Text targets whose gold announces an action ("let me", "I'll check", "bakayım" ...) are left out: there a call may be
right and a pair would punish it. Language: tr when the user turns hold Turkish letters or common Turkish words.
Evaluation guard (a row with any hit is dropped): build_pack.EvalGuard (probe v1/v2, long-document check, wildchat_tr_v1),
everyday_v1 user turns (exact and 8-gram), the short-default line's prompts (chat_with_tools_v1, chat_with_tools_ho_v1)
and all of pref_prompts_v1 (exact and 8-gram), the identity check's turns, the tool evaluation sets the gates measure
(tools / tools_fair / tools_none queries of chat_data_v1: exact and 8-gram, and the function_calling_20k rows they come
from by row index; val_tools = the pack's val split: every val row's user turns exact, and its id). Prompts equal to an
r2f anchor prompt are dropped (no doubled prompt). At most 2 targets per conversation (4 for toucan and nemotron
agentic, the multi-turn sources where the regression shows).
Output dpo_self/tool/pool/tool_pool.jsonl.gz (rows: id, src_id, source, lang, ttype, gold_kind, gold_calls,
prev_calls, tool_resp, prompt_text, n_prompt_tokens), report.json."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))     # $WORK
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "dpo_self"))
sys.path.insert(0, os.path.join(HERE, "dpo_self", "len"))
import build_pack as BP  # noqa: E402
from selfpool import EverydayGuard  # noqa: E402
from lenpool import GateGuard, IDENTITY, norm  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

SFT = os.path.join(BP.SRC, "pack/sft_pack_v2")
D = os.path.join(HERE, "dpo_self", "tool")
OUT = os.path.join(D, "pool")
MAX_PROMPT = 7400            # tokens; leaves 512 new tokens plus room inside the 8,192 pack limit
PER_CONV = 2
PER_CONV_AGENTIC = {"toucan": 4, "nemotron_sft_agentic_v4": 4}   # the multi-turn agentic sources where the regression shows
# targets per (gold kind, turn type), split by language (tr share asked where the supply allows)
QUOTA = {("text", "after_tool"): 1500, ("text", "after_tool_err"): 350, ("text", "later_user"): 1100,
         ("text", "first_user"): 450, ("call", "after_tool"): 550, ("call", "after_tool_err"): 130,
         ("call", "later_user"): 500, ("call", "first_user"): 420}
TR_SHARE = 0.55
# wave 2 (TOOL_WAVE=2, after the first build's read40): fresh text turns only, not in wave 1, favouring
# Turkish rows and turns after a tool result or error -> pool/tool_pool_w2.jsonl.gz, report_w2.json
WAVE = int(os.environ.get("TOOL_WAVE", "1"))
QUOTA2 = {("text", "after_tool", "tr"): 2200, ("text", "after_tool_err", "tr"): 700, ("text", "after_tool", "en"): 1400,
          ("text", "later_user", "en"): 180, ("text", "later_user", "tr"): 800}
TR_CHARS = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
TR_WORDS = re.compile(r"\b(ve|bir|bu|için|ile|ne|mı|mi|mu|mü|bana|lütfen|nasıl|neden|var|yok|misin|mısın|olarak)\b", re.I)
ERR = re.compile(r"\"error\"|\berror\b|\bhata\b|\bhatası\b|failed|exception|not found|bulunamadı|invalid|geçersiz|"
                 r"başarısız|unauthorized|timed? ?out|zaman aşımı", re.I)
PROMISE = re.compile(r"(?i)\b(let me|i'll (check|look|search|get|find|call|use|run|fetch)|i will (check|look|search|get|"
                     r"find|call|use|run|fetch)|i'm going to|one moment|bakayım|bakalım|kontrol edeyim|arayayım|"
                     r"getireyim|sorgulayayım|hemen (bakıyorum|kontrol|arıyorum|getiriyorum)|şimdi (bakıyorum|"
                     r"kontrol ediyorum)|bir saniye|bir dakika)")


def spans_from_mask(mask):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def parse_calls(text):
    """(name, args) of every <tool_call> block that parses (label use only)."""
    out = []
    for raw in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        try:
            o = json.loads(raw)
            if isinstance(o, dict) and isinstance(o.get("name"), str):
                out.append([o["name"], o.get("arguments", {})])
        except json.JSONDecodeError:
            pass
    return out


def is_tr(users):
    t = " ".join(users)
    return bool(TR_CHARS.search(t)) or len(TR_WORDS.findall(t)) >= 2


class ToolEvalGuard:
    def __init__(self, tok):
        d = json.load(open(os.path.join(D, "evalguard", "tool_eval_items.json"), encoding="utf-8"))
        self.turns, self.grams = set(), set()
        for it in d["tools"] + d["tools_none"]:
            self._add(it["query"])
        self.fc_rows = {int(it["row"]) for it in d["tools"]}
        # pack val split (val_tools and every other val family): user turns exact, ids
        self.val_ids, self.val_turns = set(), set()
        stem = os.path.join(SFT, "val-00000")
        toks = np.fromfile(stem + ".tokens.u16", dtype="<u2")
        ends = np.fromfile(stem + ".ends.i64", dtype="<i8")
        for k, ln in enumerate(open(stem + ".meta.jsonl", encoding="utf-8")):
            m = json.loads(ln)
            self.val_ids.add(m.get("id"))
            s, e = (0 if k == 0 else int(ends[k - 1])), int(ends[k])
            for r, c in BP.split_text(tok, toks[s:e]):
                if r == "user":
                    w = BP.words(c)
                    if len(w) >= 3:
                        self.val_turns.add(" ".join(w))

    def _add(self, t):
        w = BP.words(t)
        if len(w) >= 3:
            self.turns.add(" ".join(w))
        for k in range(len(w) - 7):
            self.grams.add(" ".join(w[k:k + 8]))

    def hit(self, meta, users):
        if meta.get("id") in self.val_ids:
            return "val_id"
        sid = meta.get("id", "")
        if meta.get("source") == "function_calling_20k":
            m = re.search(r"#(\d+)", sid)
            if m and int(m.group(1)) in self.fc_rows:
                return "tools_eval_row"
        for u in users:
            w = BP.words(u)
            j = " ".join(w)
            if len(w) >= 3 and j in self.turns:
                return "tools_eval_exact"
            if len(w) >= 3 and j in self.val_turns:
                return "val_turn_exact"
            if len(w) < 400 and any(" ".join(w[k:k + 8]) in self.grams for k in range(len(w) - 7)):
                return "tools_eval_8gram"
        return None


def anchor_prompts():
    out = set()
    for ln in open(os.path.join(HERE, "dpo_fu", "r2f_pairs.jsonl"), encoding="utf-8"):
        out.add(hashlib.sha256(json.loads(ln)["prompt_text"].encode()).hexdigest())
    return out


def h64(*p):
    return int.from_bytes(hashlib.sha256("|".join(map(str, p)).encode()).digest()[:8], "big")


def main(stats=False):
    os.makedirs(OUT, exist_ok=True)
    tok = Tokenizer.from_file(os.path.join(SFT, "tokenizer.json"))
    guard, eguard, gguard, tguard = BP.EvalGuard(), EverydayGuard(), GateGuard(), ToolEvalGuard(tok)
    anchors = anchor_prompts()
    pack = BP.SftPack(SFT)
    drops, supply = collections.Counter(), collections.Counter()
    cands = collections.defaultdict(list)      # (gold kind, ttype, lang) -> [target]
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
        lang = "tr" if is_tr(users) else "en"
        tl = []
        for k, (a, b) in enumerate(spans_from_mask(mask.tolist())):
            if a > MAX_PROMPT:
                drops["turn:prompt_too_long"] += 1
                continue
            ptxt = tok.decode(ids[:a].tolist(), skip_special_tokens=False)
            if not ptxt.endswith("<|im_start|>assistant\n"):
                drops["turn:not_assistant_header"] += 1
                continue
            gold = tok.decode(ids[a:b].tolist(), skip_special_tokens=False)
            kind = "call" if "<tool_call>" in gold else "text"
            hist = BP.split_text(tok, ids[:a])
            hist = [(r, c) for r, c in hist if r != "assistant" or c.strip()]   # the open assistant header
            if hist and hist[-1][0] == "assistant" and not hist[-1][1].strip():
                hist = hist[:-1]
            prev = hist[-1] if hist else (None, "")
            nprev_asst = sum(1 for r, _ in hist if r == "assistant")
            if prev[0] == "tool":
                ttype = "after_tool_err" if ERR.search(prev[1][:2000]) else "after_tool"
            elif prev[0] == "user":
                ttype = "first_user" if nprev_asst == 0 else "later_user"
            else:
                drops["turn:no_prev"] += 1
                continue
            if kind == "text" and PROMISE.search(gold):
                drops["turn:text_gold_announces_action"] += 1
                continue
            h = hashlib.sha256(ptxt.encode()).hexdigest()
            if h in anchors:
                drops["turn:r2f_anchor_prompt"] += 1
                continue
            if h in seen:
                drops["turn:duplicate_prompt"] += 1
                continue
            seen.add(h)
            prev_calls = [c for r, t in hist if r == "assistant" for c in parse_calls(t)]
            tl.append({"id": f"tg:{m['id']}#t{k}", "src_id": m["id"], "source": m.get("source"), "lang": lang,
                       "ttype": ttype, "gold_kind": kind, "gold_calls": parse_calls(gold) if kind == "call" else [],
                       "prev_calls": prev_calls, "tool_resp": prev[1][:4000] if prev[0] == "tool" else "",
                       "prompt_text": ptxt, "n_prompt_tokens": int(a), "turn": k})
        for t in tl:
            supply[(t["gold_kind"], t["ttype"], t["lang"])] += 1
        # at most PER_CONV targets of a conversation, seeded
        tl.sort(key=lambda t: h64("dself3tool", t["id"]))
        for t in tl[:PER_CONV_AGENTIC.get(m.get("source"), PER_CONV)]:
            cands[(t["gold_kind"], t["ttype"], t["lang"])].append(t)
    rep = {"drops": dict(sorted(drops.items())),
           "supply_targets": {"|".join(k): v for k, v in sorted(supply.items())},
           "after_per_conv_cap": {"|".join(k): len(v) for k, v in sorted(cands.items())},
           "cands_by_source": {"|".join(k): dict(collections.Counter(t["source"] for t in v).most_common())
                               for k, v in sorted(cands.items())}}
    if stats:
        print(json.dumps(rep, indent=1))
        return
    out, got = [], collections.Counter()
    if WAVE == 2:
        used = set()
        with gzip.open(os.path.join(OUT, "tool_pool.jsonl.gz"), "rt", encoding="utf-8") as f:
            for ln in f:
                used.add(json.loads(ln)["id"])
        for (kind, tt, lang), q in QUOTA2.items():
            pool = sorted([t for t in cands[(kind, tt, lang)] if t["id"] not in used],
                          key=lambda t: h64("dself3pick2", t["id"]))
            bysrc = collections.defaultdict(list)
            for t in pool:
                bysrc[t["source"]].append(t)
            take, lists = [], [bysrc[s_] for s_ in sorted(bysrc)]
            while len(take) < q and any(lists):
                for li in lists:
                    if li and len(take) < q:
                        take.append(li.pop(0))
            out += take
            got[f"{kind}|{tt}|{lang}"] += len(take)
    for (kind, tt), q in (QUOTA.items() if WAVE == 1 else []):
        tr = sorted(cands[(kind, tt, "tr")], key=lambda t: h64("dself3pick", t["id"]))
        en = sorted(cands[(kind, tt, "en")], key=lambda t: h64("dself3pick", t["id"]))
        ntr = min(len(tr), round(q * TR_SHARE))
        nen = min(len(en), q - ntr)
        ntr = min(len(tr), q - nen)
        # source spread: round robin over the sources of a cell (seeded order inside a source), so the agentic
        # multi-turn sources where the regression shows are not crowded out by the large augmentation sources
        for lang, pool, k in (("tr", tr, ntr), ("en", en, nen)):
            bysrc = collections.defaultdict(list)
            for t in pool:
                bysrc[t["source"]].append(t)
            take, lists = [], [bysrc[s] for s in sorted(bysrc)]
            while len(take) < k and any(lists):
                for li in lists:
                    if li and len(take) < k:
                        take.append(li.pop(0))
            out += take
            got[f"{kind}|{tt}|{lang}"] += len(take)
    out.sort(key=lambda t: h64("dself3order", t["id"]))
    p = os.path.join(OUT, "tool_pool.jsonl.gz" if WAVE == 1 else "tool_pool_w2.jsonl.gz")
    with gzip.open(p + ".tmp", "wt", encoding="utf-8") as f:
        for t in out:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    os.replace(p + ".tmp", p)
    rep["picked"] = dict(sorted(got.items()))
    rep["rows"] = len(out)
    rep["by_source"] = dict(collections.Counter(t["source"] for t in out).most_common())
    rep["prompt_tokens_mean"] = round(sum(t["n_prompt_tokens"] for t in out) / max(1, len(out)))
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    rep["sha256"] = h
    json.dump(rep, open(os.path.join(OUT, "report.json" if WAVE == 1 else "report_w2.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main("--stats" in sys.argv)
