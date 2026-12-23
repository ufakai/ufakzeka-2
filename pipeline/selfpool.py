"""Conversation pool of dpo_self_v1, on a CPU server beside build_pack.py:

    cd $WORK && PYTHONPATH=. venv/bin/python dpo_self/selfpool.py

From pack/followup_v1/gen/{a,b,c}.jsonl only the USER turns are kept (a, b: first request plus every follow-up user
turn; c: the single long-form request, rows asking for a paragraph count only); no assistant text of the generated rows
goes into the output. For each follow-up turn a list of "specific" word stems is stored: stems of the user turn that
occur in the teacher's earlier replies of that row, in no earlier user turn of the row, and that are not generic
follow-up vocabulary (document frequency over all follow-up user turns >= GENERIC_DF). The rollout job drops a
follow-up turn whose specific stems are missing from the model's own earlier replies (the turn refers to something
only the teacher's text held). Single stems, never reply text.
Evaluation guard: build_pack.EvalGuard (probe v1/v2 turns exact or 8-gram, long-document check) plus every
everyday_v1 user turn (exact word sequence, and 8-grams); a row with any hit is dropped whole.
Output dpo_self/pool/conv.jsonl.gz, report.json."""
from __future__ import annotations

import collections
import gzip
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # $WORK
sys.path.insert(0, HERE)
import build_pack as BP  # noqa: E402

GEN = os.path.join(BP.SRC, "pack/followup_v1/gen")
OUT = os.path.join(HERE, "dpo_self", "pool")
EVERYDAY = os.path.join(HERE, "dpo_self", "everyday_v1.jsonl")
GENERIC_DF = 100
MUT = str.maketrans({"b": "p", "c": "ç", "d": "t", "ğ": "k", "g": "k"})


def stems(text):
    out = set()
    for w in BP.words(text):
        w = re.split(r"['’]", w)[0]
        if len(w) < 4 or w.isdigit():
            continue
        out.add(w.translate(MUT)[:5])
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class EverydayGuard:
    def __init__(self):
        self.turns, self.grams = set(), set()
        for ln in open(EVERYDAY, encoding="utf-8"):
            for t in json.loads(ln)["turns"]:
                w = BP.words(t)
                if len(w) >= 2:
                    self.turns.add(" ".join(w))
                for k in range(len(w) - 7):
                    self.grams.add(" ".join(w[k:k + 8]))

    def hit(self, users):
        for u in users:
            w = BP.words(u)
            if len(w) >= 2 and " ".join(w) in self.turns:
                return "everyday_turn_exact"
            if any(" ".join(w[k:k + 8]) in self.grams for k in range(len(w) - 7)):
                return "everyday_turn_8gram"
        return None


def main():
    os.makedirs(OUT, exist_ok=True)
    guard, eguard = BP.EvalGuard(), EverydayGuard()
    man = json.load(open(os.path.join(GEN, "MANIFEST.json")))
    rows, rep, drops = [], {"gen_sha256": {}}, collections.Counter()
    for f in ("a.jsonl", "b.jsonl", "c.jsonl"):
        p = os.path.join(GEN, f)
        got = sha(p)
        if not got.startswith(man["files"][f]["sha256"]):
            raise SystemExit(f"HASH MISMATCH {f}")
        rep["gen_sha256"][f] = got
        for ln in open(p, encoding="utf-8"):
            r = json.loads(ln)
            msgs = r["messages"]
            if any(m["role"] == "system" for m in msgs):
                raise SystemExit(f"{r['id']}: system message")
            if r["family"] == "fu_c_long" and (r["meta"].get("len") or {}).get("kind") != "para":
                drops["fu_c_long:not_paragraph_count"] += 1
                continue
            why = guard.hit(r)
            users = [m["content"] for m in msgs if m["role"] == "user"]
            why = why or eguard.hit(users)
            if why:
                drops[f"{r['family']}:{why}"] += 1
                continue
            turns = r["meta"]["turns"]
            if len(users) != len(turns) or any(msgs[2 * k]["role"] != "user" or msgs[2 * k + 1]["role"] != "assistant"
                                              for k in range(len(turns))):
                raise SystemExit(f"{r['id']}: not strict user/assistant turns")
            rows.append((r, users, [msgs[2 * k + 1]["content"] for k in range(len(turns))]))
    # generic follow-up vocabulary: stem document frequency over all follow-up user turns
    df = collections.Counter()
    for _, users, _ in rows:
        for u in users[1:]:
            df.update(stems(u))
    generic = {s for s, n in df.items() if n >= GENERIC_DF}
    out, nspec = [], collections.Counter()
    for r, users, teach in rows:
        turns = r["meta"]["turns"]
        spec = []
        for k in range(1, len(users)):
            seen_user = set().union(*(stems(u) for u in users[:k]))
            seen_teach = set().union(*(stems(t) for t in teach[:k]))
            s = sorted((stems(users[k]) & seen_teach) - seen_user - generic)
            spec.append(s)
            nspec[f"{turns[k]['move']}:{'specific' if s else 'generic'}"] += 1
        out.append({"id": r["id"], "family": r["family"], "subtype": r["meta"].get("subtype"), "users": users,
                    "moves": [t["move"] for t in turns], "kinds": [t.get("kind") for t in turns],
                    "len": r["meta"].get("len"), "specific": spec})
    path = os.path.join(OUT, "conv.jsonl.gz")
    with gzip.open(path + ".tmp", "wt", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(path + ".tmp", path)
    rep.update(rows=len(out), drops=dict(drops), by_family=dict(collections.Counter(r["family"] for r in out)),
               followup_turns=sum(len(r["users"]) - 1 for r in out), turns_by_move_specific=dict(sorted(nspec.items())),
               generic_stems=len(generic), generic_df=GENERIC_DF, sha256=sha(path))
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    print("SELF POOL DONE")


if __name__ == "__main__":
    main()
