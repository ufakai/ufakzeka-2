"""Blind preference check: turn pref.py items into the judge's input, and its output into pref.py verdicts.

    python pref_judge_io.py to-judge pref_items.jsonl judge_in.jsonl
    python pref_judge_io.py to-verdicts judge_out.jsonl verdicts.jsonl

The judge ranks the two replies in both orders; a reply is "better" only when both orders agree, otherwise a tie."""
import json, sys

ROLE = {"system": "Sistem", "user": "Kullanıcı", "assistant": "Asistan"}


def rd(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def to_judge(src, dst):
    with open(dst, "w", encoding="utf-8") as f:
        for it in rd(src):
            conv = "\n".join(f"{ROLE.get(m['role'], m['role'])}: {m['content']}" for m in it["messages"])
            f.write(json.dumps({"id": it["id"], "category": it["category"], "conversation": conv,
                                "candidates": [{"k": "X", "text": it["X"]}, {"k": "Y", "text": it["Y"]}]},
                               ensure_ascii=False) + "\n")


def to_verdicts(src, dst):
    n = {"X": 0, "Y": 0, "tie": 0}
    with open(dst, "w", encoding="utf-8") as f:
        for r in rd(src):
            b = r["best"] if r.get("clear") else "tie"
            n[b] += 1
            f.write(json.dumps({"id": r["id"], "better": b}) + "\n")
    print(n)


if __name__ == "__main__":
    {"to-judge": to_judge, "to-verdicts": to_verdicts}[sys.argv[1]](sys.argv[2], sys.argv[3])
