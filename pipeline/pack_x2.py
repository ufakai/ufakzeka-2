"""dpo_self_v1 training pair file: pairs_self_v2.jsonl -> pairs_self_v3x2.jsonl.
r2f anchors 1x (train and val, never repeated); every kept self-contrast follow-up TRAIN pair exactly twice (second copy
id '#x2'); follow-up val pairs 1x; long-form self pairs 1x. Run on CPU server in $WORK/dpo_self."""
import collections
import json

out, c = [], collections.Counter()
for ln in open("pairs_self_v2.jsonl", encoding="utf-8"):
    r = json.loads(ln)
    out.append(r)
    fu = r["id"].startswith("dself2:") and r["category"] != "self_long"
    kind = ("fu" if fu else "long" if r["id"].startswith("dself2:") else "anchor") + ":" + r["split"]
    c[kind] += 1
    if fu and r["split"] == "train":
        out.append(dict(r, id=r["id"] + "#x2"))
        c[kind + ":x2"] += 1
assert len({r["id"] for r in out}) == len(out)
with open("pairs_self_v3x2.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
tr = sum(1 for r in out if r["split"] == "train")
print(json.dumps({"in": dict(c), "rows": len(out), "train_rows": tr, "val_rows": len(out) - tr,
                  "steps_at_128": tr / 128}, indent=1))
