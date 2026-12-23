"""Reading pages for the DPO round 1 pairs (CPU machine session; the pages go to the object store under pairs/review/ and are small
enough to read locally): 30 random pairs per category printed compactly, counts, the failure kinds of the rejected
replies, chosen against rejected length, and the wording spread of chosen refusals.

    python inspect_pairs.py [--pairs pairs/dpo_r1_pairs.jsonl] [--review pairs/review/]
    DPO_ROUND=r2 python inspect_pairs.py --pairs pairs/dpo_r2_pairs_verifier.jsonl --review pairs/review_verifier/"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import statistics
import sys

import common as C

N_SHOW = 30


def short(t: str, n: int) -> str:
    t = t.replace("\n", " / ")
    return t if len(t) <= n else t[:n] + f" …[+{len(t) - n}]"


def prompt_view(pt: str, n: int = 900) -> str:
    """The last turns of the rendered prompt, the tools list shortened to its names."""
    tools = re.findall(r'"name": "([^"]+)"', pt.split("</tools>")[0]) if "<tools>" in pt else []
    body = pt.split("</tools>")[-1] if "<tools>" in pt else pt
    body = re.sub(r"<\|im_start\|>(\w+)\n", r"[\1] ", body).replace("<|im_end|>", "")
    body = body.replace("[assistant] ", "").strip()
    head = f"TOOLS {tools}\n" if tools else ""
    return head + ("…" + body[-n:] if len(body) > n else body)


def lenstats(xs):
    if not xs:
        return {}
    return {"mean": round(statistics.mean(xs), 1), "median": statistics.median(xs), "p90": sorted(xs)[int(0.9 * (len(xs) - 1))]}


def main(a) -> int:
    st = C.store()
    cache = os.path.join(C.HERE, "cache_pairs")
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, "inspect_pairs.jsonl")
    st.get(C.OUT + a.pairs, p)
    pairs = list(C.read_jsonl(p))
    by = collections.defaultdict(list)
    for x in pairs:
        by[x["category"]].append(x)
    out_dir = os.path.join(C.HERE, "review")
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for cat, xs in sorted(by.items()):
        rng = random.Random(f"review|{cat}")
        show = rng.sample(xs, min(N_SHOW, len(xs)))
        kinds = collections.Counter(x["meta"]["rejected_kind"].split(":")[0] for x in xs)
        cw = [x["meta"]["chosen_words"] for x in xs]
        rw = [x["meta"]["rejected_words"] for x in xs]
        longer = sum(c > r for c, r in zip(cw, rw)) / len(xs)
        ct = [x["meta"]["chosen_tokens"] for x in xs]
        rt = [x["meta"]["rejected_tokens"] for x in xs]
        gaps = sorted(c - r for c, r in zip(ct, rt))
        ratio = (statistics.mean(ct) / max(1e-9, statistics.mean(rt))) if xs else 1.0
        flag = "chosen LONGER" if ratio > 1.3 else "chosen SHORTER" if ratio < 1 / 1.3 else ""
        wording = collections.Counter(x["meta"].get("chosen_wording") for x in xs if x["meta"].get("chosen_wording"))
        s = {"pairs": len(xs), "val": sum(x["split"] == "val" for x in xs), "fallback": sum(x["meta"]["in_pack_fallback"] for x in xs),
             "verifier": dict(collections.Counter(x["verifier"] for x in xs)), "rejected_kinds": dict(kinds.most_common()),
             "chosen_words": lenstats(cw), "rejected_words": lenstats(rw), "chosen_longer_share": round(longer, 3),
             "token_gap_chosen_minus_rejected": {"p10": gaps[int(0.1 * (len(gaps) - 1))], "median": statistics.median(gaps),
                                                  "p90": gaps[int(0.9 * (len(gaps) - 1))], "mean": round(statistics.mean(gaps), 1)},
             "mean_token_ratio_chosen_over_rejected": round(ratio, 3), "length_flag": flag,
             "constructions": dict(collections.Counter(x["meta"]["construction"] for x in xs).most_common()),
             "chosen_wording_top": dict(wording.most_common(15)), "chosen_wording_distinct": len(wording),
             "chosen_from": dict(collections.Counter(x["meta"].get("chosen_from") for x in xs))}
        summary[cat] = s
        lines = [f"# {cat}: {len(xs)} pairs; {N_SHOW} random shown", json.dumps(s, ensure_ascii=False, indent=1), ""]
        for i, x in enumerate(show):
            m = x["meta"]
            lines += [f"=== {i + 1}. {x['id']}  [{m['construction']}] chosen={m['chosen_kind']} rejected={m['rejected_kind']} "
                      f"({x['verifier']})",
                      "PROMPT: " + prompt_view(x["prompt_text"]),
                      "CHOSEN: " + short(x["chosen_text"], 700),
                      "REJECTED: " + short(x["rejected_text"], 700), ""]
        nt = [x for x in xs if x["meta"].get("chosen_from") == "same_model_no_tools"]
        if nt:
            lines += [f"# {len(nt)} pairs whose chosen reply came from the same conversation rendered without tools; "
                      f"{min(N_SHOW, len(nt))} random shown", ""]
            for i, x in enumerate(random.Random(f"review-nt|{cat}").sample(nt, min(N_SHOW, len(nt)))):
                m = x["meta"]
                lines += [f"=== NT{i + 1}. {x['id']}  [{m['construction']}] chosen=no-tools reply rejected={m['rejected_kind']}",
                          "PROMPT: " + prompt_view(x["prompt_text"]),
                          "CHOSEN: " + short(x["chosen_text"], 700),
                          "REJECTED: " + short(x["rejected_text"], 700), ""]
        path = os.path.join(out_dir, f"{cat}.txt")
        open(path, "w", encoding="utf-8").write("\n".join(lines))
        st.put(path, f"{a.review}{cat}.txt")
    st.put_json(summary, f"{a.review}summary.json")
    C.log("LENGTH FLAGS", {k: (v["mean_token_ratio_chosen_over_rejected"], v["length_flag"]) for k, v in summary.items()})
    C.log("REVIEW", json.dumps({k: (v["pairs"], v["rejected_kinds"]) for k, v in summary.items()}, ensure_ascii=False)[:3000])
    C.log("INSPECT DONE")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=f"pairs/dpo_{C.ROUND}_pairs.jsonl")
    ap.add_argument("--review", default="pairs/review/", help="object-store folder (under the round's folder) for the pages")
    sys.exit(main(ap.parse_args()))
