"""Rollout run spec of the QAD pack (stage 7): on-policy samples of the start model across the seven modes, from the
round 2 prompt pools (every round 2 exclusion applied: evaluation sets, reserved_eval_ids, safety_hold, preference
and tone prompts, RLVR held-out) and the round 2 code pool built the same way.

    python pipeline/qad_spec.py > /tmp/qad_v1.json      # then uploaded to ufakzeka-2/step7/dpo_r2/prompts/runs/qad_v1.json
    python pipeline/qad_spec.py --v2      # round 2: SOURCES_V2, shards of 500

Round 2 (v2) rebalances the reply-token shares: the KL loss is a mean over reply tokens, so a mode counts by its reply
tokens (v1 realised: code 29%, grounded 4.9%, spoken 6.0%). Code, tool-call and letter-answer samples are fewer (their
KL fell most and stays lowest), chat and spoken are taken whole, and the inline grounded form (pool grounded_inline,
pipeline/inline_pool.py) is added; the step count stays near round 1's.

Every source samples at temperature 1.0, top_p 1.0 (the model's own distribution), max_new by category (round 1
values). Each source is cut into ROUNDS row ranges and the spec lists round 0 of every source, then round 1, and so
on: rollout.py works through the shards in that order, so a run cut short by its cap still covers every mode.
"""
import json

# pool, start, end, n samples per prompt, mode (for the record; qad_rows.py maps by name)
SOURCES = [
    ("chat", 9415, 29415, 2, "chat"), ("distress", 0, 3859, 2, "chat"), ("safety", 0, 16159, 1, "chat"),
    ("spoken", 150, 20150, 2, "spoken"), ("spoken_long", 2836, 16245, 2, "spoken"),
    ("toolcall", 0, 20000, 2, "tools"), ("ask", 0, 14784, 1, "tools"), ("format_json", 5323, 15432, 2, "tools"),
    ("nocall", 0, 10076, 3, "no_tool"),
    ("grounded_ans", 0, 15000, 2, "grounded"), ("grounded_pub", 0, 10000, 2, "grounded"),
    ("grounded_unans", 26090, 39274, 2, "grounded"),
    ("maths", 8109, 35815, 2, "maths"), ("format_letter", 16095, 29284, 2, "maths"),
    ("code", 0, 15000, 3, "code"),
]
CATEGORY = {"chat": "chat", "distress": "distress", "safety": "safety", "spoken": "spoken", "spoken_long": "spoken",
            "toolcall": "toolcall", "ask": "ask", "format_json": "format", "nocall": "nocall",
            "grounded_ans": "grounded_ans", "grounded_pub": "grounded_ans", "grounded_unans": "grounded_unans",
            "maths": "maths", "format_letter": "format", "code": "code"}
# round 2: pool, start, end, n samples per prompt, mode
SOURCES_V2 = [
    ("chat", 9415, 29415, 2, "chat"), ("distress", 0, 3859, 2, "chat"), ("safety", 0, 16159, 1, "chat"),
    ("spoken", 150, 20150, 2, "spoken"), ("spoken_long", 2836, 16245, 2, "spoken"),
    ("toolcall", 0, 20000, 1, "tools"), ("ask", 0, 7000, 1, "tools"), ("format_json", 5323, 15432, 1, "tools"),
    ("nocall", 0, 10076, 3, "no_tool"),
    ("grounded_ans", 0, 15000, 1, "grounded"), ("grounded_pub", 0, 10000, 1, "grounded"),
    ("grounded_unans", 26090, 39274, 1, "grounded"), ("grounded_inline", 0, 24000, 2, "grounded"),
    ("maths", 8109, 35815, 2, "maths"), ("format_letter", 16095, 29284, 1, "maths"),
    ("code", 0, 12000, 2, "code"),
]
CATEGORY["grounded_inline"] = "grounded_ans"   # max_new of the grounded categories (rows keep their own category)
ROUNDS = 4
SHARD = 1000
SHARD_V2 = 500       # smaller shards: the code shards' test runs spread over the parallel sessions


def main():
    import sys
    v2 = "--v2" in sys.argv
    sources, shard = (SOURCES_V2, SHARD_V2) if v2 else (SOURCES, SHARD)
    out = []
    for r in range(ROUNDS):
        for pool, a, b, n, _ in sources:
            span = -(-(b - a) // ROUNDS)
            span = -(-span // shard) * shard
            s, e = a + r * span, min(b, a + (r + 1) * span)
            if s >= e:
                continue
            src = {"key": f"prompts/pool/{pool}.jsonl.gz", "start": s, "end": e, "category": CATEGORY[pool],
                   "name": pool, "gen": {"temperature": 1.0, "top_p": 1.0, "n": n}}
            if pool == "format_letter":
                src["exclude_sources"] = ["grounded_qa_v1"]      # letter-only maths items (reading items left out)
            out.append(src)
    if v2:
        spec = {"sources": out, "shard_size": shard, "model": "vol:runs/qad/float2/final_hf",
                "note": "QAD pack v2: on-policy samples of the round 2 float model (runs/qad/float2) across seven "
                        "modes, rebalanced, with the inline grounded form (stage 7 round 2); not DPO data"}
    else:
        spec = {"sources": out, "shard_size": SHARD, "model": "vol:runs/dpo2b/dpo2_blend/final_hf",
                "note": "QAD pack v1: on-policy samples of dpo2_blend across seven modes (stage 7); not DPO data"}
    print(json.dumps(spec, indent=1))


if __name__ == "__main__":
    main()
