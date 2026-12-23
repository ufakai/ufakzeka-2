"""dpo_self_v4 balancing-group rollouts (toolroll.py with --sets: the sampled replies
per target, e.g. 0:1,0.8:1,0.9:2,1.0:2), first written for the v3 tool guard slice (v3), a vLLM job in /workspace/bench beside
rollout.py (same sampler as selfroll.py: one vLLM generate, unseeded, greedy n=1 plus sampled replies at top-p 0.95):

    DPO_OUT=ufakzeka-2/followup_v1/dpo_self/ python toolroll4.py --run tool_v3 --tag r2f \
        --model vol:runs/dpo3d/safety_blend/final_hf

Pool prompts/tool_v3.jsonl.gz (tool/toolpool.py): each row's prompt_text is the stored history of a TRAIN-split tool
conversation up to the target assistant turn (template text of pack v2, ending with the assistant header). Every
target gets 1 greedy + 3 sampled replies (T 0.8, 0.9, 1.0) at max_new 512 (the val_tools setting). Scoring and pairing
run on a CPU server (tool/toolpairs.py); this job only generates. Output rollouts/<run>/<tag>_c<k>.jsonl.gz per chunk
of CHUNK rows (id, samples [{text, finished, n_tokens, temp}]); a rerun skips chunks already on the object store."""
from __future__ import annotations

import argparse
import os
import time

import common as C

C.add_paths()

SETS = [(0.0, 1), (0.80, 1), (0.90, 1), (1.00, 1)]
TOP_P = 0.95
MAX_NEW = 512
CTX = 8192
CHUNK = 2000
END = ("<|im_end|>", "<|endoftext|>")


def body(t):
    for e in END:
        k = t.find(e)
        if k >= 0:
            t = t[:k]
    return t.strip()


def main(a):
    st = C.store()
    cache = os.path.join(C.HERE, "cache_dpo")
    os.makedirs(cache, exist_ok=True)
    pp = os.path.join(cache, os.path.basename(a.pool))
    if not os.path.exists(pp):
        st.get(C.OUT + "prompts/" + a.pool, pp)
    rows = list(C.read_jsonl(pp))
    C.log("pool rows", len(rows))
    import rollout as R
    from vllm import SamplingParams, TokensPrompt
    global SETS
    SETS = [(float(t), int(n)) for t, n in (x.split(":") for x in a.sets.split(","))]
    C.log("sets", SETS)
    g = R.Gen("vllm", a.model)
    tot_tok, tot_s = 0, 0.0
    for k in range(0, len(rows), CHUNK):
        key = f"rollouts/{a.run}/{a.tag}_c{k // CHUNK}.jsonl.gz"
        if st.head(C.OUT + key):
            C.log("chunk", k // CHUNK, "on the object store, skipped")
            continue
        part = rows[k:k + CHUNK]
        prompts, sps, owner = [], [], []
        skipped = set()
        for j, r in enumerate(part):
            ids = g.ids(r["prompt_text"])
            if len(ids) + MAX_NEW > CTX:
                skipped.add(j)
                continue
            for t, n in SETS:
                prompts.append(TokensPrompt(prompt_token_ids=ids))
                sps.append(SamplingParams(n=n, temperature=t, top_p=(TOP_P if t > 0 else 1.0), top_k=-1,
                                          max_tokens=MAX_NEW, stop_token_ids=g.eos, skip_special_tokens=False,
                                          detokenize=False))
                owner.append((j, t))
        t0 = time.time()
        outs = g.llm.generate(prompts, sps, use_tqdm=False)
        dt = time.time() - t0
        res = [[] for _ in part]
        ntok = 0
        for (j, t), o in zip(owner, outs):
            for c in o.outputs:
                toks = list(c.token_ids)
                ntok += len(toks)
                fin = bool(toks) and toks[-1] in g.eos
                res[j].append({"text": body(g.decode(toks)), "finished": fin, "n_tokens": len(toks), "temp": t,
                               "idx": len(res[j])})
        tot_tok += ntok
        tot_s += dt
        local = os.path.join(C.HERE, "out_tool", os.path.basename(key))
        os.makedirs(os.path.dirname(local), exist_ok=True)
        C.write_jsonl(local, ({"id": r["id"], "model": a.tag, "samples": res[j],
                               "stop": "context" if j in skipped else None} for j, r in enumerate(part)))
        st.put(local, key)
        C.log("chunk", k // CHUNK, "rows", len(part), "context skips", len(skipped), "tokens", ntok, f"{dt:.0f}s",
              f"{ntok / max(dt, 1e-6):.0f} tok/s")
    st.put_json({"model": g.model_info, "tokens": tot_tok, "seconds": round(tot_s),
                 "tok_per_s": round(tot_tok / max(tot_s, 1e-6)), "t": time.time()},
                f"rollouts/{a.run}/speed/{a.tag}.json")
    C.log(f"TOOLROLL DONE {a.run} {a.tag} tokens {tot_tok} seconds {tot_s:.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pool", default="tool_v3.jsonl.gz")
    ap.add_argument("--sets", default="0:1,0.8:1,0.9:1,1.0:1")
    main(ap.parse_args())
