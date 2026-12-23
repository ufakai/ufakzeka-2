"""Sampled rollouts of dpo1_blend for the RLVR pools: pass rates per prompt (8 samples) with the DPO round 1 verifiers,
on a GPU machine in /workspace/bench (vLLM on the blend's final_hf, the rendering of chat_eval and rollout.py).

    python roll8.py --run maths --part 0/2          # spec on the object store: rlvr/runs/<run>.json
    python roll8.py --greedy-check                  # 20 blind-preference prompts, greedy, against the stored replies

Spec: {"sources": [{"key", "start", "end", "name"}], "shard_size", "n", "temperature", "top_p", "max_new": {domain: n}}.
Shards are claimed on the object store (rlvr/rollouts/<run>/claims/) and written to rlvr/rollouts/<run>/<shard>.jsonl.gz as each
ends, so a lost session loses one shard at most. Part i of n takes every n-th shard first, then any unclaimed one.
Rows: {id, domain, category, prompt_text, prompt_ids, samples [{text, finished, n_tokens}], verdicts, gen}."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time

import common8 as K

C = K.C
C.add_paths()
CLAIM_STALE_S = 40 * 60
HF_LOCAL = os.path.join(K.HERE, "blend_work", "out", "final_hf")


def seed_of(pid: str) -> int:
    return int(hashlib.sha256(("rlvr|" + pid).encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


class Gen:
    def __init__(self):
        import chat_eval as CE
        CE.gpu_imports()
        self.TPL = CE.TPL
        self.st = K.store()
        self.render_fallbacks = 0
        t0 = time.time()
        while not ((man := self.st.get_json(K.BLEND + "manifest.json")) and man.get("checks", {}).get("all_ok")):
            if time.time() - t0 > 3 * 3600:                      # the blend may still be building on another card
                raise SystemExit("blend manifest missing or not passing after 3 h")
            C.log("waiting for the blend manifest")
            time.sleep(60)
        for name, row in man["files"].items():
            if not name.startswith("final_hf/"):
                continue
            dst = os.path.join(HF_LOCAL, name[len("final_hf/"):])
            if not (os.path.exists(dst) and os.path.getsize(dst) == row["size"]):
                self.st.get(K.BLEND + name, dst)
            if os.path.getsize(dst) != row["size"]:
                raise SystemExit(f"size of {name} differs from the manifest")
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(HF_LOCAL)
        self.eos = sorted({self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")})
        self.template_sha = hashlib.sha256(self.TPL.template_text().encode()).hexdigest()
        p2 = os.path.join(K.HERE, "cache8", "pack2_manifest.json")
        if not os.path.exists(p2):
            self.st.get(C.PACK2 + "manifest.json", p2)
        if json.load(open(p2))["template"]["sha256"] != self.template_sha:
            raise SystemExit("template is not the pack v2 template")
        import torch
        if torch.cuda.get_device_capability()[0] >= 12:
            raise SystemExit("vLLM wheel cannot run on this card (Blackwell PTX toolchain error measured on G4)")
        from vllm import LLM
        mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        self.llm = LLM(model=HF_LOCAL, tokenizer=HF_LOCAL, dtype="bfloat16", max_model_len=8192,
                       gpu_memory_utilization=0.88, enable_prefix_caching=True, seed=0,
                       max_num_seqs=256 if mem < 30 else 512)

    def render(self, messages, tools):
        T = self.TPL
        try:
            return T.render(messages, tools=tools, add_generation_prompt=True, untrusted_text=True)
        except T.TemplateError:
            self.render_fallbacks += 1
            try:
                return T.render(messages, tools=tools, add_generation_prompt=True)
            except T.TemplateError:
                return T.serving_render(messages, tools=tools, add_generation_prompt=True)

    def ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def sample(self, texts, max_news, seeds, n, temperature, top_p):
        from vllm import SamplingParams, TokensPrompt
        reqs = [TokensPrompt(prompt_token_ids=self.ids(t)) for t in texts]
        sps = [SamplingParams(n=n, temperature=temperature, top_p=top_p, top_k=-1, max_tokens=mx,
                              stop_token_ids=self.eos, skip_special_tokens=False, seed=s, detokenize=False)
               for mx, s in zip(max_news, seeds)]
        outs = self.llm.generate(reqs, sps, use_tqdm=False)
        res = []
        for o in outs:
            one = []
            for c in o.outputs:
                toks = list(c.token_ids)
                one.append({"text": self.tok.decode(toks, skip_special_tokens=False),
                            "finished": bool(toks) and toks[-1] in self.eos, "n_tokens": len(toks)})
            res.append(one)
        return res


_CACHE = {}


def load(st, key):
    if key not in _CACHE:
        p = os.path.join(K.HERE, "cache8", key.replace("/", "__"))
        if not os.path.exists(p):
            st.get(key, p)
        _CACHE[key] = list(C.read_jsonl(p))
    return _CACHE[key]


_GEN = []


def get_gen():
    if not _GEN:
        _GEN.append(Gen())
    return _GEN[0]


def run(a) -> int:
    for r in a.run.split(","):
        one(a, r)
    return 0


def one(a, run_name) -> int:
    import verify as VF
    st = K.store()
    a = argparse.Namespace(**{**vars(a), "run": run_name})
    t_wait = time.time()
    while (spec := st.get_json(K.RL + f"runs/{a.run}.json")) is None:      # the candidates may still be building
        if time.time() - t_wait > a.wait_h * 3600:
            raise SystemExit(f"no spec runs/{a.run}.json after {a.wait_h} h")
        C.log("waiting for", f"runs/{a.run}.json")
        time.sleep(60)
    size = spec.get("shard_size", 500)
    shards = []
    for s in spec["sources"]:
        rows = load(st, s["key"])
        lo, hi = s.get("start", 0), min(s.get("end", len(rows)), len(rows))
        for i in range(lo, hi, size):
            shards.append({"name": f"{s['name']}-{i:06d}", "key": s["key"], "start": i, "end": min(hi, i + size)})
    i, n = (int(x) for x in a.part.split("/"))
    mine = [s for k, s in enumerate(shards) if k % n == i]
    rest = [s for k, s in enumerate(shards) if k % n != i]
    pre = K.RL + f"rollouts/{a.run}/"
    done = {os.path.basename(k)[:-len(".jsonl.gz")] for k, _ in st.ls(pre) if k.endswith(".jsonl.gz")}
    C.log("run", a.run, "shards", len(shards), "mine", len(mine), "done already", len(done))
    if all(s["name"] in done for s in shards):
        C.log(f"ROLLOUT DONE {a.run} part {a.part} (nothing left)"); return 0
    gen = get_gen()
    sess = os.environ.get("DPO_SESSION") or socket.gethostname()
    os.makedirs(os.path.join(K.HERE, "out8", a.run), exist_ok=True)
    tot_tok, tot_s = 0, 0.0
    for todo in (mine, rest):
        for s in todo:
            if s["name"] in done:
                continue
            key = pre + f"{s['name']}.jsonl.gz"
            if st.head(key):
                done.add(s["name"]); continue
            c = st.get_json(pre + f"claims/{s['name']}.json")
            if c and c.get("session") != sess and time.time() - c.get("t", 0) < CLAIM_STALE_S:
                continue
            st.put_json({"session": sess, "t": time.time()}, f"rollouts/{a.run}/claims/{s['name']}.json")
            prompts = load(st, s["key"])[s["start"]:s["end"]]
            texts = [gen.render(p["messages"], p.get("tools")) for p in prompts]
            mx = [spec["max_new"].get(p["domain"], spec["max_new"].get("default", 512)) for p in prompts]
            seeds = [seed_of(p["id"]) for p in prompts]
            t0 = time.time()
            samples = gen.sample(texts, mx, seeds, spec["n"], spec["temperature"], spec["top_p"])
            dt = time.time() - t0
            ntok = sum(x["n_tokens"] for ss in samples for x in ss)
            tot_tok += ntok; tot_s += dt
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(16) as ex:
                verdicts = list(ex.map(lambda ps: [VF.verify(ps[0], x) for x in ps[1]], zip(prompts, samples)))
            rows = []
            for p, t, ss, sd, vv, m in zip(prompts, texts, samples, seeds, verdicts, mx):
                rows.append({"id": p["id"], "domain": p["domain"], "category": p["category"], "prompt_text": t,
                             "prompt_ids": gen.ids(t), "samples": ss, "verdicts": vv,
                             "gen": {"backend": "vllm", "temperature": spec["temperature"], "top_p": spec["top_p"],
                                     "top_k": 0, "max_new": m, "seed": sd, "n": spec["n"], "model": K.BLEND + "final_hf/"}})
            local = os.path.join(K.HERE, "out8", a.run, s["name"] + ".jsonl.gz")
            C.write_jsonl(local, rows)
            st.put(local, f"rollouts/{a.run}/{s['name']}.jsonl.gz")
            done.add(s["name"])
            right = sum(v["verdict"] == "right" for r in rows for v in r["verdicts"])
            C.log("shard", s["name"], len(rows), "prompts", ntok, "tokens", f"{dt:.0f}s", f"{ntok / max(dt, 1e-6):.0f} tok/s",
                  "right share", round(right / max(1, len(rows) * spec["n"]), 3), "render fallbacks", gen.render_fallbacks)
    C.log(f"ROLLOUT DONE {a.run} part {a.part} tokens {tot_tok} seconds {tot_s:.0f}")
    return 0


def greedy_check(a) -> int:
    """Greedy replies of the blend's final_hf (vLLM, bf16) on 20 blind-preference prompts against the replies chat_eval
    stored for dpo1_blend (transformers, bf16 cast of the same fp32 merge): exact text equality per prompt, and the
    length of the common prefix where they differ (kernels differ, so a late divergence can occur)."""
    import verify as VF
    st = K.store()
    if st.head(K.RL + "checks/greedy_check.json"):
        C.log("GREEDY CHECK DONE (already on the object store)"); return 0
    stored = st.get_json(K.PREF_REPLIES)
    P = st.get_json(K.PREF_PROMPTS)
    prompts = {p["id"]: p for p in (P["prompts"] if isinstance(P, dict) else P)}
    rows = [r for r in stored["rows"] if r["id"] in prompts][:20]
    gen = get_gen()
    mx = stored["settings"]["max_new"]
    from vllm import SamplingParams, TokensPrompt
    res = []
    for r in rows:
        p = prompts[r["id"]]
        t = gen.render(p["messages"], None)
        o = gen.llm.generate([TokensPrompt(prompt_token_ids=gen.ids(t))],
                             [SamplingParams(n=1, temperature=0.0, max_tokens=mx[p["category"]], stop_token_ids=gen.eos,
                                             skip_special_tokens=False, detokenize=False)], use_tqdm=False)[0].outputs[0]
        got = VF.body(gen.tok.decode(list(o.token_ids), skip_special_tokens=False)).strip()
        want = (r["greedy"] or "").strip()
        k = 0
        while k < min(len(got), len(want)) and got[k] == want[k]:
            k += 1
        res.append({"id": r["id"], "category": p["category"], "equal": got == want, "common_prefix_chars": k,
                    "len_got": len(got), "len_stored": len(want)})
    out = {"n": len(res), "equal": sum(x["equal"] for x in res), "rows": res,
           "note": "vLLM greedy on the blend's final_hf against chat_eval's stored greedy replies (transformers)"}
    st.put_json(out, "checks/greedy_check.json")
    C.log("GREEDY CHECK", out["equal"], "of", out["n"], "equal;", [(x["common_prefix_chars"], x["len_stored"]) for x in res if not x["equal"]])
    C.log("GREEDY CHECK DONE")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--greedy-check", action="store_true")
    ap.add_argument("--wait-h", type=float, default=4.0)
    a = ap.parse_args()
    rc = greedy_check(a) if a.greedy_check else 0
    sys.exit(run(a) if a.run else rc)
