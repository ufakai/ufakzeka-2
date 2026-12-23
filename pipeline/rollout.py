"""On-policy rollouts of SFT v2 for DPO round 1, on a GPU machine in /workspace/bench (beside chat_eval.py and the
bench scripts, whose loader and template it reuses).

    python rollout.py --run pilot --part 0/1 [--backend vllm|hf]
    DPO_ROUND=r2 python rollout.py --run pilot_r2,pilot_r2_ctl --model vol:runs/grpo_maths/rl_maths_blend/final_hf
    python rollout.py --check                     # weights of final_hf/ against model.pt in bf16, template, ids

A run is described on the object store by prompts/runs/<run>.json: {"sources": [{"key", "start", "end"}], "shard_size", "n",
"temperature", "top_p"}; a source may carry its own "gen" {temperature, top_p, n, max_new} (round 2: spoken sampled
wider) and the spec may name the model ("model"; --model wins). Its prompts are cut into shards in a fixed order; part i of n takes every n-th shard first and
then any shard no other session has claimed in the last 40 minutes. Each shard is generated, verified (verify.py), and
uploaded to rollouts/<run>/<shard>.jsonl.gz as soon as it ends, so a lost session loses at most one shard.

Rows: {"id", "category", "prompt", "prompt_text" (the exact rendered text sampled from, ending with the assistant
header), "samples": [{"text" (raw, special tokens kept, end token included when it ended), "finished", "n_tokens"}],
"verdicts", "gen" (backend, temperature, top_p, top_k, max_new, seed)}.

Backends: vLLM on final_hf/ (bf16; `--check` shows it equals model.pt cast to bf16) with the prompt ids given
directly, so the tokenizer and template are those of chat_eval; the transformers path (chat_eval.load_model, model.pt
over final_hf/) is the fallback and the throughput reference."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time

import common as C

C.add_paths()

TEMPERATURE, TOP_P, TOP_K, N_SAMPLES = 0.9, 0.9, 0, 4     # chosen once for round 1; recorded in every row
if "--greedy" in sys.argv:                                 # diagnostic runs only (temperature against greedy)
    TEMPERATURE, TOP_P, N_SAMPLES = 0.0, 1.0, 1
CLAIM_STALE_S = 40 * 60


def gen_of(spec: dict, src: dict, cat: str) -> dict:
    """Sampling settings of a source: its own "gen", else the spec's, else round 1's; max_new by category."""
    g = dict(src.get("gen") or {})
    return {"temperature": float(g.get("temperature", spec.get("temperature", TEMPERATURE))),
            "top_p": float(g.get("top_p", spec.get("top_p", TOP_P))), "n": int(g.get("n", spec.get("n", N_SAMPLES))),
            "max_new": int(g.get("max_new", (spec.get("max_new") or {}).get(cat, C.MAX_NEW[cat])))}


def shard_list(spec: dict, st, cache: str) -> list[dict]:
    out = []
    size = spec.get("shard_size", 256)
    for s in spec["sources"]:
        rows = load_prompts(st, s["key"], cache, tuple(s.get("exclude_sources") or ()))
        a, b = s.get("start", 0), min(s.get("end", len(rows)), len(rows))
        cat = s.get("category") or (rows[0]["category"] if rows else "x")
        stem = s.get("name") or os.path.basename(s["key"]).split(".")[0]
        for i in range(a, b, size):
            out.append({"name": f"{stem}-{i:06d}", "key": s["key"], "start": i, "end": min(b, i + size), "cat": cat,
                        "exclude": tuple(s.get("exclude_sources") or ()), "gen": gen_of(spec, s, cat)})
    return out


_PROMPT_CACHE = {}


def load_prompts(st, key, cache, exclude=()):
    """A pool's prompts in order; `exclude` drops the rows of those sources (a run can take only the hard rows)."""
    if (key, exclude) not in _PROMPT_CACHE:
        p = os.path.join(cache, key.replace("/", "__"))
        if not os.path.exists(p):
            st.get(C.OUT + key, p)
        _PROMPT_CACHE[(key, exclude)] = [r for r in C.read_jsonl(p) if r["meta"].get("source") not in exclude]
    return _PROMPT_CACHE[(key, exclude)]


def seed_of(pid: str) -> int:
    return int(hashlib.sha256((f"dpo_{C.ROUND}|" + pid).encode()).hexdigest()[:8], 16) % (2 ** 31 - 1)


class Gen:
    """The rendering of chat_eval.Model.render for our template, and one of two samplers."""

    def __init__(self, backend: str, model: str = ""):
        import chat_eval as CE
        self.CE, self.backend = CE, backend
        CE.SKELETONS = [C.SFT2 + "final_hf/"] + CE.SKELETONS
        CE.gpu_imports()
        self.TPL = CE.TPL
        self.render_fallbacks = 0
        st = C.store()
        self.st = st
        self.model = model or (C.SFT2 + "final_hf/")
        self.model_info = {"spec": self.model}
        if model.startswith("vol:"):            # an HF folder on the training volume (GPU job: mounted read-only)
            if backend != "vllm":
                raise SystemExit("--model vol:... needs the vllm backend")
            self.local = os.path.join(os.environ.get("Z2_VOL_ROOT", "/post"), model[4:].strip("/"))
            need = ("config.json", "model.safetensors", "tokenizer.json")
            if not all(os.path.exists(os.path.join(self.local, f)) for f in need):
                raise SystemExit(f"{model}: {self.local} lacks one of {need}")
            self.model_info["safetensors_bytes"] = os.path.getsize(os.path.join(self.local, "model.safetensors"))
            man = os.path.join(os.path.dirname(self.local.rstrip("/")), "manifest.json")
            if os.path.exists(man):
                try:
                    m = json.load(open(man))
                    row = (m.get("files") or {}).get("final_hf/model.safetensors") or {}
                    self.model_info["manifest_sha256"] = row.get("sha256")
                except (OSError, ValueError):
                    pass
        else:
            if model and model != C.SFT2 + "final_hf/":
                raise SystemExit("--model takes vol:<HF folder on ufz-post> (or nothing for SFT v2)")
            self.local = os.path.join(CE.ROOT, "sft2_final_hf")
            os.makedirs(self.local, exist_ok=True)
            for k, size in st.ls(C.SFT2 + "final_hf/"):
                dst = os.path.join(self.local, k[len(C.SFT2 + "final_hf/"):])
                if not os.path.exists(dst) or os.path.getsize(dst) != size:
                    st.get(k, dst)
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.local)
        self.eos = sorted({self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")})
        self.template_sha = hashlib.sha256(self.TPL.template_text().encode()).hexdigest()
        man = json.load(open(self._get(C.PACK2 + "manifest.json")))
        if man["template"]["sha256"] != self.template_sha:
            raise SystemExit(f"template {self.template_sha[:12]} is not the pack v2 template {man['template']['sha256'][:12]}")
        if backend == "vllm":
            import torch
            if torch.cuda.get_device_capability()[0] >= 12:
                raise SystemExit("vLLM wheel cannot run on this card (Blackwell PTX toolchain error measured on G4)")
            from vllm import LLM
            import torch
            mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            self.llm = LLM(model=self.local, tokenizer=self.local, dtype="bfloat16", max_model_len=8192,
                           gpu_memory_utilization=0.88, enable_prefix_caching=True, seed=0,
                           max_num_seqs=256 if mem < 30 else 512)
        else:
            import torch
            self.torch = torch
            spec = {"name": "sft2_s4054", "kind": "chat", "sources": [[C.SFT2_MODEL, 1.0]]}
            self.M = CE.load_model(spec)
            mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            CE.S.budget = int(CE.GEN_TOKENS_40GB * mem / 40)

    def _get(self, key):
        p = os.path.join(self.CE.ROOT, "cache_dpo", key.replace("/", "__"))
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            self.st.get(key, p)
        return p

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

    def check_ids(self, prompts) -> dict:
        """HF tokenizer ids of the rendered text equal the template's own encode (the training ids)."""
        from tokenizers import Tokenizer
        raw = Tokenizer.from_file(os.path.join(self.local, "tokenizer.json"))
        bad = 0
        for p in prompts:
            try:
                a, _ = self.TPL.encode(raw, p["messages"], p.get("tools"), add_generation_prompt=True)
            except Exception:  # noqa: BLE001  inert fallback rows are not comparable
                continue
            bad += int(a != self.ids(self.render(p["messages"], p.get("tools"))))
        return {"checked": len(prompts), "ids_differ": bad}

    def decode(self, toks):
        return self.tok.decode(toks, skip_special_tokens=False)

    def sample(self, texts, max_new, seeds, g=None):
        """[(samples)] per prompt: n dicts {text, finished, n_tokens} (settings g, else round 1's)."""
        g = g or {"temperature": TEMPERATURE, "top_p": TOP_P, "n": N_SAMPLES}
        if self.backend == "vllm":
            from vllm import SamplingParams, TokensPrompt
            reqs = [TokensPrompt(prompt_token_ids=self.ids(t)) for t in texts]
            sps = [SamplingParams(n=g["n"], temperature=g["temperature"], top_p=g["top_p"], top_k=-1, max_tokens=max_new,
                                  stop_token_ids=self.eos, skip_special_tokens=False, seed=s, detokenize=False)
                   for s in seeds]
            outs = self.llm.generate(reqs, sps, use_tqdm=False)
            res = []
            for o in outs:
                one = []
                for c in o.outputs:
                    toks = list(c.token_ids)
                    fin = bool(toks) and toks[-1] in self.eos
                    one.append({"text": self.decode(toks), "finished": fin, "n_tokens": len(toks), "ids": toks})
                res.append(one)
            return res
        return self._hf_sample(texts, max_new, seeds)

    def _hf_sample(self, texts, max_new, seeds):
        torch, CE, M = self.torch, self.CE, self.M
        rows = [(i, k) for i in range(len(texts)) for k in range(N_SAMPLES)]
        ids = [self.ids(t) for t in texts]
        order = sorted(range(len(rows)), key=lambda j: -len(ids[rows[j][0]]))
        out = [[None] * N_SAMPLES for _ in texts]
        j = 0
        torch.manual_seed(seeds[0] if seeds else 0)
        while j < len(order):
            L = len(ids[rows[order[j]][0]])
            b = order[j:j + max(1, min(CE.S.rows_cap, CE.S.budget // (L + max_new)))]
            x = torch.full((len(b), L), M.pad, dtype=torch.long)
            am = torch.zeros((len(b), L), dtype=torch.long)
            for r, q in enumerate(b):
                v = ids[rows[q][0]]
                x[r, L - len(v):] = torch.tensor(v)
                am[r, L - len(v):] = 1
            try:
                with torch.no_grad():
                    g = M.m.generate(input_ids=x.cuda(), attention_mask=am.cuda(), max_new_tokens=max_new, do_sample=True,
                                     temperature=TEMPERATURE, top_p=TOP_P, top_k=TOP_K, eos_token_id=self.eos,
                                     pad_token_id=M.pad, use_cache=True)
            except torch.cuda.OutOfMemoryError:
                import gc
                gc.collect(); torch.cuda.empty_cache()
                CE.S.rows_cap = max(1, len(b) // 2); CE.S.budget = max(L + max_new, CE.S.budget // 2)
                continue
            new = g[:, L:].tolist()
            for r, q in enumerate(b):
                t = new[r]
                cut = next((p for p, z in enumerate(t) if z in self.eos), None)
                t = t[:cut + 1] if cut is not None else t
                i, k = rows[q]
                out[i][k] = {"text": self.decode(t), "finished": cut is not None, "n_tokens": len(t), "ids": t}
            j += len(b)
        return out


def claim_state(st, run, name):
    c = st.get_json(C.OUT + f"rollouts/{run}/claims/{name}.json")
    return c


def run(args) -> int:
    for r in args.run.split(","):
        one(args, r)
    return 0


_GEN = []


def one(args, run_name) -> int:
    import verify as VF
    args = argparse.Namespace(**{**vars(args), "run": run_name})
    st = C.store()
    cache = os.path.join(C.HERE, "cache_dpo")
    spec = st.get_json(C.OUT + f"prompts/runs/{args.run}.json")
    if spec is None:
        raise SystemExit(f"no run spec prompts/runs/{args.run}.json")
    shards = shard_list(spec, st, cache)
    if args.only:                                 # a session can take one kind of shard first (judge input early)
        shards = [s for s in shards if any(s["name"].startswith(x + "-") for x in args.only.split(","))]
    i, n = (int(x) for x in args.part.split("/"))
    mine = [s for k, s in enumerate(shards) if k % n == i]
    rest = [s for k, s in enumerate(shards) if k % n != i]
    done = {os.path.basename(k)[:-len(".jsonl.gz")] for k, _ in st.ls(C.OUT + f"rollouts/{args.run}/") if k.endswith(".jsonl.gz")}
    C.log("run", args.run, "shards", len(shards), "mine", len(mine), "done already", len(done))
    model = args.model or spec.get("model") or ""
    if not _GEN:
        _GEN.append(Gen(args.backend, model))
    gen = _GEN[0]
    if (model or C.SFT2 + "final_hf/") != gen.model:
        raise SystemExit(f"run {args.run} names model {model}, this process samples {gen.model}")
    sess = os.environ.get("DPO_SESSION") or socket.gethostname()
    first = load_prompts(st, shards[0]["key"], cache)[shards[0]["start"]:shards[0]["start"] + 20] if shards else []
    C.log("ids check", gen.check_ids(first), "template", gen.template_sha[:12], "backend", args.backend)
    os.makedirs(os.path.join(C.HERE, "out_rollouts", args.run), exist_ok=True)
    tot_tok, tot_s = 0, 0.0
    for phase, todo in (("own", mine), ("steal", rest)):
        for s in todo:
            if s["name"] in done:
                continue
            key = C.OUT + f"rollouts/{args.run}/{s['name']}.jsonl.gz"
            if st.head(key):
                done.add(s["name"]); continue
            c = claim_state(st, args.run, s["name"])
            if c and c.get("session") != sess and time.time() - c.get("t", 0) < CLAIM_STALE_S:
                continue
            # (an earlier rule skipped unclaimed shards in the first 10 minutes of a session; with one steal pass that
            # ended sessions early with shards left, so it is gone: the claim written below prevents double work)
            try:
                st.put_json({"session": sess, "t": time.time()}, f"rollouts/{args.run}/claims/{s['name']}.json")
            except IOError:
                # two sessions wrote the same claim at once and the read-back saw the other one (this
                # ended 8 of 9 parallel sessions); the other session has the shard, go on
                c = claim_state(st, args.run, s["name"])
                if c and c.get("session") != sess:
                    C.log("claim lost to another session", s["name"]); continue
            prompts = load_prompts(st, s["key"], cache, s["exclude"])[s["start"]:s["end"]]
            texts = [gen.render(p["messages"], p.get("tools")) for p in prompts]
            g = s["gen"]
            max_new = g["max_new"]
            fit = [k for k, t in enumerate(texts) if len(gen.ids(t)) + max_new <= 8192]   # the vLLM context
            if len(fit) < len(texts):
                C.log("shard", s["name"], "dropped over context", len(texts) - len(fit))
                prompts = [prompts[k] for k in fit]; texts = [texts[k] for k in fit]
            seeds = [seed_of(p["id"]) for p in prompts]
            t0 = time.time()
            samples = gen.sample(texts, max_new, seeds, g)
            dt = time.time() - t0
            ntok = sum(x["n_tokens"] for ss in samples for x in ss)
            tot_tok += ntok; tot_s += dt
            rows = []
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(16) as ex:      # code verdicts run tests in child processes: verify in parallel
                verdicts = list(ex.map(lambda ps: [VF.verify(ps[0], x) for x in ps[1]], zip(prompts, samples)))
            for p, t, ss, sd, vv in zip(prompts, texts, samples, seeds, verdicts):
                rows.append({"id": p["id"], "category": p["category"], "prompt": p, "prompt_text": t, "prompt_ids": gen.ids(t), "samples": ss,
                             "verdicts": vv,
                             "gen": {"backend": args.backend, "temperature": g["temperature"], "top_p": g["top_p"], "top_k": TOP_K,
                                     "max_new": max_new, "seed": sd, "n": g["n"], "round": C.ROUND,
                                     "model": C.SFT2_MODEL if args.backend == "hf" else gen.model}})
            local = os.path.join(C.HERE, "out_rollouts", args.run, s["name"] + ".jsonl.gz")
            C.write_jsonl(local, rows)
            st.put(local, f"rollouts/{args.run}/{s['name']}.jsonl.gz")
            done.add(s["name"])
            vc = {}
            for r in rows:
                for v in r["verdicts"]:
                    vc[v["verdict"]] = vc.get(v["verdict"], 0) + 1
            C.log("shard", s["name"], len(rows), "prompts", ntok, "tokens", f"{dt:.0f}s", f"{ntok / max(dt, 1e-6):.0f} tok/s",
                  "verdicts", vc, "render fallbacks", gen.render_fallbacks)
    st.put_json({"session": sess, "backend": args.backend, "model": gen.model_info, "tokens": tot_tok, "seconds": round(tot_s),
                 "tok_per_s": round(tot_tok / max(tot_s, 1e-6)), "t": time.time()},
                f"rollouts/{args.run}/speed/{sess}_{args.part.replace('/', 'of')}_{args.backend}.json")
    C.log(f"ROLLOUT DONE {args.run}{(' only ' + args.only) if args.only else ''} part {args.part} tokens {tot_tok} seconds {tot_s:.0f}")
    return 0


def check(args) -> int:
    """final_hf/ weights against model.pt cast to bf16 (CPU), so the vLLM path samples the same model."""
    import torch
    from safetensors.torch import load_file
    st = C.store()
    d = os.path.join(C.HERE, "cache_dpo")
    os.makedirs(d, exist_ok=True)
    mp = os.path.join(d, "model.pt")
    if not os.path.exists(mp):
        st.get(C.SFT2_MODEL, mp)
    sf = os.path.join(d, "model.safetensors")
    if not os.path.exists(sf):
        st.get(C.SFT2 + "final_hf/model.safetensors", sf)
    a = {k.replace("_orig_mod.", ""): v for k, v in torch.load(mp, map_location="cpu", weights_only=True, mmap=True).items()}
    b = load_file(sf)
    keys = sorted(set(a) & set(b))
    diff = [k for k in keys if not torch.equal(a[k].to(torch.bfloat16), b[k].to(torch.bfloat16))]
    res = {"model_pt": len(a), "safetensors": len(b), "common": len(keys), "only_pt": sorted(set(a) - set(b))[:5],
           "only_sf": sorted(set(b) - set(a))[:5], "bf16_unequal": len(diff), "unequal_examples": diff[:5]}
    st.put_json(res, "rollouts/weights_check.json")
    C.log("WEIGHTS CHECK", json.dumps(res))
    return 0


START = time.time()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--backend", default="vllm", choices=("vllm", "hf"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated shard name stems to take, e.g. chat,spoken")
    ap.add_argument("--model", default="", help="vol:<HF folder on the ufz-post volume>; default SFT v2 (round 1)")
    a = ap.parse_args()
    sys.exit(check(a) if a.check else run(a))
