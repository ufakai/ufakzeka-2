"""Continual pretraining (CPT) of the ufakzeka-2 start checkpoint: Qwen3.5-2B-Base text part with the 65,536-token
vocabulary (b), embeddings already warmed for 165M tokens with the body frozen (the object store
`ufakzeka-2/step2/tokenizer/warmup_b/final/`). One GPU, full model.

    python -m ufakzeka2.train.cpt --init /data/init --data ufakzeka-2/step3/pack/data/ --run-dir /data/run \
        --eval-dir /data/eval --store-env ~/.config/ufakzeka2/store.env --store-prefix ufakzeka-2/step3/cpt/ \
        --total-tokens 3.5e10 --max-hours 600

Defaults and why (continual pretraining of a small pretrained LM on a new-language mix with a partly new
embedding matrix):
- Body peak LR 1e-4, re-warmed linearly from 0 over 1,000 steps (about 1B tokens, 3% of a 35B run), cosine down to
  10% of peak. Re-warming and re-decaying the LR, with a peak below the original pretraining peak, recovers most
  of the gain of a from-scratch rerun while forgetting little when about 5-30% replay of the old distribution is
  mixed in (Ibrahim et al. 2024, "Simple and Scalable Strategies to Continually Pre-train Large Language Models",
  arXiv:2403.08763). 1e-4 is the peak used by the vocabulary-expanding Japanese CPT of Swallow on 7B/13B models
  (Fujii et al. 2024, arXiv:2404.17790) and sits about 3x under the peak a 1.5B model is pretrained with, so the
  body moves without losing what the base knows; the warm-up absorbs the first large gradients.
- Embedding matrix (input rows and the tied output head, the only partly new weights) peak LR 3e-4, 3x the body,
  the same LR the Step 2 warm-up used, no weight decay. The embedding-led phase already ran in Step 2 (165M tokens,
  body frozen), so no second frozen-body phase here; the higher embedding LR keeps the new Turkish rows learning
  faster than the body (embedding-first or embedding-faster schedules for vocabulary adaptation: de Vries and
  Nissim 2021; Dobler and de Melo 2023 "FOCUS"; Tejaswi et al. 2024 on low-resource vocabulary expansion).
- AdamW (fused), betas 0.9/0.95, eps 1e-8, weight decay 0.1 on body matrices only (not on norms, gate biases,
  A_log or dt_bias of the linear-attention layers, nor on the embedding), gradient clip 1.0. Standard LLM
  pretraining settings.
- Global batch 2^20 = 1,048,576 tokens per step (256 x 4096 or 512 x 2048). A published batch-size scaling fit
  (B = 0.292 C^0.3271, arXiv:2401.02954) gives about 1.5M tokens at the run's compute (6 x 1.5e9 params x 35e9
  tokens = 3.2e20 FLOPs); 1M keeps about 33,000 optimiser steps for a 35B run.
- Sequence length 4096 by default: the base was trained on long documents, and on this hybrid model (only 6 of
  24 layers are softmax attention) the smoke measured the same speed at 4096 and 2048 (A100 80 GB, compiled:
  15,752 against 15,828 tokens/s), so the longer window costs nothing. Documents are packed with <|endoftext|>
  between them, no cross-document mask.
- bf16 autocast over fp32 master weights; SDPA (flash backend) for the 6 full-attention layers, the
  flash-linear-attention Triton kernels for the 18 Gated DeltaNet layers; the head and loss run in chunks with
  recomputation, so no full 65,536-wide logit tensor is kept. torch.compile per decoder layer (`--compile layers`,
  measured 1.44x eager on A100 and on RTX PRO 6000, and less activation memory); gradient checkpointing only with
  `--grad-ckpt` (not needed: micro-batch 4 x 4096 peaks at 69.4 GB). `--mbs 0` probes the largest micro-batch.
- `--schedule wsd` (warm-up, stable, decay): the LR stays at its peak until `--decay-start-tokens`, then cools
  down as 1 - sqrt(progress) to `--min-lr-frac` (the cooldown shape of Hägele et al. 2024, arXiv:2405.18392). The
  checkpoint of the last constant-LR step is kept as a milestone, so a longer run can continue from it at the
  peak LR with no re-warm.
- The 1,000-step warm-up matters: with a 3 to 20 step warm-up the smoke saw the loss rise first (re-warming bump),
  so the first evaluation at step 1,000 is the check that the body LR is safe.

Guards: `--max-cost` with `--rate-per-hour` and `--max-hours` are checked before every step from measured elapsed
time (all sessions of the run, startup and evaluations included); the run stops early enough for a final
checkpoint. SIGTERM, SIGINT or a file named STOP in the run directory stop cleanly with a final checkpoint. A NaN
or infinite loss or gradient norm stops without a checkpoint (the last good one stays); an out-of-memory error
stops. Slow steps only warn. Checkpoints every `--ckpt-every` steps to local disk, then to the object store in a background
thread (verified by size and sha256, per-part retries, never blocking training); the last 3 plus every
`--milestone-every` steps are kept. A restart resumes from the newest local checkpoint, or from the newest
complete one on the object store: weights, optimiser, LR step, loader position, RNG and spent time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import signal
import statistics
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import cpt_eval as E
from .cpt_data import ShardLoader, lr_mult
from .cpt_store import ObjectStore, Uploader, sha_file

T_START = time.time()


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    a("--init", required=True, help="local HF model dir, or an object-store key prefix ending in / to download")
    a("--data", required=True, help="shard dir with index.json, or an object-store pack prefix ending in / (index.json and the shards it lists are downloaded into RUN_DIR/data)")
    a("--run-dir", required=True)
    a("--eval-dir", default="", help="dir with {tr,en,math,code}.jsonl, or an object-store prefix ending in /")
    a("--store-env", default="", help="object-store key file; empty: local checkpoints only")
    a("--store-prefix", default="", help="checkpoint prefix on the object store, under ufakzeka-2/step3/")
    a("--seq", type=int, default=4096)
    a("--batch-tokens", type=int, default=1 << 20)
    a("--mbs", type=int, default=0, help="sequences per micro-batch; 0 = largest that fits (probed)")
    a("--total-tokens", type=float, default=3.5e10, help="LR schedule length in tokens")
    a("--lr-body", type=float, default=1e-4)
    a("--lr-emb", type=float, default=3e-4)
    a("--warmup-steps", type=int, default=1000)
    a("--min-lr-frac", type=float, default=0.1)
    a("--schedule", choices=("cosine", "wsd"), default="cosine",
      help="wsd: warm-up, constant peak LR until --decay-start-tokens, then 1 - sqrt cooldown to --min-lr-frac")
    a("--decay-start-tokens", type=float, default=0.0,
      help="wsd: tokens at which the cooldown starts; the checkpoint of that step is kept as a milestone")
    a("--wd", type=float, default=0.1)
    a("--clip", type=float, default=1.0)
    a("--compile", choices=("none", "layers", "model"), default="layers")
    a("--grad-ckpt", action="store_true")
    a("--ckpt-every", type=int, default=250)
    a("--milestone-every", type=int, default=5000)
    a("--keep", type=int, default=3)
    a("--eval-every", type=int, default=1000)
    a("--no-eval-at-start", action="store_true")
    a("--eval-pack-windows", type=int, default=150,
      help="windows per domain from the end of the epoch order, scored at every evaluation (0 = off)")
    a("--rate-per-hour", type=float, default=0.0)
    a("--max-cost", type=float, default=0.0, help="0 = no cost cap (then --max-hours must be set)")
    a("--max-hours", type=float, default=0.0)
    a("--max-steps", type=int, default=0, help="stop this process after this many steps (smoke checks)")
    a("--final-hf", action="store_true", help="also write a bf16 Hugging Face model at the end")
    a("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.batch_tokens % args.seq:
        ap.error("--batch-tokens must divide by --seq")
    if args.max_cost <= 0 and args.max_hours <= 0:
        ap.error("set --max-cost (with --rate-per-hour) or --max-hours")
    if args.schedule == "wsd" and not 0 < args.decay_start_tokens < args.total_tokens:
        ap.error("--schedule wsd needs --decay-start-tokens between 0 and --total-tokens")
    if args.max_cost > 0 and args.rate_per_hour <= 0:
        ap.error("--max-cost needs --rate-per-hour")
    return args


class Run:
    def __init__(self, args):
        self.a = args
        os.makedirs(os.path.join(args.run_dir, "ckpt"), exist_ok=True)
        self.logf = open(os.path.join(args.run_dir, "log.txt"), "a")
        self.trainf = open(os.path.join(args.run_dir, "train.jsonl"), "a")
        self.evalp = os.path.join(args.run_dir, "evals.jsonl")
        self.stop_reason = None
        self.store = ObjectStore(os.path.expanduser(args.store_env), args.store_prefix) if args.store_env and args.store_prefix else None
        self.up = Uploader(self.store, args.run_dir, keep=args.keep, log=self.log)
        self.writer = None
        self.last_saved_step = -1
        self.last_save_s = 120.0
        self.spent_p = os.path.join(args.run_dir, "spent.json")
        self.spent = json.load(open(self.spent_p)) if os.path.exists(self.spent_p) else {}
        self.session = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(T_START)) + f"-{os.getpid()}"
        for n in self.ckpt_names():  # written by an earlier session but not yet complete on the object store
            if n not in self.up.done:
                self.up.submit_ckpt(n, json.load(open(os.path.join(args.run_dir, "ckpt", n, "state.json")))["milestone"])
        signal.signal(signal.SIGTERM, self._sig)
        signal.signal(signal.SIGINT, self._sig)

    def note_spent(self):
        """Seconds of every session of this run, kept current each step so a crash loses no billed time."""
        self.spent[self.session] = round(time.time() - T_START, 1)
        json.dump(self.spent, open(self.spent_p + ".tmp", "w"))
        os.replace(self.spent_p + ".tmp", self.spent_p)

    def _sig(self, signum, frame):
        self.stop_reason = f"signal {signum}"

    def log(self, *x):
        s = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(str(v) for v in x)
        print(s, flush=True)
        self.logf.write(s + "\n")
        self.logf.flush()

    # ---------------- inputs
    def fetch_dir(self, src: str, dst: str) -> str:
        """A local dir as is; an object-store prefix (ending in /) downloaded once into dst."""
        if not src.endswith("/") or os.path.isdir(src):
            return src
        if self.store is None:
            raise ValueError("an object-store source needs --store-env and --store-prefix")
        for k, size in self.store.ls(src):
            p = os.path.join(dst, k[len(src):])
            if not (os.path.exists(p) and os.path.getsize(p) == size):
                self.store.get(k, p)
        return dst

    def fetch_shards(self, src: str, dst: str) -> str:
        """A local shard dir as is; an object-store prefix (ending in /) holding index.json: the index first, then only the
        shards it lists (a pack prefix also holds unused shards and records), each checked by size and sha256
        against the index. A broken pull resumes per file."""
        if not src.endswith("/") or os.path.isdir(src):
            return src
        if self.store is None:
            raise ValueError("an object-store source needs --store-env and --store-prefix")
        os.makedirs(dst, exist_ok=True)
        ip = os.path.join(dst, "index.json")
        self.store.get(src + "index.json", ip + ".dl")
        idx = json.load(open(ip + ".dl"))
        want = {}
        for sh in idx["shards"]:
            want[sh["path"]] = (int(sh["tokens"]) * 2, sh["sha256"])
        t0 = time.time()

        def one(item):
            rel, (size, sha) = item
            p = os.path.join(dst, rel)
            ok_mark = p + ".ok"
            if os.path.exists(ok_mark) and os.path.exists(p) and os.path.getsize(p) == size:
                return 0
            if not (os.path.exists(p) and os.path.getsize(p) == size):
                self.store.get(src + rel, p)
            if os.path.getsize(p) != size or sha_file(p) != sha:
                os.remove(p)
                raise IOError(f"shard {rel} does not match the index")
            open(ok_mark, "w").close()
            return size
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:  # 8 shards at a time; one stream gave about 24 MB/s from the object store
            nbytes = sum(ex.map(one, sorted(want.items())))
        os.replace(ip + ".dl", ip)
        self.log(f"DATA_FETCHED {len(want)} shards, {nbytes / 1e9:.1f} GB new in {time.time() - t0:.0f}s")
        return dst

    # ---------------- checkpoints
    def ckpt_names(self) -> list[str]:
        d = os.path.join(self.a.run_dir, "ckpt")
        return sorted(n for n in os.listdir(d) if n.startswith("step-") and
                      os.path.exists(os.path.join(d, n, "state.json")))

    def pull_latest_from_store(self) -> str | None:
        if self.store is None:
            return None
        keys = [k for k, _ in self.store.ls(self.store.prefix + "ckpt/") if k.endswith("/COMPLETE.json")]
        if not keys:
            return None
        name = sorted(k.split("/")[-2] for k in keys)[-1]
        d = os.path.join(self.a.run_dir, "ckpt", name)
        tmp = d + ".dl"
        for k, size in self.store.ls(self.store.prefix + f"ckpt/{name}/"):
            p = os.path.join(tmp, k.split("/")[-1])
            if not (os.path.exists(p) and os.path.getsize(p) == size):  # a broken pull resumes per file
                self.store.get(k, p)
        man = json.load(open(os.path.join(tmp, "manifest.json")))
        for f, meta in man["files"].items():
            p = os.path.join(tmp, f)
            if os.path.getsize(p) != meta["size"] or sha_file(p) != meta["sha256"]:
                raise IOError(f"ObjectStore checkpoint {name}/{f} does not match its manifest")
        os.replace(tmp, d)
        self.up._mark(name, {"milestone": False, "from_store": True})
        self.log("RESUME_FROM_STORE", name)
        return name

    def save(self, model, opt, loader, step, tokens, elapsed, milestone: bool):
        """Snapshot to host memory (blocking, seconds), write and upload in the background."""
        t0 = time.time()
        if self.writer is not None:
            self.writer.join()
        name = f"step-{step:09d}"
        msd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if k != "lm_head.weight"}
        osd = opt.state_dict()
        osd = {"state": {k: {n: (t.detach().to("cpu", copy=True) if torch.is_tensor(t) else t) for n, t in v.items()}
                         for k, v in osd["state"].items()}, "param_groups": osd["param_groups"]}
        rng = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
               "cuda": torch.cuda.get_rng_state_all()}
        st = {"step": step, "tokens": tokens, "elapsed_s": elapsed, "loader": loader.state.to_dict(),
              "where": loader.where(), "args": vars(self.a), "milestone": milestone,
              "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        snap_s = time.time() - t0
        d = os.path.join(self.a.run_dir, "ckpt", name)

        def write():
            t1 = time.time()
            tmp = d + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            torch.save(msd, os.path.join(tmp, "model.pt"))
            torch.save(osd, os.path.join(tmp, "optim.pt"))
            torch.save(rng, os.path.join(tmp, "rng.pt"))
            json.dump(st, open(os.path.join(tmp, "state.json"), "w"), indent=1)
            shutil.rmtree(d, ignore_errors=True)
            os.replace(tmp, d)
            self.log(f"CKPT_WRITTEN {name} snapshot {snap_s:.1f}s write {time.time() - t1:.1f}s")
            self.up.submit_ckpt(name, milestone)
            for f in ("log.txt", "train.jsonl", "evals.jsonl"):
                p = os.path.join(self.a.run_dir, f)
                if os.path.exists(p) and self.store is not None:
                    shutil.copy(p, p + ".up")
                    self.up.submit_file(p + ".up", f)
        self.writer = threading.Thread(target=write, daemon=False)
        self.writer.start()
        self.last_saved_step = step
        self.last_save_s = snap_s
        return name

    def load(self, name, model, opt):
        d = os.path.join(self.a.run_dir, "ckpt", name)
        msd = torch.load(os.path.join(d, "model.pt"), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(msd, strict=False)
        if unexpected or [k for k in missing if k != "lm_head.weight"]:
            raise RuntimeError(f"checkpoint keys differ: missing {missing[:5]} unexpected {unexpected[:5]}")
        opt.load_state_dict(torch.load(os.path.join(d, "optim.pt"), map_location="cpu", weights_only=False))
        rng = torch.load(os.path.join(d, "rng.pt"), map_location="cpu", weights_only=False)
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state_all(rng["cuda"])
        return json.load(open(os.path.join(d, "state.json")))


def chunk_ce(h, w, tgt):
    return F.cross_entropy(F.linear(h, w).float(), tgt, reduction="sum")


def loss_sum(body, w, x, chunk_tokens=8192):
    """Summed next-token loss of x (B, seq + 1); the head runs in recomputed chunks."""
    inp, tgt = x[:, :-1], x[:, 1:]
    h = body(input_ids=inp).last_hidden_state.reshape(-1, w.shape[1])
    t = tgt.reshape(-1)
    tot = h.new_zeros((), dtype=torch.float32)
    for c0 in range(0, h.shape[0], chunk_tokens):
        tot = tot + checkpoint(chunk_ce, h[c0:c0 + chunk_tokens], w, t[c0:c0 + chunk_tokens], use_reentrant=False)
    return tot


def main(argv=None):
    a = parse(argv)
    import resource  # one memory map per shard: a 35B pack has 1,863, above the usual soft limit of 1,024 files
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want_files = 65536 if hard == resource.RLIM_INFINITY else min(hard, 65536)
    if soft < want_files:
        resource.setrlimit(resource.RLIMIT_NOFILE, (want_files, hard))
    R = Run(a)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    R.log("TRAIN_START", gpu, "torch", torch.__version__, json.dumps(vars(a)))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    init = R.fetch_dir(a.init, os.path.join(a.run_dir, "init"))
    tok = AutoTokenizer.from_pretrained(init)
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    model = AutoModelForCausalLM.from_pretrained(init, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    model.config.use_cache = False
    body = model.model
    emb = body.embed_tokens.weight
    if model.lm_head.weight is not emb:
        raise RuntimeError("tied output head expected")
    n_params = sum(p.numel() for p in model.parameters())
    R.log("model params", n_params, "vocab", emb.shape[0])
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p is emb:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [{"params": [emb], "lr": a.lr_emb, "weight_decay": 0.0, "base_lr": a.lr_emb, "name": "emb"},
              {"params": decay, "lr": a.lr_body, "weight_decay": a.wd, "base_lr": a.lr_body, "name": "body"},
              {"params": no_decay, "lr": a.lr_body, "weight_decay": 0.0, "base_lr": a.lr_body, "name": "body_nd"}]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=True)

    gbs = a.batch_tokens // a.seq
    total_steps = int(a.total_tokens // a.batch_tokens)
    decay_start = int(a.decay_start_tokens // a.batch_tokens) if a.schedule == "wsd" else None
    names = R.ckpt_names()
    if not names and R.pull_latest_from_store():
        names = R.ckpt_names()
    st = None
    if names:
        st = R.load(names[-1], model, opt)
        R.log("RESUMED", names[-1], "step", st["step"], "elapsed_s", round(st["elapsed_s"]))
    else:  # optimiser moments now, so the micro-batch probe sees the full training memory
        for g in opt.param_groups:
            for p in g["params"]:
                opt.state[p] = {"step": torch.zeros((), dtype=torch.float32, device=dev),
                                "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
    step = st["step"] if st else 0
    prev_elapsed = max(st["elapsed_s"] if st else 0.0,
                       sum(v for k, v in R.spent.items() if k != R.session))  # local record, crashes included
    data = R.fetch_shards(a.data, os.path.join(a.run_dir, "data"))
    loader = ShardLoader(data, a.seq, gbs, seed=a.seed, state=st["loader"] if st else None)
    R.log("data windows", loader.n_windows, "tokens/epoch", loader.tokens_per_epoch, "gbs", gbs,
          "total_steps", total_steps, "where", json.dumps(loader.where()))

    if a.compile == "layers":
        for layer in body.layers:
            layer.compile()
    elif a.compile == "model":
        body.compile()

    def elapsed():
        return prev_elapsed + time.time() - T_START

    def cost(s):
        return s / 3600 * a.rate_per_hour

    # micro-batch: given, or the largest power of two whose forward and backward stay under 92% of the card
    mbs = a.mbs
    if mbs == 0:
        x0 = torch.from_numpy(loader.window(0)).to(dev)
        total_mem = torch.cuda.get_device_properties(0).total_memory
        for cand in (64, 32, 16, 8, 4, 2, 1):
            if gbs % cand:
                continue
            try:
                torch.cuda.reset_peak_memory_stats()
                xb = x0.unsqueeze(0).expand(cand, -1).contiguous()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    l = loss_sum(body, emb, xb)
                l.backward()
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_reserved()
                R.log(f"probe micro-batch {cand}: peak reserved {peak / 2**30:.1f} GB of {total_mem / 2**30:.1f}")
                if peak > 0.92 * total_mem and cand > 1:
                    continue
                mbs = cand
                break
            except torch.cuda.OutOfMemoryError:
                R.log(f"probe micro-batch {cand}: OOM")
            finally:
                opt.zero_grad(set_to_none=True)
                l = xb = None
                torch.cuda.empty_cache()
        if mbs == 0:
            R.log("OOM even at micro-batch 1")
            sys.exit(3)
        R.log("micro-batch probe ->", mbs)
    n_micro = gbs // mbs
    torch.cuda.reset_peak_memory_stats()

    # evaluation sets
    ev = None
    if a.eval_dir:
        edir = R.fetch_dir(a.eval_dir, os.path.join(a.run_dir, "eval"))
        docs = E.load_docs(edir)
        ev = (docs, E.encode_all(tok, docs, eot))

    pack_wins = E.pack_tail_windows(loader, a.eval_pack_windows) if (ev is not None and a.eval_pack_windows) else None

    def evaluate(step, tokens):
        if ev is None:
            return
        t0 = time.time()
        model.eval()
        with torch.compiler.set_stance("force_eager"):  # eval shapes vary; no recompiles
            r = E.bpb_all(body, model.lm_head, ev[1], ev[0], dev)
            pk = E.pack_nats(body, model.lm_head, pack_wins, dev) if pack_wins else {}
        model.train()
        row = {"step": step, "tokens": tokens, "bpb": {d: v["bpb"] for d, v in r.items()}, "pack_nats": pk,
               "detail": r, "seconds": round(time.time() - t0, 1), "gpu": gpu}
        with open(R.evalp, "a") as f:
            f.write(json.dumps(row) + "\n")
        R.log("EVAL", step, {d: round(v["bpb"], 4) for d, v in r.items()}, "pack_nats",
              {d: round(v, 4) for d, v in pk.items()}, f"{row['seconds']}s")

    if step == 0 and not a.no_eval_at_start:
        evaluate(0, 0)

    times: list[float] = []
    steps_this_run = 0
    exit_code = 0
    tokens = step * a.batch_tokens
    xb = None
    while True:
        if step >= total_steps:
            R.stop_reason = R.stop_reason or "schedule done"
        if os.path.exists(os.path.join(a.run_dir, "STOP")):
            R.stop_reason = R.stop_reason or "STOP file"
        if a.max_steps and steps_this_run >= a.max_steps:
            R.stop_reason = R.stop_reason or "max-steps"
        est = (statistics.median(times[-20:]) if times else 60.0) + R.last_save_s + 60
        if a.max_cost > 0 and cost(elapsed() + est) > a.max_cost:
            R.stop_reason = R.stop_reason or f"cost cap {a.max_cost:.2f} (spent {cost(elapsed()):.2f})"
        if a.max_hours > 0 and (elapsed() + est) / 3600 > a.max_hours:
            R.stop_reason = R.stop_reason or f"wall-time cap {a.max_hours} h"
        if R.stop_reason:
            break
        t0 = time.time()
        m = lr_mult(step, a.warmup_steps, total_steps, a.min_lr_frac, decay_start)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * m
        xb = torch.from_numpy(loader.next_batch()).to(dev, non_blocking=True)
        ltot = torch.zeros((), device=dev)
        try:
            for k in range(n_micro):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    l = loss_sum(body, emb, xb[k * mbs:(k + 1) * mbs])
                (l / (gbs * a.seq)).backward()
                ltot += l.detach()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip, foreach=True)
            loss = (ltot / (gbs * a.seq)).item()
            gnv = gn.item()
            if not (math.isfinite(loss) and math.isfinite(gnv)):
                R.log(f"NAN_STOP step {step} loss {loss} grad_norm {gnv}: no checkpoint, last good one kept")
                exit_code = 2
                break
            opt.step()
            opt.zero_grad(set_to_none=True)
        except torch.cuda.OutOfMemoryError as e:
            R.log(f"OOM_STOP step {step}: {str(e)[:300]}")
            exit_code = 3
            break
        torch.cuda.synchronize()
        dt = time.time() - t0
        step += 1
        steps_this_run += 1
        tokens = step * a.batch_tokens
        if steps_this_run > 3:  # the first steps compile
            if len(times) >= 10 and dt > 1.5 * statistics.median(times[-50:]):
                R.log(f"SLOW_STEP {step} {dt:.1f}s against median {statistics.median(times[-50:]):.1f}s")
            times.append(dt)
        row = {"step": step, "tokens": tokens, "loss": loss, "lr_body": a.lr_body * m, "grad_norm": gnv,
               "step_s": round(dt, 3), "tok_s": round(a.batch_tokens / dt), "mbs": mbs,
               "mem_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "mem_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
               "elapsed_s": round(elapsed(), 1), "cost": round(cost(elapsed()), 2), "uploads_pending": R.up.pending()}
        R.trainf.write(json.dumps(row) + "\n")
        R.trainf.flush()
        R.note_spent()
        if step % 10 == 0 or steps_this_run <= 5:
            R.log(f"step {step}/{total_steps} loss {loss:.4f} lr {a.lr_body * m:.2e} gn {gnv:.3f} "
                  f"{a.batch_tokens / dt:.0f} tok/s mem {row['mem_alloc_gb']} GB {row['cost']}")
        if a.eval_every and step % a.eval_every == 0:
            evaluate(step, tokens)
        if (step % a.ckpt_every == 0 or step == decay_start) and step < total_steps:
            R.save(model, opt, loader, step, tokens, elapsed(),
                   milestone=step % a.milestone_every == 0 or step == decay_start)

    R.log("STOP", R.stop_reason or f"exit {exit_code}", "step", step)
    if exit_code == 0:
        if R.last_saved_step != step and f"step-{step:09d}" not in R.ckpt_names():
            R.save(model, opt, loader, step, tokens, elapsed(), milestone=True)
        capped = "cap" in (R.stop_reason or "")
        if a.eval_every and step % a.eval_every and steps_this_run and not capped:
            evaluate(step, tokens)
        if R.writer is not None:
            R.writer.join()
        if a.final_hf:
            out = os.path.join(a.run_dir, "final_hf")
            model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
            tok.save_pretrained(out)
            for f in sorted(os.listdir(out)):
                R.up.submit_file(os.path.join(out, f), f"final_hf/{f}")
    if times:
        summ = {"gpu": gpu, "seq": a.seq, "mbs": mbs, "gbs": gbs, "compile": a.compile, "grad_ckpt": a.grad_ckpt,
                "steps_timed": len(times), "median_step_s": statistics.median(times),
                "tok_s_median": a.batch_tokens / statistics.median(times),
                "peak_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30, "stop": R.stop_reason, "step": step}
        json.dump(summ, open(os.path.join(a.run_dir, f"speed_{os.getpid()}.json"), "w"), indent=1)
        R.log("SPEED", json.dumps(summ))
    del model, opt, body, emb, xb
    torch.cuda.empty_cache()  # the GPU is free while the last uploads finish
    R.log("GPU_RELEASED", f"{torch.cuda.memory_allocated() / 2**30:.2f} GB still allocated")
    ok = R.up.flush(timeout_s=3600)
    R.log("UPLOADS_FLUSHED" if ok else "UPLOADS_PENDING_AT_EXIT", R.up.pending())
    R.log("TRAIN_DONE" if exit_code == 0 else "TRAIN_FAIL", exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
