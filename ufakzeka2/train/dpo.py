"""Length-normalised DPO of ufakzeka-2 on one GPU, from SFT v2.

    python -m ufakzeka2.train.dpo --init-hf /vol/runs/sft/sft_v2/final_hf \
        --init-state /vol/runs/sft/sft_v2/ckpt/step-000004054/model.pt --pack /vol/pack/dpo_pack_r1 \
        --run-dir /vol/runs/dpo/dpo_r1
    python -m ufakzeka2.train.dpo ... --preflight     # checks only, writes preflight.json
    python -m ufakzeka2.train.dpo --selftest          # toy model and toy pairs on CPU

Loss, per pair (prompt x, chosen y_c, rejected y_r), with log-probabilities summed over the reply tokens only (the
reply and its end token; the prompt is context) and divided by the reply's token count:
    pi_c = log p(y_c | x) / |y_c| under the policy, ref_c the same under the reference, and so for y_r;
    margin = (pi_c - ref_c) - (pi_r - ref_r);  loss = -logsigmoid(beta * margin) + w * (-pi_c)
the second term (`--chosen-nll-weight` w) being a small likelihood term on the chosen reply. A step's loss is the
mean over its pairs. The reference is the frozen starting model: a copy of the start weights made before any
checkpoint is loaded, in fp32 like the policy, never given to the optimiser, evaluated under no_grad in the same
micro-batch as the policy (same rows, same shapes), so a resumed session computes exactly what the uninterrupted one
would have; nothing is cached between sessions.

Settings: beta 5, peak learning rate 2.5e-6, 128 pairs per step,
one epoch, linear warm-up over 10% of the steps then linear decay to 0, weight decay 0 (the OLMo 2 1B DPO recipe,
which is the Tulu 3 recipe with a higher rate). Kept from `sft.py`: AdamW betas 0.9/0.95, eps 1e-8, clip 1.0, bf16
autocast over fp32 master weights, per-layer compile with one static shape per bucket (policy and reference),
right padding with no cross-example packing, the run directory contract.

Batching: the two sequences of a pair (prompt + chosen, prompt + rejected) are rows 2k and 2k + 1 of one micro-batch
of the bucket that holds the longer one; a micro-batch of bucket L holds `(mb_tokens // L) // 2` pairs.

Contract kept from `sft.py` (the same `Run` class): heartbeat.json, stop.json, run_state.json, train.jsonl,
evals.jsonl, SIGTERM or a STOP file saves a checkpoint, checkpoint layout and manifest, bf16 `final_hf/`, spend across
sessions, the exit codes: 0 done or stopped, 2 NaN, 3 out of memory, 4 a training-quality guard (flat DPO loss, or
the chosen NLL on val drifting up), 5 throughput, 6 preflight or padding gate, 7 resume with other settings.

Guards beyond SFT's: flat loss is the DPO term (which starts at ln 2 = 0.693, the policy equal to the reference):
at `--flat-share` of the steps the mean of the last `--flat-window` steps must be below ln 2 - `--flat-margin`.
Chosen NLL drift: at every validation pass the policy's per-token NLL of the chosen replies is held against the
reference's on the same pairs (the starting value, recomputed exactly each time); above `--nll-drift-factor` times
it and at least `--nll-drift-min` nats higher, the run stops with a checkpoint (exit 4, kind `nll_drift`).
"""

from __future__ import annotations

import signal

EARLY_STOP: list[int] = []
if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda signum, frame: EARLY_STOP.append(signum))
    signal.signal(signal.SIGINT, lambda signum, frame: EARLY_STOP.append(signum))

import argparse  # noqa: E402
import copy
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import dpo_data as DD
from . import sft as S

EXIT_OK, EXIT_NAN, EXIT_OOM, EXIT_FLAT, EXIT_SLOW, EXIT_PREFLIGHT, EXIT_CONFIG = (S.EXIT_OK, S.EXIT_NAN, S.EXIT_OOM,
                                                                                    S.EXIT_FLAT, S.EXIT_SLOW,
                                                                                    S.EXIT_PREFLIGHT, S.EXIT_CONFIG)
LN2 = math.log(2.0)
TRAJECTORY_KEYS = ("epochs", "lr", "warmup_frac", "wd", "clip", "batch_pairs", "mb_tokens", "buckets", "seed",
                   "precision", "init_state", "beta", "chosen_nll_weight")
CHUNK = 8192


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    a("--selftest", action="store_true", help="toy model and toy pairs on CPU, then exit")
    a("--init-hf", help="HF model dir of the starting model: config, tokenizer and weights")
    a("--init-state", default="", help="fp32 state dict (checkpoint model.pt, no lm_head) loaded over --init-hf")
    a("--pack", help="DPO pair pack dir (manifest.json, train-*, val-*, tokenizer.json)")
    a("--run-dir")
    a("--stage", default="dpo")
    a("--pack-tokenizer", default="", help="tokenizer file the pack was encoded with (default <pack>/tokenizer.json)")
    a("--preflight", action="store_true", help="run the preflight only and exit (0 pass, 6 fail)")
    a("--preflight-sample", type=int, default=16, help="round-trip pairs per category and split")
    a("--epochs", type=int, default=1)
    a("--beta", type=float, default=5.0)
    a("--chosen-nll-weight", type=float, default=0.2)
    a("--lr", type=float, default=2.5e-6)
    a("--warmup-frac", type=float, default=0.1)
    a("--wd", type=float, default=0.0)
    a("--clip", type=float, default=1.0)
    a("--batch-pairs", type=int, default=128, help="pairs per optimiser step")
    a("--mb-tokens", type=int, default=8192, help="padded token slots per micro-batch (two rows a pair); 0 = probe")
    a("--buckets", default=",".join(str(x) for x in S.D.DEFAULT_BUCKETS))
    a("--max-tokens", type=int, default=DD.MAX_TOKENS,
      help="longest pair (prompt + longer reply) the pack may hold (default dpo_data.MAX_TOKENS, 4,096); --buckets must "
           "reach it")
    a("--seed", type=int, default=0)
    a("--device", default="auto")
    a("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    a("--compile", choices=("none", "layers"), default="layers")
    a("--grad-ckpt", action="store_true")
    a("--eval-every", type=int, default=50)
    a("--val-per-category", type=int, default=200)
    a("--no-eval-at-start", action="store_true")
    a("--ckpt-every", type=int, default=100)
    a("--ckpt-at", default="", help="extra steps to checkpoint at, comma-separated (the smoke's kill point)")
    a("--keep", type=int, default=2)
    a("--final-hf", action=argparse.BooleanOptionalAction, default=True)
    a("--rate-per-hour", type=float, default=0.0)
    a("--max-cost", type=float, default=0.0)
    a("--prior-cost", type=float, default=-1.0)
    a("--max-hours", type=float, default=0.0)
    a("--session-hours", type=float, default=0.0)
    a("--pad-probe-n", type=int, default=16)
    a("--pad-probe-content-tol", type=float, default=1e-4)
    a("--pad-probe-tok-tol", type=float, default=0.05)
    a("--pad-probe-mean-tol", type=float, default=0.002)
    a("--max-steps", type=int, default=0)
    a("--step-s-est", type=float, default=60.0)
    a("--save-s-est", type=float, default=120.0)
    a("--cap-margin-s", type=float, default=60.0)
    a("--flat-share", type=float, default=0.2)
    a("--flat-window", type=int, default=20)
    a("--flat-margin", type=float, default=0.01, help="nats under ln 2 the DPO term must reach")
    a("--nll-drift-factor", type=float, default=1.5)
    a("--nll-drift-min", type=float, default=0.05, help="nats per token the chosen NLL must also rise by")
    a("--tput-window", type=int, default=20)
    a("--tput-skip", type=int, default=5)
    a("--tput-min-frac", type=float, default=0.5)
    a("--tput-windows", type=int, default=3)
    a("--expect-tok-s", type=float, default=0.0)
    a("--heartbeat-s", type=float, default=60.0)
    a("--debug-plant", default="", help=argparse.SUPPRESS)       # selftest: nan@K, flat, slow@K
    a("--debug-step-sleep", type=float, default=0.0, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.selftest:
        return args
    for k in ("init_hf", "pack", "run_dir"):
        if not getattr(args, k):
            ap.error(f"--{k.replace('_', '-')} is required")
    args.bucket_list = tuple(int(x) for x in args.buckets.split(","))
    if list(args.bucket_list) != sorted(set(args.bucket_list)):
        ap.error("--buckets must rise")
    if args.mb_tokens and args.mb_tokens < 2 * args.bucket_list[-1]:
        ap.error("--mb-tokens must hold one pair (two rows) of the largest bucket")
    if not args.preflight:
        if args.max_cost <= 0 and args.max_hours <= 0:
            ap.error("set --max-cost (with --rate-per-hour) or --max-hours")
        if args.max_cost > 0 and args.rate_per_hour <= 0:
            ap.error("--max-cost needs --rate-per-hour")
    return args


def config_hash(a) -> str:
    d = {k: (list(a.bucket_list) if k == "buckets" else getattr(a, k)) for k in TRAJECTORY_KEYS}
    d["init_state"] = os.path.basename(a.init_state) if a.init_state else ""
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- loss

def to_device(x: np.ndarray, m: np.ndarray, dev):
    """Inputs, targets, the flat target positions of reply tokens, and the row of each position."""
    L = x.shape[1] - 1
    sel = np.flatnonzero(m[:, 1:].reshape(-1))
    xt = torch.from_numpy(x)
    nb = dev.type == "cuda"
    return (xt[:, :L].contiguous().to(dev, non_blocking=nb), xt[:, 1:].contiguous().to(dev, non_blocking=nb),
            torch.from_numpy(sel).to(dev, non_blocking=nb), torch.from_numpy(sel // L).to(dev, non_blocking=nb))


def seq_logps(body, w, inp, tgt, sel, rows, n_rows: int, recompute: bool):
    """Summed log-probability of the reply tokens of every row (fp32): the head runs only at the reply positions,
    in recomputed chunks when training."""
    h = body(input_ids=inp).last_hidden_state
    hs = h.reshape(-1, h.shape[-1]).index_select(0, sel)
    ts = tgt.reshape(-1).index_select(0, sel)
    parts = []
    for c0 in range(0, hs.shape[0], CHUNK):
        if recompute:
            parts.append(checkpoint(S._ce_rows, hs[c0:c0 + CHUNK], w, ts[c0:c0 + CHUNK], use_reentrant=False))
        else:
            parts.append(S._ce_rows(hs[c0:c0 + CHUNK], w, ts[c0:c0 + CHUNK]))
    nll = torch.cat(parts) if parts else hs.new_zeros(0, dtype=torch.float32)
    return torch.zeros(n_rows, dtype=torch.float32, device=nll.device).index_add(0, rows, -nll)


def pair_terms(lp, ref_lp, nc, nr, beta: float, nll_w: float):
    """Per-pair terms from per-row summed log-probs (rows 2k chosen, 2k + 1 rejected) of the k real pairs."""
    k = len(nc)
    nc_t = torch.as_tensor(nc, dtype=torch.float32, device=lp.device)
    nr_t = torch.as_tensor(nr, dtype=torch.float32, device=lp.device)
    pc, pr = lp[0:2 * k:2] / nc_t, lp[1:2 * k:2] / nr_t
    rc, rr = ref_lp[0:2 * k:2] / nc_t, ref_lp[1:2 * k:2] / nr_t
    margin = (pc - rc) - (pr - rr)
    dpo = -F.logsigmoid(beta * margin)
    nll = -pc
    return {"loss": dpo + nll_w * nll, "dpo": dpo, "nll": nll, "ref_nll": -rc, "margin": margin,
            "drift_c": pc - rc, "drift_r": pr - rr}


def micro_terms(body, w, rbody, rw, x, m, nc, nr, dev, autocast, beta, nll_w, recompute):
    """The policy (with grad when enabled) and the reference (no_grad) on the same micro-batch."""
    inp, tgt, sel, rows = to_device(x, m, dev)
    with torch.no_grad(), autocast():
        ref_lp = seq_logps(rbody, rw, inp, tgt, sel, rows, x.shape[0], recompute=False)
    with autocast():
        lp = seq_logps(body, w, inp, tgt, sel, rows, x.shape[0], recompute=recompute)
    return pair_terms(lp, ref_lp, nc, nr, beta, nll_w)


STAT_KEYS = ("dpo", "nll", "ref_nll", "margin", "drift_c", "drift_r")


def add_stats(acc: dict, t: dict):
    acc["n"] = acc.get("n", 0) + len(t["dpo"])
    acc["acc"] = acc.get("acc", 0) + int((t["margin"] > 0).sum().item())
    for k in STAT_KEYS:
        acc[k] = acc.get(k, 0.0) + float(t[k].detach().double().sum().item())


def means(acc: dict) -> dict:
    n = max(1, acc.get("n", 0))
    out = {k: acc.get(k, 0.0) / n for k in STAT_KEYS}
    out["acc"] = acc.get("acc", 0) / n
    out["n"] = acc.get("n", 0)
    return out


# ---------------------------------------------------------------- main

def main(argv=None):
    a = parse(argv)
    if a.selftest:
        from .dpo_selftest import main as selftest
        return selftest()
    R = S.Run(a)
    if S.early_exit(R):
        return EXIT_OK
    T0 = S.T_START
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) else
                       (a.device if a.device != "auto" else "cpu"))
    cuda = dev.type == "cuda"
    prec = a.precision if a.precision != "auto" else ("bf16" if cuda else "fp32")
    a.precision = prec
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if not cuda and a.compile != "none":
        a.compile = "none"
    gpu = torch.cuda.get_device_name(0) if cuda else "cpu"
    R.beat("load", force=True, gpu=gpu, step=None)
    R.log("TRAIN_START" if not a.preflight else "PREFLIGHT_START", gpu, "torch", torch.__version__,
          json.dumps({k: v for k, v in vars(a).items() if k != "bucket_list"}))

    # ---- inputs and the preflight (every session)
    train, val = DD.PairSplit(a.pack, "train", a.max_tokens), DD.PairSplit(a.pack, "val", a.max_tokens)
    model = S.load_model(a, dev, R)
    if S.early_exit(R):
        return EXIT_OK
    body, emb = model.model, model.model.embed_tokens.weight
    tok_json = os.path.join(a.init_hf, "tokenizer.json")
    pf = DD.preflight(a.pack, tok_json, {"train": train, "val": val}, emb=emb, sample_per_category=a.preflight_sample,
                      seed=a.seed, log=R.log, vocab_size=emb.shape[0],
                      pack_tokenizer_json=a.pack_tokenizer or os.path.join(a.pack, "tokenizer.json"))
    for f in S.init_state_check(a, R):
        pf["failures"].append(f"init_state: {f}")
    pf["pass"] = not pf["failures"]
    pf.update(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), session=R.session, gpu=gpu)
    R.jdump("preflight.json", pf)
    R.log("PREFLIGHT", "PASS" if pf["pass"] else "FAIL", json.dumps(pf["failures"][:8]),
          "warnings", json.dumps(pf["warnings"][:8]))
    if a.preflight or not pf["pass"]:
        if not pf["pass"]:
            R.stop_record("preflight", "preflight failed", 0, EXIT_PREFLIGHT, failures=pf["failures"][:20])
        R.beat("done" if pf["pass"] else "failed", force=True)
        return EXIT_OK if pf["pass"] else EXIT_PREFLIGHT
    if S.early_exit(R):
        return EXIT_OK
    pad_id = S.pad_id_of(tok_json)

    # ---- the reference: the starting weights, frozen, before any checkpoint is loaded into the policy
    ref = copy.deepcopy(model)
    ref.requires_grad_(False)
    ref.eval()
    rbody, remb = ref.model, ref.model.embed_tokens.weight

    # ---- optimiser
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p is emb:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [{"params": [emb], "lr": a.lr, "weight_decay": 0.0, "base_lr": a.lr, "name": "emb"},
              {"params": decay, "lr": a.lr, "weight_decay": a.wd, "base_lr": a.lr, "name": "body"},
              {"params": no_decay, "lr": a.lr, "weight_decay": 0.0, "base_lr": a.lr, "name": "body_nd"}]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, **({"fused": True} if cuda else {}))
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    autocast = (lambda: torch.autocast(dev.type, dtype=torch.bfloat16)) if prec == "bf16" else \
        (lambda: torch.autocast(dev.type, enabled=False))

    names = R.ckpt_names()
    st = None
    if names:
        st = R.load(names[-1], model, opt)
        if a.mb_tokens == 0:
            a.mb_tokens = int(st["args"]["mb_tokens"])
        if st.get("config_hash") != config_hash(a):
            R.log(f"CONFIG_MISMATCH resume of {names[-1]} with other trajectory settings: refused")
            R.stop_record("config", "resume with other trajectory settings", st["step"], EXIT_CONFIG)
            return EXIT_CONFIG
        R.log("RESUMED", names[-1], "step", st["step"], "elapsed_s", round(st["elapsed_s"]))
    elif cuda:
        for g in opt.param_groups:
            for p in g["params"]:
                opt.state[p] = {"step": torch.zeros((), dtype=torch.float32, device=dev),
                                "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}

    def synthetic(L, mb):
        k = DD.pairs_per_micro(L, mb)
        x = np.full((2 * k, L + 1), pad_id, dtype=np.int64)
        m = np.zeros((2 * k, L + 1), dtype=np.uint8)
        m[:, 1:] = 1
        return x, m, np.full(k, L, dtype=np.int64), np.full(k, L, dtype=np.int64)

    def micro(x, m, nc, nr):
        return micro_terms(body, emb, rbody, remb, x, m, nc, nr, dev, autocast, a.beta, a.chosen_nll_weight,
                           recompute=cuda)

    # ---- micro-batch size: given, or the largest power of two whose largest and smallest buckets fit (eager)
    if a.mb_tokens == 0:
        total_mem = torch.cuda.get_device_properties(0).total_memory if cuda else 1 << 62
        for cand in (65536, 32768, 16384, 8192, 4096, 2048, 1024):
            if cand < 2 * a.bucket_list[-1]:
                continue
            ok = True
            for L in (a.bucket_list[-1], a.bucket_list[0]):
                t = None
                try:
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    t = micro(*synthetic(L, cand))
                    t["loss"].sum().backward()
                    peak = torch.cuda.max_memory_reserved() if cuda else 0
                    R.log(f"probe mb_tokens {cand} bucket {L}: peak reserved {peak / 2**30:.1f} GB of "
                          f"{total_mem / 2**30:.1f}")
                    ok &= peak <= 0.85 * total_mem
                except torch.cuda.OutOfMemoryError:
                    R.log(f"probe mb_tokens {cand} bucket {L}: OOM")
                    ok = False
                finally:
                    opt.zero_grad(set_to_none=True)
                    t = None
                    if cuda:
                        torch.cuda.empty_cache()
                if not ok:
                    break
            if ok:
                a.mb_tokens = cand
                break
        if a.mb_tokens == 0:
            R.stop_record("oom", "no micro-batch size fits", 0, EXIT_OOM)
            return EXIT_OOM
        R.log("micro-batch probe -> mb_tokens", a.mb_tokens)

    # ---- the plan of every epoch, fixed by (seed, epoch)
    plans = [DD.epoch_plan(train.length, a.seed, e, a.bucket_list, a.mb_tokens, a.batch_pairs) for e in range(a.epochs)]
    if a.debug_plant == "flat":  # selftest only: the same batch at every step, learning rate 0
        plans = [[plans[0][0]] * len(p) for p in plans]
    per_epoch = [len(p) for p in plans]
    total_steps = sum(per_epoch)
    warmup = max(1, round(a.warmup_frac * total_steps))
    digest = DD.plan_digest(plans)
    if st and st.get("plan_digest") != digest:
        R.log("CONFIG_MISMATCH the data plan differs from the checkpoint's: refused")
        R.stop_record("config", "data plan differs from the checkpoint's", st["step"], EXIT_CONFIG)
        return EXIT_CONFIG
    starts = np.concatenate([[0], np.cumsum(per_epoch)])
    seq_tokens = int(train.lens[:, 0].sum() * 2 + train.lens[:, 1:].sum())
    pad_slots = sum(2 * DD.pairs_per_micro(mb.L, a.mb_tokens) * mb.L for p in plans for s in p for mb in s)
    R.log(f"data: {len(train)} train pairs, {len(val)} val pairs, categories {train.categories}; {seq_tokens} tokens "
          f"per epoch (both sequences); steps per epoch {per_epoch}, total {total_steps}, warm-up {warmup}, "
          f"padding share {1 - a.epochs * seq_tokens / max(1, pad_slots):.3f}, plan {digest[:12]}")
    flat_step = max(a.flat_window, math.ceil(a.flat_share * total_steps))
    vsel = DD.val_selection(val, a.val_per_category, a.seed)
    vplan = DD.epoch_plan(val.length[vsel], a.seed, 0, a.bucket_list, a.mb_tokens, len(vsel), fixed_order=True)[0]

    # ---- compile (policy and reference), then warm every bucket shape once (timed; also proves each shape fits)
    compile_s = 0.0
    if a.compile == "layers":
        S.compile_layers(body, 8 * len(a.bucket_list))
        S.compile_layers(rbody, 8 * len(a.bucket_list))
        t0 = time.time()
        for L in reversed(a.bucket_list):
            if S.early_exit(R):
                return EXIT_OK
            t1 = time.time()
            try:
                t = micro(*synthetic(L, a.mb_tokens))
                t["loss"].sum().backward()
            except torch.cuda.OutOfMemoryError as e:
                R.log(f"OOM_STOP warm-up of bucket {L}: {str(e)[:200]}")
                R.stop_record("oom", f"bucket {L} does not fit at mb_tokens {a.mb_tokens}", st["step"] if st else 0,
                              EXIT_OOM)
                return EXIT_OOM
            t = None
            opt.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.synchronize()
            R.log(f"WARM bucket {L} x {2 * DD.pairs_per_micro(L, a.mb_tokens)}: {time.time() - t1:.1f}s"
                  + (f", peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GB" if cuda else ""))
            R.beat("compile", warm_bucket=L)
        compile_s = time.time() - t0
        R.log(f"COMPILE_WARM {compile_s:.0f}s for {len(a.bucket_list)} shapes")

    step = st["step"] if st else 0
    tokens = st.get("tokens", 0) if st else 0
    hist = list(st.get("loss_hist", [])) if st else []
    flat_done = bool(st.get("flat_checked")) if st else False
    tput_ref = st.get("tput_ref") if st else None
    if tput_ref and tput_ref.get("gpu") != gpu:
        R.log(f"TPUT_REF from {tput_ref.get('gpu')} is not for {gpu}: re-measured in this session")
        tput_ref = None
    prev_elapsed = max(st["elapsed_s"] if st else 0.0, sum(v for k, v in R.spent.items() if k != R.session))
    resumed_from = step if st else None

    def elapsed():
        return prev_elapsed + time.time() - T0

    def spend():
        if a.prior_cost >= 0:
            return a.prior_cost + (time.time() - T0) / 3600 * a.rate_per_hour
        return elapsed() / 3600 * a.rate_per_hour

    def state_extra():
        return {"tokens": tokens, "elapsed_s": elapsed(), "config_hash": config_hash(a), "plan_digest": digest,
                "args": {k: v for k, v in vars(a).items() if k != "bucket_list"}, "loss_hist": hist[-400:],
                "flat_checked": flat_done, "tput_ref": tput_ref, "total_steps": total_steps,
                "epoch": int(np.searchsorted(starts, step, side="right") - 1)}

    def evaluate(at_step) -> dict:
        t0 = time.time()
        model.eval()
        per: dict[str, dict] = {}
        tot: dict = {}
        ctx = torch.compiler.set_stance("force_eager") if hasattr(torch.compiler, "set_stance") else S._null()
        with ctx, torch.no_grad():
            for k, mb in enumerate(vplan):
                real = DD.Micro(mb.L, tuple(int(vsel[i]) for i in mb.idx))
                x, m, nc, nr = DD.assemble(val, real, a.mb_tokens, pad_id)
                t = micro_terms(body, emb, rbody, remb, x, m, nc, nr, dev, autocast, a.beta, a.chosen_nll_weight,
                                recompute=False)
                add_stats(tot, t)
                for q, i in enumerate(real.idx):
                    one = {kk: v[q:q + 1] for kk, v in t.items()}
                    add_stats(per.setdefault(val.categories[int(val.category[i])], {}), one)
                R.beat("eval", eval_batch=k)
        model.train()
        pm = {c: means(v) for c, v in per.items()}
        allm = means(tot)
        row = {"step": at_step, "val_loss": {c: v["dpo"] for c, v in pm.items()},
               "val_acc": {c: v["acc"] for c, v in pm.items()}, "val_pairs": {c: v["n"] for c, v in pm.items()},
               "val_margin": {c: v["margin"] for c, v in pm.items()},
               "val_chosen_nll_by_cat": {c: v["nll"] for c, v in pm.items()},
               "val_dpo_all": allm["dpo"], "val_acc_all": allm["acc"], "val_margin_all": allm["margin"],
               "val_chosen_nll": allm["nll"], "val_chosen_nll_ref": allm["ref_nll"],
               "val_drift_chosen": allm["drift_c"], "val_drift_rejected": allm["drift_r"],
               "val_acc_macro": statistics.mean(v["acc"] for v in pm.values()) if pm else None,
               "seconds": round(time.time() - t0, 1), "gpu": gpu}
        with open(R.evalp, "a") as f:
            f.write(json.dumps(row) + "\n")
        R.log("EVAL", at_step, "acc", json.dumps({c: round(v, 3) for c, v in row["val_acc"].items()}),
              f"all acc {allm['acc']:.3f} dpo {allm['dpo']:.4f} margin {allm['margin']:.4f} chosen nll "
              f"{allm['nll']:.4f} (ref {allm['ref_nll']:.4f}) drift c {allm['drift_c']:+.4f} r {allm['drift_r']:+.4f} "
              f"{row['seconds']}s")
        R.beat("train")
        return row

    if S.early_exit(R):
        return EXIT_OK
    # padding gate, every session, on the chosen and rejected sequences (reasoning in sft_padprobe.py)
    from . import sft_padprobe as PP
    sv = DD.SeqView(train)
    pick = PP.select(sv, a.pad_probe_n, a.bucket_list, a.seed)
    probe = PP.run(model, sv, pick, a.bucket_list, a.mb_tokens, pad_id, emb.shape[0], dev, bf16=False, seed=a.seed,
                   tok_tol=a.pad_probe_tok_tol, mean_tol=a.pad_probe_mean_tol, content_tol=a.pad_probe_content_tol)
    R.jdump("pad_probe.json", probe)
    R.log("PAD_PROBE", "PASS" if probe["pass"] else "FAIL", json.dumps({k: v for k, v in probe.items()
                                                                         if k != "examples_detail"}))
    if not probe["pass"]:
        R.stop_record("preflight", "padding changes a sequence's log-probability", step, EXIT_PREFLIGHT,
                      pad_probe=probe)
        R.beat("failed", force=True)
        return EXIT_PREFLIGHT

    if S.early_exit(R):
        return EXIT_OK
    exit_code = EXIT_OK

    def stop(kind, reason, code=EXIT_OK):
        nonlocal exit_code
        if not R.stop_reason:
            R.stop_reason, R.stop_kind = reason, kind
        if code and not exit_code:
            exit_code = code

    def drift_check(row):
        cur, start = row["val_chosen_nll"], row["val_chosen_nll_ref"]
        if cur > a.nll_drift_factor * start and cur - start >= a.nll_drift_min:
            R.log(f"NLL_DRIFT_STOP step {row['step']}: chosen NLL on val {cur:.4f} against {start:.4f} at the start")
            stop("nll_drift", f"chosen NLL on val {cur:.4f} over {a.nll_drift_factor} x its start {start:.4f}",
                 EXIT_FLAT)

    if step == 0 and not a.no_eval_at_start and not a.debug_plant:
        evaluate(0)

    ckpt_at = {int(x) for x in a.ckpt_at.split(",") if x.strip()}
    plant_nan = int(a.debug_plant.split("@")[1]) if a.debug_plant.startswith("nan@") else -1
    plant_slow = int(a.debug_plant.split("@")[1]) if a.debug_plant.startswith("slow@") else -1
    times: list[tuple[int, float, float]] = []
    tput_bad, tput_win_end = 0, None
    steps_this_run = 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    R.beat("train", force=True, step=step, total_steps=total_steps, resumed_from=resumed_from, gpu=gpu)

    while True:
        if step >= total_steps:
            stop("done", "schedule done")
        if os.path.exists(os.path.join(a.run_dir, "STOP")):
            stop("stop_file", "STOP file")
        if a.max_steps and steps_this_run >= a.max_steps:
            stop("max_steps", "max-steps")
        est = (statistics.median([t for _, t, _ in times[-20:]]) if times else a.step_s_est) + R.last_save_s + \
            a.cap_margin_s
        if a.max_cost > 0 and spend() + est / 3600 * a.rate_per_hour > a.max_cost:
            stop("cap", f"cost cap {a.max_cost:.2f} (spent {spend():.2f})")
        if a.max_hours > 0 and (elapsed() + est) / 3600 > a.max_hours:
            stop("cap", f"wall-time cap {a.max_hours} h")
        if a.session_hours > 0 and (time.time() - T0 + est) / 3600 > a.session_hours:
            stop("session_limit", f"session limit {a.session_hours} h (resume to continue)")
        if R.stop_reason:
            break
        t0 = time.time()
        ep = int(np.searchsorted(starts, step, side="right") - 1)
        micros = plans[ep][step - int(starts[ep])]
        mult = 0.0 if a.debug_plant == "flat" else S.lr_mult(step, warmup, total_steps)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        batches = [DD.assemble(train, mb, a.mb_tokens, pad_id) for mb in micros]
        n_pairs = sum(len(mb.idx) for mb in micros)
        n_real = sum(int(train.lens[i, 0] * 2 + train.lens[i, 1] + train.lens[i, 2]) for mb in micros for i in mb.idx)
        slots = sum(2 * DD.pairs_per_micro(mb.L, a.mb_tokens) * mb.L for mb in micros)
        acc: dict = {}
        try:
            ltot = torch.zeros((), device=dev)
            for x, m, nc, nr in batches:
                if not len(nc):
                    continue
                t = micro(x, m, nc, nr)
                ls = t["loss"].sum()
                (ls / n_pairs).backward()
                ltot += ls.detach()
                add_stats(acc, t)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip, foreach=cuda or None)
            loss = (ltot / max(1, n_pairs)).item()
            gnv = gn.item()
            if step + 1 == plant_nan:
                loss = float("nan")
            if not (math.isfinite(loss) and math.isfinite(gnv)):
                R.log(f"NAN_STOP step {step + 1} loss {loss} grad_norm {gnv}: no checkpoint, last good one kept")
                stop("nan", f"non-finite loss {loss} or grad norm {gnv} at step {step + 1}", EXIT_NAN)
                break
            opt.step()
            opt.zero_grad(set_to_none=True)
        except torch.cuda.OutOfMemoryError as e:
            R.log(f"OOM_STOP step {step + 1}: {str(e)[:300]}")
            stop("oom", f"out of memory at step {step + 1}", EXIT_OOM)
            break
        if cuda:
            torch.cuda.synchronize()
        if a.debug_step_sleep:
            time.sleep(a.debug_step_sleep)
        if plant_slow >= 0 and step + 1 >= plant_slow:
            time.sleep(0.25)
        dt = time.time() - t0
        step += 1
        steps_this_run += 1
        tokens += n_real
        sm = means(acc)
        hist.append(sm["dpo"])
        pad_tok_s = slots / dt
        if steps_this_run > a.tput_skip:
            times.append((step, dt, pad_tok_s))
        row = {"step": step, "t": round(time.time(), 2), "epoch": ep, "loss": loss, "dpo": sm["dpo"],
               "chosen_nll": sm["nll"], "acc": sm["acc"], "margin": sm["margin"], "drift_chosen": sm["drift_c"],
               "drift_rejected": sm["drift_r"], "lr": a.lr * mult, "grad_norm": gnv, "step_s": round(dt, 4),
               "tok_s": round(pad_tok_s), "real_tok_s": round(n_real / dt), "pairs": n_pairs, "micro": len(micros),
               "tokens": tokens, "elapsed_s": round(elapsed(), 1), "cost": round(spend(), 3)}
        if cuda:
            row.update(mem_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       mem_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
        R.trainf.write(json.dumps(row) + "\n")
        R.trainf.flush()
        R.note_spent()
        R.beat("train", step=step, epoch=ep, tokens=tokens, loss=round(loss, 5), dpo=round(sm["dpo"], 5),
               chosen_nll=round(sm["nll"], 5), acc=round(sm["acc"], 4), margin=round(sm["margin"], 5),
               drift_chosen=round(sm["drift_c"], 5), drift_rejected=round(sm["drift_r"], 5), lr=a.lr * mult,
               elapsed_s=round(elapsed(), 1), cost=round(spend(), 3), tok_s=row["tok_s"])
        if step % 10 == 0 or steps_this_run <= 5:
            R.log(f"step {step}/{total_steps} ep {ep} loss {loss:.4f} dpo {sm['dpo']:.4f} nll {sm['nll']:.4f} acc "
                  f"{sm['acc']:.3f} margin {sm['margin']:+.4f} drift c {sm['drift_c']:+.4f} r {sm['drift_r']:+.4f} "
                  f"lr {a.lr * mult:.2e} gn {gnv:.3f} {pad_tok_s:.0f} tok/s {row['cost']:.2f}")

        # flat DPO loss: against ln 2, where it starts with the policy equal to the reference
        if not flat_done and step >= flat_step and len(hist) >= a.flat_window:
            flat_done = True
            recent = statistics.mean(hist[-a.flat_window:])
            R.log(f"FLAT_CHECK step {step}: DPO term, mean of the last {a.flat_window} steps {recent:.4f} against "
                  f"ln 2 - {a.flat_margin} = {LN2 - a.flat_margin:.4f}")
            if recent >= LN2 - a.flat_margin:
                stop("flat", f"DPO loss {recent:.4f} not below ln 2 - {a.flat_margin} at step {step}", EXIT_FLAT)
        # throughput windows
        if len(times) >= a.tput_window and (tput_win_end is None or step - tput_win_end >= a.tput_window):
            med = statistics.median(t for _, _, t in times[-a.tput_window:])
            tput_win_end = step
            if tput_ref is None or tput_ref.get("source") != "measured":
                tput_ref = {"value": med, "gpu": gpu, "source": "measured", "step": step}
                R.log(f"TPUT_REF measured {med:.0f} padded tok/s on {gpu} at step {step}")
                if a.expect_tok_s and med < a.tput_min_frac * a.expect_tok_s:
                    R.log(f"TPUT_WARN measured {med:.0f} is under {a.tput_min_frac} x the estimate "
                          f"{a.expect_tok_s:.0f} (estimate: warning only)")
            elif med < a.tput_min_frac * tput_ref["value"]:
                tput_bad += 1
                R.log(f"TPUT_LOW window to step {step}: {med:.0f} against {tput_ref['value']:.0f} ({tput_bad} of "
                      f"{a.tput_windows})")
                if tput_bad >= a.tput_windows:
                    stop("slow", f"throughput {med:.0f} under {a.tput_min_frac} x measured {tput_ref['value']:.0f} "
                         f"for {tput_bad} windows", EXIT_SLOW)
            else:
                tput_bad = 0
        elif a.expect_tok_s and tput_ref is None and len(times) >= 5 and step % 5 == 0:
            med = statistics.median(t for _, _, t in times[-a.tput_window:])
            if med < a.tput_min_frac * a.expect_tok_s:
                R.log(f"TPUT_WARN {med:.0f} padded tok/s under {a.tput_min_frac} x the estimate {a.expect_tok_s:.0f} "
                      "(no measured reference yet: warning only)")
        if R.stop_reason:
            break
        if a.eval_every and step % a.eval_every == 0 and step < total_steps:
            drift_check(evaluate(step))
            if R.stop_reason:
                break
        epoch_end = step in set(starts[1:].tolist())
        if (step % a.ckpt_every == 0 or epoch_end or step in ckpt_at) and step < total_steps:
            R.save(model, opt, step, state_extra(), milestone=epoch_end)

    R.log("STOP", R.stop_reason or f"exit {exit_code}", "step", step)
    if exit_code in (EXIT_OK, EXIT_FLAT, EXIT_SLOW):
        if R.last_saved_step != step and f"step-{step:09d}" not in R.ckpt_names() and steps_this_run:
            R.save(model, opt, step, state_extra(), milestone=step >= total_steps)
        if step >= total_steps and steps_this_run and a.eval_every:
            row = evaluate(step)   # recorded; the schedule is over, so a drift here is reported, not a stop
            if row["val_chosen_nll"] > a.nll_drift_factor * row["val_chosen_nll_ref"] and \
                    row["val_chosen_nll"] - row["val_chosen_nll_ref"] >= a.nll_drift_min:
                R.log("NLL_DRIFT_WARN at the end of the schedule (the run is complete; read evals.jsonl)")
        if R.writer is not None:
            R.writer.join()
        if step >= total_steps and a.final_hf:
            S.write_final_hf(R, model, a.init_hf, step)
    elif R.writer is not None:
        R.writer.join()
    if times:
        summ = {"gpu": gpu, "mb_tokens": a.mb_tokens, "batch_pairs": a.batch_pairs, "compile": a.compile,
                "compile_s": compile_s, "steps_timed": len(times),
                "median_step_s": statistics.median(t for _, t, _ in times),
                "tok_s_median": statistics.median(t for _, _, t in times),
                "peak_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
                "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
                "stop": R.stop_reason, "step": step, "session": R.session}
        R.jdump(f"speed_{os.getpid()}.json", summ)
        R.log("SPEED", json.dumps(summ))
    kind = R.stop_kind or ("error" if exit_code else "done")
    if kind == "signal" and not steps_this_run:
        kind = "stop"
    R.stop_record(kind, R.stop_reason or f"exit {exit_code}", step, exit_code, total_steps=total_steps,
                  final=step >= total_steps)
    R.beat("done" if exit_code == EXIT_OK else "stopped", force=True, step=step, cost=round(spend(), 3))
    R.log("TRAIN_DONE" if exit_code == EXIT_OK else "TRAIN_FAIL", exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
