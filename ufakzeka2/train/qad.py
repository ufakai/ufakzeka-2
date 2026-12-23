"""Quantisation-aware distillation (QAD) of ufakzeka-2 for one llama.cpp target on one GPU (stage 7).

    python -m ufakzeka2.train.qad --target q4_k_m --init-hf /vol/<start>/final_hf --init-state /vol/<start>/model.pt \
        --pack /vol/pack/qad_pack_v1 --verify-report /vol/<start>/verify_q4_k_m.json --run-dir /vol/runs/qad/q4_k_m \
       
    python -m ufakzeka2.train.qad ... --preflight     # checks only, writes preflight.json
    python -m ufakzeka2.train.qad --selftest          # toy model and toy pack on CPU

Student: the start model's fp32 weights, seen through llama.cpp's quantisation of the target (`ufakzeka2.quant`): before
every step the parameters are replaced by the dequantised values the target GGUF would hold (exact simulator,
`--sim-refresh-every 1`; or the cached-scale variant that redoes the exact search every N steps), the step's forward
and backward run on them, the fp32 master weights come back, and the optimiser applies the gradient to the masters
(the straight-through estimator). Teacher: the start weights frozen in bf16 (the bf16 release file's values), copied
before any checkpoint is loaded, never given to the optimiser, evaluated under no_grad in the same micro-batch.
Loss: per reply token, KL(teacher || student) over the full vocabulary, summed over the step's reply tokens and divided
by their count; the head runs only on reply positions, in recomputed chunks of `--kl-chunk` positions.

Data: a QAD pack (`qad_data.py`: on-policy samples of the start model across modes chat, spoken, tools, no_tool,
grounded, maths, code), read, bucketed and planned exactly as SFT (`sft_data.py`): each sample its own right-padded
row, length buckets, `--batch-tokens` padded slots per step, a plan fixed by (seed, epoch), so a resume is exact.

Evaluation (on val, the exact simulator every time, the cache untouched): per mode and overall, the mean KL per reply
token and the share of reply positions where the student's top token equals the teacher's, and both models' NLL of the
sampled reply. The evaluation at step 0 is the plain quantisation of the start model (the "plain twin" of the ship
rules); the run's progress is measured against it.

Settings: learning rate 1e-6, about 16 sequences a step
(65,536 padded slots), a few hundred million tokens; AdamW betas 0.9/0.95, weight decay 0, clip 1.0, linear warm-up
over 3% then linear decay to 0 (`sft.lr_mult`), bf16 autocast over fp32 masters (the dequantised weights are rounded to
bf16 inside the matmuls, 2^-9 relative, against quantisation steps of 2^-3 to 2^-5 of a block's range; `--precision
fp32` avoids it at a large speed cost).

Gate before any step: `--verify-report` is the report of `python -m ufakzeka2.quant.verify`
on the start checkpoint and the GGUF the stock tools made from it with this target's options; it must pass, name the
same options and the same pinned llama.cpp commit as this code. The preflight also requires the device's simulator
bytes to equal the CPU's on one tensor of every (type, row length) group (the CPU path is the one the tests compare
with llama.cpp bit for bit), and the pack's manifest, tokenizer and id range.

Export hook: at the end of the schedule `final_hf/` (the masters in bf16, the stock converter's input) and
`export.json` / `export.sh` with the stock commands that make the shipped GGUF (convert_hf_to_gguf.py --outtype bf16
--no-mtp, llama-quantize with this run's options and the same importance matrix file, then the verifier on the
result). The GGUF is never written by this code: mainline tools only.

Contract kept from `sft.py` (its `Run` class): heartbeat.json, stop.json, run_state.json, train.jsonl, evals.jsonl,
SIGTERM or a STOP file saves a checkpoint, checkpoint layout and manifest, spend across sessions, exit codes 0 done or
stopped, 2 NaN, 3 out of memory, 4 a training-quality guard, 5 throughput, 6 preflight, 7 resume with other settings.
Guards beyond the cost caps: NaN; flat KL (at `--flat-share` of the steps the mean training KL of the last
`--flat-window` steps must be below the mean of the first `--flat-start-steps`); KL rise (a val KL above
`--kl-rise-factor` times the step-0 value stops the run with a checkpoint, exit 4); throughput windows as SFT.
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
import shlex
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import qad_data as QD
from . import sft as S
from . import sft_data as D

EXIT_OK, EXIT_NAN, EXIT_OOM, EXIT_FLAT, EXIT_SLOW, EXIT_PREFLIGHT, EXIT_CONFIG = (S.EXIT_OK, S.EXIT_NAN, S.EXIT_OOM,
                                                                                    S.EXIT_FLAT, S.EXIT_SLOW,
                                                                                    S.EXIT_PREFLIGHT, S.EXIT_CONFIG)
TRAJECTORY_KEYS = ("target", "release_options", "imatrix_sha", "epochs", "lr", "warmup_frac", "wd", "clip",
                   "batch_tokens", "mb_tokens", "buckets", "group", "seed", "precision", "init_state",
                   "sim_refresh_every")
PRESET = {"q4_0": "Q4_0", "q4_k_m": "Q4_K_M", "q3_k_m": "Q3_K_M"}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    a("--selftest", action="store_true", help="toy model and toy pack on CPU, then exit")
    a("--init-hf", help="HF model dir of the start model: config, tokenizer and weights")
    a("--init-state", default="", help="fp32 state dict (checkpoint model.pt, no lm_head) loaded over --init-hf")
    a("--pack", help="QAD pack dir (qad_data.py)")
    a("--run-dir")
    a("--stage", default="qad")
    a("--target", choices=sorted(PRESET), help="llama.cpp preset the student is quantised to")
    a("--release-options", action="store_true",
      help="the release options of export/gguf.py (importance matrix; Q4_0 also Q8_0 embeddings, Q4_0 ffn_down) "
           "instead of the plain preset")
    a("--imatrix", default="", help="imatrix GGUF (llama-imatrix) the release quantisation will use; required with "
                                    "--release-options")
    a("--verify-report", default="", help="quant.verify report of the start checkpoint for these options")
    a("--no-verify-gate", action="store_true", help="selftest only: skip the verify-report gate")
    a("--sim-refresh-every", type=int, default=1, help="1: exact simulator every step; N: cached scales, the exact "
                                                       "search every N steps")
    a("--sim-chunk-elems", type=int, default=1 << 25)
    a("--preflight", action="store_true", help="run the preflight only and exit (0 pass, 6 fail)")
    a("--epochs", type=int, default=1)
    a("--lr", type=float, default=1e-6)
    a("--warmup-frac", type=float, default=0.03)
    a("--wd", type=float, default=0.0)
    a("--clip", type=float, default=1.0)
    a("--batch-tokens", type=int, default=65536, help="padded token slots per optimiser step")
    a("--mb-tokens", type=int, default=8192, help="padded token slots per micro-batch; 0 = probe the largest")
    a("--buckets", default=",".join(str(x) for x in D.DEFAULT_BUCKETS))
    a("--group", type=int, default=16384)
    a("--kl-chunk", type=int, default=4096, help="reply positions per head chunk (two [chunk, vocab] fp32 tensors)")
    a("--seed", type=int, default=0)
    a("--device", default="auto")
    a("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    a("--compile", choices=("none", "layers"), default="layers")
    a("--grad-ckpt", action="store_true")
    a("--eval-every", type=int, default=200)
    a("--val-per-family", type=int, default=200)
    a("--no-eval-at-start", action="store_true")
    a("--ckpt-every", type=int, default=200)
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
    a("--flat-start-steps", type=int, default=20)
    a("--flat-window", type=int, default=50)
    a("--kl-rise-factor", type=float, default=1.10, help="stop when a val KL exceeds this times the step-0 value")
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
    for k in ("init_hf", "pack", "run_dir", "target"):
        if not getattr(args, k):
            ap.error(f"--{k.replace('_', '-')} is required")
    args.bucket_list = tuple(int(x) for x in args.buckets.split(","))
    if list(args.bucket_list) != sorted(set(args.bucket_list)):
        ap.error("--buckets must rise")
    if args.mb_tokens and (args.batch_tokens % args.mb_tokens or args.mb_tokens < args.bucket_list[-1]):
        ap.error("--mb-tokens must divide --batch-tokens and hold one row of the largest bucket")
    if args.release_options and not args.imatrix:
        ap.error("--release-options needs --imatrix (the file the release quantisation uses)")
    if args.imatrix and not args.release_options:
        ap.error("--imatrix is used with --release-options only (the plain presets quantise without one)")
    if args.sim_refresh_every < 1:
        ap.error("--sim-refresh-every must be >= 1")
    args.imatrix_sha = QD.sha_file(args.imatrix) if args.imatrix else ""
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


def options(a):
    from ..quant import type_map as TM
    return (TM.PLANNED_RELEASE if a.release_options else TM.TARGETS)[a.target]


# ---------------------------------------------------------------- loss

def _kl_rows(hs, w, ht, wt):
    """Per-position KL(teacher || student) over the vocabulary, fp32."""
    ls = F.log_softmax(F.linear(hs, w).float(), dim=-1)
    lt = F.log_softmax(F.linear(ht, wt).float(), dim=-1)
    return (lt.exp() * (lt - ls)).sum(-1)


def _eval_rows(hs, w, ht, wt, tgt):
    """KL, top-token agreement, student NLL and teacher NLL per position."""
    zs, zt = F.linear(hs, w).float(), F.linear(ht, wt).float()
    ls, lt = F.log_softmax(zs, dim=-1), F.log_softmax(zt, dim=-1)
    kl = (lt.exp() * (lt - ls)).sum(-1)
    agree = (zs.argmax(-1) == zt.argmax(-1)).float()
    return kl, agree, -ls.gather(1, tgt[:, None])[:, 0], -lt.gather(1, tgt[:, None])[:, 0]


def hidden_at(body, inp, sel):
    h = body(input_ids=inp).last_hidden_state
    return h.reshape(-1, h.shape[-1]).index_select(0, sel)


def micro_kl_sum(body, w, tbody, tw, inp, sel, autocast, chunk: int, recompute: bool):
    """Summed KL over the reply positions `sel` of one micro-batch (grad on the student only)."""
    with torch.no_grad(), autocast():
        ht = hidden_at(tbody, inp, sel)
    with autocast():
        hs = hidden_at(body, inp, sel)
        tot = hs.new_zeros((), dtype=torch.float32)
        for c0 in range(0, hs.shape[0], chunk):
            a, b = hs[c0:c0 + chunk], ht[c0:c0 + chunk]
            k = checkpoint(_kl_rows, a, w, b, tw, use_reentrant=False) if recompute else _kl_rows(a, w, b, tw)
            tot = tot + k.sum()
    return tot


# ---------------------------------------------------------------- export hook

def export_commands(a, run_dir: str, opt, llama_cpp: str = "$LLAMA_CPP", out_dir: str = "$OUT") -> list[list[str]]:
    """The stock commands that turn this run's final_hf into the shipped GGUF, and the check that the file equals the
    simulator the run trained against."""
    j = os.path.join
    hf = j(run_dir, "final_hf")
    bf16 = j(out_dir, f"ufakzeka-2-{a.target}-BF16.gguf")
    q = j(out_dir, f"ufakzeka-2-{PRESET[a.target]}.gguf")
    quant = [j(llama_cpp, "build/bin/llama-quantize"), *(["--imatrix", a.imatrix] if a.imatrix else []), *opt.args(),
             bf16, q, PRESET[a.target]]
    ver = ["python", "-m", "ufakzeka2.quant.verify", "--hf", hf, "--gguf", q, "--target", a.target,
           *(["--release", "--imatrix", a.imatrix] if a.release_options else []), "--out", j(out_dir, "verify.json")]
    return [["python", j(llama_cpp, "convert_hf_to_gguf.py"), hf, "--outtype", "bf16", "--no-mtp", "--outfile", bf16],
            quant, ver]


def write_export(R, a, opt, step: int):
    from ..quant import ggml_sim as G
    cmds = export_commands(a, a.run_dir, opt)
    rec = {"target": a.target, "preset": PRESET[a.target], "release_options": a.release_options,
           "llama_quantize_args": opt.args(), "imatrix": a.imatrix or None, "imatrix_sha256": a.imatrix_sha or None,
           "llama_cpp_pin": G.PIN, "step": step, "commands": [" ".join(shlex.quote(x) for x in c) for c in cmds],
           "notes": ["build llama.cpp at the pinned commit; on x86-64 a stock build is fine, on arm64 configure with "
                     "-DCMAKE_C_FLAGS=-ffp-contract=off (an arm64 build contracts a*b+c in the reference quantisers "
                     "and about 1% of K-quant super-blocks differ); the verifier step catches either way",
                     "use the importance matrix file named here (the one the run trained against), not a new one"]}
    R.jdump("export.json", rec)
    with open(os.path.join(a.run_dir, "export.sh"), "w") as f:
        f.write("#!/bin/sh\nset -e\n# LLAMA_CPP: the pinned llama.cpp checkout and build; OUT: an output directory\n")
        for c in rec["commands"]:
            f.write(c + "\n")
    R.log("EXPORT_COMMANDS written (export.json, export.sh)")


def verify_gate(a, opt) -> list[str]:
    from ..quant import ggml_sim as G
    if a.no_verify_gate:
        return []
    if not a.verify_report or not os.path.exists(a.verify_report):
        return [f"verify report {a.verify_report or '(none)'} missing: run ufakzeka2.quant.verify on the start "
                "checkpoint's GGUF first"]
    rep = json.load(open(a.verify_report))
    out = []
    if not rep.get("pass"):
        out.append(f"verify report failed: {rep.get('failures', [])[:3]}")
    want = vars(opt) | {"tensor_types": [list(x) for x in opt.tensor_types]}
    got = dict(rep.get("options") or {})
    got["tensor_types"] = [list(x) for x in got.get("tensor_types", [])]
    if got != want:
        out.append(f"verify report options {got} differ from this run's {want}")
    if rep.get("pin") != G.PIN:
        out.append(f"verify report pin {rep.get('pin')} differs from {G.PIN}")
    return out


# ---------------------------------------------------------------- main

def main(argv=None):
    a = parse(argv)
    if a.selftest:
        from .qad_selftest import main as selftest
        return selftest()
    from ..quant import imatrix as IM
    from ..quant import qad_sim as QS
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
    opt_q = options(a)

    # ---- inputs, the teacher, the simulator plan
    train, val = D.PackSplit(a.pack, "train"), D.PackSplit(a.pack, "val")
    model = S.load_model(a, dev, R)
    if S.early_exit(R):
        return EXIT_OK
    teacher = copy.deepcopy(model).to(torch.bfloat16)   # the start weights, before any checkpoint is loaded
    teacher.requires_grad_(False)
    teacher.eval()
    tbody, temb = teacher.model, teacher.model.embed_tokens.weight
    body, emb = model.model, model.model.embed_tokens.weight
    cfg = json.load(open(os.path.join(a.init_hf, "config.json")))
    imv = IM.load_values(a.imatrix) if a.imatrix else None
    cache = a.sim_refresh_every > 1
    plan = QS.QuantPlan(model, cfg, opt_q, imv, chunk_elems=a.sim_chunk_elems, cache=cache)
    R.log("QUANT_PLAN", a.target, "release" if a.release_options else "plain", json.dumps(plan.summary()))

    # ---- preflight (every session)
    tok_json = os.path.join(a.init_hf, "tokenizer.json")
    pf = QD.preflight(a.pack, tok_json, {"train": train, "val": val}, vocab_size=emb.shape[0], log=R.log)
    for f in S.init_state_check(a, R):
        pf["failures"].append(f"init_state: {f}")
    for f in verify_gate(a, opt_q):
        pf["failures"].append(f"verify gate: {f}")
    for f in QS.device_parity(plan):
        pf["failures"].append(f"device parity: {f}")
    pf["pass"] = not pf["failures"]
    pf.update(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), session=R.session, gpu=gpu,
              quant_plan=plan.summary(), options=vars(opt_q) | {"tensor_types": list(opt_q.tensor_types)})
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

    # ---- optimiser (masters only; the cache buffers are not parameters)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim >= 2 else no_decay).append(p)
    groups = [{"params": decay, "lr": a.lr, "weight_decay": a.wd, "base_lr": a.lr, "name": "matrices"},
              {"params": no_decay, "lr": a.lr, "weight_decay": 0.0, "base_lr": a.lr, "name": "vectors"}]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, **({"fused": True} if cuda else {}))
    if a.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    autocast = (lambda: torch.autocast(dev.type, dtype=torch.bfloat16)) if prec == "bf16" else \
        (lambda: torch.autocast(dev.type, enabled=False))

    names = R.ckpt_names()
    st = None
    if names:
        # the settings first: a checkpoint of other quantisation settings holds other cache buffers and would not load
        st0 = json.load(open(os.path.join(a.run_dir, "ckpt", names[-1], "state.json")))
        if a.mb_tokens == 0:
            a.mb_tokens = int(st0["args"]["mb_tokens"])
        if st0.get("config_hash") != config_hash(a):
            R.log(f"CONFIG_MISMATCH resume of {names[-1]} with other trajectory settings: refused")
            R.stop_record("config", "resume with other trajectory settings", st0["step"], EXIT_CONFIG)
            return EXIT_CONFIG
        st = R.load(names[-1], model, opt)
        if cache and st.get("sim_cache_ready"):
            plan.mark_loaded()
        R.log("RESUMED", names[-1], "step", st["step"], "elapsed_s", round(st["elapsed_s"]))
    elif cuda:
        for g in opt.param_groups:
            for p in g["params"]:
                opt.state[p] = {"step": torch.zeros((), dtype=torch.float32, device=dev),
                                "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}

    def micro(x, m, recompute):
        inp, tgt, sel, n = S.to_device(x, m, dev)
        if n == 0:
            return None, 0
        return micro_kl_sum(body, emb, tbody, temb, inp, sel, autocast, a.kl_chunk, recompute), n

    def synthetic(L, mb):
        x = np.full((D.rows_for(L, mb), L + 1), pad_id, dtype=np.int64)
        m = np.zeros_like(x, dtype=np.uint8)
        m[:, 1:] = 1
        return x, m

    def sim_apply(exact: bool, update: bool = True):
        t0 = time.time()
        stash = plan.apply(exact=exact, update_cache=update)
        if cuda:
            torch.cuda.synchronize()
        return stash, time.time() - t0

    # ---- the simulator's cost, measured once per session (exact, and cached when used); on a fresh start this is
    # also the first refresh of the cache (the step-0 refresh repeats it on the same weights)
    stash, sim_exact_s = sim_apply(True, update=cache and not plan.refreshed)
    plan.restore(stash)
    sim_cached_s = None
    if cache and plan.refreshed:
        stash, sim_cached_s = sim_apply(False)
        plan.restore(stash)
    R.log(f"SIM_TIMING exact {sim_exact_s:.2f}s" + (f" cached {sim_cached_s:.2f}s" if sim_cached_s is not None else ""))
    stash = None

    # ---- micro-batch size: given, or the largest power of two whose largest and smallest buckets fit (eager), with
    # the quantised weights in place and the masters stashed (the training memory)
    if a.mb_tokens == 0:
        total_mem = torch.cuda.get_device_properties(0).total_memory if cuda else 1 << 62
        stash = plan.apply(exact=not cache, update_cache=False)
        for cand in (65536, 32768, 16384, 8192, 4096, 2048, 1024):
            if cand < a.bucket_list[-1] or a.batch_tokens % cand:
                continue
            ok = True
            for L in (a.bucket_list[-1], a.bucket_list[0]):
                t = None
                try:
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    t, _ = micro(*synthetic(L, cand), recompute=cuda)
                    t.backward()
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
        plan.restore(stash)
        stash = None
        if a.mb_tokens == 0:
            R.stop_record("oom", "no micro-batch size fits", 0, EXIT_OOM)
            return EXIT_OOM
        R.log("micro-batch probe -> mb_tokens", a.mb_tokens)
    n_micro = a.batch_tokens // a.mb_tokens

    # ---- the plan of every epoch, fixed by (seed, epoch)
    plans = [D.epoch_plan(train.length, a.seed, e, a.bucket_list, a.mb_tokens, n_micro, a.group)
             for e in range(a.epochs)]
    if a.debug_plant == "flat":
        plans = [[plans[0][0]] * len(p) for p in plans]
    per_epoch = [len(p) for p in plans]
    total_steps = sum(per_epoch)
    warmup = max(1, round(a.warmup_frac * total_steps))
    digest = D.plan_digest(plans)
    if st and st.get("plan_digest") != digest:
        R.log("CONFIG_MISMATCH the data plan differs from the checkpoint's: refused")
        R.stop_record("config", "data plan differs from the checkpoint's", st["step"], EXIT_CONFIG)
        return EXIT_CONFIG
    starts = np.concatenate([[0], np.cumsum(per_epoch)])
    loss_tok = int(sum(train.n_loss_meta))
    R.log(f"data: {len(train)} train samples, {len(val)} val, modes {train.families}; {loss_tok} reply tokens per "
          f"epoch; steps per epoch {per_epoch}, total {total_steps}, warm-up {warmup}, plan {digest[:12]}")
    flat_step = max(a.flat_window + a.flat_start_steps, math.ceil(a.flat_share * total_steps))
    vsel = D.val_selection(val, a.val_per_family, a.seed)
    vplan = D.epoch_plan(val.length[vsel], a.seed, 0, a.bucket_list, a.mb_tokens, 1, fixed_order=True)

    # ---- compile, then warm every bucket shape once with the training memory in place
    compile_s = 0.0
    if a.compile == "layers":
        S.compile_layers(body, 8 * len(a.bucket_list))
        S.compile_layers(tbody, 8 * len(a.bucket_list))
        stash = plan.apply(exact=not cache, update_cache=False)
        t0 = time.time()
        for L in reversed(a.bucket_list):
            if S.early_exit(R):
                plan.restore(stash)
                return EXIT_OK
            t1 = time.time()
            try:
                t, _ = micro(*synthetic(L, a.mb_tokens), recompute=cuda)
                t.backward()
            except torch.cuda.OutOfMemoryError as e:
                plan.restore(stash)
                R.log(f"OOM_STOP warm-up of bucket {L}: {str(e)[:200]}")
                R.stop_record("oom", f"bucket {L} does not fit at mb_tokens {a.mb_tokens}", st["step"] if st else 0,
                              EXIT_OOM)
                return EXIT_OOM
            t = None
            opt.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.synchronize()
            R.log(f"WARM bucket {L} x {D.rows_for(L, a.mb_tokens)}: {time.time() - t1:.1f}s"
                  + (f", peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GB" if cuda else ""))
            R.beat("compile", warm_bucket=L)
        plan.restore(stash)
        stash = None
        compile_s = time.time() - t0
        R.log(f"COMPILE_WARM {compile_s:.0f}s for {len(a.bucket_list)} shapes")

    step = st["step"] if st else 0
    tokens = st.get("tokens", 0) if st else 0
    hist = list(st.get("loss_hist", [])) if st else []
    kl_first = st.get("kl_first") if st else None     # mean training KL of the first steps, kept across resumes
    flat_done = bool(st.get("flat_checked")) if st else False
    kl_start = st.get("val_kl_start") if st else None
    tput_ref = st.get("tput_ref") if st else None
    if tput_ref and tput_ref.get("gpu") != gpu:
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
                "kl_first": kl_first,
                "flat_checked": flat_done, "tput_ref": tput_ref, "total_steps": total_steps,
                "val_kl_start": kl_start, "sim_cache_ready": bool(cache and plan.refreshed),
                "epoch": int(np.searchsorted(starts, step, side="right") - 1)}

    def evaluate(at_step) -> dict:
        t0 = time.time()
        model.eval()
        acc: dict[int, np.ndarray] = {}
        ctx = torch.compiler.set_stance("force_eager") if hasattr(torch.compiler, "set_stance") else S._null()
        stash_e = plan.apply(exact=True, update_cache=False)
        try:
            with ctx, torch.no_grad():
                for k, st_ in enumerate(vplan):
                    for mb in st_:
                        real = D.Micro(mb.L, tuple(int(vsel[i]) for i in mb.idx))
                        x, m = D.assemble(val, real, a.mb_tokens, pad_id)
                        inp, tgt, sel, n = S.to_device(x, m, dev)
                        if n == 0:
                            continue
                        rows = torch.from_numpy(np.flatnonzero(m[:, 1:].reshape(-1)) // (x.shape[1] - 1))
                        fam = torch.as_tensor([int(val.family[i]) for i in real.idx])[rows]
                        with autocast():
                            hs, ht = hidden_at(body, inp, sel), hidden_at(tbody, inp, sel)
                            ts = tgt.reshape(-1).index_select(0, sel)
                            outs = [torch.cat(z) for z in zip(*[
                                _eval_rows(hs[c:c + a.kl_chunk], emb, ht[c:c + a.kl_chunk], temb, ts[c:c + a.kl_chunk])
                                for c in range(0, hs.shape[0], a.kl_chunk)])]
                        vals = torch.stack(outs, 1).double().cpu().numpy()      # [n, 4]
                        for f in np.unique(fam.numpy()):
                            sel_f = fam.numpy() == f
                            row = np.concatenate([[sel_f.sum()], vals[sel_f].sum(0)])
                            acc[int(f)] = acc.get(int(f), np.zeros(5)) + row
                    R.beat("eval", eval_batch=k)
        finally:
            plan.restore(stash_e)
        model.train()
        names_f = val.families
        per = {names_f[f]: (v[1:] / max(1, v[0])).tolist() + [int(v[0])] for f, v in acc.items()}
        tot = sum(acc.values()) if acc else np.zeros(5)
        allm = tot[1:] / max(1, tot[0])
        row = {"step": at_step, "val_kl": {f: v[0] for f, v in per.items()},
               "val_agree": {f: v[1] for f, v in per.items()}, "val_nll_student": {f: v[2] for f, v in per.items()},
               "val_nll_teacher": {f: v[3] for f, v in per.items()}, "val_tokens": {f: v[4] for f, v in per.items()},
               "val_kl_all": float(allm[0]), "val_agree_all": float(allm[1]), "val_nll_student_all": float(allm[2]),
               "val_nll_teacher_all": float(allm[3]),
               "val_kl_macro": statistics.mean(v[0] for v in per.values()) if per else None,
               "exact": True, "seconds": round(time.time() - t0, 1), "gpu": gpu}
        with open(R.evalp, "a") as f:
            f.write(json.dumps(row) + "\n")
        R.log("EVAL", at_step, "kl", json.dumps({f: round(v, 5) for f, v in row["val_kl"].items()}), "agree",
              json.dumps({f: round(v, 4) for f, v in row["val_agree"].items()}),
              f"all kl {allm[0]:.5f} agree {allm[1]:.4f} nll student {allm[2]:.4f} teacher {allm[3]:.4f} "
              f"{row['seconds']}s")
        R.beat("train")
        return row

    if S.early_exit(R):
        return EXIT_OK
    # padding gate, every session (sft_padprobe on the master weights; the QAD pack is an SFT-format pack)
    from . import sft_padprobe as PP
    pick = PP.select(train, a.pad_probe_n, a.bucket_list, a.seed)
    probe = PP.run(model, train, pick, a.bucket_list, a.mb_tokens, pad_id, emb.shape[0], dev, bf16=False, seed=a.seed,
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

    def rise_check(row):
        if kl_start and row["val_kl_all"] > a.kl_rise_factor * kl_start:
            R.log(f"KL_RISE_STOP step {row['step']}: val KL {row['val_kl_all']:.5f} against {kl_start:.5f} at step 0")
            stop("kl_rise", f"val KL {row['val_kl_all']:.5f} over {a.kl_rise_factor} x its start {kl_start:.5f}",
                 EXIT_FLAT)

    if step == 0 and not a.no_eval_at_start and not a.debug_plant:
        kl_start = evaluate(0)["val_kl_all"]
        R.log(f"PLAIN_QUANT val KL {kl_start:.5f} (the start model under {a.target}: the plain twin)")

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
        batches = [D.assemble(train, mb, a.mb_tokens, pad_id) for mb in micros]
        n_loss = sum(int(m[:, 1:].sum()) for _, m in batches)
        n_real = sum(int(train.length[i]) for mb in micros for i in mb.idx)
        slots = sum(D.rows_for(mb.L, a.mb_tokens) * mb.L for mb in micros)
        refresh = cache and step % a.sim_refresh_every == 0
        stash = None
        try:
            stash, sim_s = sim_apply(exact=(not cache) or refresh)
            drift = plan.take_drift() if refresh else None
            ltot = torch.zeros((), device=dev)
            for x, m in batches:
                t, n = micro(x, m, recompute=cuda)
                if t is None:
                    continue
                (t / max(1, n_loss)).backward()
                ltot += t.detach()
            plan.restore(stash)
            stash = None
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip, foreach=cuda or None)
            loss = (ltot / max(1, n_loss)).item()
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
            if stash is not None:
                plan.restore(stash)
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
        hist.append(loss)
        if kl_first is None and step >= a.flat_start_steps and len(hist) >= a.flat_start_steps:
            kl_first = statistics.mean(hist[:a.flat_start_steps])
        pad_tok_s = slots / dt
        if steps_this_run > a.tput_skip:
            times.append((step, dt, pad_tok_s))
        row = {"step": step, "t": round(time.time(), 2), "epoch": ep, "loss": loss, "kl": loss, "lr": a.lr * mult,
               "grad_norm": gnv, "step_s": round(dt, 4), "sim_s": round(sim_s, 4), "sim_exact": (not cache) or refresh,
               "tok_s": round(pad_tok_s), "real_tok_s": round(n_real / dt), "reply_tokens": n_loss,
               "micro": len(micros), "tokens": tokens, "elapsed_s": round(elapsed(), 1), "cost": round(spend(), 3)}
        if drift:
            row["sim_drift"] = drift
        if cuda:
            row.update(mem_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       mem_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
        R.trainf.write(json.dumps(row) + "\n")
        R.trainf.flush()
        R.note_spent()
        R.beat("train", step=step, epoch=ep, tokens=tokens, loss=round(loss, 6), lr=a.lr * mult,
               elapsed_s=round(elapsed(), 1), cost=round(spend(), 3), tok_s=row["tok_s"])
        if step % 10 == 0 or steps_this_run <= 5:
            R.log(f"step {step}/{total_steps} ep {ep} kl {loss:.5f} lr {a.lr * mult:.2e} gn {gnv:.3f} sim {sim_s:.2f}s "
                  f"{pad_tok_s:.0f} tok/s {row['cost']:.2f}" + (f" drift {drift['share']:.4f}" if drift else ""))

        if not flat_done and step >= flat_step and len(hist) >= a.flat_window + a.flat_start_steps:
            flat_done = True
            first = kl_first
            recent = statistics.mean(hist[-a.flat_window:])
            R.log(f"FLAT_CHECK step {step}: mean KL of the last {a.flat_window} steps {recent:.5f} against the first "
                  f"{a.flat_start_steps} {first:.5f}")
            if recent >= first:
                stop("flat", f"KL {recent:.5f} not below its start {first:.5f} at step {step}", EXIT_FLAT)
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
        if R.stop_reason:
            break
        if a.eval_every and step % a.eval_every == 0 and step < total_steps:
            rise_check(evaluate(step))
            if R.stop_reason:
                break
        epoch_end = step in set(starts[1:].tolist())
        if (step % a.ckpt_every == 0 or epoch_end or step in ckpt_at) and step < total_steps:
            R.save(model, opt, step, state_extra(), milestone=epoch_end)

    R.log("STOP", R.stop_reason or f"exit {exit_code}", "step", step)
    if exit_code in (EXIT_OK, EXIT_FLAT, EXIT_SLOW):
        if R.writer is not None:   # ckpt_names() removes *.tmp: let an in-loop save finish first
            R.writer.join()
        if R.last_saved_step != step and f"step-{step:09d}" not in R.ckpt_names() and steps_this_run:
            R.save(model, opt, step, state_extra(), milestone=step >= total_steps)
        if step >= total_steps and steps_this_run and a.eval_every:
            evaluate(step)
        if R.writer is not None:
            R.writer.join()
        if step >= total_steps and a.final_hf:
            plan.detach_cache(model)
            S.write_final_hf(R, model, a.init_hf, step)
            write_export(R, a, opt_q, step)
    elif R.writer is not None:
        R.writer.join()
    if times:
        summ = {"gpu": gpu, "mb_tokens": a.mb_tokens, "batch_tokens": a.batch_tokens, "compile": a.compile,
                "compile_s": compile_s, "steps_timed": len(times), "sim_exact_s": sim_exact_s,
                "sim_cached_s": sim_cached_s, "sim_refresh_every": a.sim_refresh_every,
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
