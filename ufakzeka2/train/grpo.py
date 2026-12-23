"""GRPO with verifiable rewards for ufakzeka-2 on one GPU.

    python -m ufakzeka2.train.grpo --init-hf /path/to/start_checkpoint/final_hf \
        --init-state /path/to/start_checkpoint/model.pt --pack /vol/pack/grpo_tools_v1 \
        --run-dir /vol/runs/grpo_tools/rl_tools_v1 --steps 200
    python -m ufakzeka2.train.grpo ... --preflight     # checks only, writes preflight.json
    python -m ufakzeka2.train.grpo --selftest          # pure checks (rewards, maths, stream, stop rule), no model

One step: draw `--prompts-per-step` prompts from the pool's deterministic stream, sample `--group-size` replies per
prompt with the policy itself (transformers `generate`, KV cache, left padding, temperature / top-p / top-k flags,
seeded per step and round so a resumed run samples the same replies), score each reply with its verifier
(grpo_rewards.py; a reply that hits its token limit without an end token gets the kind's floor), and keep the groups
whose rewards are not all equal. While fewer than `--prompts-per-step` groups are kept, draw more prompts (active
sampling, at most `--max-extra-prompts` extra per step; the step trains on what it has when the cap is reached and
logs it). Then `--minibatches` optimiser steps over a seeded split of the kept rollouts.

Loss per reply token t of rollout i (the sampled ids are trained as sampled; prompt tokens are context only):
    A_i = r_i - mean of r over its group                                   (no division by the std: Dr GRPO / OlmoRL)
    ratio = exp(logp - logp_old)  [token]   or  exp(mean_t(logp - logp_old)) with GSPO-token gradients  [sequence]
    pg = -min(ratio * A_i, clip(ratio, 1 - clip_low, 1 + clip_high) * A_i)                (clip-higher, DAPO)
    kl = exp(ref - logp) - (ref - logp) - 1       (k3 estimator on the sampled tokens, ref = frozen start model)
    loss = sum over tokens of the minibatch of (pg + kl_coef * kl) / number of those tokens       [token]
           or the mean over rollouts of each rollout's token mean                                  [sequence]
logp_old is the policy before the step's first update (recomputed by the trainer under no_grad; with one
minibatch it is the detached logp, ratio 1). The reference is a copy of the start weights made before any checkpoint
is loaded, fp32 like the policy, never given to the optimiser; `--kl-coef 0` skips it and its forward entirely.
Truncated importance sampling between a separate inference engine and the trainer (OlmoRL) is not needed: the
sampler is the trainer's own model in the same process.

Held-out evaluation every `--eval-every` steps, at step 0, at the stop-rule step and at the end: greedy pass@1, mean
greedy reward, sampled pass@`--eval-k` and sampled pass@1 per domain of the held-out split, the same prompts and
seeds every time; the held-out score is the macro mean of greedy pass@1 over domains, in points. The best score after
step 0 is kept as `best/` (fp32 model.pt, state.json, manifest.json; a regular checkpoint is written at the same
step) and exported as `best_hf/` when the run ends.

Stop rule: at the first evaluation at or after
`--stop-frac` of the steps, if the held-out score has not risen by `--stop-min-gain` points over step 0, the run
writes `STOP_RULE.json`, saves a checkpoint, exports `final_hf/` (last weights) and `best_hf/` (when an evaluation
beat step 0) and exits 0 with stop.json kind `stop_rule`; a later start of the same run
directory sees the marker and exits at once.

Contract kept from `sft.py` (the same `Run` class): heartbeat.json, stop.json, run_state.json, train.jsonl,
evals.jsonl, SIGTERM or a STOP file saves a checkpoint (a step in progress is abandoned and its prompts are drawn again
on resume), checkpoint layout with manifest.json as the completeness marker, rotation, spend across sessions, caps,
exit codes 0 done or stopped, 2 NaN, 3 out of memory, 6 preflight or generation padding probe, 7 resume with other
settings. No throughput, flat-loss or drift stops.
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
import shutil
import statistics
import sys
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from ..chat import template as T
from . import grpo_data as GD
from . import grpo_rewards as GR
from . import sft as S

EXIT_OK, EXIT_NAN, EXIT_OOM, EXIT_PREFLIGHT, EXIT_CONFIG = S.EXIT_OK, S.EXIT_NAN, S.EXIT_OOM, S.EXIT_PREFLIGHT, \
    S.EXIT_CONFIG
TRAJECTORY_KEYS = ("steps", "lr", "warmup_steps", "wd", "clip", "prompts_per_step", "group_size", "minibatches",
                   "clip_low", "clip_high", "ratio_level", "loss_agg", "adv_std_norm", "kl_coef", "filter_zero",
                   "max_extra_prompts", "temperature", "top_p", "top_k", "domain_weights", "seed", "precision",
                   "init_state", "buckets", "mb_tokens", "gen_tokens", "gen_rows", "heldout_per_domain", "eval_k",
                   "stop_frac", "stop_min_gain")
DEFAULT_BUCKETS = (256, 512, 768, 1024, 1536, 2048, 3072, 4096)
CHUNK = 8192
STOP_RULE_FILE = "STOP_RULE.json"
# clip ranges by ratio level: token from DAPO (0.2 / 0.28), sequence from GSPO (3e-4 / 4e-4)
CLIP_DEFAULTS = {"token": (0.2, 0.28), "sequence": (3e-4, 4e-4)}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    B = argparse.BooleanOptionalAction
    a("--selftest", action="store_true", help="pure checks, no model, then exit")
    a("--init-hf", help="HF model dir of the starting model: config, tokenizer and weights")
    a("--init-state", default="", help="fp32 state dict (checkpoint model.pt, no lm_head) loaded over --init-hf")
    a("--pack", help="GRPO pool dir (manifest.json, train.jsonl.gz, heldout.jsonl.gz, tokenizer.json)")
    a("--run-dir")
    a("--stage", default="grpo")
    a("--pack-tokenizer", default="", help="tokenizer file the pool was encoded with (default <pack>/tokenizer.json)")
    a("--preflight", action="store_true", help="run the preflight only and exit (0 pass, 6 fail)")
    a("--preflight-sample", type=int, default=8, help="round-trip prompts per domain and split")
    # schedule and optimiser
    a("--steps", type=int, default=0, help="RL steps (rollout batches); required")
    a("--lr", type=float, default=1e-6)
    a("--warmup-steps", type=int, default=20, help="linear warm-up over this many RL steps, then constant")
    a("--wd", type=float, default=0.0)
    a("--clip", type=float, default=1.0, help="gradient norm clip")
    # rollouts
    a("--prompts-per-step", type=int, default=64, help="informative groups per step (the target batch)")
    a("--group-size", type=int, default=8)
    a("--max-extra-prompts", type=int, default=-1, help="extra prompts per step for active sampling (-1: 2 x target)")
    a("--filter-zero", action=B, default=True, help="drop groups whose rewards are all equal (active sampling)")
    a("--temperature", type=float, default=1.0)
    a("--top-p", type=float, default=1.0)
    a("--top-k", type=int, default=0, help="0 = off")
    a("--domain-weights", default="", help="'' or auto = by pool rows; else domain=w,domain=w")
    a("--gen-tokens", type=int, default=0, help="rows x (prompt + max_new) per generate call; 0 = from card memory")
    a("--gen-rows", type=int, default=1024, help="most rows per generate call")
    # loss
    a("--minibatches", type=int, default=4, help="optimiser steps per RL step")
    a("--ratio-level", choices=("token", "sequence"), default="token")
    a("--loss-agg", choices=("token", "sequence"), default="token", help="token: mean over all tokens of the batch")
    a("--clip-low", type=float, default=None, help="default 0.2 (token, DAPO) or 3e-4 (sequence, GSPO)")
    a("--clip-high", type=float, default=None, help="default 0.28 (token, DAPO) or 4e-4 (sequence, GSPO)")
    a("--adv-std-norm", action=B, default=False, help="divide advantages by the group std (off: Dr GRPO, OlmoRL)")
    a("--kl-coef", type=float, default=0.02, help="k3 KL to the frozen start model; 0 skips the reference")
    # evaluation and the stop rule
    a("--eval-every", type=int, default=25)
    a("--heldout-per-domain", type=int, default=64)
    a("--eval-k", type=int, default=8, help="samples per held-out prompt for pass@k (0: greedy only)")
    a("--no-eval-at-start", action="store_true")
    a("--stop-frac", type=float, default=0.3, help="share of the steps at which the stop rule is checked; 0 = off")
    a("--stop-min-gain", type=float, default=2.0, help="held-out points the score must have risen by")
    # model, batching, records
    a("--buckets", default=",".join(str(x) for x in DEFAULT_BUCKETS))
    a("--mb-tokens", type=int, default=16384, help="padded token slots per training micro-batch; 0 = probe")
    a("--seed", type=int, default=0)
    a("--device", default="auto")
    a("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    a("--compile", choices=("none", "layers"), default="none")
    a("--grad-ckpt", action="store_true")
    a("--ckpt-every", type=int, default=25)
    a("--ckpt-at", default="", help="extra steps to checkpoint at, comma-separated (the smoke's kill point)")
    a("--keep", type=int, default=2)
    a("--final-hf", action=B, default=True)
    a("--rate-per-hour", type=float, default=0.0)
    a("--max-cost", type=float, default=0.0)
    a("--prior-cost", type=float, default=-1.0)
    a("--max-hours", type=float, default=0.0)
    a("--session-hours", type=float, default=0.0)
    a("--max-steps", type=int, default=0)
    a("--step-s-est", type=float, default=300.0)
    a("--save-s-est", type=float, default=120.0)
    a("--cap-margin-s", type=float, default=60.0)
    a("--tput-window", type=int, default=10, help="steps per speed window (reported, never a stop)")
    a("--tput-skip", type=int, default=2, help="steps of each session left out of the speed summary")
    a("--expect-tok-s", type=float, default=0.0, help="accepted for the launcher; reported only")
    a("--heartbeat-s", type=float, default=60.0)
    a("--pad-probe-new", type=int, default=24, help="greedy tokens of the generation padding probe")
    a("--debug-step-sleep", type=float, default=0.0, help=argparse.SUPPRESS)
    a("--debug-reward-hash", action="store_true", help=argparse.SUPPRESS)   # toy run: rewards from a hash of the ids
    args = ap.parse_args(argv)
    if args.selftest:
        return args
    for k in ("init_hf", "pack", "run_dir"):
        if not getattr(args, k):
            ap.error(f"--{k.replace('_', '-')} is required")
    if args.steps <= 0 and not args.preflight:
        ap.error("--steps is required")
    args.bucket_list = tuple(int(x) for x in args.buckets.split(","))
    if list(args.bucket_list) != sorted(set(args.bucket_list)):
        ap.error("--buckets must rise")
    if args.mb_tokens and args.mb_tokens < args.bucket_list[-1]:
        ap.error("--mb-tokens must hold one row of the largest bucket")
    if args.group_size < 2:
        ap.error("--group-size must be at least 2")
    lo, hi = CLIP_DEFAULTS[args.ratio_level]
    args.clip_low = lo if args.clip_low is None else args.clip_low
    args.clip_high = hi if args.clip_high is None else args.clip_high
    if args.max_extra_prompts < 0:
        args.max_extra_prompts = 2 * args.prompts_per_step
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


# ---------------------------------------------------------------- pure parts (grpo_selftest checks them)

def group_advantages(rewards: np.ndarray, std_norm: bool = False, eps: float = 1e-6) -> np.ndarray:
    """(groups, G) rewards -> advantages: reward minus its group's mean (divided by the group's population std when
    `std_norm`)."""
    r = np.asarray(rewards, dtype=np.float64)
    adv = r - r.mean(axis=1, keepdims=True)
    if std_norm:
        adv = adv / (r.std(axis=1, keepdims=True) + eps)
    return adv


def informative(rewards: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Per group: True when its rewards are not all equal (a group of equal rewards has zero advantage everywhere)."""
    r = np.asarray(rewards, dtype=np.float64)
    return (r.max(axis=1) - r.min(axis=1)) > eps


def next_draw(need: int, prompts_per_step: int, first: bool, extra_drawn: int, max_extra: int,
              keep_rate: float | None, min_rate: float = 0.25) -> int:
    """Prompts to draw in the next sampling round of a step: the full target in the first round; afterwards the
    groups still needed divided by the keep rate seen so far in this step (at least `min_rate`), within the extra
    budget. 0 ends the step's sampling."""
    if first:
        return prompts_per_step
    left = max_extra - extra_drawn
    if need <= 0 or left <= 0:
        return 0
    rate = max(min_rate, keep_rate if keep_rate is not None else 0.0)
    return int(min(left, max(need, math.ceil(need / rate))))


def stop_rule_step(total_steps: int, frac: float) -> int:
    """The step at or after which the stop rule is checked (0: rule off)."""
    return max(1, math.ceil(frac * total_steps)) if frac > 0 else 0


def stop_rule_check(step: int, stop_at: int, checked: bool, score: float | None, score0: float | None,
                    min_gain: float) -> tuple[bool, bool, str]:
    """(check now, fire, note) at an evaluation of `step`."""
    if not stop_at or checked or step < stop_at:
        return False, False, ""
    if score0 is None or score is None:
        return True, False, "no step-0 held-out score: the rule cannot be applied"
    gain = score - score0
    if gain < min_gain:
        return True, True, f"held-out score {score:.2f} rose {gain:+.2f} points over step 0 ({score0:.2f}), " \
                           f"under {min_gain}"
    return True, False, f"held-out score {score:.2f} rose {gain:+.2f} points over step 0 ({score0:.2f})"


def lr_mult(step: int, warmup: int) -> float:
    """Multiplier at RL step `step` (0-based): linear warm-up over `warmup` steps, then constant."""
    return 1.0 if warmup <= 0 else min(1.0, (step + 1) / warmup)


def token_terms(logp, old, ref, adv, rows, n_rows: int, level: str, clip_low: float, clip_high: float,
                kl_coef: float) -> dict:
    """Per-token terms (1-D tensors over the reply tokens of a micro-batch). `rows` gives each token's rollout (0 ..
    n_rows - 1), `adv` each token's advantage. With level "sequence" every token of a rollout shares the ratio
    exp(mean of its log ratio), with gradient through its own log-probability (GSPO-token)."""
    lr_tok = logp - old
    if level == "token":
        ratio = torch.exp(lr_tok)
    else:
        one = torch.ones_like(lr_tok)
        cnt = torch.zeros(n_rows, dtype=lr_tok.dtype, device=lr_tok.device).index_add(0, rows, one)
        seq = torch.zeros(n_rows, dtype=lr_tok.dtype, device=lr_tok.device).index_add(0, rows, lr_tok.detach())
        seq = seq / cnt.clamp(min=1)
        ratio = torch.exp(seq[rows] + logp - logp.detach())
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv
    pg = -torch.minimum(unclipped, clipped)
    is_clipped = ((adv > 0) & (ratio > 1.0 + clip_high)) | ((adv < 0) & (ratio < 1.0 - clip_low))
    if kl_coef > 0 and ref is not None:
        d = ref - logp
        kl = torch.exp(d) - d - 1.0
    else:
        kl = torch.zeros_like(logp)
    return {"loss": pg + kl_coef * kl, "pg": pg, "kl": kl, "ratio": ratio.detach(), "clipped": is_clipped}


def token_weights(rows_tok: np.ndarray, n_tok_row: np.ndarray, agg: str, n_tokens_mb: int, n_rows_mb: int) -> np.ndarray:
    """Weight of each token in the minibatch loss: 1 / (tokens of the minibatch) for token-level aggregation, 1 /
    (tokens of its rollout x rollouts of the minibatch) for the sequence mean."""
    if agg == "token":
        return np.full(len(rows_tok), 1.0 / max(1, n_tokens_mb))
    return 1.0 / (n_tok_row[rows_tok] * max(1, n_rows_mb))


def heldout_summary(per_domain: dict) -> float:
    """The held-out score: macro mean over domains of greedy pass@1, in points."""
    vals = [d["greedy_pass"] for d in per_domain.values()]
    return 100.0 * statistics.mean(vals) if vals else float("nan")


def pass_at_k(passes: list[bool]) -> float:
    return float(any(passes))


# ---------------------------------------------------------------- model passes

def token_logps(body, w, inp, tgt, sel, recompute: bool):
    """Log-probability (fp32) of every selected target token; the head runs only at those positions, in recomputed
    chunks when training."""
    h = body(input_ids=inp).last_hidden_state
    hs = h.reshape(-1, h.shape[-1]).index_select(0, sel)
    ts = tgt.reshape(-1).index_select(0, sel)
    parts = []
    for c0 in range(0, hs.shape[0], CHUNK):
        if recompute:
            parts.append(checkpoint(S._ce_rows, hs[c0:c0 + CHUNK], w, ts[c0:c0 + CHUNK], use_reentrant=False))
        else:
            parts.append(S._ce_rows(hs[c0:c0 + CHUNK], w, ts[c0:c0 + CHUNK]))
    return -(torch.cat(parts) if parts else hs.new_zeros(0, dtype=torch.float32))


def to_device(x: np.ndarray, m: np.ndarray, dev):
    L = x.shape[1] - 1
    sel = np.flatnonzero(m[:, 1:].reshape(-1))
    xt = torch.from_numpy(x)
    nb = dev.type == "cuda"
    return (xt[:, :L].contiguous().to(dev, non_blocking=nb), xt[:, 1:].contiguous().to(dev, non_blocking=nb),
            torch.from_numpy(sel).to(dev, non_blocking=nb), sel // L)


def gen_config(max_new: int, greedy: bool, temperature: float, top_p: float, top_k: int, eos: list[int], pad: int,
               scores: bool = False):
    """The transformers GenerationConfig of one generate call. Sampling sets temperature, top-p and top-k explicitly:
    a field left unset is filled from transformers' global defaults (top_k 50), and top_k 0 is the value that adds no
    top-k filter. Greedy decoding sets none of them (they are ignored without sampling)."""
    from transformers import GenerationConfig
    kw = {} if greedy else {"temperature": temperature, "top_p": top_p, "top_k": top_k}
    return GenerationConfig(max_new_tokens=max_new, do_sample=not greedy, num_beams=1, eos_token_id=eos,
                            pad_token_id=pad, use_cache=True, output_scores=scores, return_dict_in_generate=True, **kw)


class StepAborted(Exception):
    pass


class Sampler:
    """Batched sampling from the policy with transformers `generate` (KV cache), prompts left-padded, rows sorted by
    prompt length, chunks sized by a token budget, a fixed seed per chunk."""

    def __init__(self, model, pad_id: int, eos_ids: list[int], dev, autocast, budget: int, max_rows: int, beat,
                 should_abort=lambda: False, log=print):
        self.model, self.pad, self.eos, self.dev, self.autocast = model, pad_id, list(eos_ids), dev, autocast
        self.budget, self.max_rows, self.beat, self.abort, self.log = budget, max_rows, beat, should_abort, log
        self.gen_tokens, self.gen_s, self.ooms = 0, 0.0, 0

    def generate(self, prompts: list[np.ndarray], max_new: list[int], seed: int, greedy: bool = False,
                 temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, fp32: bool = False,
                 scores: bool = False) -> list[dict]:
        from transformers import GenerationConfig, LogitsProcessor, LogitsProcessorList
        beat = self.beat

        class _Beat(LogitsProcessor):
            def __call__(self, input_ids, s):
                beat()
                return s

        n = len(prompts)
        out: list[dict | None] = [None] * n
        order = sorted(range(n), key=lambda i: (-len(prompts[i]), i))
        M = max(max_new) if max_new else 0
        model = self.model
        was_training = model.training
        model.eval()
        # transformers fills every field the call leaves unset from the model's own generation_config.json
        # (repetition penalty, top-k and the like); a clean config for the call keeps the sampling exactly as set here
        saved_gc = getattr(model, "generation_config", None)
        model.generation_config = GenerationConfig()
        stance = torch.compiler.set_stance("force_eager") if hasattr(torch.compiler, "set_stance") else S._null()
        j, chunk, t0 = 0, 0, time.time()
        try:
            with stance, torch.no_grad():
                while j < n:
                    if self.abort():
                        raise StepAborted()
                    L = len(prompts[order[j]])
                    k = max(1, min(self.max_rows, self.budget // (L + M)))
                    b = order[j:j + k]
                    mx = max(max_new[i] for i in b)
                    x = torch.full((len(b), L), self.pad, dtype=torch.long)
                    am = torch.zeros((len(b), L), dtype=torch.long)
                    for r, i in enumerate(b):
                        p = torch.from_numpy(np.asarray(prompts[i], dtype=np.int64))
                        x[r, L - len(p):] = p
                        am[r, L - len(p):] = 1
                    gc = gen_config(mx, greedy, temperature, top_p, top_k, self.eos, self.pad, scores)
                    torch.manual_seed(GD.h64(seed, chunk) % (2 ** 62))
                    ctx = torch.autocast(self.dev.type, enabled=False) if fp32 else self.autocast()
                    try:
                        with ctx:
                            g = model.generate(input_ids=x.to(self.dev), attention_mask=am.to(self.dev),
                                               generation_config=gc, logits_processor=LogitsProcessorList([_Beat()]))
                    except torch.cuda.OutOfMemoryError:
                        self.ooms += 1
                        self.budget = max(L + M, self.budget // 2)
                        self.max_rows = max(1, len(b) // 2)
                        self.log(f"GEN_OOM chunk of {len(b)} rows x {L + M}: budget halved to {self.budget} "
                                 "(this step's samples now differ from an uninterrupted run)")
                        torch.cuda.empty_cache()
                        continue
                    new = g.sequences[:, L:].tolist()
                    sc = [s.float().cpu() for s in g.scores] if scores else None
                    for r, i in enumerate(b):
                        t = new[r][:max_new[i]]
                        cut = next((p for p, z in enumerate(t) if z in self.eos), None)
                        t = t[:cut + 1] if cut is not None else t
                        out[i] = {"ids": np.asarray(t, dtype=np.int64), "finished": cut is not None}
                        if sc is not None:
                            out[i]["scores"] = [s[r] for s in sc[:len(t)]]
                        self.gen_tokens += len(t)
                    j += len(b)
                    chunk += 1
                    del g
        finally:
            model.generation_config = saved_gc
            if was_training:
                model.train()
            if self.dev.type == "cuda":
                torch.cuda.empty_cache()
            self.gen_s += time.time() - t0
        return out  # type: ignore[return-value]


def gen_pad_probe(sampler: Sampler, prompts: list[np.ndarray], n_new: int, tie_tol: float = 1e-3) -> dict:
    """Left padding does not change greedy decoding: each prompt alone (no padding) against all of them in one
    left-padded batch, fp32 with TF32 off. A differing token passes only as a tie (its two logits within `tie_tol`
    in the unpadded run)."""
    tf = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        alone = [sampler.generate([p], [n_new], seed=0, greedy=True, fp32=True, scores=True)[0] for p in prompts]
        both = sampler.generate(prompts, [n_new] * len(prompts), seed=0, greedy=True, fp32=True, scores=False)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf
    detail, ok, ties = [], True, 0
    for p, a1, b1 in zip(prompts, alone, both):
        x, y = a1["ids"].tolist(), b1["ids"].tolist()
        k = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
        row = {"prompt_tokens": len(p), "alone": len(x), "batched": len(y), "first_difference": k}
        if k is None and len(x) != len(y):
            row["length_differs"] = True
            ok = False
        elif k is not None:
            s = a1["scores"][k]
            gap = abs(float(s[x[k]]) - float(s[y[k]]))
            row["logit_gap"] = gap
            if gap <= tie_tol:
                ties += 1
            else:
                ok = False
        detail.append(row)
    return {"pass": ok, "prompts": len(prompts), "new_tokens": n_new, "ties": ties, "examples_detail": detail,
            "kind": "generation_left_padding"}


# ---------------------------------------------------------------- main

def main(argv=None):
    a = parse(argv)
    if a.selftest:
        from .grpo_selftest import main as selftest
        return selftest()
    R = S.Run(a)
    if S.early_exit(R):
        return EXIT_OK
    marker = os.path.join(a.run_dir, STOP_RULE_FILE)
    if os.path.exists(marker) and not a.preflight:
        m = json.load(open(marker))
        R.log("STOP_RULE marker present: the run ended by the stop rule at step", m.get("step"), "; nothing to do")
        R.stop_record("stop_rule", "the stop rule ended this run earlier (STOP_RULE.json)", m.get("step", 0), EXIT_OK,
                      marker=m)
        R.beat("stopped", force=True, step=m.get("step"))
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
    train, held = GD.Pool(a.pack, "train"), GD.Pool(a.pack, "heldout")
    model = S.load_model(a, dev, R)
    if S.early_exit(R):
        return EXIT_OK
    body, emb = model.model, model.model.embed_tokens.weight
    tok_json = os.path.join(a.init_hf, "tokenizer.json")
    pf = GD.preflight(a.pack, tok_json, {"train": train, "heldout": held}, emb=emb,
                      sample_per_domain=a.preflight_sample, max_seq=a.bucket_list[-1] + 1, log=R.log,
                      vocab_size=emb.shape[0], pool_tokenizer_json=a.pack_tokenizer or os.path.join(a.pack, "tokenizer.json"))
    for f in S.init_state_check(a, R):
        pf["failures"].append(f"init_state: {f}")
    try:
        weights = GD.parse_weights(a.domain_weights, train.domains, {d: len(v) for d, v in train.by_domain().items()})
    except ValueError as e:
        pf["failures"].append(f"domain weights: {e}")
        weights = {}
    pf["pass"] = not pf["failures"]
    pf.update(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), session=R.session, gpu=gpu, weights=weights)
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
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_json)
    pad_id = S.pad_id_of(tok_json)
    eos_ids = sorted({tok.token_to_id(T.IM_END), tok.token_to_id("<|endoftext|>")})

    # ---- the reference: the start weights, frozen, before any checkpoint is loaded into the policy
    ref = None
    if a.kl_coef > 0:
        ref = copy.deepcopy(model)
        ref.requires_grad_(False)
        ref.eval()
    rbody, remb = (ref.model, ref.model.embed_tokens.weight) if ref is not None else (None, None)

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
        for k in ("mb_tokens", "gen_tokens"):
            if getattr(a, k) == 0:
                setattr(a, k, int(st["args"][k]))
        if st.get("config_hash") != config_hash(a):
            R.log(f"CONFIG_MISMATCH resume of {names[-1]} with other trajectory settings: refused")
            R.stop_record("config", "resume with other trajectory settings", st["step"], EXIT_CONFIG)
            return EXIT_CONFIG
        if st.get("pool_manifest_sha256") != pf["pool_manifest_sha256"]:
            R.log("CONFIG_MISMATCH the pool differs from the checkpoint's: refused")
            R.stop_record("config", "pool differs from the checkpoint's", st["step"], EXIT_CONFIG)
            return EXIT_CONFIG
        R.log("RESUMED", names[-1], "step", st["step"], "elapsed_s", round(st["elapsed_s"]))
    elif cuda:
        for g in opt.param_groups:
            for p in g["params"]:
                opt.state[p] = {"step": torch.zeros((), dtype=torch.float32, device=dev),
                                "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}

    def micro_terms(x, m, rows_global, old_rows, ref_rows, adv_rows, w_tok, grad: bool):
        """Forward of one micro-batch: the policy's token log-probs and the loss terms (summed with `w_tok`)."""
        inp, tgt, sel, rloc = to_device(x, m, dev)
        rows_t = torch.from_numpy(rloc).to(dev)
        with autocast():
            if grad:
                logp = token_logps(body, emb, inp, tgt, sel, recompute=cuda)
            else:
                with torch.no_grad():
                    logp = token_logps(body, emb, inp, tgt, sel, recompute=False)
        old = torch.cat([old_rows[r] for r in rows_global]) if old_rows is not None else logp.detach()
        refl = torch.cat([ref_rows[r] for r in rows_global]) if ref_rows is not None else None
        adv = torch.as_tensor(adv_rows, dtype=torch.float32, device=dev)[rows_t]
        t = token_terms(logp, old, refl, adv, rows_t, len(rows_global), a.ratio_level, a.clip_low, a.clip_high,
                        a.kl_coef if refl is not None else 0.0)
        wt = torch.as_tensor(w_tok, dtype=torch.float32, device=dev)
        t["weighted"] = (t["loss"] * wt).sum()
        t["logp"] = logp.detach()
        t["w"] = wt
        return t

    def no_grad_logps(the_body, the_w, x, m):
        inp, tgt, sel, rloc = to_device(x, m, dev)
        with torch.no_grad(), autocast():
            return token_logps(the_body, the_w, inp, tgt, sel, recompute=False), rloc

    def synthetic(L, mb):
        R_ = GD.rows_for(L, mb)
        x = np.full((R_, L + 1), pad_id, dtype=np.int64)
        m = np.zeros((R_, L + 1), dtype=np.uint8)
        m[:, 1:] = 1
        return x, m, R_

    def synth_step(L, mb):
        x, m, R_ = synthetic(L, mb)
        n_tok = R_ * L
        t = micro_terms(x, m, list(range(R_)), None, None, np.ones(R_), np.full(n_tok, 1.0 / n_tok), grad=True)
        if ref is not None:
            no_grad_logps(rbody, remb, x, m)
        t["weighted"].backward()

    # ---- micro-batch size: given, kept from the run's first session, or probed (eager)
    if a.mb_tokens == 0:
        total_mem = torch.cuda.get_device_properties(0).total_memory if cuda else 1 << 62
        for cand in (65536, 32768, 16384, 8192, 4096):
            if cand < a.bucket_list[-1]:
                continue
            ok = True
            for L in (a.bucket_list[-1], a.bucket_list[0]):
                try:
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    synth_step(L, cand)
                    peak = torch.cuda.max_memory_reserved() if cuda else 0
                    R.log(f"probe mb_tokens {cand} bucket {L}: peak reserved {peak / 2**30:.1f} GB of "
                          f"{total_mem / 2**30:.1f}")
                    ok &= peak <= 0.85 * total_mem
                except torch.cuda.OutOfMemoryError:
                    R.log(f"probe mb_tokens {cand} bucket {L}: OOM")
                    ok = False
                finally:
                    opt.zero_grad(set_to_none=True)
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
    if a.gen_tokens == 0:
        # the evaluation harness's measured budget for this model, 240,000 row tokens per generate call with about
        # 36 GB free beside bf16 weights on a 40 GB card, scaled by 90% of the memory free here beside the policy, its
        # optimiser state and the reference; fixed for the run so a resumed session cuts the same chunks
        free_gb = torch.cuda.mem_get_info()[0] / 2**30 if cuda else 36.0
        a.gen_tokens = max(8192, int(240_000 * 0.9 * free_gb / 36))
        R.log(f"generation budget -> gen_tokens {a.gen_tokens} ({free_gb:.1f} GB free)")

    # ---- stream, held-out set, sampler
    stream = GD.Stream(train, weights, a.seed)
    hsel = GD.heldout_selection(held, a.heldout_per_domain, a.seed)
    R.log(f"data: {len(train)} train prompts {json.dumps({d: len(v) for d, v in train.by_domain().items()})}, "
          f"weights {json.dumps({d: round(w, 4) for d, w in weights.items()})}, held-out {len(hsel)} of {len(held)}; "
          f"{a.steps} steps of {a.prompts_per_step} groups x {a.group_size}, {a.minibatches} minibatches, clip "
          f"{a.clip_low}/{a.clip_high} ({a.ratio_level}), kl {a.kl_coef}")

    def should_abort():
        return bool(R.stop_reason) or os.path.exists(os.path.join(a.run_dir, "STOP"))

    sampler = Sampler(model, pad_id, eos_ids, dev, autocast, a.gen_tokens, a.gen_rows, beat=lambda: R.beat(),
                      should_abort=should_abort, log=R.log)

    # ---- compile (policy and reference), then warm every bucket shape once
    compile_s = 0.0
    if a.compile == "layers":
        S.compile_layers(body, 8 * len(a.bucket_list))
        if rbody is not None:
            S.compile_layers(rbody, 8 * len(a.bucket_list))
        t0 = time.time()
        for L in reversed(a.bucket_list):
            if S.early_exit(R):
                return EXIT_OK
            try:
                synth_step(L, a.mb_tokens)
            except torch.cuda.OutOfMemoryError as e:
                R.log(f"OOM_STOP warm-up of bucket {L}: {str(e)[:200]}")
                R.stop_record("oom", f"bucket {L} does not fit at mb_tokens {a.mb_tokens}", st["step"] if st else 0,
                              EXIT_OOM)
                return EXIT_OOM
            opt.zero_grad(set_to_none=True)
            R.beat("compile", warm_bucket=L)
        compile_s = time.time() - t0
        R.log(f"COMPILE_WARM {compile_s:.0f}s for {len(a.bucket_list)} shapes")

    # ---- generation padding probe, every session
    if S.early_exit(R):
        return EXIT_OK
    pick = sorted(hsel, key=lambda i: len(held.prompt_ids[i]))
    pick = [pick[int(q * (len(pick) - 1) / 3)] for q in range(4)] if len(pick) >= 4 else pick
    probe = gen_pad_probe(sampler, [held.prompt_ids[i] for i in pick], a.pad_probe_new)
    R.jdump("pad_probe.json", probe)
    R.log("PAD_PROBE", "PASS" if probe["pass"] else "FAIL", json.dumps(probe))
    if not probe["pass"]:
        R.stop_record("preflight", "left padding changes greedy generation", st["step"] if st else 0, EXIT_PREFLIGHT,
                      pad_probe=probe)
        R.beat("failed", force=True)
        return EXIT_PREFLIGHT

    # ---- run state
    step = st["step"] if st else 0
    stream.seek(st["cursor"] if st else 0)
    tokens = st.get("tokens", 0) if st else 0
    score0 = st.get("score0") if st else None
    stop_checked = bool(st.get("stop_checked")) if st else False
    best = st.get("best") if st else None             # {"step", "score"}
    prev_elapsed = max(st["elapsed_s"] if st else 0.0, sum(v for k, v in R.spent.items() if k != R.session))
    resumed_from = step if st else None
    stop_at = stop_rule_step(a.steps, a.stop_frac)
    best_dir = os.path.join(a.run_dir, "best")
    if os.path.exists(os.path.join(best_dir, "state.json")):
        on_disk = json.load(open(os.path.join(best_dir, "state.json")))
        if on_disk.get("step", 0) > step:
            R.log(f"BEST on disk is from step {on_disk.get('step')}, after the resumed step {step}: kept until a "
                  "later evaluation replaces it")

    def elapsed():
        return prev_elapsed + time.time() - T0

    def spend():
        if a.prior_cost >= 0:
            return a.prior_cost + (time.time() - T0) / 3600 * a.rate_per_hour
        return elapsed() / 3600 * a.rate_per_hour

    def state_extra():
        return {"tokens": tokens, "elapsed_s": elapsed(), "config_hash": config_hash(a),
                "pool_manifest_sha256": pf["pool_manifest_sha256"], "cursor": stream.cursor,
                "args": {k: v for k, v in vars(a).items() if k != "bucket_list"}, "score0": score0,
                "stop_checked": stop_checked, "best": best, "total_steps": a.steps}

    def write_best(at_step, row):
        t0 = time.time()
        tmp = best_dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        sd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if k != "lm_head.weight"}
        torch.save(sd, os.path.join(tmp, "model.pt"))
        with open(os.path.join(tmp, "state.json"), "w") as f:
            json.dump({"step": at_step, "score": row["score"], "per_domain": row["per_domain"],
                       "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f, indent=1)
        man = {"files": {f: {"size": os.path.getsize(os.path.join(tmp, f)), "sha256": S.P.sha_file(os.path.join(tmp, f))}
                         for f in sorted(os.listdir(tmp))}, "step": at_step}
        with open(os.path.join(tmp, "manifest.json"), "w") as f:
            json.dump(man, f, indent=1)
        shutil.rmtree(best_dir, ignore_errors=True)
        os.replace(tmp, best_dir)
        R.log(f"BEST step {at_step} score {row['score']:.2f} written in {time.time() - t0:.1f}s")

    def evaluate(at_step) -> dict:
        t0 = time.time()
        R.beat("eval", force=True)
        prom = [held.prompt_ids[i] for i in hsel]
        mxn = [int(held.max_new[i]) for i in hsel]
        greedy = sampler.generate(prom, mxn, seed=GD.h64(a.seed, "eval-greedy"), greedy=True)
        sampled = []
        if a.eval_k > 0:
            sampled = sampler.generate([p for p in prom for _ in range(a.eval_k)], [m for m in mxn for _ in
                                                                                   range(a.eval_k)],
                                       seed=GD.h64(a.seed, "eval-sampled"), temperature=a.temperature, top_p=a.top_p,
                                       top_k=a.top_k)
        per: dict[str, dict] = {}
        kinds: dict[str, dict] = {}
        for q, i in enumerate(hsel):
            d = held.domain[i]
            v = held.verifier[i]
            g = GR.score(v, tok.decode(greedy[q]["ids"].tolist(), skip_special_tokens=False), greedy[q]["finished"])
            acc = per.setdefault(d, {"n": 0, "greedy_pass": 0.0, "greedy_reward": 0.0, "pass_at_k": 0.0,
                                     "sampled_pass": 0.0, "sampled_reward": 0.0, "greedy_truncated": 0.0})
            acc["n"] += 1
            acc["greedy_pass"] += g.passed
            acc["greedy_reward"] += g.reward
            acc["greedy_truncated"] += not greedy[q]["finished"]
            kk = kinds.setdefault(d, {})
            kk[g.kind] = kk.get(g.kind, 0) + 1
            if a.eval_k > 0:
                ss = [GR.score(v, tok.decode(s["ids"].tolist(), skip_special_tokens=False), s["finished"])
                      for s in sampled[q * a.eval_k:(q + 1) * a.eval_k]]
                acc["pass_at_k"] += pass_at_k([x.passed for x in ss])
                acc["sampled_pass"] += statistics.mean(x.passed for x in ss)
                acc["sampled_reward"] += statistics.mean(x.reward for x in ss)
        for d, acc in per.items():
            for k in list(acc):
                if k != "n":
                    acc[k] = acc[k] / acc["n"]
        row = {"step": at_step, "score": heldout_summary(per), "per_domain": per, "greedy_kinds": kinds,
               "eval_k": a.eval_k, "prompts": len(hsel), "seconds": round(time.time() - t0, 1), "gpu": gpu}
        with open(R.evalp, "a") as f:
            f.write(json.dumps(row) + "\n")
        R.log("EVAL", at_step, f"score {row['score']:.2f}", json.dumps(
            {d: {"pass1": round(v["greedy_pass"], 3), f"pass@{a.eval_k}": round(v["pass_at_k"], 3),
                 "sampled": round(v["sampled_pass"], 3)} for d, v in per.items()}), f"{row['seconds']}s")
        R.beat("train", heldout_score=round(row["score"], 3), heldout_step=at_step)
        return row

    exit_code = EXIT_OK

    def stop(kind, reason, code=EXIT_OK):
        nonlocal exit_code
        if not R.stop_reason:
            R.stop_reason, R.stop_kind = reason, kind
        if code and not exit_code:
            exit_code = code

    def after_eval(row, at_step):
        """Best checkpoint and the stop rule, for an evaluation after step 0."""
        nonlocal best, stop_checked
        base = best["score"] if best else score0
        new_best = at_step > 0 and (base is None or row["score"] > base)
        if new_best:
            best = {"step": at_step, "score": row["score"]}
        now, fire, note = stop_rule_check(at_step, stop_at, stop_checked, row["score"], score0, a.stop_min_gain)
        if now:
            stop_checked = True
            R.log(f"STOP_RULE_CHECK step {at_step} (rule step {stop_at}): {note}")
            if fire:
                m = {"step": at_step, "score": row["score"], "score0": score0, "min_gain": a.stop_min_gain,
                     "stop_frac": a.stop_frac, "best": best, "note": note,
                     "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                R.jdump(STOP_RULE_FILE, m)
                stop("stop_rule", f"stop rule: {note}")
        if new_best:   # a regular checkpoint at the same step (state after the rule check), then best/
            if R.last_saved_step != at_step:
                R.save(model, opt, at_step, state_extra(), milestone=bool(fire))
            write_best(at_step, row)

    if step == 0 and not a.no_eval_at_start and a.eval_every:
        try:
            score0 = evaluate(0)["score"]
        except StepAborted:
            R.log("EVAL_ABORTED at step 0 by a stop request")
    if S.early_exit(R):
        return EXIT_OK

    ckpt_at = {int(x) for x in a.ckpt_at.split(",") if x.strip()}
    times: list[tuple[int, float, float, float]] = []    # (step, step s, training padded tok/s, generated tok/s)
    phase_s: list[tuple[float, float, int]] = []          # (rollout s, update s, rollout tokens) of the timed steps
    steps_this_run = 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    R.beat("train", force=True, step=step, total_steps=a.steps, resumed_from=resumed_from, gpu=gpu)

    while True:
        if step >= a.steps:
            stop("done", "schedule done")
        if os.path.exists(os.path.join(a.run_dir, "STOP")):
            stop("stop_file", "STOP file")
        if a.max_steps and steps_this_run >= a.max_steps:
            stop("max_steps", "max-steps")
        est = (statistics.median([t for _, t, _, _ in times[-10:]]) if times else a.step_s_est) + R.last_save_s + \
            a.cap_margin_s
        if a.max_cost > 0 and spend() + est / 3600 * a.rate_per_hour > a.max_cost:
            stop("cap", f"cost cap {a.max_cost:.2f} (spent {spend():.2f})")
        if a.max_hours > 0 and (elapsed() + est) / 3600 > a.max_hours:
            stop("cap", f"wall-time cap {a.max_hours} h")
        if a.session_hours > 0 and (time.time() - T0 + est) / 3600 > a.session_hours:
            stop("session_limit", f"session limit {a.session_hours} h (resume to continue)")
        if R.stop_reason:
            break
        t_step = time.time()
        cursor_before = stream.cursor
        gen_tok0, gen_s0 = sampler.gen_tokens, sampler.gen_s

        # ---- rollouts with zero-gradient filtering and active sampling
        kept: list[dict] = []
        drawn, extra, rounds, n_groups, n_filtered, n_surplus = 0, 0, 0, 0, 0, 0
        dom_reward: dict[str, list[float]] = {}
        all_rewards: list[float] = []
        n_trunc = n_samples = 0
        drawn_ids: list[str] = []
        try:
            while True:
                need = a.prompts_per_step - len(kept)
                rate = (len(kept) / max(1, n_groups)) if rounds else None
                n_draw = next_draw(need, a.prompts_per_step, rounds == 0, extra, a.max_extra_prompts, rate)
                if n_draw <= 0:
                    break
                idx = stream.take(n_draw)
                drawn += n_draw
                if rounds:
                    extra += n_draw
                drawn_ids += [train.ids[i] for i in idx]
                outs = sampler.generate([train.prompt_ids[i] for i in idx for _ in range(a.group_size)],
                                        [int(train.max_new[i]) for i in idx for _ in range(a.group_size)],
                                        seed=GD.h64(a.seed, "roll", step, rounds), temperature=a.temperature,
                                        top_p=a.top_p, top_k=a.top_k)
                rounds += 1
                for q, i in enumerate(idx):
                    sm = outs[q * a.group_size:(q + 1) * a.group_size]
                    sc = [GR.score(train.verifier[i], tok.decode(s["ids"].tolist(), skip_special_tokens=False),
                                   s["finished"]) for s in sm]
                    rw = np.asarray([x.reward for x in sc], dtype=np.float64)
                    if a.debug_reward_hash:
                        rw = np.asarray([GD.h64(s["ids"].tobytes().hex()) % 3 / 2 for s in sm], dtype=np.float64)
                    n_groups += 1
                    n_samples += len(sm)
                    n_trunc += sum(not s["finished"] for s in sm)
                    all_rewards += rw.tolist()
                    dom_reward.setdefault(train.domain[i], []).extend(rw.tolist())
                    if a.filter_zero and not bool(informative(rw[None])[0]):
                        n_filtered += 1
                        continue
                    if len(kept) >= a.prompts_per_step:
                        n_surplus += 1
                        continue
                    kept.append({"row": i, "samples": sm, "rewards": rw})
                if not a.filter_zero:
                    break
        except StepAborted:
            stream.seek(cursor_before)
            R.log(f"STEP_ABORTED step {step + 1} during sampling ({R.stop_reason or 'STOP file'}): its prompts are "
                  "drawn again on resume")
            if not R.stop_reason:
                stop("stop_file", "STOP file")
            break
        gen_s = sampler.gen_s - gen_s0
        gen_tok = sampler.gen_tokens - gen_tok0

        # ---- rollouts as training rows
        seqs, starts, adv_rows, n_tok_row, rdig = [], [], [], [], hashlib.sha256()
        if kept:
            adv = group_advantages(np.stack([g["rewards"] for g in kept]), a.adv_std_norm)
            for gi, g in enumerate(kept):
                p = train.prompt_ids[g["row"]]
                for k, s in enumerate(g["samples"]):
                    seqs.append(np.concatenate([p, s["ids"]]))
                    starts.append(len(p))
                    adv_rows.append(float(adv[gi, k]))
                    n_tok_row.append(len(s["ids"]))
                    rdig.update(s["ids"].astype(np.int64).tobytes())
        n_rows = len(seqs)
        n_tok_row_a = np.asarray(n_tok_row, dtype=np.float64)
        lengths = [len(x) for x in seqs]
        t_train = time.time()
        slots = 0
        acc = {"pg": 0.0, "kl": 0.0, "clip": 0.0, "ratio": 0.0, "nlogp": 0.0, "n": 0}
        mb_losses, gnorms = [], []
        nan = False
        try:
            # logp_old (when the step takes more than one update) and the reference, under no_grad
            old_rows = ref_rows = None
            if n_rows and (a.minibatches > 1 or ref is not None):
                old_rows = {} if a.minibatches > 1 else None
                ref_rows = {} if ref is not None else None
                for mb in GD.micro_plan(lengths, a.bucket_list, a.mb_tokens):
                    x, m = GD.assemble(seqs, starts, mb, a.mb_tokens, pad_id)
                    slots += x.shape[0] * mb.L * ((old_rows is not None) + (ref_rows is not None))
                    cnt = [n_tok_row[r] for r in mb.rows]
                    if old_rows is not None:
                        lp, _ = no_grad_logps(body, emb, x, m)
                        for r, part in zip(mb.rows, torch.split(lp, cnt)):
                            old_rows[r] = part
                    if ref_rows is not None:
                        lp, _ = no_grad_logps(rbody, remb, x, m)
                        for r, part in zip(mb.rows, torch.split(lp, cnt)):
                            ref_rows[r] = part
            mult = lr_mult(step, a.warmup_steps)
            for g_ in opt.param_groups:
                g_["lr"] = g_["base_lr"] * mult
            parts = GD.minibatch_split(n_rows, a.minibatches, a.seed, step)
            for part in parts:
                n_tok_mb = int(sum(n_tok_row[r] for r in part))
                plan = GD.micro_plan([lengths[r] for r in part], a.bucket_list, a.mb_tokens)
                ltot = torch.zeros((), device=dev)
                for mb in plan:
                    rows_global = [part[q] for q in mb.rows]
                    real = GD.Micro(mb.L, tuple(rows_global))
                    x, m = GD.assemble(seqs, starts, real, a.mb_tokens, pad_id)
                    slots += x.shape[0] * mb.L
                    rloc = np.flatnonzero(m[:, 1:].reshape(-1)) // mb.L
                    rg = np.asarray(rows_global)[rloc]
                    w_tok = token_weights(rg, n_tok_row_a, a.loss_agg, n_tok_mb, len(part))
                    t = micro_terms(x, m, rows_global, old_rows, ref_rows, [adv_rows[r] for r in rows_global], w_tok,
                                    grad=True)
                    t["weighted"].backward()
                    ltot += t["weighted"].detach()
                    with torch.no_grad():
                        acc["pg"] += float(t["pg"].double().sum())
                        acc["kl"] += float(t["kl"].double().sum())
                        acc["clip"] += float(t["clipped"].double().sum())
                        acc["ratio"] += float(t["ratio"].double().sum())
                        acc["nlogp"] += float(-t["logp"].double().sum())
                        acc["n"] += int(t["pg"].numel())
                    t = None
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip, foreach=cuda or None)
                lv, gv = float(ltot.item()), float(gn.item())
                mb_losses.append(lv)
                gnorms.append(gv)
                if not (math.isfinite(lv) and math.isfinite(gv)):
                    nan = True
                    break
                opt.step()
                opt.zero_grad(set_to_none=True)
        except torch.cuda.OutOfMemoryError as e:
            R.log(f"OOM_STOP step {step + 1}: {str(e)[:300]}")
            stop("oom", f"out of memory at step {step + 1}", EXIT_OOM)
            break
        if nan:
            R.log(f"NAN_STOP step {step + 1} losses {mb_losses} grad norms {gnorms}: no checkpoint, last good one kept")
            stop("nan", f"non-finite loss or grad norm at step {step + 1}", EXIT_NAN)
            break
        if cuda:
            torch.cuda.synchronize()
        if a.debug_step_sleep:
            time.sleep(a.debug_step_sleep)
        train_s = time.time() - t_train
        dt = time.time() - t_step
        step += 1
        steps_this_run += 1
        tok_step = int(sum(n_tok_row))
        tokens += tok_step
        n = max(1, acc["n"])
        if steps_this_run > a.tput_skip:
            times.append((step, dt, slots / max(1e-9, train_s), gen_tok / max(1e-9, gen_s)))
            phase_s.append((gen_s, train_s, gen_tok))
        row = {"step": step, "t": round(time.time(), 2), "loss": float(np.mean(mb_losses)) if mb_losses else 0.0,
               "loss_first_mb": mb_losses[0] if mb_losses else 0.0, "pg": acc["pg"] / n, "kl": acc["kl"] / n,
               "clip_frac": acc["clip"] / n, "ratio_mean": acc["ratio"] / n, "nll_sampled": acc["nlogp"] / n,
               "reward_mean": float(np.mean(all_rewards)) if all_rewards else 0.0,
               "reward_kept_mean": float(np.mean([g["rewards"].mean() for g in kept])) if kept else 0.0,
               "reward_by_domain": {d: round(float(np.mean(v)), 4) for d, v in sorted(dom_reward.items())},
               "groups_sampled": n_groups, "groups_kept": len(kept), "groups_filtered": n_filtered,
               "filtered_share": n_filtered / max(1, n_groups), "groups_surplus": n_surplus,
               "short_batch": len(kept) < a.prompts_per_step, "prompts_drawn": drawn, "extra_prompts": extra,
               "rounds": rounds, "truncated_share": n_trunc / max(1, n_samples),
               "reply_tokens_mean": tok_step / max(1, n_rows), "loss_tokens": tok_step, "rollouts": n_rows,
               "updates": len(mb_losses), "lr": a.lr * lr_mult(step - 1, a.warmup_steps),
               "grad_norm": max(gnorms) if gnorms else 0.0, "gen_s": round(gen_s, 2), "train_s": round(train_s, 2),
               "step_s": round(dt, 2), "tok_s": round(slots / max(1e-9, train_s)), "gen_tok_s": round(
                   gen_tok / max(1e-9, gen_s)), "cursor": stream.cursor, "rollout_digest": rdig.hexdigest()[:16],
               "prompt_digest": hashlib.sha256("\n".join(drawn_ids).encode()).hexdigest()[:16],
               "tokens": tokens, "elapsed_s": round(elapsed(), 1), "cost": round(spend(), 3)}
        if cuda:
            row.update(mem_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
        R.trainf.write(json.dumps(row) + "\n")
        R.trainf.flush()
        R.note_spent()
        R.beat("train", step=step, total_steps=a.steps, tokens=tokens, loss=round(row["loss"], 6),
               reward=round(row["reward_mean"], 4), filtered_share=round(row["filtered_share"], 3),
               kl=round(row["kl"], 6), clip_frac=round(row["clip_frac"], 4), lr=row["lr"],
               elapsed_s=row["elapsed_s"], cost=row["cost"], tok_s=row["tok_s"], best=best)
        if not kept:
            R.log(f"step {step}: no informative group within the sampling cap; no update")
        if step % 5 == 0 or steps_this_run <= 5:
            R.log(f"step {step}/{a.steps} loss {row['loss']:+.5f} reward {row['reward_mean']:.3f} kept "
                  f"{len(kept)}/{n_groups} (filtered {row['filtered_share']:.2f}) kl {row['kl']:.5f} clip "
                  f"{row['clip_frac']:.4f} trunc {row['truncated_share']:.3f} gen {gen_s:.0f}s train {train_s:.0f}s "
                  f"lr {row['lr']:.2e} gn {row['grad_norm']:.3f} {row['cost']:.2f}")
        if R.stop_reason:
            break
        eval_now = a.eval_every and (step % a.eval_every == 0 or step == stop_at or step >= a.steps)
        if eval_now:
            try:
                after_eval(evaluate(step), step)
            except StepAborted:
                R.log(f"EVAL_ABORTED at step {step} by a stop request (the stop rule, if due, checks at the next "
                      "evaluation)")
            if R.stop_reason:
                break
        if (step % a.ckpt_every == 0 or step in ckpt_at) and step < a.steps and R.last_saved_step != step:
            R.save(model, opt, step, state_extra(), milestone=False)

    R.log("STOP", R.stop_reason or f"exit {exit_code}", "step", step)
    if exit_code == EXIT_OK:
        if R.last_saved_step != step and f"step-{step:09d}" not in R.ckpt_names() and steps_this_run:
            R.save(model, opt, step, state_extra(), milestone=step >= a.steps or R.stop_kind == "stop_rule")
        if R.writer is not None:
            R.writer.join()
        if (step >= a.steps or R.stop_kind == "stop_rule") and a.final_hf:   # the last weights, also after the rule
            S.write_final_hf(R, model, a.init_hf, step)
        if (step >= a.steps or R.stop_kind == "stop_rule") and best and \
                os.path.exists(os.path.join(best_dir, "manifest.json")):
            sd = torch.load(os.path.join(best_dir, "model.pt"), map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=False)
            S.write_final_hf(R, model, a.init_hf, best["step"], name="best_hf")
        elif step >= a.steps or R.stop_kind == "stop_rule":
            R.log("BEST none: no evaluation after step 0 beat the start model's held-out score")
    elif R.writer is not None:
        R.writer.join()
    if times:
        summ = {"gpu": gpu, "mb_tokens": a.mb_tokens, "gen_tokens": a.gen_tokens, "compile": a.compile,
                "compile_s": compile_s, "steps_timed": len(times),
                "median_step_s": statistics.median(t for _, t, _, _ in times),
                "tok_s_median": statistics.median(t for _, _, t, _ in times),
                "gen_tok_s_median": statistics.median(t for _, _, _, t in times),
                "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
                "rollout_s_median": statistics.median(x[0] for x in phase_s),
                "update_s_median": statistics.median(x[1] for x in phase_s),
                "rollout_tokens_median": statistics.median(x[2] for x in phase_s),
                "cost_per_step_median": statistics.median(t for _, t, _, _ in times) / 3600 * a.rate_per_hour,
                "gen_ooms": sampler.ooms, "stop": R.stop_reason, "step": step, "session": R.session}
        R.jdump(f"speed_{os.getpid()}.json", summ)
        R.log("SPEED", json.dumps(summ))
    kind = R.stop_kind or ("error" if exit_code else "done")
    if kind == "signal" and not steps_this_run:
        kind = "stop"
    R.stop_record(kind, R.stop_reason or f"exit {exit_code}", step, exit_code, total_steps=a.steps,
                  final=step >= a.steps, best=best, score0=score0)
    R.beat("done" if exit_code == EXIT_OK else "stopped", force=True, step=step, cost=round(spend(), 3))
    R.log("TRAIN_DONE" if exit_code == EXIT_OK else "TRAIN_FAIL", exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
