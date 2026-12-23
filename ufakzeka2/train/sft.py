"""Supervised fine-tuning (SFT) of the ufakzeka-2 gold checkpoint on one GPU.

    python -m ufakzeka2.train.sft --init-hf /vol/base/gold/final_hf --init-state /vol/base/gold/model.pt \
        --pack /vol/pack/sft_pack_v1 --run-dir /vol/runs/sft/sft_v1
    python -m ufakzeka2.train.sft ... --preflight            # checks only, writes preflight.json
    python -m ufakzeka2.train.sft ... --subset slice5.json   # the 5% learning-rate check
    python -m ufakzeka2.train.sft --selftest                 # toy model and toy pack on CPU

Settings, and where they differ from `cpt.py`:
- Start: the gold run's fp32 master weights (`ckpt/step-000033378/model.pt`) loaded over its `final_hf/` (config,
  tokenizer; its weights are bf16). The AdamW moments start from zero: the pretraining moments belong to another
  loss and data distribution, and SFT recipes start fresh.
- Loss: cross-entropy summed over the loss-carrying targets of every micro-batch of a step, divided by their count in
  that step (assistant tokens, and every token of the plain-text replay rows). The head runs only on those positions,
  in recomputed chunks, so no full 65,536-wide logit tensor is kept and masked positions cost no head compute.
- Batching: each example its own row, right-padded, causal attention, length buckets (`sft_data.py` says why this
  is exact and why there is no cross-example packing). Step budget `--batch-tokens` 131,072 padded token slots
  (about 250 conversations of 500 tokens), between the Smol Training Playbook's 128 sequences unpacked and 128
  packed 4k sequences; about 1,700 steps per 0.2B-token epoch. Shuffled per epoch with a fixed seed.
- Learning rate: one peak (`--lr`, default 1e-5; the 5% slice check compares 1e-5 with 3e-6) for every group, the
  embedding included. CPT gave the embedding 3x the body because about a third of its rows were new; SFT adapts no
  vocabulary, and the six control ids are already trained rows. Linear warm-up over 3% of the steps, then linear
  decay to 0 instead of CPT's cosine or WSD.
- Kept from CPT: AdamW (fused on CUDA), betas 0.9/0.95, eps 1e-8, weight decay 0.1 on body matrices only (at a 1e-5
  peak it shrinks weights by about 0.03% over the run, so there is no reason to differ from the base's training),
  gradient clip 1.0, bf16 autocast over fp32 master weights, SDPA plus the flash-linear-attention kernels,
  `torch.compile` per decoder layer (here `dynamic=False`, one static shape per length bucket, all compiled up front
  by a warm-up pass that is timed and also proves each shape fits in memory), the same checkpoint layout
  (`ckpt/step-XXXXXXXXX/{model.pt,optim.pt,rng.pt,state.json}`, model.pt holding fp32 weights without `lm_head`),
  a bf16 `final_hf/` at the end (with the one chat template), the spend accounting across sessions.
- Not kept: no object-store upload from here (a GPU container never writes to the object store; the copy bridge copies the volume), and a
  `manifest.json` (size and sha256 of every file) is written into each checkpoint once its files are complete.

Guards (each writes `stop.json` with its reason): `--max-cost` with `--rate-per-hour` and `--max-hours`, checked
before every step from measured elapsed time (exit 0, with a checkpoint); NaN or infinite loss or gradient norm
(exit 2, no checkpoint, the last good one stays); out of memory (exit 3); flat loss: at `--flat-share` of the steps
the mean training loss of the last `--flat-window` steps is not below the mean of the run's first
`--flat-start-steps` (exit 4, with a checkpoint); throughput: the median padded tokens per second of
`--tput-windows` consecutive windows below `--tput-min-frac` of the reference (exit 5, with a checkpoint). The
reference is measured in this run, on this GPU type, in the first full window after warm-up; until it exists, a
window is compared with `--expect-tok-s` (an estimate) and only warned about. SIGTERM, SIGINT or a file named STOP in
the run directory stop cleanly with a checkpoint. A stop that arrives before the first step of a session (the
handler is installed before torch is imported, so the imports, the model load, the preflight and the padding probe are
covered) ends at the next phase boundary with `stop.json` kind `stop`, exit 0 and no new checkpoint. A preflight
failure exits 6, a resume with other settings exits 7.

`heartbeat.json` in the run directory is rewritten at least every `--heartbeat-s` seconds by the training thread
(never by a helper thread, so a hung loop stops it): stage, session, sequence number, step, tokens, loss, elapsed
seconds and spend. The external watchdog reads it.
"""

from __future__ import annotations

import signal

# A stop request (SIGTERM or SIGINT) can arrive while torch and transformers are still importing; when run as a
# program the handler is installed first, and `Run` takes the flag over.
EARLY_STOP: list[int] = []
if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda signum, frame: EARLY_STOP.append(signum))
    signal.signal(signal.SIGINT, lambda signum, frame: EARLY_STOP.append(signum))

import argparse  # noqa: E402
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..chat import template as TPL
from . import sft_data as D
from . import sft_preflight as P

T_START = time.time()
EXIT_OK, EXIT_NAN, EXIT_OOM, EXIT_FLAT, EXIT_SLOW, EXIT_PREFLIGHT, EXIT_CONFIG = 0, 2, 3, 4, 5, 6, 7
# Settings that define the trajectory: a resume with any of them changed is refused (exit 7).
TRAJECTORY_KEYS = ("epochs", "lr", "lr_emb_mult", "warmup_frac", "wd", "clip", "batch_tokens", "mb_tokens", "buckets",
                   "group", "seed", "subset", "precision", "init_state")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = ap.add_argument
    a("--selftest", action="store_true", help="toy model and toy pack on CPU, then exit")
    a("--init-hf", help="HF model dir: config, tokenizer and weights")
    a("--init-state", default="", help="fp32 state dict (cpt model.pt, no lm_head) loaded over --init-hf")
    a("--pack", help="SFT pack dir (manifest.json, train-*, val-*)")
    a("--run-dir")
    a("--stage", default="sft")
    a("--pack-tokenizer", default="", help="tokenizer file the pack was encoded with (default <pack>/tokenizer.json)")
    a("--subset", default="", help="json list of train example ids (slice5.json); a bare name is read from --pack")
    a("--preflight", action="store_true", help="run the preflight only and exit (0 pass, 6 fail)")
    a("--preflight-sample", type=int, default=64, help="round-trip examples per family (train)")
    a("--epochs", type=int, default=3)
    a("--lr", type=float, default=1e-5)
    a("--lr-emb-mult", type=float, default=1.0)
    a("--warmup-frac", type=float, default=0.03)
    a("--wd", type=float, default=0.1)
    a("--clip", type=float, default=1.0)
    a("--batch-tokens", type=int, default=131072, help="padded token slots per optimiser step")
    a("--mb-tokens", type=int, default=16384, help="padded token slots per micro-batch; 0 = probe the largest")
    a("--buckets", default=",".join(str(x) for x in D.DEFAULT_BUCKETS))
    a("--group", type=int, default=16384, help="examples per bucketing group")
    a("--max-tokens", type=int, default=D.MAX_TOKENS,
      help="longest example the pack may hold (default sft_data.MAX_TOKENS, 4,096); --buckets must reach it")
    a("--seed", type=int, default=0)
    a("--device", default="auto")
    a("--precision", choices=("auto", "bf16", "fp32"), default="auto")
    a("--compile", choices=("none", "layers"), default="layers")
    a("--grad-ckpt", action="store_true")
    a("--eval-every", type=int, default=250)
    a("--val-per-family", type=int, default=256)
    a("--no-eval-at-start", action="store_true")
    a("--ckpt-every", type=int, default=500)
    a("--ckpt-at", default="", help="extra steps to checkpoint at, comma-separated (the smoke's kill point)")
    a("--keep", type=int, default=2, help="newest checkpoints kept besides the epoch-end milestones")
    a("--final-hf", action=argparse.BooleanOptionalAction, default=True, help="bf16 HF model at the schedule end")
    a("--rate-per-hour", type=float, default=0.0)
    a("--max-cost", type=float, default=0.0)
    a("--prior-cost", type=float, default=-1.0,
      help="spend before this session, measured by the caller (the launcher); <0: from spent.json")
    a("--max-hours", type=float, default=0.0)
    a("--session-hours", type=float, default=0.0,
      help="stop this session cleanly before this many hours (set under the container's server-side timeout)")
    a("--pad-probe-only", action="store_true",
      help="standalone padding probe: no training, writes pad_probe_full.json (see sft_padprobe.py)")
    a("--pad-probe-n", type=int, default=0, help="probed examples (default 16 in the session gate, 48 standalone)")
    a("--pad-probe-content-tol", type=float, default=1e-4,
      help="gate, leak test: largest per-token |log p| change between pad-id and random-id padding, nats, fp32")
    a("--pad-probe-tok-tol", type=float, default=0.05, help="gate: largest per-token change alone vs padded, fp32")
    a("--pad-probe-mean-tol", type=float, default=0.002, help="gate: mean per-token change alone vs padded, fp32")
    a("--pad-probe-max-bucket", type=int, default=0, help="standalone: probe buckets up to this length only")
    a("--max-steps", type=int, default=0, help="stop this session after this many steps (smoke checks)")
    a("--step-s-est", type=float, default=60.0, help="step time assumed by the caps before one is measured")
    a("--save-s-est", type=float, default=120.0, help="checkpoint snapshot time assumed before one is measured")
    a("--cap-margin-s", type=float, default=60.0, help="seconds kept under the caps for the final save")
    a("--flat-share", type=float, default=0.10)
    a("--flat-start-steps", type=int, default=20)
    a("--flat-window", type=int, default=50)
    a("--flat-margin", type=float, default=0.0)
    a("--tput-window", type=int, default=50)
    a("--tput-skip", type=int, default=10, help="steps of each session left out of throughput windows")
    a("--tput-min-frac", type=float, default=0.5)
    a("--tput-windows", type=int, default=3)
    a("--expect-tok-s", type=float, default=0.0, help="estimated padded tokens/s: warnings only")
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
        ap.error("--buckets must rise (the largest must hold the longest example; the plan refuses one that does not)")
    if args.mb_tokens and (args.batch_tokens % args.mb_tokens or args.mb_tokens < args.bucket_list[-1]):
        ap.error("--mb-tokens must divide --batch-tokens and hold one row of the largest bucket")
    if not (args.preflight or args.pad_probe_only):
        if args.max_cost <= 0 and args.max_hours <= 0:
            ap.error("set --max-cost (with --rate-per-hour) or --max-hours")
        if args.max_cost > 0 and args.rate_per_hour <= 0:
            ap.error("--max-cost needs --rate-per-hour")
    if args.subset and not os.path.isabs(args.subset) and not os.path.exists(args.subset):
        args.subset = os.path.join(args.pack, args.subset)
    return args


def config_hash(a) -> str:
    d = {k: (list(a.bucket_list) if k == "buckets" else getattr(a, k)) for k in TRAJECTORY_KEYS}
    d["subset"] = os.path.basename(a.subset) if a.subset else ""
    d["init_state"] = os.path.basename(a.init_state) if a.init_state else ""
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def lr_mult(step: int, warmup: int, total: int) -> float:
    """Multiplier of optimiser step `step` (0-based): linear warm-up to 1, then linear decay to 0 at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


# ---------------------------------------------------------------- loss

def _ce_sum(h, w, tgt):
    return F.cross_entropy(F.linear(h, w).float(), tgt, reduction="sum")


def _ce_rows(h, w, tgt):
    return F.cross_entropy(F.linear(h, w).float(), tgt, reduction="none")


def masked_ce_sum(body, w, inp, tgt, sel, chunk_tokens=8192, recompute=True):
    """Summed CE of the targets at flat positions `sel` of (inp, tgt), both (rows, L). `sel` comes from the host
    mask, so no device sync is needed to find the loss positions."""
    h = body(input_ids=inp).last_hidden_state
    hs = h.reshape(-1, h.shape[-1]).index_select(0, sel)
    ts = tgt.reshape(-1).index_select(0, sel)
    tot = hs.new_zeros((), dtype=torch.float32)
    for c0 in range(0, hs.shape[0], chunk_tokens):
        if recompute:
            tot = tot + checkpoint(_ce_sum, hs[c0:c0 + chunk_tokens], w, ts[c0:c0 + chunk_tokens], use_reentrant=False)
        else:
            tot = tot + _ce_sum(hs[c0:c0 + chunk_tokens], w, ts[c0:c0 + chunk_tokens])
    return tot


@torch.no_grad()
def row_nll(body, w, inp, tgt, sel, chunk_tokens=8192) -> np.ndarray:
    """Per-position NLL at `sel`, on the host."""
    h = body(input_ids=inp).last_hidden_state
    hs = h.reshape(-1, h.shape[-1]).index_select(0, sel)
    ts = tgt.reshape(-1).index_select(0, sel)
    out = [_ce_rows(hs[c0:c0 + chunk_tokens], w, ts[c0:c0 + chunk_tokens]) for c0 in range(0, hs.shape[0], chunk_tokens)]
    return torch.cat(out).double().cpu().numpy() if out else np.zeros(0)


def to_device(x: np.ndarray, m: np.ndarray, dev):
    """(ids, mask) of a micro-batch, both (rows, L + 1), to input, target and loss-position tensors."""
    L = x.shape[1] - 1
    sel = np.flatnonzero(m[:, 1:].reshape(-1))
    xt = torch.from_numpy(x)
    nb = dev.type == "cuda"
    inp = xt[:, :L].contiguous().to(dev, non_blocking=nb)
    tgt = xt[:, 1:].contiguous().to(dev, non_blocking=nb)
    return inp, tgt, torch.from_numpy(sel).to(dev, non_blocking=nb), int(len(sel))


# ---------------------------------------------------------------- run directory, records, checkpoints

class Run:
    def __init__(self, a):
        self.a = a
        os.makedirs(os.path.join(a.run_dir, "ckpt"), exist_ok=True)
        self.logf = open(os.path.join(a.run_dir, "log.txt"), "a")
        self.trainf = open(os.path.join(a.run_dir, "train.jsonl"), "a")
        self.evalp = os.path.join(a.run_dir, "evals.jsonl")
        self.stop_reason, self.stop_kind = None, None
        self.writer: threading.Thread | None = None
        self.last_saved_step, self.last_save_s = -1, a.save_s_est
        self.spent_p = os.path.join(a.run_dir, "spent.json")
        self.spent = json.load(open(self.spent_p)) if os.path.exists(self.spent_p) else {}
        self.session = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(T_START)) + f"-{os.getpid()}"
        self.hb = {"seq": 0, "last": 0.0, "max_gap_s": 0.0, "phase": "start"}
        self.hb_fields: dict = {}
        signal.signal(signal.SIGTERM, self._sig)
        signal.signal(signal.SIGINT, self._sig)
        main_mod = sys.modules.get("__main__")
        for signum in getattr(main_mod, "EARLY_STOP", []) + EARLY_STOP:
            self._sig(signum, None)

    def _sig(self, signum, frame):
        self.stop_reason, self.stop_kind = f"signal {signum}", "signal"

    def log(self, *x):
        s = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(str(v) for v in x)
        print(s, flush=True)
        self.logf.write(s + "\n")
        self.logf.flush()

    def jdump(self, name: str, obj):
        p = os.path.join(self.a.run_dir, name)
        with open(p + ".tmp", "w") as f:
            json.dump(obj, f, indent=1)
        os.replace(p + ".tmp", p)

    def note_spent(self):
        self.spent[self.session] = round(time.time() - T_START, 1)
        self.jdump("spent.json", self.spent)

    def beat(self, phase: str | None = None, force: bool = False, **fields):
        """The heartbeat, from the training thread only. `max_gap_s` is the longest gap between two beats of this
        session once training steps run, the cadence the watchdog measures its stall limit against."""
        now = time.time()
        self.hb_fields.update(fields)
        if phase:
            force = force or phase != self.hb["phase"]
            self.hb["phase"] = phase
        if not force and now - self.hb["last"] < self.a.heartbeat_s:
            return
        if self.hb["last"] and self.hb["phase"] == "train":
            self.hb["max_gap_s"] = max(self.hb["max_gap_s"], round(now - self.hb["last"], 1))
        self.hb["seq"] += 1
        self.hb["last"] = now
        row = {"stage": self.a.stage, "run_dir": self.a.run_dir, "session": self.session, "pid": os.getpid(),
               "seq": self.hb["seq"], "t": round(now, 1), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
               "phase": self.hb["phase"], "max_gap_s": self.hb["max_gap_s"], **self.hb_fields}
        self.jdump("heartbeat.json", row)

    def stop_record(self, kind: str, reason: str, step: int, exit_code: int, **extra):
        self.jdump("stop.json", {"kind": kind, "reason": reason, "step": step, "exit_code": exit_code,
                                 "session": self.session, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                 **extra})

    def ckpt_names(self) -> list[str]:
        d = os.path.join(self.a.run_dir, "ckpt")
        for n in os.listdir(d):
            if n.endswith(".tmp"):
                shutil.rmtree(os.path.join(d, n), ignore_errors=True)  # a write cut off by a kill
        return sorted(n for n in os.listdir(d) if n.startswith("step-") and
                      os.path.exists(os.path.join(d, n, "state.json")))

    def save(self, model, opt, step: int, st: dict, milestone: bool):
        """Snapshot to host memory (blocking, seconds); write, manifest and rotation in the background."""
        t0 = time.time()
        if self.writer is not None:
            self.writer.join()
        name = f"step-{step:09d}"
        msd = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items() if k != "lm_head.weight"}
        osd = opt.state_dict()
        osd = {"state": {k: {n: (t.detach().to("cpu", copy=True) if torch.is_tensor(t) else t) for n, t in v.items()}
                         for k, v in osd["state"].items()}, "param_groups": osd["param_groups"]}
        rng = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state_all()
        st = {**st, "step": step, "milestone": milestone, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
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
            with open(os.path.join(tmp, "state.json"), "w") as f:
                json.dump(st, f, indent=1)
            shutil.rmtree(d, ignore_errors=True)
            os.replace(tmp, d)
            man = {"files": {f: {"size": os.path.getsize(os.path.join(d, f)), "sha256": P.sha_file(os.path.join(d, f))}
                             for f in sorted(os.listdir(d)) if f != "manifest.json"}, "step": step,
                   "milestone": milestone}
            with open(os.path.join(d, "manifest.json.tmp"), "w") as f:
                json.dump(man, f, indent=1)
            os.replace(os.path.join(d, "manifest.json.tmp"), os.path.join(d, "manifest.json"))
            self.jdump("run_state.json", {"last_verified_ckpt": name, "step": step, "milestone": milestone,
                                          "utc": st["utc"], "session": self.session})
            self.log(f"CKPT_WRITTEN {name} snapshot {snap_s:.1f}s write {time.time() - t1:.1f}s")
            self.rotate()
        self.writer = threading.Thread(target=write, daemon=False)
        self.writer.start()
        self.last_saved_step, self.last_save_s = step, snap_s

    def rotate(self):
        ck = os.path.join(self.a.run_dir, "ckpt")
        done = [n for n in self.ckpt_names() if os.path.exists(os.path.join(ck, n, "manifest.json"))]
        keep = set(done[-self.a.keep:])
        for n in done:
            if n in keep:
                continue
            if json.load(open(os.path.join(ck, n, "state.json"))).get("milestone"):
                continue
            shutil.rmtree(os.path.join(ck, n), ignore_errors=True)
            self.log(f"ROTATED {n}")

    def load(self, name, model, opt) -> dict:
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
        if "cuda" in rng and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        return json.load(open(os.path.join(d, "state.json")))


# ---------------------------------------------------------------- main

def load_model(a, dev, R):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(a.init_hf, dtype=torch.float32, attn_implementation="sdpa")
    if a.init_state:
        sd = torch.load(a.init_state, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or [k for k in missing if k != "lm_head.weight"]:
            raise RuntimeError(f"--init-state keys differ: missing {missing[:5]} unexpected {unexpected[:5]}")
        del sd
    model = model.to(dev)
    model.config.use_cache = False
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise RuntimeError("tied output head expected")
    R.log("model params", sum(p.numel() for p in model.parameters()), "vocab", model.model.embed_tokens.weight.shape[0])
    return model


def init_state_check(a, R) -> list[str]:
    """The base model.pt against the manifest.json beside it, when there is one (the bridge writes it)."""
    if not a.init_state:
        return []
    mp = os.path.join(os.path.dirname(a.init_state), "manifest.json")
    if not os.path.exists(mp):
        R.log("WARN no manifest.json beside --init-state; its sha256 was checked by the bridge only")
        return []
    row = P.manifest_files(json.load(open(mp))).get(os.path.basename(a.init_state))
    if row is None:
        return [f"{os.path.basename(a.init_state)} not in {mp}"]
    if os.path.getsize(a.init_state) != row["size"] or P.sha_file(a.init_state) != row["sha256"]:
        return [f"{a.init_state} does not match {mp}"]
    return []


def main(argv=None):
    a = parse(argv)
    if a.selftest:
        from .sft_selftest import main as selftest
        return selftest()
    R = Run(a)
    if early_exit(R):
        return EXIT_OK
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
    subset = D.load_subset(a.subset) if a.subset else None
    train = D.PackSplit(a.pack, "train", subset=subset, max_tokens=a.max_tokens)
    model = load_model(a, dev, R)
    if early_exit(R):
        return EXIT_OK
    body, emb = model.model, model.model.embed_tokens.weight
    if a.debug_plant == "leak":   # selftest only: a non-causal path (every position gets the sequence mean)
        body.layers[0].register_forward_hook(lambda m, i, o: o + 0.5 * o.mean(dim=1, keepdim=True))
    if a.pad_probe_only:
        return pad_probe_only(a, R, model, train, dev, prec)
    val = D.PackSplit(a.pack, "val", max_tokens=a.max_tokens)
    tok_json = os.path.join(a.init_hf, "tokenizer.json")
    pf = P.run(a.pack, tok_json, {"train": train, "val": val}, emb=emb, sample_per_family=a.preflight_sample,
               seed=a.seed, subset_file=a.subset or None, log=R.log, vocab_size=emb.shape[0],
               pack_tokenizer_json=a.pack_tokenizer or os.path.join(a.pack, "tokenizer.json"))
    for f in init_state_check(a, R):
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
    if early_exit(R):
        return EXIT_OK
    pad_id = pad_id_of(tok_json)

    # ---- optimiser
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p is emb:
            continue
        (decay if p.ndim >= 2 else no_decay).append(p)
    lr_e = a.lr * a.lr_emb_mult
    groups = [{"params": [emb], "lr": lr_e, "weight_decay": 0.0, "base_lr": lr_e, "name": "emb"},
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
        if a.mb_tokens == 0:  # a probed size is fixed by the run's first session
            a.mb_tokens = int(st["args"]["mb_tokens"])
        if st.get("config_hash") != config_hash(a):
            R.log(f"CONFIG_MISMATCH resume of {names[-1]} with other trajectory settings: refused")
            R.stop_record("config", "resume with other trajectory settings", st["step"], EXIT_CONFIG)
            return EXIT_CONFIG
        R.log("RESUMED", names[-1], "step", st["step"], "elapsed_s", round(st["elapsed_s"]))
    elif cuda:  # optimiser moments now, so the memory probe and the warm-up see the full training memory
        for g in opt.param_groups:
            for p in g["params"]:
                opt.state[p] = {"step": torch.zeros((), dtype=torch.float32, device=dev),
                                "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}

    def micro_loss(x, m):
        inp, tgt, sel, n = to_device(x, m, dev)
        if n == 0:
            return None, 0
        with autocast():
            return masked_ce_sum(body, emb, inp, tgt, sel, recompute=cuda), n

    # ---- micro-batch size: given, or the largest power of two whose largest and smallest shapes fit (eager)
    if a.mb_tokens == 0:
        total_mem = torch.cuda.get_device_properties(0).total_memory if cuda else 1 << 62
        for cand in [a.batch_tokens >> k for k in range(12)]:   # powers of two that divide the step budget
            if a.batch_tokens % cand or cand < a.bucket_list[-1] or cand > 65536:
                continue
            ok = True
            for L in (a.bucket_list[-1], a.bucket_list[0]):
                try:
                    if cuda:
                        torch.cuda.reset_peak_memory_stats()
                    R_ = D.rows_for(L, cand)
                    x = np.full((R_, L + 1), pad_id, dtype=np.int64)
                    m = np.ones((R_, L + 1), dtype=np.uint8)
                    l, n = micro_loss(x, m)
                    l.backward()
                    peak = torch.cuda.max_memory_reserved() if cuda else 0
                    R.log(f"probe mb_tokens {cand} bucket {L}: peak reserved {peak / 2**30:.1f} GB of "
                          f"{total_mem / 2**30:.1f}")
                    ok &= peak <= 0.85 * total_mem
                except torch.cuda.OutOfMemoryError:
                    R.log(f"probe mb_tokens {cand} bucket {L}: OOM")
                    ok = False
                finally:
                    opt.zero_grad(set_to_none=True)
                    l = None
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
    n_micro = a.batch_tokens // a.mb_tokens

    # ---- the plan of every epoch, fixed by (seed, epoch)
    lengths = train.length
    plans = [D.epoch_plan(lengths, a.seed, e, a.bucket_list, a.mb_tokens, n_micro, a.group,
                          fixed_order=False) for e in range(a.epochs)]
    if a.debug_plant == "flat":  # selftest only: the same batch at every step, learning rate 0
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
    real_tokens = int(lengths.sum())
    pad_slots = sum(len(s) for p in plans for s in p) * a.mb_tokens
    R.log(f"data: {len(train)} train examples, {real_tokens} tokens per epoch, families {train.families}; "
          f"steps per epoch {per_epoch}, total {total_steps}, warm-up {warmup}, n_micro {n_micro}, "
          f"padding share {1 - a.epochs * real_tokens / max(1, pad_slots):.3f}, plan {digest[:12]}")
    flat_step = max(a.flat_start_steps + a.flat_window, math.ceil(a.flat_share * total_steps))
    vsel = D.val_selection(val, a.val_per_family, a.seed)
    vplan = D.epoch_plan(val.length[vsel], a.seed, 0, a.bucket_list, a.mb_tokens, 1, len(vsel), fixed_order=True)

    # ---- compile, then warm every bucket shape once (timed; also proves each shape fits)
    compile_s = 0.0
    if a.compile == "layers":
        compile_layers(body, 4 * len(a.bucket_list))
        t0 = time.time()
        for L in reversed(a.bucket_list):
            if early_exit(R):
                return EXIT_OK
            R_ = D.rows_for(L, a.mb_tokens)
            x = np.full((R_, L + 1), pad_id, dtype=np.int64)
            m = np.zeros((R_, L + 1), dtype=np.uint8)
            m[:, 1:] = 1
            t1 = time.time()
            try:
                l, _ = micro_loss(x, m)
                l.backward()
            except torch.cuda.OutOfMemoryError as e:
                R.log(f"OOM_STOP warm-up of bucket {L}: {str(e)[:200]}")
                R.stop_record("oom", f"bucket {L} does not fit at mb_tokens {a.mb_tokens}", st["step"] if st else 0,
                              EXIT_OOM)
                return EXIT_OOM
            opt.zero_grad(set_to_none=True)
            if cuda:
                torch.cuda.synchronize()
            R.log(f"WARM bucket {L} x {R_}: {time.time() - t1:.1f}s"
                  + (f", peak reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GB" if cuda else ""))
            R.beat("compile", warm_bucket=L)
        compile_s = time.time() - t0
        R.log(f"COMPILE_WARM {compile_s:.0f}s for {len(a.bucket_list)} shapes")

    step = st["step"] if st else 0
    tokens = st.get("tokens", 0) if st else 0
    hist = list(st.get("loss_hist", [])) if st else []
    loss_start = st.get("loss_start") if st else None
    flat_done = bool(st.get("flat_checked")) if st else False
    tput_ref = st.get("tput_ref") if st else None
    if tput_ref and tput_ref.get("gpu") != gpu:
        R.log(f"TPUT_REF from {tput_ref.get('gpu')} is not for {gpu}: re-measured in this session")
        tput_ref = None
    prev_elapsed = max(st["elapsed_s"] if st else 0.0, sum(v for k, v in R.spent.items() if k != R.session))
    resumed_from = step if st else None

    def elapsed():
        return prev_elapsed + time.time() - T_START

    def spend():
        if a.prior_cost >= 0:
            return a.prior_cost + (time.time() - T_START) / 3600 * a.rate_per_hour
        return elapsed() / 3600 * a.rate_per_hour

    def state_dict_extra():
        return {"tokens": tokens, "elapsed_s": elapsed(), "config_hash": config_hash(a), "plan_digest": digest,
                "args": {k: v for k, v in vars(a).items() if k != "bucket_list"}, "loss_hist": hist[-400:],
                "loss_start": loss_start, "flat_checked": flat_done, "tput_ref": tput_ref, "total_steps": total_steps,
                "epoch": int(np.searchsorted(starts, step, side="right") - 1)}

    def evaluate(at_step):
        t0 = time.time()
        model.eval()
        fam_nll: dict[str, float] = {}
        fam_n: dict[str, int] = {}
        ctx = torch.compiler.set_stance("force_eager") if hasattr(torch.compiler, "set_stance") else _null()
        with ctx:
            for k, mbl in enumerate(vplan):
                for mb in mbl:
                    real = D.Micro(mb.L, tuple(int(vsel[i]) for i in mb.idx))
                    x, m = D.assemble(val, real, a.mb_tokens, pad_id)
                    inp, tgt, sel, n = to_device(x, m, dev)
                    if n == 0:
                        continue
                    with autocast():
                        nll = row_nll(body, emb, inp, tgt, sel)
                    rows = np.flatnonzero(m[:, 1:].reshape(-1)) // mb.L
                    per_row = np.bincount(rows, weights=nll, minlength=len(real.idx))
                    cnt = np.bincount(rows, minlength=len(real.idx))
                    for r, i in enumerate(real.idx):
                        f = val.families[int(val.family[i])]
                        fam_nll[f] = fam_nll.get(f, 0.0) + float(per_row[r])
                        fam_n[f] = fam_n.get(f, 0) + int(cnt[r])
                R.beat("eval", eval_batch=k)
        model.train()
        per = {f: fam_nll[f] / fam_n[f] for f in fam_nll if fam_n[f]}
        row = {"step": at_step, "val_loss": per, "val_loss_tokens": fam_n,
               "val_loss_all": sum(fam_nll.values()) / max(1, sum(fam_n.values())),
               "val_loss_macro": statistics.mean(per.values()) if per else None,
               "seconds": round(time.time() - t0, 1), "gpu": gpu}
        with open(R.evalp, "a") as f:
            f.write(json.dumps(row) + "\n")
        R.log("EVAL", at_step, json.dumps({k: round(v, 4) for k, v in per.items()}),
              f"all {row['val_loss_all']:.4f} macro {row['val_loss_macro'] or float('nan'):.4f} {row['seconds']}s")
        R.beat("train")

    if early_exit(R):
        return EXIT_OK
    # padding gate, every session: fp32, TF32 off, four paddings, per-token bounds (reasoning in sft_padprobe.py)
    from . import sft_padprobe as PP
    pick = PP.select(train, a.pad_probe_n or 16, a.bucket_list, a.seed)
    probe = PP.run(model, train, pick, a.bucket_list, a.mb_tokens, pad_id, emb.shape[0], dev, bf16=False,
                   seed=a.seed, tok_tol=a.pad_probe_tok_tol, mean_tol=a.pad_probe_mean_tol,
                   content_tol=a.pad_probe_content_tol)
    R.jdump("pad_probe.json", probe)
    R.log("PAD_PROBE", "PASS" if probe["pass"] else "FAIL", json.dumps({k: v for k, v in probe.items()
                                                                         if k != "examples_detail"}))
    if not probe["pass"]:
        R.stop_record("preflight", "padding changes an example's loss", step, EXIT_PREFLIGHT, pad_probe=probe)
        R.beat("failed", force=True)
        return EXIT_PREFLIGHT

    if early_exit(R):
        return EXIT_OK
    if step == 0 and not a.no_eval_at_start and not a.debug_plant:
        evaluate(0)

    ckpt_at = {int(x) for x in a.ckpt_at.split(",") if x.strip()}
    plant_nan = int(a.debug_plant.split("@")[1]) if a.debug_plant.startswith("nan@") else -1
    plant_slow = int(a.debug_plant.split("@")[1]) if a.debug_plant.startswith("slow@") else -1
    times: list[tuple[int, float, float]] = []   # (step, step seconds, padded tokens/s) after the skipped steps
    tput_bad, tput_win_end = 0, None
    steps_this_run, exit_code = 0, EXIT_OK
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    R.beat("train", force=True, step=step, total_steps=total_steps, resumed_from=resumed_from, gpu=gpu)

    def stop(kind, reason, code=EXIT_OK):
        nonlocal exit_code
        if not R.stop_reason:
            R.stop_reason, R.stop_kind = reason, kind
        if code and not exit_code:
            exit_code = code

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
        if a.session_hours > 0 and (time.time() - T_START + est) / 3600 > a.session_hours:
            stop("session_limit", f"session limit {a.session_hours} h (resume to continue)")
        if R.stop_reason:
            break
        t0 = time.time()
        ep = int(np.searchsorted(starts, step, side="right") - 1)
        micros = plans[ep][step - int(starts[ep])]
        mult = 0.0 if a.debug_plant == "flat" else lr_mult(step, warmup, total_steps)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        batches = [D.assemble(train, mb, a.mb_tokens, pad_id) for mb in micros]
        n_loss = sum(int(m[:, 1:].sum()) for _, m in batches)
        n_real = sum(int(train.length[i]) for mb in micros for i in mb.idx)
        try:
            ltot = torch.zeros((), device=dev)
            for x, m in batches:
                l, n = micro_loss(x, m)
                if l is None:
                    continue
                (l / n_loss).backward()
                ltot += l.detach()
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
        pad_tok_s = len(micros) * a.mb_tokens / dt
        if steps_this_run > a.tput_skip:
            times.append((step, dt, pad_tok_s))
        if loss_start is None and len(hist) >= a.flat_start_steps:
            loss_start = statistics.mean(hist[:a.flat_start_steps])
        row = {"step": step, "t": round(time.time(), 2), "epoch": ep, "loss": loss, "lr": a.lr * mult, "grad_norm": gnv, "step_s": round(dt, 4),
               "tok_s": round(pad_tok_s), "real_tok_s": round(n_real / dt), "loss_tokens": n_loss, "tokens": tokens,
               "micro": len(micros), "elapsed_s": round(elapsed(), 1), "cost": round(spend(), 3)}
        if cuda:
            row.update(mem_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       mem_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
        R.trainf.write(json.dumps(row) + "\n")
        R.trainf.flush()
        R.note_spent()
        R.beat("train", step=step, epoch=ep, tokens=tokens, loss=round(loss, 5), lr=a.lr * mult,
               elapsed_s=round(elapsed(), 1), cost=round(spend(), 3), tok_s=row["tok_s"])
        if step % 10 == 0 or steps_this_run <= 5:
            R.log(f"step {step}/{total_steps} ep {ep} loss {loss:.4f} lr {a.lr * mult:.2e} gn {gnv:.3f} "
                  f"{pad_tok_s:.0f} tok/s ({n_real / dt:.0f} real) {row['cost']:.2f}")

        # flat loss
        if not flat_done and step >= flat_step and loss_start is not None:
            flat_done = True
            recent = statistics.mean(hist[-a.flat_window:])
            R.log(f"FLAT_CHECK step {step}: last {a.flat_window} mean {recent:.4f} against start {loss_start:.4f}")
            if recent >= loss_start - a.flat_margin:
                stop("flat", f"training loss {recent:.4f} not below its start {loss_start:.4f} at step {step}",
                     EXIT_FLAT)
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
            evaluate(step)
        epoch_end = step in set(starts[1:].tolist())
        if (step % a.ckpt_every == 0 or epoch_end or step in ckpt_at) and step < total_steps:
            R.save(model, opt, step, state_dict_extra(), milestone=epoch_end)

    R.log("STOP", R.stop_reason or f"exit {exit_code}", "step", step)
    if exit_code in (EXIT_OK, EXIT_FLAT, EXIT_SLOW):
        if R.last_saved_step != step and f"step-{step:09d}" not in R.ckpt_names() and steps_this_run:
            R.save(model, opt, step, state_dict_extra(), milestone=step >= total_steps)
        if step >= total_steps and steps_this_run and a.eval_every:
            evaluate(step)
        if R.writer is not None:
            R.writer.join()
        if step >= total_steps and a.final_hf:
            write_final_hf(R, model, a.init_hf, step)
    elif R.writer is not None:
        R.writer.join()
    summ = None
    if times:
        summ = {"gpu": gpu, "mb_tokens": a.mb_tokens, "n_micro": n_micro, "compile": a.compile, "compile_s": compile_s,
                "steps_timed": len(times), "median_step_s": statistics.median(t for _, t, _ in times),
                "tok_s_median": statistics.median(t for _, _, t in times),
                "peak_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
                "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if cuda else None,
                "stop": R.stop_reason, "step": step, "session": R.session}
        R.jdump(f"speed_{os.getpid()}.json", summ)
        R.log("SPEED", json.dumps(summ))
    kind = R.stop_kind or ("error" if exit_code else "done")
    if kind == "signal" and not steps_this_run:
        kind = "stop"   # stopped before this session's first step: nothing new to save
    R.stop_record(kind, R.stop_reason or f"exit {exit_code}", step, exit_code, total_steps=total_steps,
                  final=step >= total_steps)
    R.beat("done" if exit_code == EXIT_OK else "stopped", force=True, step=step, cost=round(spend(), 3))
    R.log("TRAIN_DONE" if exit_code == EXIT_OK else "TRAIN_FAIL", exit_code)
    return exit_code


def pad_probe_only(a, R, model, train, dev, prec) -> int:
    """Standalone padding probe (`--pad-probe-only`): no optimiser, no training; per-example table in the log and
    `pad_probe_full.json`. Run it in fp32 (the gate's setting: a leak shows, noise does not) and in bf16 (the
    training precision, for the size of the noise)."""
    from . import sft_padprobe as PP
    mb = a.mb_tokens or 8192
    pad_id = pad_id_of(os.path.join(a.init_hf, "tokenizer.json"))
    pick = PP.select(train, a.pad_probe_n or 48, a.bucket_list, a.seed, a.pad_probe_max_bucket or None)
    R.log(f"PAD_PROBE_ONLY precision {prec}, {len(pick)} examples, mb_tokens {mb}, init_state "
          f"{a.init_state or '(final_hf weights)'}")
    res = PP.run(model, train, pick, a.bucket_list, mb, pad_id, model.model.embed_tokens.weight.shape[0], dev,
                 bf16=(prec == "bf16"), seed=a.seed, tok_tol=a.pad_probe_tok_tol, mean_tol=a.pad_probe_mean_tol,
                 content_tol=a.pad_probe_content_tol, log=R.log)
    res.update(init_state=a.init_state, init_hf=a.init_hf, mb_tokens=mb,
               gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")
    R.jdump("pad_probe_full.json", res)
    R.log("PAD_PROBE_SUMMARY", json.dumps({k: v for k, v in res.items() if k != "examples_detail"}))
    R.log("PAD_PROBE_VERDICT", ("PASS" if res["pass"] else "FAIL") + (
        "" if prec == "fp32" else " (bf16: informational, the gate runs in fp32)"))
    return EXIT_OK


def compile_layers(body, limit: int):
    """`torch.compile` per decoder layer with one static shape per bucket; dynamo's limits raised to `limit` shapes."""
    import torch._dynamo as dyn
    for k in ("recompile_limit", "cache_size_limit"):
        if hasattr(dyn.config, k):
            setattr(dyn.config, k, max(getattr(dyn.config, k), limit))
    if hasattr(dyn.config, "accumulated_recompile_limit"):
        dyn.config.accumulated_recompile_limit = max(dyn.config.accumulated_recompile_limit, 1024)
    for layer in body.layers:
        layer.compile(dynamic=False)


def write_final_hf(R, model, init_hf: str, step: int, name: str = "final_hf"):
    """bf16 HF model with the one chat template in `<run>/<name>/`, and `<name>.manifest.json` beside it."""
    R.beat(name, force=True)
    out = os.path.join(R.a.run_dir, name)
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    model.to(torch.bfloat16).save_pretrained(tmp, safe_serialization=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(init_hf)
    tok.chat_template = TPL.template_text()
    tok.save_pretrained(tmp)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    R.jdump(f"{name}.manifest.json", {"files": {f: {"size": os.path.getsize(os.path.join(out, f)),
                                                    "sha256": P.sha_file(os.path.join(out, f))}
                                                for f in sorted(os.listdir(out))}, "step": step})
    R.log(f"{name.upper()} written")


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *x):
        return False


def early_exit(R) -> bool:
    """A stop requested before this session's first step: record it (kind `stop`, the step the run stands at) and
    end with exit 0 and no new checkpoint. Checked at every startup phase boundary."""
    if not R.stop_reason:
        return False
    names = R.ckpt_names()
    step = json.load(open(os.path.join(R.a.run_dir, "ckpt", names[-1], "state.json")))["step"] if names else 0
    R.log("STOP before the first step:", R.stop_reason, "at step", step)
    R.stop_record("stop", f"{R.stop_reason} before the first step of the session", step, EXIT_OK)
    R.beat("stopped", force=True, step=step)
    return True


def pad_id_of(tokenizer_json: str) -> int:
    """Padding id: `<|endoftext|>` (padded positions carry no loss and, with right padding, reach no real token)."""
    from tokenizers import Tokenizer
    tid = Tokenizer.from_file(tokenizer_json).token_to_id("<|endoftext|>")
    if tid is None:
        raise RuntimeError("tokenizer has no <|endoftext|>")
    return tid


if __name__ == "__main__":
    sys.exit(main())
