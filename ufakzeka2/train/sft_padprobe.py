"""Padding probe: does right padding change any real token's log-probability?

Why padding cannot reach earlier positions in this model (transformers `modeling_qwen3_5.py`, read in the 5.16.1 source;
the run pins 5.22.1, so the fp32 probe below is the proof on the real stack, this is the reading):
- The trainer calls the body with `input_ids` only. With no attention mask, `create_causal_mask` gives the softmax
  layers a plain causal mask (SDPA `is_causal`), and `create_recurrent_attention_mask` returns None, so
  `apply_mask_to_padding_states` is a no-op. Real token i attends to positions <= i only.
- Positions are `arange(seq_len)` for every row, so a real token has the same rotary position alone or padded.
- RMSNorm (hidden and gated), the MLP, the projections, l2norm of q and k, beta and the decay g are per token.
- The short convolution of the Gated DeltaNet layers is causal: left padding of kernel-1 zeros, output cut to the
  first seq_len positions.
- The chunked gated delta rule (flash-linear-attention `chunk_gated_delta_rule`, chunks of 64) is causal: the state
  entering a chunk comes from earlier chunks only, and inside a chunk the decay cumsum is a prefix sum, the
  intra-chunk matrices are lower triangular (the strictly upper part is masked before use) and the WY system is a
  lower-triangular solve, so row i reads rows <= i. Pad rows enter only through masked entries.
So right padding is exact in exact arithmetic, and no mask or per-row length is needed. What does change with the
padded length and the batch rows is the floating-point path: cuBLAS picks other GEMM algorithms for another M, SDPA
other tiles, and in bf16 these roundings compound over 24 layers (the lab measured 0.05 to 0.16 nats per
token between batched and single runs of this model in bf16). The smoke's gate compared bf16 summed losses with a
1% relative bound, which fails on such noise for an example with few, low-loss tokens.

The gate (every session, before training), in fp32 with TF32 off (autocast off, the master weights are fp32). Each
probed example is scored four ways: alone (no padding), right-padded to its bucket with the pad id, right-padded to
the same length with random token ids, and inside a full micro-batch at a middle row between other examples.
  content   |log p(pad-id padding) - log p(random padding)| per loss token, largest over all tokens. Same shape,
            same kernels, only the padded content differs: with no leak the two are equal up to kernel
            nondeterminism, with a leak they differ by the effect of different content. This is the leak test.
            Gate: <= `content_tol` (1e-4 nats).
  max_tok, mean_tok   |log p(alone) - log p(padded or batched)| per loss token, over all variants: shape-dependent
            rounding only, once the content test passes. Measured on the gold weights, H100, fp32, 48 examples and
            8,444 loss tokens: max 0.0048, mean 0.00015 nats, both paddings identical (bf16: max 0.19,
            mean 0.0099, again identical for both paddings). Gate, a loose numeric bound about 10 times above that
            measurement: max <= `tok_tol` (0.05), mean <= `mean_tol` (0.002).
A conv or attention leak moves real tokens by the effect of different content and fails the content test by orders
of magnitude; the selftest plants one (every position gets the sequence mean) and it fails.
"""

from __future__ import annotations

import contextlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import sft_data as D

VARIANTS = ("bucket_pad", "random_pad", "batch")


def select(split: D.PackSplit, n: int, buckets, seed: int, max_bucket: int | None = None) -> list[int]:
    """Up to n examples with loss tokens, spread round-robin over buckets, then families inside a bucket."""
    rng = np.random.Generator(np.random.PCG64([seed, 4242]))
    cells: dict[int, dict[int, list[int]]] = {}
    for i in rng.permutation(len(split)):
        i = int(i)
        L = D.bucket_for(int(split.length[i]), buckets)
        if (max_bucket and L > max_bucket) or split.n_loss(i) == 0:
            continue
        cells.setdefault(L, {}).setdefault(int(split.family[i]), []).append(i)
    out: list[int] = []
    order = {L: sorted(f) for L, f in cells.items()}
    k = 0
    while len(out) < n and any(any(v) for f in cells.values() for v in f.values()):
        for L in sorted(cells):
            fams = order[L]
            f = fams[k % len(fams)]
            if cells[L][f]:
                out.append(cells[L][f].pop())
                if len(out) >= n:
                    break
        k += 1
    return out


@contextlib.contextmanager
def fp32_exact():
    """TF32 off for the probe (the trainer turns it on for training), restored afterwards."""
    m, c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = m, c


@torch.no_grad()
def token_logps(body, w, x: np.ndarray, row: int, pos: np.ndarray, dev, bf16: bool) -> np.ndarray:
    """log p(target) at input positions `pos` of row `row` of x (rows, L + 1)."""
    L = x.shape[1] - 1
    inp = torch.from_numpy(x[:, :L]).to(dev)
    tgt = torch.from_numpy(x[row, 1:][pos]).to(dev)
    ctx = torch.autocast(dev.type, dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
    with ctx:
        h = body(input_ids=inp).last_hidden_state[row]
        hs = h.index_select(0, torch.from_numpy(pos).to(dev))
        out = []
        for c0 in range(0, hs.shape[0], 4096):
            lg = F.linear(hs[c0:c0 + 4096], w).float()
            out.append(torch.log_softmax(lg, -1).gather(1, tgt[c0:c0 + 4096, None])[:, 0])
    return torch.cat(out).double().cpu().numpy()


def run(model, split: D.PackSplit, idxs: list[int], buckets, mb_tokens: int, pad_id: int, vocab: int, dev,
        bf16: bool = False, seed: int = 0, tok_tol: float = 0.05, mean_tol: float = 0.002, content_tol: float = 1e-4,
        log=None) -> dict:
    body, w = model.model, model.model.embed_tokens.weight
    was_training = model.training
    model.eval()
    rng = np.random.Generator(np.random.PCG64([seed, 99]))
    by_bucket: dict[int, list[int]] = {}
    for i in range(len(split)):
        by_bucket.setdefault(D.bucket_for(int(split.length[i]), buckets), []).append(i)
    rows_out, skipped, all_d, content = [], {}, [], []
    t0 = time.time()
    stance = torch.compiler.set_stance("force_eager") if hasattr(torch.compiler, "set_stance") else \
        contextlib.nullcontext()
    with stance, (contextlib.nullcontext() if bf16 else fp32_exact()):
        for i in idxs:
            t, k = split.example(i)
            n = len(t)
            L = D.bucket_for(n, buckets)
            if L in skipped:
                continue
            pos = np.flatnonzero(k[1:])
            try:
                ref = token_logps(body, w, t[None, :], 0, pos, dev, bf16)
                xb = np.full((1, L + 1), pad_id, dtype=np.int64)
                xb[0, :n] = t
                xr = rng.integers(0, vocab, size=(1, L + 1), dtype=np.int64)
                xr[0, :n] = t
                R = D.rows_for(L, mb_tokens)
                r = R // 2
                pool = [j for j in by_bucket[L] if j != i] or [i]
                others = rng.choice(pool, size=max(0, R - 1), replace=len(pool) < R - 1)
                xm = np.full((R, L + 1), pad_id, dtype=np.int64)
                slot = [int(j) for j in others[:r]] + [i] + [int(j) for j in others[r:]]
                for q, j in enumerate(slot):
                    tj, _ = split.example(j)
                    xm[q, :len(tj)] = tj
                var = {"bucket_pad": token_logps(body, w, xb, 0, pos, dev, bf16),
                       "random_pad": token_logps(body, w, xr, 0, pos, dev, bf16),
                       "batch": token_logps(body, w, xm, r, pos, dev, bf16)}
            except torch.cuda.OutOfMemoryError:
                skipped[L] = f"out of memory at bucket {L} ({D.rows_for(L, mb_tokens)} rows x {L})"
                if log:
                    log(f"PAD_PROBE skip bucket {L}: does not fit")
                torch.cuda.empty_cache()
                continue
            cd = np.abs(var["bucket_pad"] - var["random_pad"])
            content.append(cd)
            rec = {"content_max_tok": float(cd.max()) if len(cd) else 0.0, "id": split.ids[i], "family": split.families[int(split.family[i])], "tokens": n, "bucket": L,
                   "loss_tokens": int(len(pos)), "alone_sum": float(-ref.sum()), "batch_rows": R}
            for v, lp in var.items():
                d = np.abs(lp - ref)
                all_d.append(d)
                rec[v] = {"sum": float(-lp.sum()), "abs": float(abs(lp.sum() - ref.sum())),
                          "rel": float(abs(lp.sum() - ref.sum()) / max(1e-12, abs(ref.sum()))),
                          "max_tok": float(d.max()) if len(d) else 0.0}
            rows_out.append(rec)
            if log:
                log("PAD_PROBE_EX " + " ".join(
                    [f"{rec['id']} n={n} L={L} loss_tokens={len(pos)} alone={rec['alone_sum']:.5f} "
                     f"content_max_tok={rec['content_max_tok']:.2e}"] +
                    [f"{v}={rec[v]['sum']:.5f} (abs {rec[v]['abs']:.2e} rel {rec[v]['rel']:.2e} "
                     f"max_tok {rec[v]['max_tok']:.2e})" for v in VARIANTS]))
    if was_training:
        model.train()
    cat = np.concatenate(all_d) if all_d else np.zeros(0)
    agg = {"precision": "bf16" if bf16 else "fp32 (TF32 off)", "examples": len(rows_out),
           "loss_tokens": int(sum(r["loss_tokens"] for r in rows_out)),
           "max_tok": float(cat.max()) if len(cat) else 0.0, "mean_tok": float(cat.mean()) if len(cat) else 0.0,
           "per_variant": {v: {"max_tok": max((r[v]["max_tok"] for r in rows_out), default=0.0),
                               "sum_abs_total": sum(r[v]["abs"] for r in rows_out),
                               "sum_signed_total": sum(r[v]["sum"] - r["alone_sum"] for r in rows_out)}
                           for v in VARIANTS},
           "buckets": sorted({r["bucket"] for r in rows_out}), "skipped_buckets": skipped,
           "families": sorted({r["family"] for r in rows_out}), "seconds": round(time.time() - t0, 1),
           "tok_tol": tok_tol, "mean_tol": mean_tol, "content_tol": content_tol,
           "content_max_tok": float(np.concatenate(content).max()) if content and len(np.concatenate(content)) else 0.0}
    agg["content_pass"] = agg["content_max_tok"] <= content_tol
    agg["numeric_pass"] = agg["max_tok"] <= tok_tol and agg["mean_tok"] <= mean_tol
    agg["pass"] = bool(rows_out) and agg["content_pass"] and agg["numeric_pass"]
    return {**agg, "examples_detail": rows_out}
