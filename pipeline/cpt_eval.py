"""Bits per byte on the held-out Turkish, English, maths and code documents of Step 2 (the object store
`ufakzeka-2/step2/tokenizer/eval/{tr,en,math,code}.jsonl`), the same metric and code path as the tokenizer warm-up
(pipeline/tokenizer/evalbpb.py): each document is scored as [<|endoftext|>] + its tokens, every document token is
predicted, the summed negative log2 probability is divided by the document's UTF-8 bytes. Logits come in chunks
from the last hidden state, so no full-vocabulary tensor is built. Run under bf16 autocast like training."""

from __future__ import annotations

import json
import math
import os

import torch
import torch.nn.functional as F

DOMAINS = ("tr", "en", "math", "code")
MAXLEN = 4096


def load_docs(root: str) -> dict[str, list[str]]:
    return {d: [json.loads(ln)["text"] for ln in open(os.path.join(root, f"{d}.jsonl"), encoding="utf-8")]
            for d in DOMAINS}


def encode_all(tok, docs: dict[str, list[str]], eot: int) -> dict[str, list[list[int]]]:
    return {d: [[eot] + tok(t, add_special_tokens=False)["input_ids"] for t in v] for d, v in docs.items()}


@torch.no_grad()
def nll_sum(body, head, seqs, dev, tok_budget=16384, chunk=2048):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = [0.0] * len(seqs)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and (j - i + 1) * min(len(seqs[order[j]]), MAXLEN) <= max(tok_budget, MAXLEN):
            j += 1
        idx = order[i:j]
        L = max(min(len(seqs[k]), MAXLEN) for k in idx)
        x = torch.zeros((len(idx), L), dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, k in enumerate(idx):
            s = seqs[k][:MAXLEN]
            x[r, :len(s)] = torch.tensor(s)
            m[r, :len(s)] = 1
        x, m = x.to(dev), m.to(dev)
        h = body(input_ids=x, attention_mask=m).last_hidden_state
        tot = torch.zeros(len(idx), dtype=torch.float64, device=dev)
        step_c = max(16, chunk // len(idx))
        for c0 in range(0, L - 1, step_c):
            c1 = min(L - 1, c0 + step_c)
            lg = head(h[:, c0:c1]).float()
            tgt = x[:, c0 + 1:c1 + 1]
            nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(tgt.shape)
            tot += (nll * m[:, c0 + 1:c1 + 1]).sum(1).double()
        for r, k in enumerate(idx):
            out[k] = float(tot[r])
        i = j
    return out


def bpb_all(body, head, seqs_by_dom, docs_by_dom, dev, dtype=torch.bfloat16) -> dict:
    res = {}
    with torch.autocast("cuda", dtype=dtype):
        for d, seqs in seqs_by_dom.items():
            nll = nll_sum(body, head, seqs, dev)
            nb = sum(len(t.encode("utf-8")) for t in docs_by_dom[d])
            ntok = sum(len(s) for s in seqs) - len(seqs)
            res[d] = {"bpb": sum(nll) / math.log(2) / nb, "bytes": nb, "tokens": ntok, "docs": len(seqs)}
    return res


def pack_tail_windows(loader, n: int) -> dict[str, list[list[int]]]:
    """`n` windows per domain from the end of the epoch order: unseen by the run until its last steps."""
    import numpy as np
    out: dict[str, list[list[int]]] = {d: [] for d in DOMAINS}
    perm = loader._permutation() if loader.state.epoch == 0 else np.random.Generator(
        np.random.PCG64([loader.state.seed, 0])).permutation(loader.n_windows)
    for gid in perm[::-1]:
        v = int(np.searchsorted(loader.cum, gid, side="right") - 1)
        d = loader.index["shards"][int(loader.vshard[v])].get("domain")
        if d in out and len(out[d]) < n:
            out[d].append(loader.window(int(gid))[:loader.seq].tolist())
            if all(len(x) >= n for x in out.values()):
                break
    return out


def pack_nats(body, head, wins_by_dom, dev, dtype=torch.bfloat16) -> dict:
    """Mean nats per predicted token on pack windows, per domain."""
    res = {}
    with torch.autocast("cuda", dtype=dtype):
        for d, seqs in wins_by_dom.items():
            if seqs:
                res[d] = sum(nll_sum(body, head, seqs, dev)) / sum(len(s) - 1 for s in seqs)
    return res
