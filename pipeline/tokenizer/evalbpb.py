"""Bits per byte on the held-out documents, the fair cross-tokenizer metric: each document is scored as
[<|endoftext|>] + its tokens, every document token is predicted, the summed negative log2 probability is divided
by the document's UTF-8 bytes. Logits are computed in chunks from the last hidden state (no full-vocabulary tensor).
Documents are the same text for every tokenizer (eval/*.jsonl, truncated at a word or line boundary at prep)."""
import json, math
import torch
import torch.nn.functional as F

DOMAINS = ("tr", "en", "math", "code")
MAXLEN = 4096


def load_docs(root="/workspace/tok"):
    return {d: [json.loads(ln)["text"] for ln in open(f"{root}/eval/{d}.jsonl", encoding="utf-8")] for d in DOMAINS}


def encode(tok, docs, eot):
    return [[eot] + tok(d, add_special_tokens=False)["input_ids"] for d in docs]


@torch.no_grad()
def nll_sum(model, seqs, tok_budget=16384, chunk=2048):
    """Sum of next-token NLL (nats) over every position after the first, per sequence."""
    dev = next(model.parameters()).device
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = [0.0] * len(seqs)
    i = 0
    body, head = model.model, model.lm_head
    while i < len(order):
        L = min(len(seqs[order[i]]), MAXLEN)
        j = i
        while j < len(order) and (j - i + 1) * min(len(seqs[order[j]]), MAXLEN) <= max(tok_budget, MAXLEN):
            j += 1
        idx = order[i:j]
        L = max(min(len(seqs[k]), MAXLEN) for k in idx)
        x = torch.zeros((len(idx), L), dtype=torch.long)
        m = torch.zeros((len(idx), L), dtype=torch.long)
        for r, k in enumerate(idx):
            s = seqs[k][:MAXLEN]
            x[r, : len(s)] = torch.tensor(s)
            m[r, : len(s)] = 1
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


def bpb_all(model, tok, docs_by_dom, eot, cache=None):
    res = {}
    for d, docs in docs_by_dom.items():
        seqs = cache[d] if cache and d in cache else encode(tok, docs, eot)
        n = [len(s) for s in seqs]
        assert max(n) <= MAXLEN, (d, max(n))
        nll = nll_sum(model, seqs)
        nb = sum(len(t.encode("utf-8")) for t in docs)
        ntok = sum(n) - len(n)
        res[d] = {"bpb": sum(nll) / math.log(2) / nb, "bytes": nb, "tokens": ntok, "docs": len(docs),
                  "bytes_per_token": nb / ntok}
    return res
