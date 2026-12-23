"""Bits per byte under the stock Qwen3.5-2B text model on the first 511 tokens of a 20k T1/T2 subsample (equal per
source group, seed 0). Writes bpb.parquet (file, rg, idx, group, tier, ntok, nbytes512, bpb) and bpb_meta.json."""
import json, math, os, sys, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

os.chdir("/workspace/filt")
N, L = int(os.environ.get("BPB_N", 20000)), 511
dev = "cuda"


def log(*a):
    with open("progress.log", "a") as f:
        f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")


df = pd.read_parquet("feats.parquet", columns=["file", "rg", "idx", "group", "tier", "nwords"])
df = df[df.tier.isin(["T1", "T2"]) & (df.nwords >= 50)]
groups = sorted(df.group.unique())
pick = pd.concat([g.sample(min(len(g), N // len(groups)), random_state=0) for _, g in df.groupby("group")])
texts = []
for (fn, rg), g in pick.groupby(["file", "rg"], sort=False):
    t = pq.ParquetFile("data/" + fn).read_row_group(int(rg), columns=["text"]).column(0).to_pylist()
    texts += [(i, t[int(r.idx)]) for i, r in zip(g.index, g.itertuples())]
order = [i for i, _ in texts]
pick = pick.loc[order].reset_index(drop=True)
texts = [t for _, t in texts]

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained("base")
eot = tok.convert_tokens_to_ids("<|endoftext|>")
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
model = AutoModelForCausalLM.from_pretrained("base", dtype=dtype).to(dev).eval()
log("BPB_MODEL", dtype, len(texts))
seqs, nbytes = [], []
for t in texts:
    ids = tok(t[:6000], add_special_tokens=False)["input_ids"][:L]
    seqs.append([eot] + ids)
    nbytes.append(len(tok.decode(ids).encode("utf-8")))


@torch.no_grad()
def nll(batch):
    Lb = max(len(s) for s in batch)
    x = torch.zeros((len(batch), Lb), dtype=torch.long)
    m = torch.zeros((len(batch), Lb), dtype=torch.long)
    for r, s in enumerate(batch):
        x[r, :len(s)] = torch.tensor(s); m[r, :len(s)] = 1
    x, m = x.to(dev), m.to(dev)
    h = model.model(input_ids=x, attention_mask=m).last_hidden_state
    tot = torch.zeros(len(batch), dtype=torch.float64, device=dev)
    for c0 in range(0, Lb - 1, 128):
        c1 = min(Lb - 1, c0 + 128)
        lg = model.lm_head(h[:, c0:c1]).float()
        tgt = x[:, c0 + 1:c1 + 1]
        v = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(tgt.shape)
        tot += (v * m[:, c0 + 1:c1 + 1]).sum(1).double()
    return tot.cpu().numpy()


B = 16
out = np.zeros(len(seqs))
t0 = time.time()
srt = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
for k in range(0, len(srt), B):
    idx = srt[k:k + B]
    out[idx] = nll([seqs[i] for i in idx])
    if k < B * 5 and np.isnan(out[idx]).any() and dtype == torch.float16:
        log("BPB_FP16_NAN, switching to fp32")
        dtype = torch.float32
        model = model.float()
        out[idx] = nll([seqs[i] for i in idx])
    if k % (B * 250) == 0:
        log("BPB", k, len(srt), f"{time.time() - t0:.0f}s")
ntok = np.array([len(s) - 1 for s in seqs])
pick["ntok"], pick["nbytes512"] = ntok, nbytes
pick["bpb"] = out / math.log(2) / np.maximum(np.array(nbytes), 1)
pick.to_parquet("bpb.parquet")
el = time.time() - t0
json.dump({"docs": len(seqs), "tokens": int(ntok.sum()), "seconds": el, "tok_per_s": float(ntok.sum() / el),
           "dtype": str(dtype), "gpu": torch.cuda.get_device_name(), "nan": int(np.isnan(out).sum())},
          open("bpb_meta.json", "w"), indent=1)
log("BPB_DONE", f"{el:.0f}s", int(ntok.sum()))
