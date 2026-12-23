"""Arm (a) identity check: the same text, tokenised by the pruned tokenizer, fed to the unpruned model (ids mapped
back to the original ids) and to the pruned model. Logits on the kept rows and the log-softmax renormalised over the
kept vocabulary must be identical. fp32 on the GPU. Writes out/logit_check.json."""
import json, gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = "/workspace/tok"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
tk = AutoTokenizer.from_pretrained(f"{ROOT}/out/a")
idmap = {int(k): v for k, v in json.load(open(f"{ROOT}/out/a/idmap.json")).items()}
inv = {v: k for k, v in idmap.items()}
kept_old = torch.tensor([inv[j] for j in range(len(inv))])
eot = tk.convert_tokens_to_ids("<|endoftext|>")
texts = []
for d in ("tr", "en", "math", "code"):
    texts += [json.loads(ln)["text"] for ln in open(f"{ROOT}/eval/{d}.jsonl", encoding="utf-8")][:3]
seqs = [([eot] + tk(t, add_special_tokens=False)["input_ids"])[:512] for t in texts]


def run(path, ids_list):
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).cuda().eval()
    outs = []
    with torch.no_grad():
        for ids in ids_list:
            lg = m(input_ids=torch.tensor([ids]).cuda()).logits[0].float()
            outs.append(lg.cpu())
    del m; gc.collect(); torch.cuda.empty_cache()
    return outs


orig = run(f"{ROOT}/base", [[inv[i] for i in s] for s in seqs])
orig = [o[:, kept_old] for o in orig]
pr = run(f"{ROOT}/out/a", seqs)
res = {"docs": len(seqs), "positions": sum(len(s) for s in seqs), "per_doc": []}
mx_l = mx_lp = 0.0
agree = tot = 0
for a, b in zip(orig, pr):
    dl = (a - b).abs().max().item()
    dlp = (torch.log_softmax(a, -1) - torch.log_softmax(b, -1)).abs().max().item()
    agree += (a.argmax(-1) == b.argmax(-1)).sum().item(); tot += a.shape[0]
    mx_l, mx_lp = max(mx_l, dl), max(mx_lp, dlp)
    res["per_doc"].append({"max_abs_logit_diff": dl, "max_abs_logprob_diff": dlp, "max_abs_logit": a.abs().max().item()})
res.update(max_abs_logit_diff=mx_l, max_abs_renormalised_logprob_diff=mx_lp, argmax_agree=agree, of=tot,
           dtype="float32", tf32=False)
json.dump(res, open(f"{ROOT}/out/logit_check.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "per_doc"}), flush=True)
