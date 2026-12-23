"""Step 2 gate, item 1: text-only checkpoint from Qwen/Qwen3.5-2B-Base, logits checked against the full model.
Runs on the cloud VM under /workspace/gate. Writes text/ (checkpoint), ref.json (greedy references), strip.json."""
import gc, json, os, shutil, time
import torch

ROOT = "/workspace/gate"
for l in open(f"{ROOT}/hub.env"):
    if l.startswith("HF_TOKEN="):
        os.environ["HF_TOKEN"] = l.strip().split("=", 1)[1]
REPO, REV = "Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"
PROMPTS = {"tr": "İstanbul, Türkiye'nin en kalabalık şehridir ve",
           "en": "The theory of general relativity was developed by"}
NEW = 32
OUT = f"{ROOT}/text"
t0 = time.time()

from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

src = snapshot_download(REPO, revision=REV, local_dir=f"{ROOT}/full")
print("downloaded", round(time.time() - t0), "s", flush=True)
tok = AutoTokenizer.from_pretrained(src)
enc = {k: tok(v, return_tensors="pt").input_ids.cuda() for k, v in PROMPTS.items()}


def run(m):
    out = {}
    with torch.no_grad():
        for k, ids in enc.items():
            lg = m(input_ids=ids).logits[0].float().cpu()
            g = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=NEW, do_sample=False)
            out[k] = (lg, g[0, ids.shape[1]:].tolist())
    return out


# full model, fp32 on the GPU
full = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.float32, device_map="cuda").eval()
n_full = sum(p.numel() for p in full.parameters())
n_vis = sum(p.numel() for n, p in full.named_parameters() if ".visual." in n or n.startswith("visual."))
ref_full = run(full)
full_cls = type(full).__name__
del full; gc.collect(); torch.cuda.empty_cache()
print("full done", flush=True)

# remap the safetensors: language model only
cfg = AutoConfig.from_pretrained(src)
files = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
sd, dropped, src_dtypes = {}, {}, set()
for f in files:
    with safe_open(os.path.join(src, f), "pt") as h:
        for k in h.keys():
            if k.startswith("model.language_model."):
                sd["model." + k[len("model.language_model."):]] = h.get_tensor(k)
            elif k == "lm_head.weight":
                sd[k] = h.get_tensor(k)
            else:
                p = k.split(".")[0] + "." + k.split(".")[1]
                dropped[p] = dropped.get(p, 0) + 1
                continue
            src_dtypes.add(str(sd[list(sd)[-1]].dtype))
tie = bool(getattr(cfg, "tie_word_embeddings", False))
if tie and "lm_head.weight" in sd:
    same = torch.equal(sd["lm_head.weight"], sd["model.embed_tokens.weight"])
    print("lm_head present with tied config; equal to embeddings:", same, flush=True)
    if same:
        del sd["lm_head.weight"]
os.makedirs(OUT, exist_ok=True)
save_file(sd, f"{OUT}/model.safetensors", metadata={"format": "pt"})
n_saved = sum(t.numel() for t in sd.values())
del sd; gc.collect()

tc = cfg.text_config
tc.tie_word_embeddings = tie
tc.architectures = ["Qwen3_5ForCausalLM"]
d = tc.to_dict()
d["architectures"] = ["Qwen3_5ForCausalLM"]
d["tie_word_embeddings"] = tie
d["dtype"] = "bfloat16"
with open(f"{OUT}/config.json", "w") as f:
    json.dump(d, f, indent=2, ensure_ascii=False)
for f in os.listdir(src):
    if f.startswith(("tokenizer", "vocab", "merges", "special_tokens", "chat_template", "generation_config")) \
            or f in ("LICENSE",):
        shutil.copy(os.path.join(src, f), OUT)
print("saved", sorted(os.listdir(OUT)), flush=True)

# text-only model from disk, fp32 on the GPU
txt, info = AutoModelForCausalLM.from_pretrained(OUT, dtype=torch.float32, device_map="cuda",
                                                  output_loading_info=True)
txt.eval()
n_txt = sum(p.numel() for p in txt.parameters())
ref_txt = run(txt)
res = {"repo": REPO, "rev": REV, "full_class": full_cls, "text_class": type(txt).__name__,
       "params_full": n_full, "params_vision": n_vis, "params_text_only": n_txt, "params_saved_tensors": n_saved,
       "tie_word_embeddings": tie, "source_dtypes": sorted(src_dtypes), "dropped_key_groups": dropped,
       "missing_keys": list(info.get("missing_keys", [])), "unexpected_keys": list(info.get("unexpected_keys", [])),
       "mismatched_keys": [str(x) for x in info.get("mismatched_keys", [])],
       "vocab": int(txt.config.vocab_size), "hidden": int(txt.config.hidden_size), "layers": int(txt.config.num_hidden_layers),
       "per_prompt": {}}
for k in PROMPTS:
    a, b = ref_full[k][0], ref_txt[k][0]
    res["per_prompt"][k] = {"n_prompt_tokens": int(enc[k].shape[1]),
                            "max_abs_logit_diff": float((a - b).abs().max()),
                            "max_abs_logit": float(a.abs().max()),
                            "argmax_equal": bool(torch.equal(a.argmax(-1), b.argmax(-1))),
                            "greedy_equal": ref_full[k][1] == ref_txt[k][1]}
res["max_abs_logit_diff"] = max(v["max_abs_logit_diff"] for v in res["per_prompt"].values())
ref = {k: {"prompt": PROMPTS[k], "prompt_ids": enc[k][0].tolist(), "greedy_ids": ref_txt[k][1],
           "greedy_text": tok.decode(ref_txt[k][1])} for k in PROMPTS}
json.dump(ref, open(f"{ROOT}/ref.json", "w"), ensure_ascii=False, indent=1)
res["seconds"] = round(time.time() - t0)
json.dump(res, open(f"{ROOT}/strip.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False)[:3000], flush=True)
shutil.rmtree(f"{ROOT}/full")  # the downloaded full repo (own scratch on this VM)
