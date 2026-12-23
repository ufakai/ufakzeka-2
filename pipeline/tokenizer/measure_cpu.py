"""No-training tokenizer measures on the held-out documents: tokens per whitespace word (TR, EN; all four domains
reported), bytes per token, for the original Qwen3.5 tokenizer and arms (a) and (b). Writes out/measure_tok.json."""
import json
from transformers import AutoTokenizer

ROOT = "/workspace/tok"
docs = {d: [json.loads(ln)["text"] for ln in open(f"{ROOT}/eval/{d}.jsonl", encoding="utf-8")]
        for d in ("tr", "en", "math", "code")}
res = {}
for name, path in (("orig", f"{ROOT}/base"), ("a", f"{ROOT}/out/a"), ("b", f"{ROOT}/out/b")):
    tk = AutoTokenizer.from_pretrained(path)
    res[name] = {"len_tokenizer": len(tk)}
    for d, ds in docs.items():
        enc = tk(ds, add_special_tokens=False)["input_ids"]
        nt = sum(len(e) for e in enc)
        nw = sum(len(t.split()) for t in ds)
        nb = sum(len(t.encode("utf-8")) for t in ds)
        rt = sum(tk.decode(e) == t for e, t in zip(enc, ds))
        res[name][d] = {"tokens": nt, "words": nw, "bytes": nb, "tokens_per_word": nt / nw,
                        "bytes_per_token": nb / nt, "roundtrip_exact_docs": rt, "docs": len(ds)}
json.dump(res, open(f"{ROOT}/out/measure_tok.json", "w"), indent=1)
for name in res:
    print(name, {d: (round(v["tokens_per_word"], 4), round(v["bytes_per_token"], 4)) for d, v in res[name].items()
                 if isinstance(v, dict)}, flush=True)
