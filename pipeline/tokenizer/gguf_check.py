"""Q4_0 files of arms (a) and (b): size, tensor types of the embedding, greedy generation with llama-completion on the
runtime gate's two prompts. Writes out/gguf.json."""
import json, os, subprocess, sys
sys.path.insert(0, "/workspace/tok/llama.cpp/gguf-py")
import gguf
B = "/workspace/tok/llama.cpp/build/bin"
P = {"tr": "İstanbul, Türkiye'nin en kalabalık şehridir ve", "en": "The theory of general relativity was developed by"}
out = {}
for arm in ("a", "b"):
    p = f"/workspace/tok/gguf/ufakzeka2-tok-{arm}-q4_0.gguf"
    if not os.path.exists(p):
        continue
    r = gguf.GGUFReader(p)
    types = {}
    for t in r.tensors:
        if t.name in ("token_embd.weight", "output.weight"):
            types[t.name] = {"type": t.tensor_type.name, "shape": [int(x) for x in t.shape], "bytes": int(t.n_bytes)}
    nv = len(r.fields["tokenizer.ggml.tokens"].data)
    o = {"bytes": os.path.getsize(p), "MB": os.path.getsize(p) / 1e6, "n_vocab": nv, "tensors": types, "gen": {}}
    for k, pr in P.items():
        cmd = [f"{B}/llama-completion", "-m", p, "-p", pr, "-n", "32", "--temp", "0", "--top-k", "1", "-s", "0",
               "-t", str(os.cpu_count()), "-c", "512", "-no-cnv", "--no-warmup"]
        q = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)
        txt = q.stdout.split(pr, 1)[1] if pr in q.stdout else q.stdout
        o["gen"][k] = {"rc": q.returncode, "text": txt.replace("[end of text]", "").strip("\n")[:400],
                       "err": q.stderr[-400:] if q.returncode else ""}
    out[arm] = o
json.dump(out, open("/workspace/tok/out/gguf.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False)[:3000])
