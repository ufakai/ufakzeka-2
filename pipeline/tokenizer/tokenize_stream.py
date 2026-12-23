"""Tokenise the warm-up document stream (data/stream.parquet, fixed order) for one arm: each document's tokens then
<|endoftext|>, concatenated, uint16 (vocabulary 65,536). Writes out/stream_<arm>.bin and its doc/byte index.
Usage: python tokenize_stream.py ARM [MAX_TOKENS]"""
import json, sys
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = "/workspace/tok"
arm = sys.argv[1]
cap = int(float(sys.argv[2])) if len(sys.argv) > 2 else 1 << 62
tk = Tokenizer.from_file(f"{ROOT}/out/{arm}/tokenizer.json")
eot = tk.token_to_id("<|endoftext|>")
f = pq.ParquetFile(f"{ROOT}/data/stream.parquet")
out = open(f"{ROOT}/out/stream_{arm}.bin", "wb")
n = docs = 0
dom_tok, dom_bytes, cum = {}, {}, []
done = False
for rg in range(f.num_row_groups):
    t = f.read_row_group(rg).to_pydict()
    for k in range(0, len(t["text"]), 4000):
        texts, doms = t["text"][k:k + 4000], t["domain"][k:k + 4000]
        for e, d, x in zip(tk.encode_batch(texts, add_special_tokens=False), doms, texts):
            ids = e.ids + [eot]
            out.write(np.asarray(ids, dtype=np.uint16).tobytes())
            n += len(ids); docs += 1
            dom_tok[d] = dom_tok.get(d, 0) + len(ids)
            dom_bytes[d] = dom_bytes.get(d, 0) + len(x.encode("utf-8"))
            if docs % 1000 == 0:
                cum.append([n, docs, sum(dom_bytes.values())])
            if n >= cap:
                done = True; break
        if done:
            break
    if done:
        break
out.close()
cum.append([n, docs, sum(dom_bytes.values())])
json.dump({"arm": arm, "tokens": n, "docs": docs, "domain_tokens": dom_tok, "domain_bytes": dom_bytes,
           "cum_tokens_docs_bytes_every_1000_docs": cum}, open(f"{ROOT}/out/stream_{arm}.json", "w"))
print(arm, n, docs, dom_tok, flush=True)
