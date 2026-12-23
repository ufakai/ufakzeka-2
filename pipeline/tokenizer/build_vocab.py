"""Build the two 65,536-token vocabularies from the Qwen3.5 tokenizer and their initial checkpoints.

(a) pure prune: rank regular tokens by domain-weighted relative frequency on the samples (TR 0.6, EN 0.2, maths 0.1,
    code 0.1), take them greedily with their merge ancestors (closure), all 256 byte tokens always kept, every added
    (special) token kept. Kept merges = original merges whose two parts and result are kept, original order.
(b) the same ranking cut 20,000 tokens shorter, plus 20,000 new merges learned on clean Turkish (T1) on top of the
    kept vocabulary (appended after the kept merges). New rows: a copy of the original row when the new string is an
    original Qwen3.5 token, else the mean of the original rows of its original-tokenizer pieces.
Writes out/{a,b}/ (tokenizer.json, tokenizer_config.json, vocab.json, merges.txt, config.json, model.safetensors,
LICENSE, idmap.json) and out/vocab_report.json.
"""
import collections, gzip, heapq, json, os, shutil, sys, time
from multiprocessing import Pool

ROOT = "/workspace/tok"
os.chdir(ROOT)
TOTAL, NEW = 65536, 20000
W = {"tr": 0.6, "en": 0.2, "math": 0.1, "code": 0.1}
t00 = time.time()
rep = {"weights": W, "total": TOTAL}


def log(*a):
    print(f"[{time.time() - t00:7.0f}s]", *a, flush=True)


from tokenizers import Tokenizer  # noqa: E402
from tokenizers.models import BPE  # noqa: E402

tj = json.load(open("base/tokenizer.json"))
M = tj["model"]
vocab = M["vocab"]                       # str -> id (regular)
id2s = {i: s for s, i in vocab.items()}
merges_raw = M["merges"]
merges = [tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1)) for m in merges_raw]
merge_fmt_list = isinstance(merges_raw[0], list)
# every added token: tokenizer.json lists 22, tokenizer_config.json 33 (think, tool_response, audio, tts); the union
tc0 = json.load(open("base/tokenizer_config.json"))
_tj_added = {a["id"]: a for a in tj["added_tokens"]}
added = []
for k, v in sorted(tc0["added_tokens_decoder"].items(), key=lambda kv: int(kv[0])):
    a = dict(_tj_added.get(int(k), {}))
    a.update({"id": int(k), "content": v["content"], "single_word": v.get("single_word", False),
              "lstrip": v.get("lstrip", False), "rstrip": v.get("rstrip", False),
              "normalized": v.get("normalized", False), "special": v.get("special", True)})
    added.append(a)
assert set(_tj_added) <= {a["id"] for a in added}
n_added = len(added)
n_reg = len(vocab)
assert all(a["id"] >= n_reg for a in added), "added tokens are expected after the regular vocabulary"
rep.update(orig_regular=n_reg, orig_merges=len(merges), added_tokens=n_added,
           added_list=[a["content"] for a in added])

# byte alphabet (GPT-2 bytes_to_unicode)
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b); cs.append(256 + n); n += 1
BYTE_CHARS = [chr(c) for c in cs]
BYTE_DEC = dict(zip(BYTE_CHARS, bs))
byte_ids = [vocab[c] for c in BYTE_CHARS]
assert len(set(byte_ids)) == 256

# parent pairs: the merge that produces each token
parent = {}
for l, r in merges:
    s = l + r
    if s in vocab and vocab[s] not in parent:
        parent[vocab[s]] = (vocab[l], vocab[r])
unreach = [i for i in range(n_reg) if i not in parent and i not in set(byte_ids)]
rep["orig_unreachable_regular"] = len(unreach)

# ---------------- counts on the frequency samples (original tokenizer, no specials)
tok0 = Tokenizer.from_file("base/tokenizer.json")
import numpy as np  # noqa: E402

counts, ntok = {}, {}
for d in W:
    c = np.zeros(n_reg + n_added + 8, dtype=np.int64)
    nb = nt = 0
    with gzip.open(f"data/freq_{d}.txt.gz", "rt", encoding="utf-8") as f:
        batch = []
        for ln in f:
            batch.append(ln.rstrip("\n").replace("\\n", "\n").replace("\\\\", "\\"))
            if len(batch) == 2000:
                for e in tok0.encode_batch(batch, add_special_tokens=False):
                    np.add.at(c, e.ids, 1); nt += len(e.ids)
                nb += sum(len(x.encode()) for x in batch); batch = []
        if batch:
            for e in tok0.encode_batch(batch, add_special_tokens=False):
                np.add.at(c, e.ids, 1); nt += len(e.ids)
            nb += sum(len(x.encode()) for x in batch)
    counts[d], ntok[d] = c[:n_reg], nt
    log("counted", d, nb, "bytes", nt, "tokens", int((c[:n_reg] > 0).sum()), "distinct")
    rep.setdefault("sample", {})[d] = {"bytes": nb, "tokens": nt, "distinct_tokens": int((c[:n_reg] > 0).sum())}
np.savez_compressed("out_counts.npz", **{d: counts[d] for d in W})

score = sum(W[d] * counts[d] / max(ntok[d], 1) for d in W)
order = sorted(range(n_reg), key=lambda i: (-score[i], i))


def select(budget):
    kept = set(byte_ids)
    for t in order:
        if len(kept) >= budget:
            break
        if t in kept or (t not in parent):
            continue
        clos, stack = [], [t]
        while stack:
            x = stack.pop()
            if x in kept or x in clos:
                continue
            clos.append(x)
            if x in parent:
                stack.extend(parent[x])
        if len(kept) + len(clos) <= budget:
            kept.update(clos)
    assert len(kept) == budget, (len(kept), budget)
    # validity: every kept non-byte token's producing merge has both parts kept
    for x in kept:
        if x not in set(byte_ids):
            assert parent[x][0] in kept and parent[x][1] in kept
    return kept


def coverage(kept):
    m = np.zeros(n_reg, dtype=bool); m[list(kept)] = True
    return {d: round(float(counts[d][m].sum() / max(counts[d].sum(), 1)), 6) for d in W}


def classify(kept):
    import unicodedata
    out = collections.Counter()
    bset = set(byte_ids)
    for x in kept:
        if x in bset:
            out["byte"] += 1; continue
        try:
            s = bytes(BYTE_DEC[ch] for ch in id2s[x]).decode("utf-8")
        except (UnicodeDecodeError, KeyError):
            out["partial_utf8"] += 1; continue
        core = s.strip()
        if not core:
            out["whitespace"] += 1
        elif core.isdigit():
            out["digits"] += 1
        elif all("LATIN" in unicodedata.name(ch, "") for ch in core if ch.isalpha()) and any(ch.isalpha() for ch in core):
            out["latin_word_piece"] += 1
        elif any(ch.isalpha() for ch in core):
            out["other_script"] += 1
        else:
            out["punct_symbol"] += 1
    return dict(out)


n_special = n_added
budget_a = TOTAL - n_special
budget_b = TOTAL - n_special - NEW
kept_a = select(budget_a)
kept_b = select(budget_b)
log("selected", len(kept_a), len(kept_b))
rep["a"] = {"regular_kept": len(kept_a), "coverage_of_orig_tokens": coverage(kept_a), "classes": classify(kept_a)}
rep["b"] = {"regular_kept_old": len(kept_b), "coverage_of_orig_tokens": coverage(kept_b), "classes": classify(kept_b)}
rep["a"]["min_score_kept"] = float(min(score[i] for i in kept_a if i not in set(byte_ids)))


def kept_merges(kept):
    ks = {id2s[i] for i in kept}
    return [(l, r) for l, r in merges if l in ks and r in ks and (l + r) in ks]


# ---------------- (b) new Turkish merges
def bpe_model(kept, mlist):
    ks = sorted(kept)
    v = {id2s[i]: j for j, i in enumerate(ks)}
    return BPE(vocab=v, merges=mlist, ignore_merges=M.get("ignore_merges", False), fuse_unk=False,
               byte_fallback=False, dropout=None, unk_token=None)


pre = tok0.pre_tokenizer
norm = tok0.normalizer


def words_of(lines):
    c = collections.Counter()
    for ln in lines:
        t = ln.rstrip("\n").replace("\\n", "\n").replace("\\\\", "\\")
        if norm is not None:
            t = norm.normalize_str(t)
        c.update(w for w, _ in pre.pre_tokenize_str(t))
    return c


def chunks():
    with gzip.open("data/bpe_tr.txt.gz", "rt", encoding="utf-8") as f:
        buf = []
        for ln in f:
            buf.append(ln)
            if len(buf) == 5000:
                yield buf; buf = []
        if buf:
            yield buf


log("pre-tokenising the Turkish merge text")
wc = collections.Counter()
with Pool(os.cpu_count()) as p:
    for c in p.imap_unordered(words_of, chunks(), chunksize=1):
        wc.update(c)
n_occ = sum(wc.values())
MINF = 2
items = [(w, f) for w, f in wc.items() if f >= MINF]
rep["b"]["merge_text"] = {"pretokens": n_occ, "types": len(wc), "types_used": len(items), "min_freq": MINF,
                          "occurrence_share_used": round(sum(f for _, f in items) / n_occ, 6)}
del wc
log("word types", len(items))

mb_k = kept_merges(kept_b)
bm = bpe_model(kept_b, mb_k)
sym2str = [id2s[i] for i in sorted(kept_b)]
str2sym = {s: j for j, s in enumerate(sym2str)}
words, freqs = [], []
for w, f in items:
    words.append([str2sym[t.value] for t in bm.tokenize(w)])
    freqs.append(f)
log("segmented")

pair_cnt = collections.defaultdict(int)
where = collections.defaultdict(set)
for wi, w in enumerate(words):
    f = freqs[wi]
    for a, b in zip(w, w[1:]):
        pair_cnt[(a, b)] += f
        where[(a, b)].add(wi)
heap = [(-c, p) for p, c in pair_cnt.items()]
heapq.heapify(heap)
existing = set(vocab.keys()) & set(sym2str)   # strings already in the kept vocabulary
existing |= {a["content"] for a in added}
new_merges, new_counts, skipped = [], [], 0
while len(new_merges) < NEW and heap:
    negc, p = heapq.heappop(heap)
    c = pair_cnt.get(p, 0)
    if c <= 0:
        continue
    if c != -negc:
        heapq.heappush(heap, (-c, p)); continue
    s = sym2str[p[0]] + sym2str[p[1]]
    if s in existing:
        skipped += 1; continue
    new = len(sym2str); sym2str.append(s); existing.add(s)
    new_merges.append(p); new_counts.append(c)
    a0, b0 = p
    for wi in list(where.pop(p, ())):
        w = words[wi]; f = freqs[wi]
        if len(w) < 2:
            continue
        hit = False
        for i in range(len(w) - 1):
            if w[i] == a0 and w[i + 1] == b0:
                hit = True; break
        if not hit:
            continue
        for x, y in zip(w, w[1:]):
            pair_cnt[(x, y)] -= f
        nw, i = [], 0
        while i < len(w):
            if i < len(w) - 1 and w[i] == a0 and w[i + 1] == b0:
                nw.append(new); i += 2
            else:
                nw.append(w[i]); i += 1
        words[wi] = nw
        for x, y in zip(nw, nw[1:]):
            pair_cnt[(x, y)] += f
            where[(x, y)].add(wi)
            if x == new or y == new:
                heapq.heappush(heap, (-pair_cnt[(x, y)], (x, y)))
    pair_cnt.pop(p, None)
    if len(new_merges) % 2000 == 0:
        log("merges", len(new_merges), "last count", c, repr(s))
assert len(new_merges) == NEW, len(new_merges)
new_strs = sym2str[len(kept_b):]
rep["b"]["new_merges"] = len(new_merges)
rep["b"]["skipped_pairs_already_in_vocab"] = skipped
rep["b"]["new_merge_count_first_last"] = [new_counts[0], new_counts[-1]]
rep["b"]["new_tokens_that_are_removed_original_tokens"] = sum(1 for s in new_strs if s in vocab)
log("learned", len(new_merges))

# ---------------- write both
import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

sd = load_file("base/model.safetensors")
emb_key = [k for k in sd if k.endswith("embed_tokens.weight")]
assert len(emb_key) == 1, emb_key
emb_key = emb_key[0]
assert not any(k.endswith("lm_head.weight") for k in sd), "tied model expected without an lm_head tensor"
E = sd[emb_key]
rep["orig_embedding_rows"] = int(E.shape[0])
full_bpe = Tokenizer.from_file("base/tokenizer.json").model


def unbyte(s):
    return bytes(BYTE_DEC[ch] for ch in s)


def write(arm, kept, extra_strs, extra_merges_str):
    out = f"out/{arm}"
    os.makedirs(out, exist_ok=True)
    reg_old = sorted(kept)
    new_vocab = {id2s[i]: j for j, i in enumerate(reg_old)}
    for s in extra_strs:
        new_vocab[s] = len(new_vocab)
    n_reg_new = len(new_vocab)
    idmap = {i: j for j, i in enumerate(reg_old)}
    for a in added:
        idmap[a["id"]] = n_reg_new + added.index(a)
    assert n_reg_new + n_added == TOTAL
    km = kept_merges(kept) + extra_merges_str
    t2 = json.loads(json.dumps(tj))
    t2["model"]["vocab"] = new_vocab
    t2["model"]["merges"] = [list(m) for m in km] if merge_fmt_list else [f"{l} {r}" for l, r in km]
    t2["added_tokens"] = [dict(a, id=idmap[a["id"]]) for a in added]
    json.dump(t2, open(f"{out}/tokenizer.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(new_vocab, open(f"{out}/vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
    with open(f"{out}/merges.txt", "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
        for l, r in km:
            f.write(f"{l} {r}\n")
    tc = json.load(open("base/tokenizer_config.json"))
    if "added_tokens_decoder" in tc:
        tc["added_tokens_decoder"] = {str(idmap[int(k)]): v for k, v in tc["added_tokens_decoder"].items()}
    json.dump(tc, open(f"{out}/tokenizer_config.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    cfg = json.load(open("base/config.json"))

    def remap(o):
        if isinstance(o, dict):
            for k, v in list(o.items()):
                if k == "vocab_size":
                    o[k] = TOTAL
                elif k.endswith("token_id") or k.endswith("token_ids"):
                    if isinstance(v, int):
                        o[k] = idmap[v] if v in idmap else v
                    elif isinstance(v, list):
                        o[k] = [idmap.get(x, x) for x in v]
                else:
                    remap(v)
    remap(cfg)
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=2)
    shutil.copy("base/LICENSE", f"{out}/LICENSE")
    # embedding rows
    rows = torch.empty((TOTAL, E.shape[1]), dtype=E.dtype)
    rows[: len(reg_old)] = E[reg_old]
    init = {"copied_original_row": 0, "mean_of_original_pieces": 0, "pieces_hist": collections.Counter()}
    for k, s in enumerate(extra_strs):
        j = len(reg_old) + k
        if s in vocab:
            rows[j] = E[vocab[s]]; init["copied_original_row"] += 1
        else:
            ids = [vocab[t.value] for t in full_bpe.tokenize(s)]
            rows[j] = E[ids].float().mean(0).to(E.dtype); init["mean_of_original_pieces"] += 1
            init["pieces_hist"][len(ids)] += 1
    for a in added:
        rows[idmap[a["id"]]] = E[a["id"]]
    sd2 = dict(sd)
    sd2[emb_key] = rows.contiguous()
    save_file(sd2, f"{out}/model.safetensors", metadata={"format": "pt"})
    json.dump({str(k): v for k, v in idmap.items()}, open(f"{out}/idmap.json", "w"))
    init["pieces_hist"] = dict(init["pieces_hist"])
    return idmap, init


idmap_a, _ = write("a", kept_a, [], [])
ks_b = sorted(kept_b)
new_m_str = [(sym2str[a], sym2str[b]) for a, b in new_merges]
idmap_b, init_b = write("b", kept_b, new_strs, new_m_str)
rep["b"]["init"] = init_b
rep["b"]["sample_new_tokens"] = [unbyte(s).decode("utf-8", "replace") for s in new_strs[:60]] + ["..."] + \
    [unbyte(s).decode("utf-8", "replace") for s in new_strs[-30:]]
rep["special_tokens_kept"] = {arm: all(Tokenizer.from_file(f"out/{arm}/tokenizer.json").token_to_id(a["content"])
                                       == im[a["id"]] for a in added) for arm, im in (("a", idmap_a), ("b", idmap_b))}

# ---------------- validation: load with transformers, round trips, ids in range, unseen scripts
from transformers import AutoTokenizer  # noqa: E402

probe = ["Türkiye'nin başkenti Ankara'dır; İstanbul ise en kalabalık şehridir. ığüşöçİĞÜŞÖÇ",
         "def f(x):\n    return {'a': [1, 2, 3]}  # yorum\n", "∫_0^1 x^2 dx = 1/3, e^{iπ}+1=0",
         "中文测试，日本語のテスト、한국어 테스트", "مرحبا بالعالم", "emoji 🙂🚀 and ​ zero width", "\t\n  \r\n"]
for d in W:
    probe += [json.loads(ln)["text"] for ln in open(f"eval/{d}.jsonl")][:50]
val = {}
for arm in ("a", "b"):
    tk = AutoTokenizer.from_pretrained(f"out/{arm}")
    ok = bad = 0
    mx = 0
    for s in probe:
        ids = tk(s, add_special_tokens=False)["input_ids"]
        mx = max([mx] + ids)
        if tk.decode(ids) == s:
            ok += 1
        else:
            bad += 1
    sp_ok = all(tk.convert_tokens_to_ids(a["content"]) == (idmap_a if arm == "a" else idmap_b)[a["id"]] for a in added)
    chat = tk.apply_chat_template([{"role": "user", "content": "Merhaba"}], tokenize=True, add_generation_prompt=True)
    chat = chat["input_ids"] if isinstance(chat, dict) else chat
    val[arm] = {"len": len(tk), "roundtrip_ok": ok, "roundtrip_bad": bad, "max_id": mx, "specials_ok": sp_ok,
                "chat_template_ids_max": max(chat)}
rep["validation"] = val
json.dump(rep, open("out/vocab_report.json", "w"), ensure_ascii=False, indent=1)
log("BUILD_DONE", json.dumps(val))
