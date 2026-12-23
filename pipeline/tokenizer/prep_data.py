"""Step 2 tokenizer data on the build VM. Turkish from the Stage 1 single-pass outputs on the object store (tier T1 rows when the
file labels tiers), English, maths and code from openly licensed hub datasets (pinned revisions). Writes:
  data/freq_{tr,en,math,code}.txt.gz   frequency samples (one doc per line, newlines escaped)
  data/bpe_tr.txt.gz                   clean Turkish for the new merges
  data/stream.parquet                  warm-up document stream (domain, text), fixed order, seed 0
  eval/{tr,en,math,code}.jsonl         held-out documents (truncated at a word or line boundary)
  data/sources.json                    what was read, revisions, counts
"""
import gzip, json, os, random, re, sys
import pyarrow.parquet as pq

ROOT = "/workspace/tok"
os.chdir(ROOT)
for ln in open("hub.env"):
    if ln.startswith("HF_TOKEN="):
        os.environ["HF_TOKEN"] = ln.strip().split("=", 1)[1]
sys.path.insert(0, ROOT)
import store  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

api = HfApi()
rng = random.Random(0)
os.makedirs("eval", exist_ok=True)
os.makedirs("data", exist_ok=True)
src = {"datasets": {}}

MB = 1 << 20
FREQ = {"tr": 300 * MB, "en": 150 * MB, "math": 80 * MB, "code": 80 * MB}
BPE_TR = 500 * MB
# warm-up stream byte targets: about 320M (b) tokens at TR 70 / EN 12 / maths 9 / code 9 percent of tokens
STREAM = {"tr": 950 * MB, "en": 170 * MB, "math": 110 * MB, "code": 110 * MB}
N_EVAL = {"tr": 600, "en": 300, "math": 300, "code": 300}
MAXC, MINC = 4000, 300


def trunc(t, code=False):
    if len(t) <= MAXC:
        return t
    cut = t.rfind("\n" if code else " ", 0, MAXC)
    return t[:cut if cut > MAXC // 2 else MAXC]


# ---------------- Turkish (the object store, stage1 outputs)
TR_FILES = [
    "ufakzeka-2/stage1/s2-sp-hplt3/stage1/hplt3_tur/6689a37751336f4581f7_hplt3_tur_10_1.jsonl.zst.parquet",
    "ufakzeka-2/stage1/s2-sp-fw2/stage1/fw2_tur/081e32e2ce4b73838cab_fw2_tur_data_tur_Latn_train_003_00006.parquet.parquet",
    "ufakzeka-2/stage1/s2-sp-fw2/stage1/fw2_tur/e9682db5544125bcda6c_fw2_tur_data_tur_Latn_train_003_00004.parquet.parquet",
]


def tr_docs(path, rgs):
    f = pq.ParquetFile(path)
    cols = [c for c in ("text", "tier") if c in f.schema_arrow.names]
    for rg in rgs:
        t = f.read_row_group(rg, columns=cols).to_pydict()
        tiers = t.get("tier") or [None] * len(t["text"])
        for x, tier in zip(t["text"], tiers):
            if x and (tier is None or tier == "T1"):
                yield x


tr_eval, tr_train = [], []
tier_counts = {}
for key in TR_FILES:
    loc = "data/" + key.rsplit("/", 1)[1]
    if not os.path.exists(loc):
        store.get(key, loc)
    f = pq.ParquetFile(loc)
    n = f.num_row_groups
    if "tier" in f.schema_arrow.names:
        for rg in range(n):
            for v in f.read_row_group(rg, columns=["tier"]).column(0).to_pylist():
                tier_counts[str(v)] = tier_counts.get(str(v), 0) + 1
    # last row group of each file is held out for evaluation
    ev = [trunc(x) for x in tr_docs(loc, [n - 1]) if len(x) >= MINC]
    rng.shuffle(ev)
    tr_eval += ev[: N_EVAL["tr"] // len(TR_FILES) + 1]
    tr_train.append((loc, list(range(n - 1))))
    src["datasets"][key] = {"row_groups": n, "rows": f.metadata.num_rows, "eval_row_group": n - 1}
src["tr_tier_counts"] = tier_counts


def tr_iter():
    its = [tr_docs(loc, rgs) for loc, rgs in tr_train]
    while its:  # round robin over the files
        for it in list(its):
            try:
                yield next(it)
            except StopIteration:
                its.remove(it)


# ---------------- hub datasets
HUB = {
    "en": ("mlfoundations/dclm-baseline-1.0", "global-shard_01_of_10/local-shard_0_of_10", "CC-BY-4.0"),
    "math": ("tokyotech-llm/swallow-math-v2", ["stage3-textbook", "stage3-qa"], "Apache-2.0"),
    "code": ("codeparrot/github-code-clean", "data", "rows with licence MIT or Apache-2.0 only"),
}


def files(repo, path, rev):
    out = [x.path for x in api.list_repo_tree(repo, path_in_repo=path, repo_type="dataset", revision=rev)
           if hasattr(x, "size") and not x.path.endswith("/")]
    return sorted(out)


def read_file(repo, fn, rev):
    p = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir="data/hub")
    if fn.endswith(".jsonl.zst") or fn.endswith(".json.zst"):
        import io, zstandard
        with open(p, "rb") as fh:
            for ln in io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8"):
                yield json.loads(ln)
    elif fn.endswith(".parquet"):
        f = pq.ParquetFile(p)
        for rg in range(f.num_row_groups):
            yield from f.read_row_group(rg).to_pylist()
    elif fn.endswith(".jsonl") or fn.endswith(".json"):
        for ln in open(p, encoding="utf-8"):
            yield json.loads(ln)


def hub_iter(dom):
    repo, path, lic = HUB[dom]
    rev = api.dataset_info(repo).sha
    paths = path if isinstance(path, list) else [path]
    fl = {p: files(repo, p, rev) for p in paths}
    src["datasets"][repo] = {"revision": rev, "licence": lic, "files_read": []}
    gens = []
    for p in paths:
        def g(p=p):
            for fn in fl[p]:
                src["datasets"][repo]["files_read"].append(fn)
                for r in read_file(repo, fn, rev):
                    if dom == "code":
                        if str(r.get("license", "")).lower() not in ("mit", "apache-2.0"):
                            continue
                        yield r["code"]
                    else:
                        yield r.get("text") or r.get("content") or ""
        gens.append(g())
    while gens:  # alternate between the configs (maths: textbook and QA)
        for it in list(gens):
            try:
                x = next(it)
                if x:
                    yield x
            except StopIteration:
                gens.remove(it)


def esc(t):
    return t.replace("\\", "\\\\").replace("\n", "\\n")


stream = {d: [] for d in STREAM}
stats = {}
for dom in ("tr", "en", "math", "code"):
    it = tr_iter() if dom == "tr" else hub_iter(dom)
    ev = tr_eval if dom == "tr" else []
    # hub domains: the first N_EVAL docs (of length >= MINC) of the read order are held out
    need_eval = 0 if dom == "tr" else N_EVAL[dom]
    fb = gzip.open(f"data/freq_{dom}.txt.gz", "wt", encoding="utf-8")
    bb = gzip.open("data/bpe_tr.txt.gz", "wt", encoding="utf-8") if dom == "tr" else None
    nf = nb = ns = 0
    for x in it:
        if need_eval and len(x) >= MINC:
            ev.append(trunc(x, dom == "code")); need_eval -= 1
            continue
        if nf < FREQ[dom]:
            fb.write(esc(x) + "\n"); nf += len(x.encode())
        if bb is not None and nb < BPE_TR:
            bb.write(esc(x) + "\n"); nb += len(x.encode())
        if ns < STREAM[dom]:
            stream[dom].append(x); ns += len(x.encode())
        if nf >= FREQ[dom] and ns >= STREAM[dom] and (bb is None or nb >= BPE_TR):
            break
    fb.close()
    if bb:
        bb.close()
    rng.shuffle(ev)
    ev = ev[: N_EVAL[dom]]
    with open(f"eval/{dom}.jsonl", "w", encoding="utf-8") as fe:
        for x in ev:
            fe.write(json.dumps({"text": x}, ensure_ascii=False) + "\n")
    stats[dom] = {"freq_bytes": nf, "bpe_bytes": nb, "stream_bytes": ns, "stream_docs": len(stream[dom]),
                  "eval_docs": len(ev), "eval_bytes": sum(len(x.encode()) for x in ev)}
    print(dom, stats[dom], flush=True)
src["stats"] = stats

# warm-up stream: each domain's docs placed at their cumulative byte fraction (plus jitter), so every prefix of the
# stream holds the target byte mix; fixed seed.
order = []
for dom, docs in stream.items():
    tot = sum(len(x.encode()) for x in docs) or 1
    c = 0
    for x in docs:
        b = len(x.encode())
        order.append(((c + b / 2) / tot + rng.random() * 1e-4, dom, x))
        c += b
order.sort(key=lambda r: r[0])
import pyarrow as pa  # noqa: E402
pq.write_table(pa.table({"domain": [r[1] for r in order], "text": [r[2] for r in order]}), "data/stream.parquet",
               row_group_size=20000)
src["stream_docs"] = len(order)
json.dump(src, open("data/sources.json", "w"), indent=1)
print("PREP_DONE", flush=True)
