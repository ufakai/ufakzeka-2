"""Spinner lexicon candidates: words over-represented in strongly spun documents (non-participle 'üzere' >= 3, no
'gibi', >= 200 words) against documents with no 'üzere' at all. Doc frequency based. Writes lex_cand.tsv."""
import os, re
from collections import Counter
from multiprocessing import Pool
import pandas as pd
import pyarrow.parquet as pq

os.chdir("/workspace/filt")
WORD = re.compile(r"[a-zçğıöşüâîû]+")


def lower(t):
    return t.replace("İ", "i").replace("I", "ı").lower()


def df_counts(task):
    fn, rg, idxs = task
    t = pq.ParquetFile("data/" + fn).read_row_group(rg, columns=["text"]).column(0).to_pylist()
    c = Counter()
    for i in idxs:
        c.update(set(WORD.findall(lower(t[i] or ""))))
    return c, len(idxs)


def run(sel):
    tasks = [(fn, int(rg), g.idx.astype(int).tolist()) for (fn, rg), g in sel.groupby(["file", "rg"])]
    tot, n = Counter(), 0
    with Pool(os.cpu_count()) as p:
        for c, k in p.imap_unordered(df_counts, tasks):
            tot.update(c); n += k
    return tot, n


if __name__ == "__main__":
    a = pd.read_parquet("all.parquet", columns=["file", "rg", "idx", "nwords", "uz_bad", "uz_all", "lx_gibi", "host"])
    seed = a[(a.uz_bad >= 3) & (a.lx_gibi == 0) & (a.nwords >= 200)]
    # one host must not dominate the seed: at most 20 docs per host
    seed = seed.groupby("host", group_keys=False).apply(lambda g: g.head(20))
    base = a[(a.uz_all == 0) & (a.nwords >= 200)].sample(300000, random_state=0)
    s, ns = run(seed)
    b, nb = run(base)
    rows = []
    for w, c in s.items():
        if c / ns < 0.02:
            continue
        fb = b.get(w, 0) / nb
        rows.append((w, c / ns, fb, (c / ns) / (fb + 1e-5)))
    out = pd.DataFrame(rows, columns=["word", "seed_df", "base_df", "ratio"]).sort_values("ratio", ascending=False)
    out.to_csv("lex_cand.tsv", sep="\t", index=False)
    print("seed", ns, "base", nb, "cands", len(out))
