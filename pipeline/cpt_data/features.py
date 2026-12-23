"""Per-document features over the fetched Stage 1 files (all rows). Run with PYTHONHASHSEED=0.
Pass 1: mojibake counts, simple text stats, word and hashed word-bigram counts.
Pass 2: rare-word and novel-bigram rates against the corpus counts of pass 1.
Writes feats.parquet (one row per document) and wordfreq.tsv.gz (word, count)."""
import gzip, json, math, os, re, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, "/workspace/filt")
import moji  # noqa: E402

os.chdir("/workspace/filt")
assert os.environ.get("PYTHONHASHSEED") == "0"
FILES = [f["local"] for f in json.load(open("files.json"))["files"]]
GROUP = {f["local"]: f["group"] for f in json.load(open("files.json"))["files"]}
WORD = re.compile(r"[a-zçğıöşüâîû]+")
BMASK = (1 << 29) - 1
STOP = set("""ve bir bu da de için ile ne o en çok daha gibi kadar olarak olan ama veya ya her şey sonra önce
ancak çünkü ise hem mi mı mu mü değil var yok ben sen biz siz onlar şu bunu bunun şekilde ayrıca böylece
""".split())


def log(*a):
    with open("progress.log", "a") as f:
        f.write(time.strftime("%H:%M:%S ") + " ".join(map(str, a)) + "\n")


def words(t):
    return WORD.findall(t.replace("İ", "i").replace("I", "ı").lower())


def tasks():
    out = []
    for p in FILES:
        f = pq.ParquetFile(p)
        out += [(p, rg) for rg in range(f.num_row_groups)]
    return out


def read(p, rg, cols):
    f = pq.ParquetFile(p)
    names = f.schema_arrow.names
    return f.read_row_group(rg, columns=[c for c in cols if c in names]).to_pydict()


def p1(task):
    p, rg = task
    d = read(p, rg, ["text", "tier", "host", "doc_id"])
    n = len(d["text"])
    wc, rows, bh = Counter(), [], []
    for i, t in enumerate(d["text"]):
        t = t or ""
        s = moji.stats(t)
        if s["l5"] or s["u8"]:
            rt, k5, k8 = moji.repair(t)
            s2 = moji.stats(rt)
            s["rep_l5"], s["rep_u8"], s["rep_tr"] = k5, k8, s2["tr"]
            s["rep_left"] = s2["l5"] + s2["u8"]
        else:
            s["rep_l5"] = s["rep_u8"] = s["rep_tr"] = s["rep_left"] = 0
        w = words(t)
        wc.update(w)
        nw = len(w)
        bh.append(np.fromiter(((hash(a + " " + b) & BMASK) for a, b in zip(w, w[1:])), np.int64,
                              count=max(nw - 1, 0)))
        lines = [x for x in t.split("\n") if x.strip()]
        cw = Counter(x for x in w if len(x) >= 4 and x not in STOP)
        tri = Counter(zip(w, w[1:], w[2:]))
        s.update({
            "file": os.path.basename(p), "rg": rg, "idx": i, "group": GROUP[p],
            "tier": (d.get("tier") or [None] * n)[i], "host": (d.get("host") or [None] * n)[i],
            "nbytes": len(t.encode("utf-8")), "nchars": len(t), "nwords": nw,
            "nlines": len(lines), "punct_end": (sum(x.rstrip()[-1:] in ".!?:;\"')" for x in lines) / len(lines)) if lines else 0,
            "stop": (sum(x in STOP for x in w) / nw) if nw else 0,
            "ttr": (len(set(w)) / nw) if nw else 0,
            "top_cw": (cw.most_common(1)[0][1] / nw) if cw else 0,
            "tri_rep": (sum(c - 1 for c in tri.values() if c > 1) / max(nw - 2, 1)) if nw > 2 else 0,
            "digit": sum(ch.isdigit() for ch in t) / max(len(t), 1),
            "upper": sum(ch.isupper() for ch in t) / max(len(t), 1),
        })
        rows.append(s)
    allb = np.concatenate(bh) if bh else np.zeros(0, np.int64)
    u, c = np.unique(allb, return_counts=True)
    return rows, wc, u, c


def p2(task):
    p, rg = task
    d = read(p, rg, ["text"])
    out = []
    for t in d["text"]:
        w = words(t or "")
        nw = len(w)
        if nw == 0:
            out.append((0, 0, 0, 0, 0)); continue
        f = [WF.get(x, 0) for x in w]
        rare2 = sum(x <= 2 for x in f) / nw
        rare50 = sum(x <= 50 for x in f) / nw
        mlogf = sum(math.log10(x + 1) for x in f) / nw
        nov = cnt = brare = 0
        for j in range(nw - 1):
            bc = BT[hash(w[j] + " " + w[j + 1]) & BMASK]
            if bc <= 2:
                brare += 1
            if f[j] >= 300 and f[j + 1] >= 300:
                cnt += 1
                if bc <= 1:
                    nov += 1
        out.append((rare2, rare50, mlogf, brare / max(nw - 1, 1), nov / cnt if cnt else 0.0))
    return out


WF, BT = None, None


def init2():
    global WF, BT
    WF = {}
    with gzip.open("wordfreq.tsv.gz", "rt") as f:
        for ln in f:
            w, c = ln.rstrip("\n").split("\t")
            WF[w] = int(c)
    BT = np.load("bigram.npy", mmap_mode="r")


if __name__ == "__main__":
    T = tasks()
    log("TASKS", len(T))
    rows, wc = [], Counter()
    bt = np.zeros(1 << 29, np.int32)
    with Pool(os.cpu_count()) as pool:
        for k, (r, c, u, cc) in enumerate(pool.imap(p1, T, chunksize=1)):
            rows += r
            wc.update(c)
            bt[u] += cc.astype(np.int32)
            if k % 20 == 0:
                log("P1", k, len(T), len(rows))
    np.save("bigram.npy", bt)
    del bt
    with gzip.open("wordfreq.tsv.gz", "wt") as f:
        for w, c in wc.most_common():
            f.write(f"{w}\t{c}\n")
    log("P1_DONE", len(rows), "types", len(wc))
    del wc
    p2rows = []
    with Pool(os.cpu_count(), initializer=init2) as pool:
        for k, r in enumerate(pool.imap(p2, T, chunksize=1)):
            p2rows += r
            if k % 20 == 0:
                log("P2", k, len(T))
    assert len(p2rows) == len(rows)
    for r, (a, b, c, d, e) in zip(rows, p2rows):
        r.update({"rare2": a, "rare50": b, "mlogf": c, "brare": d, "bnov": e})
    pq.write_table(pa.Table.from_pylist(rows), "feats.parquet")
    log("FEATS_DONE", len(rows))
