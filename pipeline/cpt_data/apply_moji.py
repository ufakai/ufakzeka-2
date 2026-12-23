"""Mojibake verdict of cptfilter.py on every document of feats.parquet, aligned by row. Writes moji.parquet
(moji: ok / repaired / drop_mojibake, kind: l5 / u8 / both / lossy / -) and moji_examples.jsonl (short neutral
before/after snippets of repaired docs, 40 per kind)."""
import json, os, sys
from multiprocessing import Pool
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, "/workspace/filt")
import cptfilter as F  # noqa: E402

os.chdir("/workspace/filt")


def one(task):
    fn, rg = task
    t = pq.ParquetFile("data/" + fn).read_row_group(rg, columns=["text"]).column(0).to_pylist()
    out, ex = [], []
    for i, x in enumerate(t):
        x = x or ""
        v, fixed = F.mojibake(x)
        s = F.moji_stats(x)
        kind = "-"
        if v != F.OK:
            kind = ("lossy" if (s.fffd >= F.LOSSY_FFFD or s.qword >= F.LOSSY_QWORD) else
                    "both" if s.l5 and s.u8 else "l5" if s.l5 else "u8")
        out.append((fn, rg, i, v, kind))
        if v == F.REPAIRED and len(ex) < 2:
            j = next((k for k, (a, b) in enumerate(zip(x, fixed)) if a != b), 0)
            ex.append({"kind": kind, "before": x[max(0, j - 40):j + 80], "after": fixed[max(0, j - 40):j + 80]})
    return out, ex


if __name__ == "__main__":
    f = pd.read_parquet("feats.parquet", columns=["file", "rg"]).drop_duplicates()
    tasks = [(a, int(b)) for a, b in f.itertuples(index=False)]
    rows, exs = [], []
    with Pool(os.cpu_count()) as p:
        for r, e in p.imap(one, tasks):
            rows += r; exs += e
    m = pd.DataFrame(rows, columns=["file", "rg", "idx", "moji", "kind"])
    feats = pd.read_parquet("feats.parquet", columns=["file", "rg", "idx"])
    m = feats.merge(m, on=["file", "rg", "idx"], how="left")
    assert len(m) == len(feats) and m.moji.notna().all()
    m[["moji", "kind"]].to_parquet("moji.parquet")
    with open("moji_examples.jsonl", "w") as fo:
        per = {}
        for e in exs:
            if per.get(e["kind"], 0) < 40:
                per[e["kind"]] = per.get(e["kind"], 0) + 1
                fo.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(m.moji.value_counts().to_dict())
