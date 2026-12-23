"""Module pass: cptfilter.py (mojibake v2 + spam signals) on every document, aligned with feats.parquet.
Writes mod.parquet (moji verdict and kind, spam signals, spam verdict) and the time per document."""
import os, sys, time
from multiprocessing import Pool
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "/workspace/filt")
import cptfilter as F  # noqa: E402

os.chdir("/workspace/filt")


def one(task):
    fn, rg = task
    t = pq.ParquetFile("data/" + fn).read_row_group(rg, columns=["text"]).column(0).to_pylist()
    out = []
    t0 = time.process_time()
    for i, x in enumerate(t):
        x = x or ""
        v, fixed = F.mojibake(x)
        s = F.moji_stats(x)
        kind = "-"
        if v != F.OK:
            lossy = s.qword + s.fffd
            kind = ("lossy" if lossy >= F.LOSSY_MIN and lossy > s.tr else
                    "resid" if (s.l5 + s.u8) < F.MOJI_MIN or (s.l5 + s.u8) < F.MOJI_SHARE * (s.l5 + s.u8 + s.tr) else
                    "l5" if s.l5 >= s.u8 else "u8")
        sg = F.spam_signals(fixed)
        out.append((fn, rg, i, v, kind, sg.nwords, sg.stop, sg.punct_end, sg.uz_bad, sg.gibi, sg.lex,
                    int(sg.salad_line), F.spam(sg) or "-"))
    return out, time.process_time() - t0, sum(len(x or "") for x in t)


if __name__ == "__main__":
    feats = pd.read_parquet("feats.parquet", columns=["file", "rg", "idx"])
    tasks = [(a, int(b)) for a, b in feats[["file", "rg"]].drop_duplicates().itertuples(index=False)]
    rows, cpu, chars = [], 0.0, 0
    with Pool(os.cpu_count()) as p:
        for k, (r, c, n) in enumerate(p.imap(one, tasks)):
            rows += r; cpu += c; chars += n
            if k % 50 == 0:
                with open("progress.log", "a") as f:
                    f.write(f"FINAL {k} {len(tasks)}\n")
    cols = ["file", "rg", "idx", "moji2", "kind2", "nw2", "stop2", "pe2", "uz2", "gibi2", "lex2", "tpl2", "spam2v"]
    m = feats.merge(pd.DataFrame(rows, columns=cols), on=["file", "rg", "idx"], how="left")
    assert len(m) == len(feats)
    m.drop(columns=["file", "rg", "idx"]).to_parquet("mod.parquet")
    with open("final_cost.txt", "w") as f:
        f.write(f"docs {len(m)} chars {chars} cpu_seconds {cpu:.1f} cpu_ms_per_doc {cpu / len(m) * 1000:.3f}\n")
    with open("progress.log", "a") as f:
        f.write("FINAL_DONE\n")
