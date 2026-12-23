"""Second feature pass, aligned with feats.parquet: spinner signatures, word-salad template, PDF-font damage,
residual mojibake after repair, cp852 mojibake. Writes spam2.parquet."""
import os, re, sys
from multiprocessing import Pool
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, "/workspace/filt")
import cptfilter as F  # noqa: E402

os.chdir("/workspace/filt")
WORD = re.compile(r"[a-zçğıöşüâîû]+")
# legit "üzere": after an infinitive (gitmek üzere) or a -dığı/-diği participle (bilindiği üzere, dediğimiz üzere)
UZ_OK = re.compile(r"(m[ae]k|[dt][ıiuü]ğ[ıiuü]\w*|[ıiuü]ğ[ıiuü]\w*|c[ae]ğ[ıi]\w*|ş[ae]rt[ıi]yl[ae]|kayd[ıi]yl[ae])$")
LEX = ("lakin evvel akabinde ekseriyetle bilhassa şayet yahut süratli kıymetli misal netice lisan şahıs epey hayli "
       "birtakım mühim muhtelif elzem nazaran ehemmiyet vasıta vakit ziyade fakat ancak gibi önemli değerli "
       "oldukça epeyce sebep neden halde biçimde şekilde").split()
LEXS = set(LEX)
TPL = "Yazıyı Okumak İçin Tıklayın"
PDF = re.compile(r"[A-ZÇÖÜ]fi[A-ZÇÖÜ]|[a-zçöü]fl[eiaou]|¤")
RESID = re.compile(r"[ÃÅÄ][^\s]")
BOX = re.compile(r"[─▒┼├╝ÔÇ][─▒┼├╝čžŽ]")


def lower(t):
    return t.replace("İ", "i").replace("I", "ı").lower()


def one(task):
    fn, rg = task
    texts = pq.ParquetFile("data/" + fn).read_row_group(rg, columns=["text"]).column(0).to_pylist()
    out = []
    for i, t in enumerate(texts):
        t = t or ""
        w = WORD.findall(lower(t))
        uz_all = uz_bad = 0
        lex = dict.fromkeys(LEX, 0)
        for j, x in enumerate(w):
            if x in LEXS:
                lex[x] += 1
            if x == "üzere":
                uz_all += 1
                if j == 0 or not UZ_OK.search(w[j - 1]):
                    uz_bad += 1
        v, fixed = F.mojibake(t)
        r = {"file": fn, "rg": rg, "idx": i, "uz_all": uz_all, "uz_bad": uz_bad, "tpl": int(TPL in t),
             "pdf": len(PDF.findall(t)), "resid": len(RESID.findall(fixed)), "box": len(BOX.findall(t))}
        r.update({"lx_" + k: c for k, c in lex.items()})
        out.append(r)
    return out


if __name__ == "__main__":
    feats = pd.read_parquet("feats.parquet", columns=["file", "rg", "idx"])
    tasks = [(a, int(b)) for a, b in feats[["file", "rg"]].drop_duplicates().itertuples(index=False)]
    rows = []
    with Pool(os.cpu_count()) as p:
        for k, r in enumerate(p.imap(one, tasks)):
            rows += r
            if k % 50 == 0:
                with open("progress.log", "a") as f:
                    f.write(f"SPAM2 {k} {len(tasks)}\n")
    s = feats.merge(pd.DataFrame(rows), on=["file", "rg", "idx"], how="left")
    assert len(s) == len(feats)
    s.drop(columns=["file", "rg", "idx"]).to_parquet("spam2.parquet")
    with open("progress.log", "a") as f:
        f.write("SPAM2_DONE\n")
