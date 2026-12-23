"""Recipe measurement on the Step 3 sample: host rule, final verdicts, shares per group and tier (docs and bytes),
threshold variants, the bpb comparison, and the hand-read samples (seed 7). Writes eval.json, verdicts.parquet
(doc keys and verdict, no text) and read_*.jsonl (snippets for reading, kept off the object store)."""
import json, os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

os.chdir("/workspace/filt")
a = pd.read_parquet("all.parquet", columns=["file", "rg", "idx", "group", "tier", "host", "nbytes", "doc_id"]
                    if "doc_id" in pq.ParquetFile("all.parquet").schema_arrow.names else
                    ["file", "rg", "idx", "group", "tier", "host", "nbytes"])
m = pd.read_parquet("mod.parquet")
d = pd.concat([a, m], axis=1)
d["host"] = d["host"].fillna("")
HOST_MIN_DOCS, HOST_MIN_SHARE = 10, 0.3
d["isspam"] = d.spam2v != "-"
h = d[d.host != ""].groupby("host").agg(n=("isspam", "size"), s=("isspam", "mean"))
bad_hosts = set(h[(h.n >= HOST_MIN_DOCS) & (h.s >= HOST_MIN_SHARE)].index)
d["v"] = np.select(
    [d.moji2 == "drop_mojibake", d.spam2v == "drop_salad", d.spam2v == "drop_spun", d.host.isin(bad_hosts),
     d.moji2 == "repaired"],
    ["drop_mojibake", "drop_salad", "drop_spun", "drop_host", "repaired"], "ok")
d["drop"] = d.v.str.startswith("drop")
out = {"docs": len(d), "bytes": int(d.nbytes.sum()), "bad_hosts": len(bad_hosts),
       "bad_hosts_top": h.loc[list(bad_hosts)].sort_values("n", ascending=False).head(40).reset_index().to_dict("records")}
tab = d.groupby(["group", "tier", "v"]).agg(docs=("nbytes", "size"), bytes=("nbytes", "sum")).reset_index()
tot = d.groupby(["group", "tier"]).agg(D=("nbytes", "size"), B=("nbytes", "sum")).reset_index()
tab = tab.merge(tot, on=["group", "tier"])
tab["doc_share"] = tab.docs / tab.D
tab["byte_share"] = tab.bytes / tab.B
out["by_group_tier_verdict"] = tab.to_dict("records")
dt = d.groupby(["group", "tier"]).apply(lambda g: pd.Series({"drop_docs": g["drop"].mean(),
                                                            "drop_bytes": g.nbytes[g["drop"]].sum() / g.nbytes.sum()}))
out["drop_by_group_tier"] = dt.reset_index().to_dict("records")
out["drop_all"] = {"docs": float(d["drop"].mean()), "bytes": float(d.nbytes[d["drop"]].sum() / d.nbytes.sum())}
# threshold variants for the spun rule (doc level, before the host rule)
var = {}
hits = d.uz2 + d.lex2
for mh in (2, 3, 5):
    for rate in (0.002, 0.004, 0.008):
        f = (hits >= mh) & (hits >= rate * d.nw2) & (d.uz2 >= d.gibi2) & (d.spam2v != "drop_salad")
        var[f"hits>={mh},rate>={rate}"] = {"docs": int(f.sum()), "T1_docs": int((f & (d.tier == "T1")).sum())}
out["spun_variants"] = var
# bpb comparison on the 20k subsample
if os.path.exists("bpb.parquet"):
    b = pd.read_parquet("bpb.parquet").merge(d[["file", "rg", "idx", "v", "drop"]], on=["file", "rg", "idx"])
    b = b[np.isfinite(b.bpb)]
    out["bpb"] = {"n": len(b), "mean_by_verdict": b.groupby("v").bpb.agg(["size", "mean", "median"]).reset_index().to_dict("records")}
    try:
        from sklearn.metrics import roc_auc_score
        out["bpb"]["auc_drop_vs_keep"] = float(roc_auc_score(b["drop"], b.bpb))
    except Exception as e:  # noqa: BLE001
        out["bpb"]["auc_err"] = str(e)
    q95 = b.bpb.quantile(0.95)
    out["bpb"]["top5pct_cut"] = float(q95)
    out["bpb"]["top5pct_flagged_share"] = float(b[b.bpb >= q95]["drop"].mean())
    out["bpb"]["flagged_in_top5pct_share"] = float((b[b["drop"]].bpb >= q95).mean()) if b["drop"].any() else None
    d = d.merge(b[["file", "rg", "idx", "bpb"]], on=["file", "rg", "idx"], how="left")
d[["file", "rg", "idx", "group", "tier", "host", "v"]].to_parquet("verdicts.parquet")
json.dump(out, open("eval.json", "w"), indent=1, default=str)

# ---- hand-read samples
TT = d.tier.isin(["T1", "T2"])
rng = 7


def take(sel, n):
    return sel.sample(min(n, len(sel)), random_state=rng)


samples = {
    "moji_flag": take(d[TT & (d.moji2 != "ok")], 100),
    "moji_unflag": take(d[TT & (d.moji2 == "ok")], 100),
    "spam_flag": take(d[TT & d.v.isin(["drop_salad", "drop_spun", "drop_host"])], 100),
    "spam_unflag": take(d[TT & ~d.v.isin(["drop_salad", "drop_spun", "drop_host"])], 100),
    # border stratum for recall: unflagged with a weak spinner sign
    "spam_border": take(d[TT & (d.v.isin(["ok", "repaired"])) & ((d.uz2 >= 1) | (d.lex2 >= 2))], 50),
}
if "bpb" in d:
    samples["spam_bpbtop"] = take(d[TT & d.v.isin(["ok", "repaired"]) & (d.bpb >= out["bpb"]["top5pct_cut"])], 40)
import sys  # noqa: E402
sys.path.insert(0, "/workspace/filt")
import cptfilter as F  # noqa: E402
sizes = {}
for name, s in samples.items():
    sizes[name] = len(s)
    with open(f"read_{name}.jsonl", "w") as fo:
        for (fn, rg), g in s.groupby(["file", "rg"]):
            t = pq.ParquetFile("data/" + fn).read_row_group(int(rg), columns=["text"]).column(0).to_pylist()
            for r in g.itertuples():
                x = t[int(r.idx)] or ""
                rec = {"key": f"{fn}|{int(rg)}|{int(r.idx)}", "group": r.group, "tier": r.tier, "host": r.host,
                       "v": r.v, "moji": r.moji2, "kind": r.kind2, "nw": int(r.nw2), "uz": int(r.uz2),
                       "gibi": int(r.gibi2), "lex": int(r.lex2), "stop": round(float(r.stop2), 3)}
                if name.startswith("moji"):
                    s0 = F.moji_stats(x)
                    j = 0
                    for ch in "ýþðÝÞÐÃÄÅ─┼├?�":
                        k = x.find(ch)
                        if k >= 0 and (j == 0 or k < j):
                            j = k
                    rec["text"] = x[max(0, j - 100):j + 250]
                    if r.moji2 == "repaired":
                        fx = F.repair(x)
                        rec["fixed"] = fx[max(0, j - 100):j + 250]
                    rec["stats"] = s0.__dict__
                else:
                    rec["text"] = x[:600]
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
json.dump(sizes, open("read_sizes.json", "w"))
print("EVAL_DONE", sizes)
