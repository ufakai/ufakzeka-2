"""Pick and fetch the Stage 1 single-pass output files measured in Step 3 (filter). Read only on the object store.
Writes data/<name>.parquet and files.json (key, size, source group)."""
import json, os, random, sys
sys.path.insert(0, "/workspace/filt")
import store  # noqa: E402

os.chdir("/workspace/filt")
os.makedirs("data", exist_ok=True)
PREF = {"fw2": "ufakzeka-2/stage1/s2-sp-fw2/", "hplt3": "ufakzeka-2/stage1/s2-sp-hplt3/",
        "fw2_removed": "ufakzeka-2/stage1/s2-sp-fw2-removed/"}
MUST = {"hplt3": ["hplt3_tur_10_1."], "fw2": ["train_003_00006.", "train_003_00004."]}
N = {"hplt3": 2, "fw2": 3, "fw2_removed": 2}
rng = random.Random(0)
out, listing = [], {}
for g, p in PREF.items():
    keys = sorted((k, s) for k, s in store.ls(p) if "/stage1/" in k and k.endswith(".parquet"))
    listing[g] = {"files": len(keys), "bytes": sum(s for _, s in keys)}
    pick = [ks for ks in keys if any(m in ks[0] for m in MUST.get(g, []))]
    have = set(os.listdir("data"))
    rest = [ks for ks in keys if ks not in pick]
    done = [ks for ks in rest if ks[0].rsplit("/", 1)[1] in have]
    med = sorted(s for _, s in rest)[len(rest) // 2]
    small = [ks for ks in rest if ks[1] <= med and ks not in done]   # the object store is throttled: the smaller half
    pick += done[: N[g] - len(pick)]
    pick += rng.sample(small, max(0, N[g] - len(pick)))
    for k, s in pick:
        loc = "data/" + k.rsplit("/", 1)[1]
        if not os.path.exists(loc):
            store.get(k, loc)
        out.append({"group": g, "key": k, "size": s, "local": loc})
        print(g, s, k, flush=True)
json.dump({"listing": listing, "files": out}, open("files.json", "w"), indent=1)
print("FETCH_DONE", json.dumps(listing))
