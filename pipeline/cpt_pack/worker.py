"""Step 3 CPT pack worker on a cloud VM. Takes tasks from ufakzeka-2/step3/pack/tasks.json in list order, claims one
on the object store (claims/<id>.json, refreshed every 5 minutes, stale after 30), runs it, writes done/<id>.json last and moves on.
Every finished task is on the object store, so a restarted or replaced session repeats at most the tasks it held.

Task kinds (ufakzeka2/train/cpt_pack.py does the work):
  scan     one Turkish Stage 1 file: pass 1 of the filter (verdict, key, host per T1 row), host counts
  plan     all scans: host rule, evaluation copies, exact dedup across files -> keep lists per file
  pack_tr  one Turkish file: its keep rows (repaired text where repaired) -> shards
  pack_hub one replay file from the hub at a pinned revision -> shards (licence filter, evaluation copies out)
  mix      the mix over the shard records -> data/index.json, report.json, manifest.json

Usage: PACK_SESSION=ufz-pack-0 python worker.py
"""
import json, os, shutil, sys, threading, time, traceback
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

ROOT = "/workspace/pack"
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import store  # noqa: E402
from ufakzeka2.train import cpt_pack as P  # noqa: E402

SESSION = os.environ["PACK_SESSION"]
PROCS = os.cpu_count()
STALE_S = 1800
TOK = f"{ROOT}/tok/tokenizer.json"
OUT = f"{ROOT}/out"
SKIP = {"hplt3_tur_10_1.": [-1], "train_003_00006.": [-1], "train_003_00004.": [-1]}
EVAL_FILES = [f"{ROOT}/eval/{d}.jsonl" for d in ("tr", "en", "math", "code")]
TR_OPT = {"text_column": "text", "where": {"tier": ["T1"]}, "host_column": "host", "cptfilter": True}
TARGET = {"tr": 24.5e9, "en": 4.2e9, "math": 3.15e9, "code": 3.15e9}
EVAL = set()


def log(*a):
    s = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(f"{ROOT}/progress.log", "a") as f:
        f.write(s + "\n")


def done_ids():
    pre = store.WRITE_ROOT + "done/"
    return {k[len(pre):-5] for k, _ in store.retry(store.ls, pre) if k.endswith(".json")}


def deps_ok(t, ts, done):
    for pre in t.get("deps", []):
        if any(x["id"].startswith(pre) and x["id"] not in done for x in ts):
            return False
    return True


class Heartbeat(threading.Thread):
    def __init__(self, tid):
        super().__init__(daemon=True)
        self.tid, self.stop = tid, threading.Event()

    def run(self):
        while not self.stop.wait(300):
            try:
                store.put_json({"session": SESSION, "utc": time.time()}, f"claims/{self.tid}.json")
            except Exception as e:  # noqa: BLE001
                log("heartbeat failed", type(e).__name__)


def claim(tid):
    c = store.retry(store.get_json, f"claims/{tid}.json")
    if c and c["session"] != SESSION and time.time() - c["utc"] < STALE_S:
        return False
    store.retry(store.put_json, {"session": SESSION, "utc": time.time()}, f"claims/{tid}.json")
    time.sleep(8)
    c = store.retry(store.get_json, f"claims/{tid}.json")
    return bool(c) and c["session"] == SESSION


def rgpj(path):
    """Row groups per shard job: enough jobs to keep every core busy, at most 8 row groups per shard."""
    import pyarrow.parquet as pq
    return max(1, min(8, pq.ParquetFile(path).num_row_groups // (2 * PROCS)))


def stem(name):
    return os.path.basename(name).split(".")[0][:80]


# ---------------------------------------------------------------- uploads of shards
def upload_shard(row):
    """bin, .ends.npy and the record; skipped when the object store already holds the same bytes. Local copies removed after."""
    p = row["path"]
    rel = os.path.relpath(p, OUT)
    ends_sha = store.sha_file(p + ".ends.npy")
    for local, key, sha in ((p, f"data/{rel}", row["sha256"]), (p + ".ends.npy", f"data/{rel}.ends.npy", ends_sha)):
        h = store.retry(store.head, key)
        if not (h and h[0] == os.path.getsize(local) and h[1] == sha):
            store.retry(store.put, local, key, True, sha)
    rec = {k: v for k, v in row.items() if k != "path"}
    rec.update(path=rel, bin_size=os.path.getsize(p), ends_size=os.path.getsize(p + ".ends.npy"), ends_sha256=ends_sha)
    with open(p + ".rec.json", "w") as f:
        json.dump(rec, f)
    store.retry(store.put, p + ".rec.json", f"data/{rel}.json")
    for x in (p, p + ".ends.npy", p + ".json", p + ".rec.json"):
        if os.path.exists(x):
            os.remove(x)
    return rec


def run_shard_jobs(jobs, eval_keys):
    for j in jobs:
        os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
    recs, futs = [], []
    t0 = time.time()
    with ThreadPoolExecutor(3) as up, get_context("spawn").Pool(
            PROCS, initializer=P._init, initargs=(TOK, {"eval_keys": sorted(eval_keys)})) as pool:
        for i, row in enumerate(pool.imap_unordered(P._job, jobs), 1):
            futs.append(up.submit(upload_shard, row))
            if i % 10 == 0 or i == len(jobs):
                log(f"  {i}/{len(jobs)} shards, {sum(f.result()['tokens'] for f in futs if f.done()) / 1e6:.0f}M "
                    f"tokens uploaded, {time.time() - t0:.0f}s")
        recs = [f.result() for f in futs]
    return sorted(recs, key=lambda r: r["path"])


# ---------------------------------------------------------------- tasks
def t_scan(t):
    loc = f"{ROOT}/in/{os.path.basename(t['key'])}"
    t0 = time.time()
    store.retry(store.get, t["key"], loc)
    t1 = time.time()
    tab, ht, summ = P.scan_file(loc, dict(TR_OPT, eval_keys=sorted(EVAL)), PROCS, SKIP)
    t2 = time.time()
    import pyarrow.parquet as pq
    base = f"scan/{t['source']}/{stem(t['key'])}"
    pq.write_table(tab, f"{ROOT}/tmp_scan.parquet", compression="zstd")
    pq.write_table(P.host_table_to_arrow(ht), f"{ROOT}/tmp_hosts.parquet", compression="zstd")
    store.retry(store.put, f"{ROOT}/tmp_scan.parquet", base + ".parquet")
    store.retry(store.put, f"{ROOT}/tmp_hosts.parquet", base + ".hosts.parquet")
    v = tab.column("verdict").to_numpy()
    nb = tab.column("nbytes").to_numpy()
    summ["verdicts"] = {P.VERDICTS[i]: {"docs": int((v == i).sum()), "bytes": int(nb[v == i].sum())}
                        for i in range(len(P.VERDICTS)) if (v == i).any()}
    summ["eval_copies"] = int(tab.column("eval").to_numpy().sum())
    summ["seconds"] = {"download": round(t1 - t0, 1), "scan": round(t2 - t1, 1)}
    summ["wall_ms_per_doc_x_procs"] = round((t2 - t1) * PROCS / max(1, tab.num_rows) * 1000, 2)
    summ["procs"] = PROCS
    os.remove(loc)
    return summ


def t_plan(t, ts):
    import pyarrow.parquet as pq
    scans, hts = [], []
    by_id = {x["id"]: x for x in ts}
    for x in [by_id[i] for i in t["order"]]:  # the dedup order (FW2 files, then HPLT; the first copy is kept)
        base = f"scan/{x['source']}/{stem(x['key'])}"
        store.retry(store.get, store.WRITE_ROOT + base + ".parquet", f"{ROOT}/plan_in/{base}.parquet")
        store.retry(store.get, store.WRITE_ROOT + base + ".hosts.parquet", f"{ROOT}/plan_in/{base}.hosts.parquet")
        scans.append((x["source"], base, pq.read_table(f"{ROOT}/plan_in/{base}.parquet")))
        hts.append(P.host_table_from_arrow(pq.read_table(f"{ROOT}/plan_in/{base}.hosts.parquet")))
    log("plan: scans loaded", len(scans), sum(s[2].num_rows for s in scans), "rows")
    keep, report, dropped = P.plan(scans, hts, dedup=True)
    for src, base, _ in scans:
        loc = f"{ROOT}/plan_out/{base}.keep.parquet"
        os.makedirs(os.path.dirname(loc), exist_ok=True)
        pq.write_table(keep[base], loc, compression="zstd")
        store.retry(store.put, loc, "plan/keep/" + base[len("scan/"):] + ".parquet")
    with open(f"{ROOT}/plan_out/dropped_hosts.json", "w") as f:
        json.dump(dropped, f)
    store.retry(store.put, f"{ROOT}/plan_out/dropped_hosts.json", "plan/dropped_hosts.json")
    shutil.rmtree(f"{ROOT}/plan_in", ignore_errors=True)
    return {"report": report, "dropped_hosts": len(dropped),
            "kept_docs": {s: sum(keep[b].num_rows for s2, b, _ in scans if s2 == s) for s in {x[0] for x in scans}}}


def t_pack_tr(t):
    import pyarrow.parquet as pq
    loc = f"{ROOT}/in/{os.path.basename(t['key'])}"
    store.retry(store.get, t["key"], loc)
    kl = f"{ROOT}/in/{stem(t['key'])}.keep.parquet"
    store.retry(store.get, store.WRITE_ROOT + f"plan/keep/{t['source']}/{stem(t['key'])}.parquet", kl)
    keep = pq.read_table(kl)
    jobs = P.file_jobs(loc, {"name": t["source"], "domain": "tr", "text_column": "text"}, OUT, SKIP, keep, rgpj(loc))
    recs = run_shard_jobs(jobs, set())
    assert sum(r["docs"] for r in recs) == keep.num_rows, "packed docs differ from the plan's keep rows"
    os.remove(loc)
    os.remove(kl)
    return {"shards": recs, "tokens": sum(r["tokens"] for r in recs), "docs": keep.num_rows}


def t_pack_hub(t):
    """One or several replay files of one source (several when each file has one row group, so the cores share
    the files)."""
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    files = t.get("files") or [t["file"]]
    locs = [store.retry(lambda f=f: hf_hub_download(t["repo"], f, repo_type="dataset", revision=t["revision"],
                                                 local_dir=f"{ROOT}/hub")) for f in files]
    t1 = time.time()
    src = {"name": t["source"], "domain": t["domain"], "text_column": t["text_column"], "where": t.get("where")}
    jobs = [j for loc in locs for j in P.file_jobs(loc, src, OUT, None, None, rgpj(loc))]
    recs = run_shard_jobs(jobs, EVAL)
    size = sum(os.path.getsize(loc) for loc in locs)
    for loc in locs:
        os.remove(loc)
    return {"shards": recs, "tokens": sum(r["tokens"] for r in recs), "docs": sum(r["docs"] for r in recs),
            "rows_skipped": sum(r["rows_skipped"] for r in recs),
            "eval_dropped_docs": sum(r["eval_dropped_docs"] for r in recs),
            "eval_dropped_bytes": sum(r["eval_dropped_bytes"] for r in recs), "files": files,
            "download_bytes": size, "seconds": {"download": round(t1 - t0, 1), "pack": round(time.time() - t1, 1)}}


def t_mix(t, ts):
    import numpy as np
    rows, tasks_done = [], {}
    for x in ts:
        if x["kind"] in ("pack_tr", "pack_hub"):
            d = store.retry(store.get_json, f"done/{x['id']}.json")
            tasks_done[x["id"]] = {k: v for k, v in d["result"].items() if k != "shards"}
            rows += d["result"]["shards"]
    avail = {}
    for r in rows:
        avail[r["source"]] = avail.get(r["source"], 0) + r["tokens"]
    dom = {}
    for r in rows:
        dom[r["source"]] = r["domain"]
    srcs = [{"name": "tr_fw2", "domain": "tr", "tokens": min(avail.get("tr_fw2", 0), TARGET["tr"]), "max_repeat": 1}]
    srcs.append({"name": "tr_hplt", "domain": "tr", "tokens": TARGET["tr"] - srcs[0]["tokens"], "max_repeat": 1})
    moved = 0.0
    rep_srcs = []
    for d in ("math", "code"):
        names = [s for s in avail if dom[s] == d]
        assert len(names) == 1, names
        a = avail[names[0]]
        tgt = TARGET[d]
        if a < tgt:  # at most 2 passes, the remainder goes to English
            got = min(tgt, 2 * a)
            moved += tgt - got
            rep_srcs.append({"name": names[0], "domain": d, "tokens": got, "max_repeat": 2})
        else:
            rep_srcs.append({"name": names[0], "domain": d, "tokens": tgt, "max_repeat": 1})
    en = [s for s in avail if dom[s] == "en"]
    assert len(en) == 1, en
    srcs.append({"name": en[0], "domain": "en", "tokens": TARGET["en"] + moved, "max_repeat": 1})
    srcs += rep_srcs
    spec = {"seed": 0, "total_tokens": sum(s["tokens"] for s in srcs), "sources": srcs,
            "moved_to_english": moved}

    def cut(r, want):
        loc = f"{ROOT}/mix/ends/{r['path']}.ends.npy"
        if not os.path.exists(loc):
            store.retry(store.get, store.WRITE_ROOT + f"data/{r['path']}.ends.npy", loc)
        return P.cut_from_ends(np.load(loc), want)
    shards, report, total = P.mix_rows(rows, spec, cut)
    from tokenizers import Tokenizer
    eot = Tokenizer.from_file(TOK).token_to_id("<|endoftext|>")
    plan = store.retry(store.get_json, "done/plan.json")["result"]
    idx = P.write_index(f"{ROOT}/mix", shards, spec, report, total, eot, "ufakzeka-2/step2/tokenizer/b/tokenizer.json")
    store.retry(store.put, f"{ROOT}/mix/index.json", "data/index.json")
    full = {"mix": {"report": report, "tokens": total, "spec": spec}, "plan": plan, "tasks": tasks_done,
            "index_shards": len(shards), "shard_records": len(rows)}
    with open(f"{ROOT}/mix/report.json", "w") as f:
        json.dump(full, f, indent=1)
    store.retry(store.put, f"{ROOT}/mix/report.json", "report.json")
    man = {"files": {}}
    for r in rows:
        man["files"][f"data/{r['path']}"] = {"size": r["bin_size"], "sha256": r["sha256"]}
        man["files"][f"data/{r['path']}.ends.npy"] = {"size": r["ends_size"], "sha256": r["ends_sha256"]}
    man["files"]["data/index.json"] = {"size": os.path.getsize(f"{ROOT}/mix/index.json"),
                                       "sha256": store.sha_file(f"{ROOT}/mix/index.json")}
    used = {s["path"] for s in idx["shards"]}
    man["used_by_index"] = sorted(f"data/{p}" for p in used)
    with open(f"{ROOT}/mix/manifest.json", "w") as f:
        json.dump(man, f, indent=1)
    store.retry(store.put, f"{ROOT}/mix/manifest.json", "manifest.json")
    return {"tokens": total, "report": report, "shards_in_index": len(shards)}


# ---------------------------------------------------------------- loop
def main():
    global EVAL
    EVAL = P.load_eval_keys(EVAL_FILES)
    log("WORKER_START", SESSION, PROCS, "procs, eval keys", len(EVAL))
    fails, last_man = {}, 0.0
    while True:
        ts = store.retry(store.get_json, "tasks.json")["tasks"]
        done = done_ids()
        todo = [t for t in ts if t["id"] not in done]
        if not todo:
            log("ALL_DONE")
            break
        pick = None
        for t in todo:
            if fails.get(t["id"], (0, 0))[1] > time.time() or not deps_ok(t, ts, done):
                continue
            if claim(t["id"]):
                pick = t
                break
        if pick is None:
            time.sleep(60)
            continue
        hb = Heartbeat(pick["id"])
        hb.start()
        t0 = time.time()
        log("TASK_START", pick["id"])
        try:
            fn = {"scan": t_scan, "pack_tr": t_pack_tr, "pack_hub": t_pack_hub}.get(pick["kind"])
            res = fn(pick) if fn else {"plan": t_plan, "mix": t_mix}[pick["kind"]](pick, ts)
            store.retry(store.put_json, {"id": pick["id"], "session": SESSION, "seconds": round(time.time() - t0, 1),
                                   "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "result": res},
                     f"done/{pick['id']}.json")
            log("TASK_DONE", pick["id"], round(time.time() - t0), "s")
        except Exception as e:  # noqa: BLE001
            n = fails.get(pick["id"], (0, 0))[0] + 1
            fails[pick["id"]] = (n, time.time() + (1800 if n >= 2 else 60))
            log("TASK_FAIL", pick["id"], type(e).__name__, str(e)[:300])
            with open(f"{ROOT}/errors.log", "a") as f:
                f.write(traceback.format_exc() + "\n")
        finally:
            hb.stop.set()
            try:  # released: a claim with time 0 is stale at once (nothing on the object store is deleted)
                store.put_json({"session": SESSION, "utc": 0, "released": True}, f"claims/{pick['id']}.json")
            except Exception:  # noqa: BLE001
                pass
            for d in ("in", "hub", "out"):
                shutil.rmtree(f"{ROOT}/{d}", ignore_errors=True)
        if time.time() - last_man > 600 and os.path.exists(store.MANIFEST):
            try:
                store.put_manifest(f"manifests/{SESSION}.json")
                last_man = time.time()
            except Exception:  # noqa: BLE001
                pass
    if os.path.exists(store.MANIFEST):
        store.retry(store.put_manifest, f"manifests/{SESSION}.json")


if __name__ == "__main__":
    main()
