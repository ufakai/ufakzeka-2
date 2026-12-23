"""Generate Turkish worked maths inside a GPU session: python gen_run.py PART NPARTS FIRST LAST
Shards k in [FIRST, LAST) with k % NPARTS == PART. One shard = 1,000 specifications -> generate, code-check, blind
re-solve, keep. Each finished shard is one gzip JSONL on the object store plus a small stats file; shards already on the object store are
skipped, so any session can stop and another can take over. Files beside this script: maths_spec.py, store.env, hub.env.
Two module shapes: the maths modules (maths_spec, adapt_spec) give the generate / check / re-solve hooks that one()
runs; any other module gives make(spec, chat) -> (rows, reason or list of reasons), where chat(messages, max_tokens,
temperature, schema=None) returns the reply text and the runner counts its tokens."""
import concurrent.futures as cf, gzip, importlib, json, os, subprocess, sys, time, urllib.error, urllib.request
M = importlib.import_module(os.environ.get("GEN_MODULE", "maths_spec"))  # maths_spec, adapt_spec, grounded_qa_spec, structured_spec, spoken_spec

ROOT = os.path.dirname(os.path.abspath(__file__))
PREFIX = f"ufakzeka-2/step5/gen/{M.VERSION}"
REPO, NAME, PORT = os.environ["GEN_REPO"], "teacher", 8000  # GEN_REPO: a different LLM than the training-data generator, for the unseen check
CONC = int(os.environ.get("GEN_CONC", "128"))


def log(*a):
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(str(x) for x in a)
    print(line, flush=True)
    open(f"{ROOT}/progress.log", "a").write(line + "\n")


def envfile(name):
    p = f"{ROOT}/{name}"
    return dict(l.strip().split("=", 1) for l in open(p) if "=" in l) if os.path.exists(p) else {}


def s3():
    import boto3
    from botocore.config import Config
    e = envfile("store.env")
    return boto3.client("s3", endpoint_url=e["STORE_ENDPOINT"], aws_access_key_id=e["STORE_KEY_ID"], aws_secret_access_key=e["STORE_APP_KEY"],
                        config=Config(retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=2)), e["STORE_BUCKET"]


def store_retry(fn, what):
    for i in range(40):
        try:
            return fn()
        except Exception as ex:
            log("store retry", what, i, type(ex).__name__); time.sleep(min(120, 10 * (i + 1)))
    raise RuntimeError("store failed: " + what)


def done_shards():
    c, b = s3(); out = set(); tok = None
    while True:
        kw = dict(Bucket=b, Prefix=f"{PREFIX}/stats/", MaxKeys=1000, **({"ContinuationToken": tok} if tok else {}))
        r = store_retry(lambda: c.list_objects_v2(**kw), "list")
        out |= {int(o["Key"].split("-")[-1].split(".")[0]) for o in r.get("Contents", [])}
        tok = r.get("NextContinuationToken")
        if not tok:
            return out


def chat(messages, max_tokens, temperature, schema=None):
    body = {"model": NAME, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95,
            "chat_template_kwargs": {"enable_thinking": False}}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "problem", "schema": schema}}
    last = None
    for i in range(4):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=600))
            return r["choices"][0]["message"].get("content") or "", r["usage"]["completion_tokens"]
        except urllib.error.HTTPError as ex:
            if ex.code == 400:  # the request itself is refused (a schema the decoder does not take): retrying cannot help
                raise
            last = ex; time.sleep(2 + 3 * i)
        except Exception as ex:
            last = ex; time.sleep(2 + 3 * i)
    raise last


def one(s, use_schema):
    """(row or None, reason, tokens)"""
    toks = 0
    if s is None:
        return None, "empty", 0
    try:
        raw, t = chat([{"role": "system", "content": M.GEN_SYS}, {"role": "user", "content": M.gen_prompt(s)}], 600, 0.9, M.SCHEMA if use_schema else None)
        toks += t
        d = M.parse_gen(raw)
    except Exception as ex:
        return None, "gen_parse" if isinstance(ex, (ValueError, KeyError, json.JSONDecodeError)) else "gen_call", toks
    why = M.check(s, d) if hasattr(M, "check") else M.check_gen(d)
    if why:
        return None, why, toks
    try:
        sol, t = chat([{"role": "user", "content": M.solve_prompt(d["soru"])}], 500, 0.0)
        toks += t
    except Exception:
        return None, "solve_call", toks
    got = M.parse_answer(sol)
    if got is None or not M.close(got, float(d["cevap"])):
        return None, "resolve_mismatch", toks
    return M.row(s, d), "kept", toks


class CallFailed(Exception):
    pass


_ERRORS_LOGGED = [0]


def run_spec(s, use_schema):
    """(rows, reasons, tokens) for one spec, for either module shape. A make-module's call that the server refuses
    with a schema is sent once more without it (counted as schema_fallback)."""
    if s is None:
        return [], ["empty"], 0
    if not hasattr(M, "make"):
        r, why, t = one(s, use_schema)
        return ([r] if r else []), [why], t
    used, notes = [0], []

    def ask(messages, max_tokens, temperature, schema=None):
        sch = schema if use_schema else None
        try:
            text, t = chat(messages, max_tokens, temperature, sch)
        except urllib.error.HTTPError as ex:
            if ex.code != 400 or sch is None:
                raise CallFailed() from ex
            notes.append("schema_fallback")
            try:
                text, t = chat(messages, max_tokens, temperature, None)
            except Exception as ex2:
                raise CallFailed() from ex2
        except Exception as ex:
            raise CallFailed() from ex
        used[0] += t
        return text
    try:
        rows, why = M.make(s, ask)
    except CallFailed:
        return [], ["gen_call"] + notes, used[0]
    except Exception as ex:
        if _ERRORS_LOGGED[0] < 5:  # a few are enough to find the bug; the shard guard below stops the job
            _ERRORS_LOGGED[0] += 1; log("module error", s.get("id"), type(ex).__name__, str(ex)[:200])
        return [], ["module_error"] + notes, used[0]
    return list(rows), ([why] if isinstance(why, str) else list(why)) + notes, used[0]


def setup_module(logf=None):
    """The module's prepare (it may fetch its work list) and the shard count it allows."""
    if hasattr(M, "prepare"):
        os.environ.update({k: v for k, v in envfile("hub.env").items() if k == "HF_TOKEN"}); M.prepare(logf or log)
    return M.n_shards() if hasattr(M, "n_shards") else None


def schema_mode():
    try:
        chat([{"role": "user", "content": "{\"soru\":\"x\"} biçiminde kısa bir JSON yaz."}], 50, 0.0, {"type": "object", "properties": {"soru": {"type": "string"}}, "required": ["soru"]})
        return True
    except Exception as ex:
        log("json schema mode off:", type(ex).__name__)
        return False


def serve():
    env = dict(os.environ, HF_HOME=f"{ROOT}/hf", **{k: v for k, v in envfile("hub.env").items() if k == "HF_TOKEN"})
    try:  # a server left by the previous job of this queue is reused if it serves the same model
        r = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5))
        if any(m.get("id") == NAME for m in r.get("data", [])):
            log("reusing the running server"); return None
    except Exception:
        pass
    for i in range(5):
        rc = subprocess.run([sys.executable, "-c", "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1])", REPO],
                            env=env, stdout=open(f"{ROOT}/dl.log", "a"), stderr=subprocess.STDOUT).returncode
        if rc == 0:
            break
        log("download retry", i); time.sleep(30)
    else:
        raise RuntimeError("download failed")
    srv = subprocess.Popen(["vllm", "serve", REPO, "--served-model-name", NAME, "--port", str(PORT), "--max-model-len", "4096",
                            "--gpu-memory-utilization", "0.94", "--max-num-seqs", str(CONC)] + json.loads(os.environ.get("GEN_SERVE_EXTRA", "[]")), env=env,
                           stdout=open(f"{ROOT}/serve.log", "w"), stderr=subprocess.STDOUT)
    t = time.time()
    while time.time() - t < 2400:
        if srv.poll() is not None:
            raise RuntimeError("server exited: " + open(f"{ROOT}/serve.log").read()[-800:])
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5); return srv
        except Exception:
            time.sleep(10)
    raise RuntimeError("server did not come up")


if __name__ == "__main__":
    part, nparts, first, last = map(int, sys.argv[1:5])
    log("start", M.VERSION, "part", part, "/", nparts, "shards", first, last, "conc", CONC)
    ns = setup_module()
    if ns is not None:
        last = min(last, ns)
    srv = serve(); log("server up")
    use_schema = schema_mode()
    c, b = s3()
    pool = cf.ThreadPoolExecutor(CONC)
    while True:
        have = done_shards()
        todo = [k for k in range(first, last) if k % nparts == part and k not in have]
        if not todo:
            log("ALL_DONE part", part); break
        if os.environ.get("GEN_REVERSE"):  # a helper session works from the far end, so two sessions on one part meet in the middle
            todo.reverse()
        for k in todo[:int(os.environ.get("GEN_RELIST", "20"))]:  # re-list the object store every so many shards
            t0 = time.time(); reasons = {}; rows = []; toks = 0
            for rs, whys, t in pool.map(lambda i: run_spec(M.spec(k, i), use_schema), range(M.SHARD)):
                for why in whys:
                    reasons[why] = reasons.get(why, 0) + 1
                toks += t; rows += rs
            wall = time.time() - t0
            if reasons.get("module_error", 0) > M.SHARD // 10:  # a code bug: never publish a near-empty shard as done
                log("shard", k, "FAILED: module errors", reasons); raise RuntimeError("module errors")
            if reasons.get("gen_call", 0) + reasons.get("solve_call", 0) > M.SHARD // 2:
                log("shard", k, "FAILED: server calls failing", reasons); time.sleep(60)
                if srv is not None and srv.poll() is not None:
                    raise RuntimeError("server died")
                continue
            path = f"{ROOT}/shard-{k:05d}.jsonl.gz"
            with gzip.open(path, "wt") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats = {"shard": k, "specs": M.SHARD, "kept": len(rows), "reasons": reasons, "completion_tokens": toks, "seconds": round(wall, 1),
                     "tokens_per_s": round(toks / wall, 1), "bytes": os.path.getsize(path), "schema_mode": use_schema, "model": REPO, "conc": CONC}
            store_retry(lambda: c.upload_file(path, b, f"{PREFIX}/data/shard-{k:05d}.jsonl.gz"), f"data {k}")
            store_retry(lambda: c.put_object(Bucket=b, Key=f"{PREFIX}/stats/shard-{k:05d}.json", Body=json.dumps(stats).encode()), f"stats {k}")
            os.remove(path)
            log("shard", k, json.dumps(stats))
    if srv is not None and not os.environ.get("GEN_KEEP_SERVER"):
        srv.terminate()
