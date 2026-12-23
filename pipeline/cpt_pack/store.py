"""Object-store access for the Step 3 CPT pack on the cloud VM. Reads anywhere under ufakzeka-2/ (read only outside
ufakzeka-2/step3/pack/), writes only under ufakzeka-2/step3/pack/. Every upload: parallel multipart with a sha256 per
part (checked by the store on receipt), the object's sha256 as metadata, HEAD size and sha256 check, a row in this
session's manifest. The key file is parsed here only, never printed.

    python store.py get KEY LOCAL
    python store.py put LOCAL REL_KEY        (key = ufakzeka-2/step3/pack/REL_KEY)
    python store.py ls PREFIX
"""
import hashlib, json, os, sys, threading, time

ENV = os.environ.get("STORE_ENV", "/workspace/pack/store.env")
READ_ROOT = "ufakzeka-2/"
WRITE_ROOT = "ufakzeka-2/step3/pack/"
MANIFEST = os.environ.get("PACK_MANIFEST", "/workspace/pack/manifest.json")
_lock = threading.Lock()


def _client():
    env = {}
    for ln in open(ENV):
        k, _, v = ln.partition("=")
        env[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    import boto3
    from botocore.config import Config
    s3 = boto3.client("s3", endpoint_url=env["STORE_ENDPOINT"], aws_access_key_id=env["STORE_KEY_ID"],
                      aws_secret_access_key=env["STORE_APP_KEY"],
                      config=Config(request_checksum_calculation="when_required",
                                    response_checksum_validation="when_required",
                                    retries={"max_attempts": 8, "mode": "standard"}, max_pool_connections=32))
    return s3, env["STORE_BUCKET"]


S3, BUCKET = None, None


def s3():
    global S3, BUCKET
    if S3 is None:
        S3, BUCKET = _client()
    return S3


def _tc():
    from boto3.s3.transfer import TransferConfig
    return TransferConfig(multipart_threshold=64 << 20, multipart_chunksize=96 << 20, max_concurrency=6,
                          use_threads=True)


def get(key, local):
    """Ranged GETs of 64 MB appended to local.part; a part that fails (SlowDown) is asked again after a wait, so a
    throttled download resumes where it stopped and never restarts the file."""
    assert key.startswith(READ_ROOT), key
    os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
    tmp = local + ".part"
    size = retry(lambda: s3().head_object(Bucket=BUCKET, Key=key))["ContentLength"]
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if have > size:
        os.remove(tmp)
        have = 0
    step, fails = 64 << 20, 0
    with open(tmp, "ab") as fo:
        while have < size:
            end = min(size, have + step) - 1
            try:
                data = s3().get_object(Bucket=BUCKET, Key=key, Range=f"bytes={have}-{end}")["Body"].read()
                if len(data) != end - have + 1:
                    raise IOError("short read")
            except Exception as e:  # noqa: BLE001  (object-store throttling when the lab account is busy: wait, never halt)
                fails += 1
                if fails % 10 == 1:
                    print("get part retry", fails, "at", have, "of", size, type(e).__name__, str(e)[:100], flush=True)
                time.sleep(min(5 * fails, 60))
                continue
            fo.write(data)
            have += len(data)
            fails = 0
    assert os.path.getsize(tmp) == size, ("size mismatch", key)
    os.replace(tmp, local)
    return size


def ls(prefix):
    assert prefix.startswith(READ_ROOT)
    s3()
    out, tok = [], None
    while True:
        kw = {"Bucket": BUCKET, "Prefix": prefix}
        if tok:
            kw["ContinuationToken"] = tok
        r = s3().list_objects_v2(**kw)
        out += [(o["Key"], o["Size"]) for o in r.get("Contents", [])]
        if not r.get("IsTruncated"):
            return out
        tok = r["NextContinuationToken"]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def put(local, rel, manifest=True, sha=None):
    """Multipart upload, 64 MB parts, 4 parts in flight, each part retried on its own (whole-file retries of
    3.4 GB files failed on closed connections)."""
    import base64
    from concurrent.futures import ThreadPoolExecutor
    key = WRITE_ROOT + rel
    assert key.startswith(WRITE_ROOT) and ".." not in rel
    size, sha = os.path.getsize(local), sha or sha_file(local)
    t0 = time.time()
    PART = 64 << 20
    nparts = max(1, -(-size // PART))
    uid = s3().create_multipart_upload(Bucket=BUCKET, Key=key, Metadata={"sha256": sha},
                                       ChecksumAlgorithm="SHA256")["UploadId"]

    def one(n):
        with open(local, "rb") as f:
            f.seek((n - 1) * PART)
            data = f.read(PART)
        c = base64.b64encode(hashlib.sha256(data).digest()).decode()
        for i in range(12):
            try:
                e = s3().upload_part(Bucket=BUCKET, Key=key, UploadId=uid, PartNumber=n, Body=data,
                                     ChecksumSHA256=c)["ETag"]
                return {"PartNumber": n, "ETag": e, "ChecksumSHA256": c}
            except Exception:  # noqa: BLE001
                if i == 11:
                    raise
                time.sleep(5 * (i + 1))
    try:
        with ThreadPoolExecutor(4) as ex:
            parts = list(ex.map(one, range(1, nparts + 1)))
        s3().complete_multipart_upload(Bucket=BUCKET, Key=key, UploadId=uid, MultipartUpload={"Parts": parts})
    except Exception:
        try:  # our own failed partial upload
            s3().abort_multipart_upload(Bucket=BUCKET, Key=key, UploadId=uid)
        except Exception:  # noqa: BLE001
            pass
        raise
    h = s3().head_object(Bucket=BUCKET, Key=key)
    ok = h["ContentLength"] == size and h.get("Metadata", {}).get("sha256") == sha
    row = {"key": key, "size": size, "sha256": sha, "ok": ok, "seconds": round(time.time() - t0, 1)}
    if manifest:
        with _lock:
            man = json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {"files": {}}
            man["files"][rel] = row
            man["all_ok"] = all(v["ok"] for v in man["files"].values())
            json.dump(man, open(MANIFEST, "w"), indent=1)
    if not ok:
        raise RuntimeError(f"upload check failed for {key}")
    return row


def head(rel):
    """(size, sha256 metadata) of WRITE_ROOT + rel, or None when absent."""
    try:
        h = s3().head_object(Bucket=BUCKET, Key=WRITE_ROOT + rel)
    except Exception as e:  # noqa: BLE001
        if "404" in str(e) or "Not Found" in str(e) or "NoSuchKey" in str(e):
            return None
        raise
    return h["ContentLength"], h.get("Metadata", {}).get("sha256")


def retry(fn, *a, tries=400):
    for i in range(tries):
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001  (SlowDown and dropped connections: wait, never halt)
            if i == tries - 1:
                raise
            print("retry", fn.__name__, i, type(e).__name__, str(e)[:120], flush=True)
            time.sleep(min(30 * (i + 1), 300))


def get_json(rel):
    """A small JSON object under WRITE_ROOT, or None."""
    try:
        r = s3().get_object(Bucket=BUCKET, Key=WRITE_ROOT + rel)
    except Exception as e:  # noqa: BLE001
        if "NoSuchKey" in str(e) or "404" in str(e) or "Not Found" in str(e):
            return None
        raise
    return json.loads(r["Body"].read())


def put_json(obj, rel):
    """A small JSON object (claims, done markers): single put with its sha256 as metadata, HEAD-checked."""
    data = json.dumps(obj, indent=1).encode()
    sha = hashlib.sha256(data).hexdigest()
    key = WRITE_ROOT + rel
    assert ".." not in rel
    s3().put_object(Bucket=BUCKET, Key=key, Body=data, Metadata={"sha256": sha})
    h = s3().head_object(Bucket=BUCKET, Key=key)
    if h["ContentLength"] != len(data) or h.get("Metadata", {}).get("sha256") != sha:
        raise RuntimeError(f"upload check failed for {key}")
    return {"key": key, "size": len(data), "sha256": sha}


def put_manifest(rel):
    """Upload this session's manifest itself (its own row is not in it)."""
    with _lock:
        tmp = MANIFEST + ".up"
        import shutil
        shutil.copy(MANIFEST, tmp)
    return put(tmp, rel, manifest=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "get":
        print(get(sys.argv[2], sys.argv[3]))
    elif cmd == "put":
        print(json.dumps(put(sys.argv[2], sys.argv[3])))
    elif cmd == "ls":
        for k, s in ls(sys.argv[2]):
            print(s, k)
