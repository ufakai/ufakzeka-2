"""Object storage for CPT checkpoints: verified multipart uploads, a background upload queue that never blocks
training, and rotation (last K plus milestones, locally and on the object store).

Every upload is multipart with 64 MB parts, 4 in flight, a sha256 per part checked by the store on receipt, each
part retried on its own; the object's sha256 goes in its metadata and a HEAD checks size and sha256. A checkpoint
directory is complete on the object store only when its `COMPLETE.json` (sizes and sha256 of every file) is uploaded last.
Writes are refused outside the prefix the trainer was given, which itself must lie under `ufakzeka-2/step3/`.
The key file (STORE_ENDPOINT, STORE_KEY_ID, STORE_APP_KEY, STORE_BUCKET) is parsed here only and never printed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ALLOWED_ROOT = "ufakzeka-2/step3/"
READ_ROOT = "ufakzeka-2/"
PART = 64 << 20


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class ObjectStore:
    def __init__(self, env_path: str, prefix: str):
        if not prefix.startswith(ALLOWED_ROOT) or ".." in prefix or not prefix.endswith("/"):
            raise ValueError(f"object-store prefix must lie under {ALLOWED_ROOT} and end with '/': {prefix!r}")
        self.env_path, self.prefix = env_path, prefix
        self._s3, self.bucket = None, None

    def s3(self):
        if self._s3 is None:
            env = {}
            for ln in open(self.env_path, encoding="utf-8"):
                k, _, v = ln.partition("=")
                env[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
            import boto3
            from botocore.config import Config
            self._s3 = boto3.client(
                "s3", endpoint_url=env["STORE_ENDPOINT"], aws_access_key_id=env["STORE_KEY_ID"],
                aws_secret_access_key=env["STORE_APP_KEY"],
                config=Config(request_checksum_calculation="when_required",
                              response_checksum_validation="when_required",
                              retries={"max_attempts": 8, "mode": "adaptive"}, max_pool_connections=32))
            self.bucket = env["STORE_BUCKET"]
        return self._s3

    def get(self, key: str, local: str) -> int:
        """Download any object under ufakzeka-2/ (inputs: start checkpoint, eval sets, shards, a checkpoint to resume
        from): ranged GETs of 64 MB, 4 in flight, each part retried on its own (the object store answers SlowDown when the lab
        account is busy; a whole-file retry restarted 12 GB from zero), size-checked."""
        if not key.startswith(READ_ROOT):
            raise ValueError(key)
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        size = self.s3().head_object(Bucket=self.bucket, Key=key)["ContentLength"]
        tmp = local + ".part"
        with open(tmp, "wb") as f:
            f.truncate(size)

        def one(n):
            a = n * PART
            b = min(size, a + PART) - 1
            for i in range(40):
                try:
                    data = self.s3().get_object(Bucket=self.bucket, Key=key, Range=f"bytes={a}-{b}")["Body"].read()
                    if len(data) != b - a + 1:
                        raise IOError("short read")
                    with open(tmp, "r+b") as f:
                        f.seek(a)
                        f.write(data)
                    return
                except Exception:  # noqa: BLE001
                    if i == 39:
                        raise
                    time.sleep(min(120, 5 * (i + 1)))
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(one, range(-(-size // PART))))
        if os.path.getsize(tmp) != size:
            raise IOError(f"size mismatch on {key}")
        os.replace(tmp, local)
        return size

    def ls(self, prefix: str) -> list[tuple[str, int]]:
        out, tok = [], None
        self.s3()
        while True:
            kw = {"Bucket": self.bucket, "Prefix": prefix}
            if tok:
                kw["ContinuationToken"] = tok
            r = self.s3().list_objects_v2(**kw)
            out += [(o["Key"], o["Size"]) for o in r.get("Contents", [])]
            if not r.get("IsTruncated"):
                return out
            tok = r["NextContinuationToken"]

    def put(self, local: str, rel: str, sha: str | None = None) -> dict:
        key = self.prefix + rel
        if ".." in rel or not key.startswith(self.prefix):
            raise ValueError(rel)
        size, sha = os.path.getsize(local), sha or sha_file(local)
        t0 = time.time()
        s3 = self.s3()
        uid = s3.create_multipart_upload(Bucket=self.bucket, Key=key, Metadata={"sha256": sha},
                                         ChecksumAlgorithm="SHA256")["UploadId"]

        def one(n):
            with open(local, "rb") as f:
                f.seek((n - 1) * PART)
                data = f.read(PART)
            c = base64.b64encode(hashlib.sha256(data).digest()).decode()
            for i in range(12):
                try:
                    e = s3.upload_part(Bucket=self.bucket, Key=key, UploadId=uid, PartNumber=n, Body=data,
                                       ChecksumSHA256=c)["ETag"]
                    return {"PartNumber": n, "ETag": e, "ChecksumSHA256": c}
                except Exception:  # noqa: BLE001
                    if i == 11:
                        raise
                    time.sleep(5 * (i + 1))
        try:
            with ThreadPoolExecutor(4) as ex:
                parts = list(ex.map(one, range(1, max(1, -(-size // PART)) + 1)))
            s3.complete_multipart_upload(Bucket=self.bucket, Key=key, UploadId=uid, MultipartUpload={"Parts": parts})
        except Exception:
            try:
                s3.abort_multipart_upload(Bucket=self.bucket, Key=key, UploadId=uid)
            except Exception:  # noqa: BLE001
                pass
            raise
        h = s3.head_object(Bucket=self.bucket, Key=key)
        ok = h["ContentLength"] == size and h.get("Metadata", {}).get("sha256") == sha
        if not ok:
            raise IOError(f"upload check failed for {key}")
        return {"key": key, "size": size, "sha256": sha, "seconds": round(time.time() - t0, 1)}

    def delete_prefix(self, rel_dir: str) -> int:
        """Delete one rotated checkpoint directory of this run (never anything outside self.prefix)."""
        p = self.prefix + rel_dir.rstrip("/") + "/"
        if not p.startswith(self.prefix) or ".." in rel_dir or rel_dir.strip("/") == "":
            raise ValueError(rel_dir)
        n = 0
        for k, _ in self.ls(p):
            self.s3().delete_object(Bucket=self.bucket, Key=k)
            n += 1
        return n


class Uploader:
    """One background thread: uploads checkpoint directories (then COMPLETE.json) and small files, retrying every
    failure with growing waits for ever; training never waits on it. `rotate()` keeps the last `keep` complete
    checkpoints plus milestones, locally and on the object store; a local directory is deleted only after its object-store copy is complete."""

    def __init__(self, store: ObjectStore | None, run_dir: str, keep: int = 3, log=print):
        self.store, self.run_dir, self.keep, self.log = store, run_dir, keep, log
        self.q: queue.Queue = queue.Queue()
        self.done_path = os.path.join(run_dir, "uploaded.json")
        self.done = json.load(open(self.done_path)) if os.path.exists(self.done_path) else {}
        self.lock = threading.Lock()
        self.busy = False
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _mark(self, name: str, row):
        with self.lock:
            self.done[name] = row
            tmp = self.done_path + ".tmp"
            json.dump(self.done, open(tmp, "w"), indent=1)
            os.replace(tmp, self.done_path)

    def submit_ckpt(self, name: str, milestone: bool):
        self.q.put(("ckpt", name, milestone))

    def submit_file(self, local: str, rel: str):
        self.q.put(("file", local, rel))

    def pending(self) -> int:
        return self.q.qsize() + (1 if self.busy else 0)

    def _upload_ckpt(self, name: str, milestone: bool):
        d = os.path.join(self.run_dir, "ckpt", name)
        mp = os.path.join(d, "manifest.json")
        if not os.path.exists(mp):  # sha256 here, off the training thread
            files = sorted(f for f in os.listdir(d) if f not in ("manifest.json", "COMPLETE.json"))
            man = {"files": {f: {"size": os.path.getsize(os.path.join(d, f)), "sha256": sha_file(os.path.join(d, f))}
                             for f in files}}
            json.dump(man, open(mp + ".tmp", "w"), indent=1)
            os.replace(mp + ".tmp", mp)
        man = json.load(open(mp))
        rows = []
        for f, meta in sorted(man["files"].items()):
            rows.append(self.store.put(os.path.join(d, f), f"ckpt/{name}/{f}", sha=meta["sha256"]))
        rows.append(self.store.put(mp, f"ckpt/{name}/manifest.json"))
        comp = os.path.join(d, "COMPLETE.json")
        json.dump({"name": name, "milestone": milestone, "files": rows, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                             time.gmtime())},
                  open(comp, "w"), indent=1)
        self.store.put(comp, f"ckpt/{name}/COMPLETE.json")
        self._mark(name, {"milestone": milestone, "bytes": sum(r["size"] for r in rows),
                          "seconds": round(sum(r["seconds"] for r in rows), 1)})

    def _loop(self):
        while True:
            item = self.q.get()
            self.busy = True
            wait = 30
            while True:
                try:
                    if self.store is None:
                        if item[0] == "ckpt":
                            self._mark(item[1], {"milestone": item[2], "local_only": True})
                            self.rotate()
                        break
                    t0 = time.time()
                    if item[0] == "ckpt":
                        self._upload_ckpt(item[1], item[2])
                        self.log(f"UPLOAD_OK ckpt {item[1]} {time.time() - t0:.0f}s")
                        self.rotate()
                    else:
                        self.store.put(item[1], item[2])
                    break
                except Exception as e:  # noqa: BLE001
                    self.log(f"UPLOAD_RETRY {item[:2]} in {wait}s: {type(e).__name__}: {str(e)[:200]}")
                    time.sleep(wait)
                    wait = min(600, wait * 2)
            self.busy = False
            self.q.task_done()

    def rotate(self):
        ck = os.path.join(self.run_dir, "ckpt")
        names = sorted(n for n in os.listdir(ck) if n.startswith("step-")) if os.path.isdir(ck) else []
        complete = [n for n in names if n in self.done]
        keep = set(complete[-self.keep:]) | {n for n in complete if self.done[n].get("milestone")}
        for n in complete:
            if n in keep:
                continue
            if self.store is not None and not self.done[n].get("local_only"):
                try:
                    self.store.delete_prefix(f"ckpt/{n}")
                except Exception as e:  # noqa: BLE001
                    self.log(f"ObjectStore rotate of {n} failed, kept: {e!r}")
                    continue
            shutil.rmtree(os.path.join(ck, n), ignore_errors=True)
            self._mark(n, {**self.done[n], "rotated": True})
            self.log(f"ROTATED {n}")

    def flush(self, timeout_s: float) -> bool:
        t0 = time.time()
        while self.pending() and time.time() - t0 < timeout_s:
            time.sleep(2)
        return self.pending() == 0
