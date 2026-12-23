"""Object-store access for the gold pack build on a CPU machine: gentle (at most 2 connections), every call retried with
growing waits, writes only under the pack's prefix (which must lie under ufakzeka-2/step5/), reads anywhere under
ufakzeka-2/.

Uploads are multipart with 64 MB parts, 2 in flight, a sha256 per part checked by the store on receipt, the object's
sha256 in its metadata; a HEAD then checks size and sha256. An upload whose object is already there with the same
size and sha256 is skipped, so a restarted build never sends a file twice. Verification is by HEAD against the
manifest (size, sha256 metadata, ETag), never by reading the bytes back.

`RangedFile` is a read-only file object over one object (ranged GETs of 8 MB blocks, one at a time), so pyarrow
reads a Stage 1 parquet footer or only the row groups and columns it needs without the whole file.
The key file (STORE_ENDPOINT, STORE_KEY_ID, STORE_APP_KEY, STORE_BUCKET) is parsed here only and never printed.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

READ_ROOT = "ufakzeka-2/"
WRITE_ROOT = "ufakzeka-2/step5/"
PART = 64 << 20
CONNECTIONS = 2


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def retry(fn, what: str = "", tries: int = 60, log=print):
    """Call fn until it succeeds; waits grow to 5 minutes (object-store throttling when the lab account is busy)."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            if i % 5 == 0:
                log(f"retry {what} {i} {type(e).__name__} {str(e)[:120]}")
            time.sleep(min(300, 5 * (i + 1)))


def _missing(e: Exception) -> bool:
    s = str(e)
    return "404" in s or "NoSuchKey" in s or "Not Found" in s


class Store:
    def __init__(self, env_path: str, write_prefix: str, log=print):
        if not write_prefix.startswith(WRITE_ROOT) or ".." in write_prefix or not write_prefix.endswith("/"):
            raise ValueError(f"write prefix must lie under {WRITE_ROOT} and end with '/': {write_prefix!r}")
        self.env_path, self.prefix, self.log = env_path, write_prefix, log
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
                              retries={"max_attempts": 10, "mode": "adaptive"},
                              max_pool_connections=CONNECTIONS))
            self.bucket = env["STORE_BUCKET"]
        return self._s3

    def _rk(self, key: str) -> str:
        if not key.startswith(READ_ROOT) or ".." in key:
            raise ValueError(f"read outside {READ_ROOT}: {key!r}")
        return key

    def _wk(self, rel: str) -> str:
        key = self.prefix + rel
        if ".." in rel or rel.startswith("/") or not key.startswith(self.prefix):
            raise ValueError(f"write outside {self.prefix}: {rel!r}")
        return key

    # ---------------- reads
    def ls(self, prefix: str) -> list[tuple[str, int]]:
        prefix = self._rk(prefix)
        out, tok = [], None
        self.s3()
        while True:
            kw = {"Bucket": self.bucket, "Prefix": prefix}
            if tok:
                kw["ContinuationToken"] = tok
            r = retry(lambda: self.s3().list_objects_v2(**kw), f"ls {prefix}", log=self.log)
            out += [(o["Key"], o["Size"]) for o in r.get("Contents", [])]
            if not r.get("IsTruncated"):
                return out
            tok = r["NextContinuationToken"]

    def head(self, key: str) -> dict | None:
        """{size, sha256 (metadata), etag} or None when absent."""
        key = self._rk(key)

        def one():
            try:
                h = self.s3().head_object(Bucket=self.bucket, Key=key)
            except Exception as e:  # noqa: BLE001
                if _missing(e):
                    return None
                raise
            return {"size": h["ContentLength"], "sha256": h.get("Metadata", {}).get("sha256"),
                    "etag": h.get("ETag", "").strip('"')}
        self.s3()
        return retry(one, f"head {key}", log=self.log)

    def get_range(self, key: str, a: int, b: int) -> bytes:
        """Bytes a..b inclusive."""
        key = self._rk(key)
        self.s3()

        def one():
            d = self.s3().get_object(Bucket=self.bucket, Key=key, Range=f"bytes={a}-{b}")["Body"].read()
            if len(d) != b - a + 1:
                raise IOError("short read")
            return d
        return retry(one, f"get {key} {a}", log=self.log)

    def get(self, key: str, local: str) -> int:
        """Whole object to `local` in 64 MB ranged parts, one at a time, each retried on its own; a broken download
        resumes from the bytes already on disk."""
        h = self.head(key)
        if h is None:
            raise FileNotFoundError(key)
        size = h["size"]
        if os.path.exists(local) and os.path.getsize(local) == size:
            return size
        os.makedirs(os.path.dirname(local) or ".", exist_ok=True)
        tmp = local + ".part"
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if have > size:
            os.remove(tmp)
            have = 0
        with open(tmp, "ab") as f:
            while have < size:
                b = min(size, have + PART) - 1
                f.write(self.get_range(key, have, b))
                have = b + 1
        if os.path.getsize(tmp) != size:
            raise IOError(f"size mismatch on {key}")
        os.replace(tmp, local)
        return size

    def get_json(self, key: str):
        """A small JSON object, or None when absent."""
        h = self.head(key)
        if h is None:
            return None
        return json.loads(self.get_range(key, 0, h["size"] - 1)) if h["size"] else None

    def open(self, key: str) -> "RangedFile":
        h = self.head(key)
        if h is None:
            raise FileNotFoundError(key)
        return RangedFile(lambda a, b: self.get_range(key, a, b), h["size"])

    # ---------------- writes
    def put(self, local: str, rel: str, sha: str | None = None) -> dict:
        key = self._wk(rel)
        size, sha = os.path.getsize(local), sha or sha_file(local)
        h = self.head(key)
        if h and h["size"] == size and h["sha256"] == sha:
            return {"key": key, "size": size, "sha256": sha, "etag": h["etag"], "skipped": True}
        s3 = self.s3()
        nparts = max(1, -(-size // PART))

        def attempt():
            uid = s3.create_multipart_upload(Bucket=self.bucket, Key=key, Metadata={"sha256": sha},
                                             ChecksumAlgorithm="SHA256")["UploadId"]

            def one(n):
                with open(local, "rb") as f:
                    f.seek((n - 1) * PART)
                    data = f.read(PART)
                c = base64.b64encode(hashlib.sha256(data).digest()).decode()
                e = retry(lambda: s3.upload_part(Bucket=self.bucket, Key=key, UploadId=uid, PartNumber=n, Body=data,
                                                 ChecksumSHA256=c)["ETag"], f"part {n} {key}", tries=12, log=self.log)
                return {"PartNumber": n, "ETag": e, "ChecksumSHA256": c}
            try:
                with ThreadPoolExecutor(CONNECTIONS) as ex:
                    parts = list(ex.map(one, range(1, nparts + 1)))
                s3.complete_multipart_upload(Bucket=self.bucket, Key=key, UploadId=uid,
                                             MultipartUpload={"Parts": parts})
            except Exception:
                try:  # our own unfinished upload
                    s3.abort_multipart_upload(Bucket=self.bucket, Key=key, UploadId=uid)
                except Exception:  # noqa: BLE001
                    pass
                raise
        retry(attempt, f"put {key}", tries=8, log=self.log)
        h = self.head(key)
        if not (h and h["size"] == size and h["sha256"] == sha):
            raise IOError(f"upload check failed for {key}")
        return {"key": key, "size": size, "sha256": sha, "etag": h["etag"]}

    def put_json(self, obj, rel: str) -> dict:
        data = json.dumps(obj, indent=1, ensure_ascii=False).encode("utf-8")
        sha = hashlib.sha256(data).hexdigest()
        key = self._wk(rel)
        self.s3()
        retry(lambda: self.s3().put_object(Bucket=self.bucket, Key=key, Body=data, Metadata={"sha256": sha}),
              f"put {key}", log=self.log)
        h = self.head(key)
        if not (h and h["size"] == len(data) and h["sha256"] == sha):
            raise IOError(f"upload check failed for {key}")
        return {"key": key, "size": len(data), "sha256": sha, "etag": h["etag"]}


class RangedFile(io.RawIOBase):
    """Seekable read-only view of one object through `fetch(a, b)` (inclusive byte range), 8 MB blocks, the last
    block cached."""

    def __init__(self, fetch, size: int, block: int = 8 << 20):
        super().__init__()
        self.fetch, self.size, self.block = fetch, size, block
        self.pos = 0
        self._b0, self._buf = -1, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + off)
        return self.pos

    def _blk(self, i: int) -> bytes:
        if i != self._b0:
            a = i * self.block
            self._buf, self._b0 = self.fetch(a, min(self.size, a + self.block) - 1), i
        return self._buf

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 2 * self.block:  # a large column chunk: one ranged read
            d = self.fetch(self.pos, self.pos + n - 1)
            self.pos += n
            return d
        out = bytearray()
        while len(out) < n:
            i = self.pos // self.block
            buf = self._blk(i)
            off = self.pos - i * self.block
            take = buf[off:off + n - len(out)]
            out += take
            self.pos += len(take)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)
