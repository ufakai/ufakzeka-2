"""QAD round 2 prompt pool `grounded_inline`: grounded questions in the inline form (one user turn that carries the
instruction, the passage and the question; no system text, so the template's default system text applies; a short
answer asked for, "metinde yok" when the passage lacks it). The round 1 pack had grounded prompts only in the
system-text form of the training data, and the one-sentence grounded task is asked in this inline form.

Rows come from the round 2 training pools (every round 2 exclusion already applied: evaluation sets, reserved ids,
held-out sets), outside the row ranges the QAD v1 spec sampled: grounded_ans 15000-28000, grounded_pub 10000-15000,
grounded_unans 0-6000 (24,000 prompts, 75% answerable). Each row keeps its pool's gold, category and meta; the
template is picked by a hash of the row id. The instruction wordings are our own paraphrases; none is the wording of
an evaluation prompt.

    uv run -q --no-project --with boto3 python pipeline/inline_pool.py [--dry]

Streams the pools from the object store and writes ufakzeka-2/step7/dpo_r2/prompts/pool/grounded_inline.jsonl.gz (nothing on the
local disk); refuses to replace an existing object with other bytes.
"""
import gzip
import hashlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dpo_step7"))
import b2ls  # noqa: E402

POOL = "ufakzeka-2/step7/dpo_r2/prompts/pool/"
OUT = POOL + "grounded_inline.jsonl.gz"
TAKE = [("grounded_ans", 15000, 28000), ("grounded_pub", 10000, 15000), ("grounded_unans", 0, 6000)]
TEMPLATES = [
    "Aşağıdaki metne göre soruyu kısaca yanıtla. Cevap metinde geçmiyorsa yalnızca \"metinde yok\" yaz.\n\n"
    "Metin: {c}\n\nSoru: {q}",
    "Metin: {c}\n\nSoru: {q}\n\nYalnızca metne dayanarak kısa bir cevap ver. Cevap metinde yoksa \"metinde yok\" yaz.",
    "{c}\n\nYukarıdaki metne göre: {q}\nCevabı kısa tut. Metinde bu bilgi yoksa \"metinde yok\" yaz.",
    "Şu metinden yararlanarak soruyu cevapla; cevabın kısa olsun. Bilgi metinde bulunmuyorsa sadece \"metinde yok\" "
    "yaz.\n\n{c}\n\nSoru: {q}",
    "Soru: {q}\n\nBu soruyu aşağıdaki metne bakarak tek bir kısa ifadeyle cevapla. Metin cevabı içermiyorsa "
    "\"metinde yok\" yaz.\n\nMetin: {c}",
    "Metni oku ve soruya metindeki bilgiyle, olabildiğince az kelimeyle cevap ver; bilgi uydurma. Cevap metinde "
    "yoksa yalnızca \"metinde yok\" yaz.\n\nMetin: {c}\n\nSoru: {q}",
    "Metin:\n{c}\n\n{q} Kısa cevap ver; metinde cevabı yoksa \"metinde yok\" yaz.",
    "Verilen metne bakarak soruyu cevapla. Uzun açıklama yapma, yalnızca cevabı yaz. Metinde yoksa \"metinde yok\" "
    "yaz.\n\n{c}\n\nSoru: {q}",
]


def hrank(*parts) -> int:
    return int(hashlib.sha256("|".join(("qad_inline_v1",) + parts).encode()).hexdigest()[:12], 16)


def main() -> int:
    dry = "--dry" in sys.argv
    s3, bucket = b2ls.client()
    rows = []
    for pool, a, b in TAKE:
        body = s3.get_object(Bucket=bucket, Key=POOL + pool + ".jsonl.gz")["Body"].read()
        src = [json.loads(x) for x in gzip.open(io.BytesIO(body), "rt", encoding="utf-8")]
        if len(src) < b:
            raise SystemExit(f"{pool} has {len(src)} rows, fewer than {b}")
        for i in range(a, b):
            r = src[i]
            g = r.get("gold") or {}
            if not g.get("passage") or not g.get("question"):
                raise SystemExit(f"{pool} row {i} lacks gold passage/question")
            k = hrank("tpl", r["id"]) % len(TEMPLATES)
            user = TEMPLATES[k].format(c=g["passage"].strip(), q=g["question"].strip())
            rows.append({"id": "grounded_inline:" + r["id"], "category": r["category"],
                         "messages": [{"role": "user", "content": user}], "tools": None, "gold": g,
                         "meta": dict(r.get("meta") or {}, inline_template=k, from_pool=pool, from_index=i)})
    rows.sort(key=lambda r: hrank("order", r["id"]))
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate ids")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
    data = buf.getvalue()
    sha = hashlib.sha256(data).hexdigest()
    cats = {}
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    tpl = [sum(1 for r in rows if r["meta"]["inline_template"] == k) for k in range(len(TEMPLATES))]
    print(json.dumps({"rows": len(rows), "categories": cats, "templates": tpl, "bytes": len(data), "sha256": sha}))
    print("EXAMPLE", rows[0]["messages"][0]["content"][:400].replace("\n", " | "))
    if dry:
        return 0
    try:
        h = s3.head_object(Bucket=bucket, Key=OUT)
        if h.get("Metadata", {}).get("sha256") == sha:
            print("EXISTS same bytes", OUT)
            return 0
        raise SystemExit(f"{OUT} exists with other bytes; not replaced")
    except s3.exceptions.ClientError as e:
        if e.response.get("Error", {}).get("Code") not in ("404", "NoSuchKey", "NotFound"):
            raise
    s3.put_object(Bucket=bucket, Key=OUT, Body=data, Metadata={"sha256": sha})
    print("PUT", OUT, len(data), sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
