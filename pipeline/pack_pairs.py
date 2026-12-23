"""Pack the DPO pairs with the trainer's packer and publish the pack (session or GPU job, /workspace/bench):
    python pack_pairs.py                                   # round 1: pairs/dpo_r1_pairs.jsonl -> dpo_pack_r1/
    DPO_ROUND=r2 python pack_pairs.py [--pairs pairs/dpo_r2_pairs.jsonl] [--name dpo_pack_r2]
Downloads the pairs and the project tokenizer, runs `ufakzeka2.train.dpo_data build` and `check`, then uploads every
file of the pack directory to ufakzeka-2/step7/dpo_<round>/<name>/ (manifest.json last). Round 1 moves an earlier
pack to dpo_pack_r1_v2/ first (its old behaviour); later rounds delete nothing and refuse a folder that holds files."""
import argparse
import json
import os
import subprocess
import sys

import common as C

TOKENIZER_KEY = "ufakzeka-2/step2/tokenizer/b/tokenizer.json"


def main(a) -> int:
    st = C.store()
    name = a.name or f"dpo_pack_{C.ROUND}"
    pairs_key = a.pairs or f"pairs/dpo_{C.ROUND}_pairs.jsonl"
    if C.ROUND != "r1" and st.ls(C.OUT + name + "/"):
        C.log(f"REFUSED: {C.OUT}{name}/ holds files; give a new --name (nothing is deleted after round 1)")
        return 3
    d = os.path.join(C.HERE, "pack_work")
    os.makedirs(d, exist_ok=True)
    pairs, tok, out = os.path.join(d, os.path.basename(pairs_key)), os.path.join(d, "tokenizer.json"), os.path.join(d, name)
    st.get(C.OUT + pairs_key, pairs)
    st.get(TOKENIZER_KEY, tok)
    if os.path.isdir(out):
        import shutil
        shutil.rmtree(out)
    env = dict(os.environ, PYTHONPATH=C.HERE)
    r = subprocess.run([sys.executable, "-m", "ufakzeka2.train.dpo_data", "build", "--pairs", pairs, "--tokenizer", tok,
                        "--out", out, "--tokenizer-key", TOKENIZER_KEY], env=env, capture_output=True, text=True)
    C.log("PACK BUILD rc", r.returncode, r.stdout[-3000:], r.stderr[-3000:])
    if r.returncode:
        return r.returncode
    r = subprocess.run([sys.executable, "-m", "ufakzeka2.train.dpo_data", "check", "--pack", out], env=env,
                       capture_output=True, text=True)
    C.log("PACK CHECK rc", r.returncode, r.stdout[-3000:], r.stderr[-1500:])
    if r.returncode:
        return r.returncode
    # the earlier pack moves to dpo_pack_r1_v2/ (server-side copies), then its keys are removed, so no stale shard stays
    s3, bucket = st.s3(), st.bucket
    old = [k for k, _ in st.ls(C.OUT + "dpo_pack_r1/")] if C.ROUND == "r1" else []
    for k in old:
        s3.copy_object(Bucket=bucket, Key=k.replace("/dpo_pack_r1/", "/dpo_pack_r1_v2/"), CopySource={"Bucket": bucket, "Key": k},
                       MetadataDirective="COPY")
    for k in old:
        s3.delete_object(Bucket=bucket, Key=k)
    if C.ROUND == "r1":
        C.log("earlier pack moved to dpo_pack_r1_v2/:", len(old), "files")
    files = sorted(f for f in os.listdir(out) if f != "manifest.json") + ["manifest.json"]
    for f in files:
        st.put(os.path.join(out, f), f"{name}/{f}")
    man = json.load(open(os.path.join(out, "manifest.json")))
    C.log("PACK UPLOADED", len(files), "files", json.dumps({k: man[k] for k in man if k in ("counts", "drops", "format")})[:2500])
    C.log("PACK DONE")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="", help="pairs key under the round's folder (default pairs/dpo_<round>_pairs.jsonl)")
    ap.add_argument("--name", default="", help="pack folder under the round's folder (default dpo_pack_<round>)")
    sys.exit(main(ap.parse_args()))
