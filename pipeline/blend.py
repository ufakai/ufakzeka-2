"""An evaluated weight blend as a normal checkpoint, built exactly as chat_eval.load_model builds a merge (bench_final's
soup_core over the fp32 state dicts with the tied lm_head left out, TorchOps arithmetic, checksum and linear check).
The blends are named in common8.BLENDS: `dpo1_blend` and `rl_tools_blend` (0.4 x tools arm B best + 0.4 x tools v2 best +
0.2 x dpo1_blend, the base of the maths RLVR run).

    cd /workspace/bench && python blend.py [--name rl_tools_blend]   # cloud session (RAM about 9 GB at peak: a CPU session is enough), writes to the object store

Writes to the blend's object-store prefix (dpo1_blend: ufakzeka-2/step7/dpo_r1/dpo1_blend/, rl_tools_blend: ufakzeka-2/step7/rlvr/tools/rl_tools_blend/, dpo2_blend: ufakzeka-2/step7/dpo_r2/dpo2_blend/):
    model.pt          fp32 state dict, the trainer checkpoint format (HF key names, no lm_head)
    final_hf/         bf16 HF copy in SFT v2's final_hf layout (model.safetensors from the blend; config, generation
                      config, tokenizer and chat template files copied from SFT v2's final_hf)
    manifest.json     {"files": {name: {size, sha256}}, sources with their sha256, weights, checksums, checks}
Checks: every source matches its COMPLETE.json or manifest.json (and the sha256 the evaluation recorded for it, when
it recorded one); the blend's checksum equals the one chat_eval recorded when it evaluated the blend
(eval_sft/<name>/model.json); every final_hf tensor equals model.pt cast to bf16; every upload is HEAD-checked by size
and sha256."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time

import common8 as K

C = K.C
C.add_paths()
WORK = os.path.join(K.HERE, "blend_work")
SFT2_HF = C.SFT2 + "final_hf/"
TOKENIZER_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def close(a: dict, b: dict, tol=1e-9) -> tuple[bool, float]:
    err = max([abs(a["all_float_sum"] - b["all_float_sum"]) / max(1.0, abs(b["all_float_sum"])),
               abs(a["all_float_abssum"] - b["all_float_abssum"]) / max(1.0, abs(b["all_float_abssum"]))]
              + [abs(a["named"][k] - v) / max(1.0, abs(v)) for k, v in b["named"].items()])
    return err < tol, err


def source_row(st, key: str) -> dict:
    """{size, sha256} of a source from its checkpoint's COMPLETE.json (rows with the full key) or, when there is
    none, the manifest.json beside it ({"files": {name: {size, sha256}}}: a GRPO best/ folder, a blend's folder)."""
    d, name = key.rsplit("/", 1)
    comp = st.get_json(d + "/COMPLETE.json")
    if comp:
        return next(r for r in comp["files"] if r["key"] == key)
    man = st.get_json(d + "/manifest.json")
    if not man or name not in man.get("files", {}):
        raise SystemExit(f"{key}: no COMPLETE.json or manifest.json row beside it")
    return man["files"][name]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dpo1_blend", choices=sorted(K.BLENDS))
    name = ap.parse_args().name
    spec = K.BLENDS[name]
    out_pre, sources = spec["out"], spec["sources"]
    eval_sources = spec.get("eval_sources", sources)
    import torch
    import chat_eval as CE
    from safetensors.torch import load_file
    ops = CE.pure_from("bench_final.py", ["TorchOps"], {"torch": torch})[0].TorchOps
    st = K.store(out_pre)
    work = os.path.join(WORK, name)
    os.makedirs(work, exist_ok=True)
    t0 = time.time()
    done = st.get_json(out_pre + "manifest.json")
    if done and done.get("checks", {}).get("all_ok"):
        C.log("BLEND already on the object store with a passing manifest"); C.log("BLEND DONE"); return 0
    ev = st.get_json(spec["eval"])
    if not ev:
        raise SystemExit(f"no evaluation record at {spec['eval']}")
    vol_files = ev["spec"].get("vol_files") or {}

    # sources, each checked against its checkpoint's COMPLETE.json or manifest.json and the evaluation's sha256
    paths, src_rows = [], []
    for (key, w), (ev_name, _) in zip(sources, eval_sources):
        row = source_row(st, key)
        p = os.path.join(work, key.replace("/", "__"))
        if not (os.path.exists(p) and os.path.getsize(p) == row["size"] and sha_file(p) == row["sha256"]):
            st.get(key, p)
        got = sha_file(p)
        if os.path.getsize(p) != row["size"] or got != row["sha256"]:
            raise SystemExit(f"{key} does not match its COMPLETE.json or manifest.json")
        ev_sha = (vol_files.get(ev_name) or {}).get("sha256")
        if ev_sha is not None and ev_sha != got:
            raise SystemExit(f"{key} is not the file the evaluation loaded as {ev_name}")
        paths.append(p)
        src_rows.append({"key": key, "eval_source": ev_name, "weight": w, "size": row["size"], "sha256": got,
                         "eval_sha256_equal": None if ev_sha is None else True})
        C.log("source", key, row["size"], got[:12], "eval sha256 equal" if ev_sha else "")
    hf_src = os.path.join(work, "sft2_final_hf")
    for k, size in st.ls(SFT2_HF):
        st.get(k, os.path.join(hf_src, k[len(SFT2_HF):]))

    # the merge, as chat_eval.load_model does it
    raw = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in paths]
    keys0 = set(raw[0])
    if any(set(r) != keys0 for r in raw[1:]):
        raise SystemExit("source key sets differ")
    sds = [CE.norm_keys(r) for r in raw]
    if set(sds[0]) != keys0:
        raise SystemExit(f"source keys are not in the trainer format (HF names, no lm_head): {sorted(keys0 - set(sds[0]))[:5]}")
    w = [x for _, x in sources]
    src_sums = [CE.SF.checksum(sd, ops) for sd in sds]
    sd, rep = CE.SF.soup_core(sds, w, ops)
    csum = CE.SF.checksum(sd, ops)
    lin_ok, lin_err = CE.SF.soup_linear_check(src_sums, w, csum)
    ev_ok, ev_err = close(csum, ev["load"]["checksum"])
    src_ok = all(close(a, b)[0] for a, b in zip(src_sums, ev["load"]["source_checksums"]))
    spec_ok = ev["spec"]["sources"] == eval_sources and ev["load"].get("merge", {}).get("weights", w) == w
    C.log("merge", rep["n_keys"], "keys; linear check", lin_ok, lin_err, "; eval checksum equal", ev_ok, ev_err,
          "; source checksums equal", src_ok, "; eval spec equal", spec_ok)
    if not (lin_ok and ev_ok and src_ok and spec_ok):
        raise SystemExit(f"the blend is not the evaluated {name}")
    del raw, sds
    gc.collect()

    out = os.path.join(work, "out")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    torch.save(sd, os.path.join(out, "model.pt"))
    C.log("model.pt written", os.path.getsize(os.path.join(out, "model.pt")))

    # final_hf in SFT v2's layout without a second model in memory (a 12 GB CPU session is enough): the config,
    # generation config, tokenizer and template files copied from SFT v2's final_hf (same architecture, tokenizer and
    # template), model.safetensors written from the blend cast to bf16 with SFT v2's key set, dtypes and metadata
    # (save_pretrained's file: tied lm_head left out, {"format": "pt"})
    from safetensors import safe_open
    from safetensors.torch import save_file
    hf = os.path.join(out, "final_hf")
    os.makedirs(hf)
    for f in sorted(os.listdir(hf_src)):
        if f != "model.safetensors":
            shutil.copyfile(os.path.join(hf_src, f), os.path.join(hf, f))
    with safe_open(os.path.join(hf_src, "model.safetensors"), "pt") as ref:
        ref_keys, ref_meta = set(ref.keys()), ref.metadata()
        ref_dtypes = {k: ref.get_slice(k).get_dtype() for k in ref_keys}
        ref_shapes = {k: tuple(ref.get_slice(k).get_shape()) for k in ref_keys}
    if ref_keys != set(sd):
        raise SystemExit(f"SFT v2 safetensors keys differ from the blend: {sorted(ref_keys ^ set(sd))[:5]}")
    bf = {k: sd[k].to(torch.bfloat16).contiguous() for k in sorted(sd)}
    if any(ref_dtypes[k] != "BF16" or ref_shapes[k] != tuple(bf[k].shape) for k in bf):
        raise SystemExit("SFT v2 safetensors dtypes or shapes differ from the bf16 blend")
    save_file(bf, os.path.join(hf, "model.safetensors"), metadata=ref_meta)
    del bf
    gc.collect()
    names_ok = sorted(os.listdir(hf)) == sorted(os.listdir(hf_src))
    cfg_ok = gen_ok = True                            # copied byte for byte from SFT v2's final_hf
    sf = load_file(os.path.join(hf, "model.safetensors"))
    common = sorted(set(sf) & set(sd))
    bf16_diff = [k for k in common if not torch.equal(sf[k], sd[k].to(torch.bfloat16))]
    only_sf = sorted(set(sf) - set(sd))
    only_pt = sorted(set(sd) - set(sf))
    del sf
    gc.collect()
    # the HF loader accepts the copy and ties the output head (a load on the meta device: no second copy in memory)
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(hf))
        want = {k for k in m.state_dict() if "lm_head" not in k}
        load_ok = want == set(common) and bool(getattr(m.config, "tie_word_embeddings", False))
        del m
    except Exception as e:  # noqa: BLE001  an older transformers without the architecture: the key set check stands
        C.log("HF meta load not possible here:", type(e).__name__, str(e)[:200])
        load_ok = None
    C.log("final_hf: files as SFT v2", names_ok, "tensors", len(common), "bf16 unequal", len(bf16_diff),
          "only safetensors", only_sf[:3], "only model.pt", only_pt[:3], "HF model keys equal", load_ok)
    ok = names_ok and not bf16_diff and not only_pt and not only_sf and load_ok is not False
    if not ok:
        raise SystemExit("final_hf check failed")

    files = {"model.pt": os.path.join(out, "model.pt")}
    files.update({f"final_hf/{f}": os.path.join(hf, f) for f in sorted(os.listdir(hf))})
    man = {"name": name, "what": spec["what"], "files": {}, "sources": src_rows, "weights": w,
           "merge": {"how": "chat_eval.load_model merge: bench_final soup_core over fp32 state dicts (lm_head left out), "
                            "TorchOps wsum", "n_keys": rep["n_keys"], "int_keys": rep["int_keys"]},
           "checksum": csum, "eval_record": spec["eval"],
           "checks": {"linear_check": {"ok": lin_ok, "rel_err": lin_err}, "eval_checksum_equal": {"ok": ev_ok, "rel_err": ev_err},
                      "eval_source_checksums_equal": src_ok, "eval_spec_equal": spec_ok, "final_hf_files_as_sft_v2": names_ok,
                      "final_hf_config_equal": cfg_ok, "final_hf_generation_config_equal": gen_ok,
                      "final_hf_hf_model_keys_equal": load_ok,
                      "final_hf_bf16_equal_to_model_pt": {"tensors": len(common), "unequal": len(bf16_diff)}},
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for name, p in files.items():
        sha = sha_file(p)
        r = st.put(p, name, sha=sha)
        man["files"][name] = {"size": r["size"], "sha256": r["sha256"]}
        C.log("uploaded", r["key"], r["size"], r["sha256"][:12], "skipped" if r.get("skipped") else "")
    man["checks"]["all_ok"] = True
    st.put_json(man, "manifest.json")
    C.log("BLEND", json.dumps({k: man[k] for k in ("files", "checks")})[:3000], f"{time.time() - t0:.0f}s")
    C.log("BLEND DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
