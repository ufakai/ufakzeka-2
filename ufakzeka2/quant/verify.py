"""Check a GGUF made by the stock tools against the simulator, tensor by tensor and block by block.

    python -m ufakzeka2.quant.verify --hf DIR --gguf FILE --target q4_k_m [--release] [--imatrix FILE] \
        [--device cuda] [--out report.json]

DIR is the HF checkpoint the GGUF was converted from (`convert_hf_to_gguf.py DIR --outtype bf16 --no-mtp`, then
`llama-quantize [options] F.gguf OUT.gguf PRESET`). For every tensor: the type must be the one `type_map` predicts,
and for every quantised tensor the simulator's block bytes (codes, sub-block scales and super-block scales) must equal
the file's. Reads the GGUF with gguf_lite and the checkpoint with safetensors.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from . import ggml_sim as G
from . import type_map as TM


def hf_reader(hf_dir: str):
    """name -> tensor (lazily, from the safetensors shards)."""
    from safetensors import safe_open
    idx = os.path.join(hf_dir, "model.safetensors.index.json")
    files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
    where = {}
    handles = []
    for f in files:
        h = safe_open(os.path.join(hf_dir, f), framework="pt")
        handles.append(h)
        for k in h.keys():
            where[k] = h

    def get(name: str) -> torch.Tensor:
        return where[name].get_tensor(name)
    return get, set(where)


def hf_matrix(get, t: TM.GTensor) -> torch.Tensor:
    """The GGUF matrix as float32 [ne1, ne0] from the HF parameters (rows concatenated in order)."""
    parts = [get(n) for n in t.hf]
    m = torch.cat([p.reshape(p.shape[0], -1) for p in parts], dim=0) if len(parts) > 1 else parts[0]
    return m.to(torch.bfloat16).to(torch.float32)


def simulate_bytes(w: torch.Tensor, qtype: str, imatrix: np.ndarray | None, device: str = "cpu",
                   chunk_rows: int = 0) -> bytes:
    """Simulator bytes of a float32 [rows, cols] matrix, in row chunks (blocks never cross rows)."""
    rows = w.shape[0]
    step = chunk_rows or rows
    im = None if imatrix is None else torch.from_numpy(np.asarray(imatrix, np.float32)).to(device)
    out = []
    for r0 in range(0, rows, step):
        q = G.quantize(w[r0:r0 + step].to(device).contiguous(), qtype, im)
        out.append(G.to_bytes(q))
    return b"".join(out)


def verify(hf_dir: str, gguf_path: str, opt: TM.Options, imatrix_path: str | None = None, device: str = "cpu",
           chunk_elems: int = 1 << 24, log=print) -> dict:
    from . import gguf_lite as GL
    from . import imatrix as IM
    cfg = json.load(open(os.path.join(hf_dir, "config.json")))
    layout = TM.qwen35_layout(cfg)
    want = TM.assign_types(layout, opt)
    imv = IM.load_values(imatrix_path) if imatrix_path else {}
    if opt.imatrix and not imv:
        raise ValueError("options say imatrix but no --imatrix file given")
    get, _ = hf_reader(hf_dir)
    rd = GL.Reader(gguf_path)
    by = {t.name: t for t in layout}
    rows, failures = [], []
    t0 = time.time()
    names = [t.name for t in rd.tensors]
    missing = sorted(set(by) - set(names))
    extra = sorted(set(names) - set(by))
    for f in (missing and [f"missing in the GGUF: {missing[:8]}"]) or []:
        failures.append(f)
    for f in (extra and [f"not in the layout: {extra[:8]}"]) or []:
        failures.append(f)
    for rt in rd.tensors:
        if rt.name not in by:
            continue
        t = by[rt.name]
        got = rt.type_name
        row = {"name": rt.name, "type": got, "want": want[rt.name]}
        if got != want[rt.name]:
            failures.append(f"{rt.name}: type {got}, type map says {want[rt.name]}")
        if got in G.BLOCK:
            w = hf_matrix(get, t)
            if tuple(w.shape[::-1]) != tuple(t.ne):
                failures.append(f"{rt.name}: HF shape {tuple(w.shape)} against GGUF ne {t.ne}")
                continue
            im = imv.get(rt.name)
            cr = max(1, chunk_elems // w.shape[1])
            sim = np.frombuffer(simulate_bytes(w, got, im, device, cr), np.uint8)
            ref = np.asarray(rt.data, dtype=np.uint8)
            nb = ref.size // G.BYTES[got]
            if sim.size != ref.size:
                failures.append(f"{rt.name}: {sim.size} simulator bytes against {ref.size}")
                continue
            bad = int((sim.reshape(nb, -1) != ref.reshape(nb, -1)).any(1).sum())
            row.update(blocks=nb, bad_blocks=bad, imatrix=im is not None)
            if bad:
                failures.append(f"{rt.name}: {bad} of {nb} {got} blocks differ")
            log(f"{rt.name:40s} {got:5s} blocks {nb:9d} differ {bad:6d} {time.time() - t0:7.1f}s")
        rows.append(row)
    return {"pass": not failures, "failures": failures, "tensors": rows, "seconds": round(time.time() - t0, 1),
            "options": vars(opt) | {"tensor_types": list(opt.tensor_types)}, "pin": G.PIN}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hf", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--target", required=True, choices=sorted(TM.TARGETS))
    ap.add_argument("--release", action="store_true", help="the planned release options (export/gguf.py)")
    ap.add_argument("--imatrix", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    opt = (TM.PLANNED_RELEASE if a.release else TM.TARGETS)[a.target]
    rep = verify(a.hf, a.gguf, opt, a.imatrix, a.device)
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)
    print("VERIFY", "PASS" if rep["pass"] else "FAIL", json.dumps(rep["failures"][:10]))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
