"""A tiny random Qwen3.5 text model with the 2B's layer layout (24 layers, a full-attention layer every fourth, tied
embeddings), every matrix row length a multiple of 256 as in the 2B, converted with the pinned llama.cpp converter.
Only the vocabulary is left out of the GGUF (set_vocab is skipped: llama-quantize reads no vocabulary, and the test
needs no tokenizer files). Used by the type-map and end-to-end tests; seconds on a CPU, a few MB on disk."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LLAMA_CPP = os.environ.get("Z2_LLAMA_CPP", os.path.join(ROOT, "work/qad_sim/llama.cpp"))
from ufakzeka2.quant.toy import REAL_CONFIG, TINY, model  # noqa: E402,F401

CONVERT_NOVOCAB = """
import sys
sys.path.insert(0, {lc!r})
sys.argv = ["convert_hf_to_gguf.py", {src!r}, "--outtype", "bf16", "--no-mtp", "--outfile", {out!r}]
import conversion.qwen as Q
Q.Qwen3_5TextModel.set_vocab = lambda self: None
import convert_hf_to_gguf
convert_hf_to_gguf.main()
"""


def build_hf(out_dir: str, seed: int = 0, n_layers: int = 24) -> str:
    model(seed, n_layers).to(torch.bfloat16).save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def convert(hf_dir: str, out_gguf: str, python: str = sys.executable) -> str:
    code = CONVERT_NOVOCAB.format(lc=LLAMA_CPP, src=hf_dir, out=out_gguf)
    r = subprocess.run([python, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ""})
    if r.returncode != 0 or not os.path.exists(out_gguf):
        raise RuntimeError(f"conversion failed:\n{r.stdout[-2000:]}\n{r.stderr[-4000:]}")
    return out_gguf


def quantize_bin(build: str = "build-nocontract") -> str:
    return os.path.join(LLAMA_CPP, build, "bin", "llama-quantize")


def run_quantize(src: str, out: str, preset: str, extra: list[str] | None = None, build: str = "build-nocontract",
                 dry_run: bool = False) -> str:
    cmd = [quantize_bin(build), *(extra or []), *(["--dry-run"] if dry_run else []), src, *([] if dry_run else [out]),
           preset, "1"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"llama-quantize failed: {' '.join(cmd)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout + r.stderr


def gguf_tensors(path: str) -> dict:
    """name -> (type name, shape ne, raw bytes) via the pinned gguf-py."""
    sys.path.insert(0, os.path.join(LLAMA_CPP, "gguf-py"))
    import gguf
    rd = gguf.GGUFReader(path)
    return {t.name: (t.tensor_type.name, [int(v) for v in t.shape], bytes(t.data.tobytes())) for t in rd.tensors}


if __name__ == "__main__":
    d = sys.argv[1]
    build_hf(os.path.join(d, "hf"))
    convert(os.path.join(d, "hf"), os.path.join(d, "tiny-bf16.gguf"))
    print(json.dumps({k: v[:2] for k, v in gguf_tensors(os.path.join(d, "tiny-bf16.gguf")).items()}, indent=0))
