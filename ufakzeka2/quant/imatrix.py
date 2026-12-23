"""Importance-matrix values exactly as llama-quantize passes them to the quantisers: from an imatrix GGUF
(`<tensor>.in_sum2` and `<tensor>.counts`, written by llama-imatrix), value = sum / count in float32 with the count
rounded to an integer, or 1 where the count is 0 (tools/quantize/quantize.cpp `load_imatrix` and
common/imatrix-loader.cpp, llama.cpp b13269). Dense tensors (one count per tensor) and the per-expert form alike."""

from __future__ import annotations

import numpy as np

from . import gguf_lite as GL


def load_values(path: str) -> dict[str, np.ndarray]:
    rd = GL.Reader(path)
    sums, counts = {}, {}
    for t in rd.tensors:
        if t.name.endswith(".in_sum2"):
            sums[t.name[:-len(".in_sum2")]] = rd.f32(t.name).reshape(-1)
        elif t.name.endswith(".counts"):
            counts[t.name[:-len(".counts")]] = rd.f32(t.name).reshape(-1)
    out = {}
    for name, s in sums.items():
        c = counts.get(name)
        if c is None or c.size == 0:
            continue
        ne0 = s.size // c.size
        v = np.empty_like(s)
        for j in range(c.size):
            cnt = np.float32(np.floor(np.float64(c[j]) + 0.5))   # std::lround of the stored count (>= 0), then (float)
            v[j * ne0:(j + 1) * ne0] = s[j * ne0:(j + 1) * ne0] / cnt if cnt > 0 else np.float32(1)
        out[name] = v
    return out


def write(path: str, values: dict[str, np.ndarray], count: int = 100, chunk_size: int = 512) -> None:
    """An imatrix GGUF holding `values * count` as sums and `count` as the count (tests and toy runs)."""
    tensors = {}
    for name, v in values.items():
        tensors[name + ".in_sum2"] = (np.asarray(v, np.float32) * np.float32(count)).astype(np.float32)
        tensors[name + ".counts"] = np.array([count], dtype=np.float32)
    GL.write_f32(path, {"general.type": "imatrix", "imatrix.datasets": ["test"], "imatrix.chunk_count": count,
                        "imatrix.chunk_size": chunk_size}, tensors)
