"""llama.cpp itself as the oracle: `ggml_quantize_chunk` (the call `llama-quantize` makes per tensor) and the
`dequantize_row_*` routines of a built libggml-base, through ctypes. CPU only, no model-sized data.

The library path comes from `Z2_GGML_LIB`, else the build under work/qad_sim (llama.cpp built at
the pinned commit). `available()` says whether it can be loaded; tests skip when it cannot.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np

from .ggml_sim import BYTES, BLOCK, GGML_TYPE_ID

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_LIBS = {
    "nocontract": os.path.join(ROOT, "work/qad_sim/llama.cpp/build-nocontract/bin"),
    "default": os.path.join(ROOT, "work/qad_sim/llama.cpp/build-default/bin"),
}
_LIBS: dict[str, ctypes.CDLL] = {}


def lib_path(build: str = "nocontract") -> str:
    env = os.environ.get("Z2_GGML_LIB" if build == "nocontract" else "Z2_GGML_LIB_DEFAULT")
    if env:
        return env
    d = DEFAULT_LIBS[build]
    for name in ("libggml-base.dylib", "libggml-base.so"):
        if os.path.exists(os.path.join(d, name)):
            return os.path.join(d, name)
    return os.path.join(d, "libggml-base.so")


def load(build: str = "nocontract") -> ctypes.CDLL:
    if build not in _LIBS:
        lib = ctypes.CDLL(lib_path(build))
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                            ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        for t in BLOCK:
            fn = getattr(lib, f"dequantize_row_{t.lower().replace('_k', '_K')}")
            fn.restype = None
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        _LIBS[build] = lib
    return _LIBS[build]


def available(build: str = "nocontract") -> bool:
    try:
        load(build)
        return True
    except OSError:
        return False


def quantize(x: np.ndarray, qtype: str, imatrix: np.ndarray | None = None, build: str = "nocontract") -> bytes:
    """`ggml_quantize_chunk(type, x, dst, 0, rows, cols, imatrix)` of a float32 [rows, cols] array."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, cols = x.shape
    out = np.zeros(rows * cols // BLOCK[qtype] * BYTES[qtype], dtype=np.uint8)
    im = None if imatrix is None else np.ascontiguousarray(imatrix, dtype=np.float32)
    n = load(build).ggml_quantize_chunk(GGML_TYPE_ID[qtype], x.ctypes.data, out.ctypes.data, 0, rows, cols,
                                        None if im is None else im.ctypes.data)
    if n != out.nbytes:
        raise RuntimeError(f"ggml_quantize_chunk wrote {n} bytes, expected {out.nbytes}")
    return out.tobytes()


def dequantize(data: bytes, qtype: str, n: int, build: str = "nocontract") -> np.ndarray:
    """`dequantize_row_<type>` over n values."""
    src = np.frombuffer(data, dtype=np.uint8).copy()
    y = np.zeros(n, dtype=np.float32)
    getattr(load(build), f"dequantize_row_{qtype.lower().replace('_k', '_K')}")(src.ctypes.data, y.ctypes.data, n)
    return y
