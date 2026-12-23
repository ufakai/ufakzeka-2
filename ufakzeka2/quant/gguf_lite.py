"""A small GGUF (version 3) reader and an F32-only writer, so the verifier and the importance-matrix loader need no
gguf package in the training image. Reads the header, the key-value pairs, the tensor table and each tensor's raw
bytes (memory-mapped); checked against gguf-py on converted and quantised files in tests/quant."""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

# ggml type id -> (name, bytes per block, values per block)
TYPES = {0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32), 6: ("Q5_0", 22, 32),
         7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256),
         12: ("Q4_K", 144, 256), 13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 30: ("BF16", 2, 1)}
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


@dataclass
class Tensor:
    name: str
    shape: tuple[int, ...]       # ne0 first
    type_id: int
    offset: int
    data: np.ndarray | None = None

    @property
    def type_name(self) -> str:
        return TYPES.get(self.type_id, (f"type{self.type_id}",))[0]

    @property
    def nbytes(self) -> int:
        _, bs, n = TYPES[self.type_id]
        return int(np.prod(self.shape)) // n * bs


class Reader:
    def __init__(self, path: str):
        self.path = path
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.pos = 0
        if bytes(self.mm[:4]) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        self.pos = 4
        self.version = self._u("<I")
        if self.version != 3:
            raise ValueError(f"{path}: GGUF version {self.version}, expected 3")
        n_t, n_kv = self._u("<Q"), self._u("<Q")
        self.kv = {}
        for _ in range(n_kv):
            k = self._str()
            self.kv[k] = self._value(self._u("<I"))
        self.tensors: list[Tensor] = []
        for _ in range(n_t):
            name = self._str()
            nd = self._u("<I")
            shape = tuple(self._u("<Q") for _ in range(nd))
            tid = self._u("<I")
            off = self._u("<Q")
            self.tensors.append(Tensor(name, shape, tid, off))
        align = int(self.kv.get("general.alignment", 32))
        self.data_start = (self.pos + align - 1) // align * align
        for t in self.tensors:
            if t.type_id in TYPES:
                a = self.data_start + t.offset
                t.data = self.mm[a:a + t.nbytes]

    def _u(self, fmt):
        n = struct.calcsize(fmt)
        v = struct.unpack(fmt, bytes(self.mm[self.pos:self.pos + n]))[0]
        self.pos += n
        return v

    def _str(self) -> str:
        n = self._u("<Q")
        s = bytes(self.mm[self.pos:self.pos + n]).decode("utf-8", errors="replace")
        self.pos += n
        return s

    def _value(self, t: int):
        if t in _SCALAR:
            return self._u(_SCALAR[t])
        if t == 8:
            return self._str()
        if t == 9:
            et, n = self._u("<I"), self._u("<Q")
            return [self._value(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {t}")

    def by_name(self) -> dict[str, Tensor]:
        return {t.name: t for t in self.tensors}

    def f32(self, name: str) -> np.ndarray:
        t = self.by_name()[name]
        if t.type_id != 0:
            raise ValueError(f"{name} is {t.type_name}, not F32")
        return np.frombuffer(bytes(t.data), dtype="<f4").reshape(t.shape[::-1])


def write_f32(path: str, kv: dict, tensors: dict[str, np.ndarray], align: int = 32):
    """A GGUF v3 file with string, uint32 and string-array values and F32 tensors (tests and toy imatrix files)."""
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def val(v) -> bytes:
        if isinstance(v, str):
            return struct.pack("<I", 8) + s(v)
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        if isinstance(v, int):
            return struct.pack("<II", 4, v)
        if isinstance(v, list) and all(isinstance(x, str) for x in v):
            return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
        raise TypeError(type(v))

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    head += b"".join(s(k) + val(v) for k, v in kv.items())
    blobs, off = [], 0
    infos = b""
    for name, a in tensors.items():
        a = np.ascontiguousarray(a, dtype="<f4")
        shape = a.shape[::-1]
        infos += s(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape) + \
            struct.pack("<IQ", 0, off)
        b = a.tobytes()
        pad = (-len(b)) % align
        blobs.append(b + b"\0" * pad)
        off += len(b) + pad
    head += infos
    head += b"\0" * ((-len(head)) % align)
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b)
