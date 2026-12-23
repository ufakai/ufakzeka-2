"""The whole model under the simulator: every HF parameter is bound to its GGUF tensor and ggml type (type_map), and
`apply` puts llama.cpp's dequantised weights into the parameters in place, keeping the fp32 master weights aside for
`restore`. A training step is: apply, forward and backward with the quantised weights, restore, optimiser step on the
masters. The gradient taken at the quantised weights is applied to the master weights unchanged: the
straight-through estimator (identical to `ggml_sim.ste`, without an autograd node per weight). Tensors the GGUF keeps
unquantised (norms, the short convolution, A_log, dt_bias) get the bf16 rounding of the export.

Two modes per type: exact (the full scale search, `ggml_sim.quantize`) and cached (the search's result from the last
refresh, codes recomputed for the current weights, `ggml_sim.quantize_with_scales`). `refresh` runs the exact search
and stores the scales; `apply(exact=False)` uses them. Types without a cached path (Q4_0 and Q8_0 without an
importance matrix, Q4_1) always run exactly. The cache lives in persistent buffers of a submodule `qad_cache` added
to the model, so a checkpoint's model.pt carries it and a resumed run continues with the same scales;
`detach_cache` removes it before the HF export.

Work is batched: the rows of all parameters with the same (type, row length, importance or not) are quantised
together in chunks of at most `chunk_elems` values (blocks never cross rows, so this equals tensor-by-tensor
quantisation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import ggml_sim as G
from . import type_map as TM

DRIFT_FIELDS = ("d", "dmin", "scales", "iscale")


@dataclass
class Entry:
    name: str                    # HF parameter name
    gguf: str
    qtype: str                   # ggml type, or BF16 / F32 for unquantised tensors
    rows: int
    cols: int
    imatrix: torch.Tensor | None


@dataclass
class Seg:
    entry: int
    r0: int
    r1: int


class QuantPlan:
    def __init__(self, model: torch.nn.Module, cfg: dict, opt: TM.Options, imatrix: dict | None = None,
                 chunk_elems: int = 1 << 25, cache: bool = True):
        self.opt = opt
        self.chunk_elems = chunk_elems
        layout = TM.qwen35_layout(cfg)
        self.types = TM.assign_types(layout, opt)
        params = dict(model.named_parameters())
        self.params = params
        dev = next(model.parameters()).device
        self.entries: list[Entry] = []
        seen = set()
        for t in layout:
            ty = self.types[t.name]
            im = None
            if ty in G.BLOCK and opt.imatrix and imatrix is not None and t.name in imatrix and ty != "Q8_0":
                im = torch.as_tensor(np.asarray(imatrix[t.name], np.float32), device=dev)
                if im.numel() != t.ne[0]:
                    raise ValueError(f"imatrix of {t.name} has {im.numel()} values, the tensor's rows {t.ne[0]}")
            if ty in G.BLOCK and opt.imatrix and imatrix is not None and t.name not in imatrix \
                    and t.name != "token_embd.weight":
                raise ValueError(f"no importance values for {t.name}")
            for hn in t.hf:
                if hn not in params:
                    raise KeyError(f"{hn} ({t.name}) is not a model parameter")
                p = params[hn]
                rows = p.shape[0]
                cols = int(np.prod(p.shape[1:])) if p.ndim > 1 else 1
                if ty in G.BLOCK and cols != t.ne[0]:
                    raise ValueError(f"{hn}: row length {cols}, GGUF ne0 {t.ne[0]}")
                self.entries.append(Entry(hn, t.name, ty, rows, cols, im))
                seen.add(hn)
        missing = sorted(set(params) - seen)
        if missing:
            raise ValueError(f"parameters without a GGUF tensor: {missing[:8]}")
        self.quantised = [i for i, e in enumerate(self.entries) if e.qtype in G.BLOCK]
        self.plain = [i for i, e in enumerate(self.entries) if e.qtype not in G.BLOCK]
        self.chunks = self._plan_chunks()
        self.use_cache = cache
        self.holder = None
        self.refreshed = False
        self.drift = {"blocks": 0, "changed": 0}
        if cache:
            self.holder = torch.nn.Module()
            model.add_module("qad_cache", self.holder)
            self.prepare_cache_buffers()

    # ---------------------------------------------------------------- planning
    def _plan_chunks(self) -> list[tuple[tuple, list[Seg]]]:
        groups: dict[tuple, list[int]] = {}
        for i in self.quantised:
            e = self.entries[i]
            groups.setdefault((e.qtype, e.cols, e.imatrix is not None), []).append(i)
        chunks = []
        for key, idx in sorted(groups.items(), key=lambda kv: kv[0]):
            cur, n = [], 0
            for i in idx:
                e = self.entries[i]
                step = max(1, self.chunk_elems // e.cols)
                for r0 in range(0, e.rows, step):
                    r1 = min(e.rows, r0 + step)
                    if cur and n + (r1 - r0) * e.cols > self.chunk_elems:
                        chunks.append((key, cur))
                        cur, n = [], 0
                    cur.append(Seg(i, r0, r1))
                    n += (r1 - r0) * e.cols
            if cur:
                chunks.append((key, cur))
        return chunks

    def summary(self) -> dict:
        by: dict[str, int] = {}
        for e in self.entries:
            by[e.qtype] = by.get(e.qtype, 0) + e.rows * e.cols
        return {"types": by, "chunks": len(self.chunks), "imatrix": self.opt.imatrix,
                "cached_types": sorted({e.qtype for e in self.entries if e.qtype in G.BLOCK
                                        and G.has_cache(e.qtype, e.imatrix is not None)}) if self.use_cache else []}

    # ---------------------------------------------------------------- cache buffers
    def _bname(self, i: int, field: str) -> str:
        return f"e{i}__{field}"

    def _load(self, i: int, fields: list[str]) -> dict:
        out = {}
        for k in fields:
            v = getattr(self.holder, self._bname(i, k))
            out[k] = v.to(torch.int32) if k == "scales" else v
        return out

    def cache_fields(self, qtype: str, imatrix: bool) -> list[str]:
        if qtype in ("Q4_K", "Q5_K"):
            return ["d", "dmin", "scales"]
        if qtype in ("Q3_K", "Q6_K"):
            return ["d", "scales"]
        if qtype == "Q4_0" and imatrix:
            return ["iscale", "sigma2"]
        return []

    def prepare_cache_buffers(self):
        """Empty buffers of the right shapes, so a checkpoint's model.pt (which holds them) loads into the model."""
        if not self.use_cache:
            return
        dev = next(iter(self.params.values())).device
        for i in self.quantised:
            e = self.entries[i]
            if not G.has_cache(e.qtype, e.imatrix is not None):
                continue
            nb = e.rows * e.cols // G.BLOCK[e.qtype]
            shapes = {"d": ((nb,), torch.float16), "dmin": ((nb,), torch.float16),
                      "scales": ((16 if e.qtype == "Q6_K" else 12, nb),
                                 torch.int8 if e.qtype == "Q6_K" else torch.uint8),
                      "iscale": ((nb,), torch.float32), "sigma2": ((nb,), torch.float32)}
            for k in self.cache_fields(e.qtype, e.imatrix is not None):
                shp, dt = shapes[k]
                self.holder.register_buffer(self._bname(i, k), torch.zeros(shp, dtype=dt, device=dev), persistent=True)

    def mark_loaded(self):
        self.refreshed = True

    def detach_cache(self, model: torch.nn.Module):
        if self.holder is not None and hasattr(model, "qad_cache"):
            del model.qad_cache

    # ---------------------------------------------------------------- the per-step work
    def _chunk_input(self, segs: list[Seg]):
        xs, ims = [], []
        for s in segs:
            e = self.entries[s.entry]
            p = self.params[e.name]
            xs.append(G.bf16_round(p.data.reshape(e.rows, e.cols)[s.r0:s.r1].float()))
            if e.imatrix is not None:
                ims.append(e.imatrix.reshape(1, e.cols).expand(s.r1 - s.r0, e.cols))
        x = torch.cat(xs) if len(xs) > 1 else xs[0]
        im = (torch.cat(ims) if len(ims) > 1 else ims[0]).contiguous() if ims else None
        return x.contiguous(), im

    def _block_ranges(self, segs: list[Seg], qtype: str):
        n = G.BLOCK[qtype]
        out, at = [], 0
        for s in segs:
            e = self.entries[s.entry]
            nb = (s.r1 - s.r0) * e.cols // n
            out.append((at, at + nb, s.r0 * e.cols // n, s.r1 * e.cols // n))
            at += nb
        return out

    @torch.no_grad()
    def apply(self, exact: bool = False, update_cache: bool = True) -> dict:
        """Quantised weights into the parameters; returns the master weights for `restore`. `exact` runs the full
        search (and, with `update_cache`, stores its scales); otherwise cached types use the stored scales."""
        stash = {e.name: self.params[e.name].data.clone() for e in self.entries}
        if self.use_cache and not exact and not self.refreshed:
            raise RuntimeError("cached apply before the first refresh")
        for key, segs in self.chunks:
            qtype, cols, has_im = key
            x, im = self._chunk_input(segs)
            cached = self.use_cache and G.has_cache(qtype, has_im)
            ranges = self._block_ranges(segs, qtype)
            if exact or not cached:
                q = G.quantize(x, qtype, im)
                if cached and update_cache:
                    self._save_chunk(segs, ranges, q)
            else:
                fields = self.cache_fields(qtype, has_im)
                parts = {k: [] for k in fields}
                for s, (a, b, c0, c1) in zip(segs, ranges):
                    f = self._load(s.entry, fields)
                    for k in fields:
                        parts[k].append(f[k][..., c0:c1])
                cache = {k: torch.cat(v, dim=-1) for k, v in parts.items()}
                q = G.quantize_with_scales(x, qtype, cache, im)
            y = G.dequantize(q)
            r = 0
            for s in segs:
                e = self.entries[s.entry]
                n = s.r1 - s.r0
                p = self.params[e.name]
                p.data.reshape(e.rows, e.cols)[s.r0:s.r1].copy_(y[r:r + n])
                r += n
        for i in self.plain:
            p = self.params[self.entries[i].name]
            p.data.copy_(G.bf16_round(p.data.float()).to(p.dtype))
        if exact and update_cache and self.use_cache:
            self.refreshed = True
        return stash

    def _save_chunk(self, segs, ranges, q: G.QTensor):
        """Split a chunk's search result into its entries' cache buffers, counting the blocks whose choice changed
        since the last refresh (`drift`: d, dmin and the sub-block scales of K types, the candidate of Q4_0)."""
        f = G.cached_scales(q)
        for s, (a, b, c0, c1) in zip(segs, ranges):
            diff = None
            for k, v in f.items():
                buf = getattr(self.holder, self._bname(s.entry, k))
                vv = v[..., a:b]
                if k == "scales":
                    vv = vv.to(buf.dtype)
                if self.refreshed and k in DRIFT_FIELDS:
                    d = buf[..., c0:c1] != vv
                    d = d if d.dim() == 1 else d.any(0)
                    diff = d if diff is None else (diff | d)
                buf[..., c0:c1].copy_(vv)
            if diff is not None:
                self.drift["blocks"] += diff.numel()
                self.drift["changed"] += int(diff.sum())

    def take_drift(self) -> dict:
        """The drift counted by the refreshes since the last call, and reset."""
        d = dict(self.drift, share=self.drift["changed"] / max(1, self.drift["blocks"]))
        self.drift = {"blocks": 0, "changed": 0}
        return d

    @torch.no_grad()
    def restore(self, stash: dict):
        for name, v in stash.items():
            self.params[name].data.copy_(v)


@torch.no_grad()
def device_parity(plan: QuantPlan, rows: int = 64) -> list[str]:
    """The exact simulator on the training device against the CPU on the first rows of one tensor per group: the
    block bytes must be identical (the CPU result is the one the tests compare with llama.cpp)."""
    fails = []
    done = set()
    for key, segs in plan.chunks:
        if key in done:
            continue
        done.add(key)
        e = plan.entries[segs[0].entry]
        p = plan.params[e.name]
        x = G.bf16_round(p.data.reshape(e.rows, e.cols)[:rows].float()).contiguous()
        im = None if e.imatrix is None else e.imatrix
        a = G.to_bytes(G.quantize(x, e.qtype, im))
        b = G.to_bytes(G.quantize(x.cpu(), e.qtype, None if im is None else im.cpu()))
        if a != b:
            fails.append(f"{e.name} ({e.qtype}): device and CPU simulator bytes differ")
    return fails
