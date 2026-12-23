"""Exact PyTorch simulators of llama.cpp's reference weight quantisers, for quantisation-aware distillation (stage 7).

Ported from ggml/src/ggml-quants.c of llama.cpp b13269 (commit 467be7e230bcba3ba9464fd6b3e594b3c6ed1beb, MIT licence,
Copyright (c) 2023-2026 The ggml authors; the notice is kept in ufakzeka2/quant/LICENSE.llama.cpp). Each function names
the C routine it reproduces. Types: Q4_0, Q4_1, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, each without an importance matrix (the
`*_ref` routines, which `ggml_quantize_chunk` calls when no imatrix is given) and with one (the `*_impl` routines).

Exactness. The output is the dequantised tensor llama.cpp would hold, computed with the same float32 operations in the
same order as the C code compiled without floating-point contraction (`-ffp-contract=off`, which is what an x86-64
build without FMA in its baseline produces; an arm64 build contracts a*b+c into fused multiply-adds by default and can
differ in rare blocks). Rules that make it exact:
- every sum the C code accumulates in a loop is accumulated here element by element in the same order (`seqsum`),
  never with a tree reduction;
- products and sums are separate tensor operations (one rounding each), constants are float32 values computed with
  numpy float32 scalars exactly as the C expression groups them;
- `nearest_int` is the C bit trick itself (float add of 1.5 * 2^23, then bit masks), so even out-of-range inputs give
  the C result; float16 conversion is IEEE round-to-nearest-even with subnormals, like ggml's `GGML_FP32_TO_FP16`;
- data-dependent branches become masks; a block that would `break` out of an iterative refinement keeps running the
  remaining passes, which leave it unchanged (a pass with no change leaves the state as it found it);
- unsigned and signed byte stores wrap as in C where the code stores an int into a uint8_t or int8_t.
Only elementwise operations whose CPU and CUDA kernels are IEEE-exact are used (add, sub, mul, div, abs, comparisons,
where, min/max; square roots through `sqrt32`, divisions by a constant through `div_c`), so a GPU run gives the same bits as the CPU run the tests compare with
llama.cpp.
Inputs must be finite.

Layout: a quantised tensor is cut into blocks along its rows (32 or 256 values); work tensors are [n, B] (position in
the block, block), so each per-position step reads contiguous memory.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

PIN = "b13269 467be7e230bcba3ba9464fd6b3e594b3c6ed1beb"
QK_K = 256
GROUP_MAX_EPS = float(np.float32(1e-15))
F32 = torch.float32
BLOCK = {"Q4_0": 32, "Q4_1": 32, "Q8_0": 32, "Q3_K": QK_K, "Q4_K": QK_K, "Q5_K": QK_K, "Q6_K": QK_K}
BYTES = {"Q4_0": 18, "Q4_1": 20, "Q8_0": 34, "Q3_K": 110, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210}
GGML_TYPE_ID = {"F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q8_0": 8, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14,
                "BF16": 30}
SUPPORTED = tuple(BLOCK)


def c32(v) -> float:
    """A float32 constant as a Python float (exactly representable, so a tensor op uses this very value)."""
    return float(np.float32(v))


# ---------------------------------------------------------------- primitives

def nearest_int(f: torch.Tensor) -> torch.Tensor:
    """ggml's `nearest_int`: (f + 12582912.f) as bits, & 0x7fffff, - 0x400000 (int32)."""
    v = (f + 12582912.0).contiguous()
    return (v.view(torch.int32) & 0x007FFFFF) - 0x00400000


def sqrt32(x: torch.Tensor) -> torch.Tensor:
    """C `sqrtf`, correctly rounded on every device: the float64 root rounded to float32 (a binary64 root within one
    ulp of the true value never rounds to another float32 than the exact root does). torch's float32 sqrt on x86-64 CPU
    wheels is not correctly rounded (measured with torch 2.14.1+cpu: 17% of 4M random values differ from the
    correctly rounded root)."""
    return torch.sqrt(x.to(torch.float64)).to(F32)


def div_c(t: torch.Tensor, c: float) -> torch.Tensor:
    """C `t / c` for a float32 constant c, a true division on every device: with a Python number as the divisor,
    PyTorch's CUDA kernel multiplies by its reciprocal (the device parity check failed on Q8_0 and on Q4_0
    with an importance matrix), so the divisor is a tensor of the same value."""
    return t / torch.full_like(t, c)


def seqsum(t: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """Sum along `dim` in index order starting from +0.0, one rounding per addition (the C `s += t[i]` loop)."""
    t = t.movedim(dim, 0)
    s = torch.zeros(t.shape[1:], dtype=t.dtype, device=t.device)
    for i in range(t.shape[0]):
        s = s + t[i]
    return s


def fp16(x: torch.Tensor) -> torch.Tensor:
    """GGML_FP32_TO_FP16 (round to nearest even, subnormals kept; a NaN becomes 0x7E00 with its sign): the float16
    tensor."""
    h = x.to(torch.float16)
    nan = torch.isnan(x)
    if bool(nan.any()):
        canon = torch.where(torch.signbit(x), -32256, 32256).to(torch.int16).view(torch.float16)  # 0xFE00, 0x7E00
        h = torch.where(nan, canon, h)
    return h


def u8(i: torch.Tensor) -> torch.Tensor:
    """An int stored into a uint8_t."""
    return i & 0xFF


def i8(i: torch.Tensor) -> torch.Tensor:
    """An int stored into an int8_t."""
    return ((i + 128) & 0xFF) - 128


def absmax_first(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`for i: ax = fabsf(x[i]); if (ax > amax) { amax = ax; max = x[i]; }` from amax = max = 0: (amax, max).
    A NaN never wins the comparison, so it counts as 0 here."""
    ax = x.abs()
    ax = torch.where(torch.isnan(ax), torch.zeros_like(ax), ax)
    amax = ax.amax(dim=0)
    n = x.shape[0]
    pos = torch.arange(n, device=x.device).unsqueeze(1).expand_as(x)
    first = torch.where((ax == amax.unsqueeze(0)) & (ax > 0), pos, n).amin(dim=0)
    mx = torch.gather(x, 0, first.clamp(max=n - 1).unsqueeze(0)).squeeze(0)
    mx = torch.where(amax > 0, mx, torch.zeros_like(mx))
    return amax, mx


def run_min(x: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """`m = start; for i: if (x[i] < m) m = x[i];` (sequential, so the sign of a zero is the C one)."""
    m = start
    for i in range(x.shape[0]):
        m = torch.where(x[i] < m, x[i], m)
    return m


def run_max(x: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """`m = start; for i: if (x[i] > m) m = x[i];`"""
    m = start
    for i in range(x.shape[0]):
        m = torch.where(x[i] > m, x[i], m)
    return m


def run_max_macro(x: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """`m = start; for i: m = MAX(m, x[i]);` with ggml's `MAX(a, b) ((a) > (b) ? (a) : (b))`."""
    m = start
    for i in range(x.shape[0]):
        m = torch.where(m > x[i], m, x[i])
    return m


def full(like: torch.Tensor, v: float) -> torch.Tensor:
    return torch.full_like(like, v)


# ---------------------------------------------------------------- the search routines of ggml-quants.c

def make_qx_quants(x: torch.Tensor, nmax: int, qw: torch.Tensor | None, return_iscale: bool = False):
    """`make_qx_quants(n, nmax, x, L, rmse_type=1, qw)`; qw None means weights x*x. Returns (scale [B], L [n,B]),
    and the inverse scale of the chosen candidate when asked."""
    amax, mx = absmax_first(x)
    zero = amax < GROUP_MAX_EPS
    w = x * x if qw is None else qw
    wx = w * x
    iscale = full(mx, float(-nmax)) / mx
    l = nearest_int(iscale.unsqueeze(0) * x).clamp(-nmax, nmax - 1)
    lf = l.to(F32)
    s = seqsum(torch.stack([wx * lf, (w * lf) * lf]), dim=1)
    sumlx, suml2 = s[0], s[1]
    scale = torch.where(suml2 != 0, sumlx / suml2, torch.zeros_like(sumlx))
    best = scale * sumlx
    L = l + nmax
    for is_ in range(-9, 10):
        if is_ == 0:
            continue
        c = -(np.float32(nmax) + np.float32(0.1) * np.float32(is_))
        isc = full(mx, float(c)) / mx
        l = nearest_int(isc.unsqueeze(0) * x).clamp(-nmax, nmax - 1)
        lf = l.to(F32)
        s = seqsum(torch.stack([wx * lf, (w * lf) * lf]), dim=1)
        slx, sl2 = s[0], s[1]
        better = (sl2 > 0) & (slx * slx > best * sl2)
        L = torch.where(better.unsqueeze(0), l + nmax, L)
        scale = torch.where(better, slx / sl2, scale)
        best = torch.where(better, scale * slx, best)
        iscale = torch.where(better, isc, iscale)
    scale = torch.where(zero, torch.zeros_like(scale), scale)
    L = torch.where(zero.unsqueeze(0), torch.zeros_like(L), L)
    if return_iscale:
        return scale, L, torch.where(zero, torch.zeros_like(iscale), iscale)
    return scale, L


def make_q3_quants(x: torch.Tensor, nmax: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`make_q3_quants(n, nmax, x, L, do_rmse=true)`. Returns (scale [B], L [n,B] with the +nmax offset)."""
    amax, mx = absmax_first(x)
    zero = amax < GROUP_MAX_EPS
    iscale = full(mx, float(-nmax)) / mx
    L = nearest_int(iscale.unsqueeze(0) * x).clamp(-nmax, nmax - 1)
    w = x * x
    wx = w * x
    lf = L.to(F32)
    s = seqsum(torch.stack([wx * lf, (w * lf) * lf]), dim=1)
    sumlx, suml2 = s[0], s[1]
    n = x.shape[0]
    for _itry in range(5):
        for i in range(n):
            Li = L[i]
            Lf = Li.to(F32)
            slx = sumlx - wx[i] * Lf
            pos = slx > 0
            sl2 = suml2 - (w[i] * Lf) * Lf
            new_l = nearest_int((x[i] * sl2) / slx).clamp(-nmax, nmax - 1)
            nf = new_l.to(F32)
            slx2 = slx + wx[i] * nf
            sl22 = sl2 + (w[i] * nf) * nf
            acc = pos & (new_l != Li) & (sl22 > 0) & ((slx2 * slx2) * suml2 > (sumlx * sumlx) * sl22)
            L[i] = torch.where(acc, new_l, Li)
            sumlx = torch.where(acc, slx2, sumlx)
            suml2 = torch.where(acc, sl22, suml2)
    scale = torch.where(suml2 > 0, sumlx / suml2, torch.zeros_like(sumlx))
    scale = torch.where(zero, torch.zeros_like(scale), scale)
    L = torch.where(zero.unsqueeze(0), torch.zeros_like(L), L + nmax)
    return scale, L


def _qkx_init(x: torch.Tensor, w: torch.Tensor):
    """The shared head of make_qkx2_quants and make_qkx3_quants: min, max, sum_w, sum_x."""
    mn = run_min(x[1:], x[0].clone())
    mx = run_max(x[1:], x[0].clone())
    sum_w = w[0].clone()
    for i in range(1, x.shape[0]):
        sum_w = sum_w + w[i]
    wx = w * x
    sum_x = wx[0].clone()  # sum_x = sum_w * x[0] with sum_w == w[0] at that point
    for i in range(1, x.shape[0]):
        sum_x = sum_x + wx[i]
    return mn, mx, sum_w, sum_x


def make_qkx2_quants(x: torch.Tensor, w: torch.Tensor, nmax: int, rmin: float, rdelta: float, nstep: int):
    """`make_qkx2_quants(n, nmax, x, weights, L, &the_min, Laux, rmin, rdelta, nstep, use_mad=false)`.
    Returns (scale [B], the_min [B], L [n,B] int32)."""
    mn, mx, sum_w, sum_x = _qkx_init(x, w)
    mn = torch.where(mn > 0, torch.zeros_like(mn), mn)
    flat = mx == mn
    mn0 = mn
    iscale = full(mx, float(nmax)) / (mx - mn)
    scale = full(mx, 1.0) / iscale
    L = nearest_int(iscale.unsqueeze(0) * (x - mn.unsqueeze(0))).clamp(0, nmax)
    diff = (scale.unsqueeze(0) * L.to(F32) + mn.unsqueeze(0)) - x
    best = seqsum(w * (diff * diff))
    for is_ in range(nstep + 1):
        c = np.float32(rmin) + np.float32(rdelta) * np.float32(is_) + np.float32(nmax)
        isc = full(mx, float(c)) / (mx - mn)
        l = nearest_int(isc.unsqueeze(0) * (x - mn.unsqueeze(0))).clamp(0, nmax)
        lf = l.to(F32)
        wl = w * lf
        s = seqsum(torch.stack([wl, wl * lf, wl * x]), dim=1)
        sum_l, sum_l2, sum_xl = s[0], s[1], s[2]
        D = sum_w * sum_l2 - sum_l * sum_l
        ok = D > 0
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / D
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D
        pos = this_min > 0
        this_min = torch.where(pos, torch.zeros_like(this_min), this_min)
        this_scale = torch.where(pos, sum_xl / sum_l2, this_scale)
        diff = (this_scale.unsqueeze(0) * lf + this_min.unsqueeze(0)) - x
        cur = seqsum(w * (diff * diff))
        take = ok & (cur < best)
        L = torch.where(take.unsqueeze(0), l, L)
        best = torch.where(take, cur, best)
        scale = torch.where(take, this_scale, scale)
        mn = torch.where(take, this_min, mn)
    scale = torch.where(flat, torch.zeros_like(scale), scale)
    L = torch.where(flat.unsqueeze(0), torch.zeros_like(L), L)
    return scale, -torch.where(flat, mn0, mn), L


def make_qkx3_quants(x: torch.Tensor, w: torch.Tensor, nmax: int, rmin: float, rdelta: float, nstep: int):
    """`make_qkx3_quants(n, nmax, x, weights, L, &the_min, Laux, rmin, rdelta, nstep, use_mad=false)` with weights
    given. Returns (scale [B], the_min [B], L [n,B])."""
    mn, mx, sum_w, sum_x = _qkx_init(x, w)
    mn = torch.where(mn > 0, torch.zeros_like(mn), mn)
    flat = mx <= mn
    mn0 = mn
    iscale = full(mx, float(nmax)) / (mx - mn)
    scale = full(mx, 1.0) / iscale
    L = nearest_int(iscale.unsqueeze(0) * (x - mn.unsqueeze(0))).clamp(0, nmax)
    diff = (scale.unsqueeze(0) * L.to(F32) + mn.unsqueeze(0)) - x
    best = seqsum(w * (diff * diff))
    fn = float(nmax)
    for is_ in range(nstep + 1):
        c = np.float32(rmin) + np.float32(rdelta) * np.float32(is_) + np.float32(nmax)
        isc = full(mx, float(c)) / (mx - mn)
        v = isc.unsqueeze(0) * (x - mn.unsqueeze(0))
        l = torch.where(v > 0, nearest_int(torch.where(v < fn, v, torch.full_like(v, fn))), torch.zeros_like(v,
                                                                                                         dtype=torch.int32))
        lf = l.to(F32)
        wl = w * lf
        s = seqsum(torch.stack([wl, wl * lf, wl * x]), dim=1)
        sum_l, sum_l2, sum_xl = s[0], s[1], s[2]
        D = sum_w * sum_l2 - sum_l * sum_l
        ok = D > 0
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / D
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D
        pos = this_min > 0
        this_min = torch.where(pos, torch.zeros_like(this_min), this_min)
        this_scale = torch.where(pos, sum_xl / sum_l2, this_scale)
        diff = (this_scale.unsqueeze(0) * lf + this_min.unsqueeze(0)) - x
        cur = seqsum(w * (diff * diff))
        take = ok & (cur < best)
        L = torch.where(take.unsqueeze(0), u8(l), L)
        best = torch.where(take, cur, best)
        scale = torch.where(take, this_scale, scale)
        mn = torch.where(take, this_min, mn)
    scale = torch.where(flat, torch.zeros_like(scale), scale)
    L = torch.where(flat.unsqueeze(0), torch.zeros_like(L), L)
    return scale, -torch.where(flat, mn0, mn), L


def make_qp_quants(x: torch.Tensor, nmax: int, qw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`make_qp_quants(n, nmax, x, L, quant_weights)` (L is a uint8_t array). Returns (scale [B], L [n,B])."""
    n = x.shape[0]
    mx = run_max_macro(x, torch.zeros_like(x[0]))
    zero = mx < GROUP_MAX_EPS
    iscale = full(mx, float(nmax)) / mx
    L = u8(nearest_int(iscale.unsqueeze(0) * x))
    scale = full(mx, 1.0) / iscale
    diff = x - scale.unsqueeze(0) * L.to(F32)
    best = seqsum((qw * diff) * diff)
    for is_ in range(-4, 5):
        if is_ == 0:
            continue
        c = np.float32(0.1) * np.float32(is_) + np.float32(nmax)
        isc = full(mx, float(c)) / mx
        sc = full(mx, 1.0) / isc
        l = nearest_int(isc.unsqueeze(0) * x).clamp(max=nmax)
        diff = x - sc.unsqueeze(0) * l.to(F32)
        mse = seqsum((qw * diff) * diff)
        take = mse < best
        best = torch.where(take, mse, best)
        iscale = torch.where(take, isc, iscale)
    l = nearest_int(iscale.unsqueeze(0) * x).clamp(max=nmax)
    lf = l.to(F32)
    L = u8(l)
    wx = qw * x
    s = seqsum(torch.stack([wx * lf, (qw * lf) * lf]), dim=1)
    sumlx, suml2 = s[0], s[1]
    for _itry in range(5):
        for i in range(n):
            Lf = L[i].to(F32)
            slx = sumlx - wx[i] * Lf
            sl2 = suml2 - (qw[i] * Lf) * Lf
            pos = (slx > 0) & (sl2 > 0)
            new_l = nearest_int((x[i] * sl2) / slx).clamp(max=nmax)
            nf = new_l.to(F32)
            slx2 = slx + wx[i] * nf
            sl22 = sl2 + (qw[i] * nf) * nf
            acc = pos & (new_l != L[i]) & ((slx2 * slx2) * suml2 > (sumlx * sumlx) * sl22)
            L[i] = torch.where(acc, u8(new_l), L[i])
            sumlx = torch.where(acc, slx2, sumlx)
            suml2 = torch.where(acc, sl22, suml2)
    scale = torch.where(suml2 > 0, sumlx / suml2, torch.zeros_like(sumlx))
    scale = torch.where(zero, torch.zeros_like(scale), scale)
    L = torch.where(zero.unsqueeze(0), torch.zeros_like(L), L)
    return scale, L


# ---------------------------------------------------------------- the K-quant 6-bit scale packing

def pack_scales_k4(ls: torch.Tensor, lm: torch.Tensor) -> torch.Tensor:
    """The 12 scale bytes of Q4_K / Q5_K from 8 scales and 8 mins (uint8 values), as the quantisers write them."""
    q = torch.zeros((12,) + ls.shape[1:], dtype=torch.int32, device=ls.device)
    for j in range(8):
        if j < 4:
            q[j] = ls[j]
            q[j + 4] = lm[j]
        else:
            q[j + 4] = (ls[j] & 0xF) | ((lm[j] & 0xF) << 4)
            q[j - 4] = u8(q[j - 4] | ((ls[j] >> 4) << 6))
            q[j] = u8(q[j] | ((lm[j] >> 4) << 6))
    return q


def get_scale_min_k4(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`get_scale_min_k4` for j = 0..7: (sc [8,S], m [8,S])."""
    sc, m = [], []
    for j in range(8):
        if j < 4:
            sc.append(q[j] & 63)
            m.append(q[j + 4] & 63)
        else:
            sc.append((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4))
            m.append((q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    return torch.stack(sc), torch.stack(m)


def pack_scales_q3(l6: torch.Tensor) -> torch.Tensor:
    """The 12 scale bytes of Q3_K from 16 six-bit values (`l` already offset by 32)."""
    q = torch.zeros((12,) + l6.shape[1:], dtype=torch.int32, device=l6.device)
    for j in range(16):
        l = l6[j]
        if j < 8:
            q[j] = l & 0xF
        else:
            q[j - 8] = u8(q[j - 8] | ((l & 0xF) << 4))
        l = l >> 4
        q[j % 4 + 8] = u8(q[j % 4 + 8] | (l << (2 * (j // 4))))
    return q


def unpack_scales_q3(q: torch.Tensor) -> torch.Tensor:
    """The signed sub-block scales of Q3_K (`sc - 32` of the quantiser and the dequantiser): [16,S] int32."""
    out = []
    for j in range(16):
        lo = q[j] & 0xF if j < 8 else q[j - 8] >> 4
        out.append(i8(lo | (((q[8 + j % 4] >> (2 * (j // 4))) & 3) << 4)) - 32)
    return torch.stack(out)


# ---------------------------------------------------------------- per-type quantisers on blocks [n, B]

def _final_codes_k(x: torch.Tensor, L: torch.Tensor, d16: torch.Tensor, dmin16: torch.Tensor, sc: torch.Tensor,
                   m: torch.Tensor, nmax: int) -> torch.Tensor:
    """The last loop of the Q4_K / Q5_K quantisers: x [32, 8, S], L [32, 8, S], sc and m [8, S]."""
    d = d16.to(F32).unsqueeze(0) * sc.to(F32)
    dm = dmin16.to(F32).unsqueeze(0) * m.to(F32)
    l = nearest_int((x + dm.unsqueeze(0)) / d.unsqueeze(0)).clamp(0, nmax)
    return torch.where((d != 0).unsqueeze(0), l, L)


def _kquant_ref(xs: torch.Tensor, nmax: int, rmin: float, rdelta: float, nstep: int) -> dict:
    """quantize_row_q4_K_ref (nmax 15) and quantize_row_q5_K_ref (nmax 31). xs: [256, S]."""
    S = xs.shape[1]
    x = xs.reshape(8, 32, S).permute(1, 0, 2).reshape(32, 8 * S)
    sum_x2 = seqsum(x * x)
    av_x = sqrt32(div_c(sum_x2, 32.0))
    w = av_x.unsqueeze(0) + x.abs()
    scales, mins, L = make_qkx2_quants(x, w, nmax, rmin, rdelta, nstep)
    scales, mins = scales.reshape(8, S), mins.reshape(8, S)
    L = L.reshape(32, 8, S)
    zero = torch.zeros(S, dtype=F32, device=xs.device)
    max_scale = run_max(scales, zero)
    max_min = run_max(mins, zero)
    inv_scale = torch.where(max_scale > 0, full(max_scale, 63.0) / max_scale, zero)
    inv_min = torch.where(max_min > 0, full(max_min, 63.0) / max_min, zero)
    ls = u8(nearest_int(inv_scale.unsqueeze(0) * scales)).clamp(max=63)
    lm = u8(nearest_int(inv_min.unsqueeze(0) * mins)).clamp(max=63)
    q = pack_scales_k4(ls, lm)
    d16 = fp16(div_c(max_scale, 63.0))
    dmin16 = fp16(div_c(max_min, 63.0))
    sc, m = get_scale_min_k4(q)
    L = _final_codes_k(x.reshape(32, 8, S), L, d16, dmin16, sc, m, nmax)
    return {"d": d16, "dmin": dmin16, "scales": q, "L": L.permute(1, 0, 2).reshape(QK_K, S)}


def _kquant_impl(xs: torch.Tensor, qw: torch.Tensor, nmax: int, clamp_ls: bool) -> dict:
    """quantize_row_q4_K_impl (nmax 15) and quantize_row_q5_K_impl (nmax 31) with an importance matrix.
    xs, qw: [256, S]."""
    S = xs.shape[1]
    sum_x2 = seqsum(xs * xs)
    sigma2 = div_c(2.0 * sum_x2, float(QK_K))
    x = xs.reshape(8, 32, S).permute(1, 0, 2).reshape(32, 8 * S)
    q8 = qw.reshape(8, 32, S).permute(1, 0, 2).reshape(32, 8 * S)
    sig = sigma2.unsqueeze(0).expand(8, S).reshape(1, 8 * S)
    w = q8 * sqrt32(sig + x * x)
    sw = seqsum(w).reshape(8, S)
    scales, mins, L = make_qkx3_quants(x, w, nmax, -0.9, 0.05, 36)
    scales, mins = scales.reshape(8, S), mins.reshape(8, S)
    L = L.reshape(32, 8, S)
    d_block, Ls = make_qp_quants(scales, 63, sw)
    m_block, Lm = make_qp_quants(mins, 63, sw)
    if clamp_ls:
        Ls, Lm = Ls.clamp(max=63), Lm.clamp(max=63)
    q = pack_scales_k4(Ls, Lm)
    d16, dmin16 = fp16(d_block), fp16(m_block)
    sc, m = get_scale_min_k4(q)
    L = _final_codes_k(x.reshape(32, 8, S), L, d16, dmin16, sc, m, nmax)
    return {"d": d16, "dmin": dmin16, "scales": q, "L": L.permute(1, 0, 2).reshape(QK_K, S)}


def _q6k(xs: torch.Tensor, qw: torch.Tensor | None) -> dict:
    """quantize_row_q6_K_ref (qw None) and quantize_row_q6_K_impl (qw the importance matrix, used as given)."""
    S = xs.shape[1]
    x = xs.reshape(16, 16, S).permute(1, 0, 2).reshape(16, 16 * S)
    w = None if qw is None else qw.reshape(16, 16, S).permute(1, 0, 2).reshape(16, 16 * S)
    scales, L = make_qx_quants(x, 32, w)
    scales = scales.reshape(16, S)
    L = L.reshape(16, 16, S)
    amax, max_scale = absmax_first(scales)
    zero = amax < GROUP_MAX_EPS
    iscale = full(max_scale, -128.0) / max_scale
    d16 = fp16(full(iscale, 1.0) / iscale)
    sc = i8(nearest_int(iscale.unsqueeze(0) * scales).clamp(max=127))
    d = d16.to(F32).unsqueeze(0) * sc.to(F32)
    l = nearest_int(x.reshape(16, 16, S) / d.unsqueeze(0)).clamp(-32, 31) + 32
    L = torch.where((d != 0).unsqueeze(0), l, L)
    d16 = torch.where(zero, torch.zeros_like(d16), d16)
    sc = torch.where(zero.unsqueeze(0), torch.zeros_like(sc), sc)
    L = torch.where(zero.view(1, 1, S), torch.zeros_like(L), L)
    return {"d": d16, "scales": sc, "L": L.permute(1, 0, 2).reshape(QK_K, S)}


def _q3k_ref(xs: torch.Tensor) -> dict:
    """quantize_row_q3_K_ref."""
    S = xs.shape[1]
    x = xs.reshape(16, 16, S).permute(1, 0, 2).reshape(16, 16 * S)
    scales, L = make_q3_quants(x, 4)
    scales = scales.reshape(16, S)
    L = L.reshape(16, 16, S)
    _, max_scale = absmax_first(scales)
    nz = max_scale != 0
    iscale = full(max_scale, -32.0) / max_scale
    l = i8(nearest_int(iscale.unsqueeze(0) * scales)).clamp(-32, 31) + 32
    q = pack_scales_q3(l)
    q = torch.where(nz.unsqueeze(0), q, torch.zeros_like(q))
    d16 = torch.where(nz, fp16(full(iscale, 1.0) / iscale), torch.zeros(S, dtype=torch.float16, device=xs.device))
    return _q3k_tail(x.reshape(16, 16, S), L, d16, q)


def _q3k_impl(xs: torch.Tensor, qw: torch.Tensor) -> dict:
    """quantize_row_q3_K_impl with an importance matrix."""
    S = xs.shape[1]
    sum_x2 = seqsum(xs * xs)
    sigma2 = div_c(2.0 * sum_x2, float(QK_K))
    x = xs.reshape(16, 16, S).permute(1, 0, 2).reshape(16, 16 * S)
    q16 = qw.reshape(16, 16, S).permute(1, 0, 2).reshape(16, 16 * S)
    sig = sigma2.unsqueeze(0).expand(16, S).reshape(1, 16 * S)
    w = q16 * sqrt32(sig + x * x)
    sw = seqsum(w).reshape(16, S)
    scales, L = make_qx_quants(x, 4, w)
    scales = scales.reshape(16, S)
    L = L.reshape(16, 16, S)
    d_block, Ls = make_qx_quants(scales, 32, sw)
    q = pack_scales_q3(Ls)
    d16 = fp16(d_block)
    return _q3k_tail(x.reshape(16, 16, S), L, d16, q)


def _q3k_tail(x: torch.Tensor, L: torch.Tensor, d16: torch.Tensor, q: torch.Tensor) -> dict:
    """The shared end of the Q3_K quantisers: x and L [16, 16, S]."""
    S = x.shape[2]
    sc = unpack_scales_q3(q)
    d = d16.to(F32).unsqueeze(0) * sc.to(F32)
    l = nearest_int(x / d.unsqueeze(0)).clamp(-4, 3) + 4
    L = torch.where((d != 0).unsqueeze(0), l, L)
    return {"d": d16, "scales": q, "L": L.permute(1, 0, 2).reshape(QK_K, S)}


def _q4_0_ref(x: torch.Tensor) -> dict:
    """quantize_row_q4_0_ref. x [32, B]."""
    _, mx = absmax_first(x)
    d = div_c(mx, -8.0)
    idd = torch.where(d != 0, full(d, 1.0) / d, torch.zeros_like(d))
    v = x * idd.unsqueeze(0) + 8.5
    L = v.trunc().to(torch.int32).clamp(max=15)   # (int8_t)(x0 + 8.5f), then MIN(15, .)
    return {"d": fp16(d), "L": L}


def _q4_0_impl(x: torch.Tensor, qw: torch.Tensor, sigma2: torch.Tensor) -> dict:
    """quantize_row_q4_0_impl with an importance matrix. x, qw [32, B]; sigma2 [B] (its row's). Also returns the
    chosen inverse scale (`iscale`, 0 for an all-zero block) and sigma2 for the cached-scale variant."""
    w = qw * sqrt32(sigma2.unsqueeze(0) + x * x)
    d, L, isc = make_qx_quants(x, 8, w, return_iscale=True)
    return {"d": fp16(d), "L": L, "iscale": isc, "sigma2": sigma2}


def _q4_1_ref(x: torch.Tensor) -> dict:
    """quantize_row_q4_1_ref."""
    big = c32(np.finfo(np.float32).max)
    mn = run_min(x, full(x[0], big))
    mx = run_max(x, full(x[0], -big))
    d = div_c(mx - mn, 15.0)
    idd = torch.where(d != 0, full(d, 1.0) / d, torch.zeros_like(d))
    v = (x - mn.unsqueeze(0)) * idd.unsqueeze(0) + 0.5
    L = v.trunc().to(torch.int32).clamp(max=15)
    return {"d": fp16(d), "m": fp16(mn), "L": L}


def _q4_1_impl(x: torch.Tensor, qw: torch.Tensor, sigma2: torch.Tensor) -> dict:
    """quantize_row_q4_1_impl with an importance matrix."""
    w = qw * sqrt32(sigma2.unsqueeze(0) + x * x)
    d, the_min, L = make_qkx3_quants(x, w, 15, -0.9, 0.05, 36)
    return {"d": fp16(d), "m": fp16(-the_min), "L": L}


def _q8_0(x: torch.Tensor) -> dict:
    """quantize_row_q8_0_ref (also what quantize_q8_0 does with an importance matrix)."""
    amax = run_max_macro(x.abs(), torch.zeros_like(x[0]))
    d = div_c(amax, 127.0)
    idd = torch.where(d != 0, full(d, 1.0) / d, torch.zeros_like(d))
    v = x * idd.unsqueeze(0)
    t = v.trunc()
    r = t + torch.where((v - t).abs() >= 0.5, torch.sign(v), torch.zeros_like(v))   # roundf: ties away from zero
    return {"d": fp16(d), "L": r.to(torch.int32)}


# ---------------------------------------------------------------- tensor level

@dataclass
class QTensor:
    """A quantised tensor: its type, shape (rows, cols) and fields, all in the block-major [*, B] layout."""
    qtype: str
    shape: tuple[int, int]
    f: dict


def _blocks(x2: torch.Tensor, n: int) -> torch.Tensor:
    return x2.reshape(-1, n).t().contiguous()


def quantize(x2: torch.Tensor, qtype: str, imatrix: torch.Tensor | None = None,
             sigma2: torch.Tensor | None = None) -> QTensor:
    """`ggml_quantize_chunk(type, x, ..., nrows, n_per_row, imatrix)` of a float32 [rows, cols] tensor. `imatrix` is
    the tensor's importance vector [cols], or [rows, cols] when rows of several tensors are quantised together (each
    row with its own tensor's vector). `sigma2` [rows] replaces the per-row mean square of the Q4_0 / Q4_1 importance
    path (the cached-scale variant passes the refresh's values; None computes them exactly)."""
    if qtype not in BLOCK:
        raise ValueError(f"unsupported type {qtype}")
    if x2.dtype != F32 or x2.dim() != 2:
        raise ValueError("expected a 2-D float32 tensor")
    rows, cols = x2.shape
    n = BLOCK[qtype]
    if cols % n:
        raise ValueError(f"{qtype} needs a row length divisible by {n}, got {cols}")
    if imatrix is not None and (imatrix.shape not in ((cols,), (rows, cols)) or imatrix.dtype != F32):
        raise ValueError("imatrix must be float32 [cols] or [rows, cols]")
    xs = _blocks(x2, n)
    qw = None
    if imatrix is not None and qtype != "Q8_0":
        qw = imatrix.to(x2.device).reshape(-1, cols).expand(rows, cols)
        qw = _blocks(qw, n)
    if qtype in ("Q4_0", "Q4_1") and qw is not None:
        if sigma2 is None:
            sigma2 = row_sigma2(x2)
        sig = sigma2.unsqueeze(1).expand(rows, cols // n).reshape(-1)
        f = _q4_0_impl(xs, qw, sig) if qtype == "Q4_0" else _q4_1_impl(xs, qw, sig)
    elif qtype == "Q4_0":
        f = _q4_0_ref(xs)
    elif qtype == "Q4_1":
        f = _q4_1_ref(xs)
    elif qtype == "Q8_0":
        f = _q8_0(xs)
    elif qtype == "Q4_K":
        f = _kquant_ref(xs, 15, -1.0, 0.1, 20) if qw is None else _kquant_impl(xs, qw, 15, clamp_ls=False)
    elif qtype == "Q5_K":
        f = _kquant_ref(xs, 31, -0.5, 0.1, 15) if qw is None else _kquant_impl(xs, qw, 31, clamp_ls=True)
    elif qtype == "Q6_K":
        f = _q6k(xs, qw)
    elif qtype == "Q3_K":
        f = _q3k_ref(xs) if qw is None else _q3k_impl(xs, qw)
    return QTensor(qtype, (rows, cols), f)


def row_sigma2(x2: torch.Tensor) -> torch.Tensor:
    """`sum_x2 += x[j]*x[j]` over the whole row in order, then `/ n_per_row` (Q4_0 / Q4_1 importance path)."""
    return div_c(seqsum((x2 * x2).t()), float(x2.shape[1]))


def dequantize(q: QTensor) -> torch.Tensor:
    """`dequantize_row_<type>`: the float32 [rows, cols] tensor."""
    f, t = q.f, q.qtype
    rows, cols = q.shape
    if t in ("Q4_0", "Q8_0"):
        d = f["d"].to(F32).unsqueeze(0)
        v = (f["L"] - 8 if t == "Q4_0" else f["L"]).to(F32)
        y = v * d
    elif t == "Q4_1":
        y = f["L"].to(F32) * f["d"].to(F32).unsqueeze(0) + f["m"].to(F32).unsqueeze(0)
    elif t in ("Q4_K", "Q5_K"):
        S = f["L"].shape[1]
        sc, m = get_scale_min_k4(f["scales"])
        d1 = f["d"].to(F32).unsqueeze(0) * sc.to(F32)
        m1 = f["dmin"].to(F32).unsqueeze(0) * m.to(F32)
        L = f["L"].reshape(8, 32, S).to(F32)
        y = (d1.unsqueeze(1) * L - m1.unsqueeze(1)).reshape(QK_K, S)
    elif t == "Q6_K":
        S = f["L"].shape[1]
        dd = f["d"].to(F32).unsqueeze(0) * f["scales"].to(F32)
        y = (dd.unsqueeze(1) * (f["L"] - 32).reshape(16, 16, S).to(F32)).reshape(QK_K, S)
    elif t == "Q3_K":
        S = f["L"].shape[1]
        dl = f["d"].to(F32).unsqueeze(0) * unpack_scales_q3(f["scales"]).to(F32)
        y = (dl.unsqueeze(1) * (f["L"] - 4).reshape(16, 16, S).to(F32)).reshape(QK_K, S)
    else:
        raise ValueError(t)
    return y.t().reshape(rows, cols)


def bf16_round(w: torch.Tensor) -> torch.Tensor:
    """The value the bf16 export and a bf16 GGUF hold, as float32 (round to nearest even)."""
    return w.to(torch.bfloat16).to(F32)


def fake_quant(w: torch.Tensor, qtype: str, imatrix: torch.Tensor | None = None, bf16_input: bool = True) -> torch.Tensor:
    """llama.cpp's dequantised weights for `w` [rows, cols] (out_features x in_features, i.e. GGUF rows of ne0 =
    cols): bf16 rounding first (the export path), then `quantize` and `dequantize`. No gradient."""
    with torch.no_grad():
        x = w.detach().to(F32)
        if bf16_input:
            x = bf16_round(x)
        if qtype in ("F32",):
            return x
        if qtype in ("BF16",):
            return bf16_round(x)
        if qtype == "F16":
            return x.to(torch.float16).to(F32)
        return dequantize(quantize(x.contiguous(), qtype, imatrix))


class STE(torch.autograd.Function):
    """Forward: the fake-quantised weight; backward: the gradient passed straight through to the weight."""

    @staticmethod
    def forward(ctx, w, qtype, imatrix, bf16_input):
        return fake_quant(w, qtype, imatrix, bf16_input).to(w.dtype)

    @staticmethod
    def backward(ctx, g):
        return g, None, None, None


def ste(w: torch.Tensor, qtype: str, imatrix: torch.Tensor | None = None, bf16_input: bool = True) -> torch.Tensor:
    return STE.apply(w, qtype, imatrix, bf16_input)


# ---------------------------------------------------------------- the cached-scale variant (K types)

CACHED_TYPES = ("Q3_K", "Q4_K", "Q5_K", "Q6_K")


def has_cache(qtype: str, imatrix: bool) -> bool:
    """Types with a cached-scale path: the K types (any), Q4_0 with an importance matrix (its search is the costly
    part). Q4_0 and Q8_0 without one are cheap enough to run exactly every step; Q4_1 runs exactly."""
    return qtype in CACHED_TYPES or (qtype == "Q4_0" and imatrix)


def cached_scales(q: QTensor) -> dict:
    """The per-block scale state of a quantised tensor, from which codes can be recomputed for new weights."""
    if q.qtype in CACHED_TYPES:
        return {k: v for k, v in q.f.items() if k != "L"}
    if q.qtype == "Q4_0" and "iscale" in q.f:
        return {"iscale": q.f["iscale"], "sigma2": q.f["sigma2"]}
    raise ValueError(f"no cached-scale path for {q.qtype}")


def quantize_with_scales(x2: torch.Tensor, qtype: str, cache: dict, imatrix: torch.Tensor | None = None) -> QTensor:
    """The quantiser with its scale search replaced by the stored result. K types: the last loop of the quantiser
    (codes from the stored scales). Q4_0 with an importance matrix: the stored candidate's inverse scale, then the
    least-squares scale of `make_qx_quants`, with the stored row mean squares. Equal to the exact quantiser when the
    search would make the same choice for the new weights (always on the weights the cache was made from), otherwise
    the nearest codes under the old choice. A sub-block whose scale is 0 gets fixed codes (the exact path keeps the
    search's codes there); both dequantise to zero."""
    n = BLOCK[qtype]
    xs = _blocks(x2, n)
    S = xs.shape[1]
    if qtype in ("Q4_K", "Q5_K"):
        nmax = 15 if qtype == "Q4_K" else 31
        sc, m = get_scale_min_k4(cache["scales"])
        x = xs.reshape(8, 32, S).permute(1, 0, 2)
        L = _final_codes_k(x, torch.zeros(x.shape, dtype=torch.int32, device=x.device), cache["d"], cache["dmin"],
                           sc, m, nmax)
        L = L.permute(1, 0, 2).reshape(QK_K, S)
        return QTensor(qtype, tuple(x2.shape), {**cache, "L": L})
    if qtype == "Q6_K":
        x = xs.reshape(16, 16, S).permute(1, 0, 2)
        d = cache["d"].to(F32).unsqueeze(0) * cache["scales"].to(F32)
        l = nearest_int(x / d.unsqueeze(0)).clamp(-32, 31) + 32
        L = torch.where((d != 0).unsqueeze(0), l, torch.full_like(l, 32)).permute(1, 0, 2).reshape(QK_K, S)
        return QTensor(qtype, tuple(x2.shape), {**cache, "L": L})
    if qtype == "Q3_K":
        x = xs.reshape(16, 16, S).permute(1, 0, 2)
        out = _q3k_tail(x, torch.full(x.shape, 4, dtype=torch.int32, device=x.device), cache["d"], cache["scales"])
        return QTensor(qtype, tuple(x2.shape), {**cache, "L": out["L"]})
    if qtype == "Q4_0":
        rows, cols = x2.shape
        qw = _blocks(imatrix.to(x2.device).reshape(-1, cols).expand(rows, cols), n)
        w = qw * sqrt32(cache["sigma2"].unsqueeze(0) + xs * xs)
        isc = cache["iscale"]
        l = nearest_int(isc.unsqueeze(0) * xs).clamp(-8, 7)
        lf = l.to(F32)
        s = seqsum(torch.stack([(w * xs) * lf, (w * lf) * lf]), dim=1)
        scale = torch.where(s[1] != 0, s[0] / s[1], torch.zeros_like(s[0]))
        zero = isc == 0
        scale = torch.where(zero, torch.zeros_like(scale), scale)
        L = torch.where(zero.unsqueeze(0), torch.zeros_like(l), l + 8)
        return QTensor(qtype, tuple(x2.shape), {"d": fp16(scale), "L": L, **cache})
    raise ValueError(f"no cached-scale path for {qtype}")


# ---------------------------------------------------------------- ggml block bytes (numpy), for byte-exact checks

def to_bytes(q: QTensor) -> bytes:
    """The tensor in ggml's block format, rows in order (what a GGUF file stores)."""
    f = {k: v.detach().cpu() for k, v in q.f.items()}
    t = q.qtype

    def h(v):
        return v.contiguous().view(torch.int16).numpy().astype("<i2").view(np.uint8).reshape(-1, 2)

    def nib(L, half):
        a = L.numpy().astype(np.uint8)
        return (a[:half] | (a[half:] << 4)).T

    if t == "Q4_0":
        out = np.concatenate([h(f["d"]), nib(f["L"], 16)], axis=1)
    elif t == "Q4_1":
        out = np.concatenate([h(f["d"]), h(f["m"]), nib(f["L"], 16)], axis=1)
    elif t == "Q8_0":
        out = np.concatenate([h(f["d"]), f["L"].numpy().astype(np.int8).view(np.uint8).T], axis=1)
    elif t in ("Q4_K", "Q5_K"):
        L = f["L"].numpy().astype(np.uint8)                      # [256, S]
        S = L.shape[1]
        sc = f["scales"].numpy().astype(np.uint8).T                # [S, 12]
        if t == "Q4_K":
            qs = np.concatenate([L[j:j + 32] | (L[j + 32:j + 64] << 4) for j in range(0, QK_K, 64)], axis=0).T
            out = np.concatenate([h(f["d"]), h(f["dmin"]), sc, qs], axis=1)
        else:
            qh = np.zeros((32, S), dtype=np.uint8)
            ql = []
            m1, m2 = 1, 2
            for nn in range(0, QK_K, 64):
                l1, l2 = L[nn:nn + 32].copy(), L[nn + 32:nn + 64].copy()
                qh |= np.where(l1 > 15, m1, 0).astype(np.uint8)
                qh |= np.where(l2 > 15, m2, 0).astype(np.uint8)
                ql.append((l1 & 15) | ((l2 & 15) << 4))
                m1, m2 = m1 << 2, m2 << 2
            out = np.concatenate([h(f["d"]), h(f["dmin"]), sc, qh.T, np.concatenate(ql, axis=0).T], axis=1)
    elif t == "Q6_K":
        L = f["L"].numpy().astype(np.uint8)
        S = L.shape[1]
        ql, qh = [], []
        for j in range(0, QK_K, 128):
            a, b, c, e = (L[j + k * 32:j + k * 32 + 32] for k in range(4))
            ql += [(a & 0xF) | ((c & 0xF) << 4), (b & 0xF) | ((e & 0xF) << 4)]
            qh.append((a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((e >> 4) << 6))
        out = np.concatenate([np.concatenate(ql, 0).T, np.concatenate(qh, 0).T,
                              f["scales"].numpy().astype(np.int8).view(np.uint8).T, h(f["d"])], axis=1)
    elif t == "Q3_K":
        L = f["L"].numpy().astype(np.uint8)
        S = L.shape[1]
        hm = np.zeros((32, S), dtype=np.uint8)
        for j in range(QK_K):
            hm[j % 32] |= np.where(L[j] > 3, 1 << (j // 32), 0).astype(np.uint8)
        low = L & 3
        qs = np.concatenate([low[j:j + 32] | (low[j + 32:j + 64] << 2) | (low[j + 64:j + 96] << 4) |
                             (low[j + 96:j + 128] << 6) for j in range(0, QK_K, 128)], axis=0)
        out = np.concatenate([hm.T, qs.T, f["scales"].numpy().astype(np.uint8).T, h(f["d"])], axis=1)
    else:
        raise ValueError(t)
    out = np.ascontiguousarray(out, dtype=np.uint8)
    if out.shape[1] != BYTES[t]:
        raise AssertionError(f"{t}: {out.shape[1]} bytes per block, expected {BYTES[t]}")
    return out.tobytes()
