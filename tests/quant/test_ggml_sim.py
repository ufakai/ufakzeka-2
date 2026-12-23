"""The QAD simulators against llama.cpp itself (ggml_quantize_chunk and dequantize_row_* of the pinned build, compiled
with -ffp-contract=off): identical block bytes (codes, sub-block scales, super-block scales) and identical float32
bits of the dequantised values, for random tensors and edge cases, without and with an importance matrix.
Skipped when the oracle library is not built."""

import numpy as np
import pytest
import torch

from ufakzeka2.quant import ggml_sim as G
from ufakzeka2.quant import oracle as O

pytestmark = pytest.mark.skipif(not O.available(), reason="llama.cpp oracle library not built")

TYPES = ("Q4_0", "Q4_1", "Q8_0", "Q3_K", "Q4_K", "Q5_K", "Q6_K")


def bf16(a: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(torch.bfloat16).float().numpy()


def check(x: np.ndarray, qtype: str, imatrix: np.ndarray | None = None):
    x = np.ascontiguousarray(x, dtype=np.float32)
    q = G.quantize(torch.from_numpy(x.copy()), qtype, None if imatrix is None else torch.from_numpy(imatrix))
    got_b = G.to_bytes(q)
    got_y = G.dequantize(q).numpy().reshape(-1)
    ref_b = O.quantize(x, qtype, imatrix)
    ref_y = O.dequantize(ref_b, qtype, x.size)
    nb = len(ref_b) // G.BYTES[qtype]
    a, b = np.frombuffer(got_b, np.uint8).reshape(nb, -1), np.frombuffer(ref_b, np.uint8).reshape(nb, -1)
    bad = np.flatnonzero((a != b).any(1))
    assert bad.size == 0, f"{qtype}: {bad.size} of {nb} blocks differ, first {bad[:5]}"
    assert np.array_equal(got_y.view(np.int32), ref_y.view(np.int32)), f"{qtype}: dequantised bits differ"


def imat(rng, cols):
    return (rng.gamma(0.5, 2.0, cols) + 1e-6).astype(np.float32)


@pytest.mark.parametrize("qtype", TYPES)
@pytest.mark.parametrize("with_imatrix", [False, True])
@pytest.mark.parametrize("dist", ["normal", "student_t", "outliers", "positive", "negative", "layer_like"])
def test_random(qtype, with_imatrix, dist):
    rng = np.random.default_rng(hash((qtype, with_imatrix, dist)) % 2**32)
    rows, cols = 16, 1024
    if dist == "normal":
        x = rng.standard_normal((rows, cols)) * 0.02
    elif dist == "student_t":
        x = rng.standard_t(3, (rows, cols)) * 0.01
    elif dist == "outliers":
        x = rng.laplace(0, 0.01, (rows, cols)) * np.where(rng.random((rows, cols)) < 0.002, 60, 1)
    elif dist == "positive":
        x = np.abs(rng.standard_normal((rows, cols))) * 0.05 + 0.01
    elif dist == "negative":
        x = -np.abs(rng.standard_normal((rows, cols))) * 0.05 - 0.001
    else:  # per-column scale, as trained projections have
        x = rng.standard_normal((rows, cols)) * (0.005 + 0.05 * rng.random(cols)) + 0.002 * rng.standard_normal(cols)
    check(bf16(x), qtype, imat(rng, cols) if with_imatrix else None)


def edge_rows(n: int, rng) -> dict[str, np.ndarray]:
    """One row of n values per case (n a multiple of 256)."""
    base = rng.standard_normal(n).astype(np.float32) * 0.02
    one = base.copy()
    one[::97] = 0.0
    one[5] = 3.0                               # one outlier
    ties = np.tile(np.array([0.25, -0.25, 0.5, -0.5] * 8, dtype=np.float32), n // 32)
    alt = base.copy()
    alt[0], alt[1] = 0.07, -0.07               # equal magnitudes, opposite signs, first wins
    return {
        "zeros": np.zeros(n, np.float32),
        "neg_zeros": -np.zeros(n, np.float32),
        "constant_pos": np.full(n, 0.0123, np.float32),
        "constant_neg": np.full(n, -0.0456, np.float32),
        "one_outlier": one,
        "negative_only": -np.abs(base) - 1e-4,
        "positive_only": np.abs(base) + 1e-4,
        "tiny": base * 1e-20,
        "small": base * 1e-6,
        "huge": base * 1e15,
        "ties": ties,
        "sign_tie": alt,
        "sparse": np.where(rng.random(n) < 0.05, base, 0).astype(np.float32),
        "two_levels": np.where(rng.random(n) < 0.5, 0.01, -0.03).astype(np.float32),
        "ramp": np.linspace(-1, 1, n, dtype=np.float32),
    }


@pytest.mark.parametrize("qtype", TYPES)
@pytest.mark.parametrize("with_imatrix", [False, True])
def test_edge_cases(qtype, with_imatrix):
    rng = np.random.default_rng(7)
    n = 512
    for name, row in edge_rows(n, rng).items():
        x = bf16(np.stack([row, row[::-1].copy()]))
        im = imat(rng, n) if with_imatrix else None
        try:
            check(x, qtype, im)
        except AssertionError as e:
            raise AssertionError(f"case {name}: {e}") from None


@pytest.mark.parametrize("qtype", TYPES)
def test_imatrix_edge_values(qtype):
    """Importance values of zero, of one, tiny and huge, and a zero half."""
    rng = np.random.default_rng(11)
    cols = 512
    x = bf16(rng.standard_normal((4, cols)) * 0.02)
    for im in (np.zeros(cols, np.float32), np.ones(cols, np.float32), np.full(cols, 1e-12, np.float32),
               np.full(cols, 1e12, np.float32), np.concatenate([np.zeros(cols // 2), np.ones(cols // 2)]).astype(np.float32)):
        check(x, qtype, im)


@pytest.mark.parametrize("qtype", TYPES)
@pytest.mark.parametrize("rows,cols", [(1, 256), (3, 256), (2, 768), (1, 2048), (5, 6144)])
def test_row_lengths(qtype, rows, cols):
    rng = np.random.default_rng(rows * 100003 + cols)
    check(bf16(rng.standard_normal((rows, cols)) * 0.03), qtype)


@pytest.mark.parametrize("qtype", ["Q4_0", "Q4_1", "Q8_0"])
def test_row_length_32(qtype):
    rng = np.random.default_rng(3)
    check(bf16(rng.standard_normal((7, 32)) * 0.03), qtype)
    check(bf16(rng.standard_normal((7, 96)) * 0.03), qtype, imat(rng, 96))


@pytest.mark.parametrize("qtype", ["Q3_K", "Q4_K", "Q5_K", "Q6_K"])
def test_bad_row_length_refused(qtype):
    with pytest.raises(ValueError):
        G.quantize(torch.zeros(2, 288), qtype)


def test_ste_passes_gradient():
    w = torch.randn(4, 256, requires_grad=True)
    y = G.ste(w, "Q4_K")
    g = torch.randn_like(y)
    (y * g).sum().backward()
    assert torch.equal(w.grad, g)
    assert torch.equal(y.detach(), G.fake_quant(w, "Q4_K"))


@pytest.mark.parametrize("qtype", ["Q3_K", "Q4_K", "Q5_K", "Q6_K"])
def test_cached_scales_equal_exact_on_the_same_weights(qtype):
    """With the scales of the exact search on the same weights, the cached path gives the exact dequantised values."""
    rng = np.random.default_rng(5)
    x = torch.from_numpy(bf16(rng.standard_normal((8, 512)) * 0.02))
    q = G.quantize(x, qtype)
    c = G.quantize_with_scales(x, qtype, G.cached_scales(q))
    assert torch.equal(G.dequantize(c), G.dequantize(q))
