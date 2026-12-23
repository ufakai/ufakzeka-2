"""The model-level simulator (QuantPlan) on a toy Qwen3.5: every parameter bound, the applied weights equal the
simulator on the GGUF tensors (merged rows included), restore gives the masters back bit for bit, the cached path
equals the exact one on the weights it was made from and survives a state_dict round trip, and how far the cached
path drifts from the exact one as the weights move."""

import numpy as np
import pytest
import torch

from ufakzeka2.quant import ggml_sim as G
from ufakzeka2.quant import qad_sim as QS
from ufakzeka2.quant import toy
from ufakzeka2.quant import type_map as TM


def cfg_of(m):
    return m.config.to_dict()


def imatrix_for(m, rng):
    layout = TM.qwen35_layout(cfg_of(m))
    return {t.name: (rng.gamma(0.5, 2.0, t.ne[0]) + 1e-4).astype(np.float32) for t in layout
            if len(t.ne) == 2 and t.dtype == "BF16" and t.name != "token_embd.weight"}


@pytest.mark.parametrize("key", ["q4_0", "q4_k_m", "q3_k_m", "q4_0_release", "q3_k_m_release"])
def test_apply_equals_gguf_tensors(key):
    m = toy.model(seed=1, n_layers=4)
    rel = key.endswith("_release")
    opt = (TM.PLANNED_RELEASE if rel else TM.TARGETS)[key.replace("_release", "")]
    im = imatrix_for(m, np.random.default_rng(2)) if rel else None
    plan = QS.QuantPlan(m, cfg_of(m), opt, im, chunk_elems=1 << 18, cache=False)
    masters = {n: p.detach().clone() for n, p in m.named_parameters()}
    stash = plan.apply(exact=True)
    types = plan.types
    for t in TM.qwen35_layout(cfg_of(m)):
        ty = types[t.name]
        got = torch.cat([dict(m.named_parameters())[h].detach().reshape(-1, t.ne[0]) for h in t.hf])
        src = torch.cat([masters[h].reshape(-1, t.ne[0]) for h in t.hf])
        if ty in G.BLOCK:
            imv = None if im is None or t.name not in im else torch.from_numpy(im[t.name])
            want = G.fake_quant(src, ty, imv)
        else:
            want = G.bf16_round(src)
        assert torch.equal(got, want), f"{t.name} ({ty})"
    plan.restore(stash)
    for n, p in m.named_parameters():
        assert torch.equal(p.detach(), masters[n]), n


def test_every_parameter_bound_and_tied_head():
    m = toy.model(seed=1, n_layers=4)
    plan = QS.QuantPlan(m, cfg_of(m), TM.TARGETS["q4_k_m"], cache=False)
    assert {e.name for e in plan.entries} == {n for n, _ in m.named_parameters()}
    assert m.lm_head.weight is m.model.embed_tokens.weight
    assert plan.types["token_embd.weight"] == "Q6_K"


@pytest.mark.parametrize("key", ["q4_k_m", "q3_k_m", "q4_0_release"])
def test_cached_equals_exact_and_round_trips(key):
    m = toy.model(seed=3, n_layers=4)
    rel = key.endswith("_release")
    opt = (TM.PLANNED_RELEASE if rel else TM.TARGETS)[key.replace("_release", "")]
    im = imatrix_for(m, np.random.default_rng(4)) if rel else None
    plan = QS.QuantPlan(m, cfg_of(m), opt, im, chunk_elems=1 << 18, cache=True)
    with pytest.raises(RuntimeError):
        plan.apply(exact=False)
    s = plan.apply(exact=True)
    exact = {n: p.detach().clone() for n, p in m.named_parameters()}
    plan.restore(s)
    s = plan.apply(exact=False)
    for n, p in m.named_parameters():
        assert torch.equal(p.detach(), exact[n]), n
    plan.restore(s)
    s = plan.apply(exact=True)                 # a second refresh on the same weights: nothing drifted
    plan.restore(s)
    assert plan.take_drift()["changed"] == 0
    sd = {k: v.clone() for k, v in m.state_dict().items() if k.startswith("qad_cache.")}
    assert sd, "cache buffers are in the state dict"
    m2 = toy.model(seed=3, n_layers=4)
    plan2 = QS.QuantPlan(m2, cfg_of(m2), opt, im, chunk_elems=1 << 18, cache=True)
    missing, unexpected = m2.load_state_dict(sd, strict=False)
    assert not unexpected
    plan2.mark_loaded()
    s2 = plan2.apply(exact=False)
    for n, p in m2.named_parameters():
        assert torch.equal(p.detach(), exact[n]), n
    plan2.restore(s2)
    plan2.detach_cache(m2)
    assert not any(k.startswith("qad_cache.") for k in m2.state_dict())


@pytest.mark.parametrize("qtype", ["Q4_K", "Q3_K", "Q5_K", "Q6_K"])
def test_cached_drift_from_exact(qtype):
    """Weights moved by 10 Adam-like steps of 1e-6 (each element +-1e-6 a step, random signs) after the cache was
    made: the cached path's quantisation error stays within 1% of the exact search's, while the two differ in
    which values they round where (the exact search re-fits each block's scales to any change)."""
    torch.manual_seed(0)
    w = torch.randn(32, 2048) * (0.005 + 0.03 * torch.rand(1, 2048))
    cache = G.cached_scales(G.quantize(G.bf16_round(w), qtype))
    g = torch.Generator().manual_seed(1)
    for _ in range(10):
        w = w - 1e-6 * torch.sign(torch.randn(w.shape, generator=g))
    x = G.bf16_round(w)
    ye = G.dequantize(G.quantize(x, qtype))
    yc = G.dequantize(G.quantize_with_scales(x, qtype, cache))
    err_e, err_c = (ye - x).norm().item(), (yc - x).norm().item()
    gap = (yc - ye).norm().item() / err_e
    assert abs(err_c / err_e - 1) < 0.01, (err_c, err_e)
    assert 0 < gap < 1.0
