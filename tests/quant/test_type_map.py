"""The type map against llama-quantize itself, and the whole stock path end to end: a tiny random Qwen3.5 model with
the 2B's layout is converted by the pinned convert_hf_to_gguf.py and quantised by the pinned llama-quantize (built
with -ffp-contract=off); every tensor's type must be the one type_map predicts and every quantised tensor's bytes
must equal the simulator's on the HF weights. Skipped when the llama.cpp build is missing."""

import os

import numpy as np
import pytest

import tiny_qwen35 as T
from ufakzeka2.quant import imatrix as IM
from ufakzeka2.quant import type_map as TM
from ufakzeka2.quant import verify as V

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not os.path.exists(T.quantize_bin()), reason="pinned llama-quantize not built")]

OPTION_SETS = {
    "q4_0": TM.TARGETS["q4_0"], "q4_k_m": TM.TARGETS["q4_k_m"], "q3_k_m": TM.TARGETS["q3_k_m"],
    "q4_0_imatrix": TM.Options("Q4_0", imatrix=True),
    "q4_0_release": TM.PLANNED_RELEASE["q4_0"], "q4_k_m_release": TM.PLANNED_RELEASE["q4_k_m"],
    "q3_k_m_release": TM.PLANNED_RELEASE["q3_k_m"],
    "q4_k_m_overrides": TM.Options("Q4_K_M", tensor_types=(("attn_v", "Q8_0"), ("ffn_down", "Q6_K"))),
    "q3_k_m_pure": TM.Options("Q3_K_M", pure=True),
}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("tiny"))
    hf = T.build_hf(os.path.join(d, "hf"))
    src = T.convert(hf, os.path.join(d, "tiny-bf16.gguf"))
    import json
    cfg = json.load(open(os.path.join(hf, "config.json")))
    layout = TM.qwen35_layout(cfg)
    rng = np.random.default_rng(0)
    vals = {t.name: (rng.gamma(0.5, 2.0, t.ne[0]) + 1e-4).astype(np.float32) for t in layout
            if len(t.ne) == 2 and t.dtype == "BF16" and t.name != "token_embd.weight"}
    imat = os.path.join(d, "tiny.imatrix")
    IM.write(imat, vals)
    return {"dir": d, "hf": hf, "src": src, "layout": layout, "imatrix": imat}


def qargs(opt, tiny):
    return opt.args() + (["--imatrix", tiny["imatrix"]] if opt.imatrix else [])


def test_layout_matches_the_converter(tiny):
    got = {k: (v[0], tuple(v[1])) for k, v in T.gguf_tensors(tiny["src"]).items()}
    want = {t.name: (t.dtype, tuple(t.ne)) for t in tiny["layout"]}
    assert got == want


@pytest.mark.parametrize("key", sorted(OPTION_SETS))
def test_types_match_dry_run(tiny, key):
    opt = OPTION_SETS[key]
    out = T.run_quantize(tiny["src"], "", opt.preset, qargs(opt, tiny), dry_run=True)
    got = TM.parse_dry_run(out)
    want = TM.assign_types(tiny["layout"], opt)
    assert len(got) == len(want)
    diff = {k: (got.get(k), want[k]) for k in want if got.get(k) != want[k]}
    assert not diff, diff


@pytest.mark.parametrize("key", ["q4_0", "q4_k_m", "q3_k_m", "q4_0_release", "q4_k_m_release", "q3_k_m_release"])
def test_quantised_file_equals_simulator(tiny, key):
    opt = OPTION_SETS[key]
    out = os.path.join(tiny["dir"], f"tiny-{key}.gguf")
    T.run_quantize(tiny["src"], out, opt.preset, qargs(opt, tiny))
    rep = V.verify(tiny["hf"], out, opt, tiny["imatrix"] if opt.imatrix else None, log=lambda *a: None)
    assert rep["pass"], rep["failures"][:10]
    n_q = sum(1 for r in rep["tensors"] if r.get("blocks"))
    assert n_q == sum(1 for t in tiny["layout"] if len(t.ne) == 2 and t.dtype == "BF16")
    os.remove(out)


def test_gguf_lite_reads_like_gguf_py(tiny):
    from ufakzeka2.quant import gguf_lite as GL
    out = os.path.join(tiny["dir"], "tiny-q3.gguf")
    T.run_quantize(tiny["src"], out, "Q3_K_M")
    for path in (tiny["src"], out):
        ref = T.gguf_tensors(path)
        rd = GL.Reader(path)
        got = {t.name: (t.type_name, list(t.shape), bytes(t.data)) for t in rd.tensors}
        assert got == ref
    os.remove(out)


def test_imatrix_values_as_llama_quantize(tmp_path):
    """sum / count, from a file written by the pinned gguf-py writer in llama-imatrix's layout."""
    import gguf
    rng = np.random.default_rng(1)
    s = rng.random(512).astype(np.float32) * 37
    w = gguf.GGUFWriter(str(tmp_path / "m.imatrix"), arch="imatrix")
    w.add_array("imatrix.datasets", ["x"])
    w.add_uint32("imatrix.chunk_count", 3)
    w.add_uint32("imatrix.chunk_size", 512)
    w.add_tensor("blk.0.ffn_up.weight.in_sum2", s)
    w.add_tensor("blk.0.ffn_up.weight.counts", np.array([3.0], np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    v = IM.load_values(str(tmp_path / "m.imatrix"))
    assert np.array_equal(v["blk.0.ffn_up.weight"], s / np.float32(3))
