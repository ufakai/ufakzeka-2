"""Which ggml type `llama-quantize` gives each tensor of the ufakzeka-2 GGUF, and where each GGUF tensor comes from in
the HF checkpoint (Qwen3.5 text layout, `qwen35` in llama.cpp).

Ported from src/llama-quant.cpp of llama.cpp b13269 (commit 467be7e230bcba3ba9464fd6b3e594b3c6ed1beb, MIT licence;
notice in ufakzeka2/quant/LICENSE.llama.cpp): `tensor_allows_quantization`, `tensor_get_category`,
`llama_tensor_get_type`, `llama_tensor_get_type_impl` and `tensor_type_fallback`, reduced to the branches a dense,
expert-free `qwen35` model reaches under the presets used here (Q4_0, Q4_K_M, Q3_K_M) and the options
`--imatrix`, `--token-embedding-type`, `--output-tensor-type`, `--tensor-type NAME=TYPE` and `--pure`. Two quirks it
keeps: tensors are visited in the loader's order (by layer number, then by name), and the counters that place
`use_more_bits` layers advance only when the preset logic runs for a tensor (a `--tensor-type` match skips it). In
`qwen35` the linear-attention input projection `attn_qkv_gate` counts as an `attn_v`-like tensor, so the counter of
`attn_v` advances once per layer, linear or full attention.

The GGUF layout (names, shapes, row concatenations) is the one the pinned `convert_hf_to_gguf.py` writes for a
`Qwen3_5ForCausalLM` checkpoint with `--outtype bf16 --no-mtp` (checked on a converted model in
tests/quant/test_type_map.py): `attn_qkv_gate` = rows of `in_proj_qkv` then `in_proj_z`, `ssm_beta_alpha` = rows of
`in_proj_b` then `in_proj_a` (both only in linear-attention layers); no V-head reorder (as many V heads as K heads);
the tied output head is `token_embd` (no `output.weight`), which therefore takes the output tensor's type.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

QUANT_BLOCK = {"Q4_0": 32, "Q4_1": 32, "Q5_0": 32, "Q5_1": 32, "Q8_0": 32, "Q3_K": 256, "Q4_K": 256, "Q5_K": 256,
               "Q6_K": 256, "Q2_K": 256}
FALLBACK = {"Q2_K": "Q4_0", "Q3_K": "Q4_0", "Q4_K": "Q5_0", "Q5_K": "Q5_1", "Q6_K": "Q8_0"}
PRESET_DEFAULT = {"Q4_0": "Q4_0", "Q4_K_M": "Q4_K", "Q3_K_M": "Q3_K"}


@dataclass
class GTensor:
    name: str                      # GGUF tensor name
    ne: tuple[int, ...]            # GGUF shape, ne0 first (ne0 = the HF in_features of a matrix)
    dtype: str                     # type in the bf16 GGUF: "BF16" or "F32"
    hf: tuple[str, ...]            # HF parameters whose rows (dim 0) are concatenated, in order
    layer: int = -1
    extra: dict = field(default_factory=dict)


def qwen35_layout(cfg: dict) -> list[GTensor]:
    """The GGUF tensors of a Qwen3.5 text checkpoint (HF `config.json` dict, or its `text_config`)."""
    c = cfg.get("text_config", cfg)
    H, I, V = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
    n_layer = c["num_hidden_layers"]
    types = c.get("layer_types") or ["full_attention" if (i + 1) % c.get("full_attention_interval", 4) == 0
                                     else "linear_attention" for i in range(n_layer)]
    hd, nh, nkv = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    kd, vd, nk, nv = c["linear_key_head_dim"], c["linear_value_head_dim"], c["linear_num_key_heads"], \
        c["linear_num_value_heads"]
    if nk != nv:
        raise NotImplementedError("V-head reorder (linear_num_key_heads != linear_num_value_heads) is not modelled")
    gate = 2 if c.get("attn_output_gate", True) else 1
    out = [GTensor("token_embd.weight", (H, V), "BF16", ("model.embed_tokens.weight",))]
    if not c.get("tie_word_embeddings", True):
        out.append(GTensor("output.weight", (H, V), "BF16", ("lm_head.weight",)))
    for i in range(n_layer):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        L = [GTensor(b + "attn_norm.weight", (H,), "F32", (p + "input_layernorm.weight",)),
             GTensor(b + "post_attention_norm.weight", (H,), "F32", (p + "post_attention_layernorm.weight",)),
             GTensor(b + "ffn_gate.weight", (H, I), "BF16", (p + "mlp.gate_proj.weight",)),
             GTensor(b + "ffn_up.weight", (H, I), "BF16", (p + "mlp.up_proj.weight",)),
             GTensor(b + "ffn_down.weight", (I, H), "BF16", (p + "mlp.down_proj.weight",))]
        if types[i] == "linear_attention":
            a = p + "linear_attn."
            conv = 2 * kd * nk + vd * nv
            L += [GTensor(b + "attn_qkv_gate.weight", (H, conv + vd * nv), "BF16", (a + "in_proj_qkv.weight",
                                                                                   a + "in_proj_z.weight")),
                  GTensor(b + "ssm_beta_alpha.weight", (H, 2 * nv), "BF16", (a + "in_proj_b.weight",
                                                                            a + "in_proj_a.weight")),
                  GTensor(b + "ssm_out.weight", (vd * nv, H), "BF16", (a + "out_proj.weight",)),
                  GTensor(b + "ssm_conv1d.weight", (c.get("linear_conv_kernel_dim", 4), conv), "F32",
                          (a + "conv1d.weight",)),
                  GTensor(b + "ssm_a", (nv,), "F32", (a + "A_log",), extra={"transform": "-exp"}),
                  GTensor(b + "ssm_dt.bias", (nv,), "F32", (a + "dt_bias",)),
                  GTensor(b + "ssm_norm.weight", (vd,), "F32", (a + "norm.weight",))]
        else:
            a = p + "self_attn."
            L += [GTensor(b + "attn_q.weight", (H, nh * hd * gate), "BF16", (a + "q_proj.weight",)),
                  GTensor(b + "attn_k.weight", (H, nkv * hd), "BF16", (a + "k_proj.weight",)),
                  GTensor(b + "attn_v.weight", (H, nkv * hd), "BF16", (a + "v_proj.weight",)),
                  GTensor(b + "attn_output.weight", (nh * hd, H), "BF16", (a + "o_proj.weight",)),
                  GTensor(b + "attn_q_norm.weight", (hd,), "F32", (a + "q_norm.weight",)),
                  GTensor(b + "attn_k_norm.weight", (hd,), "F32", (a + "k_norm.weight",))]
        for t in L:
            t.layer = i
        out += L
    out.append(GTensor("output_norm.weight", (H,), "F32", ("model.norm.weight",)))
    return out


# ---------------------------------------------------------------- llama-quant.cpp

def loader_order(names: list[str]) -> list[str]:
    """`weight_name_comparer`: by the number after `blk.` (-1 when none), then by name."""
    def key(n):
        m = re.match(r"blk\.(\d+)\.", n)
        return (int(m.group(1)) if m else -1, n)
    return sorted(names, key=key)


def category(name: str) -> str:
    """`tensor_get_category`."""
    if name == "output.weight":
        return "output"
    if name in ("token_embd.weight", "per_layer_token_embd.weight"):
        return "token_embd"
    for pat, cat in (("attn_qkv.weight", "attn_qkv"), ("attn_qkv_gate.weight", "attn_qkv"),
                     ("attn_kv_b.weight", "attn_kv_b"), ("attn_v.weight", "attn_v"), ("attn_k.weight", "attn_k"),
                     ("attn_q.weight", "attn_q"), ("attn_output.weight", "attn_output"), ("ffn_up", "ffn_up"),
                     ("ffn_gate", "ffn_gate"), ("ffn_latent", "ffn_latent"), ("attn_gate.weight", "attn_gate"),
                     ("ffn_down", "ffn_down")):
        if pat in name:
            return cat
    return "other"


def allows_quantization(t: GTensor) -> bool:
    """`tensor_allows_quantization`, the rules that can apply to a `qwen35` tensor."""
    name = t.name
    if len([d for d in t.ne]) < 2:
        return False
    q = name.endswith("weight")
    q &= "_norm.weight" not in name
    q &= "ffn_gate_inp.weight" not in name
    q &= "ssm_conv1d" not in name
    q &= "altup" not in name and "laurel" not in name and "per_layer_model_proj" not in name
    q &= "shortconv.conv.weight" not in name
    return q


def use_more_bits(i: int, n: int) -> bool:
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


@dataclass
class Options:
    preset: str                                   # Q4_0, Q4_K_M or Q3_K_M
    imatrix: bool = False
    token_embedding_type: str | None = None
    output_tensor_type: str | None = None
    tensor_types: tuple[tuple[str, str], ...] = ()   # (lower-cased regex, TYPE) in command-line order
    pure: bool = False

    def args(self) -> list[str]:
        """The llama-quantize arguments these options stand for (without the imatrix path)."""
        a = []
        if self.token_embedding_type:
            a += ["--token-embedding-type", self.token_embedding_type.lower()]
        if self.output_tensor_type:
            a += ["--output-tensor-type", self.output_tensor_type.lower()]
        for p, ty in self.tensor_types:
            a += ["--tensor-type", f"{p}={ty.lower()}"]
        if self.pure:
            a.append("--pure")
        return a


def _fallback(t: GTensor, ty: str) -> str:
    """`tensor_type_fallback`."""
    if t.ne[0] % QUANT_BLOCK[ty] == 0:
        return ty
    fb = FALLBACK.get(ty)
    if fb is None or t.ne[0] % QUANT_BLOCK[fb] != 0:
        return "F16"
    return fb


def assign_types(layout: list[GTensor], opt: Options, n_layer_all: int | None = None) -> dict[str, str]:
    """GGUF name -> ggml type name after llama-quantize, for every tensor of the layout."""
    if opt.preset not in PRESET_DEFAULT:
        raise ValueError(f"preset {opt.preset} not modelled")
    default = PRESET_DEFAULT[opt.preset]
    by = {t.name: t for t in layout}
    order = loader_order(list(by))
    n_attn_v = sum(category(n) in ("attn_v", "attn_qkv", "attn_kv_b") for n in order)
    tied = "output.weight" not in by
    n_layers = n_layer_all if n_layer_all is not None else 1 + max(t.layer for t in layout)
    st = {"i_attn_v": 0, "i_ffn_down": 0, "i_ffn_gate": 0, "i_ffn_up": 0}
    pats = [(re.compile(p), ty) for p, ty in opt.tensor_types]
    out = {}
    for name in order:
        t = by[name]
        if not allows_quantization(t):
            out[name] = t.dtype
            continue
        cat = category(name)
        if opt.token_embedding_type and cat == "token_embd":
            out[name] = opt.token_embedding_type.upper()
            continue
        if opt.output_tensor_type and cat == "output":
            out[name] = opt.output_tensor_type.upper()
            continue
        ty = default
        manual = next((mt.upper() for rx, mt in pats if rx.search(name)), None)
        if manual is not None:
            ty = manual
        elif not opt.pure:
            ty = _impl(t, cat, ty, opt, st, n_attn_v, n_layers, tied)
        out[name] = _fallback(t, ty)
    return out


def _impl(t: GTensor, cat: str, ty: str, opt: Options, st: dict, n_attn_v: int, n_layers: int, tied: bool) -> str:
    """`llama_tensor_get_type_impl` for a dense non-Falcon model under Q4_0, Q4_K_M and Q3_K_M."""
    p = opt.preset
    if cat == "output" or (tied and cat == "token_embd"):
        if opt.output_tensor_type:
            return opt.output_tensor_type.upper()
        if t.ne[0] % QUANT_BLOCK[ty] != 0:
            return "Q8_0"
        return "Q6_K" if ty != "Q8_0" else ty
    if cat == "token_embd":
        return ty
    if cat in ("attn_v", "attn_qkv", "attn_kv_b"):
        if p == "Q3_K_M":
            ty = "Q5_K" if st["i_attn_v"] < 2 else "Q4_K"
        elif p == "Q4_K_M" and use_more_bits(st["i_attn_v"], n_attn_v):
            ty = "Q6_K"
        st["i_attn_v"] += 1
        return ty
    if cat == "ffn_down":
        i = st["i_ffn_down"]
        if p == "Q3_K_M":
            ty = "Q5_K" if i < n_layers // 16 else "Q4_K"
        elif p == "Q4_K_M":
            if use_more_bits(i, n_layers):
                ty = "Q6_K"
        elif p == "Q4_0" and opt.imatrix and i < n_layers // 8:
            ty = "Q4_1"
        st["i_ffn_down"] += 1
        return ty
    if cat == "attn_output":
        return "Q4_K" if p == "Q3_K_M" else ty
    if cat == "ffn_gate":
        st["i_ffn_gate"] += 1
    elif cat == "ffn_up":
        st["i_ffn_up"] += 1
    return ty


def parse_dry_run(text: str) -> dict[str, str]:
    """Types from `llama-quantize --dry-run` output lines (`... type = bf16, size = ... -> ... (q4_K)`)."""
    out = {}
    for ln in text.splitlines():
        m = re.match(r"\[\s*\d+/\s*\d+\]\s+(\S+)\s+-\s+\[.*\],\s+type =\s+(\w+),.*?(?:\((\w+)\))?\s*$", ln)
        if m:
            out[m.group(1)] = (m.group(3) or m.group(2)).upper()
    return out


# The three QAD targets. "stock" is the plain preset; the release may add options
# (an importance matrix for all three; for Q4_0 also Q8_0 token embeddings and Q4_0 ffn_down), which change the type
# map (and, with an imatrix, the quantiser path). The QAD run must use the exact options of its release file.
TARGETS = {
    "q4_0": Options("Q4_0"),
    "q4_k_m": Options("Q4_K_M"),
    "q3_k_m": Options("Q3_K_M"),
}
PLANNED_RELEASE = {   # the options of the release conversion commands
    "q4_0": Options("Q4_0", imatrix=True, token_embedding_type="Q8_0", tensor_types=(("ffn_down", "Q4_0"),)),
    "q4_k_m": Options("Q4_K_M", imatrix=True),
    "q3_k_m": Options("Q3_K_M", imatrix=True),
}
