"""A toy Qwen3.5 text model with the 2B's layer pattern (a full-attention layer every fourth, tied embeddings, an
output-gated attention, Gated DeltaNet layers) and every matrix row length a multiple of 256 as in the 2B, so every
K type applies without fallback. Random weights with some spread across rows and columns. For tests and selftests."""

from __future__ import annotations

import torch

REAL_CONFIG = {   # Qwen/Qwen3.5-2B text_config, the fields that shape the GGUF (from its HF config.json)
    "full_attention_interval": 4, "num_hidden_layers": 24, "tie_word_embeddings": True, "attn_output_gate": True,
    "linear_conv_kernel_dim": 4, "mtp_num_hidden_layers": 1, "rms_norm_eps": 1e-6, "hidden_act": "silu",
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "rope_type": "default",
                        "rope_theta": 10000000, "partial_rotary_factor": 0.25},
    "max_position_embeddings": 262144,
}
TINY = {"hidden_size": 256, "intermediate_size": 512, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 128, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_num_key_heads": 2,
        "linear_num_value_heads": 2, "vocab_size": 512}


def model(seed: int = 0, n_layers: int = 24, vocab: int | None = None):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    cfg = Qwen3_5TextConfig(**dict(REAL_CONFIG, num_hidden_layers=n_layers),
                            **dict(TINY, vocab_size=vocab or TINY["vocab_size"]),
                            layer_types=["full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                                         for i in range(n_layers)], eos_token_id=None)
    cfg.architectures = ["Qwen3_5ForCausalLM"]
    torch.manual_seed(seed)
    m = Qwen3_5ForCausalLM(cfg)
    with torch.no_grad():   # a little spread across rows and columns, like trained weights
        for n, p in m.named_parameters():
            if p.ndim == 2:
                p.mul_(1 + torch.rand(p.shape[0], 1) * 3).mul_(1 + torch.rand(1, p.shape[1]))
    m.config.use_cache = False
    return m
