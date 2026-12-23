"""Tokenizer training: byte-level BPE with the ufakzeka-1 pre-tokenizer regex.

The release vocabulary was not trained with this module. It was built by pipeline/tokenizer/build_vocab.py from
the Qwen3.5 tokenizer. This module supplies the special-token names the chat template code uses, and its trainer builds
the small tokenizers of the tests and self-tests.

Settings: 65,280 learned entries (the 256 byte symbols plus merges) and 256 special ids,
exactly 65,536; byte_fallback off, min_frequency 2, max_token_length 24, the full byte
alphabet as the initial alphabet; NFC is applied to the training text and no normaliser
is stored in tokenizer.json.

Run (one candidate):
    python -m ufakzeka2.tokenizer.train --text-dir DIR --out tokenizer.json
"""

from __future__ import annotations

import argparse
import json
import os
import unicodedata
from collections.abc import Callable, Iterable, Iterator

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

# ufakzeka-1 pre-tokenizer regex, byte for byte (also the `ufakzeka` pre-type in llama.cpp).
PATTERN = r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

VOCAB_SIZE = 65536
N_SPECIAL = 256
LEARNED_VOCAB = VOCAB_SIZE - N_SPECIAL
MIN_FREQUENCY = 2
MAX_TOKEN_LENGTH = 24

NAMED_SPECIALS = [
    "<|endoftext|>", "<|pad|>", "<|im_start|>", "<|im_end|>",
    "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
    "<|audio_start|>", "<|audio_end|>", "<|image_start|>", "<|image_end|>",
]
SPECIALS = NAMED_SPECIALS + [f"<|reserved_{i}|>" for i in range(N_SPECIAL - len(NAMED_SPECIALS))]
# Added as ordinary (non-special) added tokens so decoding keeps them for the parsers.
NON_SPECIAL_ADDED = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"}

EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
TURN_END_TOKEN = "<|im_end|>"


def build_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def nfc_texts(texts: Iterable[str]) -> Iterator[str]:
    for t in texts:
        yield unicodedata.normalize("NFC", t)


def add_specials(tok: Tokenizer) -> None:
    """Adds the 256 specials one by one so their ids follow the list order."""
    for name in SPECIALS:
        if name in NON_SPECIAL_ADDED:
            tok.add_tokens([AddedToken(name, special=False, normalized=False)])
        else:
            tok.add_special_tokens([AddedToken(name, special=True, normalized=False)])


def train_tokenizer(texts: Iterable[str], learned_vocab: int = LEARNED_VOCAB) -> Tokenizer:
    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=learned_vocab,
        min_frequency=MIN_FREQUENCY,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        max_token_length=MAX_TOKEN_LENGTH,
        show_progress=False,
    )
    tok.train_from_iterator(nfc_texts(texts), trainer=trainer)
    learned = tok.get_vocab_size()
    if learned != learned_vocab:
        raise RuntimeError(f"trainer reached {learned} learned entries, expected {learned_vocab} (sample too small?)")
    add_specials(tok)
    total = tok.get_vocab_size()
    if total != learned_vocab + N_SPECIAL:
        raise RuntimeError(f"vocabulary is {total}, expected {learned_vocab + N_SPECIAL}")
    if tok.token_to_id(SPECIALS[0]) != learned_vocab or tok.token_to_id(SPECIALS[-1]) != total - 1:
        raise RuntimeError("special ids are not the last 256 ids in list order")
    return tok


# Share sweep -----------------------------------------------------------------

SWEEP_SHARES = (0.55, 0.65, 0.70, 0.75, 0.85)


def sample_byte_budget(turkish_share: float, other_proportions: dict[str, float], total_bytes: int) -> dict[str, int]:
    """Bytes per domain: Turkish at its share, the other slots scaled in the target mix's
    proportions to fill the rest."""
    s = sum(other_proportions.values())
    out = {"turkish": int(round(turkish_share * total_bytes))}
    rest = total_bytes - out["turkish"]
    for k, v in other_proportions.items():
        out[k] = int(round(rest * v / s))
    return out


def take_bytes(texts: Iterable[str], budget: int) -> Iterator[str]:
    used = 0
    for t in texts:
        if used >= budget:
            return
        used += len(t.encode("utf-8"))
        yield t


def sweep_sample(sources: dict[str, Callable[[], Iterable[str]]], budget: dict[str, int]) -> Iterator[str]:
    """Concatenates each domain's texts up to its byte budget. `sources` maps a domain to
    a callable returning a fresh, already shuffled and masked iterable of texts."""
    for dom, n in budget.items():
        yield from take_bytes(sources[dom](), n)


def run_share_sweep(sources: dict[str, Callable[[], Iterable[str]]], other_proportions: dict[str, float],
                    total_bytes: int, out_dir: str, shares: Iterable[float] = SWEEP_SHARES,
                    learned_vocab: int = LEARNED_VOCAB) -> dict[float, str]:
    """Trains one candidate per Turkish share and saves it; returns share -> path."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for share in shares:
        budget = sample_byte_budget(share, other_proportions, total_bytes)
        tok = train_tokenizer(sweep_sample(sources, budget), learned_vocab)
        path = os.path.join(out_dir, f"tokenizer_tr{int(round(share * 100))}.json")
        tok.save(path)
        with open(path + ".budget.json", "w") as f:
            json.dump({"turkish_share": share, "bytes": budget}, f, indent=1)
        paths[share] = path
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-dir", required=True, help="directory of .txt files, one document per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--learned-vocab", type=int, default=LEARNED_VOCAB)
    args = ap.parse_args()

    def texts():
        for name in sorted(os.listdir(args.text_dir)):
            if name.endswith(".txt"):
                with open(os.path.join(args.text_dir, name), encoding="utf-8") as f:
                    for line in f:
                        yield line.rstrip("\n")

    tok = train_tokenizer(texts(), args.learned_vocab)
    tok.save(args.out)
    print("saved", args.out, tok.get_vocab_size())


if __name__ == "__main__":
    main()
