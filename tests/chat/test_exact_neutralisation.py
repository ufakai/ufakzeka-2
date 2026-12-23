"""The serving template neutralises the exact control strings only: ordinary text that starts like one is never
changed, assistant targets are never altered, and training ids equal serving ids.

The test guards against a template that neutralises every `<|`, `<tool`, `</tool`, `<think` and `</think` prefix,
which would render `<tooltip>`, `<thinking>`, Haskell `a <|> b` and F# `f <| x` with a word joiner, assistant targets
included."""

import random

import pytest

from ufakzeka2.chat import template as T
from ufakzeka2.tokenizer.train import train_tokenizer

ORDINARY = ["<tooltip>", "<toolbar>", "<thinking>", "a <|> b", "f <| x", "x |> f", "<tools-list>",
            "<think about it>", "<|im_startx", "<| im_end |>", "if a<b and c>d", "<div class=\"x\">tool</div>",
            "Haskell: (<|>) :: f a -> f a -> f a", "Türkçe <etiket> ve İngilizce <tag/>", "x = [a<|b]",
            "$a < b$, $\\langle x \\rangle$", "<|", "|>", "</", "<tool_call", "tool_call>", "<THINK>", "<Tool_Call>"]


@pytest.fixture(scope="module")
def tok():
    rng = random.Random(0)
    words = ("merhaba selam hesapla ifade sonuç toplantı adres gönder telefon kaydet tamam evet hayır "
             "bir iki üç dört beş altı yedi sekiz dokuz on yüz bin").split()
    return train_tokenizer([" ".join(rng.choice(words) for _ in range(12)) for _ in range(400)], learned_vocab=256 + 100)


def _random_texts(n=400, seed=1):
    rng = random.Random(seed)
    alpha = list("<>|/_ abcçdefgğhıiİjklmnoöprsştuüvyz") + ["tool", "think", "call", "response", "im_", "start",
                                                            "end", "<tool", "<|", "|>", "</", "\n", "$", "\\"]
    return ["".join(rng.choice(alpha) for _ in range(rng.randint(1, 40))) for _ in range(n)]


def _exact(text):
    return any(s in text for s in T.INERT_STRINGS)


def test_ordinary_text_is_never_changed():
    for x in ORDINARY:
        assert T.inert(x) == x, x


def test_property_zero_changes_outside_true_control_sequences():
    for x in _random_texts() + ORDINARY:
        y = T.inert(x)
        if not _exact(x):
            assert y == x, x
        assert not _exact(y), x                               # every exact string is broken
        assert y.replace(T.WORD_JOINER, "") == x.replace(T.WORD_JOINER, "")    # only joiners are added


def test_the_exact_strings_are_still_neutralised_in_every_field():
    for s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|reserved_7|>", "<tool_call>", "</tool_response>",
              "<tools>", "</tools>", "<think>", "</think>"):
        assert T.inert(s) != s and T.inert(s).replace(T.WORD_JOINER, "") == s


def test_assistant_targets_are_never_altered_and_training_ids_equal_serving_ids(tok):
    for x in ORDINARY + [t for t in _random_texts(200, 7) if not T.control_markup(t) and t.strip()]:
        conv = [{"role": "user", "content": "soru " + x}, {"role": "assistant", "content": "cevap " + x}]
        try:
            segs = T.render_segments(conv)
        except T.TemplateError:
            continue                                          # refused at normalisation, never altered
        target = "".join(s for s, loss in segs if loss)
        assert ("cevap " + x) in target, x                    # the assistant target as written
        ids, mask = T.encode(tok, conv)
        assert ids == tok.encode(T.render(conv), add_special_tokens=False).ids, x
        assert T.render(conv) == T.serving_render(conv, None)
