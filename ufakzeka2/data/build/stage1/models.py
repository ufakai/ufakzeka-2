"""Adapters for the model files the data steps use, written against each library's documented API with the model
object injected, so the CPU tests run on fakes and nothing is downloaded here. Each model's first use on a session is
a rehearsal (its file fetched at the pinned revision, its licence re-read, one known
input checked) before any job relies on it.

| Adapter | Model id | Revision | Licence as recorded | Step |
|---|---|---|---|---|
| `FastTextLID` (GlotLID) | `cis-lmu/glotlid`, file `model.bin` | read on the day (commit sha) | read on the day | first-stage pass, evaluation |
| `FastTextQuality` (MoganBERT-TR) | `moganai/fasttext-tr-quality-classifier` | read on the day | read on the day | first-stage pass |
| `TopicClassifier` | `nvidia/multilingual-domain-classifier` | read on the day | NVIDIA Open Model License, re-read on the day | first-stage pass (GPU) |
| `LabseEncoder` | `sentence-transformers/LaBSE` | read on the day | read on the day | deduplication (GPU) |
| `NerTagger` | a Turkish NER model chosen on the day | read on the day | Apache-2.0 or MIT, read on the day | first-stage court-text masking, CPU only |

Documented APIs used: fastText's Python `fasttext.load_model(path)` and `model.predict(text, k)` returning
(labels, probabilities) with labels like `__label__tur_Latn`, the text a single line; for MoganBERT-TR's score also
`model.get_labels()` (the output matrix's row order), `model.get_output_matrix()` and `model.get_sentence_vector(text)`
(see `FastTextQuality`); transformers'
`pipeline("token-classification", aggregation_strategy="simple")` returning dicts with `entity_group`, `start`,
`end`; sentence-transformers' `SentenceTransformer.encode(texts, normalize_embeddings=True)`. The domain classifier's
card ships its own model class; the adapter takes a `predict(texts) -> labels` callable built on the session from the
card's code, and the label names are read from its config on the day.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

GLOTLID = {"id": "cis-lmu/glotlid", "file": "model.bin", "licence": "not stated in the plan; read on the day"}
MOGAN = {"id": "moganai/fasttext-tr-quality-classifier", "licence": "not stated in the plan; read on the day"}
DOMAIN = {"id": "nvidia/multilingual-domain-classifier", "licence": "NVIDIA Open Model License, re-read on the day"}
LABSE = {"id": "sentence-transformers/LaBSE", "licence": "not stated in the plan; read on the day"}
NER = {"id": None, "licence": "Apache-2.0 or MIT, read on the day"}
LICENCES_ALLOWED_NER = ("apache-2.0", "mit")


def _one_line(text: str, limit: int = 20_000) -> str:
    """fastText predicts on one line: newlines are replaced, and the text is cut to a bounded length."""
    return " ".join(text[:limit].split())


@dataclass
class FastTextLID:
    """`langid.Classifier` over a fastText LID model (GlotLID): `top(text)` -> (label without `__label__`, prob)."""
    model: object
    version: str

    def top(self, text: str) -> tuple[str, float]:
        labels, probs = self.model.predict(_one_line(text), k=1)
        if not labels:
            return "und", 0.0
        return str(labels[0]).replace("__label__", ""), float(probs[0])


# MoganBERT-TR's score. The probability of the positive label saturates: on the uniform sample
# of 200,000 JQL-scored documents of the s2-p1-mogan rehearsal (r20261126T112806Z) 24.4% of documents had exactly the
# maximum 1.0000100135803223 and 50.2% were at or above 0.999, so both matched-admission thresholds landed on the
# ceiling and the tie there admitted 24.4% where 17.2% was asked. fastText computes the softmax in float32 and returns
# exp(log(p + 1e-5)) (`Loss::predict`, `std_log`), so p near 1 rounds to 1.0f and comes back as 1.00001. The score is
# now the log-odds of the positive label computed from the logits in float64, which has the full resolution: for a
# two-label softmax model, score = logit(positive) - logit(other) and p(positive) = sigmoid(score), with logit = output
# matrix row (in `get_labels()` order) times the hidden vector. Other losses (hs, ns, ova) are refused: hs rows are
# tree nodes, and ova goes through fastText's tabled sigmoid. For a supervised model
# `getSentenceVector` and `predictLine` read the line with the same `Dictionary::getLine` (words, word n-grams, the EOS
# of the line's newline; both Python calls append the newline) and average the same input rows, so the sentence vector
# is the hidden vector `predict` feeds the output layer. That reading of the C++ source is checked on the real model at
# session setup (`margin_self_check`, run by `modelfetch fetch --labels`) before any job uses the score.
SCORE_SCALE = "log-odds of the positive label (logit margin), unbounded; sigmoid(score) is its probability"
SELF_CHECK_TOL = 1e-4
SELF_CHECK_MIN_INSIDE = 3
SELF_CHECK_LINES = (
    "Türkiye'nin başkenti Ankara'dır ve en kalabalık şehri İstanbul'dur.",
    "Fotosentez, bitkilerin güneş ışığını kullanarak karbondioksit ve sudan glikoz üretmesidir.",
    "Bu ürünü hemen satın alın!!! indirim indirim kampanya tıkla kazan bedava",
    "Osmanlı İmparatorluğu 1299 yılında kuruldu ve altı yüzyıldan uzun süre varlığını sürdürdü.",
    "giriş yap üye ol sepetim favorilerim iletişim gizlilik politikası çerez ayarları",
    "Öğrenciler sınavdan önce konuları tekrar etmeli ve düzenli olarak soru çözmelidir.",
    "asdf qwer zxcv 123 456 ### ??? lol",
    "The capital of Turkey is Ankara, and its largest city is Istanbul.",
    "Photosynthesis is the process by which plants turn light, water and carbon dioxide into sugar.",
    "click here to subscribe now free download best price buy cheap online",
    "Ben bugün okula gittim ama öğretmen gelmedi.",
    "Haber merkezi | Son dakika | Spor | Ekonomi | Magazin | Yazarlar",
)


def _check_lines() -> list[str]:
    """The fixed lines and their prefixes of 1, 2, 3, 5 and 8 words (short prefixes sit inside the clip more often)."""
    out = []
    for line in SELF_CHECK_LINES:
        w = line.split()
        out += [" ".join(w[:n]) for n in (1, 2, 3, 5, 8) if n < len(w)] + [line]
    return list(dict.fromkeys(out))


@dataclass
class FastTextQuality:
    """MoganBERT-TR's fastText quality classifier as an unbounded score: the log-odds of its positive label computed
    from the logits (`SCORE_SCALE`, the block above), not the clipped probability. The positive label's name is read
    from the model's labels on the day (`positive`), never guessed. The model must give `labels` (output row order),
    `get_output_matrix()`, `get_sentence_vector(text)` and `loss` ("softmax"; None is taken as softmax and left to
    the setup check)."""
    model: object
    positive: str

    def __post_init__(self):
        labels = [str(x) for x in getattr(self.model, "labels", [])]
        if self.positive not in labels:
            raise ValueError(f"{self.positive!r} is not one of the model's labels {labels}")
        loss = getattr(self.model, "loss", None) or "softmax"
        out = np.asarray(self.model.get_output_matrix(), dtype=np.float64)
        if out.shape[0] != len(labels):
            raise ValueError(f"output matrix has {out.shape[0]} rows for {len(labels)} labels")
        if loss != "softmax":
            raise ValueError(f"loss {loss!r}: the score is defined for softmax models only")
        if len(labels) != 2:
            raise ValueError(f"the logit margin needs two labels, the model has {len(labels)}")
        i = labels.index(self.positive)
        self._w = out[i] - out[1 - i]

    def __call__(self, text: str) -> float:
        h = np.asarray(self.model.get_sentence_vector(_one_line(text)), dtype=np.float64)
        return float(self._w @ h)

    def probability(self, text: str) -> float:
        """The predict probability of the positive label as fastText returns it (clipped; the self-check only)."""
        labels, probs = self.model.predict(_one_line(text), k=-1)
        for lab, p in zip(labels, probs):
            if str(lab) == self.positive:
                return float(p)
        return 0.0


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def margin_self_check(model, lines: Sequence[str] | None = None, tol: float = SELF_CHECK_TOL,
                      min_inside: int = SELF_CHECK_MIN_INSIDE) -> dict:
    """On the real model at session setup: for every label taken as the positive one, sigmoid(score) must equal the
    predict probability within `tol` wherever that probability is strictly inside (tol, 1 - tol), and the order of the
    scores must equal the order of the probabilities there (pairs whose probabilities differ by more than 1e-6); at
    least `min_inside` lines per label must be inside, or the check proves nothing and fails. Returns the record;
    `ok` False means the hidden-vector assumption does not hold and no job may use the score."""
    lines = list(lines) if lines is not None else _check_lines()
    labels = [str(x) for x in model.labels]
    rec = {"loss": getattr(model, "loss", None), "labels": labels, "lines": len(lines), "tol": tol, "per_label": {}}
    problems = []
    for lab in labels:
        q = FastTextQuality(model, lab)
        rows = [(q(t), q.probability(t)) for t in lines]
        inside = [(m, p) for m, p in rows if tol < p < 1 - tol]
        diff = max((abs(_sigmoid(m) - p) for m, p in inside), default=None)
        flips = sum(1 for a in range(len(inside)) for b in range(len(inside))
                    if inside[a][1] > inside[b][1] + 1e-6 and not inside[a][0] > inside[b][0])
        rec["per_label"][lab] = {"inside": len(inside), "max_abs_diff": diff, "order_flips": flips,
                                 "score_min": min(m for m, _ in rows), "score_max": max(m for m, _ in rows)}
        if len(inside) < min_inside:
            problems.append(f"{lab}: {len(inside)} lines inside ({tol}, {1 - tol}), {min_inside} needed")
        if diff is not None and diff > tol:
            problems.append(f"{lab}: sigmoid(score) differs from the predict probability by {diff:.3g}")
        if flips:
            problems.append(f"{lab}: {flips} pairs ordered differently by score and by probability")
    rec["problems"] = problems
    rec["ok"] = not problems
    return rec


class FastTextDirect:
    """A loaded fastText model with `predict(text, k)` answered by the binding's own call. fastText 0.9.3's Python
    `predict` ends in `np.array(probs, copy=False)`, which numpy 2 refuses (seen on the cloud machine image); the
    call underneath returns (probability, label) pairs and needs no numpy. The text is one line, as in the wrapper.
    `get_sentence_vector` and `get_output_matrix` are the wrapper's (they end in a plain `np.array(...)`, which numpy 2
    accepts; the setup check runs them on the session). `loss` is read from the binding's args ("softmax", "ova",
    "hs", "ns"), None when the args do not say."""

    def __init__(self, model):
        self.model = model
        self.labels = list(model.labels)
        try:
            self.loss = str(model.f.getArgs().loss).rsplit(".", 1)[-1]
        except Exception:   # noqa: BLE001 - an older binding without the field: the setup check decides
            self.loss = None

    def predict(self, text: str, k: int = 1, threshold: float = 0.0):
        if "\n" in text:
            raise ValueError("predict processes one line at a time (remove the newlines)")
        pairs = self.model.f.predict(text + "\n", k, threshold, "strict")
        return tuple(lab for _, lab in pairs), [float(pr) for pr, _ in pairs]

    def get_output_matrix(self):
        return self.model.get_output_matrix()

    def get_sentence_vector(self, text: str):
        return self.model.get_sentence_vector(text)


def load_fasttext(path: str):  # pragma: no cover - needs the fasttext wheel and the model file on the session
    import fasttext
    return FastTextDirect(fasttext.load_model(path))


@dataclass
class NerTagger:
    """`court.NameTagger` over a transformers token-classification pipeline: person spans by character offset.
    `person_labels` are the model's person labels, read from its config on the day (`PER` by default)."""
    pipe: Callable[[str], list[dict]]
    person_labels: tuple[str, ...] = ("PER",)
    max_chars: int = 2000

    def spans(self, text: str) -> list[tuple[int, int]]:
        out = []
        for off in range(0, len(text), self.max_chars):    # a long decision in windows; spans shifted back
            for e in self.pipe(text[off:off + self.max_chars]):
                lab = str(e.get("entity_group") or e.get("entity") or "").replace("B-", "").replace("I-", "")
                if lab in self.person_labels:
                    out.append((off + int(e["start"]), off + int(e["end"])))
        return sorted(set(out))


def require_ner_licence(card_licence: str | None) -> None:
    """The court path's NER model must be Apache-2.0 or MIT, read from its card on the day."""
    if str(card_licence or "").lower() not in LICENCES_ALLOWED_NER:
        raise ValueError(f"NER model licence {card_licence!r} is not Apache-2.0 or MIT")


@dataclass
class TopicClassifier:
    """The domain classifier on the 1% topic sample: `predict(texts) -> labels`, batched."""
    predict: Callable[[Sequence[str]], Sequence[str]]
    batch: int = 64

    def labels(self, texts: Sequence[str]) -> list[str]:
        out: list[str] = []
        for i in range(0, len(texts), self.batch):
            got = list(self.predict(list(texts[i:i + self.batch])))
            if len(got) != len(texts[i:i + self.batch]):
                raise ValueError("the classifier returned another number of labels than texts")
            out += [str(x) for x in got]
        return out


@dataclass
class LabseEncoder:
    """LaBSE embeddings, L2-normalised, for the cross-lingual test-set match (`decontam.cosine` on them)."""
    model: object
    batch: int = 128

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        out = []
        for i in range(0, len(texts), self.batch):
            emb = self.model.encode(list(texts[i:i + self.batch]), normalize_embeddings=True)
            out += [list(map(float, v)) for v in emb]
        return out
