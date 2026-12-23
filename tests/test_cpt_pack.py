"""The CPT pack job (cpt_pack.py) with its filter, dedup and hold-out options, on real-looking Turkish strings,
and the mix run from shard records alone."""

import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ufakzeka2.data.build import cptfilter as F
from ufakzeka2.train import cpt_pack as P

CLEAN = ("Türkiye'nin en kalabalık şehri İstanbul, iki kıtayı birbirine bağlayan boğazıyla bilinir. Şehirde "
         "ılık bir sonbahar günü, Galata Köprüsü'nde balık tutanlar ve çay içenler görülür. Ağaçlar sararır, "
         "öğrenciler okula döner ve çarşılar kalabalıklaşır.")
SPUN = ("Bu kurs Almanca, Rusça üzere dilleri öğretir yahut temel lehçeleri tanıtır. Şayet erken başlarsanız "
        "lakin düzenli çalışırsanız, sonuç nazaran daha iyi olur. Ders saatleri ekseriyetle akşamdır.")
SALAD = "Yazıyı Okumak İçin Tıklayın\n" + " ".join(["kalem defter masa kitap pencere."] * 30)
CITIES = ["Ankara", "İzmir", "Bursa", "Konya", "Trabzon", "Erzurum", "Van", "Mardin", "Edirne", "Sinop", "Rize",
          "Muğla", "Aydın", "Kars", "Çorum", "Bolu"]


def doc(i: int) -> str:
    c = CITIES[i % len(CITIES)]
    return f"{c} için {i}. not: " + CLEAN.replace("İstanbul", c)


def tokenizer(tmp) -> str:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator([CLEAN, SPUN, SALAD] + [doc(i) for i in range(20)], tr)
    p = os.path.join(tmp, "tokenizer.json")
    tk.save(p)
    return p


def write(path, rows_per_rg: list[list[dict]]):
    w = None
    for rows in rows_per_rg:
        t = pa.table({k: [r[k] for r in rows] for k in ("text", "tier", "host")})
        w = w or pq.ParquetWriter(path, t.schema)
        w.write_table(t)
    w.close()


def decode_shards(out, idx, tok_path):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(tok_path)
    eot = tk.token_to_id("<|endoftext|>")
    docs = []
    for sh in idx["shards"]:
        ids = np.fromfile(os.path.join(out, sh["path"]), dtype=np.uint16)[:sh["use"]]
        assert ids[-1] == eot
        cuts = np.flatnonzero(ids == eot)
        start = 0
        for c in cuts:
            docs.append(tk.decode(ids[start:c].tolist()))
            start = c + 1
    return docs


@pytest.fixture()
def corpus(tmp_path):
    d = tmp_path / "tr"
    d.mkdir()
    broken = doc(1).encode("cp1254").decode("latin-1")             # Latin-5 read as Latin-1: repaired
    lossy = (doc(2) + " " + doc(2)).replace("ı", "?").replace("ş", "?").replace("ğ", "?")
    spin_host = [{"text": SPUN.replace("Bu kurs", f"Kurs {i}"), "tier": "T1", "host": "kurs.example"}
                 for i in range(4)]
    spin_host += [{"text": doc(100 + i), "tier": "T1", "host": "kurs.example"} for i in range(6)]
    a_rgs = [
        [{"text": doc(0), "tier": "T1", "host": "a.example"},
         {"text": broken, "tier": "T1", "host": "b.example"},
         {"text": lossy, "tier": "T1", "host": "c.example"},
         {"text": SALAD, "tier": "T1", "host": "d.example"},
         {"text": doc(3), "tier": "T2", "host": "a.example"}],
        spin_host,
        [{"text": doc(4), "tier": "T1", "host": "a.example"},
         {"text": doc(4).replace(" ", "  ").replace("ü", "ü"), "tier": "T1", "host": "e.example"},  # dup
         {"text": "Kısa ama geçerli bir Türkçe belge, şehir ve ağaç.", "tier": "T1", "host": "f.example"}],
    ]
    eval_doc = doc(7)
    b_rgs = [
        [{"text": doc(5), "tier": "T1", "host": "g.example"},
         {"text": doc(0), "tier": "T1", "host": "h.example"},                 # dup of file a, row 0
         {"text": eval_doc, "tier": "T1", "host": "i.example"}],              # copy of an evaluation document
        [{"text": doc(6), "tier": "T1", "host": "g.example"},
         {"text": eval_doc, "tier": "T1", "host": "g.example"}],              # held-out row group (the last)
    ]
    write(str(d / "fw2_a.parquet"), a_rgs)
    write(str(d / "hplt3_tur_10_1.parquet"), b_rgs)
    ev = tmp_path / "tr_eval.jsonl"
    ev.write_text(json.dumps({"text": P.eval_trunc(eval_doc)}, ensure_ascii=False) + "\n", encoding="utf-8")
    return tmp_path, str(ev), broken


def spec_for(root, ev, total=10_000):
    return {"total_tokens": total, "seed": 0, "max_repeat": 1,
            "holdout": {"skip_row_groups": {"hplt3_tur_10_1.": [-1]}, "eval_jsonl": [ev]},
            "sources": [{"name": "tr", "domain": "tr", "weight": 1.0, "files": [str(root / "tr" / "*.parquet")],
                         "where": {"tier": ["T1"]}, "cptfilter": True, "dedup": True, "host_column": "host"}]}


def test_pack_with_filter_dedup_and_holdout(corpus):
    root, ev, broken = corpus
    tok = tokenizer(str(root))
    out = str(root / "out")
    idx = P.pack(spec_for(root, ev), tok, out, procs=2)
    docs = decode_shards(out, idx, tok)
    expect = [doc(0), doc(1), doc(4), "Kısa ama geçerli bir Türkçe belge, şehir ve ağaç.", doc(5)]
    assert sorted(docs) == sorted(expect)          # the repaired text, not the broken one
    assert broken not in docs and doc(3) not in docs and doc(6) not in docs and doc(7) not in docs
    rep = idx["plan"]["report"]["tr"]
    assert rep["repaired"]["docs"] == 1 and rep["drop_mojibake"]["docs"] == 1 and rep["drop_salad"]["docs"] == 1
    assert rep["drop_spun"]["docs"] == 4 and rep["drop_host"]["docs"] == 6
    assert rep["drop_dup"]["docs"] == 2 and rep["drop_eval"]["docs"] == 1
    assert idx["plan"]["dropped_hosts"] == 1
    m = idx["mix"]["report"]["tr"]
    assert m["docs_available"] == 5 and m["tokens"] == m["available_tokens"] and m["short_by"] > 0


def test_scan_keeps_verdicts_and_counts_the_held_out_row_group(corpus):
    root, ev, _ = corpus
    opt = {"text_column": "text", "where": {"tier": ["T1"]}, "host_column": "host", "cptfilter": True,
           "eval_keys": sorted(P.load_eval_keys([ev]))}
    tab, ht, summ = P.scan_file(str(root / "tr" / "hplt3_tur_10_1.parquet"), opt, 1, {"hplt3_tur_10_1.": [-1]})
    assert tab.num_rows == 3 and tab.column("eval").to_pylist() == [False, False, True]
    assert summ["held_out_row_groups"]["rows"] == 2 and summ["held_out_row_groups"]["row_groups"] == [1]
    assert ht.n == {"g.example": 1, "h.example": 1, "i.example": 1}
    tab, ht, _ = P.scan_file(str(root / "tr" / "fw2_a.parquet"), opt, 1, {"hplt3_tur_10_1.": [-1]})
    v = [P.VERDICTS[i] for i in tab.column("verdict").to_pylist()]
    assert v[:4] == ["ok", "repaired", F.DROP_MOJIBAKE, F.SALAD] and v.count(F.SPUN) == 4
    assert ht.dropped() == frozenset({"kurs.example"})


def test_mix_from_records_matches_the_local_mix(corpus):
    root, ev, _ = corpus
    tok = tokenizer(str(root))
    out = str(root / "out")
    spec = spec_for(root, ev)
    full = P.pack(spec, tok, out, procs=2)
    rows = [json.load(open(os.path.join(out, "tr", f))) for f in sorted(os.listdir(os.path.join(out, "tr")))
            if f.endswith(".bin.json")]
    for r in rows:
        r["path"] = os.path.relpath(r["path"], out)
    avail = sum(r["tokens"] for r in rows)
    for target in (avail // 3, avail - 1, avail):
        s2 = dict(spec, sources=[dict(spec["sources"][0], weight=1.0)], total_tokens=target)
        local = P.mix_rows(rows, s2, lambda r, w: P._cut_at_doc(os.path.join(out, r["path"]), w, full["eot"]))
        remote = P.mix_rows(rows, s2, lambda r, w: P.cut_from_ends(
            np.load(os.path.join(out, r["path"] + ".ends.npy")), w))
        assert local == remote
        assert remote[2] <= target
        for sh in remote[0]:      # every cut ends on a document boundary
            ids = np.fromfile(os.path.join(out, sh["path"]), dtype=np.uint16)
            assert ids[sh["use"] - 1] == full["eot"]


def test_token_targets_fill_the_first_source_then_the_second_without_repeats(tmp_path):
    rows = [{"path": f"a/{i}.bin", "tokens": 100, "docs": 2, "bytes": 400, "sha256": "x", "source": "a",
             "domain": "tr"} for i in range(3)]
    rows += [{"path": f"b/{i}.bin", "tokens": 100, "docs": 2, "bytes": 400, "sha256": "x", "source": "b",
              "domain": "tr"} for i in range(5)]
    ends = np.asarray([50, 100], np.int64)
    spec = {"seed": 0, "max_repeat": 1, "sources": [{"name": "a", "tokens": 300}, {"name": "b", "tokens": 175}]}
    shards, rep, total = P.mix_rows(rows, spec, lambda r, w: P.cut_from_ends(ends, w))
    assert rep["a"]["tokens"] == 300 and rep["b"]["tokens"] == 150 and total == 450
    assert all(s["repeat"] == 1 for s in shards) and len({s["path"] for s in shards}) == len(shards)
    spec = {"seed": 0, "sources": [{"name": "b", "tokens": 1200, "max_repeat": 2}]}
    shards, rep, _ = P.mix_rows(rows, spec, lambda r, w: P.cut_from_ends(ends, w))
    assert rep["b"]["full_passes"] == 2 and rep["b"]["tokens"] == 1000 and rep["b"]["short_by"] == 200


def test_where_reads_into_nested_licence_fields(tmp_path):
    meta = [{"file_meta": {"license_type": "permissive"}}, {"file_meta": {"license_type": "no_license"}}]
    code = ["def topla(a, b):\n    return a + b\n", "int main() { return 0; }\n"]
    p1 = str(tmp_path / "struct.parquet")
    pq.write_table(pa.table({"content": code, "source_meta": meta}), p1)
    p2 = str(tmp_path / "strings.parquet")
    pq.write_table(pa.table({"content": code, "source_meta": [str(m) for m in meta]}), p2)
    for p in (p1, p2):
        texts, sel, _ = P._read_rg(pq.ParquetFile(p), 0, "content",
                                   {"source_meta.file_meta.license_type": ["permissive"]})
        assert sel == [True, False]


def test_keys_ignore_whitespace_and_normal_form_and_eval_truncation_matches():
    assert P.doc_key("Çay  ve\nsimit") == P.doc_key("Çay ve simit")
    assert P.doc_key("çay ve simit") != P.doc_key("çay ve simitler")
    long = " ".join(["kelime"] * 1000)
    keys = {P.doc_key(P.eval_trunc(long))}
    assert P.is_eval(long, keys) and not P.is_eval(long + " son", {P.doc_key("başka")})
    code = "\n".join(f"x{i} = {i}" for i in range(800))
    assert P.is_eval(code, {P.doc_key(P.eval_trunc(code, True))})
    assert P.cut_from_ends(np.asarray([5, 9, 14]), 10) == 9 and P.cut_from_ends(np.asarray([5, 9]), 3) == 5
