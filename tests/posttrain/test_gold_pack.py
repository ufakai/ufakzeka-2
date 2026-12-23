"""The gold cooldown pack builder on synthetic rows: the maths renderer, the number-masked near-duplicate key and its
threshold rule, the GSM8K test passes, the document cut out of a 35B shard, the seeded band, the top-by threshold,
the slot allocation and the ranged parquet reader. Nothing here touches the object store or the hub."""

import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ufakzeka2.posttrain import gold_maths as GM
from ufakzeka2.posttrain import gold_pack as G
from ufakzeka2.posttrain.gold_store import RangedFile, Store

ROW = {"id": "maths_tr_v1-00001-0002",
       "soru": "Elif pazardan kilosu 12,5 lira olan elmadan 4 kilo aldı. Satıcıya 100 lira verdi. Kaç lira para üstü aldı?",
       "cozum": ["12,5 × 4 = 50 lira", "100 - 50 = 50 lira"], "cevap": "50", "cevap_value": 50.0,
       "ifade": "100 - 12.5 * 4", "spec": {"skill": "para üstü ve alışveriş"}}


def test_render_plain_text():
    t = GM.render(ROW)
    assert t.split("\n") == [ROW["soru"], "Çözüm:", "12,5 × 4 = 50 lira", "100 - 50 = 50 lira", "Cevap: 50"]
    assert "<|" not in t and "assistant" not in t.lower()


def test_render_decimal_comma_and_whitespace():
    r = dict(ROW, cevap=7.25, cozum=["  29 / 4 =\n 7,25 kg ", "", "sonuç 7,25 kg"])
    t = GM.render(r)
    assert t.endswith("\nCevap: 7,25")
    assert t.split("\n")[2:4] == ["29 / 4 = 7,25 kg", "sonuç 7,25 kg"]
    assert GM.render(dict(ROW, cevap="1250")).endswith("Cevap: 1250")


def test_render_refuses_empty_and_markup():
    for bad in (dict(ROW, cozum=[]), dict(ROW, soru=" "), dict(ROW, cevap=""),
                dict(ROW, soru="<|im_start|>user " + ROW["soru"])):
        try:
            GM.render(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_near_dup_key_masks_numbers():
    a = "Ayşe 3 kalem ve 5 defter aldı. Kalemin tanesi 12 lira, defterin tanesi 20 lira. Toplam kaç lira ödedi?"
    b = "Ayşe 7 kalem ve 2 defter aldı. Kalemin tanesi 1,5 lira, defterin tanesi 1.250 lira. Toplam kaç lira ödedi?"
    c = "Bir otobüs saatte 80 km hızla 3 saat gitti. Sonra 2 saat mola verdi. Toplam kaç km yol aldı?"
    assert GM.masked_words(b).count("0") == GM.masked_words(a).count("0")      # "1,5" and "1.250" read as one "0"
    assert GM.jaccard(GM.shingle_set(a), GM.shingle_set(b)) == 1.0
    assert np.array_equal(GM.signature(a), GM.signature(b))
    assert GM.jaccard(GM.shingle_set(a), GM.shingle_set(c)) < 0.1


def test_near_dup_clusters_keep_fresh_and_report_sweep():
    a = ROW["soru"]
    b = a.replace("12,5", "9").replace("4 kilo", "6 kilo")
    c = "Bir otobüs saatte 80 km hızla 3 saat gitti. Sonra 2 saat mola verdi. Toplam kaç km yol aldı?"
    d = "Bir tren saatte 120 km hızla 4 saat gitti. Sonra yarım saat bekledi. Toplam kaç km yol aldı?"
    texts = [a, b, c, d]
    ids = ["maths_adapt_v1-000001", "maths_tr_v1-00000-0001", "maths_tr_v1-00000-0002", "maths_tr_v1-00000-0003"]
    fresh = np.array([i.startswith("maths_tr_v1") for i in ids])
    sigs = np.stack([GM.signature(t) for t in texts])
    pairs = GM.candidate_pairs(sigs)
    sim = GM.est_jaccard(sigs, pairs)
    assert [0, 1] in pairs.tolist() and sim[pairs.tolist().index([0, 1])] == 1.0
    keep, dropped = GM.near_dup_keep(ids, fresh, pairs, sim, 0.5)
    assert keep.tolist() == [False, True, True, True] and dropped == {0: 1}   # the fresh row is the keeper
    skill = np.array([0, 0, 1, 1])
    tau, sweep = GM.choose_threshold(sim, skill[pairs[:, 0]] == skill[pairs[:, 1]],
                                     fresh[pairs[:, 0]] & fresh[pairs[:, 1]])
    assert tau == 0.5 and [s["threshold"] for s in sweep] == list(GM.GRID)


def test_choose_threshold_rises_past_cross_skill_pairs():
    sim = np.array([0.55, 0.52, 0.51, 0.72, 0.9])
    same = np.array([False, False, False, True, True])
    tau, sweep = GM.choose_threshold(sim, same, np.ones(5, bool))
    assert tau == 0.6 and sweep[0]["same_skill_share"] == 0.4


def test_gsm8k_passes():
    en_q = ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
            "friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck "
            "egg. How much in dollars does she make every day at the farmers' market?")
    tr_q = ("Janet'in ördekleri günde 16 yumurta yumurtluyor. Her sabah kahvaltıda üç tanesini yiyor ve her gün dört "
            "tanesiyle arkadaşlarına kek pişiriyor. Kalanını her gün çiftçi pazarında taze ördek yumurtası başına 2 "
            "dolara satıyor. Çiftçi pazarında her gün kaç dolar kazanıyor?")
    num_q = "A shop had 12 boxes with 25 pens each, sold 140 pens and then got 35 more. How many pens are there now?"
    fruit = ("Bir manav sabah 40 kilo elma, 25 kilo armut ve 30 kilo portakal aldı. Gün içinde 18 kilo elma, 12 kilo "
             "armut ve 21 kilo portakal sattı. Akşam manavda toplam kaç kilo meyve kaldı?")
    idx = GM.Gsm8kIndex([("openai/gsm8k", "en", en_q, ""), ("tr-copy", "tr", tr_q, ""),
                         ("openai/gsm8k", "en", num_q, ""), ("tr-copy", "tr", fruit, "")])
    assert idx.check_doc("Some page.\n" + en_q + "\nMore text.") == "gsm8k_13gram"
    near = tr_q.replace("16", "20").replace("2 dolara", "3 liraya").replace("dolar", "lira")
    assert idx.check_problem(near, near) == "gsm8k_13gram"                  # a long untouched run of words
    other = fruit
    for x, y in (("40", "55"), ("25", "35"), ("30", "45"), ("18", "22"), ("12", "14"), ("21", "27")):
        other = other.replace(x, y)
    assert idx.check_doc(other) is None                                     # numbers break every 13-gram
    assert idx.check_problem(other, other) == "gsm8k_near_dup"
    tr_num = "Bir dükkânda 12 kutu ve her kutuda 25 kalem vardı. 140 kalem satıldı, sonra 35 kalem geldi. Kaç kalem var?"
    assert idx.check_problem(tr_num, tr_num) == "gsm8k_numseq"
    assert idx.check_problem(GM.render(ROW), ROW["soru"]) is None


def test_select_and_slice_docs_by_seen_prefix():
    docs = [np.array([5, 6, 0], np.uint16), np.array([7, 0], np.uint16), np.array([8, 9, 9, 0], np.uint16)]
    ids = np.concatenate(docs)
    ends = np.cumsum([len(d) for d in docs])
    assert G.select_docs(ends, None, "unseen").all()
    m = G.select_docs(ends, 5, "unseen")                       # the 35B mix used the first two documents
    assert m.tolist() == [False, False, True]
    assert [d.tolist() for d in G.slice_docs(ids, ends, m)] == [[8, 9, 9, 0]]
    assert [d.tolist() for d in G.slice_docs(ids, ends, G.select_docs(ends, 5, "seen"))] == [[5, 6, 0], [7, 0]]


def test_band_masks_are_disjoint_and_cover():
    a = G.band_mask("s", "ufakzeka-2/stage1/x/stage1/fw2_hq_qa/f.parquet", 4000, 0.0, 0.5)
    b = G.band_mask("s", "ufakzeka-2/stage1/x/stage1/fw2_hq_qa/f.parquet", 4000, 0.5, 1.0)
    assert not (a & b).any() and (a | b).all() and 1800 < a.sum() < 2200


def test_top_threshold():
    sc = np.array([0.9, 0.1, 0.5, 0.7, np.nan])
    tk = np.array([10.0, 10, 10, 10, 10])
    assert G.top_threshold(np.nan_to_num(sc, nan=-np.inf), tk, 25) == 0.5
    assert G.top_threshold(sc[:4], tk[:4], 1000) == -np.inf


def test_allocate_priority_repeat_and_shortfall():
    spec = {"total_tokens": 100.0, "shortfall_to": "a", "slots": [
        {"name": "a", "share": 0.5, "sources": [{"name": "a1", "kind": "pack35_docs"},
                                                {"name": "a2", "kind": "stage1_rows"}]},
        {"name": "m", "share": 0.5, "sources": [{"name": "g", "kind": "gen_maths", "repeat": 3},
                                                {"name": "u", "kind": "unmapped"},
                                                {"name": "f", "kind": "hub_rows"}]}]}
    p = G.allocate(spec, {"a1": 30, "a2": 100, "g": 5, "f": 20})
    assert [r["tokens"] for r in p["m"]["sources"]] == [15, 0, 20] and p["m"]["short"] == 15
    assert p["a"]["target"] == 65 and [r["tokens"] for r in p["a"]["sources"]] == [30, 35]
    assert G.build_order(spec)[-1]["name"] == "a"


def test_ranged_file_reads_parquet_row_groups(tmp_path):
    p = tmp_path / "s1.parquet"
    tab = pa.table({"text": [f"belge {i}" for i in range(1000)], "tier": ["T1"] * 1000})
    pq.write_table(tab, p, row_group_size=100)
    data = p.read_bytes()
    calls = []

    def fetch(a, b):
        calls.append((a, b))
        return data[a:b + 1]
    f = pq.ParquetFile(RangedFile(fetch, len(data), block=4096))
    assert f.metadata.num_row_groups == 10
    assert f.read_row_group(7, columns=["text"]).column("text").to_pylist()[3] == "belge 703"
    assert all(b < len(data) for _, b in calls)


def test_cut_key_matches_the_tiercut_map_naming():
    import pytest
    driver = pytest.importorskip("ufakzeka2.data.build.stage1.driver", reason="the first data stage is not in this repository")
    safe_name = driver.safe_name
    k = ("ufakzeka-2/stage1/s2-sp-mt/stage1/finetranslations_tr/"
         "de59a47bea651d1a4e69_finetranslations_tr_data_tur_Latn_002_00004.parquet.parquet")
    assert G.safe_name(k) == safe_name(k)
    assert G.cut_key(k) == ("ufakzeka-2/stage1/s2-tiercut-map/cut/01303477c14555f73845_de59a47bea651d1a4e69_"
                            "finetranslations_tr_data_tur_Latn_002_00004.parquet.parquet.cut.parquet")


def test_store_refuses_writes_outside_its_prefix():
    for bad in ("ufakzeka-2/step3/pack/", "ufakzeka-2/step5/gold_pack_v1"):
        try:
            Store("/nonexistent", bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    s = Store("/nonexistent", "ufakzeka-2/step5/gold_pack_v1/")
    for rel in ("../x", "/abs"):
        try:
            s._wk(rel)
        except ValueError:
            continue
        raise AssertionError(rel)


def test_spec_shares_and_dry_run_figures(tmp_path):
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    spec = G.load_spec(os.path.join(root, "configs", "gold_pack_v1.json"))
    assert spec["total_tokens"] >= spec["steps"] * spec["batch_tokens"] * 1.005
    tiers = {"codes": {"T1": 1}, "tokens_per_word": 1.65, "manifests": []}
    index = {"shards": []}
    tasks = {"tasks": [], "hub": {}}
    rec = G.Records(None, {})
    rec._cache = {spec["tiercut"]: tiers, spec["pack35"] + "data/index.json": index,
                  spec["pack35"] + "tasks.json": tasks, spec["pack35"] + "report.json": {"tasks": {}}}
    avail, notes = G.estimates(spec, rec)
    assert avail["tr_worked_maths"] == 1e8 and notes["instr_en"].startswith("UNMAPPED")
    assert json.dumps(G.allocate(spec, avail))


ARGS = {"init": "init", "data": "ufakzeka-2/step3/pack/data/", "run_dir": "run", "eval_dir": "eval", "store_env": "store.env",
        "store_prefix": "ufakzeka-2/step3/cpt_lr4e5/", "seq": 4096, "batch_tokens": 1048576, "mbs": 4,
        "total_tokens": 3.5e10, "lr_body": 4e-5, "lr_emb": 6e-5, "warmup_steps": 300, "min_lr_frac": 0.0,
        "schedule": "wsd", "decay_start_tokens": 3.0e10, "grad_ckpt": False, "final_hf": True,
        "no_eval_at_start": False, "eval_every": 500, "max_cost": 700.0, "rate_per_hour": 2.0, "seed": 0}


def test_branch_geometry_from_recorded_flags():
    g = G.branch_geometry(ARGS)
    assert (g["start_step"], g["total_steps"], g["steps"]) == (28610, 33378, 4768)
    assert g["tokens"] == 4999610368 and g["windows"] == 4768 * 256
    spec = G.apply_control({"control": {"margin": 0.006}, "seq": 1, "batch_tokens": 1, "steps": 1}, ARGS, "x")
    assert spec["steps"] == 4768 and spec["total_tokens"] == float(int(4999610368 * 1.006))
    try:
        G.branch_geometry(dict(ARGS, schedule="cosine"))
    except ValueError:
        pass
    else:
        raise AssertionError("cosine accepted")


def test_trainer_cmd_repeats_flags_with_overrides():
    cmd = G.trainer_cmd(ARGS, {"data": G.PACK_DATA, "run_dir": "run_gold", "store_prefix": G.BRANCH_PREFIX,
                               "max_cost": 115.0})
    s = " ".join(cmd)
    assert "--lr-body 4e-05" in s and "--warmup-steps 300" in s and "--eval-every 500" in s and "--mbs 4" in s
    assert "--data ufakzeka-2/step5/gold_pack_v1/data/" in s and "--store-prefix ufakzeka-2/step3/cpt_gold_v1/" in s
    assert "--max-cost 115.0" in s and "700" not in s
    assert "--final-hf" in s and "--grad-ckpt" not in s and "--no-eval-at-start" not in s


def test_control_args_picks_newest_complete_checkpoint():
    keys = [("p/ckpt/step-000028610/COMPLETE.json", 1), ("p/ckpt/step-000029000/model.pt", 9),
            ("p/ckpt/step-000028750/COMPLETE.json", 1)]
    name, args = G.control_args(lambda pre: keys, lambda k: {"args": {"k": k}}, "p/")
    assert name == "step-000028750" and args["k"] == "p/ckpt/step-000028750/state.json"


def test_question_and_answer_check():
    page = "Bir web sayfasının metni burada.\n"
    assert G.has_question_and_answer(page + "Soru: Ankara ne zaman başkent oldu?\nCevap: 1923 yılında.")
    assert G.has_question_and_answer(page + "Fotosentez nedir?\nBitkilerin ışıkla besin üretmesidir.")
    assert not G.has_question_and_answer(page + "Fotosentez nedir?\nKlorofil ne işe yarar?")
    assert not G.has_question_and_answer(page + "Soru yok, yalnızca düz metin var.")


class _Tok:
    def encode_batch(self, texts, add_special_tokens=False):
        return [type("E", (), {"ids": list(range(len(t.split())))})() for t in texts]


def test_maths_rows_licence_and_solution_cap():
    s = {"problem": "problem", "solution": "messages", "assemble": "problem_solution_messages",
         "licence_column": "license"}
    allowed = {G.licence_norm(x) for x in ("cc-by-4.0", "cc0-1.0")}
    rows = [{"problem": "What is 2+3?", "license": "CC BY 4.0",
             "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "2 + 3 = 5. Answer 5."}]},
            {"problem": "What is 4+4?", "license": "cc-by-sa-4.0",
             "messages": [{"role": "assistant", "content": "8"}]},
            {"problem": "Long one?", "license": "cc0-1.0",
             "messages": [{"role": "assistant", "content": " ".join(["step"] * 50)}]},
            {"problem": "No licence?", "license": None, "messages": [{"role": "assistant", "content": "x"}]}]
    stats = {}
    kept = G.maths_rows(rows, s, allowed, [], 20, _Tok(), stats)
    assert kept == [("What is 2+3?", "What is 2+3?\n\n2 + 3 = 5. Answer 5.")]
    assert stats == {"licence_cc-by-sa-4.0": 1, "solution_long": 1, "licence_none": 1}
    omr = {"problem": "problem", "solution": "generated_solution", "assemble": "problem_solution",
           "licence_column": None, "card_licence": "cc-by-4.0"}
    got = G.maths_rows([{"problem": "P?", "generated_solution": "<think>a b</think> c d"}], omr, allowed,
                       ["cc-by-4.0"], 20, _Tok(), {})
    assert got == [("P?", "P?\n\na bc d")]       # assemble._THINK_TAG drops the tags and the space after them


def test_gen_manifest_estimate():
    root = os.path.join(os.path.dirname(__file__), "..", "..")
    spec = G.load_spec(os.path.join(root, "configs", "gold_pack_v1.json"))
    rec = G.Records(None, {})
    rec._cache = {spec["tiercut"]: {"codes": {"T1": 1}, "manifests": []},
                  spec["pack35"] + "data/index.json": {"shards": []}, spec["pack35"] + "tasks.json": {"tasks": [], "hub": {}},
                  spec["pack35"] + "report.json": {"tasks": {}},
                  "ufakzeka-2/step5/gen/maths_tr_v1/manifest.json": {"rows_kept": 1000, "shards_data": 2, "bytes": 1},
                  "ufakzeka-2/step5/gen/maths_adapt_v1/manifest.json": {"rows_kept": 500, "shards_data": 1}}
    avail, notes = G.estimates(spec, rec)
    assert avail["tr_worked_maths"] == 1500 * 170 and "3 shards" in notes["tr_worked_maths"]
    plan = G.allocate(spec, dict(avail, instr_tr_fw2hqqa=1e9))
    instr = {r["source"]: r["tokens"] for r in plan["instruction"]["sources"]}
    assert instr["instr_tr_fw2hqqa"] == 2e8 and plan["tr_clean"]["target"] > 0.45 * spec["total_tokens"] + 1.9e8
