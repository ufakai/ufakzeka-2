"""Instruction-constraint checkers and sampler (ufakzeka2/train/ifc.py) and their GRPO reward kind `ifc`.

Turkish cases use real model replies where one shows the rule (fragments of stored ufakzeka-2 replies) and the
Turkish spelling rules the English checkers get wrong. The checkers' agreement with the published IFEval checker on
1,784 stored real verdicts is measured by pipeline/agree.py (needs the stored results, so not run here)."""

import random

import pytest

from ufakzeka2.train import grpo_rewards as GR
from ufakzeka2.train import ifc

END = "<|im_end|>"


# ------------------------------------------------------------------ Turkish case
def test_tr_case_maps_dotted_and_dotless_i():
    assert ifc.tr_lower("IŞIK İSTANBUL") == "ışık istanbul"
    assert ifc.tr_upper("ışık istanbul") == "IŞIK İSTANBUL"
    assert "İ".lower() != "i"                     # the pitfall: Python adds a combining dot


def test_tr_lowercase_reply():
    ok = "istanbul'da ılık bir akşam. ışıklar yanıyor ve insanlar sahilde yürüyor."
    assert ifc.check("case_lower", {}, ok, "tr")
    assert not ifc.check("case_lower", {}, "İstanbul'da ılık bir akşam.", "tr")
    assert not ifc.check("case_lower", {}, "ılık bir akşam, Işıklar yanıyor.", "tr")   # dotless capital I


def test_tr_uppercase_reply():
    assert ifc.check("case_upper", {}, "İSTANBUL'DA ILIK BİR AKŞAM. IŞIKLAR YANIYOR.", "tr")
    assert ifc.tr_upper("istanbul") == "İSTANBUL" and "istanbul".upper() == "ISTANBUL"
    assert not ifc.check("case_upper", {}, "İSTANBUL'DA ılık BİR AKŞAM.", "tr")
    assert ifc.check("capital_words", {"rel": "at_least", "n": 2}, "Bu KESİNLİKLE ÇOK önemli.", "tr")
    assert not ifc.check("capital_words", {"rel": "at_least", "n": 3}, "Bu KESİNLİKLE ÇOK önemli.", "tr")


# ------------------------------------------------------------------ words and sentences
def test_tr_words_keep_apostrophe_suffixes():
    assert ifc.count_words("Ankara'da ve İzmir’de 3 gün kaldım.") == 6


def test_tr_sentences_ordinals_lists_abbreviations():
    t = ("19. yüzyılın sonunda Hırvat ve Sırp ulusları derin bir hoşnutsuzluk taşıyordu. Dr. Ahmet Bey bunu "
         "yazdı. M. K. Atatürk de anlattı!\n1. Giriş bölümü kısa.\n2. Sonuç bölümü uzun.")
    s = ifc.split_sentences(t)
    assert len(s) == 5, s
    assert s[0].startswith("19. yüzyılın")


def test_real_reply_word_count_short_of_target():
    # dpo2_blend on a "300 words or more" request: a short poem (stored reply fragment); clearly below the target
    poem = ("Okaliptüs ağaçları, güzel ve güçlü bir varlıktır,\nYaprakları havayı temizlemek için kullanılır.\n"
            "Yaprakları, ağaçların en değerli hazinesidir,\nYapraklar, havayı temizlemek için kullanılır.")
    assert not ifc.check("len_words", {"rel": "at_least", "n": 300}, poem, "tr")
    assert ifc.check("len_words", {"rel": "less_than", "n": 40}, poem, "tr")
    assert not ifc.check("no_comma", {}, poem, "tr")


# ------------------------------------------------------------------ format
def test_real_reply_highlights_and_paragraphs():
    t = ("*Giriş:*\nRaymond III, 1150 civarında doğdu.\n\n*Siyasi Kariyer:*\nRaymond hükümdar oldu.\n\n"
         "*Sonuç:*\nÖnemli bir isimdi.")
    assert ifc.check("highlights", {"n": 3}, t, "tr")
    assert not ifc.check("highlights", {"n": 4}, t, "tr")
    assert not ifc.check("paragraphs", {"n": 3}, t, "tr")            # blank lines are not *** separators
    star = "Birinci paragraf burada.\n***\nİkinci paragraf burada.\n***\nÜçüncü paragraf."
    assert ifc.check("paragraphs", {"n": 3}, star, "tr")
    assert not ifc.check("paragraphs", {"n": 3}, "Bir.\n***\n***\nİki.\n***\nÜç.", "tr")   # empty middle


def test_two_responses_title_json_bullets_placeholders_sections():
    two = "Birinci cevap şöyle olabilir, kısa ve net.\n******\nİkinci cevap da böyle, biraz farklı."
    assert ifc.check("two_responses", {}, two, "tr")
    assert ifc.check("two_responses", {}, "******\n" + two, "tr")
    assert not ifc.check("two_responses", {}, "Aynı cevap burada yazıyor.\n******\nAynı cevap burada yazıyor.", "tr")
    assert ifc.check("title", {}, "<<Kahvenin Tarihi>>\nKahve Yemen'den yayıldı.", "tr")
    assert not ifc.check("title", {}, "<<>>\nKahve.", "tr")
    assert ifc.check("json", {}, '```json\n{"şehir": "İzmir", "nüfus": 4400000}\n```', "tr")
    assert not ifc.check("json", {}, "{}", "tr")
    assert ifc.check("bullets", {"n": 2}, "* elma\n* armut", "tr")
    assert not ifc.check("bullets", {"n": 2}, "* elma\n* armut\n- kiraz", "tr")
    assert ifc.check("placeholders", {"n": 2}, "Sevgili [isim], [tarih] günü görüşelim.", "tr")
    assert ifc.check("sections", {"n": 2, "word": "BÖLÜM"}, "BÖLÜM 1\nGiriş metni.\nBÖLÜM 2\nSonuç metni.", "tr")


# ------------------------------------------------------------------ keywords, punctuation, start and end
def test_tr_keywords_match_suffixed_forms():
    t = "Kitaplar insanı geliştirir. Kitabı okuyan, kitapları sever."
    assert ifc.kw_count(t, "kitap", "tr") == 2                  # Kitaplar, kitapları (kitabı is a different stem)
    assert ifc.check("kw_include", {"words": ["kitap"]}, t, "tr")
    assert not ifc.check("kw_forbidden", {"words": ["kitap"]}, t, "tr")
    assert ifc.check("kw_forbidden", {"words": ["kitap"]}, "Romanlar insanı geliştirir.", "tr")
    assert ifc.check("kw_frequency", {"word": "İstanbul", "rel": "at_least", "n": 2},
                     "istanbul güzel. İSTANBUL'u severim.", "tr")
    assert ifc.check("letter_frequency", {"letter": "ı", "rel": "at_least", "n": 3}, "IŞIK ılık", "tr")


def test_start_end_quote_postscript_repeat():
    assert ifc.check("quote_wrap", {}, '"Bu bir cevaptır."', "tr")
    assert not ifc.check("quote_wrap", {}, "“Bu bir cevaptır.”", "tr")      # the published rule wants "
    assert ifc.check("end_phrase", {"phrase": "Hepsi bu kadar."}, "Liste yukarıda. Hepsi bu kadar.", "tr")
    assert ifc.check("postscript", {"marker": "Not:"}, "Cevap burada.\n\n**Not:** yarın görüşürüz.", "tr")
    assert ifc.check("postscript", {"marker": "P.P.S"}, "Bitti.\n\nP.P.S. Bir şey daha var.", "en")
    req = "Bana İzmir'i anlat."
    assert ifc.check("repeat_request", {}, req + "\n\nİzmir Ege'nin incisidir ve çok güzeldir.", "tr", req)
    assert not ifc.check("repeat_request", {}, "İzmir Ege'nin incisidir ve çok güzeldir.", "tr", req)


def test_reply_language():
    assert ifc.reply_language("İzmir Ege'nin en büyük şehirlerinden biridir ve çok güzeldir.") == "tr"
    assert ifc.reply_language("Izmir is one of the largest cities on the Aegean coast and it is lovely.") == "en"
    assert ifc.check("respond_language", {"lang": "en"}, "The capital of Turkey is Ankara and it is big.", "tr")


# ------------------------------------------------------------------ reward kind
def _v(cons, lang="tr", request="Bana İzmir'i anlat."):
    return {"kind": "ifc", "lang": lang, "constraints": cons, "request": request}


def test_reward_share_and_floors():
    v = _v([{"id": "no_comma", "args": {}}, {"id": "title", "args": {}}])
    s = GR.score(v, "<<İzmir>>\nİzmir Ege'nin incisidir ve çok güzeldir." + END, True)
    assert s.reward == 1.0 and s.passed
    s = GR.score(v, "İzmir Ege'nin incisidir, çok güzeldir ve denizi vardır." + END, True)
    assert s.reward == 0.0 and not s.passed
    s = GR.score(v, "<<İzmir>>\nİzmir Ege'nin incisidir, çok güzeldir." + END, True)
    assert s.reward == 0.5 and not s.passed
    assert GR.score(v, "<<İzmir>>\nİzmir güzeldir", False).reward == 0.0             # no end token
    # a Turkish request answered in English gets 0 even when the format is right
    s = GR.score(v, "<<Izmir>>\nIzmir is one of the largest cities and it is on the coast." + END, True)
    assert s.reward == 0.0
    # English rows are not floored by the shared long-English check
    ve = _v([{"id": "case_lower", "args": {}}], "en", "Tell me about Izmir.")
    txt = ("izmir is a large city on the aegean coast of turkey and it is known for its mild weather, "
           "its long seaside promenade and its old market, and the people there are friendly to visitors.")
    assert GR.score(ve, txt + END, True).reward == 1.0
    assert GR.check_verifier(v) == []
    assert GR.check_verifier(_v([{"id": "nope", "args": {}}]))


# ------------------------------------------------------------------ sampler
REQS = {"tr": ["Evde ekşi maya ekmeği nasıl yapılır, adım adım anlatır mısın?",
               "Kış aylarında bitkileri balkonda korumak için neler yapabilirim?",
               "Yeni başlayan biri için koşu programı önerir misin?"],
        "en": ["How do I make sourdough bread at home, step by step?",
               "What can I do to protect balcony plants during winter?"]}


@pytest.mark.parametrize("lang", ["tr", "en"])
def test_sampler_valid_and_deterministic(lang):
    seen = set()
    for seed in range(400):
        req = REQS[lang][seed % len(REQS[lang])]
        out = ifc.sample(req, lang, random.Random(seed))
        assert out is not None
        cons, text, max_new = out
        assert out == ifc.sample(req, lang, random.Random(seed))
        assert 1 <= len(cons) <= 4 and 768 <= max_new <= 1280 and text
        ids = [c["id"] for c in cons]
        assert all(not ifc.conflicts(a, b) for i, a in enumerate(ids) for b in ids[i + 1:])
        assert ifc.check_verifier(_v(cons, lang, req)) == []
        for c in cons:
            assert "{" not in text and "}" not in text.replace("{}", "")
        if lang == "tr":
            assert ifc.reply_language(text) != "en"
        seen.update(ids)
    assert len(seen) >= 22                          # nearly every constraint type is drawn


def test_sampler_keywords_come_from_the_request():
    for seed in range(200):
        out = ifc.sample(REQS["tr"][0], "tr", random.Random(seed))
        for c in out[0]:
            for w in c["args"].get("words", []) + ([c["args"]["word"]] if "word" in c["args"] and c["id"].startswith("kw")
                                                   else []):
                assert w in ifc.content_words(REQS["tr"][0], "tr")


def test_plain_text_voice_guard():
    assert ifc.check("plain_text", {}, "Yarın İzmir'de hava güneşli, en yüksek 18 derece olacak.", "tr")
    for bad in ("**Yarın** güneşli.", "- güneşli\n- 18 derece", "# Hava\nGüneşli.", "1. Güneşli\n2. Ilık",
                "Hava *çok* güzel."):
        assert not ifc.check("plain_text", {}, bad, "tr"), bad
    assert "plain_text" not in ifc.WEIGHTS                 # a replay-only check, never sampled


def test_tool_rows_penalise_calls_and_tool_ground_declines():
    v = {"kind": "ifc", "lang": "tr", "request": "Kışın bitkileri nasıl korurum?",
         "constraints": [{"id": "no_comma", "args": {}}], "tools": [{"type": "function", "function": {"name": "set_timer"}}]}
    ok = "Saksıları içeri alın ve sulamayı azaltın. Yaprakları rüzgardan koruyun."
    assert GR.score(v, ok + END, True).reward == 1.0
    assert GR.score(v, "Elimdeki araçlar bu konuda yardımcı olmaya uygun değil." + END, True).kind == "tool_decline"
    assert GR.score(v, "Bunu yapamam ama başka bir şey sorabilirsin." + END, True).reward == 0.0
    assert GR.score(v, '<tool_call>\n{"name": "set_timer", "arguments": {}}\n</tool_call>' + END, True).reward == 0.0
    v_no = dict(v, tools=[])                       # the same decline without a tool list is not this guard's case
    assert GR.score(v_no, "Elimdeki araçlar bu konuda yardımcı olmaya uygun değil." + END, True).kind != "tool_decline"
    g = dict(v, constraints=[{"id": "no_decline", "args": {}}])
    assert GR.score(g, ok + END, True).passed


def test_turkish_wording_suffixes():
    assert [ifc.tr_ablative(n) for n in (2, 3, 5, 6, 9, 10, 40, 100)] == ["den", "ten", "ten", "dan", "dan", "dan", "tan", "den"]
    t = ifc.describe({"id": "capital_words", "args": {"rel": "less_than", "n": 5}}, "tr", random.Random(0))
    assert "5'ten" in t
    t = ifc.describe({"id": "kw_forbidden", "args": {"words": ["vaktim"]}}, "tr", random.Random(0))
    assert "kelimeleri" not in t and "kelimelerini" not in t
