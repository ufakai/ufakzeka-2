"""The CPT pack filter (cptfilter.py) on real-looking Turkish strings."""

from ufakzeka2.data.build import cptfilter as F

CLEAN = ("Türkiye'nin en kalabalık şehri İstanbul, iki kıtayı birbirine bağlayan boğazıyla bilinir. Şehirde "
         "ılık bir sonbahar günü, Galata Köprüsü'nde balık tutanlar ve çay içenler görülür. Ağaçlar sararır, "
         "öğrenciler okula döner ve çarşılar kalabalıklaşır.")


def test_clean_text_passes_unchanged():
    assert F.mojibake(CLEAN) == (F.OK, CLEAN)


def test_latin5_read_as_latin1_is_repaired():
    broken = CLEAN.encode("cp1254").decode("latin-1")
    assert "þehri" in broken and "Ýstanbul" in broken
    verdict, fixed = F.mojibake(broken)
    assert verdict == F.REPAIRED and fixed == CLEAN


def test_utf8_read_as_cp1252_is_repaired():
    broken = CLEAN.encode("utf-8").decode("cp1252", errors="replace")
    assert "TÃ¼rkiye" in broken and "Ä°stanbul" in broken
    verdict, fixed = F.mojibake(broken)
    assert verdict == F.REPAIRED and fixed == CLEAN


def test_utf8_read_as_latin1_with_c1_controls_is_repaired():
    broken = CLEAN.encode("utf-8").decode("latin-1")     # ş -> 'Å\x9f', no cp1252 glyph for 0x9f
    verdict, fixed = F.mojibake(broken)
    assert verdict == F.REPAIRED and fixed == CLEAN


def test_double_encoded_utf8_is_repaired():
    once = CLEAN.encode("utf-8").decode("cp1252", errors="replace")
    twice = once.encode("utf-8").decode("cp1252", errors="replace")
    verdict, fixed = F.mojibake(twice)
    assert verdict == F.REPAIRED and fixed == CLEAN


def test_mixed_correct_title_and_broken_body_is_repaired():
    title = "Ürün açıklaması ve kullanım şekli\n"
    body = CLEAN.encode("cp1254").decode("latin-1")
    verdict, fixed = F.mojibake(title + body)
    assert verdict == F.REPAIRED and fixed == title + CLEAN


def test_lossy_replacement_characters_drop():
    lossy = CLEAN.replace("ş", "�").replace("ı", "�")
    assert F.mojibake(lossy)[0] == F.DROP_MOJIBAKE


def test_lossy_question_marks_drop():
    lossy = (CLEAN + " " + CLEAN).replace("ı", "?").replace("ş", "?").replace("ğ", "?")
    assert F.mojibake(lossy)[0] == F.DROP_MOJIBAKE


def test_a_foreign_name_with_one_odd_letter_is_left_alone():
    t = CLEAN + " Konuk sanatçı Björk Guðmundsdóttir bu akşam sahnede."
    assert F.mojibake(t) == (F.OK, t)


def test_questions_in_normal_text_are_not_lossy():
    t = "Ne zaman geliyorsun? Yarın mı? Belki de öbür gün? " * 3
    assert F.mojibake(t)[0] == F.OK


def test_utf8_read_as_cp852_is_repaired():
    broken = CLEAN.encode("utf-8").decode("cp852")       # ı -> '─▒', ş -> '┼č'
    assert "─▒" in broken
    verdict, fixed = F.mojibake(broken)
    assert verdict == F.REPAIRED and fixed == CLEAN


def test_utf8_with_lost_second_bytes_drops():
    # ş = C5 9F and ğ = C4 9F: a proxy that drops 0x9F leaves lone 'Å' and 'Ä' in the words
    lossy = "Genelkurmay BaÅkanlıÄının sitesinde bilgi verildi. Åanlıurfa ve Kilis'te yasa dıÅı geçiÅ."
    assert F.mojibake(lossy)[0] == F.DROP_MOJIBAKE


def test_url_query_strings_are_not_lossy():
    t = CLEAN + " Kaynaklar: " + " ".join(f"site.com/index.php?id={i}&s=haber?p=1" for i in range(12))
    assert F.mojibake(t)[0] == F.OK


def test_broken_symbols_in_correct_turkish_are_not_lossy():
    t = (CLEAN + " ") * 2 + " ".join(f"Madde{i} � önemli" for i in range(12))
    assert F.mojibake(t)[0] == F.OK


# ---- spun spam

ARTICLE = ("Yabancılara sorulduğunda, genel olarak kulağa hoş gelen bir dil olduğu ve Almanca, Rusça gibi sert dilleri "
           "andırdığı fakat onlara kıyasla yumuşak olduğu cevapları alınıyor. Çoğunluk ç, ş, ü gibi seslerin dikkat "
           "çektiğini söylüyor. Türkçe, eklemeli bir dil olarak bilinir ve ses uyumu kuralları vardır. Kelimeler, "
           "kökün sonuna gelen eklerle yeni anlamlar kazanır. Bu yüzden öğrenenler için başta zor görünse de kısa "
           "sürede alışılır.")
# the same article through a Turkish article spinner (gibi -> üzere, dil -> lisan, fakat -> lakin, ...)
SPUN = ("Yabancılara sorulduğunda, genel olarak kulağa güzel gelen bir lisan olduğu ve Almanca, Rusça üzere sert "
        "lisanları andırdığı lakin onlara nazaran yumuşak olduğu karşılıkları alınıyor. Çoğunluk ç, ş, ü üzere "
        "seslerin dikkat çektiğini söylüyor. Türkçe, eklemeli bir lisan olarak bilinir ve ses uyumu kuralları "
        "vardır. Kelimeler, kökün sonuna gelen eklerle yeni manalar kazanır. Bu yüzden öğrenenler için başta zor "
        "görünse de kısa müddette alışılır.")


def test_normal_article_is_kept():
    assert F.decide(ARTICLE, "example.com.tr") == (F.OK, ARTICLE)


def test_spun_article_is_dropped():
    s = F.spam_signals(SPUN)
    assert s.uz_bad == 2 and s.gibi == 0 and s.lex >= 4
    assert F.decide(SPUN, "example.name.tr")[0] == F.SPUN


def test_legit_uzere_after_infinitive_and_participle_is_not_counted():
    t = ("Bilindiği üzere toplantı yarın yapılacak. Ekip, raporu teslim etmek üzere yola çıktı; daha önce "
         "belirttiğimiz üzere bütçe sabit kalacak. Anlaşılacağı üzere süre kısa.")
    assert F.spam_signals(t).uz_bad == 0


def test_word_salad_is_dropped():
    salad = ("Yazıyı Okumak İçin Tıklayın...\n" + " ".join(
        "yarından asude abartmış ilki almışsınızdır izleyebiliyorsunuz kulağa sıkıntınızı sağlayıcılarına "
        "blöf kararlar çektiğini altyapıların telefonun görebilmektesiniz cümlelerin sisteminin".split() * 12) + ".")
    assert F.decide(salad, "bahis.example")[0] == F.SALAD


def test_word_salad_without_the_click_line_is_dropped():
    words = ("kısıtlamalar kontrol mantığıdır kartlar hazırlanır yakıla profili doğrulama kodu gelmiyor yapmalıyız "
             "jokeyin bakılacak ticaret pekiştireceksiniz ufaktan yıllardan çalıştığınızda").split()
    salad = "\n".join(" ".join(words) + "." for _ in range(10))
    assert F.spam(F.spam_signals(salad)) == F.SALAD


def test_a_menu_with_few_function_words_is_not_salad():
    menu = "\n".join(["Sipariş Takip", "Üyelik", "Bayilik Başvurusu", "Kategoriler", "Anı", "Biyografi",
                      "Çocuk Kitapları", "Bilim Dizisi", "Klasikler", "Kargo Ücretsiz"] * 15)
    assert F.spam(F.spam_signals(menu)) is None


def test_host_rule_drops_a_spinner_farm_and_keeps_a_news_site():
    ht = F.HostTable()
    for i in range(12):
        ht.add("farm.name.tr", is_spam=i < 6)
        ht.add("haber.com.tr", is_spam=i == 0)
    other = F.HostTable()
    other.add("farm.name.tr", True)
    ht.merge(other)
    drop = ht.dropped()
    assert drop == frozenset({"farm.name.tr"})
    assert F.decide(ARTICLE, "farm.name.tr", drop)[0] == F.HOST
    assert F.decide(ARTICLE, "haber.com.tr", drop)[0] == F.OK


def test_mojibake_is_repaired_before_the_spam_check():
    broken = ARTICLE.encode("cp1254").decode("latin-1")
    assert F.decide(broken, "example.com.tr") == (F.REPAIRED, ARTICLE)


def test_german_umlauts_in_a_language_page_are_not_mojibake():
    t = CLEAN + " Das Pferd isst etwa zehn Äpfel. At on elma yer. Ärger, Öl, Übung: Äpfel ve Ähren."
    assert F.mojibake(t) == (F.OK, t)


def test_a_few_lost_bytes_in_a_long_clean_page_are_kept():
    t = (CLEAN + "\n") * 30 + "Bir yerde dıÅı ve iÅlem ve geçiÅi yazıyor."
    assert F.mojibake(t) == (F.OK, t)
