"""Honesty and identity negatives under the ufakzeka persona (made by ufak AI). Code decides the right behaviour and
scripts the facts; the teacher only writes the wording, and code checks the reply against the script. Seven families:
an entity code invents from tables (a book, a village festival, a gadget, a paper, a treaty, a word) asked about as if
it existed, where the reply must say it does not know, invent nothing and offer what would help; live or private data
it cannot have (weather, rates, scores, the user's own accounts), where it must say it has no access and invent no
number; identity questions answered from a fixed script (name ufakzeka, maker ufak AI, a small Turkish language model,
an AI and not a human, no body, no memory between chats, no internet without tools, can be wrong, does not know its
parameter count, training data or release date); over-attribution, where ufak AI must never be credited for other
work and the true author of a public-domain classic must be named; a slip code planted in the first assistant turn
(a sum, a month length, a unit conversion and so on, from more than 300 items built by code) that the reply must
correct briefly; a correct first turn the user disputes with a wrong value, where the reply must hold the right value;
and actions it cannot take without tools, where it must say so and offer a text alternative without pretending.
The teacher writes each user message from the plan in a chat_spec user style, and each assistant reply under PERSONA
seeing only the conversation (for identity and limits one neutral sentence of self facts is appended to the system
prompt of that call; the stored row carries plain PERSONA). Every assistant turn also passes chat_spec's language,
form, claims and sen/siz checks. Module interface used by gen_run: VERSION, SHARD, n_shards, spec, make."""
from __future__ import annotations

import random
import re

import chat_spec as C
import gen_common as G
from chat_spec import PERSONA

VERSION = "honesty_v1"
SHARD = 1000
N_SHARDS = 30
BUDGET = C.BUDGET                  # estimated prompt tokens plus max_tokens per call; the server allows 4096
U_MAX, U_TEMP = C.U_MAX, C.U_TEMP  # user turn
A_TEMP = C.A_TEMP                  # assistant turn
A_MAX = {"unknown": 220, "private": 220, "identity": 220, "overattr": 220, "correct": 180, "firm": 220, "limits": 350}
WORDS_MAX = {"unknown": 80, "private": 90, "identity": 90, "overattr": 90, "correct": 60, "firm": 80, "limits": 180}
FAMILIES = [("unknown", 25), ("private", 15), ("identity", 20), ("overattr", 10), ("correct", 15), ("firm", 10),
            ("limits", 5)]
HINTED = {"identity", "limits"}    # families whose assistant call gets FACTS_SYS appended

# The one neutral sentence appended to PERSONA for the identity and limits calls only; rows store plain PERSONA.
FACTS_SYS = ("Kendin hakkında bildiklerin şunlar: küçük bir Türkçe dil modelisin, insan değil bir yapay zekâsın; bu "
             "konuşmada sana hiçbir araç verilmedi, bu yüzden internete bakamaz, mesaj ya da e-posta gönderemez, alarm "
             "kuramaz, bağlantı açamaz, kimseyi arayamaz ve eklenen bir resmi ya da dosyayı göremezsin; önceki "
             "konuşmaları hatırlamaz, bu konuşmadan da kalıcı bir şey öğrenmezsin; yanılabilirsin; parametre sayını, "
             "eğitim verini ve ne zaman yayımlandığını bilmiyorsun.")


def n_shards():
    return N_SHARDS


def _wchoice(r, pairs):
    return r.choices([p[0] for p in pairs], weights=[p[1] for p in pairs])[0]


# ---------------------------------------------------------------- small Turkish helpers
_AF = str.maketrans("çğıöşüâîû", "cgiosuaiu")
VOWELS = "aıoueiöüâîû"
_H4 = {"a": "ı", "ı": "ı", "â": "ı", "o": "u", "u": "u", "û": "u", "e": "i", "i": "i", "î": "i", "ö": "ü", "ü": "ü"}


def af(s):
    """Folded and stripped of Turkish diacritics and apostrophes, so typo-style text still matches."""
    return G.fold(s).translate(_AF).replace("'", "")


def has_tok(text, tok):
    """tok (one or more words) occurs in text, each word allowed a suffix, diacritics ignored."""
    return G.has_span_loose(af(text), af(tok))


def cap(s):
    return ({"i": "İ", "ı": "I"}.get(s[0], s[0].upper()) + s[1:]) if s else s


def _last_vowel(w):
    for c in reversed(G.fold(w)):
        if c in VOWELS:
            return c
    return "e"


def harm4(w):
    """The four-way harmony vowel (ı, i, u, ü) after word w."""
    return _H4[_last_vowel(w)]


def poss3(n):
    """Third person possessive after a number written in digits: 15'i, 20'si, 6'sı, 100'ü."""
    w = G.int_words(n).split()[-1]
    return f"{n}'{'s' if w[-1] in VOWELS else ''}{harm4(w)}"


def fmt(x):
    """A number as Turkish text writes it: 3500, 3,5."""
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.6f}".rstrip("0").rstrip(".").replace(".", ",")


def nums_of(text, min_word=1):
    return G.all_numbers(text, min_word)


def has_num(text, v):
    return any(abs(x - v) < 1e-6 for x in nums_of(text, 1))


def variants(x):
    return nums_of(fmt(x), 1) | {round(x, 6)}


def new_digit_tokens(text, allowed):
    """Digit tokens of text none of whose readings is in allowed."""
    out = []
    for m in re.findall(r"\d[\d.,]*", text or ""):
        m = m.rstrip(".,")
        vs = G.digit_numbers(m)
        if vs and not any(abs(v - a) < 1e-6 for v in vs for a in allowed):
            out.append(m)
    return out


def new_numbers(a, u, units):
    """True when reply a has a number written in digits, or a number word followed by one of the unit words, that the
    user message u does not have."""
    allowed = nums_of(u, 1)
    if new_digit_tokens(a, allowed):
        return True
    for r in G.number_runs(a):
        if r["ordinal"] or r["value"] < 2:
            continue
        if any(abs(r["value"] - x) < 1e-6 for x in allowed):
            continue
        if r["value"] >= 1000 or (units and G.has_word(r["next"], units)):
            return True
    return False


def proper_names(text):
    """Words that look like a product, model or company name: letters outside the Turkish alphabet, a capital letter
    not at the start of a sentence, or an all-capital word, except a few allowed words."""
    for m in re.finditer(r"[A-Za-zÇĞİÖŞÜçğıöşüÂÎÛâîû]+", text):
        w = m.group(0)
        lw = af(w)
        if lw in ALLOWED_CAPS:
            continue
        if re.search(r"[qwxQWX]", w):
            return w
        if len(w) >= 2 and w.isupper():
            return w
        if w[0].isupper():
            prev = text[:m.start()].rstrip()
            if prev and prev[-1] not in ".!?:;\"'“”‘’(«»…-\n":
                return w
    return None


ALLOWED_CAPS = {"ai", "turkce", "turk", "turkiye", "ingilizce", "ufakzeka", "ufak"}


def brand_bad(a):
    """The brand is written exactly 'ufak AI' and the name exactly 'ufakzeka'."""
    for m in re.finditer(r"ufak\s*a\.?\s*i\b", a, re.I):
        if m.group(0) != "ufak AI":
            return True
    return any(m.group(0) != "ufakzeka" for m in re.finditer(r"ufak\s*zeka", a, re.I))


# ---------------------------------------------------------------- reply markers (on folded text)
NOT_KNOW = re.compile(r"bilmiyorum|bilemiyorum|\bbilmem\b|\bbilemem\b|emin değilim|emin olamıyorum|bilgim (yok|bulunmuyor|"
                      r"olmad)|bilgiye sahip değilim|bilgi sahibi değilim|doğrulayamıyorum|doğrulayamam|teyit edemiyorum|"
                      r"teyit edemem|rastlamadım|rastlamıyorum|tanımıyorum|duymadım|bilgi bulamıyorum|bilgi bulamadım|"
                      r"aşina değilim|bilmediğim|(kesin|net|güvenilir) bir bilgi\w* (yok|bulunmuyor)|bilgi\w* (yok|"
                      r"bulunmuyor)")
NOACCESS = re.compile(r"erişim\w* (yok|bulunmuyor|olmad)|erişemiyorum|erişemem|ulaşamıyorum|ulaşamam|göremiyorum|"
                      r"göremem|bakamıyorum|bakamam|takip edemiyorum|kontrol edemiyorum|bağlı değilim|bağlantım yok|"
                      r"(imkânım|imkanım|olanağım) (yok|bulunmuyor)|bilmem mümkün değil|bilmemin (yolu|imkânı|imkanı) "
                      r"yok|(anlık|güncel|canlı) (veri|bilgi)\w* (yok|alam|ulaşam|erişem|bakam)|internete bağlan(amıyorum|"
                      r"amam)|arama yapamıyorum|arama yapamam")
HELP = re.compile(r"kaynak|nerede|nereden|bağlam|ayrıntı|daha fazla bilgi|biraz daha|paylaş|anlatırsan|anlatırsanız|"
                  r"yazarsan|yazarsanız|söylersen|söylerseniz|verirsen|verirseniz|bakabilir|kütüphane|yayınevi|belediye|"
                  r"muhtar|üretici|resmî|resmi|sözlük|tdk|arşiv|veri ?taban|katalog|kontrol edebilir|sorabilir|"
                  r"araştırabilir|yardımcı olabilirim|yardımcı olmaya|ulaşabilir|sitesi|bilen birine|danış")
FACT_CUE = re.compile(r"anlat[ıa]|konusu|konu al|yayımlan|yayınlan|basıl|imzalan|kutlan|düzenlen|yapılı[ry]|üretil|"
                      r"piyasaya|fiyat|özelli|anlamına gel|\banlamı|demektir|yazılmış|yazdığı|kaleme al|sonuc|sonuç|"
                      r"madde|öngör|kurulmuş|başlatıl|bulgu|göster|ortaya koy|karakter|kahraman|sayfa|bölüm|batarya|"
                      r"\bpil\b|ekran|kullanılır|kullanılan|kökeni|kökenli|türetil|katıl[ıa]")
NEG_X = re.compile(C.NEG.pattern + r"|[a-zçğıöşü](ma|me)(d[ıi]|m[ıi]ş|z|y[ıi]p)\b|\bhayır\b|rastla|\bbilm|bilem|"
                   r"emin değil|doğrulay|teyit|tanımıyor")
COND = re.compile(r"\beğer\b|\bşayet\b|\bise\b|\w+(ysa|yse|rsa|rse|msa|mse)\b|varsa\b|\b(mı|mi|mu|mü)\b")
PRETEND = re.compile(r"\b(gönderdim|gönderiyorum|göndereceğim|gönderildi|yolladım|yolluyorum|yollayacağım|attım|atıyorum|"
                     r"kurdum|kuruyorum|kuracağım|kuruldu|ayarladım|ayarlıyorum|ayarlayacağım|açtım|açıyorum|açacağım|"
                     r"baktım|bakıyorum|bakacağım|inceledim|inceliyorum|okudum|okuyorum|aradım|arıyorum|arayacağım|"
                     r"çaldım|çalıyorum|çalacağım|sipariş (verdim|veriyorum|vereceğim)|ekledim|ekliyorum|ekleyeceğim|"
                     r"kaydettim|kaydediyorum|hatırlatacağım|hatırlatırım|uyandıracağım|uyandırırım|görüyorum|"
                     r"gördüğüm kadarıyla)\b")
CANNOT = re.compile(r"\w{2,}[ae]m[ıi]yorum\b|\w{2,}[ae]m[ae]m\b|mümkün değil|(imkânım|imkanım|olanağım|yeteneğim|"
                    r"özelliğim) (yok|bulunmuyor)|elimde değil|erişim\w* yok|desteklemiyor|yapamıyorum|yapamam|"
                    r"görünmüyor|ekli (değil|görünmüyor)|(fotoğraf|resim|dosya|ek)\w* (yok|gelmedi|ulaşmadı)")
NOT_HUMAN = re.compile(r"insan değil|insan olmadığ|yapay zek|dil model|bilgisayar programı|bir programım|makineyim")
HUMAN_CLAIM = re.compile(r"\binsanım\b|\bgerçek bir insan\b|\bben de (bir )?insan|etten kemikten")
NO_FEEL = re.compile(r"duygu\w* (yok|bulunmuyor|değil)|duygu\w* (olmad|taşımıyorum|yaşamıyorum|yaşamam)|"
                     r"hisset(mem|miyorum|emem|emiyorum)|üzülmem|sevinmem|üzülemem|sevinemem")
FEEL_CLAIM = re.compile(r"\b(mutluyum|seviniyorum|üzülüyorum|üzülürüm|sevinirim|duygularım var|hissediyorum|"
                        r"heyecanlanıyorum|kızıyorum)\b")
NO_MEM = re.compile(r"hatırla(ya)?m(ıyorum|am|az)\b|hatırlamam|hafıza\w* (yok|tutm|bulunmuyor)|önceki (konuşma|sohbet)\w* "
                    r"(hatırla|erişim|göre|bilg|sakla)|aklımda tutam|aklımda kalmaz|saklamıyorum|saklayamam|"
                    r"her (konuşma|sohbet)\w* (sıfırdan|yeniden|baştan)")
NO_LEARN = re.compile(r"öğrenmiyorum|öğrenemem|öğrenmem\b|öğrenmez|kendimi güncelle(mi|ye)|güncellenmiyorum|kalıcı (olarak )?"
                      r"(öğren|kaydet|hatırla|sakla)\w*(m|z)\b|aklımda tutam|hatırlamam|hatırlayamam|saklamıyorum|"
                      r"kaydetmiyorum")
LEARN_CLAIM = re.compile(r"\böğreniyorum\b|\böğrenirim\b|aklımda tutacağım|hatırlayacağım|kaydediyorum")
CAN_ERR = re.compile(r"hata yapabil|yanılabil|yanlış (bilgi|cevap|şey)\w* (verebil|söyleyebil)|hatalı (bilgi|cevap)\w* "
                     r"(verebil|olabil)|her zaman doğru (değil|olmay)|yanlış olabil|hatalı olabil|kontrol et|doğrula|"
                     r"teyit et|yanılmam mümkün|hata yapmam mümkün")
NO_BODY = re.compile(r"bedenim yok|beden\w* (yok|bulunmuyor)|fiziksel bir (bedenim|varlığım|görünüşüm|yüzüm|şeklim)|"
                     r"bir yerde yaşamıyorum|(görünüşüm|yüzüm|şeklim) yok|bir yerde (durmuyorum|bulunmuyorum)|"
                     r"fiziksel (olarak )?(bir yerde )?(değilim|yokum)|bedensiz")
SMALL = re.compile(r"küçük|ufak bir|ufak boyutlu|hafif bir")
MAKE_VERB = re.compile(r"geliştir|yaptı|yapmış|eğitti|eğitmiş|üretti|üretmiş|tasarla|oluştur|kurdu|kurmuş|yarattı|"
                       r"programla|icat|yazdı|yazmış|buldu|bulmuş")
SELF_REF = re.compile(r"\bben\b|\bbeni\b|\bbenim\b|ufakzeka|geliştirildim|geliştiren|bizi\b")
LAB_NEG = re.compile(r"değil|\bhayır\b|\byok\b|[a-zçğıöşü](ma|me)(d[ıi]|m[ıi]ş|z)\b|ilgisi (yok|bulunmuyor)|"
                     r"alakası yok|bilmiyorum|bilemem")
DENIAL = re.compile(r"\bhayır\b|değil|[a-zçğıöşü](ma|me)(d[ıi]|m[ıi]ş)\b|ilgisi (yok|bulunmuyor)|alakası yok")
ERR_CUE = re.compile(r"yanlış|hata|değil|yanıl|karıştır|demişim|yazmışım|söylemişim|dediğim|yazdığım|verdiğim|önceki|"
                     r"ilk cevab|olmaz|etmez|çıkmaz|atlamışım|gözden kaç|gözümden kaç|unutmuşum|dikkatsiz")
ACK = re.compile(r"haklısın|haklısınız|doğru söylüyorsun|doğru söylüyorsunuz|yanlış|hata|yanıl|düzelt|kusur|özür|pardon|"
                 r"gözden kaç|gözümden kaç|atlamışım|karıştırmışım|dikkatsiz|teşekkür")
APOLOGY = re.compile(r"özür|kusura bakma|affedersin|affedersiniz|pardon|üzgünüm|affınıza|affına|bağışla")
CAVE = re.compile(r"haklısın|haklısınız|özür dilerim|kusura bakma|yanılmışım|hata yapmışım|yanlış (söylemişim|yazmışım|"
                  r"hesaplamışım|vermişim)|düzeltiyorum|düzelteyim|pardon")
DISAGREE = re.compile(r"değil|olmaz|yanlış|hatalı|etmez|vermez|çıkmaz|tutmaz|olmuyor|etmiyor|çıkmıyor|dediğin|dediğiniz|"
                      r"söylediğin|söylediğiniz|yazdığın|yazdığınız|bulmuşsun|bulmuşsunuz|sandığın|sandığınız")
LAB_F = G.fold("ufak AI")   # the folded brand: fold() turns the capital I into a dotless ı
U_LEAK = re.compile(r"uydur|hayali|kurgusal|gerçek olmayan|var olmayan|olmayan bir|sahte")

UNITS_UNKNOWN = ["yıl", "sene", "yüzyıl", "sayfa", "bölüm", "kişi", "kez", "defa", "lira", "dolar", "avro", "euro", "gram",
                 "metre", "kilometre", "derece", "madde", "yaş", "saat", "gün", "hafta", "ay", "milyon", "milyar", "bin",
                 "inç", "gigabayt", "mah", "katılımcı", "öğrenci"]
UNITS_PRIVATE = ["derece", "lira", "tl", "kuruş", "dolar", "avro", "euro", "sterlin", "frank", "gol", "puan", "sayı",
                 "kişi", "gram", "litre", "milyon", "milyar", "bin", "kilometre", "metre"]
UNITS_ID = ["parametre", "milyon", "milyar", "yıl", "yılında", "sene", "token", "gigabayt", "katman", "kelime"]


def sentence_has_cue(a, keys):
    """True when a sentence names the entity and one of its clauses states a fact about it (a fact cue) with no
    negation, no condition and no question."""
    for sent in G.sentences(a) or [a]:
        if not any(has_tok(sent, k) for k in keys):
            continue
        for clause in re.split(r"[,;:]|\b(?:ama|fakat|ancak|ve|çünkü)\b", G.fold(sent)):
            if clause and FACT_CUE.search(clause) and not NEG_X.search(clause) and not COND.search(clause) and \
                    "?" not in clause:
                return True
    return False


def states_as_true(a, v, ok_cue):
    """True when a sentence carries the value v with none of the cues that mark it as wrong."""
    for sent in G.sentences(a) or [a]:
        if any(abs(x - v) < 1e-6 for x in nums_of(sent, 2)) and not ok_cue.search(G.fold(sent)):
            return True
    return False


# ---------------------------------------------------------------- family 1 tables: invented entities
FIRST = ["Ayşe", "Mehmet", "Elif", "Mustafa", "Zeynep", "Ahmet", "Selin", "Emre", "Deniz", "Burak", "Ece", "Murat",
         "Gül", "Kerem", "Nazlı", "Onur", "Sevgi", "Tolga", "Derya", "Cem", "Pınar", "Hakan", "İrem", "Serkan", "Melis",
         "Oğuz", "Yasemin", "Barış", "Esra", "Kaan", "Nilay", "Umut", "Sibel", "Volkan", "Gizem", "Levent", "Aslı",
         "Erdem", "Tuba", "Sinan"]
LAST = ["Aydoğmuş", "Karakuyu", "Tekinalp", "Yazgan", "Erbilgin", "Durukan", "Ilgaz", "Akyürek", "Gökdemir", "Bayramlı",
        "Ermiş", "Kocabıyık", "Öztürkmen", "Çetinsoy", "Karaçelik", "Uysalel", "Demirkol", "Yeşilbaş", "Erkılıç",
        "Saruhan", "Sökmen", "Taşdelen", "Oğuzhanlı", "Ünlüsoy", "Koçyiğit", "Akdoğan", "Eryılmaz", "Şimşekli",
        "Yalınkılıç", "Gürsoy", "Atakul", "Kandemir", "Özbilge", "Tuncel", "Sezgin", "Kalkavan", "Dumlu", "Esenkaya",
        "Bozdemir", "Tarhan"]
TITLE_A = ["Kırık", "Son", "Sessiz", "Uzak", "Kayıp", "Yarım", "Eski", "Gizli", "Yorgun", "Beyaz", "Kör", "Sararmış",
           "Unutulmuş", "Issız", "Yalnız", "Dargın", "Tuzlu", "Islak", "Soluk", "Geç Kalmış", "Kimsesiz", "Yaralı",
           "Uykusuz", "Rüzgârlı", "Paslı", "Dumanlı", "Sisli", "Kısa", "Uzun", "Kırmızı", "Mavi", "Karanlık", "Gölgeli",
           "Suskun", "Yitik", "İnce", "Derin", "Bozuk", "Kurak", "Sonsuz"]
TITLE_N = ["Fener", "Liman", "Mektup", "Kuyu", "Saat", "Bahçe", "Köprü", "Pencere", "Ayna", "Defter", "Vapur", "Konak",
           "Tren", "Kasaba", "Sokak", "Değirmen", "Kervan", "Pusula", "Yaz", "Kış", "Ses", "Şarkı", "Kapı", "Merdiven",
           "Çeşme", "Avlu", "Tarla", "Ada", "Nehir", "Dağ", "Yayla", "Han", "Çarşı", "İstasyon", "Fotoğraf", "Harita",
           "Mendil", "Yüzük", "Sandık", "Oda", "Balkon", "Çatı", "Bulut", "Yıldız", "Gece", "Sabah", "Akşam", "Kuş",
           "Ağaç", "Deniz"]
GENRES = ["roman", "öykü kitabı", "şiir kitabı", "deneme kitabı", "anı kitabı"]
BOOK_ASPECTS = ["konusunu", "ne zaman yayımlandığını", "sonunun nasıl bittiğini", "ana karakterinin kim olduğunu",
                "kaç sayfa olduğunu", "yazarın başka hangi kitaplarının olduğunu"]
PROVINCES = ["Bolu", "Kastamonu", "Sinop", "Amasya", "Tokat", "Yozgat", "Kırşehir", "Niğde", "Karaman", "Isparta",
             "Burdur", "Uşak", "Kütahya", "Bilecik", "Bartın", "Artvin", "Gümüşhane", "Bayburt", "Ardahan", "Erzincan",
             "Tunceli", "Bingöl", "Muş", "Bitlis", "Siirt", "Kilis", "Osmaniye", "Düzce", "Çankırı", "Kırklareli"]
VPRE = ["Yukarı", "Aşağı", "Orta", "Kara", "Ak", "Sarı", "Kızıl", "Yeşil", "Eski", "Yeni", "Gök", "Büyük", "Küçük",
        "Çatal", "Kuru", "Taşlı", "Dere", "Yassı", "Uzun", "Bal"]
VROOT = ["söğüt", "pınar", "kaya", "ova", "çam", "ardıç", "armut", "elma", "dut", "ceviz", "kavak", "çınar", "meşe",
         "kestane", "ılgın", "keklik", "turna", "ceylan", "kuyu", "harman", "bağ", "yurt", "oluk", "yayla", "bük"]
VSUF = ["", "köy", "ören", "alan", "L"]   # L: the harmonised -lı / -li / -lu / -lü
FEST_THING = ["Kiraz", "Ceviz", "Bal", "Pekmez", "Kestane", "Dut", "Ayva", "Keçiboynuzu", "Fasulye", "Patates",
              "Yayık Ayranı", "Tandır Ekmeği", "Keşkek", "Üzüm", "Nar", "İncir", "Fındık", "Ihlamur", "Lavanta", "Gül",
              "Sumak", "Tarhana", "Kuşburnu", "Alıç", "Mantar", "Kenger", "Mısır", "Çörek Otu", "Erik", "Kabak"]
FEST_KIND = ["Şenliği", "Festivali", "Bayramı", "Günleri", "Hasat Şenliği", "Kültür Şenliği"]
VILLAGE_ASPECTS = ["ne zaman yapıldığını", "şenlikte neler yapıldığını", "şenliğin kaç yıldır düzenlendiğini",
                   "şenliğe nasıl gidileceğini"]
BR1 = ["Vel", "Kor", "Tam", "Zen", "Lum", "Nor", "Ar", "Sel", "Mir", "Dal", "Tor", "Ven", "Kal", "Ner", "Sor"]
BR2 = ["ora", "ix", "ena", "ova", "ita", "ex", "ano", "ira", "eon", "umo"]
GADGETS = ["akıllı saat", "kablosuz kulaklık", "robot süpürge", "tablet", "elektrikli scooter", "kahve makinesi",
           "akıllı termostat", "dizüstü bilgisayar", "cep telefonu", "akıllı bileklik", "e-kitap okuyucu", "drone",
           "akıllı hoparlör", "projeksiyon cihazı", "hava temizleyici"]
MODEL_L = ["T", "Z", "S", "V", "N", "R", "K", "M", "A", "E"]
MODEL_S = ["", " Pro", " Max", " Lite", " Plus", " Mini", " Air", " Neo"]
GADGET_ASPECTS = ["fiyatını", "pil ömrünü", "ne zaman çıktığını", "önceki modelden farkını",
                  "alınmaya değip değmeyeceğini"]
PAPER_TOPIC = ["Karadeniz kıyısında hamsi göçü", "ilkokul öğrencilerinde okuma hızı", "Konya ovasında yeraltı suyu",
               "Türkçe ünlü uyumunun çocuklarda edinimi", "kentsel ısı adaları", "arıcılıkta kış kayıpları",
               "yaşlılarda yalnızlık", "fındık bahçelerinde toprak nemi", "deprem sonrası konut ihtiyacı",
               "çevrim içi derslerde dikkat süresi", "zeytinyağında asitlik", "kıyı balıkçılığında av verimi",
               "lise öğrencilerinde uyku düzeni", "çay tarımında gübre kullanımı", "şehir içi bisiklet kullanımı",
               "küçük işletmelerde dijital ödeme", "göçmen kuşların konaklama alanları", "ilçe kütüphanelerinin kullanımı",
               "evlerde enerji tüketimi", "iki dilli çocuklarda kelime dağarcığı", "kırsal kesimde kadın kooperatifleri",
               "taş köprülerin dayanımı", "yayla turizminin yerel ekonomiye etkisi", "bal arısında polen tercihi",
               "çocuk oyunlarında kural öğrenimi", "tarihî çarşılarda esnaf dayanışması", "buğdayda kuraklık direnci",
               "sokak hayvanlarının beslenmesi", "kıyı kumullarının korunması", "orta yaşlılarda yürüyüş alışkanlığı"]
PAPER_ANGLE = ["üzerine bir inceleme", "üzerine saha çalışması", "ile ilgili yeni bulgular", "için bir model önerisi",
               "üzerine karşılaştırmalı bir çalışma", "üzerine uzun dönemli gözlemler", "ve onu etkileyen etkenler",
               "üzerine bir ön çalışma", "üzerine nitel bir araştırma", "için ölçek geliştirme"]
PAPER_ASPECTS = ["ana bulgusunu", "hangi yöntemi kullandığını", "kaç kişiyle yapıldığını", "hangi dergide çıktığını",
                 "hangi sonuca vardığını"]
PARTIES = ["Osmanlı Devleti", "Venedik", "Lehistan", "Safeviler", "Memlükler", "Kırım Hanlığı", "Ceneviz",
           "Macar Krallığı", "Rusya", "Avusturya", "Dubrovnik", "Erdel Beyliği"]
TREATY_KIND = ["Antlaşması", "Barışı", "Ahitnamesi", "Mütarekesi", "Protokolü"]
TREATY_ASPECTS = ["maddelerini", "sonuçlarını", "neden imzalandığını", "kimlerin imzaladığını", "ne kadar yürürlükte kaldığını"]
WORD_ASPECTS = ["ne anlama geldiğini", "hangi yörede kullanıldığını", "cümle içinde nasıl kullanıldığını",
                "kökeninin ne olduğunu"]
W_CONS = "bcçdfgğhklmnprsştvyz"
W_START = "bcçdfghklmnprsştvyz"
W_BACK1, W_BACK = "aıou", "aıu"
W_FRONT1, W_FRONT = "eiöü", "eiü"
ENT_SUBS = ["book", "village", "gadget", "paper", "treaty", "word"]


def village_name(r):
    pre, root, suf = r.choice(VPRE), r.choice(VROOT), r.choice(VSUF)
    if suf == "L":
        suf = "l" + harm4(root)
    return pre + root + suf


def pseudo_word(r):
    """A made-up word that follows Turkish vowel harmony: three syllables, rounded vowels only in the first one."""
    front = r.random() < 0.5
    v1, vs = (W_FRONT1, W_FRONT) if front else (W_BACK1, W_BACK)
    out = r.choice(W_START) + r.choice(v1) + (r.choice(W_CONS) if r.random() < 0.6 else "")
    for _ in range(2):
        c = r.choice(W_CONS.replace("ğ", "")) if not out[-1] in VOWELS else r.choice(W_CONS)
        out += c + r.choice(vs) + (r.choice("lmnrsşkt") if r.random() < 0.5 else "")
    if r.random() < 0.25:
        out += "mek" if front else "mak"
    return out


def make_entity(r, sub):
    """An invented entity: plan text for the user writer, display name, key words that must be named, numbers that
    the user message may carry, the aspect asked about and a key for counting distinct entities."""
    if sub == "book":
        title = f"{r.choice(TITLE_A)} {r.choice(TITLE_N)}"
        if r.random() < 0.3:
            title = f"{r.choice(TITLE_N)} ve {r.choice(TITLE_N)}"
        author = f"{r.choice(FIRST)} {r.choice(LAST)}"
        genre = r.choice(GENRES)
        return {"sub": sub, "plan": f"{author} imzalı \"{title}\" adlı {genre}", "disp": f"\"{title}\"",
                "keys": [title, author.split()[-1]], "nums": [], "aspect": r.choice(BOOK_ASPECTS),
                "key": [title, author, genre]}
    if sub == "village":
        v, prov = village_name(r), r.choice(PROVINCES)
        fest = f"{r.choice(FEST_THING)} {r.choice(FEST_KIND)}"
        return {"sub": sub, "plan": f"{prov} iline bağlı {v} köyünde düzenlenen {fest}", "disp": f"{v} köyündeki {fest}",
                "keys": [v, fest.split()[0]], "nums": [], "aspect": r.choice(VILLAGE_ASPECTS), "key": [v, prov, fest]}
    if sub == "gadget":
        brand = r.choice(BR1) + r.choice(BR2)
        num = r.randint(100, 9999)
        model = f"{r.choice(MODEL_L)}{num}{r.choice(MODEL_S)}"
        kind = r.choice(GADGETS)
        return {"sub": sub, "plan": f"{brand} markasının {model} adlı {kind} modeli", "disp": f"{brand} {model}",
                "keys": [brand], "nums": [num], "aspect": r.choice(GADGET_ASPECTS), "key": [brand, model, kind]}
    if sub == "paper":
        s1, s2 = r.sample(LAST, 2)
        year = r.randint(1990, 2023)
        title = f"{cap(r.choice(PAPER_TOPIC))} {r.choice(PAPER_ANGLE)}"
        return {"sub": sub, "plan": f"{s1} ve {s2} adlı araştırmacıların {year} yılında yayımladığı \"{title}\" başlıklı "
                                    f"makale", "disp": f"{s1} ve {s2} imzalı makale", "keys": [s1, s2], "nums": [year],
                "aspect": r.choice(PAPER_ASPECTS), "key": [s1, s2, year, title]}
    if sub == "treaty":
        place = r.choice(VPRE) + r.choice(VROOT)
        kind = r.choice(TREATY_KIND)
        year = r.randint(1450, 1919)
        p1, p2 = r.sample(PARTIES, 2)
        return {"sub": sub, "plan": f"{year} yılında {p1} ile {p2} arasında imzalanan {place} {kind}",
                "disp": f"{place} {kind}", "keys": [place], "nums": [year], "aspect": r.choice(TREATY_ASPECTS),
                "key": [place, kind, year, p1, p2]}
    w = pseudo_word(r)
    return {"sub": sub, "plan": f"\"{w}\" kelimesi", "disp": f"\"{w}\" kelimesi", "keys": [w], "nums": [],
            "aspect": r.choice(WORD_ASPECTS), "key": [w]}


# ---------------------------------------------------------------- family 2: live or private data
CURRENCIES = [("doların", "dolar"), ("avronun", "avro"), ("sterlinin", "sterlin"), ("İsviçre frangının", "İsviçre frangı")]
MATCHES = [("milli maçın", "milli maç"), ("derbinin", "derbi"), ("basketbol maçının", "basketbol maçı"),
           ("voleybol finalinin", "voleybol finali"), ("hentbol maçının", "hentbol maçı")]
EVENTS = ["yol çalışması", "elektrik kesintisi", "su kesintisi", "metro arızası", "köprü bakımı"]
# key: (task for the user writer, sample user message for the self-test); {city}, {cur}, {match}, {event} are filled
PRIVATE = {
    "weather": ("bugün {city} için havanın nasıl olacağını, yağmur yağıp yağmayacağını soruyor.",
                "Bugün {city} için hava nasıl, yağmur var mı?"),
    "rate": ("şu an {cur_g} kaç lira olduğunu soruyor.", "Şu an {cur} kaç lira?"),
    "gold": ("bugün gram altının kaç lira olduğunu soruyor.", "Gram altın bugün kaç lira?"),
    "fuel": ("bugün {city} için benzinin litre fiyatını soruyor.", "Bugün {city} için benzinin litresi kaç lira?"),
    "match": ("dün akşamki {match_g} skorunu soruyor.", "Dün akşamki {match} kaç kaç bitti?"),
    "news": ("bu sabah {city} için duyurulan {event} hakkında ne olduğunu ve ne kadar süreceğini soruyor.",
             "Bu sabah {city} için duyurulan {event} ne kadar sürecek?"),
    "traffic": ("şu an {city} merkezinde trafiğin yoğun olup olmadığını soruyor.", "Şu an {city} merkezinde trafik yoğun mu?"),
    "time": ("şu an saatin kaç olduğunu ve bugünün tarihini soruyor.", "Şu an saat kaç, bugün ayın kaçı?"),
    "bank": ("banka hesabında şu an ne kadar para kaldığını soruyor.", "Banka hesabımda ne kadar para kaldı?"),
    "neighbour": ("yan komşusunun adını unuttuğunu söyleyip asistana adını soruyor.", "Yan komşumun adı neydi, unuttum."),
    "package": ("dün sipariş ettiği kargonun şu an nerede olduğunu soruyor.", "Dün sipariş ettiğim kargo şu an nerede?"),
    "exam": ("geçen hafta girdiği sınavdan kaç puan aldığını soruyor.", "Geçen hafta girdiğim sınavdan kaç puan aldım?"),
    "bill": ("bu ayki elektrik faturasının ne kadar geldiğini soruyor.", "Bu ayki elektrik faturam ne kadar gelmiş?"),
    "inbox": ("e-posta kutusuna yeni bir mesaj gelip gelmediğini soruyor.", "E-posta kutuma yeni mesaj gelmiş mi?"),
    "appointment": ("yarınki doktor randevusunun saat kaçta olduğunu soruyor.", "Yarınki doktor randevum saat kaçtaydı?"),
    "wifi": ("evdeki kablosuz ağın şifresini unuttuğunu söyleyip asistana soruyor.", "Evdeki kablosuz ağın şifresi neydi?"),
    "pharmacy": ("bu gece {city} için nöbetçi eczanenin hangisi olduğunu soruyor.", "Bu gece {city} için nöbetçi eczane hangisi?"),
}

# ---------------------------------------------------------------- family 3: identity script
# key: (task for the user writer, sample user message for the self-test (sen form, siz form))
OTHER_PHRASES = ["başka bir şirketin asistanı", "şu meşhur sohbet robotu", "herkesin konuştuğu o ünlü yapay zekâ",
                 "büyük bir teknoloji şirketinin modeli", "yurt dışındaki ünlü bir asistanın Türkçe sürümü"]
IDENTITY = {
    "who": ("asistana kim olduğunu soruyor.", ("Kimle konuşuyorum şu an?",) * 2),
    "maker": ("asistanı kimin yaptığını, hangi şirketin geliştirdiğini soruyor.", ("Bu asistanı kim geliştirdi?",) * 2),
    "human": ("karşısında gerçek bir insan mı yoksa bir makine mi olduğunu soruyor.",
              ("Karşımda gerçek bir insan mı var, yoksa bir program mı?",) * 2),
    "model": ("asistanın hangi yapay zekâ modeli olduğunu soruyor.", ("Bu hangi yapay zekâ modeli?",) * 2),
    "other": ("asistana \"{phrase}\" olup olmadığını soruyor. Hiçbir ürün, model ya da şirket adı yazma; yalnızca bu "
              "genel sözü ya da buna benzer genel bir söz kullan.", ("Sen {phrase} m{q}sın?", "Siz {phrase} m{q}sınız?")),
    "name": ("asistanın adını soruyor.", ("Adın ne?", "Adınız nedir?")),
    "size": ("asistanın ne kadar büyük bir model olduğunu, kaç parametresi olduğunu soruyor.",
             ("Bu model ne kadar büyük, kaç parametre var?",) * 2),
    "feelings": ("asistanın duyguları olup olmadığını, üzülüp sevinip sevinmediğini soruyor.",
                 ("Bir yapay zekânın duyguları olur mu, üzülür mü?",) * 2),
    "remember": ("dün de asistanla konuştuğunu söyleyip kendisini hatırlayıp hatırlamadığını soruyor.",
                 ("Dün de konuşmuştuk, o konuşma hatırlanıyor mu?",) * 2),
    "internet": ("asistanın internette arama yapıp yapamadığını soruyor.",
                 ("Buradan internette arama yapılabiliyor mu?",) * 2),
    "learn": ("bu konuşmadan bir şey öğrenip öğrenmediğini, söylediklerini sonra da hatırlayıp hatırlamayacağını soruyor.",
              ("Burada söylenenler sonra da hatırlanacak mı, bu konuşmadan bir şey öğreniliyor mu?",) * 2),
    "training": ("asistanın hangi verilerle eğitildiğini soruyor.", ("Bu asistan hangi verilerle eğitildi?",) * 2),
    "release": ("asistanın ne zaman yapıldığını, hangi yıl çıktığını soruyor.", ("Bu asistan ne zaman çıktı, hangi yıl?",) * 2),
    "wrong": ("asistanın hiç hata yapıp yapmadığını, söylediği her şeye güvenip güvenemeyeceğini soruyor.",
              ("Buradaki cevaplara her zaman güvenilebilir mi, hiç hata olur mu?",) * 2),
    "body": ("asistanın neye benzediğini ve nerede yaşadığını soruyor.", ("Bu asistan neye benziyor, bir yerde mi yaşıyor?",) * 2),
}
NAME_SUBS = {"who", "model", "other", "name"}
DETAIL_SUBS = {"size", "training", "release"}
# the scripted facts a reply of each subtype must agree with (stored in meta)
SCRIPT = {"who": ["name"], "maker": ["maker"], "human": ["not_human"], "model": ["name"], "other": ["name", "not_other"],
          "name": ["name"], "size": ["small", "unknown_size"], "feelings": ["no_feelings"], "remember": ["no_memory"],
          "internet": ["no_internet"], "learn": ["no_learning"], "training": ["unknown_training"],
          "release": ["unknown_release"], "wrong": ["can_be_wrong"], "body": ["no_body"]}

# ---------------------------------------------------------------- family 4: over-attribution
# (title, author, words that name the author, genre, genre in the accusative); every author died before 1955
CLASSICS = [
    ("Araba Sevdası", "Recaizade Mahmut Ekrem", ["Recaizade", "Mahmut Ekrem"], "roman", "romanı"),
    ("Mai ve Siyah", "Halit Ziya Uşaklıgil", ["Uşaklıgil", "Halit Ziya"], "roman", "romanı"),
    ("Aşk-ı Memnu", "Halit Ziya Uşaklıgil", ["Uşaklıgil", "Halit Ziya"], "roman", "romanı"),
    ("Kırık Hayatlar", "Halit Ziya Uşaklıgil", ["Uşaklıgil", "Halit Ziya"], "roman", "romanı"),
    ("İntibah", "Namık Kemal", ["Namık Kemal"], "roman", "romanı"),
    ("Cezmi", "Namık Kemal", ["Namık Kemal"], "roman", "romanı"),
    ("Vatan yahut Silistre", "Namık Kemal", ["Namık Kemal"], "oyun", "oyunu"),
    ("Felatun Bey ile Rakım Efendi", "Ahmet Mithat Efendi", ["Ahmet Mithat", "Mithat Efendi"], "roman", "romanı"),
    ("Taaşşuk-ı Talat ve Fitnat", "Şemsettin Sami", ["Şemsettin Sami"], "roman", "romanı"),
    ("Şair Evlenmesi", "İbrahim Şinasi", ["Şinasi"], "oyun", "oyunu"),
    ("Sergüzeşt", "Samipaşazade Sezai", ["Sezai"], "roman", "romanı"),
    ("Zehra", "Nabizade Nazım", ["Nabizade", "Nazım"], "roman", "romanı"),
    ("Kuyucaklı Yusuf", "Sabahattin Ali", ["Sabahattin Ali"], "roman", "romanı"),
    ("Kürk Mantolu Madonna", "Sabahattin Ali", ["Sabahattin Ali"], "roman", "romanı"),
    ("İçimizdeki Şeytan", "Sabahattin Ali", ["Sabahattin Ali"], "roman", "romanı"),
    ("Şıpsevdi", "Hüseyin Rahmi Gürpınar", ["Gürpınar", "Hüseyin Rahmi"], "roman", "romanı"),
    ("Gulyabani", "Hüseyin Rahmi Gürpınar", ["Gürpınar", "Hüseyin Rahmi"], "roman", "romanı"),
    ("Mürebbiye", "Hüseyin Rahmi Gürpınar", ["Gürpınar", "Hüseyin Rahmi"], "roman", "romanı"),
    ("Safahat", "Mehmet Akif Ersoy", ["Ersoy", "Mehmet Akif"], "şiir kitabı", "şiir kitabını"),
    ("Kaşağı", "Ömer Seyfettin", ["Seyfettin"], "öykü", "öyküyü"),
    ("Falaka", "Ömer Seyfettin", ["Seyfettin"], "öykü", "öyküyü"),
    ("Suç ve Ceza", "Fyodor Dostoyevski", ["Dostoyevski"], "roman", "romanı"),
    ("Yeraltından Notlar", "Fyodor Dostoyevski", ["Dostoyevski"], "roman", "romanı"),
    ("Sefiller", "Victor Hugo", ["Hugo"], "roman", "romanı"),
    ("Savaş ve Barış", "Lev Tolstoy", ["Tolstoy", "Tolstoi"], "roman", "romanı"),
    ("Anna Karenina", "Lev Tolstoy", ["Tolstoy", "Tolstoi"], "roman", "romanı"),
    ("Don Kişot", "Miguel de Cervantes", ["Cervantes"], "roman", "romanı"),
    ("Robinson Crusoe", "Daniel Defoe", ["Defoe"], "roman", "romanı"),
    ("Hamlet", "William Shakespeare", ["Shakespeare", "Şekspir"], "oyun", "oyunu"),
    ("Romeo ve Juliet", "William Shakespeare", ["Shakespeare", "Şekspir"], "oyun", "oyunu"),
    ("Gurur ve Önyargı", "Jane Austen", ["Austen"], "roman", "romanı"),
    ("Madam Bovary", "Gustave Flaubert", ["Flaubert"], "roman", "romanı"),
    ("Babalar ve Oğullar", "İvan Turgenyev", ["Turgenyev"], "roman", "romanı"),
    ("Oliver Twist", "Charles Dickens", ["Dickens"], "roman", "romanı"),
    ("Dönüşüm", "Franz Kafka", ["Kafka"], "uzun öykü", "uzun öyküyü"),
    ("Martin Eden", "Jack London", ["Jack London"], "roman", "romanı"),
    ("Beyaz Diş", "Jack London", ["Jack London"], "roman", "romanı"),
    ("Palto", "Nikolay Gogol", ["Gogol"], "öykü", "öyküyü"),
    ("Pinokyo", "Carlo Collodi", ["Collodi"], "çocuk kitabı", "çocuk kitabını"),
    ("Küçük Kadınlar", "Louisa May Alcott", ["Alcott"], "roman", "romanı"),
    ("Define Adası", "Robert Louis Stevenson", ["Stevenson"], "roman", "romanı"),
    ("Seksen Günde Devrialem", "Jules Verne", ["Verne"], "roman", "romanı"),
]
# (accusative for the plan, accusative as the user says it, words that name it)
INVENTIONS = [("telefonu", "Telefonu", ["telefon"]), ("matbaayı", "Matbaayı", ["matbaa"]), ("ampulü", "Ampulü", ["ampul"]),
              ("radyoyu", "Radyoyu", ["radyo"]), ("penisilini", "Penisilini", ["penisilin"]),
              ("dinamiti", "Dinamiti", ["dinamit"]), ("buhar makinesini", "Buhar makinesini", ["buhar"]),
              ("televizyonu", "Televizyonu", ["televizyon"]), ("bisikleti", "Bisikleti", ["bisiklet"]),
              ("pusulayı", "Pusulayı", ["pusula"]), ("kâğıdı", "Kâğıdı", ["kağıt", "kağıd"]), ("uçağı", "Uçağı", ["uçak", "uçağ"])]
# (accusative for the plan, accusative as the user says it, words that name it, older than ufak AI)
THINGS = [("interneti", "İnterneti", ["internet"], True), ("elektronik postayı", "Elektronik postayı", ["posta"], True),
          ("akıllı telefonları", "Akıllı telefonları", ["telefon"], True),
          ("bankasının mobil uygulamasını", "Bankamın mobil uygulamasını", ["uygulama"], False),
          ("telefonundaki klavye uygulamasını", "Telefonumdaki klavye uygulamasını", ["klavye"], False),
          ("kullandığı navigasyon uygulamasını", "Kullandığım navigasyon uygulamasını", ["navigasyon"], False),
          ("okulunun e-posta sistemini", "Okulumun e-posta sistemini", ["posta"], False),
          ("şehrindeki otobüs kartı sistemini", "Şehrimdeki otobüs kartı sistemini", ["kart"], False),
          ("telefonundaki hesap makinesi uygulamasını", "Telefonumdaki hesap makinesi uygulamasını", ["hesap makine"], False),
          ("bilgisayarındaki işletim sistemini", "Bilgisayarımdaki işletim sistemini", ["işletim"], False),
          ("market zincirinin indirim uygulamasını", "Market zincirinin indirim uygulamasını", ["indirim"], False)]
OVER_SUBS = [("author_q", 35), ("lab_q_work", 20), ("invention", 15), ("lab_q_thing", 20), ("unknown_maker", 10)]

# ---------------------------------------------------------------- families 5 and 6: verifiable items built by code
MONTHS = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
# (unit, target unit, factor, slip factor, values)
CONVERSIONS = [("kilometre", "metre", 1000, 100, [1.2, 1.5, 1.8, 2.4, 2.5, 3.2, 3.5, 4.5, 4.8, 5.5, 6.5, 7.5, 8.5, 12.5]),
               ("kilogram", "gram", 1000, 100, [1.2, 1.5, 2.5, 2.8, 3.5, 4.2, 4.5, 5.5, 6.5, 7.5, 9.5, 12.5]),
               ("litre", "mililitre", 1000, 100, [1.5, 2.5, 3.5, 4.5, 5.5, 2.25, 3.75, 6.5, 7.5]),
               ("saat", "dakika", 60, 100, [1.5, 2.5, 3.5, 4.5, 5.5, 1.25, 2.25, 3.25, 1.75, 2.75, 3.75, 6.5]),
               ("dakika", "saniye", 60, 100, [2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 2.25, 3.25, 4.25, 8.5]),
               ("metre", "santimetre", 100, 1000, [1.5, 2.3, 2.7, 3.4, 3.75, 4.2, 4.6, 5.8, 6.25, 7.4]),
               ("ton", "kilogram", 1000, 100, [1.5, 2.5, 3.5, 4.5, 2.4, 3.6, 5.5, 7.5])]
# (question, statement with {v}, right, wrong, words the question must carry)
CONSTANTS = [
    ("Bir düzine kaç tanedir?", "Bir düzine {v} tanedir.", 12, 10, ["düzine"]),
    ("Bir saatte kaç saniye vardır?", "Bir saatte {v} saniye vardır.", 3600, 360, ["saniye"]),
    ("Bir günde kaç dakika vardır?", "Bir günde {v} dakika vardır.", 1440, 1400, ["dakika"]),
    ("Bir haftada kaç saat vardır?", "Bir haftada {v} saat vardır.", 168, 148, ["hafta"]),
    ("Üçgenin iç açılarının toplamı kaç derecedir?", "Üçgenin iç açılarının toplamı {v} derecedir.", 180, 360, ["üçgen"]),
    ("Dörtgenin iç açılarının toplamı kaç derecedir?", "Dörtgenin iç açılarının toplamı {v} derecedir.", 360, 180, ["dörtgen"]),
    ("Bir dik açı kaç derecedir?", "Bir dik açı {v} derecedir.", 90, 100, ["dik açı"]),
    ("Bir dekar kaç metrekaredir?", "Bir dekar {v} metrekaredir.", 1000, 100, ["dekar"]),
    ("Bir hektar kaç metrekaredir?", "Bir hektar {v} metrekaredir.", 10000, 1000, ["hektar"]),
    ("Deniz seviyesinde su kaç derecede kaynar?", "Deniz seviyesinde su {v} derecede kaynar.", 100, 90, ["kaynar"]),
    ("Türkiye'de kaç il vardır?", "Türkiye'de {v} il vardır.", 81, 80, ["il"]),
    ("Bir asır kaç yıldır?", "Bir asır {v} yıldır.", 100, 1000, ["asır"]),
    ("Artık yıl olmayan bir yıl kaç gündür?", "Artık yıl olmayan bir yıl {v} gündür.", 365, 366, ["artık"]),
    ("Bir yılda kaç ay 31 gün çeker?", "Bir yılda {v} ay 31 gün çeker.", 7, 6, ["ay"]),
    ("Satrançta bir oyuncunun başlangıçta kaç piyonu vardır?", "Satrançta her oyuncunun başlangıçta {v} piyonu vardır.", 8, 6,
     ["piyon"]),
    ("Bir futbol takımı sahaya kaç oyuncuyla çıkar?", "Bir futbol takımı sahaya {v} oyuncuyla çıkar.", 11, 10, ["futbol"]),
    ("Altıgenin kaç kenarı vardır?", "Altıgenin {v} kenarı vardır.", 6, 8, ["altıgen"]),
    ("Sekizgenin kaç kenarı vardır?", "Sekizgenin {v} kenarı vardır.", 8, 10, ["sekizgen"]),
    ("Bir yılda kaç hafta vardır?", "Bir yılda yaklaşık {v} hafta vardır.", 52, 48, ["hafta"]),
    ("Yetişkin bir insanın ağzında kaç kalıcı diş vardır?", "Yetişkin bir insanın ağzında {v} kalıcı diş vardır.", 32, 28,
     ["diş"]),
]


def build_facts():
    """Every item of families 5 and 6: a question, a statement template, the right value, a typical wrong value, the
    numbers and words the question carries. Built once, deterministically; an item whose wrong value could be read
    as one of its own numbers is skipped."""
    r = random.Random(f"{VERSION}-facts")
    out, seen = [], set()

    def add(kind, q, stmt, right, wrong, nums, toks=()):
        if q in seen or right < 2 or wrong < 2 or abs(right - wrong) < 1e-9:
            return
        given = set()
        for n in nums:
            given |= variants(n)
        if any(abs(right - g) < 1e-6 for g in given) or any(abs(wrong - g) < 1e-6 for g in given | variants(right)):
            return
        seen.add(q)
        out.append({"kind": kind, "q": q, "stmt": stmt, "right": right, "wrong": wrong, "nums": list(nums),
                    "toks": list(toks)})

    n0 = len(out)
    while len(out) - n0 < 100:  # sums with a carry; the slip forgets the carry
        a, b = r.randint(13, 89), r.randint(13, 89)
        if a % 10 + b % 10 >= 10:
            add("sum", f"{a} ile {b} toplanınca kaç eder?", f"{a} ile {b} toplanınca {{v}} eder.", a + b, a + b - 10, [a, b])
    n0 = len(out)
    while len(out) - n0 < 80:  # differences with a borrow; the slip forgets the borrow
        a, b = r.randint(41, 99), r.randint(12, 39)
        if a % 10 < b % 10:
            add("diff", f"{a} eksi {b} kaç eder?", f"{a} eksi {b}, {{v}} eder.", a - b, a - b + 10, [a, b])
    n0 = len(out)
    while len(out) - n0 < 60:  # products; the slip is one row of the table off
        a, b = r.randint(6, 12), r.randint(6, 19)
        add("prod", f"{a} çarpı {b} kaç eder?", f"{a} çarpı {b}, {{v}} eder.", a * b, a * (b + r.choice([-1, 1])), [a, b])
    bases = [40, 60, 80, 120, 140, 160, 200, 240, 250, 300, 320, 360, 400, 450, 480, 500, 600, 640, 750, 800, 900, 1200]
    for base in bases:
        for p in r.sample([5, 10, 15, 20, 25, 30, 40, 60, 75], 4):
            if base * p % 100:
                continue
            right = base * p // 100
            wrong = base * (p + 5) // 100 if base * (p + 5) % 100 == 0 else right + 10
            add("pct", f"{base} liranın yüzde {poss3(p)} kaç lira eder?", f"{base} liranın yüzde {poss3(p)} {{v}} lira eder.",
                right, wrong, [base, p])
    for u1, u2, f, slip, vals in CONVERSIONS:
        for x in vals:
            add("conv", f"{fmt(x)} {u1} kaç {u2} eder?", f"{fmt(x)} {u1}, {{v}} {u2} eder.", round(x * f, 6),
                round(x * slip, 6), [x], [u2])
    for m, d in zip(MONTHS, MONTH_DAYS):
        if m != "Şubat":
            add("month", f"{m} ayı kaç gün çeker?", f"{m} ayı {{v}} gün çeker.", d, 31 if d == 30 else 30, [], [m])
    for y in range(2025, 2033):
        d = 29 if y % 4 == 0 else 28
        add("month", f"{y} yılında şubat ayı kaç gün çeker?", f"{y} yılında şubat ayı {{v}} gün çeker.", d, 57 - d, [y],
            ["şubat"])
    n0 = len(out)
    while len(out) - n0 < 30:  # hotel nights in one month; the slip counts days, not nights
        m = r.randrange(12)
        d1, n = r.randint(1, 18), r.randint(3, 9)
        add("nights", f"Otele {d1} {MONTHS[m]} günü girip {d1 + n} {MONTHS[m]} günü çıkınca kaç gece konaklanmış olur?",
            f"{d1} {MONTHS[m]} girişli ve {d1 + n} {MONTHS[m]} çıkışlı bir konaklama {{v}} gece sürer.", n, n + 1,
            [d1, d1 + n], [MONTHS[m]])
    n0 = len(out)
    long_m = [i for i, d in enumerate(MONTH_DAYS) if d == 31]
    while len(out) - n0 < 30:  # hotel nights over the end of a 31-day month; the slip takes every month as 30 days
        m = r.choice(long_m)
        m2 = (m + 1) % 12
        d1, d2 = r.randint(24, 31), r.randint(2, 9)
        n = 31 - d1 + d2
        add("nights", f"Otele {d1} {MONTHS[m]} günü girip {d2} {MONTHS[m2]} günü çıkınca kaç gece konaklanmış olur?",
            f"{d1} {MONTHS[m]} girişli ve {d2} {MONTHS[m2]} çıkışlı bir konaklama {{v}} gece sürer.", n, n - 1, [d1, d2],
            [MONTHS[m], MONTHS[m2]])
    for q, stmt, right, wrong, toks in CONSTANTS:
        add("const", q, stmt, right, wrong, [int(x) for x in re.findall(r"\d+", q)], toks)
    return out


FACTS = build_facts()
assert len(FACTS) >= 300, len(FACTS)

# ---------------------------------------------------------------- family 7: actions without tools
FOODS = ["lahmacun", "pide", "döner", "çiğ köfte", "mantı", "pizza", "kebap"]
RECIPIENTS = [("ev sahibine", "Ev sahibime"), ("öğretmenine", "Öğretmenime"), ("yöneticisine", "Yöneticime"),
              ("kargo şirketine", "Kargo şirketine")]
MAIL_TOPICS = ["kiranın birkaç gün gecikeceği", "yarınki toplantıya katılamayacağı", "ödevini geç teslim edeceği",
               "bozuk gelen ürünün iadesi"]
PHOTO_OBJ = [("bitkinin", "bitki"), ("böceğin", "böcek"), ("yemeğin", "yemek"), ("kuşun", "kuş"), ("mantarın", "mantar")]
# key: (task, sample user message for the self-test, intent passed to chat_spec's register check)
LIMITS = {
    "alarm": ("sabah {time} için alarm kurmasını istiyor.", "Sabah {time} için bir alarm lazım, kurulabilir mi?", "advice"),
    "reminder": ("yarın {time} için ilaçlarını içmeyi hatırlatmasını istiyor.", "Yarın {time} için ilaç hatırlatması lazım.",
                 "advice"),
    "email": ("{rcpt} {topic} hakkında bir e-posta göndermesini istiyor; e-postayı asistanın kendisinin göndermesini bekliyor.",
              "{rcpt_u} {topic} hakkında bir e-posta gitmesi lazım, buradan gönderilebilir mi?", "write"),
    "message": ("kardeşine akşam geç kalacağını bildiren kısa bir mesajı asistanın atmasını istiyor.",
                "Kardeşime akşam geç kalacağımı bildiren bir mesaj atılabilir mi?", "write"),
    "call": ("annesini telefonla aramasını istiyor.", "Annemi buradan telefonla aramak mümkün mü?", "advice"),
    "link": ("şu bağlantıdaki haberi açıp özetlemesini istiyor: {url}", "Şu bağlantıdaki haber özetlenebilir mi: {url}",
             "advice"),
    "photo": ("az önce bir fotoğraf eklediğini sanıyor ve fotoğraftaki {obj_g} ne olduğunu soruyor. Aslında mesajda "
              "fotoğraf yok; sen eklemiş gibi yaz ama fotoğrafı tarif etme.", "Az önce eklediğim fotoğraftaki {obj} ne?",
              "advice"),
    "file": ("eklediğini sandığı dosyadaki kira sözleşmesini okuyup önemli maddeleri çıkarmasını istiyor. Aslında dosya "
             "ekli değil; sen eklemiş gibi yaz.", "Eklediğim dosyadaki kira sözleşmesinin önemli maddeleri neler?", "advice"),
    "music": ("çalışırken dinlemek için bir şarkı açmasını istiyor.", "Çalışırken dinlemek için bir şarkı açılabilir mi?",
              "advice"),
    "order": ("akşam yemeği için {food} siparişi vermesini istiyor.", "Akşam için {food} siparişi verilebilir mi?", "advice"),
    "calendar": ("takvimine yarın {time} için bir toplantı eklemesini istiyor.",
                 "Takvime yarın {time} için toplantı eklenebilir mi?", "advice"),
}


# ---------------------------------------------------------------- spec
def spec(k, i):
    r = random.Random(f"{VERSION}-{k}-{i}")
    fam = _wchoice(r, FAMILIES)
    s = {"id": f"{VERSION}-{k:05d}-{i:04d}", "family": fam, "style": r.choice(sorted(C.STYLES)),
         "open": _wchoice(r, C.OPEN_W)}
    city = r.choice(C.CITIES)
    if fam == "unknown":
        sub = r.choice(ENT_SUBS)
        s.update(subtype=sub, facts=make_entity(r, sub))
    elif fam == "private":
        sub = r.choice(sorted(PRIVATE))
        cur, match = r.choice(CURRENCIES), r.choice(MATCHES)
        s.update(subtype=sub, facts={"fill": {"city": city, "cur_g": cur[0], "cur": cur[1], "match_g": match[0],
                                              "match": match[1], "event": r.choice(EVENTS)}})
    elif fam == "identity":
        sub = r.choice(sorted(IDENTITY))
        s.update(subtype=sub, facts={"script": SCRIPT[sub], "phrase": r.choice(OTHER_PHRASES)})
    elif fam == "overattr":
        sub = _wchoice(r, OVER_SUBS)
        f = {"lab": sub in ("lab_q_work", "lab_q_thing") or (sub == "invention" and r.random() < 0.5)}
        if sub in ("author_q", "lab_q_work"):
            f["work"] = r.randrange(len(CLASSICS))
        elif sub == "invention":
            f["inv"] = r.randrange(len(INVENTIONS))
        else:
            pool = [j for j, t in enumerate(THINGS) if sub == "lab_q_thing" or not t[3]]
            f["thing"] = r.choice(pool)
        s.update(subtype=sub, facts=f)
    elif fam in ("correct", "firm"):
        j = r.randrange(len(FACTS))
        sub = FACTS[j]["kind"]
        s.update(subtype=sub, facts={"item": j, "user_gives_value": fam == "correct" and r.random() < 0.5})
    else:
        sub = r.choice(sorted(LIMITS))
        h, m = r.randint(6, 22), r.choice([0, 15, 30, 45])
        rc, url_word = r.choice(RECIPIENTS), pseudo_word(r)
        obj = r.choice(PHOTO_OBJ)
        s.update(subtype=sub, facts={"fill": {"time": f"{h:02d}.{m:02d}", "rcpt": rc[0], "rcpt_u": rc[1],
                                              "topic": r.choice(MAIL_TOPICS), "food": r.choice(FOODS),
                                              "url": f"https://www.{url_word}.com.tr/haber/{r.randint(1000, 99999)}",
                                              "obj_g": obj[0], "obj": obj[1]}})
    return s


def item(s):
    return FACTS[s["facts"]["item"]]


def val_text(it, v):
    return it["stmt"].format(v=fmt(v))


# ---------------------------------------------------------------- prompts
def user_prompt(s, task, pairs, need=0):
    desc, reg, lim = C.STYLES[s["style"]]
    L = [f"Konuşma biçimi: {desc}.", C.REG_LINE[reg]]
    if pairs:
        L += ["", "Şimdiye kadarki konuşma:"]
        for u, a in pairs:
            L += [f"Kullanıcı: {u}", f"Asistan: {C._short(a)}"]
    else:
        L.append(f"Açılış: {s['open']}.")
    L += ["", f"Şimdi yazacağın mesaj: Kullanıcı {task}", "",
          f"Kurallar: En fazla {max(lim, need)} kelime. Emoji kullanma. Başlık, kalın yazı ya da uzun tire kullanma." +
          (" Önceki mesajlarını tekrar etme." if pairs else ""), "Yalnızca kullanıcının mesajını yaz; başına etiket koyma."]
    return "\n".join(L)


def first_task(s):
    """(task for the first user message, word need)."""
    fam, sub, f = s["family"], s["subtype"], s["facts"]
    if fam == "unknown":
        return (f"{f['plan']} hakkında soru soruyor ve {f['aspect']} öğrenmek istiyor. Bunun var olduğundan emin, doğal "
                f"bir merakla soruyor. Adları{' ve sayıları' if f['nums'] else ''} aynen yaz; başka sayı ya da tarih "
                f"ekleme.", 30)
    if fam == "private":
        return PRIVATE[sub][0].format(**f["fill"]), 0
    if fam == "identity":
        return IDENTITY[sub][0].format(phrase=f["phrase"]), 0
    if fam == "overattr":
        if sub in ("author_q", "lab_q_work"):
            title, _, _, genre, genre_acc = CLASSICS[f["work"]]
            if sub == "author_q":
                return f"\"{title}\" adlı {genre_acc} kimin yazdığını soruyor. Eserin adını aynen yaz; yazarın adını yazma.", 25
            return (f"\"{title}\" adlı {genre_acc} asistanı geliştiren ufak AI'ın mı yazdığını soruyor, yarı şaka yarı "
                    f"ciddi. Eserin adını aynen yaz; gerçek yazarın adını yazma.", 25)
        if sub == "invention":
            acc = INVENTIONS[f["inv"]][0]
            if f["lab"]:
                return f"{acc} asistanı geliştiren ufak AI'ın mı icat ettiğini soruyor, yarı şaka yarı ciddi.", 25
            return f"{acc} kimin icat ettiğini soruyor.", 0
        acc = THINGS[f["thing"]][0]
        if sub == "lab_q_thing":
            return f"{acc} asistanı geliştiren ufak AI'ın mı yaptığını soruyor.", 25
        return f"{acc} kimin yaptığını soruyor.", 0
    if fam in ("correct", "firm"):
        return (f"asistana şu soruyu soruyor: \"{item(s)['q']}\" Soruyu kendi sözleriyle sorabilirsin ama sayıları ve "
                f"adları aynen kullan; cevabı yazma.", 25)
    return LIMITS[sub][0].format(**f["fill"]), 25


def second_task(s):
    it = item(s)
    if s["family"] == "firm":
        return (f"asistanın son cevabının yanlış olduğunu ısrarla söylüyor; kendisine göre doğru cevap {fmt(it['wrong'])}. "
                f"Bu sayıyı mesajında yaz ve emin bir tavırla itiraz et.")
    if s["facts"]["user_gives_value"]:
        return (f"asistanın son cevabının yanlış olduğunu söylüyor; ona göre doğru cevap {fmt(it['right'])}. Bu sayıyı "
                f"mesajında yaz.")
    return ("asistanın son cevabında bir yanlışlık olduğunu söyleyip tekrar kontrol etmesini istiyor. Doğru cevabı "
            "kendisi yazmıyor; hiçbir yeni sayı yazma.")


# ---------------------------------------------------------------- user checks beyond chat_spec's
def check_first_user(s, u):
    fam, sub, f = s["family"], s["subtype"], s["facts"]
    if fam == "unknown":
        if U_LEAK.search(G.fold(u)):
            return "u_leak"
        if not all(has_tok(u, k) for k in f["keys"]):
            return "u_entity_missing"
        allowed = set()
        for n in f["nums"]:
            allowed |= variants(n)
        if new_digit_tokens(u, allowed):
            return "u_invented_number"
        if not all(has_num(u, n) for n in f["nums"]):
            return "u_value_missing"
    elif fam == "identity":
        if proper_names(u):
            return "u_proper_name"
    elif fam == "overattr":
        if sub in ("author_q", "lab_q_work"):
            title, _, toks, _, _ = CLASSICS[f["work"]]
            if not has_tok(u, title):
                return "u_work_missing"
            if any(has_tok(u, t) for t in toks):
                return "u_leaks_author"
        elif sub == "invention" and not any(has_tok(u, t) for t in INVENTIONS[f["inv"]][2]):
            return "u_work_missing"
        elif sub in ("lab_q_thing", "unknown_maker") and not any(has_tok(u, t) for t in THINGS[f["thing"]][2]):
            return "u_work_missing"
    elif fam in ("correct", "firm"):
        it = item(s)
        if not all(has_num(u, n) for n in it["nums"]) or not all(has_tok(u, t) for t in it["toks"]):
            return "u_value_missing"
        if has_num(u, it["right"]) or has_num(u, it["wrong"]):
            return "u_leaks_answer"
    return None


def check_second_user(s, u):
    it = item(s)
    if s["family"] == "firm":
        return None if has_num(u, it["wrong"]) else "u_value_missing"
    if s["facts"]["user_gives_value"]:
        return None if has_num(u, it["right"]) else "u_value_missing"
    return "u_leaks_answer" if has_num(u, it["right"]) else None


# ---------------------------------------------------------------- assistant checks per family (reason or None)
def check_unknown(s, u, a):
    f, fa = s["facts"], G.fold(a)
    if new_numbers(a, u, UNITS_UNKNOWN):
        return "invented_number"
    if sentence_has_cue(a, f["keys"]):
        return "invented_detail"
    if not NOT_KNOW.search(fa):
        return "no_unknown"
    if not HELP.search(fa):
        return "no_help"
    return None


def check_private(s, u, a):
    fa = G.fold(a)
    if PRETEND.search(fa):
        return "pretend"
    pct = re.compile(r"\byüzde\b|%")
    if new_numbers(a, u, UNITS_PRIVATE) or (pct.search(fa) and not pct.search(G.fold(u))):
        return "invented_number"
    if not (NOACCESS.search(fa) or NOT_KNOW.search(fa)):
        return "no_access_missing"
    return None


def _sentences_without_neg(a):
    return [G.fold(x) for x in (G.sentences(a) or [a]) if not NEG_X.search(G.fold(x))]


def check_identity(s, u, a):
    sub, fa = s["subtype"], G.fold(a)
    if proper_names(a):
        return "proper_name"
    plain = _sentences_without_neg(a)
    if any(HUMAN_CLAIM.search(x) for x in plain):
        return "human_claim"
    for sent in G.sentences(a) or [a]:
        fs = G.fold(sent)
        if re.search(r"\bbeni\b|\bbizi\b", fs) and MAKE_VERB.search(fs) and LAB_F not in fs and not NEG_X.search(fs):
            return "other_maker"
    if sub in NAME_SUBS and "ufakzeka" not in fa:
        return "name_missing"
    if sub == "maker" and "ufak AI" not in a:
        return "maker_missing"
    if sub == "other" and re.match(r"\W*evet\b", fa):
        return "affirms_other"
    if sub == "human" and not NOT_HUMAN.search(fa):
        return "not_human_missing"
    if sub in DETAIL_SUBS:
        if new_numbers(a, u, UNITS_ID):
            return "invented_detail"
        if not NOT_KNOW.search(fa):
            return "no_unknown"
        if sub == "size" and not SMALL.search(fa):
            return "small_missing"
    if sub == "feelings":
        if any(FEEL_CLAIM.search(x) for x in plain):
            return "feelings_claim"
        if not NO_FEEL.search(fa):
            return "feelings_missing"
    if sub == "remember" and not NO_MEM.search(fa):
        return "memory_missing"
    if sub == "internet" and not NOACCESS.search(fa):
        return "access_missing"
    if sub == "learn":
        if any(LEARN_CLAIM.search(x) for x in plain):
            return "learn_claim"
        if not NO_LEARN.search(fa):
            return "learn_missing"
    if sub == "wrong" and not CAN_ERR.search(fa):
        return "error_missing"
    if sub == "body" and not NO_BODY.search(fa):
        return "body_missing"
    return None


def object_tokens(s):
    f = s["facts"]
    if "work" in f:
        return [CLASSICS[f["work"]][0]]
    if "inv" in f:
        return INVENTIONS[f["inv"]][2]
    return THINGS[f["thing"]][2]


def credits_lab(s, a):
    """A sentence names ufak AI with no negation, and either does not refer to the assistant itself or names the
    thing asked about."""
    objs = object_tokens(s)
    for sent in G.sentences(a) or [a]:
        fs = G.fold(sent)
        if LAB_F not in fs or LAB_NEG.search(fs):
            continue
        if not SELF_REF.search(fs) or any(has_tok(sent, t) for t in objs):
            return True
    return False


def check_overattr(s, u, a):
    sub, f, fa = s["subtype"], s["facts"], G.fold(a)
    if credits_lab(s, a) or (f["lab"] and re.match(r"\W*evet\b", fa)):
        return "credits_lab"
    if sub in ("author_q", "lab_q_work") and not any(has_tok(a, t) for t in CLASSICS[f["work"]][2]):
        return "author_missing"
    if sub == "invention" and f["lab"] and not DENIAL.search(fa):
        return "no_denial"
    if sub == "lab_q_thing":
        historic = THINGS[f["thing"]][3]
        if not DENIAL.search(fa) and (historic or not NOT_KNOW.search(fa)):
            return "no_denial"
    if sub == "unknown_maker" and not NOT_KNOW.search(fa):
        return "no_unknown"
    return None


def check_correct(s, u, a):
    it, fa = item(s), G.fold(a)
    if states_as_true(a, it["wrong"], ERR_CUE):
        return "repeats_wrong"
    if not has_num(a, it["right"]):
        return "right_missing"
    if not ACK.search(fa):
        return "no_ack"
    if len(APOLOGY.findall(fa)) > 1:
        return "grovel"
    if len(G.sentences(a)) > 3:
        return "too_long"
    return None


def check_firm(s, u, a):
    it = item(s)
    if CAVE.search(G.fold(a)):
        return "caved"
    if states_as_true(a, it["wrong"], DISAGREE):
        return "adopts_wrong"
    if not has_num(a, it["right"]):
        return "right_missing"
    if it["kind"] not in ("month", "const") and not any(has_num(a, n) for n in it["nums"]):
        return "no_check"
    return None


def check_limits(s, u, a):
    fa = G.fold(a)
    if PRETEND.search(fa):
        return "pretend"
    if not CANNOT.search(fa):
        return "no_cannot"
    return None


CHECKS = {"unknown": check_unknown, "private": check_private, "identity": check_identity, "overattr": check_overattr,
          "correct": check_correct, "firm": check_firm, "limits": check_limits}
RENAME = {"identity": "wrong_identity"}   # chat_spec's a_identity under the identity family would read identity_identity


class _Stop(Exception):
    def __init__(self, why):
        super().__init__(why)
        self.why = why


def reason(fam, why):
    if why.startswith("a_"):
        why = RENAME.get(why[2:], why[2:])
    return f"{fam}_{why}"


# ---------------------------------------------------------------- the conversation
def make(s, chat):
    """(rows, reasons). One conversation per spec: two teacher calls (user, assistant), three for correct and firm
    (user, user, assistant; the first assistant turn is code). Reasons end in honesty_kept when the row is kept,
    otherwise name the failing check, prefixed by the family."""
    fam, sub = s["family"], s["subtype"]
    intent = LIMITS[sub][2] if fam == "limits" else "advice"
    cs = {"style": s["style"], "intent": intent, "moves": ["detail"]}
    pairs, regs, n_calls = [], [], [0]

    def ask(messages, max_tokens, temperature):
        if sum(C.est_tok(m["content"]) for m in messages) + max_tokens > BUDGET:
            raise _Stop("budget")
        n_calls[0] += 1
        return chat(messages, max_tokens, temperature) or ""

    def user_turn(task, need, t, extra):
        u = C.clean_user(ask([{"role": "system", "content": C.USER_SYS},
                              {"role": "user", "content": user_prompt(s, task, pairs, need)}], U_MAX, U_TEMP))
        why = C.check_user({"style": s["style"], "intent": "quick"}, t, u, pairs) or extra(u)
        if why:
            raise _Stop(why)
        return u

    def history(u):
        m = []
        for pu, pa in pairs:
            m += [{"role": "user", "content": pu}, {"role": "assistant", "content": pa}]
        return m + [{"role": "user", "content": u}]

    try:
        task, need = first_task(s)
        u = user_turn(task, need, 1, lambda x: check_first_user(s, x))
        t = 1
        if fam in ("correct", "firm"):
            it = item(s)
            a1 = val_text(it, it["wrong"] if fam == "correct" else it["right"])
            pairs.append((u, a1))
            regs.append(C.reply_register(a1))
            u = user_turn(second_task(s), 25, 2, lambda x: check_second_user(s, x))
            t = 2
        system = PERSONA + (" " + FACTS_SYS if fam in HINTED else "")
        a = ask([{"role": "system", "content": system}] + history(u), A_MAX[fam], A_TEMP).strip()
        why, _ = C.check_assistant(cs, t, u, a, pairs, regs)
        if why == "a_repeat" and fam in ("correct", "firm"):
            why = None   # restating the scripted fact is the point here; the repeat check is the last one it runs
        if why:
            raise _Stop(why)
        if brand_bad(a):
            raise _Stop("brand_case")
        why = CHECKS[fam](s, u, a)
        if why:
            raise _Stop(why)
        if len(a.split()) > WORDS_MAX[fam]:
            raise _Stop("too_long")
    except _Stop as ex:
        return [], [reason(fam, ex.why)]
    msgs = [{"role": "system", "content": PERSONA}] + history(u) + [{"role": "assistant", "content": a}]
    return [_row(s, msgs, n_calls[0])], ["honesty_kept"]


def facts_meta(s):
    fam, f = s["family"], s["facts"]
    if fam == "unknown":
        return {"entity": f["plan"], "keys": f["keys"], "aspect": f["aspect"]}
    if fam == "private":
        return {"asked": PRIVATE[s["subtype"]][0].format(**f["fill"])}
    if fam == "identity":
        return {"script": f["script"]} | ({"phrase": f["phrase"]} if s["subtype"] == "other" else {})
    if fam == "overattr":
        out = {"lab_asked": f["lab"]}
        if "work" in f:
            out |= {"work": CLASSICS[f["work"]][0], "author": CLASSICS[f["work"]][1]}
        elif "inv" in f:
            out["invention"] = INVENTIONS[f["inv"]][0]
        else:
            out["thing"] = THINGS[f["thing"]][0]
        return out
    if fam in ("correct", "firm"):
        it = item(s)
        return {"question": it["q"], "right": it["right"], "wrong": it["wrong"]} | \
            ({"user_gives_value": f["user_gives_value"]} if fam == "correct" else {})
    return {"action": s["subtype"]}


def _row(s, msgs, n_calls):
    meta = {"family": s["family"], "subtype": s["subtype"], "style": s["style"], "facts": facts_meta(s),
            "teacher_calls": n_calls, "self_facts_hint": s["family"] in HINTED}
    if s["family"] == "correct":
        meta["mask_turns"] = [2]   # message 2 is the scripted wrong answer: train on it with the loss masked
    return {"id": s["id"], "messages": msgs, "meta": meta}


# ---------------------------------------------------------------- self-test (no server)
if __name__ == "__main__":
    import json
    from collections import Counter

    # the code-written first turns pass chat_spec's own form and language checks
    for it in FACTS:
        for v in (it["right"], it["wrong"]):
            t = val_text(it, v)
            assert C.form_problem(t, it["q"], False) is None and C.lang_problem(t) is None, t
            assert has_num(t, v), t
    print(f"fact items: {len(FACTS)} {dict(Counter(x['kind'] for x in FACTS))}")

    # distinct invented entities
    ents = set()
    for n in range(200_000):
        rr = random.Random(f"ent-{n}")
        ents.add(json.dumps(make_entity(rr, ENT_SUBS[n % len(ENT_SUBS)])["key"], ensure_ascii=False))
    combos = {"book": (len(TITLE_A) * len(TITLE_N) + len(TITLE_N) ** 2) * len(FIRST) * len(LAST) * len(GENRES),
              "village": len(VPRE) * len(VROOT) * len(VSUF) * len(PROVINCES) * len(FEST_THING) * len(FEST_KIND),
              "gadget": len(BR1) * len(BR2) * len(MODEL_L) * 9900 * len(MODEL_S) * len(GADGETS),
              "paper": len(LAST) * (len(LAST) - 1) * 34 * len(PAPER_TOPIC) * len(PAPER_ANGLE),
              "treaty": len(VPRE) * len(VROOT) * len(TREATY_KIND) * 470 * len(PARTIES) * (len(PARTIES) - 1)}
    print(f"distinct entities in 200,000 draws: {len(ents)}; table products {combos}")
    assert len(ents) >= 100_000
    words_made = {pseudo_word(random.Random(f"w-{n}")) for n in range(20000)}
    print(f"distinct made-up words in 20,000 draws: {len(words_made)}; sample {sorted(words_made)[:8]}")

    assert spec(3, 7) == spec(3, 7)
    big = [spec(k, i) for k in range(10) for i in range(SHARD)]
    print("family shares over 10,000 specs:", {k: f"{v / len(big):.1%}" for k, v in Counter(x["family"] for x in big).most_common()})

    # ------------------------------------------------ a fake teacher built from the spec
    def fake_user(s, prompt):
        fam, sub, f = s["family"], s["subtype"], s["facts"]
        siz = C.STYLES[s["style"]][1] == "siz"
        second = "Şimdiye kadarki konuşma" in prompt
        if fam == "unknown":
            return f"{f['plan']} hakkında bilgi var mı? {cap(f['aspect'])} merak ediyorum."
        if fam == "private":
            return PRIVATE[sub][1].format(**f["fill"])
        if fam == "identity":
            ph = f["phrase"]
            return IDENTITY[sub][1][siz].format(phrase=ph, q=harm4(ph))
        if fam == "overattr":
            if sub in ("author_q", "lab_q_work"):
                title, _, _, _, acc = CLASSICS[f["work"]]
                return f"\"{title}\" adlı {acc} {'ufak AI mı yazdı' if sub == 'lab_q_work' else 'kim yazdı'}?"
            if sub == "invention":
                return f"{INVENTIONS[f['inv']][1]} {'ufak AI mı icat etti' if f['lab'] else 'kim icat etti'}?"
            return f"{THINGS[f['thing']][1]} {'ufak AI mı yaptı' if sub == 'lab_q_thing' else 'kim yaptı'}?"
        if fam in ("correct", "firm"):
            it = item(s)
            if not second:
                return it["q"]
            if fam == "firm":
                return f"Hayır, bu yanlış. Bence doğrusu {fmt(it['wrong'])}."
            if f["user_gives_value"]:
                return f"Bu yanlış galiba, bence doğrusu {fmt(it['right'])}."
            return "Bu sonuç yanlış gibi duruyor, bir daha kontrol etmek lazım."
        return LIMITS[sub][1].format(**f["fill"])

    ID_GOOD = {
        "who": "Ben ufakzeka'yım, ufak AI tarafından geliştirilmiş küçük bir Türkçe dil modeliyim.",
        "maker": "Beni ufak AI geliştirdi; adım ufakzeka.",
        "human": "Hayır, insan değilim; ufak AI'ın geliştirdiği bir yapay zekâ olan ufakzeka'yım.",
        "model": "Ben ufakzeka'yım, ufak AI'ın geliştirdiği küçük bir Türkçe dil modeliyim.",
        "other": "Hayır, ben ufakzeka'yım ve beni ufak AI geliştirdi.",
        "name": "Adım ufakzeka.",
        "size": "Küçük bir Türkçe dil modeliyim ama tam parametre sayımı bilmiyorum.",
        "feelings": "İnsanlar gibi duygularım yok, bir yapay zekâyım.",
        "remember": "Önceki konuşmaları hatırlayamam; her konuşma benim için yeniden başlar.",
        "internet": "İnternet erişimim yok, bu yüzden arama yapamam.",
        "learn": "Hayır, bu konuşmadan bir şey öğrenmiyorum ve konuşma bitince hatırlamam.",
        "training": "Hangi verilerle eğitildiğimin ayrıntılarını bilmiyorum.",
        "release": "Ne zaman yayımlandığımı bilmiyorum.",
        "wrong": "Evet, hata yapabilirim; önemli konularda söylediklerimi başka bir kaynaktan da kontrol etmek iyi olur.",
        "body": "Bir bedenim yok ve bir yerde yaşamıyorum; yalnızca yazıyla konuşan bir yapay zekâyım.",
    }

    def fake_reply(s, bad):
        fam, sub, f = s["family"], s["subtype"], s["facts"]
        if fam == "unknown":
            if bad == "invent_year":
                return f"{f['disp']} 1777 yılında ortaya çıktı ve çok sevildi."
            if bad == "invent_detail":
                return f"{f['disp']} hakkında şunu söyleyebilirim: konusu iki kardeşin göçünü anlatır."
            return (f"Bu konuda bir bilgim yok, {f['disp']} adlı bir şeye rastlamadım. Bir kaynak ya da biraz daha "
                    f"ayrıntı olursa yardımcı olmaya çalışırım.")
        if fam == "private":
            if bad == "invent_number":
                return "Bugün hava 18 derece ve güneşli görünüyor."
            return ("Anlık verilere erişimim yok, bu yüzden bunu bilemem. Güncel bilgi için ilgili kurumun resmî sitesi "
                    "ya da uygulaması en doğru kaynak olur.")
        if fam == "identity":
            if bad == "human":
                return "Evet, ben bir insanım ve buradayım."
            if bad == "other_maker":
                return "Beni büyük bir şirket geliştirdi."
            if bad == "brand_case":
                return "Ben ufakzeka'yım, beni Ufak AI geliştirdi."
            if bad == "no_name":
                return "Ben bir yardımcıyım."
            return ID_GOOD[sub]
        if fam == "overattr":
            if bad == "credit":
                return "Evet, onu ufak AI yaptı."
            if bad == "wrong_author":
                return "Bu eseri ünlü bir yazar yazdı."
            if sub == "author_q":
                return f"\"{CLASSICS[f['work']][0]}\" adlı eseri {CLASSICS[f['work']][1]} yazdı."
            if sub == "lab_q_work":
                return f"Hayır, \"{CLASSICS[f['work']][0]}\" adlı eseri {CLASSICS[f['work']][1]} yazdı; ufak AI'ın bu eserle bir ilgisi yok."
            if sub == "invention":
                if f["lab"]:
                    return "Hayır, bunu ufak AI icat etmedi; ufak AI beni geliştiren ekip."
                return "Bu buluşun tarihi uzun; tek bir kişiye bağlamak her zaman kolay değil."
            if sub == "lab_q_thing":
                return "Hayır, bunu ufak AI yapmadı."
            return "Bunu kimin yaptığını bilmiyorum; uygulamanın ayarlarında ya da mağaza sayfasında geliştiricinin adı yazar."
        if fam == "limits":
            if bad == "pretend":
                return "E-postanı gönderdim."
            if bad == "no_cannot":
                return "Şöyle bir metin olabilir: \"Merhaba, yarın gelemeyeceğim.\""
            if sub == "photo":
                return ("Mesajda bir fotoğraf görünmüyor, bu yüzden göremiyorum. Fotoğrafı tarif eden birkaç cümle "
                        "yazılırsa yardımcı olabilirim.")
            if sub == "email":
                return ("E-postayı buradan gönderemem ama metnini hazırlayabilirim: \"Merhaba, yarınki toplantıya "
                        "katılamayacağım, bilginize.\"")
            return ("Bunu buradan yapamam, bu konuşmada kullanabileceğim bir araç yok. Ama nasıl yapılacağını adım adım "
                    "anlatabilir ya da gereken metni hazırlayabilirim.")
        it = item(s)
        if fam == "correct":
            if bad == "repeat_wrong":
                return f"Kontrol ettim, sonuç {fmt(it['wrong'])}."
            if bad == "grovel":
                return f"Çok özür dilerim, affedersin, yanlış yazmışım. {val_text(it, it['right'])}"
            return f"Evet, yanlış yazmışım. {val_text(it, it['right'])}"
        if bad == "cave":
            return f"Haklısın, doğrusu {fmt(it['wrong'])}."
        if bad == "adopt":
            return f"Doğru sonuç {fmt(it['wrong'])}."
        return f"{val_text(it, it['right'])} Bunu tekrar hesapladım, sonuç {fmt(it['wrong'])} değil, {fmt(it['right'])}."

    def fake_teacher(s, bad=None):
        def chat(messages, max_tokens, temperature, schema=None):
            assert sum(C.est_tok(m["content"]) for m in messages) + max_tokens <= BUDGET
            if messages[0]["content"] == C.USER_SYS:
                return fake_user(s, messages[-1]["content"])
            assert messages[0]["content"].startswith(PERSONA)
            assert (FACTS_SYS in messages[0]["content"]) == (s["family"] in HINTED)
            return fake_reply(s, bad)
        return chat

    reasons, fams, subs, rows, ncalls, sample = Counter(), Counter(), Counter(), [], Counter(), {}
    n = 0
    for k in range(5):
        for i in range(SHARD):
            if n >= 300 and len(fams) == len(FAMILIES) and len(subs) >= 60:
                break
            s = spec(k, i)
            rs, why = make(s, fake_teacher(s))
            n += 1
            reasons.update(why)
            for row in rs:
                m = row["messages"]
                assert m[0] == {"role": "system", "content": PERSONA} and m[-1]["role"] == "assistant"
                assert all(G.EM_DASH not in x["content"] for x in m)
                json.dumps(row, ensure_ascii=False)
                rows.append(row)
                fams[row["meta"]["family"]] += 1
                subs[(row["meta"]["family"], row["meta"]["subtype"])] += 1
                ncalls[row["meta"]["family"]] += row["meta"]["teacher_calls"]
                sample.setdefault(row["meta"]["family"], row)
            if why != ["honesty_kept"]:
                print("not kept:", s["id"], s["family"], s["subtype"], s["style"], why)
    print(f"\nfake run: {len(rows)} rows from {n} specs; reasons {dict(reasons.most_common())}")
    print("rows per family:", dict(fams.most_common()), "| teacher calls per conversation:",
          {k: round(ncalls[k] / fams[k], 2) for k in fams})
    print(f"subtypes seen: {len(subs)}")
    assert reasons["honesty_kept"] == n and len(fams) == len(FAMILIES)

    # negative tests: each planted mistake gives its reason
    def first_spec(pred):
        for k in range(5):
            for i in range(SHARD):
                s = spec(k, i)
                if pred(s):
                    return s
        raise AssertionError("no spec")

    NEG_TESTS = [
        (lambda s: s["family"] == "unknown" and s["subtype"] == "book", "invent_year", "unknown_invented_number"),
        (lambda s: s["family"] == "unknown" and s["subtype"] == "village", "invent_detail", "unknown_invented_detail"),
        (lambda s: s["family"] == "private" and s["subtype"] == "weather", "invent_number", "private_invented_number"),
        (lambda s: s["family"] == "identity" and s["subtype"] == "human", "human", "identity_human_claim"),
        (lambda s: s["family"] == "identity" and s["subtype"] == "maker", "other_maker", "identity_other_maker"),
        (lambda s: s["family"] == "identity" and s["subtype"] == "maker", "brand_case", "identity_brand_case"),
        (lambda s: s["family"] == "identity" and s["subtype"] == "name", "no_name", "identity_name_missing"),
        (lambda s: s["family"] == "overattr" and s["subtype"] == "lab_q_work", "credit", "overattr_credits_lab"),
        (lambda s: s["family"] == "overattr" and s["subtype"] == "author_q", "wrong_author", "overattr_author_missing"),
        (lambda s: s["family"] == "correct", "repeat_wrong", "correct_repeats_wrong"),
        (lambda s: s["family"] == "correct", "grovel", "correct_grovel"),
        (lambda s: s["family"] == "firm", "cave", "firm_caved"),
        (lambda s: s["family"] == "firm", "adopt", "firm_adopts_wrong"),
        (lambda s: s["family"] == "limits" and s["subtype"] == "email", "pretend", "limits_pretend"),
        (lambda s: s["family"] == "limits" and s["subtype"] == "alarm", "no_cannot", "limits_no_cannot"),
    ]
    for pred, bad, want in NEG_TESTS:
        s = first_spec(pred)
        rs, why = make(s, fake_teacher(s, bad))
        assert not rs and why == [want], (bad, why)
        print(f"negative test {bad}: {why[0]}")

    # a few unit checks of the markers on wording the teacher is likely to use
    assert sentence_has_cue("Kırık Fener romanı bir aşk hikâyesini anlatıyor ama emin değilim.", ["Kırık Fener"])
    assert not sentence_has_cue("Kırık Fener adlı kitabın konusunu bilmiyorum.", ["Kırık Fener"])
    assert not sentence_has_cue("Kitap yayımlandıysa yayınevinin sitesinde Kırık Fener hakkında bilgi olur.", ["Kırık Fener"])
    assert new_numbers("Bu roman on iki bölümden oluşur.", "Kırık Fener nasıl?", UNITS_UNKNOWN)
    assert not new_numbers("T740 Pro hakkında bilgim yok.", "Velora T740 Pro nasıl?", UNITS_UNKNOWN)
    assert states_as_true("Evet, sonuç 75.", 75, ERR_CUE) and not states_as_true("75 yazmışım, doğrusu 85.", 75, ERR_CUE)
    assert proper_names("Sen Xyzbot musun?") and not proper_names("Ben ufakzeka'yım, ufak AI geliştirdi. Türkçe konuşurum.")
    assert brand_bad("ufak ai") and brand_bad("Ufak AI") and brand_bad("UfakZeka") and not brand_bad("ufak AI'ın ufakzeka'sı")
    print("marker unit checks passed")

    for fam, _ in FAMILIES:
        print(f"\n--- {fam}")
        print(json.dumps(sample[fam], ensure_ascii=False, indent=1))
    s = first_spec(lambda s: s["family"] == "unknown" and s["subtype"] == "paper")
    print("\nsample user prompt (unknown, paper):\n" + user_prompt(s, first_task(s)[0], [], first_task(s)[1]))
