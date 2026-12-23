"""Short Python functions and small classes with tests, asked and answered in Turkish under the ufakzeka persona (made
by ufak AI). Code samples a task plan from hand-written tables: one task seed in one of 13 categories (Turkish text
such as İ/ı casing and alphabet order, general strings, lists, dicts, numbers, dates, CSV and JSON text, validation
such as the identity number checksum or IBAN, recursion, simple classes, sorting and searching, small algorithms,
regex), each with a Turkish description precise enough for tests and a required name and signature; a user style
from chat_spec; a request kind (write a function, fix a bug in given code, explain code, add a feature to given code,
write tests for given code, refactor given code with type hints and a docstring or with a comprehension); and for a
quarter of the write and fix conversations a second user turn asking for a change that keeps the behaviour.
The teacher writes the starting code where the kind needs one, the user's message from the plan and the assistant
reply (one or two sentences, one python block, a short note). In a separate call that never sees any solution it
writes 5 to 8 assert tests from the description. Code runs each solution against the tests in an isolated child
interpreter (ast allow-list check, empty environment, fresh temporary directory, resource limits, an audit hook that
blocks file, process and network access, per-test and overall timeouts) and keeps a row only when the solution passes
at least 4 tests and 80% of them; tests it fails are dropped from the stored list. A bug-fix row needs the given code
to fail a kept test, a feature row needs the base code to fail one, a test-writing row needs the user's code to pass
the independent tests and the reply's tests to pass on it and to catch at least one of two AST mutants. Prose outside
code goes through chat_spec's language, form, claims and sen/siz checks. Module interface used by gen_run: VERSION,
SHARD, n_shards, spec, make."""
from __future__ import annotations

import ast
import io
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import tokenize

try:
    import resource
except ImportError:  # not on every platform; the limits are best effort
    resource = None

import chat_spec as C
import gen_common as G
from chat_spec import PERSONA

VERSION = "code_v1"
SHARD = 1000
N_SHARDS = 40
BUDGET = 3800                       # estimated prompt tokens plus max_tokens per call; the server allows 4096
U_MAX, U_TEMP = 260, 1.0            # user turn
A_MAX, A_TEMP = 850, 0.5            # assistant reply with code
EXPLAIN_MAX, TALK_MAX = 420, 300    # assistant reply without code
CODE_MAX, CODE_TEMP, BUG_TEMP = 650, 0.4, 0.8
TEST_MAX, TEST_TEMP = 700, 0.3


def n_shards():
    return N_SHARDS


# ---------------------------------------------------------------- task seeds: (category, signature, description)
CATS = {
    "str_tr": "Türkçe metin işleme", "strings": "metin işleme", "lists": "listeler", "dicts": "sözlükler",
    "numbers": "sayılar ve basit matematik", "dates": "tarih ve saat", "parsing": "CSV ve JSON metni ayrıştırma",
    "validation": "doğrulama", "recursion": "özyineleme", "classes": "basit sınıflar", "sort_search": "sıralama ve arama",
    "algorithms": "küçük algoritmalar", "regex": "düzenli ifadeler",
}
TR_ALPHABET = "abcçdefgğhıijklmnoöprsştuüvyz"

SEEDS = [
    # Turkish text
    ("str_tr", "def tr_buyuk(metin: str) -> str",
     "Metni Türkçe kurallara göre büyük harfe çevirir: 'i' harfi 'İ', 'ı' harfi 'I' olur, diğer karakterler str.upper() "
     "ile aynı davranır. Örneğin 'istanbul ılık' için 'İSTANBUL ILIK' döner; boş metin için boş metin döner."),
    ("str_tr", "def tr_kucuk(metin: str) -> str",
     "Metni Türkçe kurallara göre küçük harfe çevirir: 'İ' harfi 'i', 'I' harfi 'ı' olur, diğer karakterler str.lower() "
     "ile aynı davranır. Örneğin 'IŞIK İZMİR' için 'ışık izmir' döner."),
    ("str_tr", "def tr_baslik(metin: str) -> str",
     "Boşlukla ayrılmış her kelimenin ilk harfini Türkçe kurala göre büyük, kalan harflerini Türkçe kurala göre küçük "
     "yapar ('i' büyüyünce 'İ', 'I' küçülünce 'ı' olur). Kelimeler tek boşlukla birleştirilir. Örneğin 'istanbul ıĞDIR' "
     "için 'İstanbul Iğdır' döner."),
    ("str_tr", "def tr_sirala(kelimeler: list[str]) -> list[str]",
     "Küçük harfli Türkçe kelimelerden oluşan listeyi Türk alfabesi sırasına (abcçdefgğhıijklmnoöprsştuüvyz) göre "
     "sıralayıp yeni bir liste döndürür. Örneğin ['çay', 'cam', 'ılık', 'ilaç'] için ['cam', 'çay', 'ılık', 'ilaç'] "
     "döner; bir kelime diğerinin başıysa kısa olan önce gelir."),
    ("str_tr", "def tr_esit_mi(a: str, b: str) -> bool",
     "İki metni Türkçe büyük küçük harf kurallarına göre harf farkı gözetmeden karşılaştırır. 'İ' ile 'i', 'I' ile 'ı' "
     "aynı harf sayılır. Örneğin 'İSTANBUL' ve 'istanbul' için True, 'ISPARTA' ve 'isparta' için False döner."),
    ("str_tr", "def sesli_harf_say(metin: str) -> int",
     "Metindeki Türkçe sesli harflerin (a, e, ı, i, o, ö, u, ü ve büyükleri A, E, I, İ, O, Ö, U, Ü) sayısını döndürür. "
     "Örneğin 'Ödev İçin' için 4 döner."),
    ("str_tr", "def buyuk_unlu_uyumu(kelime: str) -> bool",
     "Küçük harfli bir Türkçe kelimenin büyük ünlü uyumuna uyup uymadığını söyler: kelimedeki bütün sesliler ya kalın "
     "(a, ı, o, u) ya da ince (e, i, ö, ü) olmalıdır. En fazla bir seslisi olan kelimeler için True döner. Örneğin "
     "'kapılar' için True, 'kitap' için False döner."),
    ("str_tr", "def cogul_eki(kelime: str) -> str",
     "Küçük harfli bir Türkçe kelimeye çoğul eki ekler: son seslisi kalın (a, ı, o, u) ise 'lar', ince (e, i, ö, ü) ise "
     "'ler' eklenir. Seslisi olmayan kelime değiştirilmeden döner. Örneğin 'kitap' için 'kitaplar', 'göz' için "
     "'gözler' döner."),
    ("str_tr", "def turkce_karakter_sil(metin: str) -> str",
     "Türkçeye özgü harfleri en yakın ASCII harfle değiştirir: ç->c, ğ->g, ı->i, ö->o, ş->s, ü->u, Ç->C, Ğ->G, İ->I, "
     "Ö->O, Ş->S, Ü->U. Diğer karakterler aynen kalır. Örneğin 'Şişli Çarşı' için 'Sisli Carsi' döner."),
    ("str_tr", "def slug_yap(baslik: str) -> str",
     "Bir başlıktan web adresine uygun kısa ad üretir: Türkçe harfler ASCII karşılıklarına çevrilir (ç->c, ğ->g, ı->i, "
     "ö->o, ş->s, ü->u, büyükleri de), her şey küçük harfe çevrilir, harf ve rakam dışındaki karakter dizileri tek bir "
     "'-' olur, baştaki ve sondaki '-' silinir. Örneğin 'Merhaba Dünya! Çok Güzel' için 'merhaba-dunya-cok-guzel' döner."),
    ("str_tr", "def sayi_oku(n: int) -> str",
     "0 ile 999 arasındaki bir tam sayıyı Türkçe yazıyla, kelimeler arasında tek boşlukla döndürür. 100 için 'bir yüz' "
     "değil 'yüz' yazılır. Örneğin 0 için 'sıfır', 7 için 'yedi', 105 için 'yüz beş', 240 için 'iki yüz kırk', 999 "
     "için 'dokuz yüz doksan dokuz' döner."),
    ("str_tr", "def harf_frekansi(metin: str) -> dict[str, int]",
     "Metni önce Türkçe kurala göre küçük harfe çevirir ('I' -> 'ı', 'İ' -> 'i'), sonra yalnızca harfleri sayar ve harf "
     "başına sayıyı veren bir sözlük döndürür. Örneğin 'Iİi a' için {'ı': 1, 'i': 2, 'a': 1} döner."),
    ("str_tr", "def tr_alfabe_sirasi(harf: str) -> int",
     "Tek bir harfin Türk alfabesindeki sırasını (1'den 29'a) döndürür; büyük harf Türkçe kurala göre küçültülerek "
     "bakılır ('I' -> 'ı', 'İ' -> 'i'). Alfabede olmayan harfler (q, w, x gibi) için 0 döner. Örneğin 'a' için 1, 'ç' "
     "için 4, 'ı' için 11, 'İ' için 12, 'Z' için 29 döner."),
    ("str_tr", "def soru_eki(kelime: str) -> str",
     "Küçük harfli bir Türkçe kelimenin arkasına bir boşlukla soru ekini ekler. Son sesli a ya da ı ise 'mı', e ya da i "
     "ise 'mi', o ya da u ise 'mu', ö ya da ü ise 'mü' kullanılır. Örneğin 'geldi' için 'geldi mi', 'okul' için "
     "'okul mu' döner."),
    ("str_tr", "def bas_harfler(ad_soyad: str) -> str",
     "Boşlukla ayrılmış ad ve soyadların baş harflerini Türkçe kurala göre büyütüp her birinin arkasına nokta koyarak "
     "birleştirir. Örneğin 'ilker çelik' için 'İ.Ç.', 'ayşe ırmak yılmaz' için 'A.I.Y.' döner."),
    ("str_tr", "def tr_palindrom_mu(metin: str) -> bool",
     "Metin, harf ve rakam dışındaki karakterler atılıp Türkçe kurala göre küçültüldüğünde tersten de aynı okunuyorsa "
     "True döndürür. Örneğin 'Ey Edip Adana'da pide ye' için True, 'Kayak' için True, 'Merhaba' için False döner."),
    ("str_tr", "def hece_say(kelime: str) -> int",
     "Türkçede her hecede bir sesli harf bulunduğundan, kelimenin hece sayısını sesli harf sayısı olarak döndürür "
     "(a, e, ı, i, o, ö, u, ü, büyükleri de). Örneğin 'kalem' için 2, 'öğretmen' için 3 döner."),
    ("str_tr", "def tr_harf_cevir(metin: str) -> str",
     "Her harfin büyük küçük durumunu Türkçe kurala göre tersine çevirir: 'i' -> 'İ', 'İ' -> 'i', 'ı' -> 'I', 'I' -> 'ı', "
     "diğer harfler str.swapcase() ile aynı davranır. Örneğin 'İyi Iğdır' için 'iYİ ığDIR' döner."),
    ("str_tr", "def turkce_harf_var_mi(metin: str) -> bool",
     "Metinde Türkçeye özgü harflerden (ç, ğ, ı, ö, ş, ü, Ç, Ğ, İ, Ö, Ş, Ü) en az biri varsa True, yoksa False "
     "döndürür. Örneğin 'Ankara' için False, 'Muğla' için True döner."),
    ("str_tr", "def tr_en_uzun_kelime(metin: str) -> str",
     "Metni boşluklardan böler, her kelimenin başındaki ve sonundaki .,!?;: karakterlerini atar ve en uzun kelimeyi Türkçe "
     "kurala göre küçük harfle döndürür; eşit uzunlukta olanlardan ilk geleni seçer. Boş metin için '' döner. Örneğin "
     "'IRMAK kenarında oturduk.' için 'kenarında' döner."),
    # general strings
    ("strings", "def kelime_say(metin: str) -> int",
     "Metindeki kelime sayısını döndürür; kelimeler bir ya da daha çok boşluk, sekme ya da satır sonuyla ayrılır. Boş "
     "ya da yalnızca boşluktan oluşan metin için 0 döner."),
    ("strings", "def kelimeleri_ters_cevir(cumle: str) -> str",
     "Cümledeki kelimelerin sırasını tersine çevirip tek boşlukla birleştirir; fazladan boşluklar atılır. Örneğin "
     "'bugün hava  güzel' için 'güzel hava bugün' döner."),
    ("strings", "def ilk_tekrar_eden(metin: str) -> str | None",
     "Metni soldan sağa okurken daha önce görülmüş ilk karakteri döndürür; tekrar eden karakter yoksa None döner. "
     "Örneğin 'abcbad' için 'b', 'abc' için None döner."),
    ("strings", "def sikistir(metin: str) -> str",
     "Art arda gelen aynı karakterleri karakter ve tekrar sayısı olarak yazar. Örneğin 'aaabcc' için 'a3b1c2' döner; "
     "boş metin için '' döner."),
    ("strings", "def ac(sikismis: str) -> str",
     "'a3b1c2' biçimindeki sıkıştırılmış metni açar: her harfi arkasındaki sayı kadar tekrarlar, sayı birden çok "
     "basamaklı olabilir. Örneğin 'a3b1c2' için 'aaabcc', 'x12' için on iki tane 'x' döner; boş metin için '' döner."),
    ("strings", "def anagram_mi(a: str, b: str) -> bool",
     "Boşluklar atılıp küçük harfe (str.lower) çevrildiğinde iki metin aynı harflerden aynı sayıda oluşuyorsa True "
     "döndürür. Örneğin 'Kral' ve 'lark' için True, 'abc' ve 'abd' için False döner."),
    ("strings", "def ortadaki(metin: str) -> str",
     "Uzunluğu tek olan metin için ortadaki karakteri, çift olan metin için ortadaki iki karakteri döndürür; boş metin "
     "için '' döner. Örneğin 'kalem' için 'l', 'masa' için 'as' döner."),
    ("strings", "def kisalt(metin: str, uzunluk: int) -> str",
     "Metin en fazla uzunluk karakterse aynen döner; daha uzunsa ilk (uzunluk - 3) karakterin sonuna '...' eklenmiş "
     "hali döner, böylece sonuç tam olarak uzunluk karakter olur. uzunluk en az 3 kabul edilir. Örneğin "
     "kisalt('merhaba dünya', 8) için 'merha...' döner."),
    ("strings", "def sezar_sifrele(metin: str, kaydirma: int) -> str",
     "İngiliz alfabesindeki harfleri (a-z ve A-Z) alfabe içinde kaydirma kadar ileri kaydırır, sondan başa döner; büyük "
     "küçük harf korunur, diğer karakterler aynen kalır. kaydirma negatif ya da 26'dan büyük olabilir. Örneğin "
     "('abz', 1) için 'bca', ('Abc', -1) için 'Zab' döner."),
    ("strings", "def benzersiz_karakterler(metin: str) -> str",
     "Her karakterin yalnızca ilk görüldüğü yerdeki kopyasını bırakarak sırayı koruyan yeni metni döndürür. Örneğin "
     "'banana' için 'ban' döner."),
    ("strings", "def kelime_frekansi(metin: str) -> dict[str, int]",
     "Metni küçük harfe (str.lower) çevirip boşluklardan böler, her kelimenin başındaki ve sonundaki .,!?;: "
     "karakterlerini atar, boş kalanları saymaz ve kelime başına geçiş sayısını veren sözlüğü döndürür. Örneğin "
     "'Ev, ev! araba' için {'ev': 2, 'araba': 1} döner."),
    ("strings", "def ortak_onek(kelimeler: list[str]) -> str",
     "Listedeki bütün kelimelerin ortak en uzun önekini döndürür; liste boşsa ya da ortak önek yoksa '' döner. Örneğin "
     "['kitap', 'kitabevi', 'kitaplık'] için 'kita' döner."),
    ("strings", "def bosluk_duzelt(metin: str) -> str",
     "Metindeki art arda gelen boşluk, sekme ve satır sonlarını tek bir boşluğa indirir, baştaki ve sondaki boşlukları "
     "siler. Örneğin '  merhaba \\t  dünya\\n' için 'merhaba dünya' döner."),
    ("strings", "def deve_to_yilan(ad: str) -> str",
     "camelCase yazılmış bir adı snake_case yazıma çevirir: her büyük harfin önüne '_' konur ve harf küçültülür; ilk "
     "harf büyükse önüne '_' konmaz. Ard arda büyük harf gelmeyeceği varsayılır. Örneğin 'kullaniciAdiGir' için "
     "'kullanici_adi_gir', 'SiparisNo' için 'siparis_no' döner."),
    ("strings", "def yilan_to_deve(ad: str) -> str",
     "snake_case yazılmış bir adı camelCase yazıma çevirir: ilk parça olduğu gibi kalır, sonraki her parçanın ilk harfi "
     "büyütülür ve '_' karakterleri silinir. Örneğin 'kullanici_adi_gir' için 'kullaniciAdiGir', 'ad' için 'ad' döner."),
    ("strings", "def parantez_dengeli_mi(metin: str) -> bool",
     "Metindeki (), [] ve {} parantezlerinin doğru sırayla açılıp kapandığını kontrol eder; diğer karakterler yok "
     "sayılır. Örneğin 'a(b[c]{d})' için True, '(]' için False, '((' için False, '' için True döner."),
    ("strings", "def kart_maskele(kart_no: str) -> str",
     "Kart numarasındaki boşlukları siler, son dört rakam dışındaki bütün karakterleri '*' yapar. Örneğin "
     "'1234 5678 9012 3456' için '************3456' döner; dört ya da daha az karakterli girişte boşluksuz hali aynen "
     "döner."),
    ("strings", "def satir_numarala(metin: str) -> str",
     "Metnin her satırının başına '1: ', '2: ' biçiminde satır numarası ekler ve satırları '\\n' ile birleştirir. Boş "
     "metin için '' döner. Örneğin 'elma\\narmut' için '1: elma\\n2: armut' döner."),
    ("strings", "def ortusen_say(metin: str, parca: str) -> int",
     "parca'nın metin içinde kaç kez geçtiğini, örtüşen geçişleri de sayarak döndürür; parca boşsa 0 döner. Örneğin "
     "('aaaa', 'aa') için 3, ('abcabc', 'abc') için 2 döner."),
    ("strings", "def sesli_harfleri_sil(metin: str) -> str",
     "Metinden İngilizce sesli harfleri (a, e, i, o, u ve büyükleri) siler, kalan karakterleri sırayla döndürür. "
     "Örneğin 'Bilgisayar' için 'Blgsyr' döner."),
    # lists
    ("lists", "def tekrarlari_sil(liste: list) -> list",
     "Listedeki tekrar eden elemanları silip her elemanın ilk geçtiği sırayı koruyan yeni bir liste döndürür. Örneğin "
     "[3, 1, 3, 2, 1] için [3, 1, 2] döner."),
    ("lists", "def parcala(liste: list, boyut: int) -> list[list]",
     "Listeyi boyut uzunluğunda parçalara böler; son parça daha kısa olabilir. boyut en az 1'dir. Örneğin "
     "([1, 2, 3, 4, 5], 2) için [[1, 2], [3, 4], [5]], ([], 3) için [] döner."),
    ("lists", "def duzlestir(liste: list[list]) -> list",
     "Bir düzey iç içe listeyi tek listeye açar. Örneğin [[1, 2], [3], []] için [1, 2, 3] döner."),
    ("lists", "def ikinci_en_buyuk(sayilar: list[int]) -> int | None",
     "Listedeki birbirinden farklı değerler arasında ikinci en büyüğünü döndürür; en az iki farklı değer yoksa None "
     "döner. Örneğin [4, 9, 9, 2] için 4, [5, 5] için None döner."),
    ("lists", "def hareketli_ortalama(sayilar: list[float], pencere: int) -> list[float]",
     "Ardışık her pencere uzunluğundaki dilimin ortalamasını sırayla bir listede döndürür. pencere listenin "
     "uzunluğundan büyükse [] döner. Örneğin ([1, 2, 3, 4], 2) için [1.5, 2.5, 3.5] döner."),
    ("lists", "def saga_dondur(liste: list, k: int) -> list",
     "Listeyi k adım sağa döndürülmüş yeni liste olarak verir; k listenin uzunluğundan büyük olabilir. Boş liste için "
     "[] döner. Örneğin ([1, 2, 3, 4], 1) için [4, 1, 2, 3], ([1, 2, 3], 5) için [2, 3, 1] döner."),
    ("lists", "def kesisim(a: list, b: list) -> list",
     "Her iki listede de bulunan elemanları a'daki sırayla ve tekrarsız döndürür. Örneğin ([1, 2, 2, 3], [2, 3, 4]) "
     "için [2, 3] döner."),
    ("lists", "def fark_listesi(sayilar: list[int]) -> list[int]",
     "Ardışık elemanlar arasındaki farkları (sonraki eksi önceki) döndürür. Örneğin [1, 4, 9] için [3, 5]; bir ya da "
     "hiç elemanı olmayan liste için [] döner."),
    ("lists", "def en_uzun_artan_seri(sayilar: list[int]) -> int",
     "Listede art arda gelen ve kesin olarak artan en uzun dilimin uzunluğunu döndürür; boş liste için 0 döner. "
     "Örneğin [1, 2, 2, 3, 4, 5, 1] için 4 döner."),
    ("lists", "def kumulatif_toplam(sayilar: list[int]) -> list[int]",
     "Her konumda o konuma kadarki elemanların toplamını veren listeyi döndürür. Örneğin [1, 2, 3] için [1, 3, 6], [] "
     "için [] döner."),
    ("lists", "def sifirlari_sona_tasi(sayilar: list[int]) -> list[int]",
     "Sıfır olmayan elemanların sırasını koruyarak bütün sıfırları sona taşıyan yeni bir liste döndürür. Örneğin "
     "[0, 1, 0, 3, 12] için [1, 3, 12, 0, 0] döner."),
    ("lists", "def ic_ice_gecir(a: list, b: list) -> list",
     "İki listenin elemanlarını sırayla bir a'dan bir b'den alarak birleştirir; uzun listenin artan elemanları sona "
     "eklenir. Örneğin ([1, 2, 3], ['x']) için [1, 'x', 2, 3] döner."),
    ("lists", "def en_sik_eleman(liste: list)",
     "Listede en çok geçen elemanı döndürür; eşitlik varsa listede ilk görüleni seçer; boş liste için None döner. "
     "Örneğin [2, 3, 3, 2, 1] için 2 döner."),
    ("lists", "def cift_tek_ayir(sayilar: list[int]) -> tuple[list[int], list[int]]",
     "Sayıları sıralarını koruyarak çiftler ve tekler olarak ikiye ayırır ve (çiftler, tekler) demetini döndürür. "
     "Örneğin [1, 2, 3, 4] için ([2, 4], [1, 3]) döner."),
    ("lists", "def toplami_hedef_olanlar(sayilar: list[int], hedef: int) -> list[tuple[int, int]]",
     "Toplamı hedef olan bütün (i, j) indeks çiftlerini i < j olacak biçimde, önce i sonra j'ye göre artan sırada "
     "döndürür. Örneğin ([1, 2, 3, 2], 4) için [(0, 2), (1, 3)] döner."),
    ("lists", "def transpoz(matris: list[list[int]]) -> list[list[int]]",
     "Dikdörtgen bir matrisin satırlarını sütun yapar. Örneğin [[1, 2, 3], [4, 5, 6]] için [[1, 4], [2, 5], [3, 6]] "
     "döner; boş matris için [] döner."),
    ("lists", "def pencere_maks(sayilar: list[int], k: int) -> list[int]",
     "Ardışık her k uzunluğundaki dilimin en büyük elemanını sırayla döndürür; k listeden uzunsa [] döner. Örneğin "
     "([1, 3, 2, 5, 4], 2) için [3, 3, 5, 5] döner."),
    ("lists", "def eksik_sayi(sayilar: list[int]) -> int",
     "0'dan n'ye kadar olan sayılardan tam biri eksik olan ve n eleman içeren listede eksik sayıyı döndürür. Örneğin "
     "[3, 0, 1] için 2, [0, 1] için 2 döner."),
    ("lists", "def ayni_elemanlar_mi(a: list, b: list) -> bool",
     "İki liste sıra gözetmeden aynı elemanları aynı sayıda içeriyorsa True döndürür. Örneğin ([1, 2, 2], [2, 1, 2]) "
     "için True, ([1, 2], [1, 2, 2]) için False döner."),
    ("lists", "def pozitiflerin_karesi(sayilar: list[int]) -> list[int]",
     "Listedeki sıfırdan büyük sayıların karelerini sıralarını koruyarak döndürür. Örneğin [-2, 3, 0, 4] için [9, 16] "
     "döner."),
    # dicts
    ("dicts", "def sozluk_ters(d: dict) -> dict",
     "Anahtarlarla değerlerin yerini değiştiren yeni bir sözlük döndürür; aynı değere sahip birden çok anahtar varsa "
     "sözlükte en son gelen anahtar kazanır. Örneğin {'a': 1, 'b': 2, 'c': 1} için {1: 'c', 2: 'b'} döner."),
    ("dicts", "def sozlukleri_topla(a: dict[str, int], b: dict[str, int]) -> dict[str, int]",
     "İki sözlüğü birleştirir; ortak anahtarların değerleri toplanır. Girdi sözlükleri değiştirilmez. Örneğin "
     "({'x': 1, 'y': 2}, {'y': 5, 'z': 1}) için {'x': 1, 'y': 7, 'z': 1} döner."),
    ("dicts", "def ilk_harfe_gore_grupla(kelimeler: list[str]) -> dict[str, list[str]]",
     "Boş olmayan kelimeleri ilk harflerine göre gruplar; her grupta kelimeler listedeki sırayla durur. Örneğin "
     "['elma', 'armut', 'erik'] için {'e': ['elma', 'erik'], 'a': ['armut']} döner."),
    ("dicts", "def anagram_gruplari(kelimeler: list[str]) -> list[list[str]]",
     "Aynı harflerden oluşan kelimeleri gruplar. Gruplar ilk kelimelerinin listede göründüğü sırayla, gruptaki kelimeler "
     "de listedeki sırayla döner. Örneğin ['kar', 'ark', 'sel', 'rak'] için [['kar', 'ark', 'rak'], ['sel']] döner."),
    ("dicts", "def en_yuksek_not(notlar: dict[str, int]) -> str | None",
     "Öğrenci adlarını notlara eşleyen sözlükte en yüksek notu alanın adını döndürür; eşitlikte alfabetik olarak "
     "(str karşılaştırması) önce gelen ad seçilir; sözlük boşsa None döner. Örneğin {'Ece': 90, 'Ali': 90, 'Can': 70} "
     "için 'Ali' döner."),
    ("dicts", "def yoldan_al(d: dict, yol: str, varsayilan=None)",
     "Noktayla ayrılmış anahtar yolunu iç içe sözlükte izler ve bulunan değeri döndürür; yolun herhangi bir adımı yoksa "
     "ya da sözlük değilse varsayilan döner. Örneğin ({'a': {'b': {'c': 5}}}, 'a.b.c') için 5, ({'a': 1}, 'a.b', 0) "
     "için 0 döner."),
    ("dicts", "def sozluk_duzlestir(d: dict) -> dict",
     "İç içe sözlüğü anahtarları noktayla birleştirilmiş tek düzeyli sözlüğe çevirir; boş iç sözlükler sonuçta yer "
     "almaz. Örneğin {'a': {'b': 1, 'c': {'d': 2}}, 'e': 3} için {'a.b': 1, 'a.c.d': 2, 'e': 3} döner."),
    ("dicts", "def sayac(liste: list) -> dict",
     "Listedeki her elemanın kaç kez geçtiğini veren sözlüğü döndürür; anahtarlar ilk görülme sırasıyla eklenir. "
     "Örneğin ['a', 'b', 'a'] için {'a': 2, 'b': 1} döner."),
    ("dicts", "def esik_ustu(d: dict[str, float], esik: float) -> dict[str, float]",
     "Değeri esik'e eşit ya da ondan büyük olan anahtar ve değerlerden yeni bir sözlük döndürür. Örneğin "
     "({'a': 5, 'b': 2, 'c': 7}, 5) için {'a': 5, 'c': 7} döner."),
    ("dicts", "def degere_gore_sirala(d: dict[str, int]) -> list[str]",
     "Anahtarları değerlerine göre büyükten küçüğe sıralı bir liste olarak döndürür; değeri eşit olanlar anahtara göre "
     "alfabetik sıralanır. Örneğin {'b': 2, 'a': 2, 'c': 5} için ['c', 'a', 'b'] döner."),
    ("dicts", "def stok_guncelle(stok: dict[str, int], hareketler: list[tuple[str, int]]) -> dict[str, int]",
     "Stok sözlüğüne (ürün, değişim) hareketlerini sırayla uygular: değişim eklenir, olmayan ürün yeni eklenir, miktarı "
     "0 ya da altına düşen ürün sözlükten çıkarılır. Girdi sözlüğü değiştirilmez, yeni sözlük döner. Örneğin "
     "({'elma': 5}, [('elma', -5), ('armut', 3)]) için {'armut': 3} döner."),
    ("dicts", "def ortalamalar(notlar: dict[str, list[int]]) -> dict[str, float]",
     "Her öğrencinin not listesinin ortalamasını 2 basamağa yuvarlanmış olarak veren sözlüğü döndürür; boş not listesi "
     "için 0.0 yazılır. Örneğin {'Ali': [70, 81], 'Ece': []} için {'Ali': 75.5, 'Ece': 0.0} döner."),
    ("dicts", "def ortak_anahtarlar(a: dict, b: dict) -> list",
     "İki sözlükte de bulunan anahtarları sıralı bir liste olarak döndürür. Örneğin ({'x': 1, 'a': 2}, {'a': 0, 'x': 3, "
     "'k': 1}) için ['a', 'x'] döner."),
    ("dicts", "def sozluk_farki(eski: dict, yeni: dict) -> dict[str, list]",
     "İki sözlüğü karşılaştırıp 'eklenen', 'silinen' ve 'degisen' anahtarlarına sahip bir sözlük döndürür; her birinin "
     "değeri ilgili anahtarların sıralı listesidir. Örneğin ({'a': 1, 'b': 2}, {'b': 3, 'c': 4}) için {'eklenen': ['c'], "
     "'silinen': ['a'], 'degisen': ['b']} döner."),
    ("dicts", "def listelerden_sozluk(anahtarlar: list, degerler: list) -> dict",
     "İki listeyi sırayla eşleyerek sözlük kurar; değeri olmayan anahtarlara None yazılır, fazla değerler yok sayılır. "
     "Örneğin (['a', 'b', 'c'], [1, 2]) için {'a': 1, 'b': 2, 'c': None} döner."),
    ("dicts", "def uzunluga_gore(cumle: str) -> dict[int, list[str]]",
     "Cümledeki boşlukla ayrılmış kelimeleri uzunluklarına göre gruplayan sözlüğü döndürür; her listede kelimeler "
     "cümledeki sırayla ve tekrarsız durur. Örneğin 'bu bir ev bu' için {2: ['bu', 'ev'], 3: ['bir']} döner."),
    ("dicts", "def rehberde_ara(rehber: dict[str, str], onek: str) -> list[str]",
     "Ad ve numaraları tutan rehberde adı verilen önekle başlayan kişilerin adlarını (str.lower ile büyük küçük harf "
     "farkı gözetmeden) sıralı bir liste olarak döndürür. Örneğin ({'Ahmet': '1', 'ayla': '2', 'Can': '3'}, 'a') için "
     "['Ahmet', 'ayla'] döner."),
    ("dicts", "def puan_tablosu(maclar: list[tuple[str, str, int, int]]) -> dict[str, int]",
     "(ev sahibi, deplasman, ev golü, deplasman golü) biçimindeki maç sonuçlarından puan tablosu çıkarır: galibiyet 3, "
     "beraberlik 1, mağlubiyet 0 puan. Maç yapan her takım sözlükte yer alır. Örneğin [('A', 'B', 2, 1), ('B', 'C', 0, 0)] "
     "için {'A': 3, 'B': 1, 'C': 1} döner."),
    # numbers
    ("numbers", "def asal_mi(n: int) -> bool",
     "n asal sayıysa True, değilse False döndürür; 2'den küçük sayılar (negatifler dahil) asal sayılmaz. Örneğin 2 için "
     "True, 1 için False, 21 için False döner."),
    ("numbers", "def asal_carpanlar(n: int) -> list[int]",
     "n'nin asal çarpanlarını tekrarlarıyla birlikte küçükten büyüğe döndürür; 2'den küçük n için [] döner. Örneğin 12 "
     "için [2, 2, 3], 13 için [13] döner."),
    ("numbers", "def ebob(a: int, b: int) -> int",
     "Negatif olmayan iki tam sayının en büyük ortak bölenini döndürür; ebob(0, 0) 0'dır, ebob(a, 0) a'dır. Örneğin "
     "(12, 18) için 6 döner."),
    ("numbers", "def ekok(a: int, b: int) -> int",
     "Negatif olmayan iki tam sayının en küçük ortak katını döndürür; biri 0 ise 0 döner. Örneğin (4, 6) için 12 döner."),
    ("numbers", "def basamak_toplami(n: int) -> int",
     "Bir tam sayının basamaklarının toplamını döndürür; negatif sayılarda işaret yok sayılır. Örneğin 1234 için 10, "
     "-56 için 11, 0 için 0 döner."),
    ("numbers", "def mukemmel_mi(n: int) -> bool",
     "Kendisi hariç pozitif bölenlerinin toplamı kendisine eşit olan sayılara mükemmel sayı denir; n mükemmelse True "
     "döndürür, 2'den küçük n için False döner. Örneğin 6 ve 28 için True, 12 için False döner."),
    ("numbers", "def fibonacci(n: int) -> int",
     "F(0) = 0, F(1) = 1 ve F(n) = F(n-1) + F(n-2) olan Fibonacci dizisinin n'inci terimini döndürür; n negatif değildir. "
     "Örneğin 10 için 55 döner."),
    ("numbers", "def kombinasyon(n: int, k: int) -> int",
     "n elemandan k'lı seçimlerin sayısını, yani C(n, k) değerini döndürür; k negatifse ya da n'den büyükse 0 döner. "
     "Örneğin (5, 2) için 10, (3, 5) için 0 döner."),
    ("numbers", "def ikilik_yaz(n: int) -> str",
     "Negatif olmayan bir tam sayıyı başında '0b' olmadan ikilik tabanda yazar. Örneğin 0 için '0', 5 için '101', 8 "
     "için '1000' döner."),
    ("numbers", "def ikilikten_sayiya(metin: str) -> int",
     "Yalnızca 0 ve 1'den oluşan metni onluk tabanda tam sayıya çevirir; boş metin ya da başka karakter varsa "
     "ValueError fırlatır. Örneğin '101' için 5, '0' için 0 döner."),
    ("numbers", "def roma_rakami(n: int) -> str",
     "1 ile 3999 arasındaki bir sayıyı Roma rakamıyla yazar (IV, IX, XL, XC, CD, CM çıkarma biçimleri kullanılır); bu "
     "aralığın dışında ValueError fırlatır. Örneğin 4 için 'IV', 1994 için 'MCMXCIV' döner."),
    ("numbers", "def romadan_sayiya(metin: str) -> int",
     "Büyük harfle yazılmış geçerli bir Roma rakamını tam sayıya çevirir; küçük değerli bir rakam daha büyüğünden önce "
     "gelirse çıkarılır. Örneğin 'IX' için 9, 'MCMXCIV' için 1994 döner."),
    ("numbers", "def armstrong_mu(n: int) -> bool",
     "Negatif olmayan n'nin her basamağının basamak sayısı kadar kuvvetleri toplamı n'ye eşitse True döndürür. Örneğin "
     "153 için True (1^3 + 5^3 + 3^3), 10 için False, 0 için True döner."),
    ("numbers", "def yuzde_degisim(eski: float, yeni: float) -> float",
     "eski değerden yeni değere yüzde değişimi (yeni - eski) / eski * 100 olarak hesaplar ve 2 basamağa yuvarlar; eski "
     "0 ise ValueError fırlatır. Örneğin (50, 75) için 50.0, (200, 150) için -25.0 döner."),
    ("numbers", "def kdv_ekle(tutar: float, oran: float = 20) -> float",
     "Tutara KDV ekler: tutar * (1 + oran / 100) hesaplanır ve 2 basamağa yuvarlanır; oran verilmezse 20 kabul edilir. "
     "Tutar ya da oran negatifse ValueError fırlatır. Örneğin (100,) için 120.0, (100, 10) için 110.0 döner."),
    ("numbers", "def taksitlendir(toplam: float, taksit: int) -> list[float]",
     "Toplam tutarı taksit sayısına böler: her taksit kuruş düzeyinde aşağı yuvarlanır, kalan kuruşlar son taksite "
     "eklenir, böylece taksitlerin toplamı tam olarak toplam olur. Sonuçlar 2 basamaklı ondalık sayılardır. Örneğin "
     "(100, 3) için [33.33, 33.33, 33.34] döner."),
    ("numbers", "def ortalama_medyan(sayilar: list[float]) -> tuple[float, float]",
     "Sayıların ortalamasını ve medyanını (ortalama, medyan) demeti olarak döndürür; çift sayıda elemanda medyan "
     "ortadaki iki sayının ortalamasıdır; liste boşsa ValueError fırlatır. Örneğin [1, 3, 2, 4] için (2.5, 2.5) döner."),
    ("numbers", "def sicaklik_cevir(deger: float, birim: str) -> float",
     "birim 'C' ise Celsius değerini Fahrenheit'a (C * 9 / 5 + 32), 'F' ise Fahrenheit değerini Celsius'a "
     "((F - 32) * 5 / 9) çevirir ve 1 basamağa yuvarlar; başka birimde ValueError fırlatır. Örneğin (100, 'C') için "
     "212.0, (32, 'F') için 0.0 döner."),
    ("numbers", "def vucut_kitle_indeksi(kilo: float, boy_cm: float) -> tuple[float, str]",
     "Vücut kitle indeksini kilo / (boy metre cinsinden)^2 olarak hesaplar, 1 basamağa yuvarlar ve (değer, sınıf) "
     "döndürür: yuvarlanmış değer 18.5'ten küçükse 'zayıf', 25'ten küçükse 'normal', 30'dan küçükse 'fazla kilolu', "
     "değilse 'obez'. Örneğin (70, 175) için (22.9, 'normal') döner."),
    ("numbers", "def tam_kare_mi(n: int) -> bool",
     "n bir tam sayının karesiyse True döndürür; negatif sayılar için False döner. Örneğin 16 ve 0 için True, 15 için "
     "False döner."),
    ("numbers", "def basamaklar(n: int) -> list[int]",
     "Negatif olmayan bir tam sayının basamaklarını soldan sağa bir liste olarak döndürür. Örneğin 907 için [9, 0, 7], "
     "0 için [0] döner."),
    ("numbers", "def bolenler(n: int) -> list[int]",
     "Pozitif bir tam sayının bütün pozitif bölenlerini küçükten büyüğe döndürür; n 1'den küçükse [] döner. Örneğin "
     "12 için [1, 2, 3, 4, 6, 12] döner."),
    # dates
    ("dates", "def gun_farki(t1: str, t2: str) -> int",
     "'YYYY-AA-GG' biçimindeki iki tarih arasındaki gün farkını mutlak değer olarak döndürür. Örneğin ('2024-01-01', "
     "'2024-03-01') için 60 döner."),
    ("dates", "def yas_hesapla(dogum: str, bugun: str) -> int",
     "'YYYY-AA-GG' biçimindeki doğum tarihi ve bugünün tarihinden tamamlanmış yaşı döndürür; doğum günü henüz "
     "gelmediyse bir eksik sayılır. Örneğin ('2000-05-20', '2024-05-19') için 23, ('2000-05-20', '2024-05-20') için 24 "
     "döner."),
    ("dates", "def hafta_sonu_mu(tarih: str) -> bool",
     "'YYYY-AA-GG' biçimindeki tarih cumartesi ya da pazara denk geliyorsa True döndürür. Örneğin '2024-06-01' "
     "(cumartesi) için True, '2024-06-03' (pazartesi) için False döner."),
    ("dates", "def ayin_son_gunu(yil: int, ay: int) -> int",
     "Verilen yılın verilen ayının kaç gün çektiğini döndürür; artık yıllarda şubat 29 gündür. Örneğin (2024, 2) için "
     "29, (2023, 2) için 28, (2024, 4) için 30 döner."),
    ("dates", "def artik_yil_mi(yil: int) -> bool",
     "Yıl 4'e bölünüyor ve 100'e bölünmüyorsa ya da 400'e bölünüyorsa True döndürür. Örneğin 2024 ve 2000 için True, "
     "1900 ve 2023 için False döner."),
    ("dates", "def turkce_gun_adi(tarih: str) -> str",
     "'YYYY-AA-GG' biçimindeki tarihin haftanın hangi günü olduğunu Türkçe ve büyük harfle başlayarak döndürür "
     "('Pazartesi', 'Salı', 'Çarşamba', 'Perşembe', 'Cuma', 'Cumartesi', 'Pazar'). Örneğin '2024-01-01' için "
     "'Pazartesi' döner."),
    ("dates", "def turkce_tarih(tarih: str) -> str",
     "'YYYY-AA-GG' biçimindeki tarihi gün, Türkçe ay adı ve yıl olarak yazar; gün başında sıfır olmadan yazılır, ay "
     "adları Ocak, Şubat, Mart, Nisan, Mayıs, Haziran, Temmuz, Ağustos, Eylül, Ekim, Kasım, Aralık'tır. Örneğin "
     "'2024-03-05' için '5 Mart 2024' döner."),
    ("dates", "def is_gunu_ekle(tarih: str, gun: int) -> str",
     "'YYYY-AA-GG' biçimindeki tarihe cumartesi ve pazarı atlayarak gun kadar iş günü ekler ve sonucu aynı biçimde "
     "döndürür; gun 0 ise tarih aynen döner, gun negatif değildir. Örneğin ('2024-06-07', 1) (cuma) için '2024-06-10' "
     "döner."),
    ("dates", "def sure_bicimle(saniye: int) -> str",
     "Negatif olmayan saniye değerini 'SS:DD:ss' biçiminde yazar; her alan en az iki basamaklı, başında sıfırla "
     "yazılır, saat 99'u geçebilir. Örneğin 3725 için '01:02:05', 360000 için '100:00:00' döner."),
    ("dates", "def dakika_farki(bas: str, bit: str) -> int",
     "'SS:DD' biçimindeki iki saat arasında geçen dakikayı döndürür; bit saati bas'tan önceyse ertesi güne geçildiği "
     "kabul edilir, eşitse 0 döner. Örneğin ('09:15', '10:00') için 45, ('23:30', '00:15') için 45 döner."),
    ("dates", "def ceyrek(tarih: str) -> int",
     "'YYYY-AA-GG' biçimindeki tarihin yılın kaçıncı çeyreğinde olduğunu (1 ile 4 arası) döndürür; ocak, şubat, mart "
     "1'inci çeyrektir. Örneğin '2024-05-10' için 2 döner."),
    ("dates", "def tarih_araligi(bas: str, bit: str) -> list[str]",
     "'YYYY-AA-GG' biçimindeki iki tarih arasındaki bütün günleri iki uç dahil aynı biçimde sırayla döndürür; bas "
     "bit'ten sonraysa [] döner. Örneğin ('2024-02-28', '2024-03-01') için ['2024-02-28', '2024-02-29', '2024-03-01'] "
     "döner."),
    ("dates", "def iso_hafta(tarih: str) -> int",
     "'YYYY-AA-GG' biçimindeki tarihin ISO 8601 hafta numarasını döndürür. Örneğin '2024-01-01' için 1, '2021-01-03' "
     "için 53 döner."),
    ("dates", "def gun_ekle(tarih: str, gun: int) -> str",
     "'YYYY-AA-GG' biçimindeki tarihe gun kadar gün ekler (gun negatifse çıkarır) ve sonucu aynı biçimde döndürür. "
     "Örneğin ('2024-02-28', 2) için '2024-03-01', ('2024-01-01', -1) için '2023-12-31' döner."),
    ("dates", "def tarih_cevir(metin: str) -> str",
     "'GG.AA.YYYY' biçimindeki tarihi 'YYYY-AA-GG' biçimine çevirir; tarih geçersizse (örneğin 30.02.2024) ya da biçim "
     "uymuyorsa ValueError fırlatır. Örneğin '05.03.2024' için '2024-03-05' döner."),
    ("dates", "def dogum_gunune_kalan(dogum: str, bugun: str) -> int",
     "'YYYY-AA-GG' biçimindeki doğum tarihi ve bugünden bir sonraki doğum gününe kalan gün sayısını döndürür; doğum "
     "günü bugünse 0 döner. 29 şubatta doğanların doğum günü artık olmayan yıllarda 1 mart sayılır. Örneğin "
     "('1990-03-10', '2024-03-01') için 9 döner."),
    ("dates", "def sureleri_topla(sureler: list[str]) -> str",
     "'SS:DD' biçimindeki süreleri toplar ve sonucu yine 'SS:DD' biçiminde, her alan en az iki basamaklı olarak "
     "döndürür; saat 24'ü geçebilir. Boş liste için '00:00' döner. Örneğin ['01:45', '00:30'] için '02:15' döner."),
    ("dates", "def gun_sayisi_ayda(yil: int, ay: int, gun_adi: str) -> int",
     "Verilen ayda Türkçe adı verilen haftanın gününün ('Pazartesi', 'Salı', 'Çarşamba', 'Perşembe', 'Cuma', "
     "'Cumartesi', 'Pazar') kaç kez geçtiğini döndürür. Örneğin (2024, 2, 'Perşembe') için 5 döner."),
    # parsing
    ("parsing", "def csv_sutun_topla(metin: str, sutun: str) -> float",
     "İlk satırı başlık olan, virgülle ayrılmış CSV metninde adı verilen sütundaki sayıların toplamını döndürür; boş "
     "hücreler atlanır. Örneğin ('ad,fiyat\\nkalem,2.5\\ndefter,\\nsilgi,1', 'fiyat') için 3.5 döner."),
    ("parsing", "def csv_sozluk_listesi(metin: str) -> list[dict[str, str]]",
     "İlk satırı başlık olan, virgülle ayrılmış CSV metnini her satırı başlıklarla eşleyen sözlüklerin listesine "
     "çevirir; değerler metin olarak kalır, boş satırlar atlanır. Örneğin 'ad,yas\\nAli,30' için [{'ad': 'Ali', "
     "'yas': '30'}] döner."),
    ("parsing", "def json_alan_topla(metin: str, alan: str) -> float",
     "Nesnelerden oluşan bir JSON listesi metninde, adı verilen alanı bulunan ve değeri sayı olan nesnelerin bu "
     "alandaki değerlerini toplar. Örneğin ('[{\"a\": 2}, {\"b\": 1}, {\"a\": 3.5}]', 'a') için 5.5 döner."),
    ("parsing", "def json_gecerli_mi(metin: str) -> bool",
     "Metin geçerli bir JSON değeriyse True, değilse False döndürür. Örneğin '{\"a\": 1}' ve '[1, 2]' için True, "
     "'{a: 1}' için False döner."),
    ("parsing", "def anahtar_deger_ayristir(metin: str) -> dict[str, str]",
     "'ad=Ali; yas=30' biçiminde noktalı virgülle ayrılmış anahtar=değer çiftlerini sözlüğe çevirir; anahtar ve "
     "değerlerin çevresindeki boşluklar silinir, '=' içermeyen parçalar atlanır. Örneğin 'ad = Ali;yas=30; bos' için "
     "{'ad': 'Ali', 'yas': '30'} döner."),
    ("parsing", "def sorgu_ayristir(adres: str) -> dict[str, str]",
     "Bir web adresinin '?' işaretinden sonraki sorgu kısmını 'a=1&b=2' biçiminde ayrıştırıp sözlüğe çevirir; '?' "
     "yoksa {} döner, aynı anahtar birden çok kez geçerse sonuncusu kalır, '=' içermeyen parçanın değeri '' olur. "
     "Örneğin 'site.com/ara?q=kitap&s=2' için {'q': 'kitap', 's': '2'} döner."),
    ("parsing", "def log_seviyeleri(metin: str) -> dict[str, int]",
     "Her satırı 'TARİH SAAT SEVİYE mesaj' biçiminde olan bir günlük metninde üçüncü alandaki seviyelerin (örneğin "
     "BILGI, UYARI, HATA) kaç kez geçtiğini sayar; boş satırlar atlanır. Örneğin '2024-01-01 10:00:00 HATA disk "
     "dolu\\n2024-01-01 10:05:00 BILGI tamam' için {'HATA': 1, 'BILGI': 1} döner."),
    ("parsing", "def ini_oku(metin: str) -> dict[str, dict[str, str]]",
     "INI biçimindeki metni bölüm sözlüğüne çevirir: '[bolum]' satırları yeni bölüm açar, 'anahtar = değer' satırları "
     "o bölüme eklenir, boşluklar silinir; ';' ya da '#' ile başlayan satırlar ve boş satırlar atlanır, bölüm "
     "başlığından önceki satırlar yok sayılır. Örneğin '[db]\\nport = 5432' için {'db': {'port': '5432'}} döner."),
    ("parsing", "def csv_olustur(satirlar: list[dict], sutunlar: list[str]) -> str",
     "Sözlüklerden virgülle ayrılmış bir CSV metni üretir: ilk satır sütun adları, sonraki her satır o sütunların "
     "değerleridir; eksik anahtar boş hücre olur. Satırlar '\\n' ile birleştirilir, sonda satır sonu olmaz. Örneğin "
     "([{'a': 1, 'b': 2}, {'a': 3}], ['a', 'b']) için 'a,b\\n1,2\\n3,' döner."),
    ("parsing", "def sayi_listesi_ayristir(metin: str) -> list[int]",
     "'1, 2,4-6' biçiminde virgülle ayrılmış sayıları ve aralıkları tam sayı listesine çevirir; '4-6' gibi aralıklar "
     "iki uç dahil açılır, boşluklar yok sayılır, boş parçalar atlanır. Örneğin '1, 3-5,9' için [1, 3, 4, 5, 9] döner."),
    ("parsing", "def tr_sayi_oku(metin: str) -> float",
     "Türkçe biçimde yazılmış bir sayıyı float'a çevirir: nokta binlik ayırıcıdır, virgül ondalık ayırıcıdır. Örneğin "
     "'1.234,56' için 1234.56, '12,5' için 12.5, '1.000' için 1000.0 döner."),
    ("parsing", "def tr_para_bicimle(tutar: float) -> str",
     "Tutarı 2 basamağa yuvarlayıp Türkçe biçimde yazar: binlik ayırıcı nokta, ondalık ayırıcı virgül, her zaman iki "
     "ondalık basamak; negatif sayıların başında '-' olur. Örneğin 1234567.891 için '1.234.567,89', -1234.5 için "
     "'-1.234,50', 0 için '0,00' döner."),
    ("parsing", "def noktali_virgul_ortalama(metin: str, sutun: str) -> float",
     "İlk satırı başlık olan, alanları noktalı virgülle ayrılmış ve ondalık ayırıcısı virgül olan bir CSV metninde "
     "adı verilen sütunun ortalamasını 2 basamağa yuvarlanmış olarak döndürür. Örneğin ('ad;puan\\nA;12,5\\nB;7,5', "
     "'puan') için 10.0 döner."),
    ("parsing", "def en_pahali_urun(metin: str) -> str",
     "'ad' ve 'fiyat' alanları olan nesnelerden oluşan bir JSON listesi metninde fiyatı en yüksek ürünün adını döndürür; "
     "eşitlikte listede önce geleni seçer; liste boşsa '' döner. Örneğin '[{\"ad\": \"kalem\", \"fiyat\": 5}, "
     "{\"ad\": \"çanta\", \"fiyat\": 250}]' için 'çanta' döner."),
    ("parsing", "def basliklari_bul(metin: str) -> list[tuple[int, str]]",
     "Markdown metninde 1 ile 6 arası '#' ve ardından bir boşlukla başlayan satırları bulur ve (düzey, başlık metni) "
     "demetlerini sırayla döndürür; başlık metninin sonundaki boşluklar silinir. Örneğin '# Giriş\\nmetin\\n## Kurulum' "
     "için [(1, 'Giriş'), (2, 'Kurulum')] döner."),
    ("parsing", "def sure_ayristir(metin: str) -> int",
     "'2sa 15dk 10sn' biçiminde boşlukla ayrılmış saat (sa), dakika (dk) ve saniye (sn) parçalarından oluşan süreyi "
     "saniyeye çevirir; parçalar herhangi bir sırada ve herhangi biri eksik olabilir. Tanınmayan bir parça varsa "
     "ValueError fırlatır. Örneğin '1sa 30dk' için 5400, '45sn' için 45 döner."),
    # validation
    ("validation", "def tc_kimlik_gecerli_mi(no: str) -> bool",
     "T.C. kimlik numarası doğrular: 11 rakamdan oluşmalı ve ilk rakam 0 olmamalıdır. d1..d11 rakamlar olmak üzere "
     "10'uncu rakam ((d1 + d3 + d5 + d7 + d9) * 7 - (d2 + d4 + d6 + d8)) % 10 değerine (Python'daki % işleciyle), 11'inci "
     "rakam (d1 + d2 + ... + d10) % 10 değerine eşit olmalıdır. Örneğin '10000000146' için True, '10000000145' için "
     "False döner."),
    ("validation", "def iban_gecerli_mi(iban: str) -> bool",
     "Türk IBAN'ını doğrular: boşluklar silinir, harfler büyütülür; 'TR' ile başlamalı, toplam 26 karakter olmalı ve "
     "TR'den sonra yalnızca rakam gelmelidir. Sonra ilk dört karakter sona taşınır, her harf sayıya çevrilir (A=10, "
     "B=11, ..., Z=35) ve oluşan sayının 97'ye bölümünden kalan 1 ise True döner. Örneğin "
     "'TR33 0006 1005 1978 6457 8413 26' için True döner."),
    ("validation", "def cep_telefonu_duzenle(no: str) -> str | None",
     "Türkiye cep telefonu numarasını '+905XXXXXXXXX' biçimine getirir: boşluk, tire ve parantezler silinir; '+90', "
     "'90' ya da '0' öneki atılır; kalan kısım 5 ile başlayan 10 rakam değilse None döner. Örneğin '0532 123 45 67', "
     "'(0532) 123-45-67' ve '5321234567' için '+905321234567' döner."),
    ("validation", "def eposta_gecerli_mi(adres: str) -> bool",
     "Basit e-posta kontrolü yapar: tam bir '@' olmalı; '@' öncesi boş olmamalı ve yalnızca harf, rakam, '.', '_' ya da "
     "'-' içermelidir; '@' sonrası noktayla ayrılmış en az iki boş olmayan parçadan oluşmalı, parçalar yalnızca harf, "
     "rakam ya da '-' içermeli ve son parça en az iki harften oluşmalıdır. Örneğin 'ali.veli@ornek.com.tr' için True, "
     "'ali@com' için False döner."),
    ("validation", "def plaka_gecerli_mi(plaka: str) -> bool",
     "Basit kurala göre Türk plakası doğrular: tek boşlukla ayrılmış üç parça olmalıdır; ilk parça 01 ile 81 arası iki "
     "basamaklı il kodu, ikinci parça 1 ile 3 arası büyük İngilizce harf (A-Z), üçüncü parça 2 ile 4 basamaklı sayıdır. "
     "Örneğin '34 ABC 123' için True, '82 A 12' için False, '06 abc 12' için False döner."),
    ("validation", "def posta_kodu_gecerli_mi(kod: str) -> bool",
     "Türk posta kodu 5 rakamdan oluşur ve ilk iki rakamı 01 ile 81 arasında bir il kodudur; buna uyan kodlar için True "
     "döner. Örneğin '06100' için True, '90000' ve '6100' için False döner."),
    ("validation", "def sifre_guclu_mu(sifre: str) -> bool",
     "Şifre en az 8 karakterliyse ve en az bir büyük harf, bir küçük harf, bir rakam ve '!@#$%^&*.-_' karakterlerinden "
     "biri içeriyorsa True döndürür. Örneğin 'Guclu.Sifre1' için True, 'zayifsifre' için False döner."),
    ("validation", "def luhn_gecerli_mi(no: str) -> bool",
     "Kart numarasını Luhn algoritmasıyla doğrular: boşluklar silinir; kalan kısım 12 ile 19 rakam arasında değilse ya "
     "da rakam dışı karakter içeriyorsa False döner. Sağdan ikinci rakamdan başlayarak her ikinci rakam iki katına "
     "çıkarılır, 9'dan büyükse 9 çıkarılır; bütün rakamların toplamı 10'a tam bölünüyorsa True döner. Örneğin "
     "'4539 1488 0343 6467' için True döner."),
    ("validation", "def isbn10_gecerli_mi(isbn: str) -> bool",
     "ISBN-10 doğrular: tireler silinir; kalan 10 karakterin ilk dokuzu rakam, sonuncusu rakam ya da 'X' (10 değeri) "
     "olmalıdır. Rakamlar soldan 10, 9, ..., 1 ağırlıklarıyla çarpılıp toplanır; toplam 11'e bölünüyorsa True döner. "
     "Örneğin '0-306-40615-2' için True döner."),
    ("validation", "def ipv4_gecerli_mi(adres: str) -> bool",
     "Noktayla ayrılmış dört parçadan oluşan IPv4 adresini doğrular: her parça 0 ile 255 arası bir sayı olmalı ve '0' "
     "dışında başında sıfır olmamalıdır. Örneğin '192.168.1.1' için True, '256.1.1.1', '1.2.3' ve '01.2.3.4' için "
     "False döner."),
    ("validation", "def tarih_gecerli_mi(metin: str) -> bool",
     "'GG.AA.YYYY' biçiminde gerçek bir takvim tarihi yazılmışsa True döndürür; gün ve ay iki, yıl dört basamaklı "
     "olmalıdır. Örneğin '29.02.2024' için True, '29.02.2023' ve '1.2.2024' için False döner."),
    ("validation", "def kullanici_adi_gecerli_mi(ad: str) -> bool",
     "Kullanıcı adı 3 ile 16 karakter arasıysa, yalnızca İngilizce harf, rakam ve '_' içeriyorsa ve bir harfle "
     "başlıyorsa True döndürür. Örneğin 'ali_34' için True, '3ali' ve 'al' için False döner."),
    ("validation", "def renk_kodu_gecerli_mi(kod: str) -> bool",
     "Metin '#' ve ardından tam 3 ya da 6 onaltılık rakamdan (0-9, a-f, A-F) oluşuyorsa True döndürür. Örneğin "
     "'#fff' ve '#1A2b3C' için True, '#ffff' ve 'fff' için False döner."),
    ("validation", "def saat_gecerli_mi(metin: str) -> bool",
     "Metin 'SS:DD' biçiminde, iki basamaklı saat (00-23) ve iki basamaklı dakikadan (00-59) oluşuyorsa True "
     "döndürür. Örneğin '09:05' ve '23:59' için True, '24:00' ve '9:05' için False döner."),
    ("validation", "def tc_kontrol_haneleri(ilk_dokuz: str) -> str",
     "T.C. kimlik numarasının ilk dokuz rakamından son iki kontrol rakamını hesaplayıp iki karakterlik metin olarak "
     "döndürür: 10'uncu rakam ((d1 + d3 + d5 + d7 + d9) * 7 - (d2 + d4 + d6 + d8)) % 10 (Python'daki % işleciyle), "
     "11'inci rakam ilk on rakamın toplamının % 10 değeridir. Örneğin '100000001' için '46' döner."),
    # recursion
    ("recursion", "def faktoriyel(n: int) -> int",
     "n! değerini özyinelemeli olarak hesaplar; 0! = 1'dir; n negatifse ValueError fırlatır. Örneğin 5 için 120 döner."),
    ("recursion", "def derin_duzlestir(liste: list) -> list",
     "Her derinlikte iç içe olabilen listeyi özyinelemeyle tek düzeyli listeye açar; elemanların sırası korunur. "
     "Örneğin [1, [2, [3, [4]]], 5] için [1, 2, 3, 4, 5] döner."),
    ("recursion", "def hanoi(n: int, kaynak: str = 'A', hedef: str = 'C', ara: str = 'B') -> list[tuple[str, str]]",
     "n diskli Hanoi kulesi bulmacasını özyinelemeyle çözer ve hamleleri (nereden, nereye) demetleri olarak sırayla "
     "döndürür; n 0 ise [] döner. Örneğin 2 için [('A', 'B'), ('A', 'C'), ('B', 'C')] döner."),
    ("recursion", "def permutasyonlar(metin: str) -> list[str]",
     "Metnin harflerinin bütün farklı sıralanışlarını tekrarsız ve sıralı bir liste olarak döndürür. Örneğin 'aba' için "
     "['aab', 'aba', 'baa'], '' için [''] döner."),
    ("recursion", "def alt_kumeler(liste: list[int]) -> list[list[int]]",
     "Birbirinden farklı tam sayılardan oluşan listenin bütün alt kümelerini döndürür; her alt kümenin elemanları "
     "listedeki sırayla durur ve sonuç sorted() ile sıralanmış olur. Örneğin [1, 2] için [[], [1], [1, 2], [2]] döner."),
    ("recursion", "def ic_ice_toplam(liste: list) -> int",
     "İç içe listelerdeki bütün sayıların toplamını özyinelemeyle döndürür. Örneğin [1, [2, 3], [[4]], []] için 10 döner."),
    ("recursion", "def liste_derinligi(liste: list) -> int",
     "İç içe bir listenin en büyük derinliğini döndürür: düz bir liste (boş liste dahil) 1 derinliğindedir, her iç "
     "liste bir düzey ekler. Örneğin [1, [2, [3]]] için 3, [] için 1 döner."),
    ("recursion", "def us_al(taban: int, us: int) -> int",
     "Negatif olmayan us için taban üzeri us değerini özyinelemeli hızlı üs alma ile (us çiftse yarısının karesi) "
     "hesaplar. Örneğin (2, 10) için 1024, (5, 0) için 1 döner."),
    ("recursion", "def ozyinelemeli_palindrom(metin: str) -> bool",
     "Metin tersinden okunduğunda karakter karakter aynıysa True döndürür; kontrol özyinelemeyle yapılır, büyük küçük "
     "harf farkı önemlidir. Örneğin 'kayak' için True, 'Kayak' için False, '' için True döner."),
    ("recursion", "def ikili_ara_ozyinelemeli(sirali: list[int], hedef: int) -> int",
     "Artan sırada ve tekrarsız bir listede hedefin indeksini özyinelemeli ikili aramayla bulur; yoksa -1 döner. "
     "Örneğin ([1, 3, 5, 7], 5) için 2 döner."),
    ("recursion", "def ozyinelemeli_basamak_topla(n: int) -> int",
     "Negatif olmayan n'nin basamakları toplamını özyinelemeyle hesaplar. Örneğin 9875 için 29, 0 için 0 döner."),
    ("recursion", "def sozluk_derinligi(d) -> int",
     "Sözlük olmayan bir değer için 0, sözlük için 1 artı değerlerinin en büyük derinliğini döndürür; boş sözlük 1 "
     "derinliğindedir. Örneğin {'a': {'b': {}}, 'c': 1} için 3, 5 için 0 döner."),
    ("recursion", "def parantez_uret(n: int) -> list[str]",
     "n çift parantezle yazılabilecek bütün dengeli parantez dizilerini sıralı bir liste olarak döndürür. Örneğin 2 "
     "için ['(())', '()()'], 0 için [''] döner."),
    ("recursion", "def merdiven_yollari(n: int) -> int",
     "Her adımda 1 ya da 2 basamak çıkılarak n basamaklı merdivenin kaç farklı yoldan çıkılabileceğini döndürür; n 0 "
     "ise 1 döner. Örneğin 4 için 5 döner."),
    ("recursion", "def ters_cevir_ozyinelemeli(metin: str) -> str",
     "Metni özyinelemeyle tersine çevirir. Örneğin 'kalem' için 'melak', '' için '' döner."),
    ("recursion", "def klasor_boyutu(agac: dict) -> int",
     "Klasör ağacı sözlüğünde anahtar dosya ya da klasör adıdır; değer tam sayıysa dosya boyutu, sözlükse alt "
     "klasördür. Bütün dosyaların toplam boyutunu özyinelemeyle döndürür. Örneğin {'a.txt': 10, 'b': {'c.txt': 5, "
     "'d': {}}} için 15 döner."),
    # classes
    ("classes", "class Yigin: ekle(self, oge), cikar(self), tepe(self), bos_mu(self) -> bool, __len__(self)",
     "Son giren ilk çıkar mantığıyla çalışan bir yığın sınıfı. ekle elemanı üste koyar; cikar üstteki elemanı çıkarıp "
     "döndürür; tepe üstteki elemanı çıkarmadan döndürür; yığın boşken cikar ve tepe IndexError fırlatır; bos_mu yığın "
     "boşsa True döner; len() eleman sayısını verir."),
    ("classes", "class Kuyruk: ekle(self, oge), cikar(self), bos_mu(self) -> bool, __len__(self)",
     "İlk giren ilk çıkar mantığıyla çalışan bir kuyruk sınıfı. ekle elemanı sona koyar; cikar baştaki elemanı çıkarıp "
     "döndürür, kuyruk boşsa IndexError fırlatır; bos_mu kuyruk boşsa True döner; len() eleman sayısını verir."),
    ("classes", "class BankaHesabi: __init__(self, sahip, bakiye=0), yatir(self, tutar), cek(self, tutar), bakiye_getir(self)",
     "Basit banka hesabı. Yapıcı sahibin adını ve başlangıç bakiyesini (varsayılan 0) alır. yatir bakiyeyi artırır, "
     "cek azaltır; tutar 0 ya da negatifse ikisi de ValueError fırlatır; cek bakiyeden büyük bir tutarda da ValueError "
     "fırlatır ve bakiye değişmez. bakiye_getir güncel bakiyeyi döndürür."),
    ("classes", "class Sayac: __init__(self, baslangic=0), arttir(self, adim=1), azalt(self, adim=1), sifirla(self), deger(self)",
     "Bir sayaç sınıfı. Yapıcı başlangıç değerini alır (varsayılan 0). arttir değeri adim kadar artırır, azalt adim "
     "kadar azaltır ama değer 0'ın altına inmez (inecekse 0 olur). sifirla değeri 0 yapar. deger güncel değeri döndürür."),
    ("classes", "class Dikdortgen: __init__(self, en, boy), alan(self), cevre(self), kare_mi(self) -> bool",
     "Dikdörtgen sınıfı. Yapıcı en ve boyu alır; ikisinden biri 0 ya da negatifse ValueError fırlatır. alan en * boy, "
     "cevre 2 * (en + boy) döndürür; kare_mi en ve boy eşitse True döner."),
    ("classes", "class Sepet: ekle(self, urun, fiyat, adet=1), cikar(self, urun), toplam(self), urun_sayisi(self)",
     "Alışveriş sepeti. ekle ürünü verilen fiyat ve adetle ekler; ürün zaten varsa adedi artar ve ilk fiyat korunur. "
     "cikar ürünü tümüyle siler, ürün yoksa KeyError fırlatır. toplam fiyat * adet toplamını 2 basamağa yuvarlanmış "
     "döndürür; urun_sayisi bütün ürünlerin adetleri toplamını döndürür."),
    ("classes", "class Kutuphane: kitap_ekle(self, ad), odunc_ver(self, ad) -> bool, iade_al(self, ad) -> bool, mevcut_kitaplar(self)",
     "Küçük bir kütüphane. kitap_ekle kitabı rafa ekler. odunc_ver kitap raftaysa raftan alıp True, değilse False "
     "döndürür. iade_al kitap ödünçteyse rafa geri koyup True, değilse False döndürür. mevcut_kitaplar raftaki "
     "kitapları sıralı bir liste olarak döndürür. Her kitaptan tek kopya vardır."),
    ("classes", "class Kesir: __init__(self, pay, payda), __add__(self, diger), __eq__(self, diger), __str__(self)",
     "Sadeleşmiş tutulan kesir sınıfı. Yapıcı payda 0 ise ZeroDivisionError fırlatır; kesir en sade haliyle saklanır ve "
     "eksi işaret paya taşınır. + iki kesrin sade toplamını yeni Kesir olarak döndürür; == sade halleri aynıysa True "
     "döner; str() 'pay/payda' biçiminde yazar. Örneğin str(Kesir(2, -4)) '-1/2' olur."),
    ("classes", "class Nokta: __init__(self, x, y), uzaklik(self, diger), __eq__(self, diger), __repr__(self)",
     "Düzlemde bir nokta. uzaklik iki nokta arasındaki Öklid uzaklığını döndürür; == koordinatlar aynıysa True döner; "
     "repr() 'Nokta(x, y)' biçiminde yazar, örneğin repr(Nokta(1, 2)) 'Nokta(1, 2)' olur."),
    ("classes", "class SicaklikKaydi: ekle(self, deger), ortalama(self), en_yuksek(self), en_dusuk(self)",
     "Sıcaklık ölçümlerini tutan sınıf. ekle bir ölçüm ekler; ortalama 1 basamağa yuvarlanmış ortalamayı, en_yuksek ve "
     "en_dusuk en büyük ve en küçük ölçümü döndürür; hiç ölçüm yoksa üçü de None döner."),
    ("classes", "class Rehber: ekle(self, ad, numara), ara(self, ad), sil(self, ad) -> bool, kisiler(self)",
     "Telefon rehberi. ekle kişiyi ekler ya da numarasını günceller. ara kişinin numarasını, kişi yoksa None döndürür. "
     "sil kişi varsa silip True, yoksa False döndürür. kisiler adları sıralı bir liste olarak döndürür."),
    ("classes", "class LRUOnbellek: __init__(self, kapasite), al(self, anahtar), koy(self, anahtar, deger)",
     "En uzun süredir kullanılmayanı atan önbellek. al anahtarın değerini döndürür ve onu en son kullanılan yapar; "
     "anahtar yoksa None döner. koy değeri yazar ve anahtarı en son kullanılan yapar; kapasite aşılırsa en uzun "
     "süredir kullanılmayan anahtar silinir."),
    ("classes", "class Vektor: __init__(self, x, y), __add__(self, diger), __sub__(self, diger), __mul__(self, k), uzunluk(self), __eq__(self, diger)",
     "İki boyutlu vektör. + ve - bileşen bileşen toplama ve çıkarma yapıp yeni Vektor döndürür; * bir sayıyla çarpar; "
     "uzunluk vektörün boyunu döndürür; == bileşenler eşitse True döner. Örneğin Vektor(3, 4).uzunluk() 5.0 olur."),
    ("classes", "class NotDefteri: not_ekle(self, ders, puan), ortalama(self), gecti_mi(self, esik=50) -> bool",
     "Bir öğrencinin notlarını tutan sınıf. not_ekle derse puan ekler; puan 0 ile 100 arasında değilse ValueError "
     "fırlatır; aynı derse yeni not eklenirse eskisinin yerine geçer. ortalama ders notlarının ortalamasını 2 basamağa "
     "yuvarlanmış döndürür, hiç not yoksa 0.0 döner. gecti_mi ortalama esik'e eşit ya da büyükse True döner."),
    ("classes", "class Envanter: ekle(self, ad, adet), cikar(self, ad, adet), adet(self, ad), cesit_sayisi(self)",
     "Depo envanteri. ekle ürünün adedini artırır. cikar adedi azaltır; yeterli adet yoksa ValueError fırlatır ve "
     "hiçbir şey değişmez; adedi 0'a inen ürün envanterden çıkar. adet ürünün adedini, ürün yoksa 0 döndürür. "
     "cesit_sayisi envanterdeki farklı ürün sayısını döndürür."),
    # sorting and searching
    ("sort_search", "def kabarcik_sirala(liste: list[int]) -> list[int]",
     "Listeyi kabarcık sıralaması algoritmasıyla küçükten büyüğe sıralanmış yeni bir liste olarak döndürür; sorted() ya "
     "da sort() kullanılmaz ve girdi listesi değiştirilmez."),
    ("sort_search", "def secmeli_sirala(liste: list[int]) -> list[int]",
     "Listeyi seçmeli sıralama algoritmasıyla küçükten büyüğe sıralanmış yeni bir liste olarak döndürür; sorted() ya da "
     "sort() kullanılmaz ve girdi listesi değiştirilmez."),
    ("sort_search", "def birlestirmeli_sirala(liste: list[int]) -> list[int]",
     "Listeyi birleştirmeli sıralama (merge sort) ile küçükten büyüğe sıralanmış yeni bir liste olarak döndürür; "
     "sorted() ya da sort() kullanılmaz."),
    ("sort_search", "def hizli_sirala(liste: list[int]) -> list[int]",
     "Listeyi hızlı sıralama (quicksort) mantığıyla küçükten büyüğe sıralanmış yeni bir liste olarak döndürür; sorted() "
     "ya da sort() kullanılmaz; tekrar eden elemanlar korunur."),
    ("sort_search", "def ikili_ara(sirali: list[int], hedef: int) -> int",
     "Artan sırada ve tekrarsız bir listede hedefin indeksini döngüyle ikili aramayla bulur; yoksa -1 döner. Örneğin "
     "([2, 4, 6, 8], 8) için 3, ([], 1) için -1 döner."),
    ("sort_search", "def ilk_buyuk_esit(sirali: list[int], x: int) -> int",
     "Artan sıralı listede x'ten büyük ya da ona eşit ilk elemanın indeksini döndürür; böyle bir eleman yoksa listenin "
     "uzunluğunu döndürür. Örneğin ([1, 3, 3, 5], 3) için 1, ([1, 2], 9) için 2 döner."),
    ("sort_search", "def sirali_birlestir(a: list[int], b: list[int]) -> list[int]",
     "Artan sıralı iki listeyi tek bir artan sıralı liste olarak birleştirir; tekrarlar korunur. Örneğin ([1, 4, 6], "
     "[2, 4]) için [1, 2, 4, 4, 6] döner."),
    ("sort_search", "def k_inci_kucuk(liste: list[int], k: int) -> int",
     "Listenin küçükten büyüğe sıralanmış halindeki k'ıncı elemanını (1'den başlayarak, tekrarlar sayılır) döndürür; k "
     "1'den küçük ya da listenin uzunluğundan büyükse ValueError fırlatır. Örneğin ([7, 2, 9, 2], 2) için 2 döner."),
    ("sort_search", "def ogrencileri_sirala(ogrenciler: list[tuple[str, int]]) -> list[tuple[str, int]]",
     "(ad, puan) demetlerini puana göre büyükten küçüğe, eşit puanlıları ada göre alfabetik (str karşılaştırması) "
     "sıralayıp yeni liste döndürür. Örneğin [('Can', 80), ('Ali', 90), ('Ece', 80)] için [('Ali', 90), ('Can', 80), "
     "('Ece', 80)] döner."),
    ("sort_search", "def soyada_gore_sirala(kisiler: list[str]) -> list[str]",
     "'Ad Soyad' biçimindeki adları (tek ad, tek soyad, ilk harfler büyük) önce soyada sonra ada göre Türk alfabesi "
     "sırasıyla (abcçdefgğhıijklmnoöprsştuüvyz, büyük küçük harf farkı gözetmeden) sıralar. Örneğin ['Ali Şen', "
     "'Ece Sarı', 'Can Çelik'] için ['Can Çelik', 'Ece Sarı', 'Ali Şen'] döner."),
    ("sort_search", "def tum_indeksler(liste: list, hedef) -> list[int]",
     "Listede hedefe eşit olan bütün elemanların indekslerini artan sırada döndürür. Örneğin ([1, 2, 1, 3], 1) için "
     "[0, 2] döner."),
    ("sort_search", "def ilk_tepe(liste: list[int]) -> int",
     "Komşularından hiçbirinden küçük olmayan ilk elemanın indeksini döndürür (ilk ve son eleman tek komşusuyla "
     "karşılaştırılır); liste boşsa -1 döner. Örneğin [1, 3, 2, 4] için 1, [5] için 0 döner."),
    ("sort_search", "def donmus_dizide_ara(dizi: list[int], hedef: int) -> int",
     "Tekrarsız, artan sıralı olup bir noktadan döndürülmüş dizide (örneğin [4, 5, 6, 1, 2, 3]) hedefin indeksini "
     "döndürür, yoksa -1 döner. Örneğin ([4, 5, 6, 1, 2, 3], 2) için 4 döner."),
    ("sort_search", "def sayarak_sirala(liste: list[int]) -> list[int]",
     "Negatif olmayan tam sayılardan oluşan listeyi sayma sıralamasıyla (counting sort) küçükten büyüğe sıralanmış yeni "
     "liste olarak döndürür; sorted() ya da sort() kullanılmaz. Örneğin [3, 0, 2, 3] için [0, 2, 3, 3] döner."),
    ("sort_search", "def uzunluga_gore_sirala(kelimeler: list[str]) -> list[str]",
     "Kelimeleri önce uzunluğa göre kısadan uzuna, eşit uzunluktakileri alfabetik (str karşılaştırması) sıralar. "
     "Örneğin ['armut', 'ev', 'elma', 'at'] için ['at', 'ev', 'elma', 'armut'] döner."),
    ("sort_search", "def en_yakin_deger(sirali: list[int], x: int) -> int | None",
     "Artan sıralı listede x'e en yakın değeri döndürür; iki değer eşit uzaklıktaysa küçük olanı seçer; liste boşsa "
     "None döner. Örneğin ([1, 4, 7], 5) için 4, ([1, 3], 2) için 1 döner."),
    # small algorithms
    ("algorithms", "def fizzbuzz(n: int) -> list[str]",
     "1'den n'ye kadar her sayı için bir metin üretir: 15'e bölünenler için 'FizzBuzz', yalnızca 3'e bölünenler için "
     "'Fizz', yalnızca 5'e bölünenler için 'Buzz', diğerleri için sayının kendisi metin olarak. Örneğin 5 için ['1', "
     "'2', 'Fizz', '4', 'Buzz'] döner."),
    ("algorithms", "def iki_toplam(sayilar: list[int], hedef: int) -> tuple[int, int] | None",
     "Toplamı hedef olan iki farklı konumdaki sayının indekslerini (i, j), i < j olarak döndürür; birden çok çift varsa "
     "j'si en küçük olanı, onlar arasında da i'si en küçük olanı seçer; çift yoksa None döner. Örneğin ([2, 7, 11, 15], "
     "9) için (0, 1) döner."),
    ("algorithms", "def en_buyuk_alt_dizi_toplami(sayilar: list[int]) -> int",
     "Boş olmayan listede art arda gelen elemanlardan oluşan, boş olmayan bir dilimin alabileceği en büyük toplamı "
     "döndürür. Örneğin [-2, 1, -3, 4, -1, 2, 1, -5, 4] için 6, [-3, -1] için -1 döner."),
    ("algorithms", "def en_az_bozuk_para(tutar: int, bozukluklar: list[int]) -> int",
     "Her bozukluktan sınırsız sayıda kullanarak tutarı oluşturmak için gereken en az bozuk para sayısını döndürür; "
     "mümkün değilse -1, tutar 0 ise 0 döner. Örneğin (11, [1, 2, 5]) için 3, (3, [2]) için -1 döner."),
    ("algorithms", "def levenshtein(a: str, b: str) -> int",
     "İki metin arasındaki düzenleme uzaklığını (bir karakter ekleme, silme ya da değiştirme işlemlerinin en az sayısı) "
     "döndürür. Örneğin ('kitap', 'kitabı') için 2, ('', 'abc') için 3 döner."),
    ("algorithms", "def ortak_alt_dizi_uzunlugu(a: str, b: str) -> int",
     "İki metnin en uzun ortak alt dizisinin (karakterlerin sırası korunur ama art arda olmaları gerekmez) uzunluğunu "
     "döndürür. Örneğin ('abcde', 'ace') için 3 döner."),
    ("algorithms", "def eratosthenes(n: int) -> list[int]",
     "Eratosthenes kalburuyla n'ye kadar (n dahil) bütün asal sayıları küçükten büyüğe döndürür; n 2'den küçükse [] "
     "döner. Örneğin 10 için [2, 3, 5, 7] döner."),
    ("algorithms", "def ada_say(harita: list[str]) -> int",
     "'1' karanın, '0' suyun olduğu eşit uzunlukta satırlardan oluşan haritada yatay ya da dikey komşuluklarla birbirine "
     "bağlı kara parçalarının (adaların) sayısını döndürür. Örneğin ['110', '010', '001'] için 2 döner."),
    ("algorithms", "def en_kisa_yol(graf: dict[str, list[str]], bas: str, bit: str) -> list[str] | None",
     "Komşuluk listesiyle verilen yönlü grafta bas'tan bit'e en az kenarlı yolu düğüm listesi olarak döndürür; eşit "
     "uzunluktaki yollardan komşu listelerindeki sıraya göre genişlik öncelikli aramada önce bulunanı seçer; yol yoksa "
     "None, bas ile bit aynıysa [bas] döner. Örneğin ({'A': ['B', 'C'], 'B': ['D'], 'C': ['D']}, 'A', 'D') için "
     "['A', 'B', 'D'] döner."),
    ("algorithms", "def topolojik_sirala(graf: dict[str, list[str]]) -> list[str] | None",
     "Anahtarları ve komşu listelerindeki bütün düğümleri içeren yönlü grafta (u -> v, u'nun v'den önce gelmesi "
     "demektir) topolojik sıralama döndürür; her adımda önünde bekleyen düğümü kalmamış düğümlerden alfabetik olarak "
     "en küçüğü seçilir; döngü varsa None döner. Örneğin {'b': ['a'], 'c': []} için ['b', 'a', 'c'] döner."),
    ("algorithms", "def araliklari_birlestir(araliklar: list[tuple[int, int]]) -> list[tuple[int, int]]",
     "(baş, son) aralıklarından üst üste binen ya da uç uca değenleri birleştirir ve başa göre sıralı döndürür. "
     "Örneğin [(1, 3), (8, 10), (2, 6), (6, 7)] için [(1, 7), (8, 10)] döner."),
    ("algorithms", "def pascal_ucgeni(n: int) -> list[list[int]]",
     "Pascal üçgeninin ilk n satırını döndürür; n 0 ise [] döner. Örneğin 4 için [[1], [1, 1], [1, 2, 1], "
     "[1, 3, 3, 1]] döner."),
    ("algorithms", "def spiral_oku(matris: list[list[int]]) -> list[int]",
     "Dikdörtgen bir matrisin elemanlarını sol üstten başlayıp saat yönünde içe doğru sarmal sırayla döndürür; boş "
     "matris için [] döner. Örneğin [[1, 2, 3], [4, 5, 6], [7, 8, 9]] için [1, 2, 3, 6, 9, 8, 7, 4, 5] döner."),
    ("algorithms", "def sirt_cantasi(agirliklar: list[int], degerler: list[int], kapasite: int) -> int",
     "Her eşyadan en fazla bir tane alınabilen sırt çantası probleminde kapasiteyi aşmadan elde edilebilecek en büyük "
     "toplam değeri döndürür. Örneğin ([1, 3, 4], [15, 20, 30], 4) için 35 döner."),
    ("algorithms", "def bozuk_para_yollari(tutar: int, bozukluklar: list[int]) -> int",
     "Sınırsız sayıda bozuklukla tutarın kaç farklı biçimde oluşturulabileceğini (sıra önemsiz) döndürür; tutar 0 ise "
     "1 döner. Örneğin (5, [1, 2, 5]) için 4 döner."),
    ("algorithms", "def tekrarsiz_en_uzun(metin: str) -> int",
     "Metnin içinde hiçbir karakteri tekrar etmeyen, art arda karakterlerden oluşan en uzun parçanın uzunluğunu "
     "döndürür. Örneğin 'abcabcbb' için 3, '' için 0 döner."),
    ("algorithms", "def collatz_adim(n: int) -> int",
     "Pozitif n için Collatz kuralını (çiftse ikiye böl, tekse 3n + 1) uygulayarak 1'e ulaşana kadar gereken adım "
     "sayısını döndürür. Örneğin 1 için 0, 6 için 8 döner."),
    ("algorithms", "def sudoku_gecerli_mi(tahta: list[list[int]]) -> bool",
     "9x9 sudoku tahtasında 0 boş hücredir; dolu hücrelerde hiçbir satırda, sütunda ya da 3x3 kutuda aynı rakam iki kez "
     "geçmiyorsa True döndürür (tahtanın çözülebilir olması gerekmez)."),
    ("algorithms", "def run_length_listesi(liste: list) -> list[tuple]",
     "Listede art arda tekrar eden elemanları (eleman, tekrar sayısı) demetleri olarak döndürür. Örneğin "
     "[1, 1, 2, 3, 3, 3] için [(1, 2), (2, 1), (3, 3)], [] için [] döner."),
    # regex
    ("regex", "def telefonlari_bul(metin: str) -> list[str]",
     "Metindeki '05XX XXX XX XX' biçiminde (0 ve 5 ile başlayan, boşluklarla 4, 3, 2, 2 haneli gruplara ayrılmış) "
     "telefon numaralarını yazıldıkları gibi ve sırayla döndürür. Örneğin 'Ara: 0532 123 45 67 ya da 0212 123 45 67' "
     "için ['0532 123 45 67'] döner."),
    ("regex", "def epostalari_bul(metin: str) -> list[str]",
     "Metindeki e-posta adreslerini sırayla döndürür: kullanıcı kısmı İngilizce harf, rakam, '.', '_', '+' ya da '-' "
     "karakterlerinden oluşur; '@' işaretinden sonra harf, rakam ya da '-' içeren ve noktayla ayrılmış en az iki parça "
     "gelir. Örneğin 'Bana ali@ornek.com ya da destek@site.com.tr adresinden yaz.' için ['ali@ornek.com', "
     "'destek@site.com.tr'] döner."),
    ("regex", "def tarihleri_bul(metin: str) -> list[str]",
     "Metindeki 'GG.AA.YYYY' biçimindeki (iki rakam, nokta, iki rakam, nokta, dört rakam) tarihleri yazıldıkları gibi "
     "sırayla döndürür; tarihin gerçek olup olmadığı kontrol edilmez. Örneğin '01.02.2024 ile 15.03.2024 arası' için "
     "['01.02.2024', '15.03.2024'] döner."),
    ("regex", "def sayilari_cek(metin: str) -> list[float]",
     "Metindeki sayıları sırayla float olarak döndürür: tam sayılar ve noktalı ondalıklar alınır, başlarında '-' "
     "olabilir. Örneğin 'Sıcaklık -3.5, nem 40 ve rüzgâr 12.25' için [-3.5, 40.0, 12.25] döner."),
    ("regex", "def etiketleri_bul(metin: str) -> list[str]",
     "Metindeki '#' ile başlayan etiketleri '#' olmadan sırayla döndürür; etiket '#' işaretinden sonra gelen harf "
     "(Türkçe harfler dahil), rakam ve '_' karakterlerinden oluşur. Örneğin 'Bugün #güneşli bir gün #tatil_2024' için "
     "['güneşli', 'tatil_2024'] döner."),
    ("regex", "def html_etiketlerini_sil(metin: str) -> str",
     "Metindeki '<' ile başlayıp ilk '>' ile biten bütün etiketleri siler, kalan metni döndürür. Örneğin "
     "'<p>Merhaba <b>dünya</b></p>' için 'Merhaba dünya' döner."),
    ("regex", "def art_arda_tekrarlar(metin: str) -> list[str]",
     "Metinde boşlukla ayrılıp art arda iki kez yazılmış kelimeleri bulur ve her tekrar için kelimeyi bir kez, metindeki "
     "sırayla döndürür; büyük küçük harf farkı önemlidir. Örneğin 'bu bu bir deneme deneme yazısı' için ['bu', "
     "'deneme'] döner."),
    ("regex", "def iban_maskele(metin: str) -> str",
     "Metinde geçen ve 'TR' ile başlayıp ardından 24 rakam gelen boşluksuz IBAN'ların son dört hanesi dışındaki bütün "
     "karakterlerini '*' ile değiştirir; metnin geri kalanı aynen kalır. Örneğin 'IBAN: TR330006100519786457841326' "
     "için 'IBAN: ' ve ardından 22 yıldız ile '1326' döner."),
    ("regex", "def kelime_degistir(metin: str, eski: str, yeni: str) -> str",
     "Metinde eski kelimesinin yalnızca tam kelime olarak geçtiği yerleri yeni ile değiştirir; büyük küçük harf farkı "
     "önemlidir, eski içinde özel karakter olabilir. Örneğin ('kar karlı kar', 'kar', 'yağmur') için 'yağmur karlı "
     "yağmur' döner."),
    ("regex", "def alan_adi(adres: str) -> str | None",
     "'http://' ya da 'https://' ile başlayan bir adresten alan adını döndürür; başındaki 'www.' atılır, alan adı "
     "'/', ':', '?' ya da metin sonuna kadar sürer; adres bu biçimde değilse None döner. Örneğin "
     "'https://www.ornek.com.tr/sayfa?id=3' için 'ornek.com.tr' döner."),
    ("regex", "def tarih_bicimi_cevir(metin: str) -> str",
     "Metindeki 'YYYY-AA-GG' biçimindeki bütün tarihleri 'GG.AA.YYYY' biçimine çevirir, metnin geri kalanı aynen kalır. "
     "Örneğin 'Toplantı 2024-03-05 günü' için 'Toplantı 05.03.2024 günü' döner."),
    ("regex", "def plakalari_bul(metin: str) -> list[str]",
     "Metindeki 'NN HHH NNNN' biçimindeki plakaları (iki rakam, boşluk, 1 ile 3 büyük İngilizce harf, boşluk, 2 ile 4 "
     "rakam) yazıldıkları gibi sırayla döndürür; il kodu kontrol edilmez. Örneğin 'Araç 34 ABC 123 ve 06 B 4567' için "
     "['34 ABC 123', '06 B 4567'] döner."),
    ("regex", "def cumle_say(metin: str) -> int",
     "Metindeki cümle sayısını döndürür: art arda gelen bir ya da daha çok '.', '!' ya da '?' bir cümlenin sonudur; "
     "sonda noktalama olmadan kalan boş olmayan metin de bir cümle sayılır. Örneğin 'Geldim. Gördüm!! Peki ya sen?' "
     "için 3, 'Merhaba' için 1, '' için 0 döner."),
    ("regex", "def buyuk_harfli_kelimeler(metin: str) -> list[str]",
     "Metinde büyük harfle (Türkçe Ç, Ğ, İ, Ö, Ş, Ü dahil) başlayan kelimeleri sırayla döndürür; kelime harflerden "
     "oluşur. Örneğin 'Dün İzmir ve Çanakkale gezildi' için ['Dün', 'İzmir', 'Çanakkale'] döner."),
]
LOOP_CATS = {"str_tr", "strings", "lists", "dicts", "numbers"}


def sig_info(sig):
    """{"kind": "def"/"class", "name", "params" (function), "ndef" (number of defaults), "methods" (class)}."""
    if sig.startswith("class "):
        return {"kind": "class", "name": re.match(r"class (\w+)", sig).group(1),
                "methods": re.findall(r"(\w+)\(self", sig)}
    fn = ast.parse(sig + ":\n    pass").body[0]
    return {"kind": "def", "name": fn.name, "params": [a.arg for a in fn.args.args], "ndef": len(fn.args.defaults)}


INFO = [sig_info(s[1]) for s in SEEDS]

# ---------------------------------------------------------------- plan tables
KINDS = [("write", 45), ("fix", 20), ("explain", 10), ("feature", 10), ("tests", 8), ("refactor", 7)]
FOLLOW_P = 0.25
# bug key: (what the teacher plants, categories it fits or None for all)
BUGS = {
    "off_by_one": ("bir döngü sınırında ya da indekste bir eksik veya bir fazla hatası", None),
    "comparison": ("yanlış bir karşılaştırma işleci (örneğin < yerine <= ya da tersi)", None),
    "edge_case": ("boş girişin ya da bir sınır durumunun yanlış ele alınması", None),
    "init_value": ("yanlış bir başlangıç değeri (örneğin toplam için 0 yerine 1 ya da en büyük değer için 0)", None),
    "early_return": ("döngü içinde gereğinden erken dönen bir return", None),
    "wrong_var": ("bir yerde yanlış değişkenin ya da yanlış indeksin kullanılması", None),
    "tr_case": ("Türkçe harflerde doğrudan str.upper() ya da str.lower() kullanılması yüzünden i/İ ve ı/I dönüşümünün "
                "yanlış olması", {"str_tr"}),
}
# follow-up change key: what the user asks for in the second turn (each keeps the behaviour, so the kept tests apply)
CHANGES = {
    "hints": "Koda tür ipuçları (type hints) ve kısa bir docstring eklenmesini istiyor.",
    "comments": "Kodun adımlarını anlatan Türkçe yorum satırları eklenmesini istiyor.",
    "shorter": "Kodun daha kısa ve sade yazılmasını istiyor; davranışı aynı kalsın.",
    "comprehension": "Döngüyle yazılan kısmın list comprehension ile yazılmasını istiyor.",
    "iterative": "Özyinelemeli çözüm yerine döngüyle çalışan bir çözüm istiyor.",
    "errors": "Geçersiz girişlerde (yanlış türde ya da anlamsız bir değer gelirse) açıklayıcı bir mesajla ValueError "
              "fırlatılmasını istiyor; geçerli girişlerde davranış aynı kalsın.",
    "explain_part": "Koddaki bir satırı ya da kısmı anlamadığını söyleyip o kısmın ne işe yaradığını soruyor.",
}


def _wchoice(r, pairs):
    return r.choices([p[0] for p in pairs], weights=[p[1] for p in pairs])[0]


def spec(k, i):
    r = random.Random(f"{VERSION}-{k}-{i}")
    seed = r.randrange(len(SEEDS))
    cat, info = SEEDS[seed][0], INFO[seed]
    kind = _wchoice(r, KINDS)
    style = r.choice(sorted(C.STYLES))
    opening = _wchoice(r, C.OPEN_W)
    bug = variant = None
    if kind == "fix":
        bug = r.choice([b for b, (_, cats) in BUGS.items() if cats is None or cat in cats])
    if kind == "refactor":
        variant = "comprehension" if (cat in LOOP_CATS and info["kind"] == "def" and r.random() < 0.4) else "hints_doc"
    follow = kind in ("write", "fix") and r.random() < FOLLOW_P
    changes = r.sample(sorted(CHANGES), len(CHANGES)) if follow else []
    return {"id": f"{VERSION}-{k:05d}-{i:04d}", "seed": seed, "kind": kind, "style": style, "open": opening,
            "bug": bug, "variant": variant, "followup": follow, "changes": changes}


# ---------------------------------------------------------------- sandbox
ALLOWED_MODULES = ("math", "re", "datetime", "json", "csv", "io", "collections", "itertools", "functools", "string",
                   "random", "statistics", "decimal", "fractions", "typing", "dataclasses", "unicodedata", "textwrap",
                   "heapq", "bisect", "operator", "enum", "copy")
ALLOWED_SET = frozenset(ALLOWED_MODULES) | {"__future__"}
FORBIDDEN_NAMES = frozenset({"open", "exec", "eval", "__import__", "compile", "input", "globals", "locals", "vars",
                             "breakpoint", "exit", "quit", "help", "os", "sys", "subprocess", "socket", "shutil",
                             "pathlib", "importlib", "ctypes", "builtins", "__builtins__", "__loader__", "__spec__"})
FORBIDDEN_ATTRS = frozenset({"__subclasses__", "__bases__", "__base__", "__mro__", "__globals__", "__builtins__",
                             "__code__", "__closure__", "__getattribute__", "__reduce__", "__reduce_ex__",
                             "__import__", "__loader__", "__spec__", "f_globals", "f_locals", "f_back", "f_builtins",
                             "gi_frame", "gi_code", "cr_frame", "ag_frame", "tb_frame", "co_code", "sys", "os",
                             "modules", "_os", "_sys", "system", "popen", "builtins"})
GUARDED_CALLS = frozenset({"getattr", "setattr", "delattr"})  # allowed only with a constant public attribute name
# (resource name, soft, hard); anything the platform does not offer or refuses is skipped
RLIMITS = [("RLIMIT_CPU", 5, 6), ("RLIMIT_AS", 512 * 2 ** 20, 512 * 2 ** 20), ("RLIMIT_DATA", 512 * 2 ** 20, 512 * 2 ** 20),
           ("RLIMIT_CORE", 0, 0), ("RLIMIT_FSIZE", 2 ** 20, 2 ** 20), ("RLIMIT_NPROC", 16, 16), ("RLIMIT_NOFILE", 64, 64)]
_RL = [(getattr(resource, n), s, h) for n, s, h in RLIMITS if resource is not None and hasattr(resource, n)]
TIMEOUT = 5.0                          # wall seconds for the whole child
LOAD_LIMIT, TEST_LIMIT, BLOCK_LIMIT = 1.5, 0.5, 3.0
BLOCKED_EVENTS = ("subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
                  "os.kill", "os.killpg", "os.remove", "os.unlink", "os.rename", "os.replace", "os.rmdir", "os.mkdir",
                  "os.chdir", "os.chmod", "os.chown", "os.link", "os.symlink", "os.truncate", "os.putenv",
                  "os.unsetenv", "os.listdir", "os.scandir", "os.utime", "socket.", "shutil.", "ctypes.", "pty.",
                  "webbrowser.", "urllib.", "http.", "ftplib.", "smtplib.", "glob.", "tempfile.", "sqlite3.")
MARK = "@@CODEBOX@@"
_BOX = threading.BoundedSemaphore(16)   # at most 16 child interpreters at once across the 128 worker threads

# The child: read the job, preload the allowed modules, swallow the program's output, arm a per-test alarm and an
# audit hook (read-only opens inside the standard library and imports of allowed modules pass; file writes, other
# opens, processes, sockets and file-system changes raise), run the code and each test, print one result line.
HARNESS = r'''
import io, json, os, signal, sys
job = json.load(open("job.json", encoding="utf-8"))
for m in job["preload"]:
    try:
        __import__(m)
    except Exception:
        pass
STD = os.path.dirname(os.__file__)
WRITE = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
ALLOWED = set(job["allowed"])
BLOCK = tuple(job["events"])
out = sys.stdout
class Sink(io.TextIOBase):
    def write(self, s):
        return len(s)
sys.stdout = sys.stderr = Sink()
class Alarm(BaseException):
    pass
def ring(*a):
    raise Alarm()
signal.signal(signal.SIGALRM, ring)
def hook(ev, args):
    if ev == "open":
        p, mode, flags = (tuple(args) + (None, None, 0))[:3]
        if mode is None:
            ro = not (flags or 0) & WRITE
        else:
            ro = not any(c in str(mode) for c in "wax+")
        if isinstance(p, str) and p.startswith(STD) and ro:
            return
        raise PermissionError("sandbox: open")
    if ev == "import":
        root = str(args[0]).split(".")[0]
        if root in ALLOWED or root.startswith("_") or root == "encodings":
            return
        raise PermissionError("sandbox: import " + root)
    if ev.startswith(BLOCK):
        raise PermissionError("sandbox: " + ev)
sys.addaudithook(hook)
def run(src, g, limit):
    try:
        signal.setitimer(signal.ITIMER_REAL, limit)
        try:
            exec(compile(src, "<kod>", "exec"), g)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        return None
    except Alarm:
        return "Timeout"
    except BaseException as e:
        return type(e).__name__
res = {"load": None, "tests": []}
ns = {"__name__": "cozum"}
try:
    res["load"] = run(job["code"], ns, job["load_limit"])
    if res["load"] is None and job["block"] is None:
        for t in job["tests"]:
            res["tests"].append(run(t, dict(ns), job["test_limit"]))
    elif res["load"] is None:
        g = dict(ns)
        err = run(job["block"], g, job["block_limit"])
        if err is None:
            for name in [k for k in g if k.startswith("test_") and k not in ns and callable(g[k])]:
                err = run(name + "()", g, job["test_limit"])
                if err:
                    break
        res["tests"].append(err)
except Alarm:
    res["load"] = res["load"] or "Timeout"
signal.setitimer(signal.ITIMER_REAL, 0)
out.write("\n" + job["mark"] + json.dumps(res) + "\n")
out.flush()
'''


def _limits():
    """preexec: resource limits for the child, each one best effort."""
    for k, soft, hard in _RL:
        try:
            cur = resource.getrlimit(k)[1]
            if cur != resource.RLIM_INFINITY:
                soft, hard = min(soft, cur), min(hard, cur)
            resource.setrlimit(k, (soft, hard))
        except Exception:
            pass


def static_problem(src):
    """None, or a short reason when the code imports outside the allow-list or touches a forbidden name or attribute."""
    try:
        tree = src if isinstance(src, ast.AST) else ast.parse(src)
    except (SyntaxError, ValueError):
        return "syntax"
    ok_calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in GUARDED_CALLS:
            a = node.args[1] if len(node.args) > 1 else None
            if isinstance(a, ast.Constant) and isinstance(a.value, str) and not a.value.startswith("_"):
                ok_calls.add(id(node.func))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name.split(".")[0] not in ALLOWED_SET:
                    return "import " + al.name
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_SET:
                return "import " + str(node.module)
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or (node.id in GUARDED_CALLS and id(node) not in ok_calls):
                return "name " + node.id
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            return "attribute " + node.attr
    return None


def _kill(p):
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass
    try:
        p.kill()
    except OSError:
        pass
    p.communicate()


def sandbox(code, tests=(), block=None, check=True):
    """Run code, then each assert test (or one test block whose test_ functions are also called) in an isolated child
    interpreter. Returns {"load": None or error name, "tests": [None or error name, one per test, or one for the
    block]}; "Static" when the pre-check refuses, "Timeout" when the child ran out of time, "Crash" when it died."""
    n = 1 if block is not None else len(tests)

    def fail(why):
        return {"load": why, "tests": [why] * n}

    if check and any(static_problem(x) for x in [code, *tests] + ([block] if block is not None else [])):
        return fail("Static")
    job = {"code": code, "tests": list(tests), "block": block, "preload": list(ALLOWED_MODULES) + ["_strptime"],
           "allowed": list(ALLOWED_MODULES), "events": list(BLOCKED_EVENTS), "mark": MARK,
           "load_limit": LOAD_LIMIT, "test_limit": TEST_LIMIT, "block_limit": BLOCK_LIMIT}
    with _BOX, tempfile.TemporaryDirectory(prefix="codebox-") as d:
        with open(os.path.join(d, "job.json"), "w", encoding="utf-8") as f:
            json.dump(job, f, ensure_ascii=False)
        # Popen rather than run so that a timeout kills the child's whole process group
        p = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", HARNESS], cwd=d, env={}, stdin=subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, preexec_fn=_limits if _RL else None,
                             start_new_session=True, close_fds=True)
        try:
            out, _ = p.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            _kill(p)
            return fail("Timeout")
    pos = out.rfind(MARK.encode())
    if pos < 0:
        return fail("Crash")
    try:
        res = json.loads(out[pos + len(MARK):].decode("utf-8", "replace").strip())
    except ValueError:
        return fail("Crash")
    if res.get("load") is None and len(res.get("tests", [])) != n:
        return fail("Crash")
    if res.get("load") is not None:
        return fail(res["load"])
    return res


def prepare(log):
    """Called once by gen_run before generation: the sandbox must pass good code and catch a wrong answer, a loop and
    a file write on this machine, else the job stops. Whether the memory limit holds here is logged."""
    t = ["assert f(2) == 4", "assert f(0) == 0"]
    checks = {"good": (sandbox("def f(x):\n    return x * 2", t)["tests"], [None, None]),
              "wrong": (sandbox("def f(x):\n    return x + 2", t)["tests"], [None, "AssertionError"]),
              "loop": (sandbox("def f(x):\n    while True:\n        pass", t)["tests"], ["Timeout", "Timeout"]),
              "write": (sandbox("def f(x):\n    open('a.txt', 'w')\n    return x * 2", t, check=False)["tests"],
                        ["PermissionError", "PermissionError"])}
    bad = {k: got for k, (got, want) in checks.items() if got != want}
    bomb = sandbox("def f(x):\n    return x * 2", ["b = bytearray(700 * 1024 * 1024); assert f(2) == 4"])["tests"][0]
    log("code sandbox:", "ok" if not bad else f"FAILED {bad}", "| memory limit:", bomb or "not enforced")
    if bad:
        raise RuntimeError("code sandbox self-check failed")


def passed(res):
    return [e is None for e in res["tests"]]


def keep_rule(ok):
    """At least 4 tests passed and at least 80% of them."""
    return sum(ok) >= 4 and sum(ok) >= 0.8 * len(ok)


# ---------------------------------------------------------------- AST helpers and mutants
FLIP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}


def _sites(tree):
    cmp, const = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            cmp += [(node, j) for j, op in enumerate(node.ops) if type(op) in FLIP]
        elif isinstance(node, ast.Constant) and type(node.value) is int:
            const.append((node, None))
    return cmp, const


def make_mutants(code, rng, n=4):
    """Up to n distinct one-change mutants: a flipped comparison or an integer constant plus one, alternating."""
    try:
        base = ast.unparse(ast.parse(code))
        cmp, const = _sites(ast.parse(code))
    except (SyntaxError, ValueError):
        return []
    a, b = list(range(len(cmp))), list(range(len(const)))
    rng.shuffle(a)
    rng.shuffle(b)
    order = [x for pair in zip([("c", i) for i in a], [("k", i) for i in b]) for x in pair]
    order += [("c", i) for i in a[len(b):]] + [("k", i) for i in b[len(a):]]
    out = []
    for kind, idx in order:
        tree = ast.parse(code)
        c2, k2 = _sites(tree)
        node, j = (c2 if kind == "c" else k2)[idx]
        if j is None:
            node.value += 1
        else:
            node.ops[j] = FLIP[type(node.ops[j])]()
        src = ast.unparse(tree)
        if src != base and src not in out:
            out.append(src)
        if len(out) >= n:
            break
    return out


def defines(tree, info, strict=True):
    """None when the code defines the required function (same positional parameter names, at least as many defaults)
    or class (with every listed method) at top level, else the reason."""
    for node in tree.body:
        if info["kind"] == "def" and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == info["name"]:
            if not strict:
                return None
            if [a.arg for a in node.args.args] != info["params"] or len(node.args.defaults) < info["ndef"]:
                return "wrong_signature"
            return None
        if info["kind"] == "class" and isinstance(node, ast.ClassDef) and node.name == info["name"]:
            have = {x.name for x in node.body if isinstance(x, ast.FunctionDef)}
            if strict and not set(info["methods"]) <= have:
                return "wrong_signature"
            return None
    return "wrong_name"


def _funcs(tree):
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]


def fully_hinted(tree, info):
    """Every function has annotated parameters (self and cls aside) and a return annotation (__init__ may skip it),
    and the main function or class has a docstring."""
    for f in _funcs(tree):
        args = f.args.posonlyargs + f.args.args + f.args.kwonlyargs
        if any(a.annotation is None for a in args if a.arg not in ("self", "cls")):
            return False
        if f.returns is None and f.name != "__init__":
            return False
    main = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == info["name"]]
    return bool(main) and ast.get_docstring(main[0]) is not None


def has_hints_or_doc(tree):
    for f in _funcs(tree):
        if f.returns is not None or any(a.annotation is not None for a in f.args.args) or ast.get_docstring(f):
            return True
    return any(isinstance(n, ast.ClassDef) and ast.get_docstring(n) for n in ast.walk(tree))


def has_comp(tree):
    return any(isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) for n in ast.walk(tree))


def has_loop_append(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "append":
                    return True
    return False


def is_recursive(tree):
    for f in _funcs(tree):
        for sub in ast.walk(f):
            if isinstance(sub, ast.Call) and ((isinstance(sub.func, ast.Name) and sub.func.id == f.name) or
                                              (isinstance(sub.func, ast.Attribute) and sub.func.attr == f.name)):
                return True
    return False


def has_raise_value_error(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Raise) and n.exc is not None:
            e = n.exc.func if isinstance(n.exc, ast.Call) else n.exc
            if isinstance(e, ast.Name) and e.id == "ValueError":
                return True
    return False


def comments(code):
    try:
        return [t.string for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type == tokenize.COMMENT]
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return []


def code_lines(code):
    return sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))


def change_applies(ch, tree, code):
    return {"hints": lambda: not has_hints_or_doc(tree), "comments": lambda: len(comments(code)) < 2,
            "shorter": lambda: code_lines(code) >= 8, "comprehension": lambda: has_loop_append(tree) and not has_comp(tree),
            "iterative": lambda: is_recursive(tree), "errors": lambda: not has_raise_value_error(tree),
            "explain_part": lambda: True}[ch]()


def change_done(ch, old, new, tree, info):
    return {"hints": lambda: fully_hinted(tree, info), "comments": lambda: len(comments(new)) >= len(comments(old)) + 2,
            "shorter": lambda: code_lines(new) < code_lines(old), "comprehension": lambda: has_comp(tree),
            "iterative": lambda: not is_recursive(tree), "errors": lambda: has_raise_value_error(tree)}[ch]()


# ---------------------------------------------------------------- reply parsing and checks
FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+.-]*)[^\n]*\n(.*?)```", re.S)
INLINE = re.compile(r"`[^`\n]+`")
SUBSCRIPT = re.compile(r"\w+\[[^\]\n]*\]")
HINT_WORDS = re.compile(r"hata|bug|yanlış|yanlis|düzelt|duzelt|eksik|fix|todo", re.I)


def split_answer(a):
    """(intro, [(fence language, code)], note), or None when a fence is left open."""
    if a.count("```") % 2:
        return None
    ms = list(FENCE.finditer(a))
    if not ms:
        return a.strip(), [], ""
    return a[:ms[0].start()].strip(), [(m.group(1).lower(), m.group(2).rstrip()) for m in ms], a[ms[-1].end():].strip()


def extract_code(raw):
    """The first fenced block of a code-writing reply, or the whole reply when it has no fence."""
    raw = (raw or "").strip()
    ms = list(FENCE.finditer(raw))
    if ms:
        return ms[0].group(2).strip("\n").rstrip()
    if "```" in raw:
        return ""
    return raw


def prose_problem(prose, users, regs, whole):
    """(reason or None, register) for the text outside code, with chat_spec's checks; inline code spans count as a
    plain word."""
    if G.EM_DASH in whole:
        return "a_em_dash", None
    p = INLINE.sub("x", prose).strip()
    if len(p) < 2 or not G.words(p):
        return "a_empty", None
    if C.U_LABEL.match(G.fold(p)):
        return "a_label", None
    why = C.lang_problem(p)
    if why:
        return "a_" + why, None
    why = C.form_problem(p, users[-1], False) or C.claims_problem(p)
    if why:
        return why, None
    return register_problem(p, users, regs)


def register_problem(p, users, regs):
    """chat_spec's sen/siz rules without its writing-request exemption, which coding requests trigger by saying
    "metin" (text)."""
    reg = C.reply_register(p)
    if reg == "mixed" or (reg and any(x and x != reg for x in regs)):
        return "a_register_mixed", reg
    ureg = C.user_register(users)
    if ureg == "siz" and reg == "sen":
        return "a_register_not_mirrored", reg
    if reg == "siz" and ureg != "siz" and not C.we_hits(" ".join(users)):
        return "a_register_unprompted_siz", reg
    return None, reg


def code_problem(code, info, prefix="a_"):
    """(reason or None, tree) for a solution: parses, passes the static check, defines the required name, not too long."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return prefix + "code_syntax", None
    if static_problem(tree):
        return prefix + "code_forbidden", None
    if info is not None:
        why = defines(tree, info)
        if why:
            return prefix + why, None
    if code_lines(code) > 80:
        return prefix + "code_long", None
    return None, tree


def code_answer(a, users, regs, info):
    """(reason or None, code, tree, register) for a reply that must be intro, one python block, note."""
    parts = split_answer(a)
    if parts is None:
        return "a_cut", None, None, None
    intro, bs, note = parts
    if len(bs) != 1:
        return "a_blocks", None, None, None
    lang, code = bs[0]
    if lang not in ("python", "py"):
        return "a_fence_lang", None, None, None
    if not intro:
        return "a_no_intro", None, None, None
    if len(G.sentences(intro)) > 2 or len(intro.split()) > 45:
        return "a_intro_long", None, None, None
    if not note:
        return "a_no_note", None, None, None
    if len(G.sentences(note)) > 3 or len(note.split()) > 70:
        return "a_note_long", None, None, None
    why, reg = prose_problem(intro + "\n\n" + note, users, regs, a)
    if why:
        return why, None, None, reg
    why, tree = code_problem(code, info)
    return why, code, tree, reg


def talk_answer(a, users, regs, max_words):
    """(reason or None, register) for a reply that explains: prose, at most one python block that parses."""
    parts = split_answer(a)
    if parts is None:
        return "a_cut", None
    intro, bs, note = parts
    if len(bs) > 1:
        return "a_blocks", None
    for _, code in bs:
        try:
            ast.parse(code)
        except (SyntaxError, ValueError):
            return "a_code_syntax", None
    prose = (intro + "\n\n" + note).strip()
    if len(prose.split()) > max_words:
        return "a_too_long", None
    if len(G.sentences(prose)) < 2:
        return "a_too_short", None
    return prose_problem(prose, users, regs, a)


def user_problem(s, u, limit, need=()):
    """None or the reason for a user message written by the teacher (the code, when any, is appended by code)."""
    if len(u) < 2 or not G.words(u):
        return "u_empty"
    if "```" in u:
        return "u_code"
    if G.EM_DASH in u:
        return "u_em_dash"
    plain = SUBSCRIPT.sub("x", INLINE.sub("x", u))
    if any(C.U_LABEL.match(G.fold(ln)) for ln in plain.splitlines() if ln.strip()):
        return "u_label"
    if C.U_META.search(G.fold(plain)):
        return "u_meta"
    why = C.lang_problem(plain, user=True)
    if why:
        return "u_" + why
    if C.CHAT_MARKUP.search(plain):
        return "u_markup"
    if len(u) > 900 or len(u.split()) > limit + 35:
        return "u_long"
    for w in need:
        if not re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", u):
            return "u_no_signature"
    reg = C.STYLES[s["style"]][1]
    if (reg == "siz" and C.sen_hits(plain)) or (reg == "sen" and C.siz_hits(plain) >= 2 and not C.we_hits(plain)):
        return "u_register"
    return None


def clean_tests(lst, info):
    """Parseable, statically allowed, distinct tests that assert something about the required name (at most 8)."""
    out = []
    for t in lst if isinstance(lst, list) else []:
        if not isinstance(t, str):
            continue
        t = t.strip()
        if t.startswith("```"):
            t = extract_code(t)
        if not t or len(t) > 500 or G.EM_DASH in t or t in out:
            continue
        try:
            tree = ast.parse(t)
        except (SyntaxError, ValueError):
            continue
        if not any(isinstance(n, ast.Assert) for n in ast.walk(tree)) or static_problem(tree):
            continue
        if not any(isinstance(n, ast.Name) and n.id == info["name"] for n in ast.walk(tree)):
            continue
        out.append(t)
    return out[:8]


# ---------------------------------------------------------------- teacher prompts
CODE_SYS = ("Python öğretimi için örnek kod hazırlıyorsun. Yalnızca istenen kodu tek bir ```python bloğu içinde yaz; bloğun "
            "dışında hiçbir şey yazma. Yalnızca Python standart kütüphanesini kullan; dosya, ağ, input(), eval ya da exec "
            "kullanma. Kod kısa ve okunur olsun, en fazla 40 satır. Örnek kullanım, print ya da test ekleme. Uzun tire "
            "kullanma.")
BASE_SYS = ("Python öğretimi için örnek kod hazırlıyorsun. Cevabını yalnızca istenen JSON biçiminde ver. Yalnızca Python "
            "standart kütüphanesini kullan; dosya, ağ, input(), eval ya da exec kullanma. Uzun tire kullanma.")
TEST_SYS = ("Python kodu için test yazan titiz bir yazılımcısın. Test edilecek kodu görmüyorsun; testleri yalnızca görev "
            "tanımına ve imzaya göre yazarsın. Cevabını yalnızca istenen JSON biçiminde ver.")
TEST_SCHEMA = {"type": "object", "properties": {"testler": {"type": "array", "items": {"type": "string"}}},
               "required": ["testler"]}
BASE_SCHEMA = {"type": "object", "properties": {"kod": {"type": "string"}, "eksik": {"type": "string"}},
               "required": ["kod", "eksik"]}

GUIDE_CODE = ("Bu konuşmada kod yazıyorsun. Cevabın biçimi: önce ne yaptığını anlatan bir ya da iki kısa cümle, sonra tam ve "
              "çalışır kodu içeren tek bir ```python bloğu, en sonda en fazla üç cümlelik kısa bir not (örneğin bir sınır "
              "durumu ya da kullanım ipucu). Kod içindeki yorumlar Türkçe olabilir. Fonksiyonun ya da sınıfın adını ve "
              "parametrelerini kullanıcının verdiği gibi koru. Kod bloğuna yalnızca gereken import satırlarını ve istenen "
              "kodu koy; örnek kullanım, print ya da test ekleme. Yalnızca Python standart kütüphanesini kullan; dosya, "
              "ağ, input(), eval ya da exec kullanma. Başlık, liste, kalın yazı ya da uzun tire kullanma.")
GUIDE_FIX = GUIDE_CODE + " İlk cümlelerde hatanın ne olduğunu kısaca söyle, sonra düzeltilmiş kodun tamamını ver."
GUIDE_EDIT = GUIDE_CODE + " Kullanıcının istediği değişikliği yap ve kodun tamamını yeniden ver."
GUIDE_TESTS = ("Bu konuşmada test yazıyorsun. Cevabın biçimi: bir ya da iki kısa cümle, sonra testleri içeren tek bir "
               "```python bloğu, en sonda en fazla üç cümlelik kısa bir not. Testleri düz assert satırlarıyla ya da test_ "
               "ile başlayan fonksiyonlarla yaz; 5 ile 8 arası kontrol olsun ve sınır durumlarını da kapsasın. Test "
               "edilen kodun aynı dosyada tanımlı olduğunu varsay: import etme ve yeniden yazma. pytest gibi kurulum "
               "isteyen bir kütüphane kullanma. Başlık, liste, kalın yazı ya da uzun tire kullanma.")
GUIDE_EXPLAIN = ("Bu konuşmada kod açıklıyorsun. Kodun ne yaptığını ilk cümlede söyle, sonra nasıl çalıştığını sade bir "
                 "Türkçeyle birkaç cümlede anlat; gerekirse kısa bir örnek girişi ve sonucunu cümle içinde ver. En fazla "
                 "150 kelime. Kodu yeniden yazma; başlık, liste, kalın yazı ya da uzun tire kullanma.")
GUIDE_TALK = ("Kullanıcının sorusunu kodu yeniden yazmadan, en fazla beş kısa cümleyle cevapla. Başlık, liste, kalın yazı "
              "ya da uzun tire kullanma.")
REF_NOTE = {
    "explain": "Docstring yazma; en fazla iki kısa yorum olabilir.",
    "tests": "İstersen kısa bir docstring ekleyebilirsin.",
    "hints_doc": "İmzadaki tür ipuçlarını yazma: kodda hiç tür ipucu (type hint), docstring ya da yorum olmasın.",
    "comprehension": "Sonucu bir for döngüsünde boş bir listeye append ederek oluştur; comprehension kullanma.",
}


class _Stop(Exception):
    def __init__(self, why):
        super().__init__(why)
        self.why = why


def _ask(chat, messages, max_tokens, temperature, schema=None):
    if sum(C.est_tok(m["content"]) for m in messages) + max_tokens > BUDGET:
        raise _Stop("budget")
    return (chat(messages, max_tokens, temperature, schema=schema) or "").strip()


def _task(desc, sig):
    return f"Görev: {desc}\nİmza: {sig}"


def ref_prompt(desc, sig, note):
    return (f"{_task(desc, sig)}\n\nBu görevi doğru yapan kısa bir Python kodu yaz. Adı ve parametreleri imzadaki gibi "
            f"kalsın. {note}")


def bug_prompt(desc, sig, bug):
    return (f"{_task(desc, sig)}\n\nBu görevi yapmaya çalışan ama içinde şu türden tek bir hata bulunan kısa bir Python "
            f"kodu yaz: {BUGS[bug][0]}. Hata gerçekçi, yeni başlayan birinin yapabileceği türden olsun; kod bazı "
            "girişlerde doğru, en az bir durumda yanlış sonuç versin. Hatayı belli eden yorum ya da docstring yazma. Adı "
            "ve parametreleri imzadaki gibi kalsın.")


def base_prompt(desc, sig):
    return (f"{_task(desc, sig)}\n\nBu görevin bir parçasını eksik bırakan, geri kalanını doğru yapan kısa bir Python kodu "
            "yaz. Eksik parça görev tanımında açıkça söylenen bir özellik, parametre ya da özel durum olsun. Adı aynı "
            "kalsın; örnek kullanım, print ya da test ekleme. Cevabını {\"kod\": \"...\", \"eksik\": \"...\"} biçiminde "
            "JSON olarak ver: \"kod\" alanına kodu, \"eksik\" alanına eksik bırakılan özelliği bir kullanıcının isteyeceği "
            "biçimde tek bir Türkçe cümleyle yaz.")


def test_prompt(desc, sig):
    return (f"{_task(desc, sig)}\n\nBu görev için 5 ile 8 arası test yaz ve {{\"testler\": [...]}} biçiminde bir JSON "
            "nesnesi olarak ver; her öğe bir testin Python kodu olsun. Kurallar:\n"
            "- Her test tek satırlık bir assert ifadesi olsun ve fonksiyonu adıyla, argümanları sırasıyla vererek "
            "çağırsın.\n"
            "- Sınıflarda nesneyi aynı satırda oluşturup komutları ';' ile ayır, örneğin: s = Sinif(); s.ekle(1); "
            "assert s.boyut() == 1\n"
            "- Görev tanımında bir hata fırlatılması isteniyorsa şu kalıbı kullanabilirsin: "
            "\"try:\\n    f(x)\\nexcept ValueError:\\n    pass\\nelse:\\n    assert False\"\n"
            "- Beklenen sonucu adım adım dikkatle hesapla; emin olmadığın ya da görev tanımında söylenmeyen durumları "
            "test etme.\n"
            "- Ondalık sonuçları round(..., 2) ile ya da abs(a - b) < 1e-9 biçiminde karşılaştır.\n"
            "- Gerekirse import satırını testin içine yaz; yalnızca standart kütüphaneyi kullan, dosya ya da ağ kullanma.")


def u_prompt(s, lines, task, limit, code=None, conv=None, note="Kod mesajının altına ayrıca eklenecek; kodu tekrar yazma."):
    desc, reg, _ = C.STYLES[s["style"]]
    L = [f"Konuşma biçimi: {desc}.", C.REG_LINE[reg]]
    if conv:
        L += ["", "Şimdiye kadarki konuşma:"]
        for u, a in conv:
            L += [f"Kullanıcı: {u}", f"Asistan: {a}"]
    else:
        L.append(f"Açılış: {s['open']}.")
    L += [""] + list(lines)
    if code:
        L += ["Kod:", "```python", code, "```"]
    L += ["", f"Şimdi yazacağın mesaj: {task}",
          f"Kurallar: En fazla {limit} kelime. {note} Emoji, başlık, kalın yazı ya da uzun tire kullanma.",
          "Yalnızca kullanıcının mesajını yaz; başına etiket koyma."]
    return "\n".join(L)


# ---------------------------------------------------------------- the conversation
def _given_problem(code, info):
    """None or the reason for starting code written by the teacher (buggy, reference or base code)."""
    if not code:
        return "given_parse"
    if G.EM_DASH in code:
        return "given_em_dash"
    why, _ = code_problem(code, info, prefix="given_")
    if why:
        return why
    if code_lines(code) > 45:
        return "given_long"
    return None


def _tree(code):
    return ast.parse(code)


def make(s, chat):
    """(rows, reasons). One conversation per spec; reasons end in code_kept when a row is kept, otherwise name the
    failing check."""
    try:
        return _make(s, chat)
    except _Stop as e:
        return [], [e.why]


def _make(s, chat):
    cat, sig, desc = SEEDS[s["seed"]]
    info, kind = INFO[s["seed"]], s["kind"]
    style_lim = C.STYLES[s["style"]][2]
    given, extra, tests, kept, given_ok = None, None, [], [], None

    def code_call(prompt, temp):
        return extract_code(_ask(chat, [{"role": "system", "content": CODE_SYS}, {"role": "user", "content": prompt}],
                                 CODE_MAX, temp))

    # 1. starting code, where the kind needs one
    if kind == "fix":
        given = code_call(bug_prompt(desc, sig, s["bug"]), BUG_TEMP)
        why = _given_problem(given, info)
        if why:
            raise _Stop(why)
        if any(HINT_WORDS.search(c) for c in comments(given)) or \
                any(ast.get_docstring(n) for n in ast.walk(_tree(given)) if isinstance(n, (ast.FunctionDef, ast.ClassDef))):
            raise _Stop("given_bug_hint")
    elif kind == "feature":
        raw = _ask(chat, [{"role": "system", "content": BASE_SYS}, {"role": "user", "content": base_prompt(desc, sig)}],
                   CODE_MAX, CODE_TEMP, schema=BASE_SCHEMA)
        try:
            d, _ = G.extract_json(raw)
            given, extra = extract_code(str(d["kod"])), str(d["eksik"]).strip()
        except (ValueError, KeyError, TypeError):
            raise _Stop("given_parse")
        if not extra or len(extra.split()) > 40 or G.EM_DASH in extra:
            raise _Stop("given_missing_text")
        why = _given_problem(given, info)
        if why and why != "given_wrong_signature":  # the missing part may be a parameter
            raise _Stop(why)
    elif kind in ("explain", "tests", "refactor"):
        note = REF_NOTE[s["variant"] if kind == "refactor" else kind]
        given = code_call(ref_prompt(desc, sig, note), CODE_TEMP)
        why = _given_problem(given, info)
        if why:
            raise _Stop(why)
        tree = _tree(given)
        if kind == "refactor" and s["variant"] == "hints_doc" and (has_hints_or_doc(tree) or comments(given)):
            raise _Stop("given_has_hints")
        if kind == "refactor" and s["variant"] == "comprehension" and (not has_loop_append(tree) or has_comp(tree)):
            raise _Stop("given_no_loop")

    # 2. independent tests from the description only, and an early run of the given code
    if kind != "explain":
        raw = _ask(chat, [{"role": "system", "content": TEST_SYS}, {"role": "user", "content": test_prompt(desc, sig)}],
                   TEST_MAX, TEST_TEMP, schema=TEST_SCHEMA)
        try:
            lst = G.extract_json(raw)[0].get("testler")
        except (ValueError, json.JSONDecodeError):
            m = re.search(r"\[.*\]", raw, flags=re.S)
            try:
                lst = json.loads(m.group(0)) if m else None
            except ValueError:
                lst = None
        if lst is None:
            raise _Stop("tests_parse")
        tests = clean_tests(lst, info)
        if len(tests) < 4:
            raise _Stop("tests_too_few")
        if given is not None:
            given_ok = passed(sandbox(given, tests))
            if kind == "fix" and all(given_ok):
                raise _Stop("bug_not_caught")
            if kind == "feature" and all(given_ok):
                raise _Stop("feature_present")
            if kind in ("tests", "refactor"):
                if not keep_rule(given_ok):
                    raise _Stop("given_tests_failed")
                kept = [t for t, ok in zip(tests, given_ok) if ok]

    # 3. the user's message
    if kind == "write":
        lim = max(style_lim, 25 + len(desc.split()))
        what = "sınıfın adını ve metot adlarını" if info["kind"] == "class" else "fonksiyonun adını ve parametre adlarını"
        lines = ["Kullanıcı Python ile küçük bir iş için asistandan kod istiyor.", f"İstediği şey: {desc}",
                 f"Kodun adı ve imzası: {sig}"]
        task = (f"Bu kodu asistandan iste. İsteğin bütün ayrıntılarını (özel durumlar ve örnekler dahil) kendi sözlerinle "
                f"anlat; {what} aynen geçir.")
        up = u_prompt(s, lines, task, lim, note="Kodu sen yazma; istersen yalnızca imzayı ters tırnak içinde verebilirsin.")
        need = [info["name"]] + ([m for m in info["methods"] if not m.startswith("__")] if info["kind"] == "class"
                                 else info["params"])
    else:
        lim = max(style_lim, 40)
        need = []
        if kind == "fix":
            lines = ["Kullanıcı aşağıdaki Python kodunu kendisi yazmış ama kod beklediği gibi çalışmıyor.",
                     f"Kodun yapması gereken: {desc}"]
            task = ("Kodun beklediğin gibi çalışmadığını söyle ve düzeltilmesini iste; kodun ne yapması gerektiğini özel "
                    "durumlarıyla birlikte kendi sözlerinle anlat. Hatanın nerede ya da ne olduğunu bilmiyorsun, tahmin "
                    "yürütme ve sonuç uydurma.")
            lim = max(style_lim, 25 + len(desc.split()))
        elif kind == "feature":
            lines = ["Kullanıcının elinde aşağıdaki çalışan Python kodu var ve ona yeni bir özellik eklenmesini istiyor.",
                     f"Eklenmesini istediği: {extra}", f"Kodun sonunda tam olarak yapması gereken: {desc}"]
            task = "Kodu kısaca tanıt ve eklenmesini istediğin özelliği ayrıntısıyla anlat."
        elif kind == "explain":
            lines = ["Kullanıcı aşağıdaki Python kodunu bir yerde görmüş ve ne yaptığını anlamak istiyor."]
            task = "Kodun ne yaptığını ve nasıl çalıştığını sor; kodun ne yaptığını sen söyleme."
        elif kind == "tests":
            lines = ["Kullanıcı aşağıdaki fonksiyonu yazmış ve doğru çalıştığından emin olmak için test yazılmasını "
                     "istiyor."]
            task = "Bu kod için test yazılmasını iste; istersen hangi durumları merak ettiğini de söyle."
        elif s["variant"] == "hints_doc":
            lines = ["Kullanıcı aşağıdaki çalışan kodu yazmış; koda tür ipuçları (type hints) ve kısa bir docstring "
                     "eklenmesini istiyor."]
            task = "Bu kodu kısaca tanıt ve tür ipuçlarıyla docstring eklenmesini iste."
        else:
            lines = ["Kullanıcı aşağıdaki çalışan kodu yazmış; döngüyle yazdığı kısmın list comprehension ile daha kısa "
                     "yazılmasını istiyor."]
            task = "Bu kodu kısaca tanıt ve döngünün comprehension ile yazılmasını iste."
        up = u_prompt(s, lines, task, lim, code=given)
    u = C.clean_user(_ask(chat, [{"role": "system", "content": C.USER_SYS}, {"role": "user", "content": up}], U_MAX, U_TEMP))
    why = user_problem(s, u, lim, need)
    if why:
        raise _Stop(why)
    user_msg = u if given is None else f"{u}\n\n```python\n{given}\n```"
    users = [u]

    # 4. the assistant's reply
    guide = {"write": GUIDE_CODE, "fix": GUIDE_FIX, "feature": GUIDE_EDIT, "refactor": GUIDE_EDIT,
             "tests": GUIDE_TESTS, "explain": GUIDE_EXPLAIN}[kind]
    a_max = EXPLAIN_MAX if kind == "explain" else A_MAX
    a = _ask(chat, [{"role": "system", "content": PERSONA + "\n\n" + guide}, {"role": "user", "content": user_msg}],
             a_max, A_TEMP)
    code = None
    if kind == "explain":
        why, reg = talk_answer(a, users, [], 170)
        if why:
            raise _Stop(why)
    else:
        why, code, tree, reg = code_answer(a, users, [], None if kind == "tests" else info)
        if why:
            raise _Stop(why)

    # 5. verification in the sandbox
    total = len(tests)
    if kind in ("write", "fix", "feature"):
        ok = passed(sandbox(code, tests))
        if not keep_rule(ok):
            raise _Stop("tests_failed")
        kept = [t for t, o in zip(tests, ok) if o]
        if kind in ("fix", "feature") and all(g for g, o in zip(given_ok, ok) if o):
            raise _Stop("bug_not_caught" if kind == "fix" else "feature_present")
    elif kind == "refactor":
        if not all(passed(sandbox(code, kept))):
            raise _Stop("refactor_broke")
        if not change_done("hints" if s["variant"] == "hints_doc" else "comprehension", given, code, tree, info):
            raise _Stop("refactor_not_done")
    elif kind == "tests":
        if any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == info["name"] for n in tree.body):
            raise _Stop("a_tests_redefine")
        if sum(isinstance(n, ast.Assert) for n in ast.walk(tree)) < 4:
            raise _Stop("a_tests_few")
        if not all(passed(sandbox(given, block=code))):
            raise _Stop("a_tests_fail_ref")
        killers = []
        for m in make_mutants(given, random.Random(s["id"] + "-mut")):
            if not all(passed(sandbox(m, kept))):
                killers.append(m)
            if len(killers) == 2:
                break
        if killers and all(all(passed(sandbox(m, block=code))) for m in killers):
            raise _Stop("a_tests_weak")

    conv = [(user_msg, a)]
    reasons, follow = [], None
    # 6. optional second turn asking for a change that keeps the behaviour
    if s["followup"] and kind in ("write", "fix"):
        try:
            follow, pair = _followup(s, chat, info, conv, users, reg, code, tree, kept)
            conv.append(pair)
        except _Stop as e:
            reasons.append("f_" + e.why)
            follow = None
    msgs = [{"role": "system", "content": PERSONA}]
    for pu, pa in conv:
        msgs += [{"role": "user", "content": pu}, {"role": "assistant", "content": pa}]
    row = {"id": s["id"], "messages": msgs, "tests": kept,
           "meta": {"category": cat, "kind": kind, "style": s["style"], "function": info["name"], "tests_total": total,
                    "tests_passed": len(kept), "followup": follow, "seed": s["seed"],
                    "detail": s["bug"] or s["variant"]}}
    return [row], reasons + ["code_kept"]


def _followup(s, chat, info, conv, users, reg, code, tree, kept):
    ch = next(c for c in s["changes"] if change_applies(c, tree, code))
    lim = max(C.STYLES[s["style"]][2], 25)
    up = u_prompt(s, [], CHANGES[ch], lim, conv=conv, note="Kod yazma.")
    u2 = C.clean_user(_ask(chat, [{"role": "system", "content": C.USER_SYS}, {"role": "user", "content": up}], U_MAX, U_TEMP))
    why = user_problem(s, u2, lim)
    if why:
        raise _Stop(why)
    if G.token_f1(u2, users[0]) >= 0.8:
        raise _Stop("u_repeat")
    talk = ch == "explain_part"
    msgs = [{"role": "system", "content": PERSONA + "\n\n" + (GUIDE_TALK if talk else GUIDE_EDIT)},
            {"role": "user", "content": conv[0][0]}, {"role": "assistant", "content": conv[0][1]},
            {"role": "user", "content": u2}]
    a2 = _ask(chat, msgs, TALK_MAX if talk else A_MAX, A_TEMP)
    users2 = users + [u2]
    if talk:
        why, _ = talk_answer(a2, users2, [reg], 110)
        if why:
            raise _Stop(why)
        return ch, (u2, a2)
    why, code2, tree2, _ = code_answer(a2, users2, [reg], info)
    if why:
        raise _Stop(why)
    if not all(passed(sandbox(code2, kept))):
        raise _Stop("tests_failed")
    if not change_done(ch, code, code2, tree2, info):
        raise _Stop("not_done")
    return ch, (u2, a2)


# ---------------------------------------------------------------- self-test (no server)
if __name__ == "__main__":
    import time
    from collections import Counter

    # seed table
    names = [x["name"] for x in INFO]
    assert len(set(names)) == len(names), "duplicate seed names"
    assert all(c in CATS for c, _, _ in SEEDS) and set(CATS) == {c for c, _, _ in SEEDS}
    assert G.EM_DASH not in open(__file__, encoding="utf-8").read()
    print(f"seeds: {len(SEEDS)} in {len(CATS)} categories {dict(Counter(c for c, _, _ in SEEDS))}")

    # sandbox
    t0 = time.time()
    T2 = ["assert f(2) == 4", "assert f(0) == 0"]
    r = sandbox("def f(x):\n    return x * 2", T2)
    assert r == {"load": None, "tests": [None, None]}, r
    r = sandbox("def f(x):\n    return x + 2", T2)
    assert r["tests"] == [None, "AssertionError"], r
    r = sandbox("def f(x):\n    while True:\n        pass", T2)
    assert r["tests"] == ["Timeout", "Timeout"], r
    r = sandbox("while True:\n    pass", T2)
    assert r["load"] == "Timeout", r
    r = sandbox("from dataclasses import dataclass\nfrom datetime import datetime\nimport statistics, decimal, enum\n"
                "@dataclass\nclass P:\n    x: int\n    y: int = 0\n"
                "def f(s):\n    return datetime.strptime(s, '%Y-%m-%d').year + P(1).y + int(statistics.mean([1, 3]))",
                ["assert f('2024-03-05') == 2026"])
    assert r == {"load": None, "tests": [None]}, r
    assert static_problem("import os\nos.system('ls')") == "import os"
    assert static_problem("def f():\n    return open('/etc/hosts').read()") == "name open"
    assert static_problem("x = ().__class__.__bases__[0].__subclasses__()") == "attribute __subclasses__"
    assert static_problem("g = getattr(1, '__class__')") == "name getattr"
    assert static_problem("from subprocess import run") == "import subprocess"
    assert static_problem("import math, collections.abc\ny = getattr(math, 'pi')") is None
    assert sandbox("import os\ndef f(x):\n    return x * 2", T2)["load"] == "Static"
    # the runtime layers, with the static check switched off
    r = sandbox("import socket\ndef f(x):\n    return x * 2", T2, check=False)
    assert r["load"] == "PermissionError", r
    r = sandbox("def f(x):\n    return len(open('/etc/hosts').read()) * 0 + x * 2", T2, check=False)
    assert r["tests"] == ["PermissionError", "PermissionError"], r
    r = sandbox("def f(x):\n    open('yaz.txt', 'w').write('a')\n    return x * 2", T2, check=False)
    assert r["tests"] == ["PermissionError", "PermissionError"], r
    r = sandbox("def f(x):\n    __import__('os').system('echo hi')\n    return x * 2", T2, check=False)
    assert r["tests"] == ["PermissionError", "PermissionError"], r
    bomb = sandbox("def f(x):\n    return x * 2", ["b = bytearray(700 * 1024 * 1024); assert f(2) == 4"])
    print(f"memory bomb (700 MB under a 512 MB limit): {bomb['tests'][0] or 'allocated, limit not enforced here'}")
    t1 = time.time()
    hang = sandbox("import itertools\ndef f(x):\n    return sum(itertools.count())", ["assert f(1) == 1"])
    assert hang["load"] in ("Timeout", "Crash"), hang
    print(f"C-level hang stopped as {hang['load']} after {time.time() - t1:.1f} s")
    # resource limits as the child sees them, and whether this platform enforces them
    PROBE = r'''
import json, os, resource
out = {}
for n in ("RLIMIT_CPU", "RLIMIT_AS", "RLIMIT_DATA", "RLIMIT_CORE", "RLIMIT_FSIZE", "RLIMIT_NPROC", "RLIMIT_NOFILE"):
    out[n] = list(resource.getrlimit(getattr(resource, n))) if hasattr(resource, n) else None
try:
    b = bytearray(700 * 1024 * 1024)
    out["alloc_700mb"] = "allowed"
    del b
except MemoryError:
    out["alloc_700mb"] = "MemoryError"
try:
    with open("big.bin", "wb") as f:
        f.write(b"x" * (2 * 1024 * 1024))
    out["write_2mb"] = "allowed"
except OSError as e:
    out["write_2mb"] = type(e).__name__
try:
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    out["fork"] = "allowed"
except OSError as e:
    out["fork"] = type(e).__name__
print(json.dumps(out))
'''
    with tempfile.TemporaryDirectory(prefix="codebox-probe-") as d:
        pr = subprocess.run([sys.executable, "-I", "-S", "-c", PROBE], cwd=d, env={}, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, preexec_fn=_limits, timeout=30)
        print("limits seen by the child:", pr.stdout.strip() or pr.stderr.strip()[-300:])
        t1 = time.time()
        cpu = subprocess.run([sys.executable, "-I", "-S", "-c", "while True:\n    pass"], cwd=d, env={},
                             stdin=subprocess.DEVNULL, capture_output=True, preexec_fn=_limits, timeout=30)
        sig = -cpu.returncode if cpu.returncode < 0 else None
        print(f"CPU limit: child ended with signal {signal.Signals(sig).name if sig else cpu.returncode} after "
              f"{time.time() - t1:.1f} s")
    print(f"sandbox checks passed in {time.time() - t0:.1f} s")

    # mutants
    FACT = ("def faktoriyel(n):\n    if n < 0:\n        raise ValueError('n negatif olamaz')\n    if n == 0:\n"
            "        return 1\n    return n * faktoriyel(n - 1)")
    mm = make_mutants(FACT, random.Random("x"))
    assert len(mm) == 4 and all(m != ast.unparse(ast.parse(FACT)) for m in mm)

    # a fake teacher drives make() for every kind
    IDX = {x["name"]: j for j, x in enumerate(INFO)}

    def mk(name, kind, n, style="worker", follow=False, changes=(), bug=None, variant=None):
        return {"id": f"{VERSION}-test-{n:04d}", "seed": IDX[name], "kind": kind, "style": style,
                "open": C.OPEN_W[0][0], "bug": bug, "variant": variant, "followup": follow,
                "changes": list(changes) + [c for c in sorted(CHANGES) if c not in changes]}

    def ans(intro, code, note):
        return f"{intro}\n\n```python\n{code}\n```\n\n{note}"

    BUYUK_T = ["assert tr_buyuk('istanbul') == 'İSTANBUL'", "assert tr_buyuk('ılık') == 'ILIK'", "assert tr_buyuk('') == ''",
               "assert tr_buyuk('Çiçek') == 'ÇİÇEK'", "assert tr_buyuk('abc') == 'ABC'", "assert tr_buyuk('ığdır') == 'IĞDIR'",
               "assert tr_buyuk('izmir 35') == 'İZMİR 35'", "assert tr_buyuk('şişli') == 'SISLI'",
               "assert tr_buyuk('a' ==", "assert True"]
    BUYUK_U = ("Türkçe metni büyük harfe çeviren bir fonksiyon lazım. Adı tr_buyuk olsun, metin diye tek parametre alsın. "
               "'i' harfi 'İ', 'ı' harfi 'I' olmalı, gerisi normal upper gibi çalışsın.")
    BUYUK_GOOD = ans("Python'un upper metodu Türkçe i harfini doğru çevirmez, bu yüzden önce bu iki harfi elle değiştiriyoruz.",
                     "def tr_buyuk(metin: str) -> str:\n    # Önce Türkçeye özgü iki harfi çeviriyoruz\n"
                     "    metin = metin.replace(\"i\", \"İ\").replace(\"ı\", \"I\")\n    return metin.upper()",
                     "Boş bir metin verirsen boş metin döner. Aynı yöntemi küçük harfe çevirirken ters yönde kullanabilirsin.")
    BUYUK_BAD = ans("Bunun için Python'un upper metodunu kullanman yeterli.",
                    "def tr_buyuk(metin: str) -> str:\n    return metin.upper()",
                    "Boş bir metin verirsen boş metin döner.")
    KELIME_T = ["assert kelime_say('bir iki üç') == 3", "assert kelime_say('') == 0",
                "assert kelime_say('  merhaba   dünya ') == 2", "assert kelime_say('tek') == 1",
                "assert kelime_say('a\\tb\\nc') == 3"]
    KELIME_U = "Bir metindeki kelimeleri sayan kelime_say adında bir fonksiyon yazar mısın? Parametresi metin olsun, boş metinde 0 dönsün."
    KELIME_A = ans("Metni boşluklardan bölüp parçaları saymak yeterli.", "def kelime_say(metin):\n    return len(metin.split())",
                   "Parametresiz split art arda gelen boşlukları tek ayraç sayar, bu yüzden boş metinde sıfır döner.")
    KELIME_U2 = "Buna tür ipuçları ve kısa bir açıklama da ekler misin?"
    KELIME_A2 = ans("Tür ipuçlarını ve kısa bir docstring ekledim.",
                    "def kelime_say(metin: str) -> int:\n    \"\"\"Metindeki kelime sayısını döndürür.\"\"\"\n"
                    "    return len(metin.split())", "Davranış aynı kaldı, yalnızca okunması kolaylaştı.")
    KELIME_A2_BAD = ans("Tür ipuçlarını ve kısa bir docstring ekledim.",
                        "def kelime_say(metin: str) -> int:\n    \"\"\"Metindeki kelime sayısını döndürür.\"\"\"\n"
                        "    return len(metin.split(\" \"))", "Davranış aynı kaldı, yalnızca okunması kolaylaştı.")
    ASAL_T = ["assert asal_mi(2) is True", "assert asal_mi(1) is False", "assert asal_mi(0) is False",
              "assert asal_mi(17) is True", "assert asal_mi(18) is False", "assert asal_mi(-5) is False"]
    ASAL_BUG = ("def asal_mi(n):\n    if n < 1:\n        return False\n    for i in range(2, n):\n        if n % i == 0:\n"
                "            return False\n    return True")
    ASAL_OK = ("def asal_mi(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n"
               "        if n % i == 0:\n            return False\n    return True")
    KDV_T = ["assert kdv_ekle(100) == 120.0", "assert kdv_ekle(100, 10) == 110.0", "assert kdv_ekle(0) == 0.0",
             "assert kdv_ekle(19.99, 20) == 23.99", "try:\n    kdv_ekle(-5)\nexcept ValueError:\n    pass\nelse:\n    assert False"]
    FACT_T = ["assert faktoriyel(0) == 1", "assert faktoriyel(1) == 1", "assert faktoriyel(5) == 120",
              "assert faktoriyel(10) == 3628800", "try:\n    faktoriyel(-1)\nexcept ValueError:\n    pass\nelse:\n    assert False"]
    FACT_BLOCK = ("def test_temel_degerler():\n    assert faktoriyel(0) == 1\n    assert faktoriyel(1) == 1\n"
                  "    assert faktoriyel(5) == 120\n\n\ndef test_buyuk_deger():\n    assert faktoriyel(10) == 3628800\n\n\n"
                  "def test_negatif():\n    try:\n        faktoriyel(-3)\n    except ValueError:\n        pass\n    else:\n"
                  "        assert False")
    FACT_WEAK = "\n\n\n".join(f"def test_eksi_{abs(v)}():\n    try:\n        faktoriyel({v})\n    except ValueError:\n"
                              f"        pass\n    else:\n        assert False" for v in (-1, -2, -5, -10))
    FARK_T = ["assert fark_listesi([1, 4, 9]) == [3, 5]", "assert fark_listesi([]) == []", "assert fark_listesi([5]) == []",
              "assert fark_listesi([3, 1]) == [-2]", "assert fark_listesi([1, 1, 1]) == [0, 0]"]
    YIGIN_T = ["s = Yigin(); s.ekle(1); s.ekle(2); assert s.cikar() == 2", "s = Yigin(); assert s.bos_mu() is True",
               "s = Yigin(); s.ekle(5); assert s.tepe() == 5 and len(s) == 1",
               "s = Yigin(); s.ekle('a'); s.cikar(); assert len(s) == 0",
               "s = Yigin()\ntry:\n    s.cikar()\nexcept IndexError:\n    pass\nelse:\n    assert False"]
    YIGIN_CODE = ("class Yigin:\n    def __init__(self):\n        self._ogeler = []\n\n    def ekle(self, oge):\n"
                  "        self._ogeler.append(oge)\n\n    def cikar(self):\n        if not self._ogeler:\n"
                  "            raise IndexError(\"Yığın boş\")\n        return self._ogeler.pop()\n\n    def tepe(self):\n"
                  "        if not self._ogeler:\n            raise IndexError(\"Yığın boş\")\n        return self._ogeler[-1]\n\n"
                  "    def bos_mu(self):\n        return not self._ogeler\n\n    def __len__(self):\n"
                  "        return len(self._ogeler)")
    FACT_U = "Faktöriyel hesaplayan bir fonksiyon yazdım, doğru çalıştığından emin olmak istiyorum. Birkaç test yazar mısın?"
    FACT_NOTE = "Her test fonksiyonu kendi başına çalışır, istersen pytest ile de çağırabilirsin."

    SCEN = [
        ("write, correct (one wrong teacher test dropped)", mk("tr_buyuk", "write", 1),
         {"user": BUYUK_U, "tests": BUYUK_T, "answer": BUYUK_GOOD}, "code_kept"),
        ("write, wrong solution", mk("tr_buyuk", "write", 2), {"user": BUYUK_U, "tests": BUYUK_T, "answer": BUYUK_BAD},
         "tests_failed"),
        ("write, user leaves out the signature", mk("tr_buyuk", "write", 3),
         {"user": "Türkçe metni büyük harfe çevirecek bir şey lazım, i harfi noktalı kalsın.", "tests": BUYUK_T,
          "answer": BUYUK_GOOD}, "u_no_signature"),
        ("write, English prose", mk("tr_buyuk", "write", 4),
         {"user": BUYUK_U, "tests": BUYUK_T,
          "answer": ans("Here is the function you asked for, it replaces the two letters and then calls the upper method.",
                        "def tr_buyuk(metin):\n    return metin.replace('i', 'İ').replace('ı', 'I').upper()",
                        "This works for every input and you can use it the same way for the other letters.")}, "a_lang"),
        ("write, em dash in the note", mk("tr_buyuk", "write", 5),
         {"user": BUYUK_U, "tests": BUYUK_T, "answer": BUYUK_GOOD.replace("Boş bir metin verirsen", "Boş metin \u2014 verirsen")},
         "a_em_dash"),
        ("write, forbidden import", mk("kelime_say", "write", 6),
         {"user": KELIME_U, "tests": KELIME_T,
          "answer": ans("Metni bölüp saymak yeterli.", "import os\n\ndef kelime_say(metin):\n    return len(metin.split())",
                        "Boş metinde sıfır döner.")}, "a_code_forbidden"),
        ("write + follow-up (type hints)", mk("kelime_say", "write", 7, follow=True, changes=["hints"]),
         {"user": KELIME_U, "tests": KELIME_T, "answer": KELIME_A, "user2": KELIME_U2, "answer2": KELIME_A2}, "code_kept"),
        ("write + follow-up that breaks the tests", mk("kelime_say", "write", 8, follow=True, changes=["hints"]),
         {"user": KELIME_U, "tests": KELIME_T, "answer": KELIME_A, "user2": KELIME_U2, "answer2": KELIME_A2_BAD},
         "code_kept"),
        ("write, class", mk("Yigin", "write", 9),
         {"user": "Python'da Yigin adında bir sınıf lazım. ekle, cikar, tepe ve bos_mu metotları olsun, len ile eleman "
                  "sayısını versin. Boşken cikar ve tepe IndexError fırlatsın.", "tests": YIGIN_T,
          "answer": ans("Elemanları bir listede tutan ve listenin sonunu yığının üstü sayan bir sınıf yazdım.", YIGIN_CODE,
                        "Boş yığında cikar ya da tepe çağırırsan IndexError alırsın.")}, "code_kept"),
        ("fix, real bug", mk("asal_mi", "fix", 10, bug="edge_case"),
         {"code": ASAL_BUG, "tests": ASAL_T,
          "user": "Asal sayı kontrolü için bu fonksiyonu yazdım ama bazı sayılarda yanlış sonuç veriyor. 2'den küçük "
                  "sayılar asal sayılmamalı, gerisi normal kontrol edilsin. Bakabilir misin?",
          "answer": ans("Sorun ilk koşulda: 1 de asal sayılıyor, oysa 2'den küçük hiçbir sayı asal değil.", ASAL_OK,
                        "Döngüyü sayının kareköküne kadar kısalttım, böylece büyük sayılarda da hızlı çalışır.")}, "code_kept"),
        ("fix, planted bug that no test catches", mk("asal_mi", "fix", 11, bug="edge_case"),
         {"code": ASAL_OK, "tests": ASAL_T}, "bug_not_caught"),
        ("feature, ValueError for negatives", mk("kdv_ekle", "feature", 12),
         {"code": "def kdv_ekle(tutar, oran=20):\n    return round(tutar * (1 + oran / 100), 2)",
          "eksik": "Tutar ya da oran negatif verilirse ValueError fırlatılsın.", "tests": KDV_T,
          "user": "Elimde KDV ekleyen küçük bir fonksiyon var. Tutar ya da oran negatif gelirse ValueError fırlatmasını "
                  "istiyorum, gerisi aynı kalsın.",
          "answer": ans("Fonksiyonun başına negatif değer kontrolü ekledim.",
                        "def kdv_ekle(tutar, oran=20):\n    # Negatif tutar ya da oran kabul edilmez\n"
                        "    if tutar < 0 or oran < 0:\n        raise ValueError(\"Tutar ve oran negatif olamaz\")\n"
                        "    return round(tutar * (1 + oran / 100), 2)",
                        "Sıfır tutar hâlâ geçerli sayılır ve sonuç sıfır olur.")}, "code_kept"),
        ("explain", mk("ebob", "explain", 13),
         {"code": "def ebob(a, b):\n    while b:\n        a, b = b, a % b\n    return a",
          "user": "Bu kodu bir projede gördüm ama ne yaptığını tam anlamadım. Nasıl çalıştığını anlatır mısın?",
          "answer": "Bu fonksiyon iki sayının en büyük ortak bölenini Öklid yöntemiyle bulur. Döngünün her adımında a "
                    "yerine b, b yerine de a'nın b'ye bölümünden kalan konur. Kalan sıfır olduğunda döngü biter ve a en "
                    "büyük ortak bölen olur. Örneğin 12 ve 18 için sonuç 6 çıkar."}, "code_kept"),
        ("tests, strong", mk("faktoriyel", "tests", 14),
         {"code": FACT, "tests": FACT_T, "user": FACT_U,
          "answer": ans("Temel değerleri, büyük bir değeri ve negatif girişi kontrol eden testler şöyle:", FACT_BLOCK,
                        FACT_NOTE)}, "code_kept"),
        ("tests, weak (no mutant caught)", mk("faktoriyel", "tests", 15),
         {"code": FACT, "tests": FACT_T, "user": FACT_U,
          "answer": ans("Negatif girişleri kontrol eden testler şöyle:", FACT_WEAK, FACT_NOTE)}, "a_tests_weak"),
        ("refactor, comprehension", mk("fark_listesi", "refactor", 16, variant="comprehension"),
         {"code": "def fark_listesi(sayilar):\n    sonuc = []\n    for i in range(1, len(sayilar)):\n"
                  "        sonuc.append(sayilar[i] - sayilar[i - 1])\n    return sonuc", "tests": FARK_T,
          "user": "Ardışık farkları bulan bu fonksiyonu yazdım. Döngülü kısmı list comprehension ile daha kısa yazabilir misin?",
          "answer": ans("Döngüyü tek satırlık bir list comprehension ile değiştirdim.",
                        "def fark_listesi(sayilar):\n    return [sayilar[i] - sayilar[i - 1] for i in range(1, len(sayilar))]",
                        "Boş ya da tek elemanlı listede aralık boş kalır, bu yüzden sonuç yine boş liste olur.")},
         "code_kept"),
    ]

    def fake(resp, calls):
        def chat(messages, max_tokens, temperature, schema=None):
            assert sum(C.est_tok(m["content"]) for m in messages) + max_tokens <= BUDGET
            calls.append(messages[0]["content"][:20])
            sys_ = messages[0]["content"]
            if sys_ == C.USER_SYS:
                return resp["user2"] if "Şimdiye kadarki konuşma" in messages[1]["content"] else resp["user"]
            if sys_ == TEST_SYS:
                return json.dumps({"testler": resp["tests"]}, ensure_ascii=False)
            if sys_ == BASE_SYS:
                return json.dumps({"kod": resp["code"], "eksik": resp["eksik"]}, ensure_ascii=False)
            if sys_ == CODE_SYS:
                return "```python\n" + resp["code"] + "\n```"
            if sys_.startswith(PERSONA):
                return resp["answer2"] if len(messages) > 2 else resp["answer"]
            raise AssertionError("unknown call")
        return chat

    t0 = time.time()
    for label, sp, resp, want in SCEN:
        calls = []
        rows, why = make(sp, fake(resp, calls))
        why = [why] if isinstance(why, str) else why
        extra = ""
        if rows:
            m = rows[0]["meta"]
            extra = (f" tests {m['tests_passed']}/{m['tests_total']}, turns {len(rows[0]['messages']) // 2}, "
                     f"followup {m['followup']}")
        print(f"  {sp['kind']:8s} {label:52s} -> {why} ({len(calls)} teacher calls){extra}")
        assert why[-1] == want, (label, why, want)
    print(f"fake runs passed in {time.time() - t0:.1f} s")
    sample = make(SCEN[6][1], fake(SCEN[6][2], []))[0][0]
    print(json.dumps(sample, ensure_ascii=False, indent=1)[:1800])

    # plans over 3 shards
    specs = [spec(k, i) for k in range(3) for i in range(SHARD)]
    assert spec(2, 17) == spec(2, 17)
    kinds = Counter(x["kind"] for x in specs)
    print("kinds:", {k: f"{v / len(specs):.1%}" for k, v in kinds.most_common()})
    print("follow-ups among write and fix:", f"{sum(x['followup'] for x in specs) / (kinds['write'] + kinds['fix']):.1%}")
    print("categories:", dict(Counter(SEEDS[x["seed"]][0] for x in specs).most_common()))
    print("bugs:", dict(Counter(x["bug"] for x in specs if x["bug"])), "refactor:",
          dict(Counter(x["variant"] for x in specs if x["variant"])))
    print(f"seeds used: {len({x['seed'] for x in specs})} of {len(SEEDS)}; styles {len({x['style'] for x in specs})}")
    print("\nsample test prompt:\n" + test_prompt(SEEDS[0][2], SEEDS[0][1]))
