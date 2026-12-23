"""Structured output (JSON) in Turkish. Code samples the task (extract fields from a short text, classify a text,
convert a plain list, fill a form), one of 40 schema templates with Turkish keys, the labels and absent fields the
text must carry, the format instruction and whether key order is stated. The teacher writes the user's request, the
source text and the JSON in one call; code assembles the user turn (request, text, format block), validates the JSON
against the schema with the small validator below, checks key order where stated, labels, nulls for absent fields,
item counts, that extracted values occur in the source text, and no code fence. Module interface used by gen_run:
VERSION, SHARD, n_shards, spec, make."""
from __future__ import annotations

import datetime as dt
import json
import random
import re

import gen_common as G

VERSION = "structured_v1"
SHARD = 1000
N_SHARDS = 60


def n_shards():
    return N_SHARDS


# ---------------------------------------------------------------- schema builders
def S(**kw):
    return {"type": "string", **kw}


def I(lo=None, hi=None):
    d = {"type": "integer"}
    if lo is not None:
        d["minimum"] = lo
    if hi is not None:
        d["maximum"] = hi
    return d


def N(lo=0):
    return {"type": "number", "minimum": lo}


def B():
    return {"type": "boolean"}


def D():
    return {"type": "string", "format": "date"}


def T():
    return {"type": "string", "format": "time"}


def E(*vals):
    return {"type": "string", "enum": list(vals)}


def A(item, lo=1, hi=None):
    d = {"type": "array", "items": item, "minItems": lo}
    if hi is not None:
        d["maxItems"] = hi
    return d


def O(*pairs):
    return {"type": "object", "properties": dict(pairs), "required": [k for k, _ in pairs], "additionalProperties": False}


def opt(x):
    y = dict(x, type=[x["type"], "null"])
    if "enum" in y:
        y["enum"] = y["enum"] + [None]
    return y


def _total(o):
    return abs(sum(u["adet"] * u["birim_fiyat"] for u in o["urunler"]) - o["toplam_tutar"]) < 0.011


def _grades(o):
    return all((s["not"] >= 50) == (s["durum"] == "geçti") for s in o["ogrenciler"])


def _stars(o):
    return {"olumlu": o["yildiz"] >= 4, "olumsuz": o["yildiz"] <= 2, "nötr": o["yildiz"] == 3}[o["duygu"]]


def _after(a, b):
    return lambda o: o[a] is None or o[b] is None or o[b] > o[a]


WEEKDAYS = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
LEVEL = ["düşük", "orta", "yüksek"]
MOOD = ["olumlu", "olumsuz", "nötr"]

# (name, task, domain for the teacher, schema, free string keys, rule)
TEMPLATES = [
    # extraction
    ("etkinlik", "cikarim", "bir etkinlik duyurusu (konser, söyleşi, atölye, sergi açılışı)",
     O(("etkinlik_adi", S()), ("tarih", D()), ("saat", T()), ("yer", S()), ("ucret", opt(N())), ("kayit_gerekli", B())), (), None),
    ("is_ilani", "cikarim", "bir iş ilanı",
     O(("pozisyon", S()), ("sirket", S()), ("sehir", S()), ("calisma_sekli", E("tam zamanlı", "yarı zamanlı", "uzaktan", "hibrit")),
       ("deneyim_yili", opt(I(0, 30))), ("son_basvuru", opt(D()))), (), None),
    ("kiralik", "cikarim", "bir kiralık daire ilanı",
     O(("oda_sayisi", S()), ("metrekare", I(20, 400)), ("kira", N()), ("depozito", opt(N())), ("semt", S()), ("esyali", B())), (), None),
    ("randevu", "cikarim", "bir randevu hatırlatma mesajı (kuaför, dişçi, banka, servis)",
     O(("kisi", S()), ("kurum", S()), ("tarih", D()), ("saat", T()), ("not", opt(S()))), ("not",), None),
    ("siparis", "cikarim", "bir online alışveriş sipariş onayı; toplam tutar ürünlerin adet ile birim fiyat çarpımlarının toplamına eşit olsun",
     O(("siparis_no", S()), ("urunler", A(O(("urun_adi", S()), ("adet", I(1, 50)), ("birim_fiyat", N())), 1, 5)),
       ("toplam_tutar", N()), ("teslimat_ilcesi", opt(S()))), (), _total),
    ("fatura", "cikarim", "bir fatura bildirimi mesajı",
     O(("fatura_turu", E("elektrik", "su", "doğalgaz", "internet", "telefon")), ("abone_no", S()), ("tutar", N()),
       ("son_odeme_tarihi", D()), ("gecikme_var", B())), (), None),
    ("ucus", "cikarim", "bir uçuş bilgilendirme e-postası",
     O(("ucus_no", S()), ("kalkis", S()), ("varis", S()), ("tarih", D()), ("kalkis_saati", T()), ("bagaj_kg", opt(I(0, 50)))), (), None),
    ("tarif", "cikarim", "bir yemek tarifinin giriş paragrafı ve malzemeleri",
     O(("yemek_adi", S()), ("kisi_sayisi", I(1, 20)), ("hazirlik_dakika", I(5, 300)), ("malzemeler", A(S(), 2, 10)),
       ("zorluk", E("kolay", "orta", "zor"))), (), None),
    ("kitap", "cikarim", "bir kitap tanıtım yazısı",
     O(("kitap_adi", S()), ("yazar", S()), ("yayinevi", opt(S())), ("sayfa_sayisi", opt(I(20, 2000))), ("basim_yili", I(1900, 2027))), (), None),
    ("toplanti", "cikarim", "bir toplantı tutanağı özeti",
     O(("tarih", D()), ("katilimcilar", A(S(), 2, 8)), ("kararlar", A(S(), 1, 5)), ("sonraki_toplanti", opt(D()))), ("kararlar",), None),
    ("arac_ilani", "cikarim", "ikinci el bir araba ilanı",
     O(("marka", S()), ("model", S()), ("yil", I(1990, 2027)), ("kilometre", I(0, 500000)),
       ("yakit", E("benzin", "dizel", "LPG", "elektrik", "hibrit")), ("vites", E("manuel", "otomatik")), ("fiyat", N())), (), None),
    ("veteriner", "cikarim", "bir veteriner kliniği randevu notu",
     O(("hayvan_adi", S()), ("tur", E("kedi", "köpek", "kuş", "tavşan", "diğer")), ("sahip", S()), ("tarih", D()), ("saat", T()),
       ("sikayet", opt(S()))), ("sikayet",), None),
    ("kurs", "cikarim", "bir kursa kayıt onay mesajı",
     O(("ogrenci", S()), ("kurs_adi", S()), ("baslangic", D()), ("haftalik_saat", I(1, 40)), ("ucret", N()),
       ("odeme", E("peşin", "taksitli"))), (), None),
    ("hava", "cikarim", "bir günlük hava durumu bülteni",
     O(("sehir", S()), ("tarih", D()), ("en_yuksek", I(-30, 50)), ("en_dusuk", I(-40, 40)),
       ("durum", E("güneşli", "parçalı bulutlu", "bulutlu", "yağmurlu", "karlı", "sisli")), ("ruzgar_kmh", opt(I(0, 150)))),
     (), lambda o: o["en_yuksek"] >= o["en_dusuk"]),
    ("mac", "cikarim", "bir futbol ya da basketbol maçı haberi",
     O(("ev_sahibi", S()), ("deplasman", S()), ("ev_sahibi_skor", I(0, 200)), ("deplasman_skor", I(0, 200)), ("tarih", D()),
       ("salon_veya_stadyum", opt(S()))), (), None),
    ("kargo", "cikarim", "bir kargo takip bildirimi",
     O(("takip_no", S()), ("gonderici", S()), ("alici_sehir", S()),
       ("durum", E("hazırlanıyor", "yolda", "dağıtımda", "teslim edildi")), ("tahmini_teslim", opt(D()))), (), None),
    # classification
    ("yorum", "siniflandirma", "bir e-ticaret sitesine yazılmış müşteri yorumu ve verdiği yıldız; olumlu yorum 4 ya da 5, "
     "olumsuz yorum 1 ya da 2, nötr yorum 3 yıldız",
     O(("duygu", E(*MOOD)), ("konu", E("ürün kalitesi", "kargo", "fiyat", "müşteri hizmetleri", "iade")), ("yildiz", I(1, 5)),
       ("anahtar_ifadeler", A(S(), 1, 4))), ("yildiz",), _stars),
    ("destek", "siniflandirma", "bir internet ya da telefon şirketine gelen destek talebi",
     O(("kategori", E("fatura", "teknik arıza", "hesap", "iptal", "bilgi talebi")), ("aciliyet", E(*LEVEL)),
       ("musteri_adi", opt(S()))), (), None),
    ("eposta", "siniflandirma", "iş yerinde gelen bir e-posta",
     O(("tur", E("iş teklifi", "toplantı daveti", "şikâyet", "teşekkür", "bilgi isteği", "hatırlatma")), ("yanit_gerekli", B()),
       ("gonderen", opt(S()))), (), None),
    ("haber", "siniflandirma", "kısa bir haber metni",
     O(("kategori", E("ekonomi", "spor", "kültür sanat", "teknoloji", "sağlık", "eğitim", "çevre")),
       ("kapsam", E("yerel", "ulusal", "uluslararası")), ("yer", opt(S()))), (), None),
    ("restoran", "siniflandirma", "bir restoran hakkında yazılmış değerlendirme",
     O(("lezzet", E("iyi", "orta", "kötü")), ("servis", E("iyi", "orta", "kötü")), ("fiyat", E("ucuz", "makul", "pahalı")),
       ("tekrar_gelir", B())), (), None),
    ("niyet", "siniflandirma", "bir işletmeye gönderilmiş kısa müşteri mesajı",
     O(("niyet", E("randevu alma", "randevu iptali", "fiyat sorma", "adres sorma", "şikâyet", "teşekkür")),
       ("ton", E("resmi", "samimi")), ("istenen_tarih", opt(D()))), (), None),
    ("gonderi", "siniflandirma", "bir sosyal medya gönderisi",
     O(("konu", E("seyahat", "yemek", "spor", "teknoloji", "alışveriş", "aile")), ("duygu", E(*MOOD)),
       ("etiketler", A(S(), 1, 4))), (), None),
    ("ariza", "siniflandirma", "bir beyaz eşya servisine yazılmış arıza bildirimi",
     O(("cihaz", E("çamaşır makinesi", "buzdolabı", "bulaşık makinesi", "fırın", "klima", "kombi")), ("belirti", S()),
       ("garanti", E("garantili", "garanti dışı", "bilinmiyor")), ("aciliyet", E(*LEVEL))), (), None),
    # list conversion
    ("alisveris", "donusturme", "bir alışveriş listesi",
     O(("urunler", A(O(("urun", S()), ("miktar", N()), ("birim", E("kg", "gram", "adet", "litre", "paket"))), 3, 8))), (), None),
    ("ders", "donusturme", "haftalık ders programı notları",
     O(("dersler", A(O(("gun", E(*WEEKDAYS[:5])), ("saat", T()), ("ders", S())), 3, 8))), (), None),
    ("harcama", "donusturme", "bir haftanın harcama notları",
     O(("para_birimi", E("TL")), ("harcamalar", A(O(("tarih", D()), ("aciklama", S()), ("tutar", N())), 3, 8))), (), None),
    ("rehber", "donusturme", "telefon rehberinden kopyalanmış kişiler",
     O(("kisiler", A(O(("ad", S()), ("telefon", S()), ("sehir", opt(S()))), 3, 7))), (), None),
    ("yapilacak", "donusturme", "bir yapılacaklar listesi",
     O(("gorevler", A(O(("gorev", S()), ("son_tarih", opt(D())), ("oncelik", E(*LEVEL))), 3, 8))), (), None),
    ("stok", "donusturme", "bir depo sayım listesi",
     O(("urunler", A(O(("urun_kodu", S()), ("urun_adi", S()), ("adet", I(0, 100000)), ("raf", S())), 3, 8))), (), None),
    ("notlar", "donusturme", "bir sınıfın sınav notları; 50 ve üstü geçer, altı kalır",
     O(("ders", S()), ("ogrenciler", A(O(("ad", S()), ("not", I(0, 100)), ("durum", E("geçti", "kaldı"))), 3, 8))), (), _grades),
    ("kitaplik", "donusturme", "evdeki kitapların listesi",
     O(("kitaplar", A(O(("baslik", S()), ("yazar", S()), ("yil", opt(I(1800, 2027)))), 3, 8))), (), None),
    ("tur", "donusturme", "gün gün bir gezi programı",
     O(("tur_adi", S()), ("gunler", A(O(("gun_no", I(1, 15)), ("sehir", S()), ("etkinlikler", A(S(), 1, 4))), 3, 7))), (), None),
    ("fikstur", "donusturme", "bir amatör ligin maç programı",
     O(("lig", S()), ("maclar", A(O(("tarih", D()), ("saat", T()), ("ev_sahibi", S()), ("deplasman", S())), 3, 8))), (), None),
    # forms
    ("uyelik", "form", "bir spor salonu ya da kütüphane üyelik formu",
     O(("ad_soyad", S()), ("eposta", opt(S())), ("telefon", opt(S())), ("dogum_tarihi", opt(D())), ("sehir", S()),
       ("ilgi_alanlari", A(S(), 1, 5)), ("bulten", B())), (), None),
    ("gonderim", "form", "bir kargo gönderim formu",
     O(("gonderici", O(("ad", S()), ("sehir", S()))), ("alici", O(("ad", S()), ("sehir", S()), ("ilce", opt(S())))),
       ("paket", O(("agirlik_kg", N()), ("kirilacak", B()))), ("teslim", E("adrese teslim", "şubeden teslim"))), (), None),
    ("otel", "form", "bir otel rezervasyon formu",
     O(("misafir", S()), ("giris", D()), ("cikis", D()), ("yetiskin", I(1, 8)), ("cocuk", I(0, 6)),
       ("oda_tipi", E("tek kişilik", "çift kişilik", "aile odası", "süit")), ("ozel_istek", opt(S()))), ("ozel_istek",),
     _after("giris", "cikis")),
    ("arac_kiralama", "form", "bir araç kiralama formu",
     O(("ad_soyad", S()), ("alis_yeri", S()), ("alis_tarihi", D()), ("iade_tarihi", D()),
       ("sinif", E("ekonomik", "orta", "SUV", "minibüs")), ("ek_surucu", B()), ("cocuk_koltugu", B())), (),
     _after("alis_tarihi", "iade_tarihi")),
    ("basvuru", "form", "bir iş başvuru formu",
     O(("ad_soyad", S()), ("pozisyon", S()), ("deneyim_yili", I(0, 40)),
       ("egitim", O(("okul", S()), ("bolum", S()), ("mezuniyet_yili", opt(I(1970, 2027))))),
       ("diller", A(O(("dil", S()), ("seviye", E("başlangıç", "orta", "ileri"))), 1, 4))), (), None),
    ("iade", "form", "bir online mağazanın iade talep formu",
     O(("siparis_no", S()), ("urun", S()), ("neden", E("hasarlı geldi", "yanlış ürün", "beden uymadı", "vazgeçtim", "eksik parça")),
       ("tercih", E("para iadesi", "değişim")), ("aciklama", opt(S()))), ("aciklama",), None),
]
assert len(TEMPLATES) == 40 and len({t[0] for t in TEMPLATES}) == 40

NAMES = ["Elif Kaya", "Zeynep Arslan", "Defne Yıldız", "Ayşe Demir", "Merve Çelik", "Selin Aydın", "Ece Şahin", "İrem Koç",
         "Derya Öztürk", "Yusuf Kılıç", "Mehmet Aksoy", "Emre Polat", "Can Erdoğan", "Kerem Güneş", "Burak Doğan", "Ömer Kurt",
         "Hasan Özdemir", "Murat Çetin", "Onur Taş", "Tolga Bulut", "Deniz Ateş", "Umut Karaca", "Barış Ünal", "Gül Tekin",
         "Nur Yalçın", "Sevgi Uçar", "Kemal Bozkurt", "Şule Duman", "Tarık Sezer", "Yasemin Acar", "Zehra Işık", "Hatice Oral"]
CITIES = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Adana", "Konya", "Gaziantep", "Kayseri", "Eskişehir", "Trabzon",
          "Samsun", "Diyarbakır", "Mersin", "Denizli", "Sakarya", "Erzurum", "Malatya", "Van", "Çanakkale", "Edirne", "Muğla"]
REGISTERS = {
    "cikarim": ["resmi bir e-posta", "kısa bir SMS", "bir web sayfasındaki duyuru", "bir arkadaşa yazılmış mesaj", "bir gazete ilanı"],
    "siniflandirma": ["günlük konuşma dili", "öfkeli ve aceleyle yazılmış", "kibar ve resmi", "kısa ve dağınık", "ayrıntılı ve sakin"],
    "donusturme": ["telefonun not uygulamasına aceleyle yazılmış", "düzenli ve tutarlı", "kısaltmalar içeren", "elle yazılmış bir notun dökümü"],
    "form": ["telefonda konuşur gibi", "kısa bir mesajla", "resmi bir dille", "samimi ve biraz dağınık"],
}
SYSTEMS = [
    "Cevabını yalnızca geçerli bir JSON nesnesi olarak ver. Açıklama, kod bloğu ya da ek metin yazma.",
    "Yapılandırılmış veri modundasın: çıktın yalnızca istenen şemaya uyan JSON olsun, başka hiçbir şey yazma.",
    "Kullanıcının istediği bilgileri JSON biçiminde döndür. JSON dışında metin, açıklama ya da kod bloğu ekleme.",
    "Yalnızca JSON üret. Şemadaki anahtarları aynen kullan, metinde olmayan bilgiyi uydurma.",
    "Çıktı olarak tek bir JSON nesnesi ver; Markdown, kod bloğu ya da yorum kullanma.",
]
TEXT_BLOCKS = ["Metin:\n{t}", "\"\"\"\n{t}\n\"\"\"", "{t}", "---\n{t}\n---"]
LIST_BLOCKS = ["Liste:\n{t}", "{t}", "\"\"\"\n{t}\n\"\"\""]
WORDS = {"cikarim": (50, 140), "siniflandirma": (25, 110), "form": (40, 130)}
SPEC_KEYS = ("template", "task", "labels", "absent", "n_items", "order_stated", "fmt", "indent", "register", "names", "city",
             "year", "sys_i", "block_i", "fmt_first")


def spec(k, i):
    r = random.Random(f"{VERSION}-{k}-{i}")
    name, task, _, schema, _, _ = r.choice(TEMPLATES)
    props = schema["properties"]
    labels = {key: r.choice(p["enum"]) for key, p in props.items() if p.get("enum") and None not in p["enum"]}
    nullable = [key for key, p in props.items() if isinstance(p["type"], list)]
    absent = [key for key in nullable if r.random() < 0.4]
    arr = next((p for p in props.values() if p["type"] == "array" and p["items"]["type"] == "object"), None)
    n_items = r.randint(arr["minItems"], min(arr.get("maxItems", 8), 7)) if task == "donusturme" and arr else None
    return {"id": f"{VERSION}-{k:05d}-{i:04d}", "template": name, "task": task, "labels": labels, "absent": absent,
            "n_items": n_items, "order_stated": r.random() < 0.5 and len(props) >= 3, "fmt": r.choice(["schema", "keys", "example"]),
            "indent": r.choice([None, None, 2]), "register": r.choice(REGISTERS[task]), "names": r.sample(NAMES, 3),
            "city": r.choice(CITIES), "year": r.choice([2025, 2026, 2026, 2027]), "sys_i": r.randrange(len(SYSTEMS)),
            "block_i": r.randrange(len(TEXT_BLOCKS)), "fmt_first": r.random() < 0.3}


def template(s):
    return next(t for t in TEMPLATES if t[0] == s["template"])


# ---------------------------------------------------------------- validator (the JSON Schema subset the templates use)
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


def _is(x, t):
    if t == "null":
        return x is None
    if t in ("integer", "number") and isinstance(x, bool):
        return False
    return isinstance(x, _TYPES[t])


def validate(schema, x, path="$"):
    """None when x matches schema, else '<path>: <problem>'. Supports type (one or a list), properties, required,
    additionalProperties false, items, enum, minItems, maxItems, minimum, maximum, minLength, maxLength, pattern and
    format date (YYYY-MM-DD, a real calendar day) and time (HH:MM)."""
    types = schema.get("type")
    types = types if isinstance(types, list) else [types] if types else []
    if types and not any(_is(x, t) for t in types):
        return f"{path}: type"
    if x is None:
        return None if "null" in types or not types else f"{path}: null"
    if "enum" in schema and x not in schema["enum"]:
        return f"{path}: enum"
    if isinstance(x, str):
        if len(x) < schema.get("minLength", 0) or len(x) > schema.get("maxLength", 10 ** 9):
            return f"{path}: length"
        if "pattern" in schema and not re.search(schema["pattern"], x):
            return f"{path}: pattern"
        f = schema.get("format")
        if f == "date":
            try:
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", x):
                    raise ValueError
                dt.date.fromisoformat(x)
            except ValueError:
                return f"{path}: date"
        if f == "time" and not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", x):
            return f"{path}: time"
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if "minimum" in schema and x < schema["minimum"]:
            return f"{path}: minimum"
        if "maximum" in schema and x > schema["maximum"]:
            return f"{path}: maximum"
    if isinstance(x, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            if k not in x:
                return f"{path}.{k}: missing"
        if schema.get("additionalProperties") is False:
            extra = [k for k in x if k not in props]
            if extra:
                return f"{path}.{extra[0]}: extra"
        for k, v in x.items():
            if k in props:
                e = validate(props[k], v, f"{path}.{k}")
                if e:
                    return e
    if isinstance(x, list):
        if len(x) < schema.get("minItems", 0) or len(x) > schema.get("maxItems", 10 ** 9):
            return f"{path}: items"
        for j, v in enumerate(x):
            e = validate(schema.get("items", {}), v, f"{path}[{j}]")
            if e:
                return e
    return None


_SERVER_KEYS = {"type", "properties", "required", "additionalProperties", "items", "enum", "minItems", "maxItems"}


def server_schema(p):
    """The schema without the keywords the constrained decoder may not support (formats, bounds, patterns); the
    validator checks those afterwards."""
    out = {}
    for k, v in p.items():
        if k == "properties":
            out[k] = {name: server_schema(sub) for name, sub in v.items()}
        elif k == "items":
            out[k] = server_schema(v)
        elif k in _SERVER_KEYS:
            out[k] = v
    return out


# ---------------------------------------------------------------- the user turn: format block
def _tname(p):
    t = p["type"][0] if isinstance(p["type"], list) else p["type"]
    if p.get("enum"):
        return "şunlardan biri: " + ", ".join(v for v in p["enum"] if v is not None)
    if p.get("format") == "date":
        return "tarih (YYYY-AA-GG)"
    if p.get("format") == "time":
        return "saat (SS:DD)"
    if t == "array":
        it = p["items"]
        return "liste; her öğe " + (("bir nesne: " + ", ".join(f"{k} ({_tname(v)})" for k, v in it["properties"].items()))
                                   if it["type"] == "object" else _tname(it))
    if t == "object":
        return "nesne: " + ", ".join(f"{k} ({_tname(v)})" for k, v in p["properties"].items())
    return {"string": "metin", "integer": "tam sayı", "number": "sayı", "boolean": "true ya da false"}[t]


def _example(p):
    t = p["type"][0] if isinstance(p["type"], list) else p["type"]
    if p.get("enum"):
        return " | ".join(v for v in p["enum"] if v is not None)
    if p.get("format") == "date":
        return "YYYY-AA-GG"
    if p.get("format") == "time":
        return "SS:DD"
    if t == "array":
        return [_example(p["items"])]
    if t == "object":
        return {k: _example(v) for k, v in p["properties"].items()}
    return {"string": "...", "integer": 0, "number": 0.0, "boolean": False}[t]


def _has(schema, pred):
    if pred(schema):
        return True
    return any(_has(v, pred) for v in schema.get("properties", {}).values()) or \
        ("items" in schema and _has(schema["items"], pred))


def format_block(s, schema):
    if s["fmt"] == "schema":
        lines = ["Şu JSON şemasına uy:", json.dumps(schema, ensure_ascii=False)]
    elif s["fmt"] == "keys":
        lines = ["JSON nesnesinde şu anahtarlar olsun:"] + [f"- {k}: {_tname(p)}" for k, p in schema["properties"].items()]
    else:
        lines = ["Çıktı şu yapıda olsun:", json.dumps(_example(schema), ensure_ascii=False)]
    if s["order_stated"]:
        lines.append("Anahtarları tam olarak bu sırayla yaz: " + ", ".join(schema["properties"]) + ".")
    if _has(schema, lambda p: p.get("format") == "date"):
        lines.append("Tarihleri YYYY-AA-GG biçiminde yaz.")
    if _has(schema, lambda p: isinstance(p.get("type"), list)):
        lines.append("Metinde geçmeyen bilgiler için null yaz.")
    return "\n".join(lines)


# ---------------------------------------------------------------- the teacher's prompt
GEN_SYS = ("Türkçe yapılandırılmış çıktı verisi hazırlayan titiz bir editörsün. Yazdığın metinler gerçek hayattan alınmış "
           "gibi doğal ve akıcı olmalı; çeviri kokan ifadeler kullanma. JSON çıktısı şemaya tam olarak uymalı.")
TASK_TEXT = {
    "cikarim": "Görev: metinden bilgi çıkarma.",
    "siniflandirma": "Görev: metni sınıflandırma ve birkaç bilgiyi ayıklama.",
    "donusturme": "Görev: düz bir listeyi JSON'a dönüştürme.",
    "form": "Görev: bir kişinin anlattıklarından form doldurma.",
}


def gen_prompt(s):
    name, task, domain, schema, _, _ = template(s)
    lo, hi = WORDS.get(task, (0, 0))
    L = [TASK_TEXT[task], f"Konu: {domain}.", "Üç alan dolduracaksın: metin, istek, cikti.", ""]
    if task == "donusturme":
        L.append(f"metin: Tam {s['n_items']} satırlık düz bir liste yaz; her satır bir öğe olsun, boş satır bırakma. Üslup: "
                 f"{s['register']}. Liste JSON'a ya da tabloya benzemesin, satır başlarında numara ya da işaret kullanma.")
    elif task == "form":
        L.append(f"metin: Bir kişinin formu doldurmak için gereken bilgileri kendi ağzından anlattığı {lo} ile {hi} kelimelik "
                 f"bir metin. Üslup: {s['register']}.")
    else:
        L.append(f"metin: {lo} ile {hi} kelimelik gerçekçi bir Türkçe metin. Üslup: {s['register']}.")
    L.append("Metinde sayıları rakamla, saatleri 14.30 gibi, tarihleri gün, ay adı ve yılla (12 Mart " f"{s['year']} gibi) yaz. "
             f"Gerekirse şu adları kullan: {', '.join(s['names'])}; şehir gerekirse {s['city']} olsun.")
    if s["labels"]:
        lab = "; ".join(f"{k} = {v}" for k, v in s["labels"].items())
        L.append(f"Metinden şu değerler açıkça anlaşılsın: {lab}.")
    present = [k for k, p in schema["properties"].items() if isinstance(p["type"], list) and k not in s["absent"]]
    if present:
        L.append(f"Şu bilgiler metinde mutlaka geçsin: {', '.join(present)}.")
    if s["absent"]:
        L.append(f"Şu bilgiler metinde hiç geçmesin: {', '.join(s['absent'])}.")
    L.append("istek: Bir kullanıcının bu " + ("listeyi JSON'a dönüştürmeyi" if task == "donusturme" else "formu doldurmayı"
             if task == "form" else "metni sınıflandırmayı" if task == "siniflandirma" else "metinden bilgileri çıkarmayı") +
             " isteyen bir ya da iki cümlelik doğal isteği. Metni, şemayı ya da anahtar adlarını isteğe yazma; onları ben "
             "ekleyeceğim.")
    rules = ["cikti: Şemaya tam uyan JSON nesnesi. Metindeki değerleri metinde geçtiği gibi aynen yaz; tarihleri YYYY-AA-GG, "
             "saatleri SS:DD biçiminde yaz."]
    if s["labels"]:
        rules.append("Bu alanlarda yukarıdaki değerleri aynen kullan.")
    if s["absent"]:
        rules.append(f"{s['absent'][0]} alanının değeri null olsun." if len(s["absent"]) == 1 else
                     f"{', '.join(s['absent'])} alanlarının değerleri null olsun.")
    if task == "donusturme":
        rules.append(f"Listede tam {s['n_items']} öğe olsun, sıraları metindeki gibi kalsın.")
    L.append(" ".join(rules))
    L += ["", "Şema:", json.dumps(schema, ensure_ascii=False), "",
          "Başlık, emoji ya da kod bloğu kullanma. Yalnızca şu anahtarları olan bir JSON nesnesi döndür: metin, istek, cikti."]
    return "\n".join(L)


def wrapper_schema(schema):
    return {"type": "object", "properties": {"metin": {"type": "string"}, "istek": {"type": "string"},
                                             "cikti": server_schema(schema)},
            "required": ["metin", "istek", "cikti"], "additionalProperties": False}


# ---------------------------------------------------------------- checks
MONTHS = ["ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık"]


def date_in_text(iso, text):
    d = dt.date.fromisoformat(iso)
    f = G.fold(text)
    if iso in text or d.strftime("%d.%m.%Y") in text or f"{d.day}.{d.month}.{d.year}" in text:
        return True
    nums = G.all_numbers(text, 1)
    return str(d.year) in f and d.day in nums and (G.has_word(f, [MONTHS[d.month - 1]]) or d.month in nums)


def time_in_text(hm, text):
    h, m = int(hm[:2]), hm[3:]
    if re.search(rf"(?<!\d)0?{h}[:.]{m}(?!\d)", text):
        return True
    return m == "00" and bool(re.search(rf"\bsaat\s+0?{h}(?![\d:.,]\d)", text, re.I))


def leaves(schema, x, free, key=""):
    """(schema, value, key) of every scalar leaf."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(schema["properties"][k], v, free, k)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(schema["items"], v, free, key)
    else:
        yield schema, x, key


def values_in_text(schema, obj, text, free):
    nums = None
    for p, v, key in leaves(schema, obj, free):
        if v is None or isinstance(v, bool) or p.get("enum") or key in free:
            continue
        if p.get("format") == "date":
            if not date_in_text(v, text):
                return f"date {key}"
        elif p.get("format") == "time":
            if not time_in_text(v, text):
                return f"time {key}"
        elif isinstance(v, str):
            if not G.has_span_loose(text, v):
                return f"string {key}"
        elif isinstance(v, (int, float)) and v != 0:
            nums = nums if nums is not None else G.all_numbers(text, 1)
            if round(float(v), 6) not in nums:
                return f"number {key}"
    return None


def check(s, d, raw):
    """None when the generated example passes, else the reason."""
    name, task, _, schema, free, rule = template(s)
    metin, istek, out = d["metin"].strip(), d["istek"].strip(), d["cikti"]
    if "```" in raw:
        return "code_fence"
    if not isinstance(out, dict):
        return "cikti_not_object"
    if not (10 <= len(istek) <= 300) or "{" in istek or G.bad_form(istek):
        return "istek_form"
    if task == "donusturme":
        lines = [ln for ln in metin.split("\n") if ln.strip()]
        if len(lines) != s["n_items"] or G.EMOJI.search(metin) or "```" in metin or "|" in metin:
            return "metin_list_form"
    else:
        n = len(metin.split())
        lo, hi = WORDS[task]
        if not (lo * 0.7 <= n <= hi * 1.3) or G.bad_form(metin, newlines=True):
            return "metin_form"
    if validate(schema, out):
        return "schema_invalid"
    if any(isinstance(v, str) and ("```" in v or "\n" in v) for _, v, _ in leaves(schema, out, ())):
        return "value_form"
    if s["order_stated"] and list(out) != list(schema["properties"]):
        return "key_order"
    if any(out.get(k) != v for k, v in s["labels"].items()):
        return "label_mismatch"
    if any(out.get(k) is not None for k in s["absent"]):
        return "absent_not_null"
    if any(out.get(k) is None for k, p in schema["properties"].items() if isinstance(p["type"], list) and k not in s["absent"]):
        return "present_is_null"
    if task == "donusturme":
        arr = next(v for k, v in out.items() if schema["properties"][k]["type"] == "array")
        if len(arr) != s["n_items"]:
            return "item_count"
    if values_in_text(schema, out, metin, set(free)):
        return "value_not_in_text"
    if rule and not rule(out):
        return "rule"
    if len(json.dumps(out, ensure_ascii=False)) > 2500:
        return "too_long"
    return None


def user_turn(s, d, schema):
    task = s["task"]
    blocks = LIST_BLOCKS if task == "donusturme" else TEXT_BLOCKS
    tb = blocks[s["block_i"] % len(blocks)].format(t=d["metin"].strip())
    fb = format_block(s, schema)
    return "\n\n".join([d["istek"].strip(), fb, tb] if s["fmt_first"] else [d["istek"].strip(), tb, fb])


def make(s, chat):
    schema = template(s)[3]
    try:
        raw = chat([{"role": "system", "content": GEN_SYS}, {"role": "user", "content": gen_prompt(s)}], 1100, 0.7,
                   wrapper_schema(schema))
        d, _ = G.extract_json(raw)
        if not (isinstance(d.get("metin"), str) and isinstance(d.get("istek"), str) and "cikti" in d):
            raise ValueError("shape")
    except (ValueError, json.JSONDecodeError):
        return [], "gen_parse"
    why = check(s, d, raw)
    if why:
        return [], why
    out = d["cikti"]
    reply = json.dumps(out, ensure_ascii=False, indent=s["indent"])
    row = {"id": s["id"], "kind": s["task"],
           "messages": [{"role": "system", "content": SYSTEMS[s["sys_i"]]}, {"role": "user", "content": user_turn(s, d, schema)},
                        {"role": "assistant", "content": reply}],
           "schema": schema, "spec": {k: s[k] for k in SPEC_KEYS}}
    return [row], "kept"
