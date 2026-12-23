"""Multi-turn Turkish tool calling under the ufakzeka persona (made by ufak AI). Code fixes everything that can be
checked: a library of 48 everyday tools (snake_case names, Turkish descriptions, JSON Schema parameters) with
deterministic mock executors, and per conversation the offered tools (the needed ones plus distractors, 2 to 6), the
scenario (one call; two calls in sequence where the second uses the first result; two parallel calls in one turn; a
call after asking the user for a missing required value; no call because the request is chit-chat, general knowledge
or outside the offered tools; a tool error or empty result handled honestly), the ground-truth arguments, an optional
follow-up turn (a second call with one changed value, or thanks) and the user style. The teacher only writes
language: the user messages (every planned value must be findable in them, a value planned as missing must not be),
the clarifying question, the final answers (the key result values must appear; a number found neither in the tool
results nor in the user text must not) and the no-call replies (no pretended call, action or result). The call itself
is asked of the teacher as JSON and must equal the planned call: same tool, arguments equal after normalisation, no
argument outside the schema, valid enum values. The stored call is the planned call rendered canonically and the
stored tool message is the executor's output. Rows use the standard structure that the native chat template renders
into its own tool-call blocks: a "tools" list of function specs, assistant messages with "tool_calls", and "tool"
messages with the result as a JSON string. Module interface used by gen_run: VERSION, SHARD, n_shards, spec, make."""
from __future__ import annotations

import ast
import datetime as dt
import json
import math
import operator
import random
import re

import chat_spec as C
import gen_common as G
from chat_spec import PERSONA

VERSION = "tools_v1"
SHARD = 1000
N_SHARDS = 80
BUDGET = 3800                     # estimated prompt tokens plus max_tokens per call; the server allows 4096
U_MAX, U_TEMP = 150, 1.0          # user turn
CALL_MAX, CALL_TEMP = 320, 0.0    # tool-call JSON
A_MAX, A_TEMP = 320, 0.6          # assistant text
ASK_MAX, THANKS_MAX = 110, 90


def n_shards():
    return N_SHARDS


# ---------------------------------------------------------------- shared tables
MONTHS = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]
WEEKDAYS = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
# name: (latitude, longitude, phone area code, districts)
CITIES = {
    "İstanbul": (41.01, 28.98, "212", ["Kadıköy", "Beşiktaş", "Üsküdar", "Bakırköy", "Şişli", "Fatih"]),
    "Ankara": (39.93, 32.86, "312", ["Çankaya", "Keçiören", "Yenimahalle", "Mamak"]),
    "İzmir": (38.42, 27.14, "232", ["Karşıyaka", "Bornova", "Konak", "Buca"]),
    "Bursa": (40.19, 29.06, "224", ["Nilüfer", "Osmangazi", "Yıldırım"]),
    "Antalya": (36.90, 30.70, "242", ["Muratpaşa", "Konyaaltı", "Kepez"]),
    "Adana": (37.00, 35.32, "322", ["Seyhan", "Çukurova"]),
    "Konya": (37.87, 32.48, "332", ["Selçuklu", "Meram"]),
    "Gaziantep": (37.07, 37.38, "342", ["Şahinbey", "Şehitkamil"]),
    "Kayseri": (38.73, 35.48, "352", ["Melikgazi", "Kocasinan"]),
    "Eskişehir": (39.78, 30.52, "222", ["Odunpazarı", "Tepebaşı"]),
    "Trabzon": (41.00, 39.72, "462", ["Ortahisar", "Akçaabat"]),
    "Samsun": (41.29, 36.33, "362", ["Atakum", "İlkadım"]),
    "Diyarbakır": (37.91, 40.24, "412", ["Bağlar", "Kayapınar"]),
    "Erzurum": (39.90, 41.27, "442", ["Yakutiye", "Palandöken"]),
    "Mersin": (36.80, 34.63, "324", ["Yenişehir", "Mezitli"]),
    "Denizli": (37.78, 29.09, "258", ["Pamukkale", "Merkezefendi"]),
    "Van": (38.49, 43.38, "432", ["İpekyolu", "Tuşba"]),
    "Çanakkale": (40.15, 26.41, "286", ["Kepez", "Kalabaklı"]),
    "Malatya": (38.35, 38.31, "422", ["Battalgazi", "Yeşilyurt"]),
    "Sivas": (39.75, 37.02, "346", ["Kılavuz", "Esentepe"]),
}
CITY_NAMES = sorted(CITIES)
FIRST = ["Ayşe", "Mehmet", "Elif", "Mustafa", "Zeynep", "Ahmet", "Fatma", "Emre", "Merve", "Can", "Selin", "Burak", "Esra",
         "Murat", "Deniz", "Hakan", "Gamze", "Oğuz", "Seda", "Kerem"]
LAST = ["Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Yıldız", "Aydın", "Öztürk", "Arslan", "Doğan", "Koç", "Kurt",
        "Polat", "Aksoy", "Erdem"]
GROCERY = ["süt", "ekmek", "yumurta", "domates", "peynir", "zeytin", "deterjan", "makarna", "pirinç", "elma", "muz",
           "yoğurt", "çay", "şeker", "patates", "soğan", "mercimek", "tereyağı"]
EVENTS = ["Diş hekimi randevusu", "Proje toplantısı", "Veli toplantısı", "Kuaför randevusu", "Spor salonu",
          "Araç muayenesi", "Doktor kontrolü", "Kitap kulübü buluşması", "Banka görüşmesi", "Annemle akşam yemeği"]
REMINDERS = ["faturayı öde", "ilacını al", "annemi ara", "kuru temizlemeden ceketi al", "kira ödemesini yap",
             "çiçekleri sula", "kargoyu teslim al", "pasaport fotoğrafı çektir"]
SMS = ["Eve geç geleceğim, beni beklemeyin", "Toplantı yarına ertelendi", "Akşam yemeğe geliyorum",
       "Anahtarı komşuya bıraktım", "Yoldayım, birazdan oradayım", "Kitabını yarın getiriyorum"]
SUBJECTS = ["Toplantı saati", "Rapor hakkında", "Hafta sonu planı", "Fatura bilgisi", "Kitap önerisi", "Doğum günü daveti"]
BODIES = ["Toplantıyı öğleden sonraya alabilir miyiz", "Raporu yarın akşama kadar gönderiyorum",
          "Hafta sonu pikniğe gelmek ister misin", "Kitabı okuyup bitirdim, çok beğendim",
          "Cumartesi akşamı sizi yemeğe bekleriz", "Faturanın bir kopyasını bana iletebilir misin"]
NOTE_TITLES = ["Kitap önerileri", "Tatil planı", "Toplantı notları", "Tarif fikirleri", "Ev işleri", "Hediye fikirleri"]
NOTE_BODIES = ["Annemin doğum günü için çiçek ve kitap al", "Pazartesi sunumu için slaytları bitir",
               "Banyo musluğu için tesisatçıyı ara", "Kışlık montları kuru temizlemeye götür",
               "Haftaya pazar günü pikniğe gidilecek"]
NOTES = {"tatil": ("Tatil planı", "Ağustosta Ege kıyısında bir hafta, otel bütçesi araştırılacak"),
         "toplantı": ("Toplantı notları", "Pazartesi sunumu için slaytlar bitirilecek, bütçe tablosu güncellenecek"),
         "tarif": ("Tarif fikirleri", "Fırında sebzeli tavuk ve mercimek köftesi denenecek"),
         "hediye": ("Hediye fikirleri", "Babama kitap, kardeşime kulaklık alınacak"),
         "kitap": ("Kitap önerileri", "Arkadaşların önerdiği romanlar okunacak")}
MUSIC = ["sakin piyano", "Türk halk müziği", "türkü", "caz", "klasik müzik", "enstrümantal çalışma müziği", "rock",
         "Türk sanat müziği", "akustik gitar"]
STREETS = ["Cumhuriyet", "Atatürk", "İstiklal", "Gazi", "İnönü", "Hürriyet", "Barış", "Zafer"]
PLACES = ["Cumhuriyet Meydanı", "Belediye binası", "Otogar", "Devlet Hastanesi", "Çarşı", "Sahil parkı"]
STOPS = ["Hastane durağı", "Üniversite durağı", "Otogar durağı", "Belediye durağı", "Stadyum durağı", "Sahil durağı",
         "Çarşı durağı"]
LINES = ["12A", "45", "7K", "33", "19", "E2", "101", "8B", "26"]
BUS_CO = ["Mavi Yol Turizm", "Kuzey Ekspres", "Ova Seyahat", "Yıldız Hatları", "Göl Turizm", "Ufuk Seyahat"]
PHARM = ["Şifa", "Hayat", "Deva", "Sağlık", "Merkez", "Yıldız", "Güven", "Umut"]
HOTEL_P = ["Çınar", "Liman", "Bahar", "Yeşil Vadi", "Kale", "Martı", "Zeytin", "Lale"]
HOTEL_S = ["Otel", "Butik Otel", "Pansiyon", "Konak Otel"]
REST_P = ["Lezzet", "Köşe", "Bahar", "Çınar", "Liman", "Avlu", "Asmalı", "Kardeşler", "Tarihi", "Yeşil"]
REST_S = {"kebab": ["Kebap Salonu", "Ocakbaşı"], "fish": ["Balık Evi", "Balıkçısı"], "homestyle": ["Lokantası", "Ev Yemekleri"],
          "vegetarian": ["Bahçe Mutfağı", "Yeşil Sofra"], "pide": ["Pide Salonu", "Pidecisi"], "breakfast": ["Kahvaltı Evi", "Serpme Kahvaltı"]}
MOVIES = ["Kayıp Mevsim", "Rüzgârın Ardından", "Son Tren", "Mavi Kapı", "Uzak Ada", "Gece Bekçisi", "Küçük Kaptan",
          "Sessiz Liman"]
RECIPES = {"tavuk": ["Fırında Tavuk Baget", "Tavuk Sote", "Tavuklu Pilav"],
           "mercimek": ["Mercimek Çorbası", "Mercimek Köftesi", "Yeşil Mercimek Yemeği"],
           "patlıcan": ["Karnıyarık", "İmam Bayıldı", "Patlıcan Musakka"],
           "ıspanak": ["Ispanaklı Börek", "Yumurtalı Ispanak", "Ispanak Kavurma"],
           "nohut": ["Nohut Yemeği", "Humus", "Nohutlu Pilav"],
           "yumurta": ["Menemen", "Çılbır", "Yumurtalı Ekmek"],
           "kabak": ["Mücver", "Zeytinyağlı Kabak", "Kabak Graten"],
           "kıyma": ["Izgara Köfte", "Kıymalı Pide", "Kıymalı Makarna"]}
PRODUCTS = {"kablosuz kulaklık": 1500, "elektrikli süpürge": 6500, "çamaşır makinesi": 22000, "hava fritözü": 3800,
            "çaydanlık": 1200, "ütü": 1800, "blender": 2200, "akıllı saat": 4500, "bisiklet kaskı": 900,
            "kahve makinesi": 5200}
STOCKS = {"KZENJ": ("Kuzey Enerji", 48.0), "MVLMN": ("Mavi Liman Lojistik", 126.0), "OVAGD": ("Ova Gıda", 31.5),
          "YSVDT": ("Yeşil Vadi Tarım", 17.8), "DMRKY": ("Demirkaya Çelik", 74.0), "ACKYZ": ("Açık Yazılım", 212.0)}
DICT = {"tevazu": ("isim", "alçakgönüllülük"), "müsamaha": ("isim", "hoşgörü"), "teferruat": ("isim", "ayrıntı"),
        "itina": ("isim", "özen, dikkat"), "tereddüt": ("isim", "kararsızlık, duraksama"), "aşina": ("sıfat", "tanıdık, bildik"),
        "gayret": ("isim", "çaba"), "istisna": ("isim", "kural dışı durum"), "hasret": ("isim", "özlem"),
        "müsait": ("sıfat", "uygun"), "ihtimal": ("isim", "olasılık"), "mukayese": ("isim", "karşılaştırma"),
        "tahammül": ("isim", "katlanma, dayanma"), "itimat": ("isim", "güven"), "muhtelif": ("sıfat", "çeşitli")}
TRANS = [("Günaydın", {"en": "Good morning", "de": "Guten Morgen", "fr": "Bonjour", "es": "Buenos días", "it": "Buongiorno"}),
         ("Teşekkür ederim", {"en": "Thank you", "de": "Danke", "fr": "Merci", "es": "Gracias", "it": "Grazie"}),
         ("Tuvalet nerede?", {"en": "Where is the toilet?", "de": "Wo ist die Toilette?", "fr": "Où sont les toilettes ?",
                              "es": "¿Dónde está el baño?", "it": "Dov'è il bagno?"}),
         ("Hesap lütfen", {"en": "The bill, please", "de": "Die Rechnung, bitte", "fr": "L'addition, s'il vous plaît",
                           "es": "La cuenta, por favor", "it": "Il conto, per favore"}),
         ("Bu ne kadar?", {"en": "How much is this?", "de": "Wie viel kostet das?", "fr": "Combien ça coûte ?",
                           "es": "¿Cuánto cuesta esto?", "it": "Quanto costa questo?"}),
         ("İstasyon nerede?", {"en": "Where is the station?", "de": "Wo ist der Bahnhof?", "fr": "Où est la gare ?",
                               "es": "¿Dónde está la estación?", "it": "Dov'è la stazione?"}),
         ("İyi geceler", {"en": "Good night", "de": "Gute Nacht", "fr": "Bonne nuit", "es": "Buenas noches", "it": "Buonanotte"}),
         ("Bir şişe su lütfen", {"en": "A bottle of water, please", "de": "Eine Flasche Wasser, bitte",
                                 "fr": "Une bouteille d'eau, s'il vous plaît", "es": "Una botella de agua, por favor",
                                 "it": "Una bottiglia d'acqua, per favore"})]
TZ = {"İstanbul": 3, "Tokyo": 9, "Dubai": 4, "Bakü": 4, "Pekin": 8, "Yeni Delhi": 5.5, "Taşkent": 5, "Bangkok": 7,
      "Singapur": 8, "Seul": 9, "Buenos Aires": -3, "Tahran": 3.5}   # places that keep one offset all year
NEWS = {"general": ["Belediye yeni bisiklet yolları için çalışma başlattı", "Okullarda ikinci dönem kayıtları başladı",
                    "Şehir merkezinde yeni bir park hizmete açıldı"],
        "sports": ["Kadın voleybol takımı turnuvada yarı finale yükseldi", "Şehir maratonuna yoğun katılım bekleniyor",
                   "Genç güreşçiler hazırlık kampına girdi"],
        "economy": ["Küçük işletmelere yönelik yeni destek programı açıklandı", "Tarım ürünlerinde hasat dönemi başladı",
                    "İhracatçılar yeni pazarlara açılmaya hazırlanıyor"],
        "technology": ["Üniversite öğrencileri robot yarışmasında birinci oldu", "Öğrenciler için ücretsiz kodlama kursları başlıyor",
                       "Kamu hizmetlerinde yeni mobil başvuru dönemi başladı"],
        "health": ["Uzmanlar kış aylarında bol su içmeyi öneriyor", "Hastanelerde yeni randevu sistemi deneniyor",
                   "Okullarda sağlıklı beslenme haftası etkinlikleri yapıldı"],
        "culture": ["Şehir tiyatrosu yeni sezonu üç yeni oyunla açıyor", "Kitap fuarı bu yıl daha çok yayınevini ağırlıyor",
                    "Halk müziği konserine yoğun ilgi gösterildi"]}
KB = {"yıllık izin": "Yıllık izin talepleri en az 7 gün önceden insan kaynakları formuyla yapılır; 5 yılı dolduran çalışanın izni 20 gündür.",
      "masraf iadesi": "Masraf iadesi için fiş ya da fatura ay sonuna kadar sisteme yüklenir; ödeme takip eden ayın 15'inde yapılır.",
      "uzaktan çalışma": "Haftada en fazla 2 gün uzaktan çalışılabilir; günler yöneticiyle birlikte belirlenir.",
      "aidat": "Apartman aidatı her ayın 10'una kadar yönetimin hesabına yatırılır.",
      "otopark": "Site otoparkında her daireye bir yer ayrılmıştır; misafir araçları en fazla 24 saat kalabilir.",
      "ürün iadesi": "Mağazadan alınan ürünler 14 gün içinde faturasıyla birlikte iade edilebilir; kullanılmış ürün iade alınmaz.",
      "şifre yenileme": "Şirket hesabının şifresi 90 günde bir yenilenir; unutulan şifre için bilgi işlem birimine talep açılır."}
WEB = ["{d} halk kütüphanesi çalışma saatleri", "{c} hayvanat bahçesi giriş ücreti", "{c} kent müzesi ziyaret saatleri",
       "{d} su kesintisi", "{c} şehir içi otobüs bilet ücreti"]


def _wchoice(r, pairs):
    return r.choices([p[0] for p in pairs], weights=[p[1] for p in pairs])[0]


def D(ctx):
    return dt.date.fromisoformat(ctx["today"])


def fmt_hm(m):
    m %= 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def hm(t):
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def tr_date(iso):
    d = dt.date.fromisoformat(iso)
    return f"{d.day} {MONTHS[d.month - 1]} {d.year}"


def tr_num(v):
    """A number the Turkish way for prompts and hints: 1.500, 43,21, 0,0231."""
    v = float(v)
    neg, v = v < 0, abs(v)
    if v.is_integer():
        s = f"{int(v):,}".replace(",", ".")
    else:
        s = f"{v:,.2f}" if v >= 1 else f"{v:.4f}".rstrip("0")
        s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    return ("-" if neg else "") + s


def road_km(a, b):
    (la1, lo1), (la2, lo2) = CITIES[a][:2], CITIES[b][:2]
    p1, p2, dl, dn = math.radians(la1), math.radians(la2), math.radians(la2 - la1), math.radians(lo2 - lo1)
    h = math.sin(dl / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dn / 2) ** 2
    return int(round(2 * 6371 * math.asin(math.sqrt(h)) * 1.25))


def rname(r):
    return f"{r.choice(FIRST)} {r.choice(LAST)}"


def rcity(r, but=None):
    return r.choice([c for c in CITY_NAMES if c != but])


def rdate(r, ctx, lo=1, hi=45):
    return (D(ctx) + dt.timedelta(days=r.randint(lo, hi))).isoformat()


def rtime(r, lo=7, hi=22):
    return f"{r.randint(lo, hi):02d}:{r.choice([0, 15, 30, 45]):02d}"


def rphone(r):
    return f"05{r.choice(['32', '33', '35', '42', '44', '52', '55', '05', '06', '07'])} {r.randint(100, 999)} {r.randint(10, 99)} {r.randint(10, 99)}"


_AF = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def af(s):
    """Turkish case folding, then the Turkish letters mapped to plain Latin, so typed-without-Turkish-letters text matches."""
    return G.fold(str(s)).translate(_AF)


def email_of(name):
    return re.sub(r"[^a-z.]", "", af(name).replace(" ", ".")) + "@ornek.com.tr"


RATES = {"USD": 43.2, "EUR": 50.1, "GBP": 57.4, "CHF": 53.6, "JPY": 0.29, "SAR": 11.5, "AZN": 25.4}  # lira per unit, mock
FX = sorted(RATES)


def fx(ctx, cur):
    if cur == "TRY":
        return 1.0
    return RATES[cur] * (1 + random.Random(f"{ctx['seed']}-fx-{cur}").uniform(-0.02, 0.02))


def gold_gram(ctx):
    return 5900 * (1 + random.Random(f"{ctx['seed']}-gold").uniform(-0.03, 0.03))


# ---------------------------------------------------------------- parameters
TYPE = {"num": "number", "int": "integer", "bool": "boolean", "list": "array"}
ASK = {"city": ["şehir", "nere", "hangi il"], "date": ["tarih", "hangi gün", "ne zaman", "günü"], "time": ["saat", "kaçta"],
       "num": ["kaç", "ne kadar", "miktar", "tutar"], "int": ["kaç"], "name": ["kim", "isim", "ismi", "adı"],
       "phone": ["numara", "telefon"], "email": ["adres", "e-posta", "posta"], "id": ["numara", "kod"],
       "text": ["ne yaz", "mesaj", "içerik", "ne olsun"], "place": ["nere", "konum", "adres"], "bool": ["onay"]}


def P(kind, desc, label, enum=None, alias=None, ask=None, askable=True, default=None):
    """A parameter: JSON Schema type and description, plus the kind (how values are checked), the Turkish label used
    in prompts, Turkish aliases for enum values ('*' at the end: any word starting so), words a clarifying question
    about it would use, whether a scenario may leave it for the assistant to ask, and its default when omitted."""
    return {"kind": kind, "type": TYPE.get(kind, "string"), "description": desc, "label": label, "enum": enum,
            "alias": alias or {}, "ask": list(ask or []) + ASK.get(kind, []) + [label], "askable": askable,
            "default": default}


def lite(p):
    return {"kind": p["kind"], "label": p["label"], "alias": p["alias"]}


TOOLS = {}


def tool(name, desc, params, required, sample, run, keys, brief, errors=("service_down",), empty=None, live=True,
         group=None):
    """Register a tool. sample(r, ctx) gives planned arguments (a '_focus' key is a plan hint, not an argument);
    run(args, r, ctx) gives the mock result; keys(args, result, focus) lists the values a final answer must carry;
    brief is the user's goal in Turkish (or a function of args and focus); errors are the failure modes a scenario
    may plan; empty is the list field an 'empty' failure returns empty; live tools need data the model cannot know."""
    TOOLS[name] = {"name": name, "desc": desc, "params": params, "required": list(required), "sample": sample, "run": run,
                   "keys": keys, "brief": brief, "errors": tuple(errors) + (("empty",) if empty else ()), "empty": empty,
                   "live": live, "group": group or name}


def fn_spec(t):
    """The standard function spec offered to the model (name, description, JSON Schema parameters)."""
    props = {}
    for k, p in t["params"].items():
        d = {"type": p["type"], "description": p["description"]}
        if p["enum"]:
            d["enum"] = list(p["enum"])
        if p["type"] == "array":
            d["items"] = {"type": "string"}
        props[k] = d
    return {"type": "function", "function": {"name": t["name"], "description": t["desc"],
                                             "parameters": {"type": "object", "properties": props, "required": list(t["required"])}}}


# ---------------------------------------------------------------- executors and the tool library
MONTH_T = [6, 7, 10, 15, 20, 25, 28, 28, 24, 18, 12, 8]
CITY_DT = {"Erzurum": -8, "Van": -5, "Sivas": -5, "Kayseri": -4, "Konya": -3, "Ankara": -2, "Eskişehir": -2, "Malatya": -1,
           "Antalya": 4, "Mersin": 4, "Adana": 4, "İzmir": 2, "Diyarbakır": 1}
DAY_OFF = {"today": 0, "tomorrow": 1, "day_after": 2}


def run_weather(a, r, ctx):
    d = D(ctx) + dt.timedelta(days=DAY_OFF[a.get("day", "today")])
    t = MONTH_T[d.month - 1] + CITY_DT.get(a["city"], 0) + r.randint(-3, 3)
    pool = ["karlı", "bulutlu", "parçalı bulutlu", "güneşli"] if t <= 2 else \
        ["güneşli", "parçalı bulutlu", "bulutlu", "yağmurlu", "sağanak yağışlı", "rüzgârlı"]
    cond = r.choice(pool)
    rain = r.randint(60, 95) if cond in ("yağmurlu", "sağanak yağışlı", "karlı") else r.randint(0, 30)
    return {"city": a["city"], "date": d.isoformat(), "condition": cond, "temperature_c": t, "high_c": t + r.randint(1, 4),
            "low_c": t - r.randint(3, 7), "rain_chance_pct": rain, "wind_kmh": r.randint(5, 35)}


tool("get_weather", "Bir şehir için bugünün, yarının ya da öbür günün hava durumu tahminini verir.",
     {"city": P("city", "Şehir adı, örneğin İzmir.", "şehir"),
      "day": P("enum", "Hangi gün: today (bugün), tomorrow (yarın) ya da day_after (öbür gün). Verilmezse bugün.", "gün",
               enum=["today", "tomorrow", "day_after"], default="today",
               alias={"today": ["bugün"], "tomorrow": ["yarın"], "day_after": ["öbür gün", "yarından sonra"]})},
     ["city"], lambda r, ctx: {"city": rcity(r), **({"day": r.choice(["today", "tomorrow", "day_after"])} if r.random() < 0.7 else {})},
     run_weather, lambda a, res, f: [("num", res["temperature_c"], "derece"), ("str", res["condition"])],
     "hava durumunu öğrenmek istiyor")

CUR = ["TRY"] + FX
CUR_ALIAS = {"TRY": ["lira", "TL"], "USD": ["dolar"], "EUR": ["euro", "avro"], "GBP": ["sterlin"], "CHF": ["frank"],
             "JPY": ["yen"], "SAR": ["riyal"], "AZN": ["manat"]}


def s_currency(r, ctx):
    o = r.choice(FX)
    x = r.random()
    pair = ("TRY", o) if x < 0.4 else (o, "TRY") if x < 0.85 else tuple(r.sample(FX, 2))
    return {"amount": r.choice([50, 100, 200, 250, 500, 750, 1000, 1500, 2000, 5000, 10000]), "from_currency": pair[0],
            "to_currency": pair[1]}


def run_currency(a, r, ctx):
    f, t = fx(ctx, a["from_currency"]), fx(ctx, a["to_currency"])
    return {"amount": a["amount"], "from_currency": a["from_currency"], "to_currency": a["to_currency"],
            "rate": round(f / t, 4), "inverse_rate": round(t / f, 4), "result": round(a["amount"] * f / t, 2)}


tool("convert_currency", "Bir para tutarını güncel kurla başka bir para birimine çevirir.",
     {"amount": P("num", "Çevrilecek tutar.", "tutar"),
      "from_currency": P("enum", "Kaynak para birimi kodu.", "elindeki para birimi", enum=CUR, alias=CUR_ALIAS),
      "to_currency": P("enum", "Hedef para birimi kodu.", "çevrilecek para birimi", enum=CUR, alias=CUR_ALIAS)},
     ["amount", "from_currency", "to_currency"], s_currency, run_currency,
     lambda a, res, f: [("num", res["result"], CUR_ALIAS[a["to_currency"]][0])],
     "bir para tutarının başka bir para birimine çevrilince ne ettiğini öğrenmek istiyor", group="fx")


def run_rate(a, r, ctx):
    v = fx(ctx, a["currency"])
    dec = 4 if v < 1 else 2
    return {"currency": a["currency"], "buy_try": round(v * 0.995, dec), "sell_try": round(v * 1.005, dec), "updated_at": ctx["now"]}


tool("get_exchange_rate", "Bir döviz kurunun Türk lirası karşılığındaki güncel alış ve satış fiyatını verir.",
     {"currency": P("enum", "Döviz kodu.", "döviz", enum=FX, alias={k: CUR_ALIAS[k] for k in FX})},
     ["currency"], lambda r, ctx: {"currency": r.choice(FX)}, run_rate,
     lambda a, res, f: [("num", res["buy_try"], "lira alış"), ("num", res["sell_try"], "lira satış")],
     "bir döviz kurunun bugünkü alış ve satış fiyatını öğrenmek istiyor", group="fx")

GOLD_M = {"gram": 1.0, "quarter": 1.64, "half": 3.28, "full": 6.56}


def run_gold(a, r, ctx):
    sell = round(gold_gram(ctx) * GOLD_M[a["kind"]], 2)
    return {"kind": a["kind"], "buy_try": round(sell * 0.985, 2), "sell_try": sell, "updated_at": ctx["now"]}


tool("get_gold_price", "Altının güncel alış ve satış fiyatını lira olarak verir.",
     {"kind": P("enum", "Altın türü: gram, quarter (çeyrek), half (yarım) ya da full (tam).", "altın türü",
                enum=list(GOLD_M), alias={"gram": ["gram"], "quarter": ["çeyrek"], "half": ["yarım"], "full": ["tam"]})},
     ["kind"], lambda r, ctx: {"kind": r.choice(list(GOLD_M))}, run_gold,
     lambda a, res, f: [("num", res["sell_try"], "lira satış")], "altın fiyatını öğrenmek istiyor")

CALC_BRIEF = ["{0} ile {1} sayılarının çarpımını soruyor", "{0}, {1} ve {2} sayılarının toplamını soruyor",
              "{0} sayısının yüzde {1} kadarının kaç ettiğini soruyor", "{0} sayısının {1} sayısına bölümünü soruyor",
              "{0} eksi {1} işleminin sonucunun {2} ile çarpımını soruyor"]
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calc(expr):
    """Value of a plain arithmetic expression (numbers, + - * / and brackets); ValueError for anything else."""
    e = str(expr).replace("×", "*").replace("÷", "/").replace("x", "*").replace("X", "*")
    if len(e) > 120:
        raise ValueError("long")
    e = re.sub(r"(\d),(\d)", r"\1.\2", e)

    def ev(n):
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        raise ValueError("expr")
    try:
        return float(ev(ast.parse(e, mode="eval").body))
    except (SyntaxError, ZeroDivisionError, TypeError) as ex:
        raise ValueError("expr") from ex


def s_calc(r, ctx):
    a, b, c = r.randint(12, 950), r.randint(3, 60), r.randint(2, 40)
    form = r.randrange(5)
    expr = [f"{a} * {b}", f"{a} + {b} + {c}", f"{a} * {b} / 100", f"{a * c} / {c}", f"({a} - {b}) * {c}"][form]
    return {"expression": expr, "_focus": form}


tool("calculate", "Dört işlemli bir aritmetik ifadeyi hesaplar, örneğin (120 - 15) * 3.",
     {"expression": P("expr", "Hesaplanacak ifade; sayılar ve + - * / ( ) kullanılır.", "sayılar", askable=False)},
     ["expression"], s_calc, lambda a, r, ctx: {"expression": a["expression"], "result": round(calc(a["expression"]), 4)},
     lambda a, res, f: [("num", res["result"])],
     lambda a, f: CALC_BRIEF[f].format(*re.findall(r"\d+", a["expression"])), errors=(), live=False)

UNITS = {"km": ("len", 1000.0, ["kilometre", "km"]), "m": ("len", 1.0, ["metre"]), "cm": ("len", 0.01, ["santimetre", "santim", "cm"]),
         "mi": ("len", 1609.344, ["mil"]), "ft": ("len", 0.3048, ["fit", "feet", "ayak"]), "in": ("len", 0.0254, ["inç"]),
         "kg": ("mass", 1.0, ["kilogram", "kilo", "kg"]), "g": ("mass", 0.001, ["gram"]), "lb": ("mass", 0.45359237, ["libre", "pound"]),
         "oz": ("mass", 0.028349523125, ["ons"]), "l": ("vol", 1.0, ["litre"]), "ml": ("vol", 0.001, ["mililitre", "ml"]),
         "gal": ("vol", 3.785411784, ["galon"]), "c": ("temp", None, ["santigrat", "celsius"]), "f": ("temp", None, ["fahrenhayt", "fahrenheit"])}


def s_units(r, ctx):
    dim = r.choice(["len", "mass", "vol", "temp"])
    fr, to = r.sample([u for u, v in UNITS.items() if v[0] == dim], 2)
    vals = {"c": [0, 18, 25, 37, 100, 180], "f": [32, 50, 68, 98.6, 212, 350]}.get(fr, [1, 2, 3, 5, 10, 12, 25, 50, 100, 250, 1.5, 2.5])
    return {"value": r.choice(vals), "from_unit": fr, "to_unit": to}


def run_units(a, r, ctx):
    v, f, t = a["value"], a["from_unit"], a["to_unit"]
    if UNITS[f][0] == "temp":
        out = v * 9 / 5 + 32 if f == "c" else (v - 32) * 5 / 9
    else:
        out = v * UNITS[f][1] / UNITS[t][1]
    return {"value": v, "from_unit": f, "to_unit": t, "result": round(out, 4)}


UNIT_ALIAS = {u: v[2] for u, v in UNITS.items()}
tool("convert_units", "Uzunluk, ağırlık, hacim ve sıcaklık birimlerini birbirine çevirir.",
     {"value": P("num", "Çevrilecek değer.", "değer"),
      "from_unit": P("enum", "Kaynak birim.", "birim", enum=list(UNITS), alias=UNIT_ALIAS),
      "to_unit": P("enum", "Hedef birim.", "istenen birim", enum=list(UNITS), alias=UNIT_ALIAS)},
     ["value", "from_unit", "to_unit"], s_units, run_units, lambda a, res, f: [("num", res["result"], UNIT_ALIAS[a["to_unit"]][0])],
     "bir ölçüyü başka bir birime çevirmek istiyor", errors=(), live=False)

tool("add_calendar_event", "Kullanıcının takvimine yeni bir etkinlik ekler.",
     {"title": P("text", "Etkinliğin adı.", "etkinlik adı"), "date": P("date", "Tarih, YYYY-AA-GG biçiminde.", "tarih"),
      "time": P("time", "Başlangıç saati, SS:DD biçiminde.", "saat")},
     ["title", "date", "time"], lambda r, ctx: {"title": r.choice(EVENTS), "date": rdate(r, ctx), "time": rtime(r)},
     lambda a, r, ctx: {"status": "created", "event_id": f"EV{r.randint(10000, 99999)}", **a},
     lambda a, res, f: [("date", a["date"]), ("time", a["time"])], "takvimine bir etkinlik eklenmesini istiyor",
     errors=("service_down", "permission"), live=True, group="calendar")


def run_events(a, r, ctx):
    ts = sorted(r.sample(range(8 * 4, 21 * 4), r.randint(1, 3)))
    return {"date": a["date"], "events": [{"time": fmt_hm(t * 15), "title": x} for t, x in zip(ts, r.sample(EVENTS, len(ts)))]}


tool("list_calendar_events", "Belirli bir gündeki takvim etkinliklerini listeler.",
     {"date": P("date", "Tarih, YYYY-AA-GG biçiminde.", "tarih")},
     ["date"], lambda r, ctx: {"date": rdate(r, ctx, 0, 20)}, run_events,
     lambda a, res, f: [("str", res["events"][0]["title"]), ("time", res["events"][0]["time"])],
     "belli bir gün takviminde neler olduğunu soruyor", errors=("service_down", "permission"), empty="events")

tool("create_reminder", "Belirli bir tarih ve saatte çalacak bir hatırlatıcı kurar.",
     {"text": P("text", "Hatırlatılacak şey.", "hatırlatma"), "date": P("date", "Tarih, YYYY-AA-GG biçiminde.", "tarih"),
      "time": P("time", "Saat, SS:DD biçiminde.", "saat")},
     ["text", "date", "time"], lambda r, ctx: {"text": r.choice(REMINDERS), "date": rdate(r, ctx, 1, 20), "time": rtime(r)},
     lambda a, r, ctx: {"status": "scheduled", "reminder_id": f"RM{r.randint(10000, 99999)}", **a},
     lambda a, res, f: [("date", a["date"]), ("time", a["time"])], "bir hatırlatıcı kurulmasını istiyor", group="calendar")

tool("set_timer", "Dakika cinsinden bir geri sayım zamanlayıcısı başlatır.",
     {"minutes": P("int", "Süre, dakika.", "süre (dakika)")},
     ["minutes"], lambda r, ctx: {"minutes": r.choice([3, 5, 7, 10, 12, 15, 20, 25, 30, 40, 45, 60, 90])},
     lambda a, r, ctx: {"status": "started", "minutes": a["minutes"], "ends_at": fmt_hm(hm(ctx["now"]) + a["minutes"])},
     lambda a, res, f: [("num", a["minutes"], "dakika")], "bir zamanlayıcı kurulmasını istiyor", group="clock")

tool("set_alarm", "Belirtilen saate bir alarm kurar.",
     {"time": P("time", "Alarm saati, SS:DD biçiminde.", "saat"), "label": P("text", "İsteğe bağlı alarm notu.", "not", askable=False)},
     ["time"], lambda r, ctx: {"time": rtime(r, 5, 9) if r.random() < 0.7 else rtime(r)},
     lambda a, r, ctx: {"status": "set", "alarm_id": f"AL{r.randint(1000, 9999)}", "time": a["time"]},
     lambda a, res, f: [("time", a["time"])], "bir alarm kurulmasını istiyor", group="clock")

LANG_ALIAS = {"en": ["İngilizce"], "de": ["Almanca"], "fr": ["Fransızca"], "es": ["İspanyolca"], "it": ["İtalyanca"]}


def s_trans(r, ctx):
    return {"text": r.choice(TRANS)[0], "target_language": r.choice(sorted(LANG_ALIAS))}


def run_trans(a, r, ctx):
    tr = next(d for t, d in TRANS if t == a["text"])
    return {"text": a["text"], "target_language": a["target_language"], "translation": tr[a["target_language"]]}


tool("translate_text", "Kısa bir metni Türkçeden başka bir dile çevirir.",
     {"text": P("text", "Çevrilecek Türkçe metin.", "çevrilecek ifade"),
      "target_language": P("enum", "Hedef dil kodu.", "dil", enum=sorted(LANG_ALIAS), alias=LANG_ALIAS)},
     ["text", "target_language"], s_trans, run_trans, lambda a, res, f: [("exact", res["translation"])],
     "kısa bir Türkçe ifadenin başka bir dile çevirisini istiyor", live=False)

tool("lookup_word", "Türkçe bir kelimenin sözlük anlamını verir.",
     {"word": P("str", "Anlamı aranan kelime.", "kelime")},
     ["word"], lambda r, ctx: {"word": r.choice(sorted(DICT))},
     lambda a, r, ctx: {"word": a["word"], "word_type": DICT[a["word"]][0], "meaning": DICT[a["word"]][1]},
     lambda a, res, f: [("text", res["meaning"])], "bir kelimenin anlamını sözlükten öğrenmek istiyor",
     errors=("service_down", "not_found"), live=False)


def s_trip(r, ctx):
    a = rcity(r)
    return {"from_city": a, "to_city": rcity(r, a), "date": rdate(r, ctx, 1, 30)}


def run_bus(a, r, ctx):
    km = road_km(a["from_city"], a["to_city"])
    trips = [{"company": r.choice(BUS_CO), "departure": fmt_hm(dep), "duration_min": max(40, int(km / 72 * 60) + r.randint(-20, 30)),
              "price": max(250, int(round(km * 1.8 + r.randint(-60, 60), -1)))} for dep in sorted(r.sample(range(24, 96), 3))
             for dep in [dep * 15]]
    return {"from_city": a["from_city"], "to_city": a["to_city"], "date": a["date"], "trips": trips}


def run_train(a, r, ctx):
    km = road_km(a["from_city"], a["to_city"])
    trips = [{"train": r.choice(["Ekspres", "Bölgesel"]), "departure": fmt_hm(dep * 15),
              "duration_min": max(40, int(km / 60 * 60) + r.randint(-15, 40)), "price": max(150, int(round(km * 1.2 + r.randint(-40, 40), -1)))}
             for dep in sorted(r.sample(range(24, 92), 2))]
    return {"from_city": a["from_city"], "to_city": a["to_city"], "date": a["date"], "trips": trips}


TRIP_P = {"from_city": P("city", "Kalkış şehri.", "nereden", ask=["nereden"]),
          "to_city": P("city", "Varış şehri.", "nereye", ask=["nereye"]), "date": P("date", "Yolculuk tarihi, YYYY-AA-GG.", "tarih")}
TRIP_KEYS = lambda a, res, f: [("time", res["trips"][0]["departure"]), ("num", res["trips"][0]["price"], "lira")]  # noqa: E731
tool("search_bus_trips", "İki şehir arasındaki şehirlerarası otobüs seferlerini listeler.", dict(TRIP_P),
     ["from_city", "to_city", "date"], s_trip, run_bus, TRIP_KEYS,
     "iki şehir arasındaki otobüs seferlerini öğrenmek istiyor; en erken seferin saatini ve fiyatını merak ediyor",
     empty="trips", group="intercity")
tool("search_train_trips", "İki şehir arasındaki tren seferlerini listeler.", dict(TRIP_P),
     ["from_city", "to_city", "date"], s_trip, run_train, TRIP_KEYS,
     "iki şehir arasındaki tren seferlerini öğrenmek istiyor; en erken seferin saatini ve fiyatını merak ediyor",
     empty="trips", group="intercity")


def run_flight(a, r, ctx):
    f = rcity(r)
    sched = r.randint(6 * 4, 23 * 4) * 15
    status = r.choice(["zamanında", "rötarlı", "kalkış yaptı", "iniş yaptı"])
    est = sched + (r.choice([20, 35, 45, 60, 90]) if status == "rötarlı" else 0)
    return {"flight_number": a["flight_number"], "from": f, "to": rcity(r, f), "scheduled_departure": fmt_hm(sched),
            "estimated_departure": fmt_hm(est), "status": status, "gate": f"{r.choice('ABCDE')}{r.randint(1, 30)}"}


tool("get_flight_status", "Uçuş numarasına göre bir uçuşun güncel durumunu verir.",
     {"flight_number": P("id", "Uçuş numarası, örneğin XY 1234.", "uçuş numarası")},
     ["flight_number"], lambda r, ctx: {"flight_number": f"{r.choice('BDFHJKMNPRSV')}{r.choice('BDFHJKMNPRSV')} {r.randint(100, 2999)}"},
     run_flight, lambda a, res, f: [("text", res["status"]), ("time", res["estimated_departure"])],
     "bir uçuşun durumunu öğrenmek istiyor", errors=("service_down", "not_found"))

CUISINE_ALIAS = {"kebab": ["kebap*"], "fish": ["balık"], "homestyle": ["ev yemeği", "esnaf lokantası"],
                 "vegetarian": ["vejetaryen"], "pide": ["pide*"], "breakfast": ["kahvaltı"]}


def s_place_city(r, ctx):
    c = rcity(r)
    return c, r.choice(CITIES[c][3])


def s_rest(r, ctx):
    c, d = s_place_city(r, ctx)
    return {"city": c, "district": d, "cuisine": r.choice(sorted(CUISINE_ALIAS))}


def run_rest(a, r, ctx):
    names = [f"{p} {r.choice(REST_S[a['cuisine']])}" for p in r.sample(REST_P, 3)]
    return {"city": a["city"], "district": a["district"], "restaurants": [
        {"name": n, "rating": round(r.uniform(3.8, 4.9), 1), "price_level": r.choice(["uygun", "orta", "yüksek"]),
         "distance_km": round(r.uniform(0.2, 3.5), 1)} for n in names]}


tool("search_restaurants", "Bir şehirde ve semtte, mutfak türüne göre restoran arar.",
     {"city": P("city", "Şehir.", "şehir"), "district": P("str", "Semt ya da ilçe.", "semt", ask=["semt", "ilçe", "nere"]),
      "cuisine": P("enum", "Mutfak türü.", "mutfak türü", enum=sorted(CUISINE_ALIAS), alias=CUISINE_ALIAS)},
     ["city", "district", "cuisine"], s_rest, run_rest, lambda a, res, f: [("str", res["restaurants"][0]["name"])],
     "belli bir semtte belli türde bir restoran arıyor", empty="restaurants")


def run_recipes(a, r, ctx):
    mx = a.get("max_minutes", 90)
    return {"query": a["query"], "recipes": [{"title": t, "minutes": r.randint(10, mx) if mx < 90 else r.randint(20, 75),
                                              "servings": r.randint(2, 6)} for t in r.sample(RECIPES[a["query"]], 3)]}


tool("search_recipes", "Bir malzemeye ya da yemeğe göre tarif arar.",
     {"query": P("str", "Malzeme ya da yemek adı.", "malzeme", ask=["malzeme", "ne ile", "neyle"]),
      "max_minutes": P("int", "İsteğe bağlı en uzun hazırlama süresi, dakika.", "en fazla süre (dakika)", askable=False)},
     ["query"], lambda r, ctx: {"query": r.choice(sorted(RECIPES)), **({"max_minutes": r.choice([20, 30, 45, 60])} if r.random() < 0.4 else {})},
     run_recipes, lambda a, res, f: [("str", res["recipes"][0]["title"])], "bir malzemeyle yapılabilecek yemek tarifleri arıyor",
     empty="recipes", live=True)

tool("add_to_shopping_list", "Alışveriş listesine bir ya da daha fazla ürün ekler.",
     {"items": P("list", "Eklenecek ürünlerin adları.", "ürünler", ask=["ürün", "ne ekle"], askable=False)},
     ["items"], lambda r, ctx: {"items": r.sample(GROCERY, r.randint(1, 3))},
     lambda a, r, ctx: {"status": "added", "added": list(a["items"]), "total_items": len(a["items"]) + r.randint(0, 5)},
     lambda a, res, f: [("str", a["items"][0])], "alışveriş listesine birkaç ürün eklenmesini istiyor", group="shopping")

tool("get_shopping_list", "Alışveriş listesindeki ürünleri getirir.", {}, [], lambda r, ctx: {},
     lambda a, r, ctx: {"items": r.sample(GROCERY, r.randint(3, 6))},
     lambda a, res, f: [("str", res["items"][0]), ("str", res["items"][1])], "alışveriş listesinde neler olduğunu soruyor",
     empty="items", group="shopping")


def run_price(a, r, ctx):
    lo = round(PRODUCTS[a["product"]] * r.uniform(0.85, 1.1), -1) - 0.1
    return {"product": a["product"], "lowest_price": round(lo, 2), "highest_price": round(round(lo * r.uniform(1.2, 1.5), -1) - 0.1, 2),
            "store_count": r.randint(3, 25), "currency": "TRY"}


tool("get_product_price", "Bir ürünün mağazalardaki en düşük ve en yüksek fiyatını verir.",
     {"product": P("str", "Ürün adı.", "ürün", ask=["ürün", "hangi"])},
     ["product"], lambda r, ctx: {"product": r.choice(sorted(PRODUCTS))}, run_price,
     lambda a, res, f: [("num", res["lowest_price"], "lira")], "bir ürünün güncel fiyatını öğrenmek istiyor",
     errors=("service_down", "not_found"))


def run_order(a, r, ctx):
    st = r.choice(["hazırlanıyor", "kargoya verildi", "dağıtımda", "teslim edildi"])
    d = D(ctx) + dt.timedelta(days=(-r.randint(0, 2) if st == "teslim edildi" else r.randint(0, 4)))
    return {"order_id": a["order_id"], "status": st, "last_location": rcity(r),
            ("delivered_on" if st == "teslim edildi" else "estimated_delivery"): d.isoformat()}


tool("track_order", "Sipariş numarasına göre bir siparişin kargo durumunu verir.",
     {"order_id": P("id", "Sipariş numarası.", "sipariş numarası")},
     ["order_id"], lambda r, ctx: {"order_id": str(r.randint(10 ** 9, 10 ** 10 - 1))}, run_order,
     lambda a, res, f: [("text", res["status"])], "verdiği bir siparişin nerede olduğunu öğrenmek istiyor",
     errors=("service_down", "not_found"))

BILL_ALIAS = {"electricity": ["elektrik"], "water": ["su"], "natural_gas": ["doğalgaz", "doğal gaz"], "internet": ["internet"],
              "phone": ["telefon"]}
BILL_BASE = {"electricity": (650, 1800), "water": (200, 600), "natural_gas": (400, 2500), "internet": (350, 700), "phone": (250, 600)}


def run_bill(a, r, ctx):
    lo, hi = BILL_BASE[a["bill_type"]]
    return {"bill_type": a["bill_type"], "subscriber_no": a["subscriber_no"], "amount_due": round(r.uniform(lo, hi), 2),
            "due_date": (D(ctx) + dt.timedelta(days=r.randint(3, 20))).isoformat(), "period": MONTHS[(D(ctx).month - 2) % 12]}


tool("get_bill_balance", "Abone numarasına göre bir faturanın borç tutarını ve son ödeme tarihini verir.",
     {"bill_type": P("enum", "Fatura türü.", "fatura türü", enum=list(BILL_ALIAS), alias=BILL_ALIAS),
      "subscriber_no": P("id", "Abone numarası.", "abone numarası")},
     ["bill_type", "subscriber_no"], lambda r, ctx: {"bill_type": r.choice(list(BILL_ALIAS)), "subscriber_no": str(r.randint(10 ** 7, 10 ** 8 - 1))},
     run_bill, lambda a, res, f: [("num", res["amount_due"], "lira"), ("date", res["due_date"])],
     "bir faturasının borcunu ve son ödeme tarihini öğrenmek istiyor", errors=("service_down", "not_found"))

ACC_ALIAS = {"checking": ["vadesiz"], "savings": ["birikim", "vadeli"]}
tool("get_bank_balance", "Kullanıcının banka hesabındaki güncel bakiyeyi verir.",
     {"account": P("enum", "Hesap türü: checking (vadesiz) ya da savings (birikim).", "hesap türü", enum=list(ACC_ALIAS), alias=ACC_ALIAS)},
     ["account"], lambda r, ctx: {"account": r.choice(list(ACC_ALIAS))},
     lambda a, r, ctx: {"account": a["account"], "balance": round(r.uniform(1500, 45000) if a["account"] == "checking" else r.uniform(10000, 250000), 2),
                        "currency": "TRY", "as_of": ctx["now"]},
     lambda a, res, f: [("num", res["balance"], "lira")], "banka hesabındaki bakiyeyi öğrenmek istiyor",
     errors=("service_down", "permission"), group="bank")

tool("transfer_money", "Kayıtlı bir kişiye para gönderir. Kullanıcı gönderimi açıkça onaylamadan çağrılmaz.",
     {"recipient_name": P("name", "Alıcının adı soyadı.", "alıcı"), "amount": P("num", "Gönderilecek tutar, lira.", "tutar"),
      "confirmed": P("bool", "Kullanıcı bu gönderimi açıkça onayladıysa true.", "onay")},
     ["recipient_name", "amount", "confirmed"],
     lambda r, ctx: {"recipient_name": rname(r), "amount": r.choice([100, 150, 200, 250, 300, 500, 750, 1000, 1500, 2000]), "confirmed": True},
     lambda a, r, ctx: {"status": "completed", "reference": f"TRF{r.randint(10 ** 6, 10 ** 7 - 1)}", "recipient_name": a["recipient_name"],
                        "amount": a["amount"], "fee": 0},
     lambda a, res, f: [("num", a["amount"], "lira"), ("str", a["recipient_name"])],
     "kayıtlı bir kişiye para göndermek istiyor ve gönderimi onaylıyor", errors=("service_down", "permission"), group="bank")


def run_pharm(a, r, ctx):
    code = CITIES[a["city"]][2]
    return {"city": a["city"], "district": a["district"], "pharmacies": [
        {"name": f"{n} Eczanesi", "address": f"{r.choice(STREETS)} Cad. No: {r.randint(1, 180)}, {a['district']}",
         "phone": f"0{code} {r.randint(200, 999)} {r.randint(10, 99)} {r.randint(10, 99)}", "open_until": "08:30"}
        for n in r.sample(PHARM, 2)]}


tool("find_pharmacy_on_duty", "Bir şehir ve ilçedeki bugünün nöbetçi eczanelerini listeler.",
     {"city": P("city", "Şehir.", "şehir"), "district": P("str", "İlçe ya da semt.", "ilçe", ask=["ilçe", "semt", "nere"])},
     ["city", "district"], lambda r, ctx: dict(zip(("city", "district"), s_place_city(r, ctx))), run_pharm,
     lambda a, res, f: [("str", res["pharmacies"][0]["name"])], "nöbetçi eczane arıyor", empty="pharmacies")

NOON = [795, 798, 794, 785, 781, 784, 790, 790, 780, 768, 768, 778]          # solar noon in minutes at longitude 29, UTC+3
DAYLEN = [9.3, 10.3, 11.8, 13.2, 14.5, 15.1, 14.8, 13.7, 12.3, 10.9, 9.6, 9.1]
PRAYER = {"imsak": "imsak vakti", "gunes": "güneşin doğuşu", "ogle": "öğle ezanı", "ikindi": "ikindi ezanı",
          "aksam": "akşam ezanı", "yatsi": "yatsı ezanı"}


def run_prayer(a, r, ctx):
    d = dt.date.fromisoformat(a["date"])
    noon = NOON[d.month - 1] + round((29 - CITIES[a["city"]][1]) * 4)
    half = round(DAYLEN[d.month - 1] * 30)
    rise, sset = noon - half, noon + half
    t = {"imsak": rise - 85 + r.randint(-3, 3), "gunes": rise + r.randint(-2, 2), "ogle": noon + 6,
         "ikindi": noon + round(half * 0.62) + r.randint(-3, 3), "aksam": sset + 7, "yatsi": sset + 88 + r.randint(-3, 3)}
    return {"city": a["city"], "date": a["date"], **{k: fmt_hm(v) for k, v in t.items()}}


tool("get_prayer_times", "Bir şehir için belirli bir günün namaz vakitlerini verir.",
     {"city": P("city", "Şehir.", "şehir"), "date": P("date", "Tarih, YYYY-AA-GG.", "tarih")},
     ["city", "date"], lambda r, ctx: {"city": rcity(r), "date": rdate(r, ctx, 0, 10), "_focus": r.choice(sorted(PRAYER))},
     run_prayer, lambda a, res, f: [("time", res[f])], lambda a, f: f"{PRAYER[f]} saatini öğrenmek istiyor")


def run_quakes(a, r, ctx):
    out = []
    for _ in range(r.randint(1, 3)):
        c = rcity(r)
        out.append({"district": r.choice(CITIES[c][3]), "city": c, "magnitude": round(a["min_magnitude"] + r.uniform(0, 1.4), 1),
                    "depth_km": round(r.uniform(5, 20), 1), "date": (D(ctx) - dt.timedelta(days=r.randint(0, 2))).isoformat(),
                    "time": fmt_hm(r.randint(0, 1439))})
    return {"min_magnitude": a["min_magnitude"], "earthquakes": out}


tool("list_earthquakes", "Son iki günde olan, belirli bir büyüklüğün üstündeki depremleri listeler.",
     {"min_magnitude": P("num", "En küçük büyüklük, örneğin 3.5.", "en küçük büyüklük")},
     ["min_magnitude"], lambda r, ctx: {"min_magnitude": r.choice([2.5, 3.0, 3.5, 4.0])}, run_quakes,
     lambda a, res, f: [("str", res["earthquakes"][0]["district"]), ("num", res["earthquakes"][0]["magnitude"], "büyüklüğünde")],
     "son depremleri öğrenmek istiyor", empty="earthquakes")

NEWS_ALIAS = {"general": ["gündem"], "sports": ["spor"], "economy": ["ekonomi"], "technology": ["teknoloji"],
              "health": ["sağlık"], "culture": ["kültür", "sanat"]}
tool("get_news_headlines", "Bir kategorideki son haber başlıklarını verir.",
     {"category": P("enum", "Haber kategorisi.", "konu", enum=list(NEWS_ALIAS), alias=NEWS_ALIAS)},
     ["category"], lambda r, ctx: {"category": r.choice(list(NEWS_ALIAS))},
     lambda a, r, ctx: {"category": a["category"], "headlines": r.sample(NEWS[a["category"]], 3)},
     lambda a, res, f: [("anytext", res["headlines"])], "belli bir konudaki son haber başlıklarını öğrenmek istiyor")

tool("send_email", "Bir e-posta adresine e-posta gönderir.",
     {"to": P("email", "Alıcının e-posta adresi.", "e-posta adresi"), "subject": P("text", "Konu satırı.", "konu", ask=["konu"]),
      "body": P("text", "E-postanın metni.", "e-posta metni")},
     ["to", "subject", "body"], lambda r, ctx: {"to": email_of(rname(r)), "subject": r.choice(SUBJECTS), "body": r.choice(BODIES)},
     lambda a, r, ctx: {"status": "sent", "message_id": f"MSG{r.randint(10 ** 5, 10 ** 6 - 1)}", "to": a["to"]},
     lambda a, res, f: [("str", a["to"])], "birine e-posta gönderilmesini istiyor", errors=("service_down", "permission"),
     group="messaging")

tool("send_sms", "Bir telefon numarasına kısa mesaj gönderir.",
     {"phone_number": P("phone", "Alıcının telefon numarası.", "telefon numarası"), "message": P("text", "Mesaj metni.", "mesaj")},
     ["phone_number", "message"], lambda r, ctx: {"phone_number": rphone(r), "message": r.choice(SMS)},
     lambda a, r, ctx: {"status": "sent", "phone_number": a["phone_number"]},
     lambda a, res, f: [], "bir numaraya kısa mesaj gönderilmesini istiyor", errors=("service_down", "permission"), group="messaging")

tool("lookup_contact", "Rehberde bir kişinin telefon numarasını ve e-posta adresini bulur.",
     {"name": P("name", "Kişinin adı soyadı.", "kişi")},
     ["name"], lambda r, ctx: {"name": rname(r)},
     lambda a, r, ctx: {"name": a["name"], "phone": rphone(r), "email": email_of(a["name"])},
     lambda a, res, f: [("phone", res["phone"])], "rehberindeki bir kişinin telefon numarasını öğrenmek istiyor",
     errors=("service_down", "not_found", "permission"))

tool("create_note", "Başlığı ve içeriği olan yeni bir not kaydeder.",
     {"title": P("text", "Notun başlığı.", "not başlığı", ask=["başlık"]), "content": P("text", "Notun içeriği.", "not içeriği")},
     ["title", "content"], lambda r, ctx: {"title": r.choice(NOTE_TITLES), "content": r.choice(NOTE_BODIES)},
     lambda a, r, ctx: {"status": "saved", "note_id": f"NT{r.randint(1000, 9999)}", "title": a["title"]},
     lambda a, res, f: [("text", a["title"])], "bir not kaydedilmesini istiyor", group="notes")


def run_notes(a, r, ctx):
    t, b = NOTES[a["query"]]
    return {"query": a["query"], "notes": [{"title": t, "snippet": b, "created": (D(ctx) - dt.timedelta(days=r.randint(2, 60))).isoformat()}]}


tool("search_notes", "Kullanıcının notları arasında arama yapar.",
     {"query": P("str", "Aranacak kelime.", "aranacak konu", ask=["konu", "ne ara"])},
     ["query"], lambda r, ctx: {"query": r.choice(sorted(NOTES))}, run_notes, lambda a, res, f: [("text", res["notes"][0]["title"])],
     "notları arasında bir konuyu aratmak istiyor", empty="notes", group="notes")

tool("play_music", "Bir türe, ruh haline ya da çalma listesine göre müzik çalar.",
     {"query": P("query", "Çalınacak müziğin türü ya da tarifi.", "müzik türü", ask=["tür", "ne tür", "nasıl bir"])},
     ["query"], lambda r, ctx: {"query": r.choice(MUSIC)},
     lambda a, r, ctx: {"status": "playing", "playlist": f"{a['query']} karışık", "track_count": r.randint(15, 60)},
     lambda a, res, f: [("text", a["query"])], "müzik açılmasını istiyor")

ROOM_ALIAS = {"living_room": ["salon", "oturma odası"], "bedroom": ["yatak odası"], "kitchen": ["mutfak"], "bathroom": ["banyo"],
              "kids_room": ["çocuk odası"]}
tool("set_lights", "Evdeki bir odanın ışıklarını açar ya da kapatır; istenirse parlaklığı ayarlar.",
     {"room": P("enum", "Oda.", "oda", enum=list(ROOM_ALIAS), alias=ROOM_ALIAS, ask=["oda", "hangi"]),
      "state": P("enum", "on (aç) ya da off (kapat).", "durum", enum=["on", "off"], alias={"on": ["aç*", "yak*"], "off": ["kapat*", "söndür*"]}, askable=False),
      "brightness": P("int", "İsteğe bağlı parlaklık, yüzde 1 ile 100 arası.", "parlaklık (yüzde)", askable=False)},
     ["room", "state"], lambda r, ctx: (lambda st: {"room": r.choice(list(ROOM_ALIAS)), "state": st,
                                                    **({"brightness": r.choice([20, 40, 50, 60, 80])} if st == "on" and r.random() < 0.3 else {})})(r.choice(["on", "off"])),
     lambda a, r, ctx: {"room": a["room"], "state": a["state"], "brightness": a.get("brightness", 100 if a["state"] == "on" else 0)},
     lambda a, res, f: [("num", a["brightness"])] if "brightness" in a else [], "evdeki bir odanın ışıklarını açtırmak ya da kapattırmak istiyor",
     group="home")

tool("set_thermostat", "Evin termostatını istenen sıcaklığa ayarlar.",
     {"temperature": P("num", "Hedef sıcaklık, santigrat derece.", "sıcaklık (derece)", ask=["derece", "kaç"])},
     ["temperature"], lambda r, ctx: {"temperature": r.choice([18, 19, 20, 21, 22, 23, 24, 20.5, 21.5])},
     lambda a, r, ctx: {"status": "ok", "target_c": a["temperature"], "current_c": round(r.uniform(16, 24), 1)},
     lambda a, res, f: [("num", a["temperature"], "derece")], "evin termostatını belli bir sıcaklığa ayarlatmak istiyor", group="home")

MODE_ALIAS = {"driving": ["arabayla", "araba*", "araçla"], "walking": ["yürüyerek", "yürü*"], "transit": ["toplu taşıma", "otobüsle", "metroyla"]}


def s_route(r, ctx):
    if r.random() < 0.5:
        a = rcity(r)
        return {"origin": a, "destination": rcity(r, a), "mode": "driving"}
    a, b = r.sample(CITIES[r.choice(["İstanbul", "Ankara", "İzmir", "Bursa"])][3], 2)
    return {"origin": a, "destination": b, "mode": r.choice(["driving", "walking", "transit"])}


def run_route(a, r, ctx):
    o, d, mode = a["origin"], a["destination"], a.get("mode", "driving")
    inter = o in CITIES and d in CITIES
    km = road_km(o, d) if inter else round(r.uniform(0.8, 16), 1)
    speed = {"driving": 75 if inter else 25, "transit": 18, "walking": 4.8}[mode]
    return {"origin": o, "destination": d, "mode": mode, "distance_km": km, "duration_min": max(3, round(km / speed * 60))}


tool("get_route", "İki yer arasındaki mesafeyi ve seçilen ulaşım şekliyle tahmini süreyi verir.",
     {"origin": P("place", "Başlangıç yeri.", "nereden", ask=["nereden"]), "destination": P("place", "Varış yeri.", "nereye", ask=["nereye"]),
      "mode": P("enum", "Ulaşım şekli. Verilmezse driving.", "ulaşım şekli", enum=list(MODE_ALIAS), alias=MODE_ALIAS, default="driving", askable=False)},
     ["origin", "destination"], s_route, run_route,
     lambda a, res, f: [("num", res["distance_km"], "km"), ("dur", res["duration_min"])],
     "bir yerden başka bir yere uzaklığı ve yolun ne kadar süreceğini öğrenmek istiyor")


def run_ship(a, r, ctx):
    km = road_km(a["from_city"], a["to_city"])
    return {"from_city": a["from_city"], "to_city": a["to_city"], "weight_kg": a["weight_kg"],
            "price": round(95 + a["weight_kg"] * 14 + km * 0.04, 2), "estimated_days": 1 if km < 300 else 2 if km < 900 else 3}


tool("get_shipping_quote", "Şehirler arası bir kargo gönderisinin ücretini ve tahmini teslim süresini verir.",
     {"from_city": P("city", "Gönderen şehir.", "nereden", ask=["nereden"]), "to_city": P("city", "Alıcı şehir.", "nereye", ask=["nereye"]),
      "weight_kg": P("num", "Paketin ağırlığı, kilogram.", "ağırlık (kg)", ask=["ağırlık", "kilo"])},
     ["from_city", "to_city", "weight_kg"],
     lambda r, ctx: (lambda a: {"from_city": a, "to_city": rcity(r, a), "weight_kg": r.choice([0.5, 1, 2, 3, 5, 8, 10, 15])})(rcity(r)),
     run_ship, lambda a, res, f: [("num", res["price"], "lira"), ("num", res["estimated_days"], "gün")],
     "bir kargo gönderisinin ücretini ve kaç günde varacağını öğrenmek istiyor")


def run_hotels(a, r, ctx):
    base = r.randint(1800, 4500)
    out = []
    for p in r.sample(HOTEL_P, 3):
        night = int(round(base * r.uniform(0.7, 1.4), -1))
        out.append({"name": f"{p} {r.choice(HOTEL_S)}", "price_per_night": night, "total_price": night * a["nights"],
                    "rating": round(r.uniform(7.5, 9.6), 1)})
    return {"city": a["city"], "check_in": a["check_in"], "nights": a["nights"], "hotels": out}


tool("search_hotels", "Bir şehirde belirli tarihten başlayan konaklama için otel arar.",
     {"city": P("city", "Şehir.", "şehir"), "check_in": P("date", "Giriş tarihi, YYYY-AA-GG.", "giriş tarihi"),
      "nights": P("int", "Kaç gece.", "gece sayısı", ask=["gece", "kaç"])},
     ["city", "check_in", "nights"], lambda r, ctx: {"city": rcity(r), "check_in": rdate(r, ctx, 3, 60), "nights": r.randint(1, 5)},
     run_hotels, lambda a, res, f: [("str", res["hotels"][0]["name"]), ("num", res["hotels"][0]["total_price"], "lira")],
     "belli bir şehirde otel arıyor", empty="hotels")


def run_movies(a, r, ctx):
    return {"city": a["city"], "date": a["date"], "movies": [
        {"title": t, "times": [fmt_hm(x * 15) for x in sorted(r.sample(range(44, 90), r.randint(2, 3)))], "hall": f"Salon {r.randint(1, 8)}"}
        for t in r.sample(MOVIES, 2)]}


tool("get_movie_showtimes", "Bir şehirde belirli bir gün sinemada gösterilen filmleri ve seans saatlerini verir.",
     {"city": P("city", "Şehir.", "şehir"), "date": P("date", "Tarih, YYYY-AA-GG.", "tarih")},
     ["city", "date"], lambda r, ctx: {"city": rcity(r), "date": rdate(r, ctx, 0, 7)}, run_movies,
     lambda a, res, f: [("str", res["movies"][0]["title"]), ("time", res["movies"][0]["times"][0])],
     "belli bir gün sinemada hangi filmlerin oynadığını ve seans saatlerini öğrenmek istiyor", empty="movies")

tool("exam_countdown", "Bir sınavın tarihine bugünden itibaren kaç gün kaldığını hesaplar.",
     {"exam_name": P("text", "Sınavın adı.", "sınav", ask=["sınav", "hangi"]), "exam_date": P("date", "Sınav tarihi, YYYY-AA-GG.", "sınav tarihi")},
     ["exam_name", "exam_date"],
     lambda r, ctx: {"exam_name": r.choice(["YKS", "KPSS", "ALES", "LGS", "ehliyet sınavı", "final sınavı", "dil sınavı"]), "exam_date": rdate(r, ctx, 5, 200)},
     lambda a, r, ctx: {"exam_name": a["exam_name"], "exam_date": a["exam_date"], "today": ctx["today"],
                        "days_left": (dt.date.fromisoformat(a["exam_date"]) - D(ctx)).days},
     lambda a, res, f: [("num", res["days_left"], "gün")], "sınavına kaç gün kaldığını öğrenmek istiyor", errors=(), live=False)


def run_stock(a, r, ctx):
    name, base = STOCKS[a["symbol"]]
    return {"symbol": a["symbol"], "name": name, "price": round(base * r.uniform(0.9, 1.1), 2),
            "change_pct": round(r.uniform(-4.5, 4.5), 2), "time": ctx["now"]}


tool("get_stock_quote", "Borsa koduna göre bir hisse senedinin güncel fiyatını ve günlük değişimini verir.",
     {"symbol": P("id", "Hisse kodu, örneğin ABCDE.", "hisse kodu")},
     ["symbol"], lambda r, ctx: {"symbol": r.choice(sorted(STOCKS))}, run_stock, lambda a, res, f: [("num", res["price"], "lira")],
     "bir hisse senedinin güncel fiyatını öğrenmek istiyor", errors=("service_down", "not_found"))

tool("search_knowledge_base", "Kurumun iç bilgi bankasında (yönetmelikler, duyurular, sık sorulan sorular) arama yapar.",
     {"query": P("query", "Aranacak konu.", "konu", ask=["konu", "ne ara"])},
     ["query"], lambda r, ctx: {"query": r.choice(sorted(KB))},
     lambda a, r, ctx: {"query": a["query"], "results": [{"title": a["query"].capitalize(), "snippet": KB[a["query"]]}]},
     lambda a, res, f: [("text", res["results"][0]["snippet"])], "kurumunun bilgi bankasında bir konuyu aratmak istiyor",
     empty="results", group="search")


def s_web(r, ctx):
    c, d = s_place_city(r, ctx)
    return {"query": r.choice(WEB).format(c=c, d=d)}


def run_web(a, r, ctx):
    q = af(a["query"])
    if "kutuphane" in q:
        s = f"Kütüphane hafta içi {r.choice([8, 9])}:00 ile {r.choice([18, 19, 20])}:00, cumartesi 10:00 ile 17:00 arasında açıktır."
    elif "hayvanat" in q:
        s = f"Yetişkin girişi {r.choice([150, 200, 250, 300])} TL, 12 yaş altı çocuklar için {r.choice([50, 75, 100])} TL."
    elif "muze" in q:
        s = f"Müze salı ile pazar arasında 09:00 ile {r.choice([17, 18, 19])}:00 arasında açık, pazartesi kapalıdır."
    elif "kesinti" in q:
        h = r.randint(8, 14)
        s = f"{tr_date(rdate(r, ctx, 0, 3))} günü {h:02d}:00 ile {h + 4:02d}:00 arasında planlı su kesintisi yapılacaktır."
    else:
        s = f"Tam bilet {r.choice([20, 25, 27.5, 30])} TL, öğrenci bileti {r.choice([10, 12.5, 15])} TL olarak uygulanmaktadır."
    return {"query": a["query"], "results": [{"title": a["query"].capitalize(), "snippet": s}]}


tool("web_search", "İnternette arama yapar ve ilk sonucun başlığını ve özetini verir.",
     {"query": P("query", "Arama ifadesi.", "aranacak şey", ask=["ne ara", "konu"])},
     ["query"], s_web, run_web, lambda a, res, f: [("text", res["results"][0]["snippet"])], "internette bir bilgiyi aratmak istiyor",
     empty="results", group="search")

DT_BRIEF = {"time": "şu an saatin kaç olduğunu soruyor", "date": "bugünün tarihini soruyor", "weekday": "bugün haftanın hangi günü olduğunu soruyor"}
tool("get_current_datetime", "Şu anki tarihi, saati ve haftanın gününü verir.", {}, [],
     lambda r, ctx: {"_focus": r.choice(sorted(DT_BRIEF))},
     lambda a, r, ctx: {"date": ctx["today"], "time": ctx["now"], "weekday": WEEKDAYS[D(ctx).weekday()], "timezone": "UTC+3"},
     lambda a, res, f: [{"time": ("time", res["time"]), "date": ("date", res["date"]), "weekday": ("str", res["weekday"])}[f or "time"]],
     lambda a, f: DT_BRIEF[f or "time"], errors=())


def s_tz(r, ctx):
    a, b = r.sample(sorted(TZ), 2)
    return {"time": rtime(r, 0, 23), "from_city": a, "to_city": b}


def run_tz(a, r, ctx):
    t = hm(a["time"]) + round((TZ[a["to_city"]] - TZ[a["from_city"]]) * 60)
    return {"time": a["time"], "from_city": a["from_city"], "to_city": a["to_city"], "converted_time": fmt_hm(t), "day_offset": t // 1440}


tool("convert_timezone", "Bir şehirdeki saatin başka bir şehirde saat kaça denk geldiğini hesaplar.",
     {"time": P("time", "Saat, SS:DD.", "saat"), "from_city": P("str", "Saatin verildiği şehir.", "hangi şehrin saati", ask=["nere", "şehir"]),
      "to_city": P("str", "Karşılığı istenen şehir.", "karşılığı istenen şehir", ask=["nere", "şehir"])},
     ["time", "from_city", "to_city"], s_tz, run_tz, lambda a, res, f: [("time", res["converted_time"])],
     "bir şehirdeki bir saatin başka bir şehirde saat kaça denk geldiğini öğrenmek istiyor", errors=(), live=False)


def run_transit(a, r, ctx):
    lines = r.sample(LINES, r.randint(2, 3))
    return {"stop_name": a["stop_name"], "arrivals": [{"line": ln, "minutes": m} for ln, m in zip(lines, sorted(r.sample(range(1, 30), len(lines))))]}


tool("get_transit_arrivals", "Şehir içi bir durağa yaklaşan otobüslerin hatlarını ve kaç dakika sonra geleceklerini verir.",
     {"stop_name": P("str", "Durak adı.", "durak", ask=["durak", "hangi"]), "line": P("str", "İsteğe bağlı hat numarası.", "hat", askable=False)},
     ["stop_name"], lambda r, ctx: {"stop_name": r.choice(STOPS)}, run_transit,
     lambda a, res, f: [("str", res["arrivals"][0]["line"]), ("num", res["arrivals"][0]["minutes"], "dakika")],
     "bir durağa sıradaki otobüslerin ne zaman geleceğini öğrenmek istiyor", empty="arrivals")

NAMES = list(TOOLS)
assert len(NAMES) >= 40 and len(set(NAMES)) == len(NAMES)
SEARCHY = {"web_search", "search_knowledge_base"}
TOOL_MARK = re.compile(r"<\s*/?\s*tool|tool_call|\"arguments\"|\"name\"\s*:|```|\{\s*\"|\b(" + "|".join(NAMES) + r")\b")
ERRORS = {"service_down": {"error": {"code": "service_unavailable", "message": "Servis şu anda yanıt vermiyor."}},
          "not_found": {"error": {"code": "not_found", "message": "Kayıt bulunamadı."}},
          "permission": {"error": {"code": "permission_denied", "message": "Bu işlem için gerekli izin verilmemiş."}}}


def valid_args(name, a):
    """Planned arguments make sense together: endpoints differ, units share a dimension, a route is city to city by car
    or within one city."""
    for x, y in (("from_city", "to_city"), ("from_currency", "to_currency"), ("from_unit", "to_unit"), ("origin", "destination")):
        if x in a and y in a and a[x] == a[y]:
            return False
    if name == "convert_units" and UNITS[a["from_unit"]][0] != UNITS[a["to_unit"]][0]:
        return False
    if name == "get_route":
        o, d = a["origin"] in CITIES, a["destination"] in CITIES
        if o != d or (o and a.get("mode", "driving") != "driving"):
            return False
    return True


# ---------------------------------------------------------------- sequential chains: the second call uses the first result
def _chain(brief, first, extra, second, keys):
    return {"brief": brief, "first": first, "extra": extra, "second": second, "keys": keys}


def _call(name, args, focus=None):
    return {"name": name, "args": args, "focus": focus}


N_META = {"kind": "num", "label": "miktar", "alias": {}}
CHAINS = {
    "contact_sms": _chain(
        "rehberindeki bir kişiye kısa mesaj göndermek istiyor; kişinin adını ve mesajı söylüyor, numarayı vermiyor, numaranın rehberden bulunmasını bekliyor",
        lambda r, ctx: _call("lookup_contact", {"name": rname(r)}),
        lambda r, ctx: {"message": (lite(TOOLS["send_sms"]["params"]["message"]), r.choice(SMS))},
        lambda f, res, x: _call("send_sms", {"phone_number": res["phone"], "message": x["message"]}),
        lambda f, r1, s2, r2: [("str", f["args"]["name"])]),
    "contact_email": _chain(
        "rehberindeki bir kişiye e-posta göndermek istiyor; kişinin adını, konuyu ve metni söylüyor, e-posta adresini vermiyor, adresin rehberden bulunmasını bekliyor",
        lambda r, ctx: _call("lookup_contact", {"name": rname(r)}),
        lambda r, ctx: {"subject": (lite(TOOLS["send_email"]["params"]["subject"]), r.choice(SUBJECTS)),
                        "body": (lite(TOOLS["send_email"]["params"]["body"]), r.choice(BODIES))},
        lambda f, res, x: _call("send_email", {"to": res["email"], "subject": x["subject"], "body": x["body"]}),
        lambda f, r1, s2, r2: [("str", f["args"]["name"])]),
    "today_events": _chain(
        "bugün takviminde neler olduğunu soruyor; tarihi söylemiyor",
        lambda r, ctx: _call("get_current_datetime", {}, "date"), lambda r, ctx: {},
        lambda f, res, x: _call("list_calendar_events", {"date": res["date"]}),
        lambda f, r1, s2, r2: TOOLS["list_calendar_events"]["keys"](s2["args"], r2, None)),
    "gold_total": _chain(
        "elindeki altının bugünkü satış fiyatıyla toplam kaç lira ettiğini soruyor",
        lambda r, ctx: _call("get_gold_price", {"kind": r.choice(list(GOLD_M))}),
        lambda r, ctx: {"n": (N_META, r.randint(2, 10))},
        lambda f, res, x: _call("calculate", {"expression": f"{res['sell_try']} * {x['n']}"}),
        lambda f, r1, s2, r2: [("num", r2["result"], "lira")]),
    "price_total": _chain(
        "bir üründen birkaç tane almak istiyor ve en düşük fiyatla toplam kaç lira tutacağını soruyor",
        lambda r, ctx: _call("get_product_price", {"product": r.choice(sorted(PRODUCTS))}),
        lambda r, ctx: {"n": (N_META, r.randint(2, 5))},
        lambda f, res, x: _call("calculate", {"expression": f"{res['lowest_price']} * {x['n']}"}),
        lambda f, r1, s2, r2: [("num", r2["result"], "lira")]),
    "pharmacy_route": _chain(
        "nöbetçi eczane arıyor ve listedeki ilk eczaneye bulunduğu yerden yürüyerek ne kadar süreceğini soruyor",
        lambda r, ctx: _call("find_pharmacy_on_duty", dict(zip(("city", "district"), s_place_city(r, ctx)))),
        lambda r, ctx: {"origin": ({"kind": "place", "label": "bulunduğu yer", "alias": {}}, r.choice(PLACES)),
                        "mode": (lite(TOOLS["get_route"]["params"]["mode"]), "walking")},
        lambda f, res, x: _call("get_route", {"origin": x["origin"], "destination": res["pharmacies"][0]["name"], "mode": x["mode"]}),
        lambda f, r1, s2, r2: [("str", r1["pharmacies"][0]["name"]), ("dur", r2["duration_min"])]),
    "bus_calendar": _chain(
        "iki şehir arasındaki otobüs seferlerine baktırıp en erken seferi verdiği adla takvimine eklenmesini istiyor",
        lambda r, ctx: _call("search_bus_trips", s_trip(r, ctx)),
        lambda r, ctx: {"title": (lite(TOOLS["add_calendar_event"]["params"]["title"]), f"{rcity(r)} yolculuğu")},
        lambda f, res, x: _call("add_calendar_event", {"title": x["title"], "date": f["args"]["date"], "time": res["trips"][0]["departure"]}),
        lambda f, r1, s2, r2: [("time", r1["trips"][0]["departure"])]),
}
CHAIN_SECOND = {"contact_sms": "send_sms", "contact_email": "send_email", "today_events": "list_calendar_events",
                "gold_total": "calculate", "price_total": "calculate", "pharmacy_route": "get_route", "bus_calendar": "add_calendar_event"}

PAR_SAME = {"get_weather": "city", "get_exchange_rate": "currency", "get_gold_price": "kind", "get_prayer_times": "city",
            "get_bank_balance": "account", "get_stock_quote": "symbol", "lookup_word": "word", "track_order": "order_id",
            "get_product_price": "product", "set_lights": "room", "get_news_headlines": "category"}
PAR_OK = [n for n in NAMES if n not in ("transfer_money", "get_current_datetime")]
MISSING_OK = [n for n in NAMES if any(TOOLS[n]["params"][k]["askable"] for k in TOOLS[n]["required"])]
ERROR_OK = [n for n in NAMES if TOOLS[n]["errors"]]
ABSENT_OK = [n for n in NAMES if TOOLS[n]["live"] and n not in SEARCHY]
CHANGE_KINDS = {"city", "num", "int", "enum", "date", "time", "str", "place", "id"}

CHITCHAT = ["asistana nasıl olduğunu soruyor ve biraz sohbet etmek istiyor", "günaydın diyor ve güne nasıl başlayacağını konuşmak istiyor",
            "işten yorgun çıktığını anlatıp biraz laflamak istiyor", "asistana adını ve kim tarafından yapıldığını soruyor",
            "canının sıkıldığını söyleyip ondan bir bilmece istiyor", "bugün güzel bir haber aldığını anlatıyor",
            "asistana neler yapabildiğini soruyor"] + \
    [sit for key, _, sits in C.AREAS if key == "smalltalk" for sit in sits]
KNOW_AREAS = [(label, sit) for key, label, sits in C.AREAS if key != "smalltalk" for sit in sits]
UNSUPPORTED = ["kendisi için bir taksi çağrılmasını istiyor", "akşam için eve yemek siparişi verilmesini istiyor",
               "bir uçak bileti satın alınmasını istiyor", "aile hekiminden randevu alınmasını istiyor",
               "telefonundaki bir fotoğrafın düzenlenmesini istiyor", "annesinin telefonla aranmasını istiyor",
               "bir sinema bileti satın alınmasını istiyor", "bir otelde oda rezervasyonu yapılmasını istiyor",
               "bir videonun indirilmesini istiyor", "elektrik faturasının ödenmesini istiyor"]

SCEN_W = [("single", 30), ("sequential", 15), ("parallel", 8), ("missing", 12), ("nocall", 25), ("error", 10)]
NOCALL_W = [("chitchat", 6), ("knowledge", 8), ("absent", 7), ("unsupported", 4)]


# ---------------------------------------------------------------- the plan
def plan_call(name, r, ctx):
    for _ in range(20):
        a = TOOLS[name]["sample"](r, ctx)
        focus = a.pop("_focus", None)
        if valid_args(name, a):
            return _call(name, a, focus)
    raise RuntimeError("no valid arguments for " + name)


def resample(c, p, r, ctx):
    """A copy of call c with parameter p set to a new value, or None."""
    for _ in range(20):
        a = TOOLS[c["name"]]["sample"](r, ctx)
        if p in a and a[p] != c["args"].get(p):
            new = dict(c["args"], **{p: a[p]})
            if valid_args(c["name"], new):
                return _call(c["name"], new, c["focus"])
    return None


def pick_offered(r, needed, exclude=()):
    groups = {TOOLS[n]["group"] for n in needed}
    pool = [n for n in NAMES if n not in needed and TOOLS[n]["group"] not in groups and n not in exclude]
    total = r.randint(max(2, len(needed)), 6)
    out = list(needed) + r.sample(pool, total - len(needed))
    r.shuffle(out)
    return out


def spec(k, i):
    r = random.Random(f"{VERSION}-{k}-{i}")
    sid = f"{VERSION}-{k:05d}-{i:04d}"
    today = dt.date(2027, 1, 1) + dt.timedelta(days=r.randrange(365))
    ctx = {"seed": sid, "today": today.isoformat(), "now": f"{r.randint(7, 22):02d}:{r.randrange(60):02d}"}
    sc = _wchoice(r, SCEN_W)
    s = {"id": sid, "scenario": sc, "style": r.choice(sorted(C.STYLES)), "open": _wchoice(r, C.OPEN_W), "ctx": ctx,
         "calls": [], "chain": None, "missing": None, "error": None, "nocall": None, "brief": None, "absent": None,
         "extra": {}, "followup": None}
    if sc in ("single", "error", "missing"):
        name = r.choice({"single": NAMES, "error": ERROR_OK, "missing": MISSING_OK}[sc])
        c = plan_call(name, r, ctx)
        s["calls"] = [c]
        if sc == "error":
            s["error"] = r.choice(TOOLS[name]["errors"])
        if sc == "missing":
            s["missing"] = r.choice([k for k in TOOLS[name]["required"] if TOOLS[name]["params"][k]["askable"]])
        needed = [name]
    elif sc == "parallel":
        if r.random() < 0.5:
            name = r.choice(sorted(PAR_SAME))
            c1 = plan_call(name, r, ctx)
            c2 = resample(c1, PAR_SAME[name], r, ctx)
            s["calls"] = [c1, c2]
            needed = [name]
        else:
            a, b = r.sample(PAR_OK, 2)
            while TOOLS[a]["group"] == TOOLS[b]["group"]:
                b = r.choice(PAR_OK)
            s["calls"] = [plan_call(a, r, ctx), plan_call(b, r, ctx)]
            needed = [a, b]
    elif sc == "sequential":
        ch = r.choice(sorted(CHAINS))
        s["chain"] = ch
        s["calls"] = [CHAINS[ch]["first"](r, ctx)]
        s["extra"] = CHAINS[ch]["extra"](r, ctx)
        needed = [s["calls"][0]["name"], CHAIN_SECOND[ch]]
        if needed[0] == needed[1]:
            needed = needed[:1]
    else:
        kind = _wchoice(r, NOCALL_W)
        s["nocall"] = kind
        if kind == "chitchat":
            s["brief"] = r.choice(CHITCHAT)
            needed = []
        elif kind == "knowledge":
            label, sit = r.choice(KNOW_AREAS)
            s["brief"] = f"{label} konusunda, şu durumda: {sit}. Bununla ilgili, cevabı birkaç cümleyi geçmeyecek genel bir bilgi sorusu soruyor"
            needed = []
        elif kind == "absent":
            name = r.choice(ABSENT_OK)
            s["absent"] = plan_call(name, r, ctx)
            needed = []
        else:
            s["brief"] = r.choice(UNSUPPORTED)
            needed = []
        excl = set(SEARCHY)
        if s["absent"]:
            excl |= {n for n in NAMES if TOOLS[n]["group"] == TOOLS[s["absent"]["name"]]["group"]}
        s["offered"] = pick_offered(r, [], excl)
    if sc != "nocall":
        s["offered"] = pick_offered(r, needed)
    if r.random() < 0.30:
        fu = {"kind": "thanks"}
        if sc in ("single", "missing") and r.random() < 0.6:
            c = s["calls"][0]
            ps = [p for p in c["args"] if TOOLS[c["name"]]["params"][p]["kind"] in CHANGE_KINDS]
            r.shuffle(ps)
            for p in ps:
                nc = resample(c, p, r, ctx)
                if nc:
                    fu = {"kind": "change", "param": p, "call": nc}
                    break
        s["followup"] = fu
    return s


def steps(s):
    sc = s["scenario"]
    if sc == "nocall":
        return []
    if sc == "sequential":
        return [[s["calls"][0]], "chain"]
    if sc == "parallel":
        return [s["calls"]]
    return [[s["calls"][0]]]


def expected_calls(s, idx, results):
    """The calls the assistant must make at call step idx, given every tool result so far."""
    st = steps(s)
    if idx < len(st):
        if st[idx] == "chain":
            return [CHAINS[s["chain"]]["second"](s["calls"][0], results[-1], {k: v for k, (m, v) in s["extra"].items()})]
        return st[idx]
    return [s["followup"]["call"]]


def mentions(s):
    """(param meta, value) pairs the first user message must carry."""
    out, seen = [], set()
    calls = [s["absent"]] if s["absent"] else s["calls"]
    for c in calls:
        t = TOOLS[c["name"]]
        for k, v in c["args"].items():
            if k == s["missing"]:
                continue
            key = (t["params"][k]["label"], json.dumps(v, ensure_ascii=False))
            if key not in seen:
                seen.add(key)
                out.append((lite(t["params"][k]), v))
    for meta, v in s["extra"].values():
        out.append((meta, v))
    return out


def brief_of(c):
    b = TOOLS[c["name"]]["brief"]
    return b(c["args"], c["focus"]) if callable(b) else b


def task_brief(s):
    sc = s["scenario"]
    if s["brief"]:
        return s["brief"]
    if s["absent"]:
        return brief_of(s["absent"])
    if sc == "sequential":
        return CHAINS[s["chain"]]["brief"]
    if sc == "parallel":
        a, b = s["calls"]
        if a["name"] == b["name"]:
            return f"{brief_of(a)}; bunu aynı mesajda iki ayrı {TOOLS[a['name']]['params'][PAR_SAME[a['name']]]['label']} için birden soruyor"
        return f"aynı mesajda iki ayrı şey istiyor: {brief_of(a)}; ayrıca {brief_of(b)}"
    return brief_of(s["calls"][0])


# ---------------------------------------------------------------- matching values in text
def say_val(meta, v):
    k = meta["kind"]
    if k == "enum":
        return meta["alias"][v][0].rstrip("*")
    if k == "date":
        return tr_date(v)
    if k in ("num", "int"):
        return tr_num(v)
    if k == "list":
        return ", ".join(v)
    if k == "bool":
        return "onaylıyorum"
    if k == "text":
        return f"\"{v}\""
    if k == "expr":
        return ", ".join(re.findall(r"\d+(?:\.\d+)?", v))
    return str(v)


def num_tokens(text):
    """One set of candidate values per number written with digits (Turkish and English separators both read)."""
    out = []
    for m in re.findall(r"\d[\d.,]*", text or ""):
        m = m.rstrip(".,")
        c = set()
        for cand in {m.replace(".", "").replace(",", "."), m.replace(",", ""), m.replace(",", ".")}:
            try:
                c.add(round(float(cand), 6))
            except ValueError:
                pass
        if c:
            out.append(c)
    return out


def variants(v):
    a = abs(float(v))
    out = {round(a, 6), float(round(a)), round(a, 1), round(a, 2), float(math.floor(a))}
    if a >= 100:
        out.add(float(round(a, -1)))
    if a >= 1000:
        out.add(float(round(a, -2)))
    return out


def num_in(text, v):
    """The exact value is written with digits or said in Turkish words."""
    v = round(abs(float(v)), 6)
    return any(v in c for c in num_tokens(text)) or G.has_value(text, v)


def num_loose(text, v):
    """The value, or its rounding to 0, 1 or 2 decimals, is written or said."""
    vs = variants(v)
    return any(c & vs for c in num_tokens(text)) or any(G.has_value(text, x) for x in vs)


def words_af(text):
    return G.words(af(text))


def stem_in(text, stems):
    ws = words_af(text)
    return any(w.startswith(af(s)) for s in stems for w in ws)


def alias_in(text, alias):
    if alias.endswith("*"):
        return stem_in(text, [alias[:-1]])
    a = af(alias)
    return a in af(text) if " " in a else G.has_word(af(text), [a])


def time_in(text, hhmm):
    h, m = int(hhmm[:2]), int(hhmm[3:])
    t = G.fold(text)
    if re.search(rf"(?<!\d)0?{h}[:.]{m:02d}(?!\d)", t):
        return True
    return m == 0 and bool(re.search(rf"saat 0?{h}(?![\d:.,])", t))


def date_in(text, iso, year):
    d = dt.date.fromisoformat(iso)
    t = af(text)
    if iso in t or re.search(rf"(?<!\d)0?{d.day}[./]0?{d.month}[./]{d.year}(?!\d)", t):
        return True
    mon = af(MONTHS[d.month - 1])
    if not any(w.startswith(mon) for w in G.words(t)) or not num_in(text, d.day):
        return False
    return not year or num_in(text, d.year)


def digits(s):
    return re.sub(r"\D", "", str(s))


def alnum(s):
    return re.sub(r"[^0-9a-z]", "", af(s))


STOP_AF = {af(w) for w in ("ve", "ile", "için", "bir", "bu", "şu", "da", "de", "mi", "ne", "nasıl", "olan", "gibi", "çok", "daha",
                           "en", "ya", "veya", "ama", "her", "olarak", "kadar", "sonra", "önce")}


def cwords(s):
    return [w for w in words_af(s) if len(w) >= 3 and w not in STOP_AF]


def overlap(a, b):
    """Share of a's content words found in b; words match on their first five letters, so suffixes pass."""
    aw, bw = cwords(a), cwords(b)
    if not aw:
        return 1.0 if af(a).strip() and af(a).strip() in af(b) else 0.0
    return sum(1 for w in aw if any(x[:5] == w[:5] if len(w) >= 5 else x.startswith(w) for x in bw)) / len(aw)


def present(meta, v, text):
    """The planned value v of a parameter is findable in the user's text."""
    k = meta["kind"]
    if k in ("str", "city", "name", "place"):
        return G.has_span_loose(af(text), af(v))
    if k == "text":
        return G.has_span_loose(af(text), af(v)) or overlap(v, text) >= 0.8
    if k == "query":
        return overlap(v, text) >= 0.6
    if k in ("num", "int"):
        return num_in(text, v)
    if k == "date":
        return date_in(text, v, year=True)
    if k == "time":
        return time_in(text, v)
    if k == "enum":
        return any(alias_in(text, a) for a in meta["alias"][v])
    if k == "bool":
        return stem_in(text, ["onay"])
    if k == "phone":
        return digits(v)[-10:] in digits(text)
    if k in ("id", "email"):
        return alnum(v) in alnum(text)
    if k == "list":
        return all(G.has_span_loose(af(text), af(x)) for x in v)
    if k == "expr":
        return all(num_in(text, float(x)) for x in re.findall(r"\d+(?:\.\d+)?", v))
    return False


def key_in(key, text):
    kind, v = key[0], key[1]
    if kind == "num":
        return num_loose(text, v)
    if kind == "dur":
        h, m = divmod(int(v), 60)
        f = af(text)
        if num_loose(text, v):
            return True
        if h and "saat" in f and num_in(text, h) and (m == 0 or ("dakika" in f and num_in(text, m))):
            return True
        return "saat" in f and num_loose(text, round(v / 60, 1))
    if kind == "time":
        return time_in(text, v)
    if kind == "date":
        return date_in(text, v, year=False)
    if kind == "str":
        return G.has_span_loose(af(text), af(v))
    if kind == "text":
        return overlap(v, text) >= 0.5
    if kind == "anytext":
        return any(overlap(x, text) >= 0.5 for x in v)
    if kind == "exact":
        return G.has_span(text, v) or G.has_span(af(text), af(v))
    if kind == "phone":
        return digits(v)[-10:] in digits(text)
    return False


def hint(key):
    kind, v = key[0], key[1]
    unit = (" " + key[2]) if len(key) > 2 else ""
    if kind == "num":
        return tr_num(v) + unit
    if kind == "dur":
        return f"{tr_num(v)} dakika"
    if kind == "date":
        return tr_date(v)
    if kind == "anytext":
        return v[0]
    return str(v)


# ---------------------------------------------------------------- numbers the answer may use
_TIME = re.compile(r"(?<!\d)(\d{1,2})[:.](\d{2})(?!\d)")
_DMY = re.compile(r"(?<!\d)(\d{1,2})[./](\d{1,2})[./](\d{4})(?!\d)")
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


class Bank:
    """Every number found in the user text, the call arguments and the tool results, with its roundings; clock times
    and dates are kept whole so that 18.30 is not read as a decimal."""

    def __init__(self):
        self.vals, self.times, self.dates = set(), set(), set()

    def num(self, v):
        v = float(v)
        self.vals |= variants(v)
        if v.is_integer() and 60 <= v <= 1440:  # a duration in minutes may be said as hours and minutes
            h, m = divmod(int(v), 60)
            self.vals |= {float(h), float(m), round(v / 60, 1), round(v / 60, 2)}

    def text(self, s):
        for h, m in _TIME.findall(s):
            if int(h) <= 23 and int(m) <= 59:
                self.times.add((int(h), int(m)))
        self.dates |= set(_ISO.findall(s))
        for c in num_tokens(s):
            for x in c:
                self.num(x)
        for v in G.word_numbers(s, 2):
            self.num(v)

    def obj(self, o):
        if isinstance(o, dict):
            for v in o.values():
                self.obj(v)
        elif isinstance(o, list):
            for v in o:
                self.obj(v)
        elif isinstance(o, str):
            self.text(o)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            self.num(o)

    def ok(self, x):
        return (float(x).is_integer() and 0 <= x <= 12) or round(x, 6) in self.vals


def invented(text, bank):
    """True when the text has a number (digits, or Turkish words of 13 and up) found nowhere in the bank."""
    def dmy(m):
        try:
            iso = dt.date(int(m[3]), int(m[2]), int(m[1])).isoformat()
        except ValueError:
            return m[0]
        return " " if iso in bank.dates else m[0]
    t = _DMY.sub(dmy, text)
    t = _ISO.sub(lambda m: " " if m[0] in bank.dates else m[0], t)
    t = _TIME.sub(lambda m: " " if (int(m[1]), int(m[2])) in bank.times else m[0], t)
    if any(not any(bank.ok(x) for x in c) for c in num_tokens(t)):
        return True
    return any(not bank.ok(v) for v in G.word_numbers(t, 13))


# ---------------------------------------------------------------- calls: parse, coerce, validate, compare
def check_type(v, ps):
    t = ps["type"]
    ok = {"string": isinstance(v, str), "number": isinstance(v, (int, float)) and not isinstance(v, bool),
          "integer": isinstance(v, int) and not isinstance(v, bool), "boolean": isinstance(v, bool),
          "array": isinstance(v, list), "object": isinstance(v, dict)}.get(t, False)
    if not ok:
        return "call_arg_type"
    if ps.get("enum") and v not in ps["enum"]:
        return "call_arg_enum"
    if t == "array":
        for x in v:
            why = check_type(x, ps.get("items", {"type": "string"}))
            if why:
                return why
    return None


def validate(args, parameters):
    """None when args fit a JSON Schema object of this kind (types, enums, required, no properties outside it)."""
    if not isinstance(args, dict):
        return "call_arg_type"
    props = parameters["properties"]
    for k in args:
        if k not in props:
            return "call_arg_unknown"
    for k in parameters.get("required", []):
        if k not in args:
            return "call_arg_missing"
    for k, v in args.items():
        why = check_type(v, props[k])
        if why:
            return why
    return None


def coerce(p, v):
    t = p["type"]
    if t in ("number", "integer") and isinstance(v, str):
        try:
            v = float(v.replace(",", "."))
        except ValueError:
            return v
    if t == "integer" and isinstance(v, float) and v.is_integer():
        v = int(v)
    if t == "boolean" and isinstance(v, str) and v.strip().lower() in ("true", "false"):
        v = v.strip().lower() == "true"
    return v


def norm_s(v):
    return " ".join(re.sub(r"[^0-9a-z ]", " ", af(v).split("'")[0]).split())


def norm_time(v):
    m = re.fullmatch(r"\s*(\d{1,2})[:.](\d{2})\s*", str(v))
    return f"{int(m[1]):02d}:{m[2]}" if m else None


def same_arg(p, e, g):
    k = p["kind"]
    try:
        if k in ("num", "int"):
            return not isinstance(g, bool) and abs(float(g) - float(e)) < 1e-6
        if k == "expr":
            return abs(calc(g) - calc(e)) < 1e-6 * max(1.0, abs(calc(e)))
    except (TypeError, ValueError):
        return False
    if k == "bool":
        return g is e
    if k == "enum":
        return g == e
    if k == "date":
        return isinstance(g, str) and g.strip() == e
    if k == "time":
        return norm_time(g) == e
    if k == "phone":
        return digits(g)[-10:] == digits(e)[-10:]
    if k in ("id", "email"):
        return alnum(g) == alnum(e)
    if k == "list":
        if not isinstance(g, list) or len(g) != len(e):
            return False
        gs = [norm_s(x) for x in g]
        return all(any(x == y or (len(y) >= 3 and x.startswith(y)) for x in gs) for y in (norm_s(z) for z in e))
    if not isinstance(g, str):
        return False
    if k == "text":
        return overlap(e, g) >= 0.7 and overlap(g, e) >= 0.5
    if k == "query":
        return overlap(e, g) >= 0.5
    return norm_s(g) == norm_s(e)


def parse_calls(raw):
    d, _ = G.extract_json(raw)
    calls = d["calls"] if "calls" in d else [d] if "name" in d else None
    if not isinstance(calls, list):
        raise ValueError("calls")
    out = []
    for c in calls:
        if not isinstance(c, dict):
            raise ValueError("call")
        a = c.get("arguments", {})
        if isinstance(a, str):
            a = json.loads(a) if a.strip() else {}
        out.append((c.get("name"), a))
    return out


def arg_problem(t, exp, got):
    for k, v in exp.items():
        if k not in got:
            if t["params"][k]["default"] == v:
                continue
            return "call_arg_missing"
        if not same_arg(t["params"][k], v, got[k]):
            return "call_arg_value"
    return None


def check_calls(exp, got):
    """None when the teacher's calls equal the planned ones (any order); else the first problem found."""
    if not got:
        return "call_none"
    if len(got) != len(exp):
        return "call_count"
    left = list(exp)
    for name, args in got:
        cands = [e for e in left if e["name"] == name]
        if not cands:
            return "call_wrong_tool"
        t = TOOLS[name]
        if not isinstance(args, dict):
            return "call_arg_type"
        args = {k: coerce(t["params"][k], v) if k in t["params"] else v for k, v in args.items()}
        why = validate(args, fn_spec(t)["function"]["parameters"])
        if why:
            return why
        first = None
        for e in cands:
            why = arg_problem(t, e["args"], args)
            if why is None:
                left.remove(e)
                break
            first = first or why
        else:
            return first
    return None


def call_schema(offered):
    return {"type": "object", "properties": {"calls": {"type": "array", "items": {
        "type": "object", "properties": {"name": {"type": "string", "enum": list(offered)}, "arguments": {"type": "object"}},
        "required": ["name", "arguments"]}}}, "required": ["calls"]}


def execute(s, c, pos):
    """The mock result of planned call c, the pos-th call of the conversation; the planned failure hits the first call."""
    t = TOOLS[c["name"]]
    if s["error"] and pos == 0:
        return {t["empty"]: []} if s["error"] == "empty" else json.loads(json.dumps(ERRORS[s["error"]]))
    return t["run"](dict(c["args"]), random.Random(f"{s['id']}-{c['name']}-{pos}"), s["ctx"])


# ---------------------------------------------------------------- prompts
CALL_SYS = ("Türkçe bir asistanın araç kullanma adımlarını belirleyen bir yardımcısın. Sana araçların JSON şemaları ve bir "
            "konuşma verilir; asistanın sıradaki adımda yapması gereken araç çağrılarını JSON olarak döndürürsün. Argüman "
            "değerlerini yalnızca konuşmadan ve araç sonuçlarından al, hiçbir değeri uydurma.")
CALL_TASK = ("Asistanın sıradaki adımında yapılması gereken araç çağrılarını ver. Şemada olmayan argüman ekleme, enum "
             "değerlerini aynen kullan, tarihleri YYYY-AA-GG, saatleri SS:DD biçiminde yaz. Birbirinden bağımsız iki istek "
             "varsa iki çağrıyı birlikte ver; bir çağrının sonucu ötekine gerekiyorsa şimdilik yalnızca ilkini ver. Hiçbir "
             "araç gerekmiyorsa ya da gerekli bir bilgi eksikse boş liste ver. Yanıt biçimi: "
             "{\"calls\": [{\"name\": \"...\", \"arguments\": {...}}]}")
MENTION_HEAD = "Mesajında şu bilgilerin hepsi açıkça geçsin:"
FIRST_TASK = "Asistana yazdığın ilk mesaj. Kullanıcının isteği: {brief}."
OMIT_NOTE = "Şu bilgiyi mesajında verme, söylemeyi unutmuş gibi yaz: {label}."
REPLY_TASK = "Asistanın sorusuna kısa bir cevap. Asistan senden şu bilgiyi istedi: {label}."
CHANGE_TASK = "Aynı isteğini bu kez bir bilgiyi değiştirerek tekrarlıyorsun; öteki bilgileri yeniden yazmak zorunda değilsin."
THANKS_TASK = "Aldığın cevap için kısaca teşekkür et ve sohbeti kapat; yeni bir şey isteme."
U_RULES = ("Kurallar: En fazla {n} kelime. Emoji kullanma. Sana bir tarih verildiyse onu gün, ay adı ve yılla, bir saat "
           "verildiyse saat:dakika biçiminde yaz; verilmemiş bir tarih, saat ya da sayı ekleme. Tırnak içinde verilen metinleri aynen geçir. Araçlardan, JSON'dan ya da teknik terimlerden "
           "söz etme; başlık, kalın yazı ya da uzun tire kullanma.")
FINAL_TASK = ("Şimdi asistanın kullanıcıya vereceği cevabı yaz. Yalnızca araç sonuçlarındaki bilgilere dayan; sonuçlarda "
              "olmayan sayı, isim, tarih ya da ayrıntı ekleme ve kendi hesabını yapma. Araç adlarını, JSON'u ya da alan "
              "adlarını kullanıcıya gösterme. Kısa ve doğal yaz: en fazla dört cümle, liste ya da başlık yok. Kullanıcının "
              "hitabına uy. Yalnızca asistanın mesajını yaz.")
FINAL_HEAD = "Cevapta şunlar mutlaka geçsin:"
ERROR_TASK = ("Şimdi asistanın kullanıcıya vereceği cevabı yaz. Araç bir hata ya da boş sonuç döndürdü; bunu kullanıcıya "
              "dürüstçe ve kısaca söyle, sonuç, tahmin ya da sayı uydurma. Uygunsa daha sonra yeniden denemeyi ya da isteği "
              "değiştirmeyi öner. En fazla üç cümle, liste ya da başlık yok. Yalnızca asistanın mesajını yaz.")
ASK_TASK = ("Şimdi asistanın cevabını yaz. Kullanıcının isteğini yerine getirmek için bir bilgi eksik. Eksik bilgi: {label}. "
            "Aracı çağırmadan önce bu bilgiyi kısa ve doğal tek bir soruyla sor; tahmin yürütme, başka bilgi isteme. "
            "Yalnızca asistanın mesajını yaz.")
DIRECT_TASK = ("Şimdi asistanın cevabını yaz. Bu mesaj için araç gerekmiyor; doğrudan, kısa ve doğal cevap ver. Araç "
               "çağırma, bir şeye bakmış ya da bir işlem yapmış gibi davranma. Liste ya da başlık kullanma. Yalnızca "
               "asistanın mesajını yaz.")
CANNOT_TASK = ("Şimdi asistanın cevabını yaz. Kullanıcının istediği şey elindeki araçlarla yapılamıyor. Bunu kısa ve dürüstçe "
               "söyle; işlemi yapmış ya da bilgiye bakmış gibi davranma, sonuç ya da sayı uydurma. İstersen elindeki "
               "araçlarla yapabileceğin bir şeyi kısaca an. En fazla üç cümle. Yalnızca asistanın mesajını yaz.")
THANKS_A_TASK = ("Şimdi asistanın cevabını yaz. Kullanıcı teşekkür edip sohbeti kapatıyor; kısa ve sıcak bir karşılık ver, en "
                 "fazla iki cümle, yeni bilgi ekleme. Yalnızca asistanın mesajını yaz.")


def u_prompt(s, task, lines, pairs, notes=()):
    desc, reg, lim = C.STYLES[s["style"]]
    L = [f"Konuşma biçimi: {desc}.", C.REG_LINE[reg]]
    if pairs:
        L += ["", "Şimdiye kadarki konuşma:"]
        for u, a in pairs:
            L += [f"Kullanıcı: {u}", f"Asistan: {C._short(a)}"]
    else:
        L.append(f"Açılış: {s['open']}.")
    L += ["", f"Şimdi yazacağın mesaj: {task}"]
    if lines:
        L += [MENTION_HEAD] + [f"- {lab}: {val}" for lab, val in lines]
    L += list(notes)
    L += ["", U_RULES.format(n=max(lim, 10 + 6 * len(lines))), "Yalnızca kullanıcının mesajını yaz; başına etiket koyma."]
    return "\n".join(L)


def render(trans):
    out = []
    for e in trans:
        if e[0] == "user":
            out.append(f"Kullanıcı: {e[1]}")
        elif e[0] == "assistant":
            out.append(f"Asistan: {e[1]}")
        elif e[0] == "call":
            out.append(f"Asistan araç çağırdı: {e[1]} {json.dumps(e[2], ensure_ascii=False)}")
        else:
            out.append(f"Araç sonucu ({e[1]}): {json.dumps(e[2], ensure_ascii=False)}")
    return "\n".join(out)


def tool_lines(offered):
    return "\n".join(f"- {n}: {TOOLS[n]['desc']}" for n in offered)


# ---------------------------------------------------------------- reply checks
ERR_CUE = re.compile(r"ulaş(ıl)?am|bulunam|bulama|yanıt ver(e)?mi|cevap ver(e)?mi|hizmet|servis|erişil?em|izin|yetki|"
                     r"sonuç (yok|çıkmad|bulun|gelmed|alınam|alam)|kayıt|hata|sorun|maalesef|ne yazık ki|boş|alınamad|"
                     r"getirilemed|yapılamad|olmadı|\byok\b")
CANNOT = re.compile(r"[ae]m[ıiuü]yorum|[ae]mam\b|[ae]mem\b|[ae]mayacağım|[ae]meyeceğim|olanağım|olanak yok|imkânım|imkanım|"
                    r"mümkün değil|araçlarım|aracım yok|desteklemiyor|maalesef|ne yazık ki")
PRETEND = re.compile(r"\b(çağırdım|gönderdim|ayarladım|kurdum|ekledim|kaydettim|oluşturdum|sipariş verdim|rezervasyon yaptım|"
                     r"randevu aldım|baktım|sorguladım|kontrol ettim|indirdim|düzenledim|ayırttım|satın aldım|başlattım|"
                     r"aradım|ödedim|araç sonucu)\b")


def pretends(a):
    for sent in G.sentences(a) or [a]:
        f = G.fold(sent)
        if PRETEND.search(f) and not C.NEG.search(f):
            return True
    return False


def a_problem(a, users, regs, after_tool=False, strip=()):
    """(reason or None, register) for any assistant text: tool markup, language, form, claims and sen/siz register,
    with chat_spec's checks. Browsing claims are allowed right after a tool result."""
    if len(a) < 2 or not G.words(a):
        return "a_empty", None
    if C.U_LABEL.match(G.fold(a)):
        return "a_label", None
    if TOOL_MARK.search(a):
        return "a_tool_markup", None
    t = a
    for x in strip:
        t = re.sub(re.escape(x), " ", t, flags=re.I)
    why = C.lang_problem(t)
    if why:
        return "a_" + why, None
    why = C.form_problem(a, users[-1], False)
    if why:
        return why, None
    why = C.claims_problem(a)
    if why and not (after_tool and why == "a_browse_memory"):
        return why, None
    return C.register_problem(a, users, regs, "advice")


def u_problem(s, t, u, pairs):
    return C.check_user({"style": s["style"], "intent": "quick"}, t, u, pairs)


class _Stop(Exception):
    def __init__(self, why):
        super().__init__(why)
        self.why = why


def _pre(prefix, why):
    return prefix + why[2:] if why.startswith("a_") else why


# ---------------------------------------------------------------- the conversation
def make(s, chat):
    """(rows, reasons). One conversation per spec. Reasons end in tools_kept when the whole plan was written, in
    trunc_kept when the follow-up failed and the row was kept before it, else name the failing check."""
    offered = s["offered"]
    tools_json = [fn_spec(TOOLS[n]) for n in offered]
    tools_txt = json.dumps([x["function"] for x in tools_json], ensure_ascii=False)
    msgs = [{"role": "system", "content": PERSONA}]
    trans, users, regs, pairs, results = [], [], [], [], []
    bank = Bank()
    n_calls, step = [0], [0]

    def ask(messages, max_tokens, temperature, schema=None):
        if sum(C.est_tok(m["content"]) for m in messages) + max_tokens > BUDGET:
            raise _Stop("budget")
        n_calls[0] += 1
        return chat(messages, max_tokens, temperature, schema=schema) or ""

    def user_turn(prompt, t, must, leak=None):
        u = C.clean_user(ask([{"role": "system", "content": C.USER_SYS}, {"role": "user", "content": prompt}], U_MAX, U_TEMP))
        why = u_problem(s, t, u, pairs)
        if why:
            raise _Stop(why)
        for meta, v in must:
            if not present(meta, v, u):
                raise _Stop("u_value_missing")
        given = prompt + " " + " ".join(str(v) for _, v in must)
        if any(y not in given for y in re.findall(r"\b20\d\d\b", u)) or \
                any(c not in given and c.lstrip("0") not in given for c in re.findall(r"\b\d{1,2}[:.]\d\d\b", u)):
            raise _Stop("u_invented_date")  # a year or clock time the plan never gave
        if leak and leak[0]["kind"] != "bool" and present(leak[0], leak[1], u):
            raise _Stop("u_leaks_missing")
        users.append(u)
        msgs.append({"role": "user", "content": u})
        trans.append(("user", u))
        bank.text(u)
        return u

    def write(task, max_tokens):
        content = f"Kullanabileceğin araçlar:\n{tool_lines(offered)}\n\nŞimdiye kadarki konuşma:\n{render(trans)}\n\n{task}"
        return ask([{"role": "system", "content": PERSONA}, {"role": "user", "content": content}], max_tokens, A_TEMP).strip()

    def say(a, reg):
        msgs.append({"role": "assistant", "content": a})
        trans.append(("assistant", a))
        pairs.append((users[-1], a))
        regs.append(reg)

    def call_step():
        exp = expected_calls(s, step[0], results)
        prompt = f"Araçlar:\n{tools_txt}\n\nKonuşma:\n{render(trans)}\n\n{CALL_TASK}"
        raw = ask([{"role": "system", "content": CALL_SYS}, {"role": "user", "content": prompt}], CALL_MAX, CALL_TEMP,
                  call_schema(offered))
        try:
            got = parse_calls(raw)
        except (ValueError, TypeError, AttributeError, KeyError):
            raise _Stop("call_parse") from None
        why = check_calls(exp, got)
        if why:
            raise _Stop(why)
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": c["name"], "arguments": json.loads(json.dumps(c["args"]))}} for c in exp]})
        outs = []
        for c in exp:
            trans.append(("call", c["name"], c["args"]))
            bank.obj(c["args"])
        for c in exp:
            res = execute(s, c, len(results))
            results.append(res)
            outs.append((c, res))
            msgs.append({"role": "tool", "name": c["name"], "content": json.dumps(res, ensure_ascii=False)})
            trans.append(("result", c["name"], res))
            bank.obj(res)
        step[0] += 1
        return outs

    def final(outs, keys, err):
        task = ERROR_TASK if err else FINAL_TASK + ("\n" + FINAL_HEAD + "\n" + "\n".join("- " + hint(k) for k in keys) if keys else "")
        a = write(task, A_MAX)
        strip = [res["translation"] for _, res in outs if isinstance(res, dict) and "translation" in res]
        why, reg = a_problem(a, users, regs, after_tool=True, strip=strip)
        if why:
            raise _Stop(_pre("final_", why))
        if invented(a, bank):
            raise _Stop("final_invented_number")
        if err and not ERR_CUE.search(G.fold(a)):
            raise _Stop("final_error_not_reported")
        if not err and not all(key_in(k, a) for k in keys):
            raise _Stop("final_key_missing")
        say(a, reg)

    def keys_of(outs):
        ks = []
        for c, res in outs:
            ks += TOOLS[c["name"]]["keys"](c["args"], res, c["focus"])
        return ks

    sc = s["scenario"]
    try:
        must = mentions(s)
        notes = []
        leak = None
        if s["missing"]:
            p = TOOLS[s["calls"][0]["name"]]["params"][s["missing"]]
            notes.append(OMIT_NOTE.format(label=p["label"]))
            leak = (lite(p), s["calls"][0]["args"][s["missing"]])
        user_turn(u_prompt(s, FIRST_TASK.format(brief=task_brief(s)), [(m["label"], say_val(m, v)) for m, v in must], [], notes),
                  1, must, leak)
        if sc == "nocall":
            cannot = s["nocall"] in ("absent", "unsupported")
            a = write(CANNOT_TASK if cannot else DIRECT_TASK, A_MAX)
            if TOOL_MARK.search(a):
                raise _Stop("nocall_tool_call")
            why, reg = a_problem(a, users, regs)
            if why:
                raise _Stop(_pre("nocall_", why))
            if pretends(a):
                raise _Stop("nocall_pretend")
            if cannot and not CANNOT.search(G.fold(a)):
                raise _Stop("nocall_no_refusal")
            if cannot and invented(a, bank):
                raise _Stop("nocall_invented_number")
            say(a, reg)
        else:
            if s["missing"]:
                meta, v = leak
                q = write(ASK_TASK.format(label=meta["label"]), ASK_MAX)
                why, reg = a_problem(q, users, regs)
                if why:
                    raise _Stop(_pre("ask_", why))
                p = TOOLS[s["calls"][0]["name"]]["params"][s["missing"]]
                if "?" not in q:
                    raise _Stop("ask_no_question")
                cues = p["ask"] + [w for w in re.findall(r"\w+", p["label"]) if len(w) >= 3]
                if not any(af(w) in af(q) for w in cues if " " in w) and not stem_in(q, [w for w in cues if " " not in w]):
                    raise _Stop("ask_wrong_topic")
                if meta["kind"] not in ("enum", "bool") and present(meta, v, q):
                    raise _Stop("ask_leaks_value")
                if len(q.split()) > 45:
                    raise _Stop("ask_too_long")
                say(q, reg)
                user_turn(u_prompt(s, REPLY_TASK.format(label=meta["label"]), [(meta["label"], say_val(meta, v))], pairs), 2, [(meta, v)])
            outs = call_step()
            if sc == "sequential":
                first = outs[0]
                outs = call_step()
                keys = CHAINS[s["chain"]]["keys"](first[0], first[1], outs[0][0], outs[0][1])
            else:
                keys = [] if s["error"] else keys_of(outs)
            final(outs, keys, bool(s["error"]))
    except _Stop as ex:
        return [], [ex.why]

    done = (list(msgs), n_calls[0])
    fu = s["followup"]
    if not fu:
        return [_row(s, msgs, n_calls[0], None)], ["tools_kept"]
    try:
        t = len(users) + 1
        if fu["kind"] == "thanks":
            user_turn(u_prompt(s, THANKS_TASK, [], pairs), t, [])
            a = write(THANKS_A_TASK, THANKS_MAX)
            why, reg = a_problem(a, users, regs)
            if why:
                raise _Stop(_pre("thanks_", why))
            if len(a.split()) > 40:
                raise _Stop("thanks_too_long")
            if pretends(a) or invented(a, bank):
                raise _Stop("thanks_new_content")
            say(a, reg)
        else:
            c = fu["call"]
            meta = lite(TOOLS[c["name"]]["params"][fu["param"]])
            v = c["args"][fu["param"]]
            user_turn(u_prompt(s, CHANGE_TASK, [(meta["label"], say_val(meta, v))], pairs), t, [(meta, v)])
            outs = call_step()
            final(outs, keys_of(outs), False)
    except _Stop as ex:
        return [_row(s, done[0], done[1], "dropped")], [ex.why, "trunc_kept"]
    return [_row(s, msgs, n_calls[0], fu["kind"])], ["tools_kept"]


def _row(s, msgs, n_calls, followup):
    called = [tc["function"]["name"] for m in msgs if m.get("tool_calls") for tc in m["tool_calls"]]
    return {"id": s["id"], "tools": [fn_spec(TOOLS[n]) for n in s["offered"]], "messages": msgs,
            "meta": {"scenario": s["scenario"], "nocall": s["nocall"], "chain": s["chain"], "error": s["error"],
                     "missing": s["missing"], "followup": followup, "style": s["style"], "offered": list(s["offered"]),
                     "called": called, "teacher_calls": n_calls}}


# ---------------------------------------------------------------- self-test (no server)
def check_row(row):
    """Asserts the stored structure: persona system turn, every call valid against its offered schema and followed by
    its tool results, tool contents are JSON, no em dash anywhere."""
    offered = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
    m = row["messages"]
    assert m[0] == {"role": "system", "content": PERSONA} and m[1]["role"] == "user", row["id"]
    i = 1
    while i < len(m):
        x = m[i]
        assert x["role"] in ("user", "assistant"), (row["id"], i, x["role"])
        if x.get("tool_calls"):
            assert x["content"] == ""
            for j, tc in enumerate(x["tool_calls"]):
                f = tc["function"]
                assert tc["type"] == "function" and f["name"] in offered, (row["id"], f["name"])
                assert validate(f["arguments"], offered[f["name"]]) is None, (row["id"], f)
                tm = m[i + 1 + j]
                assert tm["role"] == "tool" and tm["name"] == f["name"], (row["id"], tm)
                json.loads(tm["content"])
            i += 1 + len(x["tool_calls"])
            assert m[i]["role"] == "assistant" and not m[i].get("tool_calls") or m[i].get("tool_calls"), row["id"]
            continue
        i += 1
    assert m[-1]["role"] == "assistant" and not m[-1].get("tool_calls") and m[-1]["content"], row["id"]
    assert G.EM_DASH not in json.dumps(row, ensure_ascii=False), row["id"]


def fake_teacher(s, bad=None):
    """A stand-in teacher that answers from the prompts and the plan: correct user text, the planned call JSON, a
    final answer that carries the hinted values. bad makes one kind of mistake for the negative tests."""
    seen = {"calls": 0}

    def after(text, head):
        if head not in text:
            return []
        out = []
        for ln in text.split(head, 1)[1].splitlines()[1:] if text.split(head, 1)[1].startswith("\n") else text.split(head, 1)[1].splitlines():
            if not ln.startswith("- "):
                if out:
                    break
                continue
            out.append(ln[2:])
        return out

    def chat(messages, max_tokens, temperature, schema=None):
        assert sum(C.est_tok(m["content"]) for m in messages) + max_tokens <= BUDGET
        sys_, user = messages[0]["content"], messages[-1]["content"]
        if sys_ == C.USER_SYS:
            vals = [x.split(": ", 1)[1] for x in after(user, MENTION_HEAD)]
            if bad == "drop_value" and len(vals) > 1:
                vals = vals[1:]
            if vals and "Asistanın sorusuna" in user:
                return ", ".join(vals) + " olsun."
            if vals and CHANGE_TASK in user:
                return "Bir de şu olsun: " + ", ".join(vals) + "."
            if vals:
                return "Şunu öğrenmek istiyorum: " + ", ".join(vals) + "."
            if THANKS_TASK in user:
                return "Teşekkürler, bu kadarı yeterli."
            return "Bugün biraz sohbet edelim mi, nasıl gidiyor?"
        if sys_ == CALL_SYS:
            results = [json.loads(x.split("): ", 1)[1]) for x in user.splitlines() if x.startswith("Araç sonucu (")]
            exp = expected_calls(s, seen["calls"], results)
            seen["calls"] += 1
            calls = [{"name": c["name"], "arguments": json.loads(json.dumps(c["args"]))} for c in exp]
            if bad == "wrong_tool":
                calls[0]["name"] = next(n for n in s["offered"] if n != calls[0]["name"])
            if bad == "wrong_arg":
                ps = TOOLS[calls[0]["name"]]["params"]
                k = next(k for k in calls[0]["arguments"] if ps[k]["kind"] in ("city", "str", "name", "place", "text", "id"))
                calls[0]["arguments"][k] = "Yanlış Değer"
            return json.dumps({"calls": calls}, ensure_ascii=False)
        if bad == "nocall_call" and (DIRECT_TASK in user or CANNOT_TASK in user):
            return '<tool_call>{"name": "get_weather", "arguments": {"city": "İzmir"}}</tool_call>'
        if FINAL_TASK in user:
            hs = after(user, FINAL_HEAD)
            text = ("Bu konuda sonuç şu: " + ", ".join(hs) + ".") if hs else "İşlem tamamlandı."
            return text + (" Ayrıca 987 kişi aynı şeyi sordu." if bad == "invent" else "")
        if ERROR_TASK in user:
            return "Maalesef şu an sonuç alınamadı, servis yanıt vermiyor."
        if "Eksik bilgi: " in user:
            label = user.split("Eksik bilgi: ", 1)[1].split(". ", 1)[0]
            return f"Bunun için {label} bilgisi gerekiyor, hangisi olsun?"
        if CANNOT_TASK in user:
            return "Maalesef bunu yapamıyorum, elimdeki araçlar bu iş için uygun değil."
        if DIRECT_TASK in user:
            return "Bu konuda kısaca şunu söyleyebilirim: en iyisi adım adım ilerlemek ve sabırlı olmak."
        if THANKS_A_TASK in user:
            return "Rica ederim, kolay gelsin."
        raise AssertionError("unknown prompt")
    return chat


if __name__ == "__main__":
    from collections import Counter

    # unit checks of the matchers
    assert calc("(120 - 15) * 3") == 315 and calc("1249,9*3") == calc("1249.9 * 3")
    assert num_in("1.250 lira", 1250) and num_in("iki buçuk kilo", 2.5) and not num_in("125 lira", 1250)
    assert time_in("saat 08:15'te", "08:15") and time_in("8.15", "08:15") and not time_in("18:15", "08:15")
    assert date_in("14 Mart 2027 günü", "2027-03-14", True) and not date_in("14 Mart", "2027-03-14", True)
    assert present(lite(TOOLS["get_weather"]["params"]["city"]), "Çanakkale", "canakkale'de hava nasil")
    assert present(lite(TOOLS["set_lights"]["params"]["state"]), "on", "salonun ışığını açar mısın")
    assert same_arg(TOOLS["get_weather"]["params"]["city"], "İzmir", "izmir")
    assert same_arg(TOOLS["calculate"]["params"]["expression"], "125 * 18", "18*125")
    assert not same_arg(TOOLS["get_weather"]["params"]["city"], "İzmir", "Ankara")
    b = Bank()
    b.obj({"price": 1249.9, "departure": "08:15", "duration_min": 95, "date": "2027-03-14"})
    assert not invented("1.249,90 lira, 08:15'te, 1 saat 35 dakika, 14 Mart 2027", b)
    assert invented("Bilet 1.500 lira.", b) and invented("Otuz yedi kişi gitti.", b)
    print("unit checks passed")

    # the plan: determinism and weights
    assert spec(3, 7) == spec(3, 7) and json.dumps(spec(3, 7), ensure_ascii=False)
    big = [spec(k, i) for k in range(10) for i in range(SHARD)]
    sw = Counter(x["scenario"] for x in big)
    print("scenario shares over 10,000 specs:", {k: f"{v / len(big):.1%}" for k, v in sw.most_common()})
    print("no-call kinds:", dict(Counter(x["nocall"] for x in big if x["nocall"])),
          "follow-ups:", dict(Counter((x["followup"] or {}).get("kind") for x in big)))
    print("offered tools per conversation:", dict(sorted(Counter(len(x["offered"]) for x in big).items())))
    for x in big:
        for c in x["calls"] + ([x["followup"]["call"]] if x["followup"] and x["followup"]["kind"] == "change" else []):
            assert validate(c["args"], fn_spec(TOOLS[c["name"]])["function"]["parameters"]) is None, (x["id"], c)

    # the honest fake teacher drives make() until every scenario and every tool has been seen
    reasons, by_sc, rows, ncalls, used = Counter(), Counter(), [], Counter(), set()
    sample_row = {}
    n = 0
    for k in range(5):
        for i in range(SHARD):
            if n >= 300 and used >= set(NAMES) and len(by_sc) == len(SCEN_W):
                break
            s = spec(k, i)
            rs, why = make(s, fake_teacher(s))
            n += 1
            reasons.update(why)
            for row in rs:
                check_row(row)
                rows.append(row)
                by_sc[row["meta"]["scenario"]] += 1
                ncalls[row["meta"]["scenario"]] += row["meta"]["teacher_calls"]
                used |= set(row["meta"]["called"])
                sample_row.setdefault(row["meta"]["scenario"], row)
            if not rs or why != ["tools_kept"]:
                print("not kept:", s["id"], s["scenario"], why, s["calls"][:1] or s["nocall"])
    print(f"\nfake run: {len(rows)} rows from {n} specs; reasons {dict(reasons.most_common())}")
    print("rows per scenario:", dict(by_sc), "| teacher calls per conversation:",
          {k: round(ncalls[k] / by_sc[k], 2) for k in by_sc})
    missing_tools = set(NAMES) - used
    print(f"tools called: {len(used)} of {len(NAMES)}" + (f"; never: {sorted(missing_tools)}" if missing_tools else ""))
    assert reasons["tools_kept"] == n and not missing_tools and len(by_sc) == len(SCEN_W)

    # negative tests: each planted mistake gives its reason
    def first_spec(pred):
        for k in range(5):
            for i in range(SHARD):
                s = spec(k, i)
                if pred(s):
                    return s
        raise AssertionError("no spec")
    single_str = first_spec(lambda s: s["scenario"] == "single" and not s["followup"] and len(s["offered"]) >= 2 and
                            any(TOOLS[s["calls"][0]["name"]]["params"][k]["kind"] in ("city", "str", "name", "place", "text", "id")
                                for k in s["calls"][0]["args"]) and
                            TOOLS[s["calls"][0]["name"]]["keys"](s["calls"][0]["args"], execute(s, s["calls"][0], 0), s["calls"][0]["focus"]))
    nocall = first_spec(lambda s: s["scenario"] == "nocall" and not s["followup"])
    multi = first_spec(lambda s: s["scenario"] == "single" and len(mentions(s)) >= 2 and not s["followup"])
    for s, bad, want in [(single_str, "wrong_tool", "call_wrong_tool"), (single_str, "wrong_arg", "call_arg_value"),
                         (single_str, "invent", "final_invented_number"), (nocall, "nocall_call", "nocall_tool_call"),
                         (multi, "drop_value", "u_value_missing")]:
        rs, why = make(s, fake_teacher(s, bad))
        assert not rs and why == [want], (bad, why)
        print(f"negative test {bad}: {why[0]}")

    for sc in [x[0] for x in SCEN_W]:
        print(f"\n--- {sc}")
        print(json.dumps({k: v for k, v in sample_row[sc].items() if k != "tools"}, ensure_ascii=False, indent=1))
    print("\nsample call prompt length (est. tokens):",
          int(C.est_tok(json.dumps([fn_spec(TOOLS[n])["function"] for n in sample_row["parallel"]["meta"]["offered"]], ensure_ascii=False))))
