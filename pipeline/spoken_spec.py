"""Spoken-style replies for a voice assistant, in Turkish. Code samples an everyday intent (63 of them: unit
conversions, day and date arithmetic, sums and prices, a few calendar and word facts, cooking times, small talk,
wording help) and its fillers; the teacher writes the user's utterance and a reply of at most two sentences with no
markup, lists, digits or emoji, numbers as Turkish words, informal "sen" throughout. For the verifiable intents code
computes the right value and the reply must say it in Turkish number words with its unit (gen_common.number_runs),
and the utterance must carry the operands; otherwise the row is dropped. Module interface used by gen_run: VERSION,
SHARD, n_shards, spec, make."""
from __future__ import annotations

import datetime as dt
import json
import random
import re

import gen_common as G

VERSION = "spoken_v1"
SHARD = 1000
N_SHARDS = 120
say = G.say_number


def n_shards():
    return N_SHARDS


WEEKDAYS = ["pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar"]
MONTHS = ["ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık"]
CAP = lambda w: w[:1].replace("i", "İ").upper() + w[1:]


def num(v, *units):
    return ("num", v, list(units))


def word(*aliases):
    return ("word", list(aliases))


def hours_alts(total_min):
    """Ways to say a duration in hours: 2 saat 30 dakika, or 2 buçuk saat; whole hours alone."""
    h, m = divmod(total_min, 60)
    alts = []
    if m == 0:
        alts.append([num(h, "saat")])
    else:
        alts.append([num(h, "saat"), num(m, "dakika")] if h else [num(m, "dakika")])
        if m == 30:
            alts.append([num(h + 0.5, "saat")])
    return alts


def clock_alts(t):
    """A clock time t in hours (half hours allowed), said the twelve or the twenty-four hour way."""
    h = int(t)
    frac = t - h
    return [[num(v + frac)] for v in sorted({h % 12 or 12, h if h >= 12 else h + 12})]


def clock_say(t):
    h = int(t) % 12 or 12
    return say(h) + (" buçuk" if t % 1 else "")


_LOC = {"bir": "birde", "iki": "ikide", "üç": "üçte", "dört": "dörtte", "beş": "beşte", "altı": "altıda", "yedi": "yedide",
        "sekiz": "sekizde", "dokuz": "dokuzda", "on": "onda", "buçuk": "buçukta"}


def clock_at(t):
    """'saat üç buçukta', 'saat on birde'."""
    w = clock_say(t).split()
    return "saat " + " ".join(w[:-1] + [_LOC[w[-1]]])


# ---------------------------------------------------------------- verifiable intents: (brief, say, operands, operand words, expected)
def i_km_m(r):
    x = r.choice([1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 1.5, 2.5, 3.5])
    return f"{say(x)} kilometrenin kaç metre ettiğini soruyor", f"{say(x * 1000)} metre", [x], [], [[num(x * 1000, "metre")]]


def i_m_km(r):
    x = r.choice(range(500, 10001, 500))
    return f"{say(x)} metrenin kaç kilometre olduğunu soruyor", f"{say(x / 1000)} kilometre", [x], [], [[num(x / 1000, "kilometre")]]


def i_kg_g(r):
    x = r.choice([1, 2, 3, 4, 5, 1.5, 2.5, 0.5])
    return f"{say(x)} kilonun kaç gram olduğunu soruyor", f"{say(x * 1000)} gram", [x], [], [[num(x * 1000, "gram")]]


def i_g_kg(r):
    x = r.choice(range(1500, 6001, 500))
    return f"{say(x)} gramın kaç kilo ettiğini soruyor", f"{say(x / 1000)} kilo", [x], [], [[num(x / 1000, "kilo", "kilogram")]]


def i_l_ml(r):
    x = r.choice([1, 2, 3, 4, 5, 1.5, 2.5, 0.5])
    return f"{say(x)} litrenin kaç mililitre olduğunu soruyor", f"{say(x * 1000)} mililitre", [x], [], [[num(x * 1000, "mililitre")]]


def i_h_min(r):
    x = r.choice([1, 2, 3, 4, 5, 6, 8, 10, 1.5, 2.5, 3.5])
    return f"{say(x)} saatin kaç dakika ettiğini soruyor", f"{say(x * 60)} dakika", [x], [], [[num(x * 60, "dakika")]]


def i_min_h(r):
    m = r.choice(range(70, 301, 5))
    h, mm = divmod(m, 60)
    s = f"{say(h)} saat" + (f" {say(mm)} dakika" if mm else "")
    return f"{say(m)} dakikanın kaç saat ettiğini soruyor", s, [m], [], hours_alts(m)


def i_min_s(r):
    x = r.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 1.5, 2.5])
    return f"{say(x)} dakikanın kaç saniye olduğunu soruyor", f"{say(x * 60)} saniye", [x], [], [[num(x * 60, "saniye")]]


def i_day_h(r):
    x = r.choice([2, 3, 4, 5, 6, 7, 10, 1.5])
    return f"{say(x)} günün kaç saat ettiğini soruyor", f"{say(x * 24)} saat", [x], [], [[num(x * 24, "saat")]]


def i_week_day(r):
    x = r.choice([2, 3, 4, 5, 6, 8, 10, 12])
    return f"{say(x)} haftanın kaç gün ettiğini soruyor", f"{say(x * 7)} gün", [x], [], [[num(x * 7, "gün")]]


def i_year_month(r):
    x = r.choice([2, 3, 4, 5, 1.5, 2.5, 3.5])
    return f"{say(x)} yılın kaç ay ettiğini soruyor", f"{say(x * 12)} ay", [x], [], [[num(x * 12, "ay")]]


def i_cm_m(r):
    x = r.choice(range(110, 251, 5))
    m, cm = divmod(x, 100)
    alts = [[num(x / 100, "metre")], [num(m, "metre"), num(cm, "santim", "santimetre")]]
    return (f"{say(x)} santimetrenin kaç metre olduğunu soruyor", f"{say(x / 100, half='')} metre, yani {say(m)} metre {say(cm)} santim",
            [x], [], alts)


def i_dozen(r):
    x, item = r.choice([2, 3, 4, 5, 6]), r.choice(["yumurta", "kalem", "bardak", "gül", "çatal"])
    return (f"{say(x)} düzine {item} kaç tane eder diye soruyor", f"{say(x * 12)} tane", [x], [[item]],
            [[num(x * 12, "tane", "adet", item)]])


def i_sum2(r):
    a, b = r.randint(12, 480), r.randint(12, 480)
    return f"{say(a)} ile {say(b)} toplamının kaç ettiğini soruyor", say(a + b), [a, b], [], [[num(a + b)]]


def i_sum3(r):
    items = r.sample(["ekmek", "süt", "peynir", "yumurta", "domates", "zeytin", "çay", "makarna", "deterjan", "meyve suyu"], 3)
    ps = [r.randint(8, 180) for _ in items]
    lst = ", ".join(f"{it} {say(p)} lira" for it, p in zip(items, ps))
    return (f"markette aldıklarının toplam tutarını soruyor: {lst}", f"{say(sum(ps))} lira", ps, [], [[num(sum(ps), "lira")]])


def i_diff(r):
    have = r.choice(range(100, 1001, 50))
    spent = r.randint(15, have - 10)
    return (f"cebinde {say(have)} lira olduğunu, {say(spent)} lira harcadığını söyleyip ne kadar kaldığını soruyor",
            f"{say(have - spent)} lira", [have, spent], [], [[num(have - spent, "lira")]])


def i_mult(r):
    p, q = r.randint(5, 60), r.randint(2, 12)
    item = r.choice(["defterden", "simitten", "kalemden", "dondurmadan", "kahveden", "biletten"])
    return (f"tanesi {say(p)} lira olan {item} {say(q)} tane alırsa kaç lira ödeyeceğini soruyor", f"{say(p * q)} lira",
            [p, q], [], [[num(p * q, "lira")]])


def i_split(r):
    n = r.randint(2, 8)
    each = r.choice(range(40, 601, 5))
    return (f"{say(n * each)} liralık hesabı {say(n)} kişi eşit bölüşürse kişi başı ne düşeceğini soruyor", f"{say(each)} lira",
            [n * each, n], [], [[num(each, "lira")]])


def i_percent(r):
    base, pct = r.choice(range(100, 2001, 100)), r.choice([10, 15, 20, 25, 30, 40, 50, 5])
    v = base * pct / 100
    return (f"{say(base)} liralık bir tutarın yüzde {say(pct)} kadarının kaç lira ettiğini soruyor", f"{say(v)} lira", [base, pct], [],
            [[num(v, "lira")]])


def i_discount(r):
    base, pct = r.choice(range(200, 3001, 100)), r.choice([10, 20, 25, 30, 40, 50])
    v = base * (100 - pct) / 100
    return (f"{say(base)} liralık bir ürüne yüzde {say(pct)} indirim yapılınca kaç liraya düşeceğini soruyor", f"{say(v)} lira",
            [base, pct], [], [[num(v, "lira")]])


def i_weekday_after(r):
    t, off = r.randrange(7), r.choice([2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20])
    d = WEEKDAYS[(t + off) % 7]
    return (f"bugünün {WEEKDAYS[t]} olduğunu söyleyip {say(off)} gün sonra hangi gün olacağını soruyor", CAP(d), [off],
            [[WEEKDAYS[t]]], [[word(d)]])


def i_weekday_before(r):
    t, off = r.randrange(7), r.choice([2, 3, 4, 5, 6])
    d = WEEKDAYS[(t - off) % 7]
    return (f"bugünün {WEEKDAYS[t]} olduğunu söyleyip {say(off)} gün önce hangi gün olduğunu soruyor", CAP(d), [off],
            [[WEEKDAYS[t]]], [[word(d)]])


def i_date_after(r):
    d0 = dt.date(2027, r.randint(3, 11), r.randint(1, 28))
    off = r.randint(3, 25)
    d1 = d0 + dt.timedelta(days=off)
    return (f"{say(d0.day)} {CAP(MONTHS[d0.month - 1])} tarihinden {say(off)} gün sonrasının hangi tarih olduğunu soruyor",
            f"{say(d1.day)} {CAP(MONTHS[d1.month - 1])}", [d0.day, off], [[MONTHS[d0.month - 1]]],
            [[num(d1.day, MONTHS[d1.month - 1])]])


def i_days_until(r):
    m = r.randint(1, 12)
    a = r.randint(1, 15)
    b = r.randint(a + 2, 28)
    return (f"bugünün {say(a)} {CAP(MONTHS[m - 1])} olduğunu söyleyip {say(b)} {CAP(MONTHS[m - 1])} tarihine kaç gün kaldığını soruyor",
            f"{say(b - a)} gün", [a, b], [[MONTHS[m - 1]]], [[num(b - a, "gün")]])


def i_age(r):
    y, t = r.randint(1950, 2015), r.choice([2026, 2027])
    return (f"{say(y)} doğumlu birinin {say(t)} yılında kaç yaşına gireceğini soruyor", f"{say(t - y)} yaş", [y, t], [],
            [[num(t - y, "yaş")]])


def i_clock_add(r):
    st = r.choice([1, 2, 3, 4, 5, 6, 7, 8, 1.5, 2.5, 3.5, 4.5, 6.5, 7.5])
    du = r.choice([1, 1.5, 2, 2.5, 3])
    end = st + du
    return (f"{clock_at(st)} başlayan ve {say(du)} saat süren bir filmin saat kaçta biteceğini soruyor",
            f"saat {clock_say(end)}", [st, du], [], clock_alts(end))


def i_clock_minus(r):
    h, back = r.randint(3, 11), r.choice([0.5, 1, 1.5])
    t = h - back
    bs = "yarım saat" if back == 0.5 else f"{say(back)} saat"
    return (f"toplantısının {clock_at(h)} olduğunu, {bs} önce yola çıkması gerektiğini söyleyip kaçta çıkması gerektiğini soruyor",
            f"saat {clock_say(t)}", [h] + ([back] if back != 0.5 else []), [], clock_alts(t))


def i_recipe(r):
    bn, tn = r.choice([(2, 4), (4, 6), (4, 2), (2, 6), (4, 8), (6, 3)])
    ing, unit = r.choice([("un", "gram"), ("şeker", "gram"), ("pirinç", "gram"), ("mercimek", "gram"), ("süt", "mililitre"),
                          ("tereyağı", "gram")])
    per = r.choice([25, 50, 75, 100, 125, 150])
    return (f"{say(bn)} kişilik bir tarifte {say(bn * per)} {unit} {ing} olduğunu söyleyip {say(tn)} kişi için ne kadar gerektiğini "
            "soruyor", f"{say(tn * per)} {unit}", [bn, bn * per, tn], [[ing]], [[num(tn * per, unit)]])


def i_speed(r):
    v, t = r.choice([40, 50, 60, 80, 90, 100, 120]), r.choice([1, 1.5, 2, 2.5, 3, 4])
    return (f"saatte {say(v)} kilometre hızla {say(v * t)} kilometre yolun kaç saat süreceğini soruyor",
            f"{say(t)} saat", [v, v * t], [], hours_alts(int(t * 60)))


def i_savings(r):
    w, n = r.choice(range(20, 201, 10)), r.randint(3, 12)
    return (f"her hafta {say(w)} lira biriktirirse {say(n)} haftada ne kadar birikeceğini soruyor", f"{say(w * n)} lira", [w, n], [],
            [[num(w * n, "lira")]])


def i_month_days(r):
    m = r.randint(1, 12)
    if m == 2:
        y = r.choice([2027, 2028])
        d = 29 if y == 2028 else 28
        return (f"{say(y)} yılında şubat ayının kaç gün çektiğini soruyor", f"{say(d)} gün", [y], [["şubat"]], [[num(d, "gün")]])
    d = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]
    return f"{CAP(MONTHS[m - 1])} ayının kaç gün çektiğini soruyor", f"{say(d)} gün", [], [[MONTHS[m - 1]]], [[num(d, "gün")]]


def i_time_fact(r):
    q, v, u = r.choice([("bir günde kaç dakika olduğunu", 1440, "dakika"), ("bir saatte kaç saniye olduğunu", 3600, "saniye"),
                        ("bir haftada kaç saat olduğunu", 168, "saat"), ("bir günde kaç saniye olduğunu", 86400, "saniye")])
    return f"{q} soruyor", f"{say(v)} {u}", [], [], [[num(v, u)]]


CAPITALS = [("Fransa", ["Paris"]), ("Almanya", ["Berlin"]), ("İtalya", ["Roma"]), ("İspanya", ["Madrid"]), ("Japonya", ["Tokyo"]),
            ("Mısır", ["Kahire"]), ("Yunanistan", ["Atina"]), ("Azerbaycan", ["Bakü"]), ("Rusya", ["Moskova"]),
            ("İngiltere", ["Londra"]), ("Portekiz", ["Lizbon"]), ("Kanada", ["Ottawa"]), ("Avustralya", ["Kanberra", "Canberra"]),
            ("Çin", ["Pekin"]), ("Gürcistan", ["Tiflis"]), ("Bulgaristan", ["Sofya"]), ("İran", ["Tahran"]), ("Irak", ["Bağdat"]),
            ("Macaristan", ["Budapeşte"]), ("Polonya", ["Varşova"]), ("Avusturya", ["Viyana"]), ("Norveç", ["Oslo"]),
            ("İsveç", ["Stokholm"]), ("Türkiye", ["Ankara"]), ("Kazakistan", ["Astana"]), ("Arjantin", ["Buenos Aires"])]


def i_capital(r):
    c, caps = r.choice(CAPITALS)
    return f"{genitive(c)} başkentini soruyor", caps[0], [], [[c]], [[word(*caps)]]


def genitive(name):
    """Proper-noun genitive with an apostrophe: Fransa'nın, Türkiye'nin, Irak'ın, Çin'in."""
    v = [ch for ch in name.lower() if ch in "aıoueiöü"][-1]
    suf = {"a": "ın", "ı": "ın", "o": "un", "u": "un", "e": "in", "i": "in", "ö": "ün", "ü": "ün"}[v]
    return name + "'" + ("n" + suf if name[-1].lower() in "aıoueiöü" else suf)


SPELL = [("herkez", "herkes"), ("yalnış", "yanlış"), ("şöför", "şoför"), ("orjinal", "orijinal"), ("eşortman", "eşofman"),
         ("kirbit", "kibrit"), ("yanlız", "yalnız"), ("puğaça", "poğaça"), ("klavuz", "kılavuz"), ("egsoz", "egzoz"),
         ("laboratuar", "laboratuvar"), ("kuvaför", "kuaför"), ("antreman", "antrenman"), ("sandaviç", "sandviç"),
         ("meyva", "meyve"), ("yada", "ya da"), ("herşey", "her şey"), ("birşey", "bir şey")]


def i_spelling(r):
    wrong, right = r.choice(SPELL)
    a, b = (wrong, right) if r.random() < 0.5 else (right, wrong)
    return f"\"{a}\" mı yoksa \"{b}\" mı yazıldığını, hangisinin doğru olduğunu soruyor", right, [], [[a.split()[0]]], \
        [[("spell", wrong, right)]]


SYN = [("ihtiyar", ["yaşlı"]), ("misafir", ["konuk"]), ("hediye", ["armağan"]), ("kelime", ["sözcük"]), ("sual", ["soru"]),
       ("fakir", ["yoksul"]), ("mektep", ["okul"]), ("talebe", ["öğrenci"]), ("hekim", ["doktor"]), ("ırmak", ["nehir"]),
       ("sene", ["yıl"]), ("ulus", ["millet"]), ("yanıt", ["cevap"]), ("kara", ["siyah"]), ("ak", ["beyaz"]), ("konuk", ["misafir"])]
ANT = [("uzun", ["kısa"]), ("sıcak", ["soğuk"]), ("ağır", ["hafif"]), ("geniş", ["dar"]), ("kolay", ["zor"]), ("erken", ["geç"]),
       ("cesur", ["korkak"]), ("temiz", ["kirli"]), ("ucuz", ["pahalı"]), ("ıslak", ["kuru"]), ("yumuşak", ["sert"]),
       ("derin", ["sığ"]), ("aydınlık", ["karanlık"]), ("dolu", ["boş"]), ("açık", ["kapalı"]), ("alçak", ["yüksek"])]


def i_synonym(r):
    w, ok = r.choice(SYN)
    return f"\"{w}\" kelimesinin eş anlamlısını soruyor", ok[0], [], [[w]], [[word(*ok)]]


def i_antonym(r):
    w, ok = r.choice(ANT)
    return f"\"{w}\" kelimesinin zıt anlamlısını soruyor", ok[0], [], [[w]], [[word(*ok)]]


VERIFIABLE = [i_km_m, i_m_km, i_kg_g, i_g_kg, i_l_ml, i_h_min, i_min_h, i_min_s, i_day_h, i_week_day, i_year_month, i_cm_m,
              i_dozen, i_sum2, i_sum3, i_diff, i_mult, i_split, i_percent, i_discount, i_weekday_after, i_weekday_before,
              i_date_after, i_days_until, i_age, i_clock_add, i_clock_minus, i_recipe, i_speed, i_savings, i_month_days,
              i_time_fact, i_capital, i_spelling, i_synonym, i_antonym]

# ---------------------------------------------------------------- open intents: (name, brief with {fillers}, fillers)
FILL = {
    "kivam": ["rafadan", "kayısı kıvamında", "katı"], "kimle": ["çocuklarıyla", "arkadaşlarıyla", "tek başına", "eşiyle"],
    "ders": ["matematik", "tarih", "İngilizce", "fizik", "ehliyet"], "spor": ["koşuya", "yüzmeye", "yogaya", "bisiklete binmeye"],
    "hava": ["çok güzel ve güneşli", "yağmurlu", "karlı", "çok rüzgârlı", "bunaltıcı derecede sıcak"],
    "ortam": ["evde", "yağmurlu bir pazar günü", "akşam yemeğinden sonra", "uzun bir otobüs yolculuğunda"],
    "not": ["yarın dişçi", "anneyi ara", "fatura son gün cuma", "kuru temizlemeden ceketi al", "spor çantasını hazırla",
            "eczaneden ilaç al"],
    "kime": ["patronuna", "en yakın arkadaşına", "annesine", "ev arkadaşına", "öğretmenine"],
    "yer": ["fırının hemen yanında", "postanenin tam karşısında", "camiyi geçince sağda", "parkın köşesinde", "bankanın üst katında"],
    "yol": ["ana caddeden sola dönüp ikinci sokağa girmek, sonra market geçince sağdaki sarı bina",
            "otobüs durağından karşıya geçip fırının yanındaki dar sokaktan yukarı çıkmak",
            "köprüyü geçince ilk sağa dönmek, eczanenin üstündeki ikinci kat",
            "metrodan çıkınca parkın içinden geçip okulun arkasındaki sokağa girmek"],
    "kelime": ["mütevazı", "teferruat", "müsamaha", "istisna", "aşina", "itina", "tereddüt", "vefa", "gayret", "hasret",
               "tevazu", "müsait"],
}
OPEN = [
    ("pisirme_yumurta", "yumurtayı {kivam} haşlamak için kaç dakika kaynatması gerektiğini soruyor"),
    ("pisirme_makarna", "makarnayı kaç dakika haşlaması gerektiğini ve suya tuz ne zaman atılacağını soruyor"),
    ("pisirme_pilav", "pirinç pilavını pişirdikten sonra ne kadar demlendirmesi gerektiğini soruyor"),
    ("pisirme_mercimek", "kırmızı mercimek çorbasının ortalama ne kadar sürede piştiğini soruyor"),
    ("pisirme_tavuk", "fırında tavuk butunu kaç derecede ve yaklaşık ne kadar pişirmesi gerektiğini soruyor"),
    ("pisirme_cay", "demlikteki çayın kaç dakika demlenmesi gerektiğini soruyor"),
    ("pisirme_kahve", "Türk kahvesini köpüklü yapmak için nelere dikkat etmesi gerektiğini soruyor"),
    ("pisirme_patates", "patatesi haşlamanın ne kadar sürdüğünü ve piştiğini nasıl anlayacağını soruyor"),
    ("pisirme_et", "dondurucudaki eti nasıl ve ne kadar sürede çözdürmesi gerektiğini soruyor"),
    ("pisirme_kek", "keki kaç derecede ve kaç dakika pişirmesi gerektiğini soruyor"),
    ("sohbet_gunaydin", "sabah asistana günaydın diyor ve güne enerjik başlamak için kısa bir öneri istiyor"),
    ("sohbet_hal", "asistana hal hatır soruyor; asistan kısa ve sıcak karşılık verip sohbeti kullanıcıya çeviriyor"),
    ("sohbet_tesekkur", "az önce aldığı yardım için teşekkür ediyor"),
    ("sohbet_iyigece", "yatmadan önce iyi geceler diyor ve yarın erken kalkacağını söylüyor"),
    ("sohbet_sikildim", "{ortam} canının sıkıldığını söyleyip yapabileceği bir şey önermesini istiyor"),
    ("sohbet_hava", "bugün havanın {hava} olduğunu söyleyerek sohbet açıyor"),
    ("sohbet_haftasonu", "hafta sonu {kimle} yapabileceği bir etkinlik önerisi istiyor"),
    ("sohbet_sinav", "yarın {ders} sınavı olduğunu ve biraz gergin olduğunu söylüyor"),
    ("sohbet_yorgun", "işten çok yorgun döndüğünü söyleyip akşamı nasıl dinlenerek geçirebileceğini soruyor"),
    ("sohbet_spor", "{spor} başlamak istediğini ama sürekli ertelediğini söylüyor"),
    ("ifade_hatirlatma", "telefonuna \"{not}\" diye bir hatırlatma yazacağını, bunu daha düzgün bir cümleyle nasıl yazabileceğini soruyor"),
    ("ifade_gec", "{kime} biraz geç kalacağını söyleyen kısa bir mesaj cümlesi istiyor"),
    ("ifade_dogumgunu", "{kime} söyleyebileceği kısa bir doğum günü kutlama cümlesi istiyor"),
    ("ifade_ozur", "{kime} buluşmayı unuttuğu için özür dileyen kısa bir cümle istiyor"),
    ("ifade_yol", "arkadaşına evinin yolunu tarif edecek; yol şöyle: {yol}. Bunu kısa ve anlaşılır bir cümleyle nasıl söyleyeceğini soruyor"),
    ("ifade_yer", "eczanenin yerini soran birine eczanenin {yer} olduğunu kısa bir cümleyle nasıl söyleyeceğini soruyor"),
    ("kelime_anlam", "\"{kelime}\" kelimesinin ne anlama geldiğini soruyor"),
]
INTENTS = [(f.__name__[2:], f) for f in VERIFIABLE] + [(n, b) for n, b in OPEN]
assert len(INTENTS) == 63 and len({n for n, _ in INTENTS}) == 63

STYLES = ["kısa ve doğrudan", "günlük konuşma dilinde, biraz dolambaçlı", "acelesi var", "kibar", "samimi, arkadaşıyla konuşur gibi",
          "düşünerek konuşuyor, \"şey\" gibi dolgu sözcükleri olabilir"]
SYSTEMS = [
    "Sesli asistan modundasın. Cevapların yüksek sesle okunacak. Kullanıcıya \"sen\" diye hitap et, samimi ama saygılı konuş. "
    "En fazla iki kısa cümle kur; madde işareti, başlık, emoji ya da özel işaret kullanma, sayıları yazıyla söyle.",
    "Sesli bir asistansın ve cevapların konuşma olarak okunuyor. Kullanıcıya \"sen\" diye hitap et. En fazla iki kısa cümleyle, "
    "konuşur gibi cevap ver; liste, emoji ya da işaret kullanma, sayıları yazıyla söyle.",
    "Sesli asistan olarak konuşuyorsun. Hitabın hep \"sen\" olsun, sıcak ve sade konuş. Cevabın en fazla iki kısa cümle olsun; "
    "rakam yerine sayıları yazıyla söyle, madde işareti ya da emoji kullanma.",
]
SPEC_KEYS = ("intent", "verifiable", "brief", "say", "style", "sys_i")


def spec(k, i):
    r = random.Random(f"{VERSION}-{k}-{i}")
    name, b = r.choice(INTENTS)
    s = {"id": f"{VERSION}-{k:05d}-{i:04d}", "intent": name, "style": r.choice(STYLES), "sys_i": r.randrange(len(SYSTEMS))}
    if callable(b):
        brief, said, ops, op_words, expect = b(r)
        s.update(verifiable=True, brief=brief, say=said, operands=ops, operand_words=op_words, expect=expect)
    else:
        fills = {key: r.choice(v) for key, v in FILL.items() if "{" + key + "}" in b}
        s.update(verifiable=False, brief=b.format(**fills), say=None, operands=[], operand_words=[], expect=None)
    return s


GEN_SYS = ("Türkçe sesli asistan konuşmaları yazan bir editörsün. Kullanıcı cümleleri gerçekten sesli söylenmiş gibi doğal ve "
           "günlük bir Türkçeyle, asistan cevapları kısa, sıcak ve sade olmalı. Çeviri kokan ifadeler kullanma.")


def gen_prompt(s):
    L = ["Bir sesli asistan için tek bir soru ve cevap yaz.", f"Kullanıcı {s['brief']}.", f"Kullanıcının konuşma biçimi: {s['style']}."]
    if s["verifiable"]:
        L.append(f"Doğru cevap: {s['say']}. Cevapta bu değeri yazıyla, aynen söyle; hesabı ya da açıklamayı uzatma.")
    L += ["", "Kurallar:",
          "- kullanici: Kullanıcının asistana sesli söylediği tek bir cümle ya da kısa bir soru, en fazla otuz kelime. Rakam kullanma; "
          "bütün sayıları yazıyla yaz" + (" ve verilen değerlerin hepsini geçir." if s["operands"] or s["operand_words"] else "."),
          "- yanit: Asistanın sesli cevabı; en fazla iki kısa cümle, toplam en fazla otuz beş kelime. Kullanıcıya \"sen\" diye hitap "
          "et, \"siz\" kullanma. Rakam, madde işareti, başlık, emoji, tırnak, parantez ya da özel işaret kullanma; sayıları yazıyla "
          "yaz. Doğrudan cevap ver, gereksiz giriş cümlesi kurma.",
          "", "Yalnızca şu anahtarları olan bir JSON nesnesi döndür: kullanici, yanit."]
    return "\n".join(L)


SCHEMA = {"type": "object", "properties": {"kullanici": {"type": "string"}, "yanit": {"type": "string"}},
          "required": ["kullanici", "yanit"], "additionalProperties": False}
_FORMAL = re.compile(r"\b(siz|sizin|size|sizi|sizde|sizden|sizce|sizinle)\b|\w{2,}(sınız|siniz|sunuz|sünüz|ınız|iniz|unuz|ünüz)")
_SYMBOLS = re.compile(r"[\"«»()\[\]{}<>/\\*#:;=+%&$€₺@_~^|]")


def req_ok(text, req):
    if req[0] == "num":
        return G.has_value(text, req[1], req[2])
    if req[0] == "word":
        return G.has_word(text, req[1])
    if req[0] == "spell":  # the right form said, and before the wrong one if both occur
        f, wrong, right = G.fold(text), G.fold(req[1]), G.fold(req[2])
        i, j = f.find(right), f.find(wrong)
        return i >= 0 and (j < 0 or i < j)
    return False


def check(s, d):
    u, y = d["kullanici"].strip(), d["yanit"].strip()
    if not (3 <= len(u.split()) <= 30) or G.DIGIT.search(u) or G.bad_form(u):
        return "utterance_form"
    if G.DIGIT.search(y):
        return "reply_digits"
    if G.bad_form(y) or _SYMBOLS.search(y):
        return "reply_markup"
    if not G.ends_clean(y) or len(G.sentences(y)) > 2 or len(y.split()) > 40:
        return "reply_length"
    if _FORMAL.search(G.fold(y)):
        return "reply_register"
    if s["verifiable"]:
        vals = [r["value"] for r in G.number_runs(u) if not r["ordinal"]]
        if any(all(abs(v - o) > 1e-9 for v in vals) for o in s["operands"]) or \
                not all(G.has_word(u, ws) or any(G.fold(w) in G.fold(u) for w in ws) for ws in s["operand_words"]):
            return "utterance_operands"
        if not any(all(req_ok(y, q) for q in alt) for alt in s["expect"]):
            return "reply_wrong_value"
    return None


def make(s, chat):
    try:
        d, _ = G.extract_json(chat([{"role": "system", "content": GEN_SYS}, {"role": "user", "content": gen_prompt(s)}],
                                   260, 0.7, SCHEMA))
        if not (isinstance(d.get("kullanici"), str) and isinstance(d.get("yanit"), str)):
            raise ValueError("shape")
    except (ValueError, json.JSONDecodeError):
        return [], "gen_parse"
    why = check(s, d)
    if why:
        return [], why
    row = {"id": s["id"], "kind": s["intent"], "verifiable": s["verifiable"],
           "messages": [{"role": "system", "content": SYSTEMS[s["sys_i"]]}, {"role": "user", "content": d["kullanici"].strip()},
                        {"role": "assistant", "content": d["yanit"].strip()}],
           "expected": s["say"], "spec": {k: s[k] for k in SPEC_KEYS}}
    return [row], "kept"
