"""Turkish worked maths, written fresh from sampled specifications (no seed problems, so no GSM8K lineage).
spec(k, i) is deterministic. A row is kept only if (1) the model's own arithmetic expression, evaluated by code,
equals its stated answer, (2) every number in that expression is in the problem text or is a unit constant,
and (3) a separate solve that sees only the problem reaches the same answer."""
import ast, json, operator as op, random, re

VERSION = "maths_tr_v1"
SHARD = 1000

SKILLS = [
 ("dört işlem, çok adımlı", "toplama, çıkarma, çarpma ve bölmenin birkaçını art arda gerektiren"),
 ("çarpma ve bölme", "eşit gruplara ayırma ya da tekrarlı toplama içeren"),
 ("kalanlı bölme", "bölme sonucunda kalanın ya da tam grup sayısının sorulduğu"),
 ("yüzde hesabı", "bir miktarın yüzdesini bulmayı gerektiren"),
 ("indirim ve zam", "yüzdeli indirim ya da zam sonrası fiyatın sorulduğu"),
 ("art arda yüzde değişimi", "önce zam sonra indirim gibi iki yüzde değişimi içeren"),
 ("kâr ve zarar", "alış ve satış fiyatı üzerinden kâr ya da zarar hesabı gerektiren"),
 ("KDV ve toplam tutar", "KDV eklenmiş ya da KDV'siz tutarın bulunduğu"),
 ("oran ve orantı", "doğru orantı kurmayı gerektiren"),
 ("ters orantı", "işçi sayısı ile süre gibi ters orantılı iki nicelik içeren"),
 ("hız, zaman ve yol", "sabit hızla gidilen yol ya da geçen sürenin sorulduğu"),
 ("karşılaşma ve yetişme", "iki aracın birbirine doğru ya da aynı yönde hareket ettiği"),
 ("yaş problemi", "kişilerin şimdiki, geçmişteki ya da gelecekteki yaşlarını ilişkilendiren"),
 ("işçi ve havuz", "birim zamanda yapılan iş ya da dolan havuz üzerinden kurulan"),
 ("ortalama", "aritmetik ortalama ya da eksik değerin ortalamadan bulunduğu"),
 ("para üstü ve alışveriş", "birkaç ürünün toplam tutarı ve para üstünün hesaplandığı"),
 ("birim dönüşümü", "gram-kilogram, metre-kilometre ya da dakika-saat dönüşümü içeren"),
 ("zaman ve saat", "başlangıç ve bitiş saatinden süre ya da süre toplamı hesaplanan"),
 ("çevre ve alan", "dikdörtgen ya da karenin çevre ve alanıyla ilgili"),
 ("hacim ve kapasite", "litre, bidon, depo ya da kutu kapasitesiyle ilgili"),
 ("kesirli miktarlar", "bir bütünün yarısı, üçte biri, dörtte üçü gibi kesirlerini kullanan"),
 ("ondalık sayılar", "kuruşlu fiyat ya da virgüllü ölçü içeren"),
 ("basit faiz", "anapara, yıllık faiz oranı ve süre üzerinden basit faiz hesaplanan"),
 ("taksit ve ödeme planı", "peşinat ve eşit taksitlerle ödeme içeren"),
 ("tasarruf ve birikim", "haftalık ya da aylık düzenli biriktirme içeren"),
 ("karışım", "iki farklı fiyat ya da orandaki ürünün karıştırıldığı"),
 ("verim ve üretim", "saatlik ya da günlük üretim miktarı üzerinden toplamın bulunduğu"),
 ("yakıt ve tüketim", "yüz kilometrede yakılan yakıt ya da depo hesabı içeren"),
 ("paylaştırma", "bir miktarın kişilere eşit ya da belirli bir farkla paylaştırıldığı"),
 ("fark ve kat ilişkisi", "'şu kadar fazlası', 'iki katı', 'yarısı' gibi ilişkilerle kurulan"),
 ("ardışık günler ve örüntü", "her gün sabit miktar artan ya da azalan bir düzen içeren"),
 ("ücret ve mesai", "saatlik ücret, fazla mesai ya da günlük kazanç hesabı içeren"),
 ("tarife ve fatura", "sabit ücret artı kullanım başına ücret içeren"),
 ("ölçek ve harita", "harita ölçeği ya da tarif ölçeklendirme içeren"),
 ("stok ve sayım", "depoya giren ve çıkan ürünlerin takip edildiği"),
 ("bilet ve gişe", "tam ve indirimli bilet satışından toplam gelirin bulunduğu"),
]
CONTEXTS = ["mahalle bakkalı", "semt pazarı", "okul kantini", "ilkokul sınıfı", "kırtasiye", "fırın", "çay bahçesi", "zeytinlik", "fındık bahçesi",
 "sera", "arı kovanları", "süt çiftliği", "balıkçı teknesi", "şehirler arası otobüs", "dolmuş hattı", "kargo şubesi", "inşaat şantiyesi",
 "marangoz atölyesi", "terzi dükkânı", "halı saha", "yüzme havuzu", "spor salonu", "belediye kütüphanesi", "düğün salonu", "lokanta mutfağı",
 "pastane", "kahvaltı salonu", "çiçekçi", "eczane deposu", "apartman yönetimi", "site otoparkı", "köy kahvesi", "yayla evi", "kamp alanı",
 "okul gezisi", "tren yolculuğu", "feribot seferi", "bisiklet turu", "akaryakıt istasyonu", "oto tamirhanesi", "matbaa", "tekstil atölyesi",
 "çay fabrikası", "un değirmeni", "mobilya mağazası", "beyaz eşya mağazası", "telefon tarifesi", "elektrik faturası", "su faturası",
 "banka hesabı", "öğrenci harçlığı", "ev taşıma", "badana ve boya işi", "bahçe çiti yapımı", "halı yıkama", "kermes", "okul tiyatrosu",
 "sinema salonu", "müze gişesi", "hayvanat bahçesi", "kitap fuarı", "tavuk çiftliği", "bağ bozumu", "pamuk tarlası", "sulama kanalı"]
NAMES = ["Elif", "Zeynep", "Defne", "Ayşe", "Fatma", "Merve", "Selin", "Ece", "Nehir", "Asya", "Hatice", "Emine", "Büşra", "İrem", "Derya",
 "Yusuf", "Mehmet", "Ahmet", "Mustafa", "Emre", "Can", "Kerem", "Burak", "Ömer", "Ali", "Hasan", "Hüseyin", "Murat", "Onur", "Tolga",
 "Deniz", "Umut", "Barış", "Cem", "Sinan", "Gül", "Nur", "Sevgi", "Kemal", "Rıza", "Nermin", "Şule", "Tarık", "Volkan", "Yasemin", "Zehra"]
TWISTS = ["", "", "", "Problemde çözüm için gerekmeyen bir sayı da geçsin.", "İki kişi ya da iki durum karşılaştırılsın.",
 "Sorulan şey bir ara sonuç değil, en sondaki fark ya da toplam olsun.", "Bir birim dönüşümü gereksin.", "Problem iki aşamalı bir olayı anlatsın.",
 "Soru 'en az kaç' ya da 'en fazla kaç' biçiminde olsun.", "Kişi adı kullanma; bir işletmeyi ya da kurumu anlat."]
CONST_OK = {0, 1, 2, 3, 4, 5, 6, 7, 10, 12, 24, 30, 60, 100, 1000}

GEN_SYS = ("Sen deneyimli bir matematik öğretmenisin ve Türkçe sözel problemler yazıyorsun. Problemlerin özgün, gerçekçi ve "
           "doğal bir Türkçeyle yazılmış olmalı; çeviri kokan ifadeler kullanma.")
SCHEMA = {"type": "object", "properties": {"soru": {"type": "string"}, "cozum": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 7},
          "ifade": {"type": "string"}, "cevap": {"type": "number"}}, "required": ["soru", "cozum", "ifade", "cevap"], "additionalProperties": False}


def spec(k, i):
    r = random.Random(f"{VERSION}-{k}-{i}")
    skill, desc = r.choice(SKILLS)
    return {"id": f"{VERSION}-{k:05d}-{i:04d}", "skill": skill, "desc": desc, "context": r.choice(CONTEXTS), "steps": r.choice([2, 2, 3, 3, 3, 4, 4, 5]),
            "grade": r.choice([3, 4, 5, 5, 6, 6, 7, 8]), "names": r.sample(NAMES, 2), "twist": r.choice(TWISTS),
            "answer_kind": r.choice(["tam sayı"] * 5 + ["en fazla iki ondalık basamaklı sayı"]),
            "magnitude": r.choice(["küçük sayılar (100'den küçük)", "orta büyüklükte sayılar (binlere kadar)", "orta büyüklükte sayılar (binlere kadar)", "büyük sayılar (on binler ve üstü)"])}


def gen_prompt(s):
    return (f"Bir sözel matematik problemi yaz.\nKonu: {s['skill']} ({s['desc']} bir problem).\nOrtam: {s['context']}.\n"
            f"Düzey: {s['grade']}. sınıf. Çözüm tam olarak {s['steps']} işlem adımı gerektirsin.\nSayılar: {s['magnitude']}. Cevap {s['answer_kind']} olsun.\n"
            f"Gerekirse şu adları kullan: {s['names'][0]}, {s['names'][1]}.\n{s['twist']}\n"
            "Kurallar:\n- Problemdeki bütün sayıları rakamla yaz, yazıyla yazma.\n- Problem tek bir sayısal cevabı olan tek bir soru sorsun; birimi soruda belirt.\n"
            "- 'cozum' alanına her adım için tek kısa satır yaz; her satırda yapılan işlem ve sonucu görünsün (örnek: '12 × 35 = 420 lira').\n"
            "- 'ifade' alanına cevabı veren tek bir aritmetik ifade yaz: yalnızca problemde geçen sayılar, + - * / ve parantez. Değişken, metin ya da birim yazma.\n"
            "- 'cevap' alanına yalnızca sayıyı yaz.\nYalnızca şu anahtarları olan bir JSON nesnesi döndür: soru, cozum, ifade, cevap.")


def solve_prompt(soru):
    return ("Aşağıdaki problemi çöz. Kısa işlem adımlarını yaz, en son satıra yalnızca 'Cevap: <sayı>' yaz; sayıda birim ya da binlik ayracı olmasın.\n\n" + soru)


_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.FloorDiv: op.floordiv, ast.Mod: op.mod,
        ast.USub: op.neg, ast.UAdd: op.pos}


def safe_eval(expr):
    """Value and the list of number literals of a pure arithmetic expression; raises on anything else."""
    nums = []

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            nums.append(n.value); return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("not arithmetic")
    if len(expr) > 200:
        raise ValueError("too long")
    return ev(ast.parse(expr.replace("×", "*").replace("÷", "/").replace(",", "."), mode="eval").body), nums


def text_numbers(t):
    out = set()
    for m in re.findall(r"\d[\d.]*(?:,\d+)?", t):
        m = m.rstrip(".")
        for cand in {m.replace(".", "").replace(",", "."), m.replace(",", ".")}:  # 1.250 as 1250 and as 1.25
            try:
                out.add(round(float(cand), 6))
            except ValueError:
                pass
    return out


def close(a, b):
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def parse_gen(raw):
    m = re.search(r"\{.*\}", raw, flags=re.S)
    d = json.loads(m.group(0) if m else raw)
    if not (isinstance(d.get("soru"), str) and isinstance(d.get("cozum"), list) and isinstance(d.get("ifade"), str)):
        raise ValueError("shape")
    return d


def check_gen(d, min_steps=2):
    """None when the row passes the code checks, else the reason."""
    soru = d["soru"].strip()
    if not (60 <= len(soru) <= 900) or "?" not in soru:
        return "soru_form"
    # "*" between numbers in a step is a multiplication sign (row() writes it as "×"); elsewhere it is markup
    if re.search(r"[#`|]|\\\(|\$", soru + " ".join(map(str, d["cozum"]))) or "*" in soru or "**" in " ".join(map(str, d["cozum"])):
        return "markup"
    if not (min_steps <= len(d["cozum"]) <= 7) or any(not isinstance(x, str) or len(x) > 220 for x in d["cozum"]):
        return "cozum_form"
    try:
        val, nums = safe_eval(d["ifade"]); ans = float(d["cevap"])
    except Exception:
        return "ifade_parse"
    if not close(val, ans):
        return "ifade_ne_cevap"
    have = text_numbers(soru)
    # a percentage in the problem may appear in the expression as a factor: %15 as 0.15, 1.15 or 0.85
    have = have | {round(f(x), 6) for x in have if 0 < x <= 100 for f in (lambda v: v / 100, lambda v: 1 + v / 100, lambda v: 1 - v / 100)}
    if any(round(float(n), 6) not in have and n not in CONST_OK for n in nums):
        return "number_not_in_soru"
    if abs(ans) > 1e9 or round(ans, 2) != round(ans, 6) or ans < 0:
        return "answer_form"
    return None


def parse_answer(text):
    m = re.findall(r"Cevap:\s*\**\s*(-?[\d.,]*\d)", text)
    if not m:
        return None
    s = m[-1]
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def fmt_num(x):
    return str(int(round(x))) if close(x, round(x)) else (f"{x:.2f}".rstrip("0").rstrip(".")).replace(".", ",")


_FILLER = re.compile(r"^\s*[\d.,]+\s*=\s*[\d.,]+|[*×/]\s*1\s*=")


def clean_steps(steps):
    """Multiplication written as "×"; steps that compute nothing ("9 = 9 km", "21000 / 1 = 21000") dropped when two or more remain."""
    out = [re.sub(r"\s*\*\s*", " × ", x.strip()) for x in steps]
    real = [x for x in out if not _FILLER.search(x)]
    return real if len(real) >= 2 else out


def row(s, d):
    ans = float(d["cevap"])
    return {"id": s["id"], "soru": d["soru"].strip(), "cozum": clean_steps(d["cozum"]), "cevap": fmt_num(ans), "cevap_value": ans,
            "ifade": d["ifade"], "spec": {k: s[k] for k in ("skill", "context", "steps", "grade", "answer_kind", "twist")}}
