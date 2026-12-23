"""Turkish adaptation of two MIT maths train sets (orca-math-word-problems-200k and GSM8K train), same row shape and
checks as maths_spec. Every source row is checked against the GSM8K test split
(13-gram and near-duplicate, English), every Turkish output against the Turkish GSM8K test split (13-gram), and the
sets are named on the model card. Module interface used by gen_run: VERSION, SHARD, prepare, n_shards, spec,
GEN_SYS, gen_prompt, SCHEMA, parse_gen, check, solve_prompt, parse_answer, close, row."""
import json, os, re
import maths_spec as M0

VERSION = "maths_adapt_v1"
SHARD = 1000
GEN_SYS = M0.GEN_SYS
parse_gen, solve_prompt, parse_answer, close = M0.parse_gen, M0.solve_prompt, M0.parse_answer, M0.close
# one-step source problems exist: with a two-step minimum the constrained decoder padded whitespace to the token limit
SCHEMA = json.loads(json.dumps(M0.SCHEMA)); SCHEMA["properties"]["cozum"]["minItems"] = 1
ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_FILE, TR_FILE, PREP_FILE = f"{ROOT}/adapt_src.jsonl", f"{ROOT}/adapt_tr_test_grams.json", f"{ROOT}/adapt_prep.json"
_SRC, _TR = None, None


def words(t):
    return re.findall(r"[0-9a-zçğıöşüâîû]+", t.replace("I", "ı").replace("İ", "i").lower())


def grams(t, n=13):
    w = words(t)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def shingles(t, n=5):
    w = ["0" if x[0].isdigit() else x for x in words(t)]  # numbers masked: the same problem with other numbers is a near-duplicate
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def prepare(log=print):
    """Download the sources, drop every source row that overlaps the GSM8K test split, write the work list."""
    if os.path.exists(SRC_FILE) and os.path.exists(TR_FILE):
        return
    import pandas as pd
    from huggingface_hub import hf_hub_download
    get = lambda repo, f: hf_hub_download(repo, f, repo_type="dataset")
    test = pd.read_parquet(get("openai/gsm8k", "main/test-00000-of-00001.parquet"))
    train = pd.read_parquet(get("openai/gsm8k", "main/train-00000-of-00001.parquet"))
    orca = pd.read_parquet(get("microsoft/orca-math-word-problems-200k", "data/train-00000-of-00001.parquet"))
    tr = [json.loads(l) for l in open(get("malhajar/gsm8k-tr", "main/test-1318.jsonl"), encoding="utf-8")]
    tg, inv, tsh = set(), {}, []
    for j, q in enumerate(test["question"]):
        tg |= grams(q); s = shingles(q); tsh.append(s)
        for x in s:
            inv.setdefault(x, []).append(j)
    drop = {"gram13": 0, "near_dup": 0, "exact": 0}; seen = set(); rows = []

    def take(src, q, a, gold):
        key = " ".join(words(q))
        if key in seen:
            drop["exact"] += 1; return
        seen.add(key)
        if grams(q) & tg:
            drop["gram13"] += 1; return
        s = shingles(q); hits = {}
        for x in s:
            for j in inv.get(x, ()):
                hits[j] = hits.get(j, 0) + 1
        if s and any(c / len(s | tsh[j]) >= 0.5 for j, c in hits.items()):
            drop["near_dup"] += 1; return
        rows.append({"src": src, "q": q.strip(), "a": a.strip()[:1500], "gold": gold})
    for q, a in zip(train["question"], train["answer"]):
        m = re.search(r"####\s*(-?[\d,.]+)", a)
        take("gsm8k_train", q, a, float(m.group(1).replace(",", "")) if m else None)
    n_gsm = len(rows)
    for q, a in zip(orca["question"], orca["answer"]):
        take("orca_math", q, a, None)
    trg = set()
    for r in tr:
        trg |= grams(r.get("question") or r.get("soru") or "")
    json.dump(sorted(trg), open(TR_FILE, "w"), ensure_ascii=False)
    with open(SRC_FILE + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(SRC_FILE + ".tmp", SRC_FILE)
    info = {"version": VERSION, "gsm8k_train_in": int(len(train)), "orca_in": int(len(orca)), "kept_gsm8k_train": n_gsm, "kept_orca": len(rows) - n_gsm,
            "dropped": drop, "test_en_questions": int(len(test)), "test_tr_questions": len(tr), "test_tr_grams": len(trg)}
    json.dump(info, open(PREP_FILE, "w")); log("adapt prepare", json.dumps(info))


def _src():
    global _SRC, _TR
    if _SRC is None:
        _SRC = [json.loads(l) for l in open(SRC_FILE, encoding="utf-8")]
        _TR = set(json.load(open(TR_FILE, encoding="utf-8")))
    return _SRC


def n_shards():
    return (len(_src()) + SHARD - 1) // SHARD


def spec(k, i):
    src = _src(); idx = k * SHARD + i
    if idx >= len(src):
        return None
    return {"id": f"{VERSION}-{idx:06d}", "index": idx, **src[idx]}


def gen_prompt(s):
    return ("Aşağıdaki İngilizce matematik problemini Türkçe bir sözel probleme uyarla.\n"
            "Kurallar:\n- Sayıları, işlemleri ve sorulan şeyi aynen koru; yalnızca dili ve ortamı uyarla.\n"
            "- Kişi adlarını Türk adlarıyla değiştir. Dolar ve sent yerine lira ve kuruş, mil yerine kilometre, pound yerine kilogram gibi "
            "Türkiye'de kullanılan birimleri yaz, ama sayıları değiştirme.\n- Doğal Türkçe yaz; kelime kelime çeviri yapma.\n"
            "- Problemdeki bütün sayıları rakamla yaz. Problem tek bir sayısal cevabı olan tek bir soru sorsun.\n"
            "- Metinde ondalık sayıları Türkçedeki gibi virgülle yaz (1,5 lira); binlik ayracı kullanma.\n"
            "- 'cozum' alanına her adım için tek kısa satır yaz; her satırda yapılan işlem ve sonucu görünsün (örnek: '12 × 35 = 420 lira').\n"
            "- 'ifade' alanına cevabı veren tek bir aritmetik ifade yaz: yalnızca problemde geçen sayılar, + - * / ve parantez.\n"
            "- 'cevap' alanına yalnızca sayıyı yaz.\n"
            "- Problem tek bir sayısal cevaba indirgenemiyorsa 'soru' alanına yalnızca UYGUN DEĞİL yaz.\n\n"
            f"İngilizce problem:\n{s['q']}\n\nKaynak çözüm (yalnızca doğruluğu denetlemek için, çevirme):\n{s['a']}\n\n"
            "Yalnızca şu anahtarları olan bir JSON nesnesi döndür: soru, cozum, ifade, cevap.")


def check(s, d):
    if "UYGUN DEĞİL" in d.get("soru", ""):
        return "not_suitable"
    why = M0.check_gen(d, min_steps=1)
    if why:
        return why
    if s["gold"] is not None and not close(float(d["cevap"]), s["gold"]):
        return "gold_mismatch"
    if re.search(r"\b(dolar|sent|mil|pound|inç|galon|fit)\b", d["soru"].lower()):
        return "unit_left"
    if grams(d["soru"]) & _TR:
        return "decontam_tr"
    return None


def row(s, d):
    ans = float(d["cevap"])
    return {"id": s["id"], "soru": d["soru"].strip(), "cozum": M0.clean_steps(d["cozum"]), "cevap": M0.fmt_num(ans), "cevap_value": ans,
            "ifade": d["ifade"], "source": s["src"], "source_index": s["index"]}
