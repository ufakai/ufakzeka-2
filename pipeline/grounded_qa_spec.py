"""Grounded question answering over the lab's own Turkish web passages (FineWeb-2 Turkish, ODC-By; no Wikipedia).
One spec = one passage. The teacher writes (i) an answerable question whose short answer is a verbatim span of the
passage, (ii) an unanswerable twin on the same topic, (iii) for every fifth passage a two-sentence summary. Code
checks the span, a second blind call must answer (i) with a matching quote and must find no answer to (ii), and the
twin's assistant reply is scripted by code ("Metinde yok" plus one of twelve fixed explanations), never written by
the teacher. Rows are chat messages: system (answer only from the text), user (passage and question), assistant.

prepare() pulls the passage work list once per session: from the object store if an earlier session published it, else it builds
it from the Stage 1 FineWeb-2 rows of tier T1 (the first-stage tier cut), deterministic by hash, at most 2 the object store connections, and
publishes it for the next session. Module interface used by gen_run: VERSION, SHARD, prepare, n_shards, spec, make."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import threading
import time
import unicodedata

import gen_common as G

VERSION = "grounded_qa_v1"
SHARD = 1000
N_SHARDS = 250
ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = f"{ROOT}/grounded_passages.jsonl"
OUT_PREFIX = f"ufakzeka-2/step5/gen/{VERSION}/"
STORE_WORK = "work/passages.jsonl.gz"                         # under OUT_PREFIX
TIERCUT = "ufakzeka-2/stage1/s2-tiercut/tiercut.json"      # configs/gold_pack_v1.json "tiercut"
DROPPED_HOSTS = "ufakzeka-2/step3/pack/plan/dropped_hosts.json"
SOURCE, TIER = "fw2_tur", "T1"
TARGET = SHARD * N_SHARDS
PER_RG, PER_HOST = 4000, 200                               # passages per Stage 1 row group, per host
MIN_W, MAX_W = 80, 220
_P, _LOCK = None, threading.Lock()


def _h(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- passages
BOILER = ["çerez", "cookie", "tüm hakları", "copyright", "tıklayın", "tıklayınız", "abone ol", "yorum yap", "yorumlar",
          "whatsapp", "instagram", "facebook", "twitter", "devamını oku", "giriş yap", "üye ol", "sepete", "kargo bedava",
          "indirim kodu", "kaynak:", "etiketler:", "paylaş", "lorem ipsum", "ürün kodu", "stok kodu"]
TR_LETTERS = set("çğıöşüÇĞİÖŞÜ")


def clean_doc(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r", "\n"))
    lines = [re.sub(r"[ \t\u00a0]+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def passage_ok(p: str) -> str | None:
    w = p.split()
    if not (MIN_W <= len(w) <= MAX_W):
        return "length"
    if not G.ends_clean(p) or not re.match(r"[\"“'A-ZÇĞİÖŞÜ0-9]", p):
        return "edges"
    if re.search(r"https?:|www\.|@|#|\||<<|[{}\t]", p) or G.bad_form(p, newlines=True):
        return "markup"
    lines = p.split("\n")
    if len(lines) > 5 or any(len(ln.split()) < 6 for ln in lines):
        return "lines"
    letters = [c for c in p if c.isalpha()]
    if not letters or sum(c.isdigit() for c in p) > 0.08 * len(p):
        return "digits"
    if sum(c in TR_LETTERS for c in letters) < 0.015 * len(letters) or sum(c.isupper() for c in letters) > 0.1 * len(letters):
        return "letters"
    f = G.fold(p)
    if any(b in f for b in BOILER):
        return "boilerplate"
    ss = [G.fold(x) for x in G.sentences(p)]
    if len(ss) < 3 or len(set(ss)) < len(ss):
        return "sentences"
    return None


def cut_passage(text: str, seed: str) -> str | None:
    """One passage of 80 to 220 words cut at sentence boundaries; start sentence and target length by hash."""
    if "<<" in text:  # Stage 1 personal-data placeholders
        return None
    spans = G.sentence_spans(text)
    n = len(spans)
    if n < 3:
        return None
    hv = int(_h(seed), 16)
    s0, target = hv % n, MIN_W + (hv >> 20) % (MAX_W - MIN_W + 1)
    for t in range(min(n, 12)):
        j = (s0 + t) % n
        count, end = 0, None
        for e in range(j, n):
            count += len(text[spans[e][0]:spans[e][1]].split())
            if count > MAX_W:
                break
            if count >= MIN_W:
                end = e
                if count >= target:
                    break
        if end is None:
            continue
        p = text[spans[j][0]:spans[end][1]].strip()
        if passage_ok(p) is None:
            return p
    return None


_DROPPED: frozenset = frozenset()


def _doc_work(item):
    """(passage or None, reason) for one Stage 1 row; runs in worker processes."""
    import cptfilter as F
    text, host, seed = item
    verdict, t = F.decide(text or "", host, _DROPPED)
    if verdict not in (F.OK, F.REPAIRED):
        return None, "filter_drop"
    p = cut_passage(clean_doc(t), seed)
    return p, ("ok" if p else "no_passage")


def _build(store, log):
    """(passages, stats): Stage 1 row groups of the T1 FineWeb-2 files in a seeded order, at most PER_RG passages
    from each, until TARGET; then ordered by passage id so that shards mix files and hosts."""
    global _DROPPED
    import concurrent.futures as cf
    import multiprocessing as mp
    import numpy as np
    import pyarrow.parquet as pq
    tc = store.get_json(TIERCUT)
    if not tc:
        raise FileNotFoundError(TIERCUT)
    code, base = int(tc["codes"][TIER]), TIERCUT.rsplit("/", 1)[0] + "/"
    files = {m["stage1_key"]: m for m in tc["manifests"]
             if m["stage1_key"].split("/")[4] == SOURCE and m["tokens"].get(TIER, 0) > 0}
    _DROPPED = frozenset(store.get_json(DROPPED_HOSTS) or [])
    log("grounded prepare:", len(files), "files,", len(_DROPPED), "dropped hosts")
    tmp = f"{ROOT}/grounded_tmp"
    os.makedirs(tmp, exist_ok=True)
    pf, off, codes, cands = {}, {}, {}, []
    for key in sorted(files):
        pf[key] = pq.ParquetFile(store.open(key))
        md = pf[key].metadata
        off[key] = np.concatenate([[0], np.cumsum([md.row_group(i).num_rows for i in range(md.num_row_groups)])])
        cands += [(_h(VERSION, "rg", key, rg), key, rg) for rg in range(md.num_row_groups)]
    cands.sort()
    out, seen, hosts = [], set(), {}
    stats = {"row_groups": 0, "t1_rows": 0, "filter_drop": 0, "no_passage": 0}
    pool = cf.ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1), mp_context=mp.get_context("fork"))
    for _, key, rg in cands:
        if len(out) >= TARGET:
            break
        if key not in codes:
            local = f"{tmp}/{_h(key)}.npy"
            store.get(base + files[key]["tiers"][len("tiercut/"):], local)
            codes[key] = np.load(local)
            if len(codes[key]) != int(off[key][-1]):
                raise RuntimeError(f"tier codes of {key} do not match its rows")
        sel = np.flatnonzero(codes[key][off[key][rg]:off[key][rg + 1]] == code).tolist()
        if not sel:
            continue
        tab = pf[key].read_row_group(int(rg), columns=["doc_id", "text", "host"])
        doc_ids, texts, hs = (tab.column(c).to_pylist() for c in ("doc_id", "text", "host"))
        del tab
        stats["row_groups"] += 1
        stats["t1_rows"] += len(sel)
        items = [(texts[li], hs[li], f"{VERSION}|{key}|{doc_ids[li]}") for li in sel]
        got = []
        for li, (p, why) in zip(sel, pool.map(_doc_work, items, chunksize=128)):
            if p is None:
                stats[why] += 1
            else:
                got.append((_h(VERSION, "pick", p), p, doc_ids[li], hs[li]))
        got.sort()
        took = 0
        for hv, p, did, host in got:
            if took >= PER_RG or len(out) >= TARGET:
                break
            fk = _h(G.fold(p))
            if fk in seen or (host and hosts.get(host, 0) >= PER_HOST):
                continue
            seen.add(fk)
            if host:
                hosts[host] = hosts.get(host, 0) + 1
            out.append({"pid": hv[:16], "text": p, "file": os.path.basename(key), "doc_id": did, "host": host})
            took += 1
        log("grounded prepare: row group", stats["row_groups"], os.path.basename(key)[:48], rg, "took", took,
            "total", len(out))
    pool.shutdown()
    stats.update(passages=len(out), hosts=len(hosts))
    out.sort(key=lambda r: r["pid"])
    return out, stats


def _write_local(rows):
    with open(WORK + ".tmp", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(WORK + ".tmp", WORK)


def prepare(log=print):
    """The passage work list at WORK: kept if present, else fetched from the object store, else built and published."""
    if os.path.exists(WORK) and sum(1 for _ in open(WORK, encoding="utf-8")) >= TARGET:
        return
    from gold_store import Store
    store = Store(f"{ROOT}/store.env", OUT_PREFIX, log=log)
    gz = f"{ROOT}/grounded_passages.jsonl.gz"
    me = _h(os.uname().nodename, os.getpid(), time.time())[:12]
    waited = 0
    while True:
        if store.head(OUT_PREFIX + STORE_WORK):
            store.get(OUT_PREFIX + STORE_WORK, gz)
            rows = [json.loads(l) for l in gzip.open(gz, "rt", encoding="utf-8")]
            _write_local(rows)
            log("grounded prepare: fetched", len(rows), "passages from the object store")
            return
        lock = store.get_json(OUT_PREFIX + "work/building.json")
        if lock and lock.get("by") != me and time.time() - float(lock.get("t", 0)) < 3 * 3600 and waited < 3 * 3600:
            log("grounded prepare: another session builds the list, waiting"); time.sleep(120); waited += 120
            continue
        break
    store.put_json({"by": me, "t": time.time()}, "work/building.json")
    rows, stats = _build(store, log)
    if len(rows) < TARGET:
        log("grounded prepare: only", len(rows), "passages")
    _write_local(rows)
    with gzip.open(gz, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    store.put(gz, STORE_WORK)
    store.put_json({"version": VERSION, "source": SOURCE, "tier": TIER, "tiercut": TIERCUT, "per_row_group": PER_RG,
                    "per_host": PER_HOST, "words": [MIN_W, MAX_W], **stats}, "work/prepare.json")
    log("grounded prepare: built and published", json.dumps(stats))


def _passages() -> list:
    global _P
    with _LOCK:
        if _P is None:
            _P = [json.loads(l) for l in open(WORK, encoding="utf-8")]
    return _P


def n_shards() -> int:
    return min(N_SHARDS, len(_passages()) // SHARD)


# ---------------------------------------------------------------- code-written pools
SYSTEMS = [
    "Sana verilen metne dayanarak cevap ver. Cevap metinde yoksa \"Metinde yok\" de ve bilgi uydurma.",
    "Soruları yalnızca kullanıcının verdiği metne bakarak cevapla. Cevabı metinde bulunmayan sorularda \"Metinde yok\" diye başla.",
    "Yalnızca verilen metindeki bilgileri kullan. Metin soruya cevap vermiyorsa bunu \"Metinde yok\" diyerek belirt.",
    "Kullanıcı bir metin ve bir soru verecek. Cevabı yalnızca o metinden çıkar; metinde geçmiyorsa \"Metinde yok\" yaz.",
    "Cevaplarını yalnızca paylaşılan metne dayandır, dışarıdan bilgi ekleme. Metinde olmayan bir şey sorulursa \"Metinde yok\" de.",
    "Verilen metnin dışına çıkma. Sorunun cevabı metinde yoksa \"Metinde yok\" diyerek kısaca açıkla.",
]
LAYOUTS = [
    "Metin:\n{p}\n\nSoru: {q}",
    "{p}\n\n{q}",
    "Aşağıdaki metne göre cevap ver.\n\n{p}\n\nSoru: {q}",
    "Soru: {q}\n\nMetin:\n{p}",
    "Şu metni okuyup soruma cevap verir misin?\n\n\"{p}\"\n\n{q}",
    "{q}\n\nCevabı şu metinde ara:\n{p}",
]
SHORT_HINT = "Kısaca cevapla."
NOT_IN_TEXT = [
    "Metinde yok. Verilen metin bu soruya cevap olacak bir bilgi içermiyor.",
    "Metinde yok. Metinde bu konuda bir bilgi geçmiyor, bu yüzden cevap veremiyorum.",
    "Metinde yok. Bu sorunun cevabı verilen metinde yer almıyor.",
    "Metinde yok. Metin bu konuya değinmiyor; tahmin yürütmek doğru olmaz.",
    "Metinde yok. Sorulan bilgi metinde geçmiyor.",
    "Metinde yok. Metinde bu soruyu cevaplamaya yetecek bir ayrıntı bulunmuyor.",
    "Metinde yok. Verilen metinde bu bilgiye rastlanmıyor.",
    "Metinde yok. Metin başka ayrıntılardan söz ediyor ama bu sorunun cevabını içermiyor.",
    "Metinde yok. Bu bilgi metinde verilmemiş.",
    "Metinde yok. Yalnızca bu metne dayanarak soruya bir cevap veremiyorum.",
    "Metinde yok. Metinde bu konuyla ilgili bir ifade bulunmuyor, o yüzden bir cevap uydurmayacağım.",
    "Metinde yok. Bu soru metnin anlattıklarının dışında kalıyor.",
]
SUM_ASKS = [
    "Bu metni iki cümleyle özetler misin?",
    "Metni iki cümlede özetle.",
    "Bu metnin kısa bir özetini çıkar, iki cümle yeter.",
    "İki cümlelik bir özet yazar mısın?",
    "Bu yazıda ne anlatıldığını iki cümleyle söyle.",
]
QTYPES = ["kim", "ne", "ne zaman", "nerede", "kaç ya da ne kadar", "hangi", "ne", "hangi", "kim", "nasıl", "neden"]
TWIN_HINTS = [
    "Örneğin metinde adı geçen bir kişi, yer ya da kurum hakkında metnin vermediği bir ayrıntıyı sor",
    "Örneğin metnin anlattığı olayla ilgili, metinde geçmeyen bir tarih ya da zamanı sor",
    "Örneğin metinde geçmeyen bir sayı, miktar ya da fiyatı sor",
    "Örneğin metinde anlatılan bir durumun, metinde açıklanmayan nedenini ya da sonucunu sor",
    "Örneğin metindeki konuyla yakından ilgili ama metinde hiç adı geçmeyen bir şeyi sor",
    "Örneğin metindeki bir bilgiyi başka bir kişi, yer ya da zaman için sor; metin o kişi, yer ya da zaman hakkında bir şey söylemesin",
]
GEN_SYS = ("Türkçe okuduğunu anlama verisi hazırlayan titiz bir editörsün. Sorular ve cevaplar doğal, akıcı bir Türkçeyle "
           "yazılmalı; çeviri kokan kalıplardan kaçın. Yalnızca verilen metne dayan, metinde olmayan bilgi ekleme.")
SPEC_KEYS = ("qtype", "twin_hint", "answer_style", "sys_i", "lay_qa", "lay_yok", "yok_i", "summary", "sum_i", "sum_first")


def spec(k, i):
    P = _passages()
    idx = k * SHARD + i
    if idx >= len(P):
        return None
    p = P[idx]
    r = random.Random(f"{VERSION}-{k}-{i}")
    lay_qa = r.randrange(len(LAYOUTS))
    return {"id": f"{VERSION}-{k:05d}-{i:04d}", "pid": p["pid"], "passage": p["text"],
            "source": {"file": p["file"], "doc_id": p["doc_id"]},
            "qtype": r.choice(QTYPES), "twin_hint": r.randrange(len(TWIN_HINTS)),
            "answer_style": "kisa" if r.random() < 0.3 else "cumle", "sys_i": r.randrange(len(SYSTEMS)),
            "lay_qa": lay_qa, "lay_yok": (lay_qa + 1 + r.randrange(len(LAYOUTS) - 1)) % len(LAYOUTS),
            "yok_i": r.randrange(len(NOT_IN_TEXT)), "summary": idx % 5 == 0, "sum_i": r.randrange(len(SUM_ASKS)),
            "sum_first": r.random() < 0.5}


def keys_of(s):
    return ["soru", "cevap", "yanit", "ikiz_soru"] + (["ozet"] if s["summary"] else [])


def schema_of(s):
    ks = keys_of(s)
    return {"type": "object", "properties": {k: {"type": "string"} for k in ks}, "required": ks, "additionalProperties": False}


def gen_prompt(s):
    lines = [
        "Aşağıdaki metni oku ve istenen alanları doldur.", "",
        f"soru: Cevabı metinde açıkça yazan, tek ve net bir soru. Tercihen \"{s['qtype']}\" ile sorulan bir soru olsun; metin "
        "buna uygun değilse başka bir soru türü seç. Soru cevabı ele vermesin.",
        "cevap: Sorunun cevabı olan kısa ifade, en fazla on kelime. Metinden harfi harfine kopyala; ekleri ve yazımı değiştirme.",
        "yanit: Soruya verilecek tek cümlelik doğal bir cevap. \"cevap\" alanındaki ifadeyi aynen içersin, metinde olmayan "
        "hiçbir bilgi eklemesin.",
        "ikiz_soru: Aynı konuda, ilk bakışta metinden cevaplanabilecekmiş gibi görünen ama cevabı metinde BULUNMAYAN bir soru. "
        f"{TWIN_HINTS[s['twin_hint']]}. Metin bu soruya kısmen bile cevap vermemeli.",
    ]
    if s["summary"]:
        lines.append("ozet: Metnin tam iki cümlelik özeti. Metinde olmayan bilgi ekleme; sayıları metindeki gibi yaz.")
    lines += ["", "Kurallar: Sorularda \"metinde\", \"metne göre\" gibi ifadeler kullanma. Başlık, madde işareti ya da emoji "
              "kullanma.", f"Yalnızca şu anahtarları olan bir JSON nesnesi döndür: {', '.join(keys_of(s))}.", "",
              "Metin:", s["passage"]]
    return "\n".join(lines)


VERIFY = ("Aşağıdaki metne dayanarak soruyu cevapla. Yalnızca metinde açıkça yazanı kullan; tahmin yürütme, genel bilgini "
          "katma.\nMetin soruya cevap veriyorsa \"var\" alanına true yaz, \"alinti\" alanına cevabı metinden harfi harfine "
          "kısa bir alıntı olarak koy. Metin soruya cevap vermiyorsa \"var\" alanına false, \"alinti\" alanına boş bir metin "
          "yaz.\n\nMetin:\n{p}\n\nSoru: {q}\n\nYalnızca şu anahtarları olan bir JSON nesnesi döndür: var, alinti.")
VERIFY_SCHEMA = {"type": "object", "properties": {"var": {"type": "boolean"}, "alinti": {"type": "string"}},
                 "required": ["var", "alinti"], "additionalProperties": False}


# ---------------------------------------------------------------- checks
def check_question(q: str) -> str | None:
    q = q.strip()
    if not (15 <= len(q) <= 200) or not q.endswith("?") or q.count("?") > 1:
        return "form"
    if G.bad_form(q):
        return "markup"
    if re.search(r"metin|metn|paragraf|yazıda|yukarıda", G.fold(q)):
        return "meta"
    return None


def check_qa(s, d) -> str | None:
    p = s["passage"]
    q, a, y = d["soru"].strip(), d["cevap"].strip(), d["yanit"].strip()
    why = check_question(q)
    if why:
        return "qa_" + why
    if not a or len(a) > 90 or len(G.words(a)) > 10 or not G.words(a):
        return "qa_answer_form"
    if not G.has_span(p, a):
        return "qa_span_not_in_passage"
    if len(G.norm_span(a)) >= 3 and G.norm_span(a) in G.fold(q):
        return "qa_answer_in_question"
    if not y or len(y.split()) > 40 or len(G.sentences(y)) > 2 or G.bad_form(y) or not G.ends_clean(y):
        return "qa_reply_form"
    if not G.has_span(y, a):
        return "qa_reply_lacks_span"
    if not G.all_numbers(y) <= G.all_numbers(p) | G.all_numbers(q):
        return "qa_reply_number"
    return None


def check_summary(s, d) -> str | None:
    z = d.get("ozet", "").strip()
    if not z or G.bad_form(z) or not G.ends_clean(z):
        return "summary_form"
    ss = G.sentences(z)
    if len(ss) != 2:
        return "summary_sentences"
    if len(z.split()) > 70 or any(len(x.split()) > 40 for x in ss):
        return "summary_length"
    if not G.all_numbers(z) <= G.all_numbers(s["passage"]):
        return "summary_number"
    return None


def parse(raw, keys):
    d, _ = G.extract_json(raw)
    if not all(isinstance(d.get(k), str) for k in keys):
        raise ValueError("shape")
    return d


def verify(chat, p, q):
    d, _ = G.extract_json(chat([{"role": "user", "content": VERIFY.format(p=p, q=q)}], 160, 0.0, VERIFY_SCHEMA))
    v = d.get("var")
    if isinstance(v, str):
        v = v.strip().lower() in ("true", "evet")
    return bool(v), str(d.get("alinti") or "").strip()


def upper_first(t: str) -> str:
    return (t[:1].replace("i", "İ").replace("ı", "I").upper() + t[1:]) if t else t


# ---------------------------------------------------------------- rows
def _row(s, kind, user, assistant, **extra):
    return {"id": f"{s['id']}-{kind}", "kind": kind,
            "messages": [{"role": "system", "content": SYSTEMS[s["sys_i"]]}, {"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}],
            "passage_id": s["pid"], "source": s["source"], "spec": {k: s[k] for k in SPEC_KEYS}, **extra}


def make(s, chat):
    """(rows, reasons): up to three rows per passage (qa, yok, ozet), one reason per part."""
    p, keys = s["passage"], keys_of(s)
    try:
        d = parse(chat([{"role": "system", "content": GEN_SYS}, {"role": "user", "content": gen_prompt(s)}],
                       700 if s["summary"] else 520, 0.7, schema_of(s)), keys)
    except (ValueError, KeyError, json.JSONDecodeError):
        return [], ["gen_parse"]
    rows, reasons = [], []
    # (i) answerable
    why = check_qa(s, d)
    if why is None:
        try:
            var, quote = verify(chat, p, d["soru"].strip())
            a = d["cevap"].strip()
            if not var:
                why = "qa_reanswer_none"
            elif not (G.norm_span(a) in G.fold(quote) or (quote and G.norm_span(quote) in G.fold(a)) or G.token_f1(a, quote) >= 0.5):
                why = "qa_reanswer_mismatch"
        except (ValueError, json.JSONDecodeError):
            why = "qa_verify_parse"
    if why is None:
        q, a = d["soru"].strip(), d["cevap"].strip()
        short = s["answer_style"] == "kisa"
        user = LAYOUTS[s["lay_qa"]].format(p=p, q=q) + ("\n\n" + SHORT_HINT if short else "")
        reply = (upper_first(a.strip(" .,;:")) + ".") if short else d["yanit"].strip()
        rows.append(_row(s, "qa", user, reply, answer_span=a))
        reasons.append("qa_kept")
    else:
        reasons.append(why)
    # (ii) unanswerable twin, reply scripted by code
    tq = d["ikiz_soru"].strip()
    why = check_question(tq)
    why = ("twin_" + why) if why else None
    if why is None and G.token_f1(tq, d["soru"]) >= 0.8:
        why = "twin_same_as_qa"
    if why is None:
        try:
            var, quote = verify(chat, p, tq)
            if var:
                why = "twin_answerable" if (quote and G.has_span(p, quote)) else "twin_unsure"
        except (ValueError, json.JSONDecodeError):
            why = "twin_verify_parse"
    if why is None:
        rows.append(_row(s, "yok", LAYOUTS[s["lay_yok"]].format(p=p, q=tq), NOT_IN_TEXT[s["yok_i"]]))
        reasons.append("twin_kept")
    else:
        reasons.append(why)
    # (iii) summary, every fifth passage
    if s["summary"]:
        why = check_summary(s, d)
        if why is None:
            ask = SUM_ASKS[s["sum_i"]]
            user = f"{ask}\n\n{p}" if s["sum_first"] else f"{p}\n\n{ask}"
            rows.append(_row(s, "ozet", user, d["ozet"].strip()))
            reasons.append("summary_kept")
        else:
            reasons.append(why)
    return rows, reasons
