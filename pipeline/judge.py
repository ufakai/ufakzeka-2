"""Judge for DPO round 1, Turkish chat and spoken naturalness only, on a CPU server (standard library only).

    python3 judge.py IN.jsonl.gz OUT.jsonl
    python3 judge.py --selftest

The judge model (another family than the student and than the data generators), its endpoint and the key file path
are read from a config file outside the repo (--config, default judge.json:
{"url", "model", "key_file", "extra"}); nothing here names them. Every item is ranked twice, in a seeded random
order of its replies and in the reverse of that order; `clear` is true when both orders put the same reply first
and the same reply last. Rows are appended to OUT as they finish, so a rerun skips finished items. The run stops
before the spend (as returned by the API) passes --budget cost units."""
import argparse, gzip, hashlib, json, os, random, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

INSTR = {
    "chat": ("Aşağıda bir Türkçe sohbet ve asistanın son mesaja verebileceği {n} farklı cevap var. Cevapları en iyiden en "
             "kötüye sırala. Ölçütler: Türkçenin doğallığı ve akıcılığı (çeviri kokmayan, ekleri doğru, günlük dile uygun), "
             "soruya gerçekten yardımcı olması ve doğruluğu, uydurma ayrıntı olmaması, gereksiz uzatma ya da dolgu "
             "olmaması, kullanıcıya hitabın tutarlı olması. Uzun olması tek başına artı değildir."),
    "spoken": ("Aşağıda sesli bir asistanla yapılan bir konuşma ve asistanın son mesaja verebileceği {n} farklı cevap var. "
               "Cevaplar yüksek sesle okunacak. Cevapları en iyiden en kötüye sırala. Ölçütler: konuşma diline uygun, "
               "doğal ve sıcak Türkçe, kısa ve net olması, soruya doğru ve yardımcı bir cevap vermesi, uydurma bilgi "
               "olmaması. Uzun olması tek başına artı değildir."),
}
TAIL = ("\n\nYalnızca şu biçimde bir JSON nesnesi yaz, başka hiçbir şey yazma: "
        "{{\"siralama\": [{labels}]}} (en iyi cevabın harfi ilk, en kötüsününki son).")
LOCK = threading.Lock()


def rd(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                yield json.loads(ln)


def build_prompt(item, order):
    labels = "ABCDEFGH"[:len(order)]
    parts = [INSTR[item["category"]].format(n=len(order)), "\n\n=== KONUŞMA ===\n", item["conversation"], "\n\n=== CEVAPLAR ==="]
    for lab, i in zip(labels, order):
        parts.append(f"\n\n--- Cevap {lab} ---\n{item['candidates'][i]['text']}")
    parts.append(TAIL.format(labels=", ".join(f'"{x}"' for x in labels)))
    return "".join(parts), labels


def parse_ranking(text, labels):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        r = json.loads(m.group(0)).get("siralama")
    except (ValueError, AttributeError):
        return None
    if not isinstance(r, list) or sorted(r) != sorted(labels):
        return None
    return r


def call(cfg, key, prompt):
    body = {"model": cfg["model"], "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 200, **cfg.get("extra", {})}
    req = urllib.request.Request(cfg["url"], json.dumps(body).encode(), {"Content-Type": "application/json",
                                                                       "Authorization": f"Bearer {key}"})
    for i in range(6):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=180))
            txt = r["choices"][0]["message"].get("content") or ""
            cost = float((r.get("usage") or {}).get("cost") or 0.0)
            return txt, cost
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(min(60, 4 * (i + 1)))
    raise RuntimeError(f"judge call failed: {type(last).__name__}")


def judge_item(cfg, key, item):
    idx = list(range(len(item["candidates"])))
    rng = random.Random(int(hashlib.sha256(("judge|" + item["id"]).encode()).hexdigest()[:8], 16))
    rng.shuffle(idx)
    res, cost = [], 0.0
    for order in (idx, list(reversed(idx))):
        prompt, labels = build_prompt(item, order)
        txt, c = call(cfg, key, prompt)
        cost += c
        rk = parse_ranking(txt, labels)
        res.append([item["candidates"][order[labels.index(x)]]["k"] for x in rk] if rk else None)
    ok = all(res)
    clear = bool(ok and res[0][0] == res[1][0] and res[0][-1] == res[1][-1] and res[0][0] != res[0][-1])
    return {"id": item["id"], "category": item["category"], "rankings": res, "clear": clear,
            "best": res[0][0] if clear else None, "worst": res[0][-1] if clear else None, "cost": round(cost, 6)}


def main(a):
    cfg = json.load(open(a.config))
    key = open(os.path.expanduser(cfg["key_file"])).read().strip()
    done, spent = set(), 0.0
    if os.path.exists(a.out):
        for r in rd(a.out):
            done.add(r["id"]); spent += r.get("cost", 0.0)
    items = [x for x in rd(a.inp) if x["id"] not in done]
    print(f"items {len(items)} to judge, {len(done)} done, spent so far {spent:.3f}", flush=True)
    state = {"spent": spent, "n": 0, "stop": False}
    fo = open(a.out, "a", encoding="utf-8")

    def one(item):
        if state["stop"]:
            return
        try:
            r = judge_item(cfg, key, item)
        except Exception as e:  # noqa: BLE001
            print("item failed", item["id"], str(e)[:120], flush=True)
            return
        with LOCK:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n"); fo.flush()
            state["spent"] += r["cost"]; state["n"] += 1
            if state["n"] % 200 == 0:
                print(f"judged {state['n']} spent {state['spent']:.3f}", flush=True)
            if state["spent"] >= a.budget:
                state["stop"] = True
                print(f"BUDGET STOP at {state['spent']:.3f}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, items))
    fo.close()
    print(f"JUDGE DONE judged {state['n']} spent {state['spent']:.3f}", flush=True)


def selftest():
    item = {"id": "x", "category": "chat", "conversation": "[KULLANICI]\nmerhaba",
            "candidates": [{"k": 0, "text": "a"}, {"k": 2, "text": "b"}, {"k": 3, "text": "c"}]}
    p, labels = build_prompt(item, [2, 0, 1])
    assert "Cevap A ---\nc" in p and labels == "ABC"
    assert parse_ranking('Tamam {"siralama": ["B", "A", "C"]}', "ABC") == ["B", "A", "C"]
    assert parse_ranking('{"siralama": ["B", "A"]}', "ABC") is None
    print("judge selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--config", default="judge.json")
    ap.add_argument("--budget", type=float, default=18.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main(a)
