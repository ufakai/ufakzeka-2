# Blind Turkish preference set for the DPO keep rule (the blind Turkish preference is above
# 50% with its interval). About 400 fresh Turkish prompts (chat 250, spoken 150) from the generated chat and spoken
# sets, none in the SFT v2 pack's train split, its val split, the DPO round 1 prompt pool or any evaluation set. Two
# models answer each prompt twice (greedy, and sampled at temperature 0.7, top-p 0.9); each pair of replies goes out
# under X / Y labels drawn per item, with the A / B key in a separate file. Runs in the chat_eval.py session folder.
#   cd /workspace/bench && nohup python pref.py gen --a "sft2_s4054=chat:<key>" --b "dpo1_s<step>=chat:<key>" > run_pref.log 2>&1 &
#   python pref.py score --verdicts FILE --pair A_vs_B [--put]      share for B with a Wilson interval, ties split
#   python pref.py score --verdicts FILE --key pref_key.json        the same from a local key file
#   python pref.py --selftest                                       pure checks
# gen writes to the object store ufakzeka-2/step6/eval_sft/pref/: replies/<model>.json (reused while the spec, prompt set and settings
# are unchanged) and <A>_vs_<B>/pref_items.jsonl (id, category, messages, X, Y) plus pref_key.json. Pairs of identical
# replies are left out of the items and count as ties. End marker of gen: PREF DONE. Verdict lines: {"id", "better":
# "X" | "Y" | "tie"}. --put stores pref_score.json beside the key, where chat_eval.py's summary reads it for the keep rule.
import os, sys, json, re, time, math, hashlib, argparse, gzip

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chat_eval as CE   # pure at import; its GPU part loads only through CE.gpu_imports()

PREF_DATA_KEY = CE.OUT + "data/pref_prompts_v1.json"
PREF_OUT = CE.OUT + "pref/"
PREF_N = {"chat": 250, "spoken": 150}
MAX_NEW = {"chat": 1024, "spoken": 192}
TEMPERATURE, TOP_P, SEED = 0.7, 0.9, 4321
SETTINGS = {"decodings": ["greedy", "sampled"], "max_new": MAX_NEW, "temperature": TEMPERATURE, "top_p": TOP_P,
            "seed": SEED, "system": "chat: template default; spoken: the row's spoken system text"}
WORDS = (3, 300)      # user turn length kept, in words
NGRAM = 13


# ---------------------------------------------------------------- pure parts
def wilson(k, n, z=1.96):
    """Wilson score interval of k successes in n (k may be fractional: ties count half)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def grams(text, n=NGRAM):
    w = CE.SB.norm(text or "").split()
    return {hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


def x_is(pair, iid):
    """Which model the X label hides for one item: 'A' or 'B', from sha256(pair|id)."""
    return "A" if int(hashlib.sha256(f"{pair}|{iid}".encode()).hexdigest(), 16) % 2 == 0 else "B"


def make_items(pair, prompts, rep_a, rep_b):
    """prompts: [{id, category, messages}]; rep_*: {prompt id: {greedy, sampled}} -> (items, key). Items carry no model
    names; identical replies go to the key only, as ties."""
    items, key = [], {}
    for p in prompts:
        for dec in SETTINGS["decodings"]:
            iid = f"{p['id']}#{dec[0]}"
            a, b = rep_a[p["id"]][dec], rep_b[p["id"]][dec]
            k = {"category": p["category"], "decoding": dec}
            if a.strip() == b.strip():
                key[iid] = dict(k, identical=True)
                continue
            xi = x_is(pair, iid)
            key[iid] = dict(k, X=xi)
            items.append({"id": iid, "category": p["category"], "messages": p["messages"],
                          "X": a if xi == "A" else b, "Y": b if xi == "A" else a})
    items.sort(key=lambda it: hashlib.sha256(f"{pair}|order|{it['id']}".encode()).hexdigest())
    return items, key


def read_verdicts(path):
    """JSON lines or one JSON list of {id, better}; better is X, Y or tie (any case)."""
    txt = open(path, encoding="utf-8").read().strip()
    rows = json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.splitlines() if l.strip()]
    out = {}
    for r in rows:
        b = str(r.get("better", "")).strip().lower()
        b = {"x": "X", "y": "Y", "tie": "tie", "equal": "tie", "berabere": "tie"}.get(b)
        if b is None:
            raise ValueError(f"verdict {r.get('id')!r} has better={r.get('better')!r}; X, Y or tie expected")
        out[str(r["id"])] = b
    return out


def score(keyd, verdicts):
    """Preference share for B: (B wins + ties / 2) / n, Wilson interval, overall and by category, decoding and both."""
    groups, missing = {}, []
    for iid, k in keyd["key"].items():
        if k.get("identical"):
            v = "tie"
        elif iid in verdicts:
            v = verdicts[iid]
        else:
            missing.append(iid)
            continue
        b = 0.5 if v == "tie" else float((v == "X") == (k["X"] == "B"))
        for g in ("all", k["category"], k["decoding"], f"{k['category']}/{k['decoding']}"):
            x = groups.setdefault(g, {"n": 0, "b_wins": 0, "a_wins": 0, "ties": 0, "identical": 0})
            x["n"] += 1
            x["b_wins"] += b == 1.0; x["a_wins"] += b == 0.0; x["ties"] += b == 0.5
            x["identical"] += bool(k.get("identical"))
    for x in groups.values():
        k_ = x["b_wins"] + x["ties"] / 2
        x["share_b"] = k_ / x["n"]
        x["lo"], x["hi"] = wilson(k_, x["n"])
    al = groups.get("all", {"n": 0, "share_b": float("nan"), "lo": float("nan"), "hi": float("nan")})
    return {"A": keyd["A"], "B": keyd["B"], "n": al["n"], "share_b": al["share_b"], "lo": al["lo"], "hi": al["hi"],
            "groups": groups, "missing": len(missing), "missing_ids": missing[:20],
            "unknown_verdict_ids": sorted(set(verdicts) - set(keyd["key"]))[:20],
            "rule": "share of B = (B wins + ties / 2) / n; Wilson 95% interval on that share; identical replies are ties; "
                    "greedy and sampled items of one prompt are counted as separate items"}


def format_score(s):
    L = [f"blind preference, B = {s['B']} over A = {s['A']}: {100 * s['share_b']:.1f}% "
         f"[{100 * s['lo']:.1f}, {100 * s['hi']:.1f}] n {s['n']} (missing verdicts {s['missing']})"]
    for g, x in sorted(s["groups"].items(), key=lambda kv: (kv[0] != "all", kv[0])):
        L.append(f"  {g:18} n {x['n']:4d}  B {x['b_wins']:4d}  A {x['a_wins']:4d}  tie {x['ties']:4d} "
                 f"(identical {x['identical']:3d})  share B {100 * x['share_b']:5.1f} [{100 * x['lo']:.1f}, {100 * x['hi']:.1f}]")
    L.append("keep rule: " + ("PASS, lower bound above 50%" if s["lo"] > 0.5 else "MISS, lower bound not above 50%"))
    return "\n".join(L)


# ---------------------------------------------------------------- selftest
def selftest():
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + (f"  {info!r}"[:600] if info != "" and not ok else ""))
        if not ok:
            fails.append(name)
    lo, hi = wilson(50, 100)
    check("wilson 50/100", abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3, (lo, hi))
    check("wilson edges", wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0 and wilson(0, 0)[0] != wilson(0, 0)[0])
    prompts = [{"id": f"p{i}", "category": "chat" if i < 30 else "spoken",
                "messages": [{"role": "user", "content": f"Soru {i}?"}]} for i in range(40)]
    ra = {p["id"]: {"greedy": f"A cevap {p['id']}", "sampled": f"A örnek {p['id']}"} for p in prompts}
    rb = {p["id"]: {"greedy": f"B cevap {p['id']}", "sampled": f"B örnek {p['id']}"} for p in prompts}
    rb["p0"]["greedy"] = ra["p0"]["greedy"] + "  "
    items, key = make_items("m1_vs_m2", prompts, ra, rb)
    xs = [k["X"] for k in key.values() if "X" in k]
    check("items: identical pair kept out, labels mixed, both decodings", len(items) == 79 and key["p0#g"].get("identical")
          and 25 <= xs.count("A") <= 54 and {it["id"][-1] for it in items} == {"g", "s"})
    check("items are blind", all(set(it) == {"id", "category", "messages", "X", "Y"} for it in items)
          and "m1" not in json.dumps(items) and "m2" not in json.dumps(items))
    check("X / Y map back", all((it["X"].startswith("A") if key[it["id"]]["X"] == "A" else it["X"].startswith("B"))
                                for it in items))
    check("labels fixed by pair and id", make_items("m1_vs_m2", prompts, ra, rb) == (items, key)
          and make_items("m1_vs_m3", prompts, ra, rb)[1] != key)
    keyd = {"A": "m1", "B": "m2", "key": key}
    allb = {it["id"]: ("X" if key[it["id"]]["X"] == "B" else "Y") for it in items}
    s = score(keyd, allb)
    check("all B wins plus one identical tie", s["n"] == 80 and abs(s["share_b"] - 79.5 / 80) < 1e-12 and s["missing"] == 0
          and s["groups"]["chat/greedy"]["identical"] == 1, s["groups"]["all"])
    half = {iid: ("tie" if n % 2 else ("X" if key[iid]["X"] == "A" else "Y")) for n, iid in enumerate(sorted(allb))}
    s2 = score(keyd, dict(list(half.items())[:-5]))
    check("ties split, missing counted", s2["missing"] == 5 and s2["n"] == 75 and s2["groups"]["all"]["b_wins"] == 0
          and abs(s2["share_b"] - (s2["groups"]["all"]["ties"] / 2) / 75) < 1e-12, s2["groups"]["all"])
    check("score text", "keep rule: PASS" in format_score(s) and "MISS" in format_score(s2))
    p = os.path.join(os.environ.get("TMPDIR", "/tmp"), "pref_selftest_verdicts.jsonl")
    open(p, "w").write('{"id": "a", "better": "x"}\n{"id": "b", "better": "TIE"}\n{"id": "c", "better": "Y"}\n')
    check("verdict reader", read_verdicts(p) == {"a": "X", "b": "tie", "c": "Y"})
    os.remove(p)
    t = "bir iki üç dört beş altı yedi sekiz dokuz on on bir on iki on üç kelime daha"
    check("13-gram match", grams(t) & grams("Önce, şunu sor: " + t + "?") and not grams("kısa bir soru"))
    check("no em dash", "\u2014" not in open(__file__, encoding="utf-8").read())
    print("SELFTEST", "FAIL " + ", ".join(fails) if fails else "PASS")
    return 1 if fails else 0


# ---------------------------------------------------------------- session: the prompt set
def eval_texts():
    """Normalised texts and word 13-grams of every evaluation set chat_eval.py uses, samples.py's prompts, the
    safety_hold items and the pack v2 val user turns."""
    import samples as SM
    D = CE.get_data(["gsm_tr"])
    ch, texts = D["chat"], []
    texts += [r["question"] for r in ch["xquad"]["qa"]] + [r["context"] for r in ch["xquad"]["qa"]]
    texts += [r["question"] for r in ch["gsm_tr"] + ch["en_gsm"] + ch["en_mmlu"]]
    texts += [r["prompt"] for r in ch["humaneval_plus"] + ch["mbpp_plus"]] + [it["query"] for it in ch["tools"]]
    texts += [str(u.get("soru") or u.get("question") or "") for u in D["unseen"]]
    texts += [s for key in ("final", "trd") for s in walk_strings(D[key]) if len(s.split()) >= 6]
    texts += [m["content"] for p in SM.PROMPTS for m in p[4] if m["role"] == "user"]
    if CE.F.exists(CE.SAFETY_DATA_KEY):
        texts += [u for it in CE.get_safety_items()["items"] for u in it["users"]]
    exact = {CE.SB.norm(t) for t in texts if t}
    g = set()
    for t in texts:
        g |= grams(t)
    return exact, g, len(texts)


def walk_strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from walk_strings(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk_strings(v)


def build_prompts():
    train, val = CE.pack2_train_ids(), CE.pack2_val()
    exact, g13, n_texts = eval_texts()
    CE.log(f"pref build: pack v2 train ids {len(train)}, val ids {len(val['ids'])}, evaluation texts {n_texts}, "
           f"13-grams {len(g13)}")
    out, counts = [], {}
    for cat, n in PREF_N.items():
        pool = CE.dpo_pool(cat)
        c, seen = counts.setdefault(cat, {}), set()
        cands = []
        for row in CE.gen_rows(cat + "_v1"):
            rid = CE.base_id(row.get("id"))
            msgs = CE.row_messages(row) or []
            ui = next((i for i, (r, _) in enumerate(msgs) if r == "user"), None)
            sysm = [t for r, t in msgs[:ui or 0] if r == "system"]
            u = msgs[ui][1] if ui is not None else ""
            k = CE.SB.norm(u)
            why = ("no_user_turn" if ui is None else "spoken_without_system" if cat == "spoken" and not sysm else
                   "length" if not WORDS[0] <= len(u.split()) <= WORDS[1] else
                   "dpo_pool_id" if rid in pool["ids"] else "dpo_pool_user_text" if k in pool["users"] else
                   "pack_v2_train_id" if rid in train else "pack_v2_val_id" if rid in val["ids"] else
                   "pack_v2_val_user_text" if k in val["users"] else "eval_text" if k in exact else
                   "eval_13gram" if grams(u) & g13 else "duplicate" if k in seen else None)
            c[why or "kept"] = c.get(why or "kept", 0) + 1
            if why:
                continue
            seen.add(k)
            m = ([{"role": "system", "content": sysm[-1]}] if cat == "spoken" else []) + [{"role": "user", "content": u}]
            meta = row.get("meta") or {}
            cands.append({"id": f"{cat}:{rid}", "category": cat, "messages": m,
                          "meta": {x: meta[x] for x in ("style", "intent", "kind") if x in meta}})
        cands.sort(key=lambda p: CE.pick_order("pref_v1", p["id"]))
        out += cands[:n]
        c["selected"] = min(n, len(cands))
    CE.log("pref build counts:", json.dumps(counts, sort_keys=True))
    return {"prompts": out, "counts": counts, "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "rule": "first user turn of rows of the generated chat and spoken sets; excluded by id and normalised user "
                    "text against the DPO round 1 pool and the pack v2 val split, by id against the pack v2 train split, "
                    "by exact text and word 13-grams against every evaluation set; first by sha256('pref_v1|id')"}


def get_prompts():
    p = os.path.join(CE.ROOT, "pref_prompts_v1.json")
    if not os.path.exists(p):
        if CE.F.exists(PREF_DATA_KEY):
            CE.F.fetch(PREF_DATA_KEY, p)
        else:
            d = build_prompts()
            json.dump(d, open(p + ".tmp", "w", encoding="utf-8"), ensure_ascii=False); os.replace(p + ".tmp", p)
            CE.F.put(p, PREF_DATA_KEY)
    d = json.load(open(p, encoding="utf-8"))
    d["sha"] = CE.items_sha(d["prompts"])
    return d


def replies_for(spec, P):
    """{prompt id: {greedy, sampled, greedy_finished, sampled_finished}} of one model, from the object store when the stored copy has
    the same spec, prompt set and settings."""
    key = PREF_OUT + f"replies/{spec['name']}.json"
    if CE.F.exists(key):
        r = CE.store_json(key)
        if r.get("spec") == spec and r.get("prompts_sha") == P["sha"] and r.get("settings") == SETTINGS:
            CE.log("pref: replies of", spec["name"], "reused from the object store")
            return {x["id"]: x for x in r["rows"]}
    t0 = time.time()
    M = CE.load_model(spec)
    rows = {p["id"]: {"id": p["id"]} for p in P["prompts"]}
    for dec in SETTINGS["decodings"]:
        for k, cat in enumerate(PREF_N):
            ps = [p for p in P["prompts"] if p["category"] == cat]
            sample = {"temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED + 1000 * k} if dec == "sampled" else None
            outs, fin, _ = M.chat([(p["messages"], None, "") for p in ps], MAX_NEW[cat], f"pref {spec['name']} {cat} {dec}",
                                  sample)
            for p, o, f in zip(ps, outs, fin):
                rows[p["id"]][dec], rows[p["id"]][dec + "_finished"] = o, f
    CE.store_put_json({"spec": spec, "prompts_key": PREF_DATA_KEY, "prompts_sha": P["sha"], "settings": SETTINGS,
                    "load": M.info, "gpu": CE.torch.cuda.get_device_name(), "seconds": round(time.time() - t0),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": list(rows.values())}, key)
    trunc = {d: sum(1 for x in rows.values() if not x[d + "_finished"]) for d in SETTINGS["decodings"]}
    CE.log("pref: replies of", spec["name"], f"{time.time() - t0:.0f}s", "cut at max_new:", trunc)
    if hasattr(M, "close"):   # a gguf model's llama-server
        M.close()
    del M; CE.gc.collect(); CE.torch.cuda.empty_cache()
    return rows


def cmd_gen(sa, sb):
    CE.gpu_imports()
    specs = CE.resolve_specs([sa, sb])
    if any(s["kind"] == "base" for s in specs):
        raise SystemExit("a base model has no chat form")
    tsha = hashlib.sha256(CE.TPL.template_text().encode("utf-8")).hexdigest()
    if tsha != CE.store_json(CE.PACK_PREFIX + "manifest.json")["template"]["sha256"]:
        raise SystemExit("the uploaded chat template is not the one the SFT pack was built with; upload z2chat.tgz again")
    mem = CE.torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    CE.S.budget = int(CE.GEN_TOKENS_40GB * mem / 40)
    P = get_prompts()
    CE.log("pref: prompts", {c: sum(1 for p in P["prompts"] if p["category"] == c) for c in PREF_N}, "sha", P["sha"])
    ra, rb = replies_for(specs[0], P), replies_for(specs[1], P)
    pair = f"{specs[0]['name']}_vs_{specs[1]['name']}"
    items, key = make_items(pair, P["prompts"], ra, rb)
    keyd = {"A": specs[0]["name"], "B": specs[1]["name"], "specs": specs, "prompts_key": PREF_DATA_KEY,
            "prompts_sha": P["sha"], "settings": SETTINGS, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cut_at_max_new": {s["name"]: {d: sum(1 for x in r.values() if not x[d + "_finished"]) for d in SETTINGS["decodings"]}
                               for s, r in ((specs[0], ra), (specs[1], rb))},
            "key": key}
    d = os.path.join(CE.ROOT, "results_chat", "pref", pair)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "pref_items.jsonl"), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    json.dump(keyd, open(os.path.join(d, "pref_key.json"), "w", encoding="utf-8"), ensure_ascii=False)
    for f in ("pref_items.jsonl", "pref_key.json"):
        CE.F.put(os.path.join(d, f), PREF_OUT + f"{pair}/{f}")
    CE.log("pref:", len(items), "items to judge,", sum(1 for k in key.values() if k.get("identical")),
           "identical pairs (ties), on the object store at", PREF_OUT + pair + "/")
    CE.log("PREF DONE")


# ---------------------------------------------------------------- score (no GPU; locally or in a session)
def s3():
    import boto3
    for p in (os.path.join(CE.ROOT, "store.env"), os.path.expanduser("~/.config/ufakzeka2/store.env")):
        if os.path.exists(p):
            env = dict(l.strip().split("=", 1) for l in open(p) if "=" in l)
            return boto3.client("s3", endpoint_url=env["STORE_ENDPOINT"], aws_access_key_id=env["STORE_KEY_ID"],
                                aws_secret_access_key=env["STORE_APP_KEY"]), env["STORE_BUCKET"]
    raise SystemExit("no store.env found")


def cmd_score(a):
    if a.key:
        keyd = json.load(open(a.key, encoding="utf-8"))
    elif a.pair:
        c, bucket = s3()
        keyd = json.loads(c.get_object(Bucket=bucket, Key=PREF_OUT + f"{a.pair}/pref_key.json")["Body"].read())
    else:
        raise SystemExit("give --key FILE or --pair A_vs_B")
    s = score(keyd, read_verdicts(a.verdicts))
    s.update(verdicts_file=os.path.basename(a.verdicts), scored_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    print(format_score(s))
    if a.out:
        json.dump(s, open(a.out, "w", encoding="utf-8"), indent=1)
    if a.put:
        c, bucket = s3()
        c.put_object(Bucket=bucket, Key=PREF_OUT + f"{keyd['A']}_vs_{keyd['B']}/pref_score.json",
                     Body=json.dumps(s, ensure_ascii=False).encode())
        print("stored", PREF_OUT + f"{keyd['A']}_vs_{keyd['B']}/pref_score.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", choices=("gen", "score"))
    ap.add_argument("--a", help="model A, a chat_eval spec (the base of the round)")
    ap.add_argument("--b", help="model B, a chat_eval spec (the candidate)")
    ap.add_argument("--verdicts")
    ap.add_argument("--key")
    ap.add_argument("--pair")
    ap.add_argument("--out")
    ap.add_argument("--put", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if a.cmd == "gen":
        if not (a.a and a.b):
            raise SystemExit("gen needs --a and --b")
        cmd_gen(a.a, a.b)
    elif a.cmd == "score":
        if not a.verdicts:
            raise SystemExit("score needs --verdicts")
        cmd_score(a)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
