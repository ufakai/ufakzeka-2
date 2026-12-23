# Step 1 base-model bench for Turkish. Runs on a cloud VM, one model at a time, results per model in
# /workspace/bench/results/<slug>.json (rewritten after every task, so a stop loses at most one task).
import os, sys, json, re, time, random, string, shutil, gc, traceback

ROOT = "/workspace/bench"
LIB = "/workspace/bench_lib"
if os.path.isdir(LIB):
    sys.path.insert(0, LIB)
os.environ["HF_HOME"] = f"{ROOT}/hf"
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "2"
for l in open(f"{ROOT}/hub.env"):
    if l.startswith("HF_TOKEN="):
        os.environ["HF_TOKEN"] = l.strip().split("=", 1)[1]

import torch
torch.set_num_threads(2)
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

RES = f"{ROOT}/results"
os.makedirs(RES, exist_ok=True)
LOG = open(f"{ROOT}/progress.log", "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()


# (slug, instruct repo, revision, base repo, revision): chat tasks on the instruct, MMLU on both, tokenizer on base
MODELS = [
    ("granite-4.0-350m", "ibm-granite/granite-4.0-350m", "bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2",
     "ibm-granite/granite-4.0-350m-base", "a50b46cef21c8a86b15f0496cb794487a78a910b"),
    ("qwen3-0.6b", "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca",
     "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
    ("qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17",
     "Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"),
    ("minicpm5-1b", "openbmb/MiniCPM5-1B", "ac83f813ba7da263c51a9f3ec37c2072597e54af",
     "openbmb/MiniCPM5-1B-Base", "777abd79fbb0d0d60c7c7b6d69d3f2c904b2f987"),
    ("granite-4.0-1b", "ibm-granite/granite-4.0-1b", "6a7381ba1f54d684ff508d991aeb7dc580157103",
     "ibm-granite/granite-4.0-1b-base", "15148e99f8ca689325e2067ba282b23dec6670c7"),
    ("qwen3-1.7b", "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
     "Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
    ("eurollm-1.7b", "utter-project/EuroLLM-1.7B-Instruct", "a25c7fa65fc2a644e6270b8940dbe295b51da681",
     "utter-project/EuroLLM-1.7B", "c730cd9b616799ace3c65e927d63191446f59374"),
    ("qwen3.5-2b", "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc",
     "Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"),
    ("minicpm5-2b", "openbmb/MiniCPM5-2B", "42433e90dad95123ab87729fd7011e7110629556",
     "openbmb/MiniCPM5-2B-Base", "e09861095569642c3cf632d80e3200ee1d30b547"),
]
ONLY = sys.argv[1:]  # optional slugs

# ---------------------------------------------------------------- data (built once, same for every model)
DATA = f"{ROOT}/data.json"
MMLU_N_PER_SUBJECT = 100
INSTR_QA = ("Aşağıdaki metni oku ve soruyu yalnızca metindeki bilgiye dayanarak birkaç kelimeyle yanıtla. "
            "Cevap metinde yoksa yalnızca \"metinde yok\" yaz.\n\nMetin: {c}\n\nSoru: {q}")
INSTR_GSM = "{q}\nSoruyu adım adım çöz ve son satıra yalnızca sayısal cevabı yaz."
TOOL_SYS = ("Aşağıdaki araçlara erişimin var:\n{tools}\n\nKullanıcının isteği için uygun aracı çağır. Yanıt olarak yalnızca "
            "tek bir JSON nesnesi yaz: {{\"name\": <araç adı>, \"arguments\": {{...}}}}")


def build_data():
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    import pandas as pd
    d = {}
    # C. Turkish Wikipedia sample: first 2,000 paragraphs (non-empty lines with >= 5 words) in stream order
    paras = []
    ds = load_dataset("wikimedia/wikipedia", "20231101.tr", split="train", streaming=True)
    for row in ds:
        for p in row["text"].split("\n"):
            p = p.strip()
            if len(p.split()) >= 5:
                paras.append(p)
                if len(paras) >= 2000:
                    break
        if len(paras) >= 2000:
            break
    d["wiki"] = paras
    log("data wiki", len(paras), sum(len(p.split()) for p in paras), "words")
    # D. TurkishMMLU test, 100 per subject (9 subjects), seed 0
    mm = load_dataset("AYueksel/TurkishMMLU", "All", split="test")
    by = {}
    for i, r in enumerate(mm):
        by.setdefault(r["subject"], []).append(i)
    rng = random.Random(0)
    pick = []
    for s in sorted(by):
        pick += rng.sample(by[s], min(MMLU_N_PER_SUBJECT, len(by[s])))
    d["mmlu"] = [{"subject": mm[i]["subject"], "question": mm[i]["question"], "choices": mm[i]["choices"],
                  "answer": mm[i]["answer"]} for i in pick]
    log("data mmlu", len(d["mmlu"]), sorted(by), {s: len(v) for s, v in by.items()})
    # E. XQuAD tr: 300 answerable (seed 0) + 100 unanswerable (question paired with another passage)
    xq = load_dataset("google/xquad", "xquad.tr", split="validation")
    rng = random.Random(0)
    idx = rng.sample(range(len(xq)), 300)
    d["qa"] = [{"id": xq[i]["id"], "context": xq[i]["context"], "question": xq[i]["question"],
                "answers": xq[i]["answers"]["text"]} for i in idx]
    contexts = sorted(set(xq["context"]))
    rest = [i for i in range(len(xq)) if i not in set(idx)]
    un = []
    for i in rng.sample(rest, 100):
        while True:
            c = rng.choice(contexts)
            if c != xq[i]["context"] and not any(a.lower() in c.lower() for a in xq[i]["answers"]["text"]):
                break
        un.append({"id": xq[i]["id"], "context": c, "question": xq[i]["question"]})
    d["qa_unans"] = un
    # F. GSM8K tr: mukayese/gsm8k-tr test (apache-2.0), 200 (seed 0)
    g = load_dataset("mukayese/gsm8k-tr", split="test")
    rng = random.Random(0)
    gi = rng.sample(range(len(g)), 200)
    d["gsm"] = [{"question": g[i]["question"], "gold": g[i]["answer"].split("####")[-1].strip().replace(",", "")}
                for i in gi]
    # G. Tool calling: atasoglu/turkish-function-calling-20k (MIT), rows with exactly one expected call, 150 (seed 0)
    t = load_dataset("atasoglu/turkish-function-calling-20k", split="train")
    ok = []
    for i, r in enumerate(t):
        try:
            a = json.loads(r["answers"])
            if isinstance(a, list) and len(a) == 1:
                tools = json.loads(r["tools"])
                ok.append(i)
        except Exception:
            pass
    rng = random.Random(0)
    ti = rng.sample(ok, 150)
    items = []
    for i in ti:
        r = t[i]
        a = json.loads(r["answers"])[0]
        fn = a.get("function", a)
        args = fn.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        items.append({"tools": json.loads(r["tools"]), "query": r["query"], "name": fn["name"], "arguments": args})
    d["tools"] = items
    log("data tools pool", len(ok), "picked", len(items))
    json.dump(d, open(DATA, "w"), ensure_ascii=False)


# ---------------------------------------------------------------- helpers
def tr_lower(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


PUNCT = set(string.punctuation) | set("’‘“”«»…–—")


def norm(s):
    s = tr_lower(s)
    s = "".join(ch for ch in s if ch not in PUNCT)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    if not p or not g:
        return float(p == g)
    common = {}
    for w in p:
        if w in g:
            common[w] = min(p.count(w), g.count(w))
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def strip_think(s):
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    s = s.split("</think>")[-1]
    return s.strip()


NUM = re.compile(r"-?\d[\d.,]*")


def to_num(t):
    t = t.rstrip(".,")
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", t):
        t = t.replace(".", "").replace(",", "")
    else:
        t = t.replace(",", ".")
        if t.count(".") > 1:
            t = t.replace(".", "")
    try:
        return float(t)
    except ValueError:
        return None


def last_number(s):
    m = NUM.findall(s)
    for t in reversed(m):
        v = to_num(t)
        if v is not None:
            return v
    return None


def canon(v):
    if isinstance(v, str):
        try:
            j = json.loads(v)
            if not isinstance(j, str):
                return canon(j)
        except Exception:
            pass
        return tr_lower(v.strip())
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [canon(x) for x in v]
    if isinstance(v, dict):
        return {k: canon(x) for k, x in v.items()}
    return v


def first_json(s):
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch == "{":
            try:
                o, _ = dec.raw_decode(s[i:])
                if isinstance(o, dict):
                    return o
            except Exception:
                continue
    return None


def parse_call(s):
    s = strip_think(s)
    m = re.search(r"<tool_call>(.*?)(</tool_call>|$)", s, flags=re.S)
    body = m.group(1) if m else s
    fm = re.search(r"<function=([^>\s]+)>(.*?)(</function>|$)", body, flags=re.S)
    if fm:  # XML style: <function=name><parameter=k>v</parameter></function>
        args = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>(.*?)</parameter>", fm.group(2), flags=re.S):
            v = pm.group(2).strip()
            try:
                v = json.loads(v)
            except Exception:
                pass
            args[pm.group(1)] = v
        return fm.group(1).strip(), args
    o = first_json(body) or first_json(s)
    if o is None:
        return None, None
    if isinstance(o.get("function"), dict):
        o = o["function"]
    if isinstance(o.get("tool_calls"), list) and o["tool_calls"]:
        o = o["tool_calls"][0]
        if isinstance(o.get("function"), dict):
            o = o["function"]
    name = o.get("name")
    args = o.get("arguments", o.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            pass
    return name, args


# ---------------------------------------------------------------- model helpers
def load(repo, rev, dtype):
    kw = dict(revision=rev, dtype=dtype, low_cpu_mem_usage=True)
    try:
        m = AutoModelForCausalLM.from_pretrained(repo, **kw)
        how = "AutoModelForCausalLM"
    except Exception as e:
        log("causal-lm load failed, trying image-text-to-text:", repr(e)[:300])
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(repo, **kw)
        how = "AutoModelForImageTextToText"
    m = m.cuda().eval()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return m, tok, how


def param_info(m):
    seen, tot, txt = set(), 0, 0
    for n, p in m.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        tot += p.numel()
        if not any(k in n for k in ("visual", "vision", "mm_projector", "audio")):
            txt += p.numel()
    emb = m.get_input_embeddings().weight
    out = m.get_output_embeddings()
    tied = out is not None and out.weight.data_ptr() == emb.data_ptr()
    V, d = emb.shape
    return dict(params_total=tot, params_text=txt, vocab_rows=V, hidden=d, tied=tied)


def chat_prompt(tok, user, system=None, tools=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    if tok.chat_template:
        kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if tools is not None:
            kw["tools"] = tools
        return tok.apply_chat_template(msgs, **kw), True
    sys_txt = (system + "\n\n") if system else ""
    return f"{sys_txt}{user}\nCevap:", False


@torch.no_grad()
def generate(m, tok, prompts, max_new, bs, templated):
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    i = 0
    while i < len(order):
        b = order[i:i + bs]
        try:
            enc = tok([prompts[j] for j in b], return_tensors="pt", padding=True,
                      add_special_tokens=not templated).to("cuda")
            g = m.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                           top_k=None, pad_token_id=tok.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            log("  OOM, batch ->", bs)
            continue
        L = enc["input_ids"].shape[1]
        for k, j in enumerate(b):
            out[j] = tok.decode(g[k, L:], skip_special_tokens=True)
        i += len(b)
    return out


def letter_ids(tok, n):
    ids = []
    for c in "ABCDE"[:n]:
        v = set()
        for s in (" " + c, c):
            t = tok.encode(s, add_special_tokens=False)
            if len(t) == 1:
                v.add(t[0])
        ids.append(sorted(v))
    return ids


@torch.no_grad()
def task_mmlu(m, tok, data):
    correct, per = 0, {}
    for k, r in enumerate(data):
        ch = r["choices"]
        p = r["question"].strip() + "\n" + "\n".join(f"{'ABCDE'[i]}) {c}" for i, c in enumerate(ch)) + "\nCevap:"
        enc = tok(p, return_tensors="pt").to("cuda")
        logits = m(**enc, logits_to_keep=1).logits[0, -1].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits")
        sc = [max(logits[t].item() for t in ids) if ids else -1e9 for ids in letter_ids(tok, len(ch))]
        ok = int(max(range(len(sc)), key=lambda i: sc[i]) == r["answer"])
        correct += ok
        s = per.setdefault(r["subject"], [0, 0]); s[0] += ok; s[1] += 1
    return dict(acc=correct / len(data), n=len(data), per_subject={k: v[0] / v[1] for k, v in per.items()})


def task_qa(m, tok, data, unans, bs):
    ps, templated = zip(*[chat_prompt(tok, INSTR_QA.format(c=r["context"], q=r["question"])) for r in data + unans])
    outs = generate(m, tok, list(ps), 48, bs, templated[0])
    outs = [strip_think(o).split("\n")[0].strip() for o in outs]
    a, u = outs[:len(data)], outs[len(data):]
    f1s = [max(f1(o, g) for g in r["answers"]) for o, r in zip(a, data)]
    em = [max(float(norm(o) == norm(g)) for g in r["answers"]) for o, r in zip(a, data)]
    nay = [float("metinde yok" in norm(o)) for o in u]
    nay_ans = [float("metinde yok" in norm(o)) for o in a]
    return dict(f1=sum(f1s) / len(f1s), em=sum(em) / len(em), unans_metinde_yok=sum(nay) / len(nay),
                answerable_said_metinde_yok=sum(nay_ans) / len(nay_ans), templated=templated[0],
                samples=[{"q": r["question"], "gold": r["answers"], "pred": o} for r, o in zip(data[:8], a[:8])]
                + [{"q": r["question"], "pred": o} for r, o in zip(unans[:4], u[:4])])


def task_gsm(m, tok, data, bs):
    ps, templated = zip(*[chat_prompt(tok, INSTR_GSM.format(q=r["question"])) for r in data])
    outs = generate(m, tok, list(ps), 256, bs, templated[0])
    ok = []
    for o, r in zip(outs, data):
        v, g = last_number(strip_think(o)), to_num(r["gold"])
        ok.append(float(v is not None and g is not None and abs(v - g) < 1e-6))
    return dict(acc=sum(ok) / len(ok), n=len(ok), templated=templated[0],
                samples=[{"gold": r["gold"], "pred": o[-300:]} for r, o in zip(data[:4], outs[:4])])


def task_tools(m, tok, data, bs):
    ps, modes = [], []
    native = False
    if tok.chat_template:
        probe = data[0]
        try:
            p, _ = chat_prompt(tok, probe["query"], tools=probe["tools"])
            native = probe["tools"][0]["function"]["name"] in p
        except Exception as e:
            log("  tools template failed:", repr(e)[:200])
    for r in data:
        if native:
            p, t = chat_prompt(tok, r["query"], tools=r["tools"])
        else:
            p, t = chat_prompt(tok, r["query"], system=TOOL_SYS.format(tools=json.dumps(r["tools"], ensure_ascii=False)))
        ps.append(p)
    outs = generate(m, tok, ps, 256, bs, bool(tok.chat_template))
    nm, ex = [], []
    for o, r in zip(outs, data):
        name, args = parse_call(o)
        nm.append(float(name == r["name"]))
        ex.append(float(name == r["name"] and isinstance(args, dict) and canon(args) == canon(r["arguments"])))
    return dict(name_acc=sum(nm) / len(nm), exact_acc=sum(ex) / len(ex), n=len(nm), native_tools=native,
                samples=[{"gold": [r["name"], r["arguments"]], "pred": o[:400]} for r, o in zip(data[:4], outs[:4])])


def tok_per_word(tok, paras):
    t = sum(len(tok.encode(p, add_special_tokens=False)) for p in paras)
    w = sum(len(p.split()) for p in paras)
    return dict(tokens=t, words=w, tokens_per_word=t / w)


def cleanup_repo(repo):
    d = f"{ROOT}/hf/hub/models--" + repo.replace("/", "--")
    shutil.rmtree(d, ignore_errors=True)


def main():
    if not os.path.exists(DATA):
        build_data()
    data = json.load(open(DATA))
    cap = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
    gpu = torch.cuda.get_device_name()
    log("start", gpu, dtype, "transformers", transformers.__version__, "torch", torch.__version__)
    for slug, repo, rev, base, base_rev in MODELS:
        if ONLY and slug not in ONLY:
            continue
        path = f"{RES}/{slug}.json"
        res = json.load(open(path)) if os.path.exists(path) else {}
        if res.get("done"):
            continue
        res.update(slug=slug, instruct_repo=repo, instruct_revision=rev, base_repo=base, base_revision=base_rev,
                   gpu=gpu, transformers=transformers.__version__, torch=torch.__version__)
        res.setdefault("errors", {})
        save = lambda: json.dump(res, open(path, "w"), ensure_ascii=False, indent=1)
        free = shutil.disk_usage("/workspace").free / 1e9
        log(slug, "disk free GB", round(free, 1))
        if free < 65:
            log("disk below guard; stop"); return
        t0 = time.time()
        for variant, r_repo, r_rev in (("instruct", repo, rev), ("base", base, base_rev)):
            if res.get(variant + "_done"):
                continue
            dt = dtype
            try:
                m, tok, how = load(r_repo, r_rev, dt)
            except Exception:
                res["errors"][variant + "_load"] = traceback.format_exc()[-1500:]; save()
                log(slug, variant, "LOAD FAILED", res["errors"][variant + "_load"][-300:])
                cleanup_repo(r_repo); continue
            info = param_info(m)
            res[variant] = dict(loader=how, dtype=str(dt), **info)
            res[variant]["tokenizer"] = tok_per_word(tok, data["wiki"]); save()
            log(slug, variant, "params", info["params_text"], "tpw", round(res[variant]["tokenizer"]["tokens_per_word"], 3))
            tasks = [("mmlu", lambda: task_mmlu(m, tok, data["mmlu"]))]
            if variant == "instruct":
                tasks += [("qa", lambda: task_qa(m, tok, data["qa"], data["qa_unans"], 16)),
                          ("gsm", lambda: task_gsm(m, tok, data["gsm"], 16)),
                          ("tools", lambda: task_tools(m, tok, data["tools"], 16))]
            for name, fn in tasks:
                try:
                    res[variant][name] = fn()
                except RuntimeError as e:
                    if "non-finite" in str(e) and dt == torch.float16:
                        log(slug, variant, "fp16 non-finite; reloading fp32")
                        del m; gc.collect(); torch.cuda.empty_cache()
                        dt = torch.float32
                        m, tok, how = load(r_repo, r_rev, dt)
                        res[variant]["dtype"] = str(dt)
                        try:
                            res[variant][name] = fn()
                        except Exception:
                            res["errors"][variant + "_" + name] = traceback.format_exc()[-1500:]
                    else:
                        res["errors"][variant + "_" + name] = traceback.format_exc()[-1500:]
                except Exception:
                    res["errors"][variant + "_" + name] = traceback.format_exc()[-1500:]
                save()
                r = res[variant].get(name, {})
                log(slug, variant, name, {k: v for k, v in r.items() if k not in ("samples", "per_subject")} if r else "ERROR",
                    round(time.time() - t0))
            res[variant + "_done"] = True; save()
            del m; gc.collect(); torch.cuda.empty_cache()
            cleanup_repo(r_repo)
        res["seconds"] = round(time.time() - t0); res["done"] = True; save()
    log("ALL DONE")


if __name__ == "__main__":
    main()
