# English and code base-model bench: qwen_base (the unpruned hub model), gold and control (Step 3 tails), all in plain
# completion or likelihood form (never a chat template), lm-evaluation-harness conventions. Runs in a GPU machine
# at /workspace/bench next to bench.py (Step 1 helpers), bench_final.py (object-store access, checkpoint loader, McNemar) and,
# when present, cpt_eval.py. Each model's JSON is rewritten and copied to the object store after every task; a (model, task) already
# in the object-store JSON with the same task settings is skipped, so the job is resumable.
#   nohup python bench_encode.py > run_en.log 2>&1 &
#   python bench_encode.py --selftest     pure-Python checks (no torch, transformers or boto3)
#   MMLU_FULL=1 python bench_encode.py    MMLU on all 14,042 test items instead of the 100-per-subject subset
# Generated code is executed only inside the throwaway cloud session, each program in its own child process.
import os, sys, json, re, time, gc, math, random, traceback, ast, tempfile, shutil, subprocess, signal, secrets
from concurrent.futures import ThreadPoolExecutor

SELFTEST = "--selftest" in sys.argv
ROOT = "/workspace/bench"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = f"{ROOT}/results_en"
OUT_PREFIX = "ufakzeka-2/step3/bench_final/en_code/"
DATA_PATH = f"{ROOT}/en_data_v1.json"

# ---------------------------------------------------------------- what is compared
QWEN_REPO = "Qwen/Qwen3.5-2B-Base"           # revision pinned in bench.py MODELS
CKPT_KEYS = {"gold": "ufakzeka-2/step3/cpt_gold_v1/ckpt/step-000033378/model.pt",
             "control": "ufakzeka-2/step3/cpt_lr4e5/ckpt/step-000033378/model.pt"}
MODEL_ORDER = ["qwen_base", "gold", "control"]
PAIRS = [("gold", "control"), ("gold", "qwen_base"), ("control", "qwen_base")]
TASKS = ["mmlu", "arc_c", "winogrande", "hellaswag", "humaneval_plus", "mbpp_plus", "gsm8k"]

# ---------------------------------------------------------------- settings
MMLU_FULL = os.environ.get("MMLU_FULL", "") == "1"
MMLU_PER_SUBJECT = 100                         # fixed-seed stratified subset: 57 subjects x 100 = 5,700 items
MMLU_SEED = 0
FEWSHOT_SEED = 1234                            # the harness's fewshot seed
MAX_LEN = 2048                                 # left-truncate every scored sequence to this many tokens
TOKENS_PER_BATCH_40GB = 60000                  # scaled by the card's memory
LM_HEAD_CHUNK = 1024                           # positions per lm_head call (a 248k vocabulary is 1 GB per 1k rows)
GEN_MAX_ROWS = 64
GSM_MAXNEW, CODE_MAXNEW = 256, 512
GSM_STOPS = ["Question:"]
CODE_STOPS = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n```", "\nassert "]
EXEC_WORKERS = 8
EXEC_TIMEOUT_BASE, EXEC_TIMEOUT_PLUS = 10, 20
PLUS_MANY_CHARS = 20000                        # plus tests longer than this get the longer timeout
EXEC_MEM_BYTES = 4 << 30

# ---------------------------------------------------------------- reuse from bench_final.py
def pure_from(path, names):
    """Pure functions from a script without running it (bench_final.py runs its own selftest or GPU setup when
    imported with other arguments, and needs torch)."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"math": math}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, (path, missing)
    return [ns[n] for n in names]


mcnemar_exact, wilson_hw, paired = pure_from(os.path.join(HERE, "bench_final.py"),
                                             ["mcnemar_exact", "wilson_hw", "paired"])


# ---------------------------------------------------------------- prompt builders (pure)
def mmlu_block(r):
    return (r["question"].strip() + "\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", r["choices"])) + "Answer:")


def mmlu_prompt(subject, shots, r):
    head = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
    return head + "".join(mmlu_block(s) + " " + "ABCD"[s["answer"]] + "\n\n" for s in shots) + mmlu_block(r)


def gsm_clean(answer):
    """Gold worked solution with the calculator annotations removed; keeps the final '#### N' line."""
    return re.sub(r"<<[^>]*>>", "", answer).strip()


def gsm_prompt(shots, q):
    return "".join(f"Question: {s['question'].strip()}\nAnswer: {gsm_clean(s['answer'])}\n\n" for s in shots) \
        + f"Question: {q.strip()}\nAnswer:"


def hs_pre(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag_item(r):
    """(context, [continuations], [choice texts], gold) in the harness form; continuation = ' ' + choice."""
    ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
    q = hs_pre(r["activity_label"] + ": " + ctx)
    ch = [hs_pre(e) for e in r["endings"]]
    return q, [" " + c for c in ch], ch, int(r["label"])


def arc_item(r):
    ch = list(r["choices"]["text"])
    return f"Question: {r['question']}\nAnswer:", [" " + c for c in ch], ch, list(r["choices"]["label"]).index(r["answerKey"])


def wg_parts(r):
    i = r["sentence"].index("_")
    opts = [r["option1"], r["option2"]]
    return [r["sentence"][:i] + o for o in opts], r["sentence"][i + 1:].strip(), int(r["answer"]) - 1


def winogrande_item(shots, r):
    """Partial scoring: one context per option (sentence up to the blank with the option), shared continuation."""
    head = ""
    for s in shots:
        ctxs, tgt, g = wg_parts(s)
        head += ctxs[g] + " " + tgt + "\n\n"
    ctxs, tgt, g = wg_parts(r)
    return [head + c for c in ctxs], " " + tgt, g


def cut_at_stops(text, stops):
    idx = [text.find(s) for s in stops if s in text]
    return text[:min(idx)] if idx else text


def mbpp_entry(code, test_list):
    """The def the first base test calls (MBPP references can hold helpers), else the last top-level def."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, "", []
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    imports = [ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    if not defs:   # no def to complete: the prompt ends after the comment and imports
        return None, "", imports
    first = test_list[0] if test_list else ""
    called = [d for d in defs if re.search(r"\b" + re.escape(d.name) + r"\s*\(", first)]
    node = (called or defs)[-1]
    header = f"def {node.name}({ast.unparse(node.args)})" + (f" -> {ast.unparse(node.returns)}" if node.returns else "") + ":"
    return node.name, header, imports


def mbpp_prompt(r):
    name, header, imports = mbpp_entry(r["code"], r["test_list"])
    text = " ".join(r["prompt"].split())
    lines = [f"# {text}", f"# Example: {r['test_list'][0].strip()}" if r["test_list"] else None]
    lines = [l for l in lines if l] + imports + ([header] if header else [])
    return "\n".join(lines) + "\n", name


def he_programs(r, completion):
    sol = r["prompt"] + completion
    return {"plus": sol + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n"}


def mbpp_programs(r, prompt, completion):
    sol = prompt + completion
    imps = "\n".join(r.get("test_imports") or [])
    return {"plus": sol + "\n\n" + r["test"] + "\n",
            "base": (imps + "\n" if imps else "") + sol + "\n\n" + "\n".join(r["test_list"]) + "\n"}


NUM_EN = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def en_num(t):
    if t is None:
        return None
    t = t.replace("$", "").replace(",", "").rstrip(".")
    try:
        return float(t)
    except ValueError:
        return None


def gsm_extract(out):
    """(strict, flexible): the number after '####'; flexible falls back to the last number in the output."""
    m = re.search(r"####\s*(-?\$?\d[\d,]*(?:\.\d+)?)", out)
    strict = en_num(m.group(1)) if m else None
    if strict is not None:
        return strict, strict
    nums = NUM_EN.findall(out)
    return None, en_num(nums[-1]) if nums else None


def same_num(a, b):
    return a is not None and b is not None and abs(a - b) < 1e-6


# ---------------------------------------------------------------- request building (pure; tokenizer passed in)
def encode_pair(enc, ctx, cont):
    """lm-eval-harness: trailing spaces of the context move to the continuation; the continuation's tokens are the
    whole string's tokens after the context's."""
    n = len(ctx) - len(ctx.rstrip(" "))
    if n:
        ctx, cont = ctx[:-n], ctx[-n:] + cont
    c = enc([ctx])[0]
    w = enc([ctx + cont])[0]
    return c, w[len(c):]


def loglik_req(prefix, ctx_ids, cont_ids, max_len=MAX_LEN):
    """One forward of (prefix + context + continuation)[:-1], left-truncated to max_len; each continuation token is read
    at the position before it."""
    full = (list(prefix) + list(ctx_ids) + list(cont_ids))[-(max_len + 1):]
    ids = full[:-1]
    k = len(cont_ids)
    assert 0 < k <= len(ids), (k, len(ids))
    pos = list(range(len(ids) - k, len(ids)))
    return {"ids": ids, "pos": pos, "tid": [[t] for t in cont_ids]}


def next_req(prefix, ctx_ids, cand_ids, max_len=MAX_LEN):
    """One forward of the context; the next-token log-probs of the candidate ids at the last position."""
    ids = (list(prefix) + list(ctx_ids))[-max_len:]
    return {"ids": ids, "pos": [len(ids) - 1], "tid": [list(cand_ids)]}


def choose(scores):
    return max(range(len(scores)), key=lambda i: scores[i])


# ---------------------------------------------------------------- code execution (child processes)
LOADER = r"""
import resource, sys, os
T = int(sys.argv[1]); MEM = int(sys.argv[2]); TOKEN = sys.argv[3]
for lim, val in ((resource.RLIMIT_AS, MEM), (resource.RLIMIT_CPU, T + 1), (resource.RLIMIT_FSIZE, 16 << 20),
                 (resource.RLIMIT_CORE, 0)):
    try:
        resource.setrlimit(lim, (val, val))
    except Exception:
        pass
try:
    import numpy
except Exception:
    pass
src = open('prog.py').read()
import builtins, shutil, subprocess
for mod, names in ((os, ('kill', 'killpg', 'system', 'putenv', 'remove', 'removedirs', 'rmdir', 'unlink', 'rename',
                         'renames', 'replace', 'truncate', 'fork', 'forkpty', 'setuid', 'chroot', 'chmod', 'chown',
                         'lchown', 'fchmod', 'fchown', 'fchdir', 'chdir')),
                   (shutil, ('rmtree', 'move', 'chown')), (subprocess, ('Popen',)), (builtins, ('exit', 'quit'))):
    for n in names:
        if hasattr(mod, n):
            setattr(mod, n, None)
exec(compile(src, 'prog.py', 'exec'), {'__name__': '__main__'})
sys.stdout.write('\n' + TOKEN + '\n'); sys.stdout.flush()
"""


def run_program(code, timeout):
    """Runs code in `python -I -c LOADER` in a fresh temp dir: stdin closed, environment empty except thread caps,
    limits set inside the child before the program runs (address space, CPU seconds, file size, no core files),
    its own process group killed on timeout. Passes only on exit code 0 with the end token printed after the
    program (a program that calls exit early does not pass). Returns (ok, reason)."""
    d = tempfile.mkdtemp(prefix="ex_")
    token = "END_" + secrets.token_hex(8)
    try:
        with open(os.path.join(d, "prog.py"), "w", encoding="utf-8") as f:
            f.write(code)
        env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        with open(os.path.join(d, "out"), "wb") as fo, open(os.path.join(d, "err"), "wb") as fe:
            p = subprocess.Popen([sys.executable, "-I", "-c", LOADER, str(int(timeout)), str(EXEC_MEM_BYTES), token],
                                 cwd=d, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe, start_new_session=True)
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    p.kill()
                p.wait()
                return False, "timeout"
        out = open(os.path.join(d, "out"), "rb").read()[-4000:].decode("utf-8", "replace")
        err = open(os.path.join(d, "err"), "rb").read()[-600:].decode("utf-8", "replace")
        if rc == 0 and token in out:
            return True, ""
        last = [l for l in err.strip().splitlines() if l.strip()]
        return False, f"rc={rc} " + (last[-1][:200] if last else ("no end token" if rc == 0 else ""))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_programs(jobs, workers=EXEC_WORKERS):
    """jobs: [(code, timeout)] -> [(ok, reason)] in order, run in parallel worker threads (one child each)."""
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda j: run_program(*j), jobs))


def plus_timeout(test):
    return EXEC_TIMEOUT_PLUS if len(test) > PLUS_MANY_CHARS else EXEC_TIMEOUT_BASE


# ---------------------------------------------------------------- summary (pure)
COLS = [("mmlu", "mmlu", "acc"), ("arc_acc", "arc_c", "acc"), ("arc_norm", "arc_c", "acc_norm"),
        ("wino", "winogrande", "acc"), ("hs_acc", "hellaswag", "acc"), ("hs_norm", "hellaswag", "acc_norm"),
        ("he_plus", "humaneval_plus", "pass_plus"), ("mbpp_plus", "mbpp_plus", "pass_plus"),
        ("mbpp_base", "mbpp_plus", "pass_base"), ("gsm8k", "gsm8k", "acc")]


def build_summary(results):
    rows, pairs = {}, {}
    for name in [n for n in MODEL_ORDER if n in results] + [n for n in results if n not in MODEL_ORDER]:
        row = {}
        for col, task, key in COLS:
            t = results[name].get(task) or {}
            if key in t and key in t.get("per_item", {}):
                n = len(t["per_item"][key]["ok"])
                row[col] = {"value": t[key], "n": n, "hw95": wilson_hw(t[key], n)}
        rows[name] = row
    for a, b in PAIRS:
        if a not in results or b not in results:
            continue
        for col, task, key in COLS:
            ta, tb = results[a].get(task) or {}, results[b].get(task) or {}
            if key in ta.get("per_item", {}) and key in tb.get("per_item", {}):
                pairs.setdefault(f"{a}_vs_{b}", {})[col] = paired(ta["per_item"][key], tb["per_item"][key])
    return {"rows": rows, "paired": pairs}


def format_table(summary):
    rows, cols = summary["rows"], [c for c, _, _ in COLS]
    ncol = {c: next((r[c]["n"] for r in rows.values() if c in r), None) for c in cols}

    def cell(r, c):
        if c not in r:
            return "-"
        v = r[c]
        s = f"{100 * v['value']:.1f}±{100 * v['hw95']:.1f}"
        return s + (f"/n{v['n']}" if v["n"] != ncol[c] else "")
    table = [["model"] + cols, ["n"] + [str(ncol[c]) if ncol[c] else "" for c in cols]]
    table += [[name] + [cell(r, c) for c in cols] for name, r in rows.items()]
    w = [max(len(t[i]) for t in table) for i in range(len(table[0]))]
    lines = ["  ".join(x.rjust(w[i]) if i else x.ljust(w[i]) for i, x in enumerate(t)) for t in table]
    lines.insert(2, "-" * len(lines[0]))
    lines += ["", "accuracy or pass@1 in %, ± = 95% Wilson half-width. MMLU 5-shot (" +
              ("all test items" if MMLU_FULL else f"{MMLU_PER_SUBJECT} per subject, seed {MMLU_SEED}") +
              "), ARC-Challenge 0-shot, WinoGrande 5-shot, HellaSwag 0-shot (norm = log-prob per byte), "
              "HumanEval+ and MBPP+ greedy pass@1 (mbpp_base = the original 3 asserts), GSM8K 4-shot greedy "
              "(flexible extract)."]
    for pair, cs in summary["paired"].items():
        for c, p in cs.items():
            lines.append(f"{pair:20} {c:10} delta {p['delta_points']:+5.1f}  only_a {p['only_a_right']:4d}  "
                         f"only_b {p['only_b_right']:4d}  n {p['n']:5d}  McNemar p {p['p_mcnemar']:.4f}"
                         + ("" if p["ids_match"] else "  (ids differ)"))
    return "\n".join(lines)


# ---------------------------------------------------------------- selftest (no torch, transformers or boto3)
def selftest():
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + (f"  {info!r}"[:600] if info != "" and not ok else ""))
        if not ok:
            fails.append(name)
    # MMLU
    dev = [{"question": f" Q{i}? ", "choices": ["w", "x", "y", "z"], "answer": i % 4, "subject": "high_school_physics"}
           for i in range(5)]
    p = mmlu_prompt("high_school_physics", dev, {"question": "What is g?", "choices": ["1", "9.8", "3", "4"], "answer": 1})
    check("mmlu prompt", p.startswith("The following are multiple choice questions (with answers) about high school "
                                      "physics.\n\nQ0?\nA. w\nB. x\nC. y\nD. z\nAnswer: A\n\nQ1?")
          and p.endswith("Answer: D\n\nQ4?\nA. w\nB. x\nC. y\nD. z\nAnswer: A\n\nWhat is g?\nA. 1\nB. 9.8\nC. 3\nD. 4\nAnswer:")
          and p.count("Answer:") == 6, p)
    # GSM8K
    sh = [{"question": "Natalia sold 48 clips. ", "answer": "She sold 48/2 = <<48/2=24>>24.\nTotal <<48+24=72>>72.\n#### 72"}]
    gp = gsm_prompt(sh, " How many? ")
    check("gsm prompt", gp == "Question: Natalia sold 48 clips.\nAnswer: She sold 48/2 = 24.\nTotal 72.\n#### 72\n\n"
          "Question: How many?\nAnswer:", gp)
    outs = [(" 3 + 4 = 7\n#### 7\n\nQuestion: next", 7, (7, 7)), (" It costs $1,250.50 in total.", 1250.5, (None, 1250.5)),
            (" 5 - 8 = -3\n#### -3.", -3, (-3, -3)), (" no number here", 4, (None, None)),
            (" #### $18\nQuestion: x 99", 18, (18, 18))]
    got = [gsm_extract(cut_at_stops(o, GSM_STOPS)) for o, _, _ in outs]
    check("gsm extraction strict and flexible", got == [e for _, _, e in outs], got)
    check("gsm gold parse", en_num(sh[0]["answer"].split("####")[-1].strip()) == 72 and en_num("1,000") == 1000
          and same_num(gsm_extract(" 1,000")[1], 1000.0))
    # HellaSwag
    q, conts, ch, g = hellaswag_item({"activity_label": "Roof shingle removal", "ctx_a": "A man is sitting on a roof.",
                                      "ctx_b": "he", "endings": ["is using wrap [title] to wrap skis.", "rips  tiles.",
                                                                 "holds a cube.", "starts pulling up roofing."],
                                      "label": "3"})
    check("hellaswag preprocessing", q == "Roof shingle removal: A man is sitting on a roof. He"
          and ch[0] == "is using wrap. to wrap skis." and ch[1] == "rips tiles." and conts[3] == " starts pulling up roofing."
          and g == 3, (q, ch))
    # ARC
    q, conts, ch, g = arc_item({"question": "Which?", "choices": {"text": ["a b", "c"], "label": ["1", "2"]}, "answerKey": "2"})
    check("arc item", q == "Question: Which?\nAnswer:" and conts == [" a b", " c"] and g == 1)
    # WinoGrande
    tr = [{"sentence": "Sarah was better than Maria so _ got the easy cases.", "option1": "Sarah", "option2": "Maria",
           "answer": "2"}]
    ctxs, cont, g = winogrande_item(tr, {"sentence": "The cup fit in the box because _ was small.", "option1": "the cup",
                                         "option2": "the box", "answer": "1"})
    check("winogrande partial scoring", ctxs == ["Sarah was better than Maria so Maria got the easy cases.\n\nThe cup fit "
                                                 "in the box because the cup", "Sarah was better than Maria so Maria got "
                                                 "the easy cases.\n\nThe cup fit in the box because the box"]
          and cont == " was small." and g == 0, (ctxs, cont))
    # request building with a character tokenizer
    enc = lambda texts: [[ord(c) for c in t] for t in texts]
    c, k = encode_pair(enc, "Answer: ", "A")
    check("encode_pair moves trailing space", c == enc(["Answer:"])[0] and k == enc([" A"])[0])
    r = loglik_req([1], enc(["abcdef"])[0], enc(["XY"])[0], max_len=5)
    check("loglik request truncation and positions", r["ids"] == enc(["cdefX"])[0]
          and r["pos"] == [3, 4] and r["tid"] == [[ord("X")], [ord("Y")]], r)
    r = loglik_req([1], enc(["ab"])[0], enc(["C"])[0])
    check("loglik request keeps prefix", r["ids"] == [1, 97, 98] and r["pos"] == [2] and r["tid"] == [[67]], r)
    r = next_req([1], enc(["abc"])[0], [10, 11, 12, 13], max_len=2)
    check("next-token request", r["ids"] == [98, 99] and r["pos"] == [1] and r["tid"] == [[10, 11, 12, 13]], r)
    # stop cutter
    comp = "    return x + 1\n\n\ndef helper():\n    pass\nprint(f(1))"
    check("stop cutter code", cut_at_stops(comp, CODE_STOPS) == "    return x + 1\n\n")
    check("stop cutter keeps nested def", cut_at_stops("    def inner():\n        return 1\n    return inner()\n```",
                                                       CODE_STOPS) == "    def inner():\n        return 1\n    return inner()")
    check("stop cutter none", cut_at_stops("abc", CODE_STOPS) == "abc")
    # MBPP header and prompt
    code6 = ("\ndef is_Power_Of_Two(x: int): \n    return x > 0 and (x & (x - 1)) == 0\n"
             "def differ_At_One_Bit_Pos(a: int,b: int) -> bool:\n    return is_Power_Of_Two(a ^ b)\n")
    name, header, imps = mbpp_entry(code6, ["assert differ_At_One_Bit_Pos(13,9) == True"])
    check("mbpp entry with a helper", name == "differ_At_One_Bit_Pos" and header ==
          "def differ_At_One_Bit_Pos(a: int, b: int) -> bool:" and imps == [], (name, header))
    row2 = {"code": "\nimport heapq as hq\ndef heap_queue_largest(nums: list,n: int) -> list:\n  return hq.nlargest(n, nums)\n",
            "prompt": "Write a function to find the n largest integers\nfrom a list.",
            "test_list": ["assert heap_queue_largest([25, 35], 1)==[35]", "assert heap_queue_largest([1], 1)==[1]"],
            "test_imports": [], "test": "assert heap_queue_largest([3, 1, 2], 2) == [3, 2]\n"}
    mp, ep = mbpp_prompt(row2)
    check("mbpp prompt", mp == "# Write a function to find the n largest integers from a list.\n# Example: assert "
          "heap_queue_largest([25, 35], 1)==[35]\nimport heapq as hq\ndef heap_queue_largest(nums: list, n: int) -> list:\n"
          and ep == "heap_queue_largest", mp)
    check("mbpp header with defaults", mbpp_entry("def f(a, b=2, *c, d=None, **e):\n    return a\n", ["assert f(1)==1"])[1]
          == "def f(a, b=2, *c, d=None, **e):")
    # sandbox: real child processes
    he = {"prompt": "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n", "entry_point": "add",
          "test": "def check(candidate):\n    for a, b in [(1, 2), (5, -5), (10**6, 1)]:\n        assert candidate(a, b) == a + b\n"}
    jobs = [(he_programs(he, "    return a + b\n")["plus"], 5), (he_programs(he, "    return a - b\n")["plus"], 5),
            (he_programs(he, "    while True:\n        pass\n")["plus"], 2),
            (he_programs(he, "    return a + b\nexit(0)\n")["plus"], 5)]
    progs = mbpp_programs(row2, mp, "  return sorted(nums, reverse=True)[:n]\n")
    jobs += [(progs["plus"], 5), (progs["base"], 5),
             (mbpp_programs(row2, mp, "  return nums[:n]\n")["base"], 5)]
    t0 = time.time()
    got = run_programs(jobs, workers=4)
    oks = [o for o, _ in got]
    check("sandbox correct / wrong / infinite loop / early exit / mbpp plus, base, wrong",
          oks == [True, False, False, False, True, True, False], got)
    check("sandbox timeout reason and speed", got[2][1] == "timeout" and time.time() - t0 < 12, (got[2], time.time() - t0))
    check("sandbox reports the error", "AssertionError" in got[1][1], got[1])
    # summary
    rng = random.Random(1)

    def fake(acc):
        res = {}
        for col, task, key in COLS:
            n = {"mmlu": 5700, "arc_c": 1172, "winogrande": 1267, "hellaswag": 10042, "humaneval_plus": 164,
                 "mbpp_plus": 378, "gsm8k": 1319}[task]
            ok = [int(rng.random() < acc) for _ in range(n)]
            t = res.setdefault(task, {"per_item": {}})
            t[key] = sum(ok) / n
            t["per_item"][key] = {"ids": list(range(n)), "ok": ok}
        return res
    fr = {"qwen_base": fake(0.55), "gold": fake(0.45), "control": fake(0.44)}
    del fr["control"]["gsm8k"]
    sm = build_summary(fr)
    t = format_table(sm)
    print(t)
    check("table rows, columns, n and ±", all(x in t for x in ("qwen_base", "gold", "control", "he_plus", "mbpp_base",
                                                               "10042", "±")) and list(sm["rows"]) == MODEL_ORDER)
    check("paired pairs", sorted(sm["paired"]) == ["control_vs_qwen_base", "gold_vs_control", "gold_vs_qwen_base"]
          and "gsm8k" not in sm["paired"]["gold_vs_control"] and "gsm8k" in sm["paired"]["gold_vs_qwen_base"])
    a, b = fr["gold"]["mmlu"]["per_item"]["acc"]["ok"], fr["control"]["mmlu"]["per_item"]["acc"]["ok"]
    pg = sm["paired"]["gold_vs_control"]["mmlu"]
    check("paired counts", pg["only_a_right"] == sum(x and not y for x, y in zip(a, b))
          and pg["only_b_right"] == sum(y and not x for x, y in zip(a, b)) and pg["ids_match"])
    check("summary is JSON", bool(json.dumps(sm)))
    print("SELFTEST", "FAIL " + ", ".join(fails) if fails else "PASS")
    return 1 if fails else 0


if SELFTEST:
    sys.exit(selftest())

# ---------------------------------------------------------------- GPU run (heavy imports only here)
sys.argv = sys.argv[:1]
sys.path.insert(0, ROOT)
for _l in open(f"{ROOT}/hub.env"):
    if _l.startswith("HF_TOKEN="):
        os.environ["HF_TOKEN"] = _l.strip().split("=", 1)[1]
del _l
try:
    import cpt_eval  # noqa: F401  (bench_final imports it; this script does not use it)
except ImportError:
    import types
    sys.modules["cpt_eval"] = types.ModuleType("cpt_eval")
import bench as B
import bench_final as F
import torch
from transformers import StoppingCriteria, StoppingCriteriaList

log = B.log
os.makedirs(RES, exist_ok=True)
for _src, _key in CKPT_KEYS.items():
    assert F.ckpt_key(_src) == _key, ("bench_final points at another checkpoint; unset BENCH_STEP_*", F.ckpt_key(_src))


def card_budget():
    gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    return max(4000, int(TOKENS_PER_BATCH_40GB * gb / 40))


BUDGET = None


# ---------------------------------------------------------------- data
def load_split(repo, config, split):
    from datasets import load_dataset
    try:
        return load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
    except Exception as e:  # script-based repos: read the hub's parquet conversion instead
        log("load_dataset failed for", repo, config, split, repr(e)[:200], "; trying the parquet conversion")
        path = f"hf://datasets/{repo}@refs%2Fconvert%2Fparquet/{config or 'default'}/{split}/*.parquet"
        return load_dataset("parquet", data_files={split: path}, split=split)


def build_data():
    d, meta = {}, {"built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    mt, md = load_split("cais/mmlu", "all", "test"), load_split("cais/mmlu", "all", "dev")
    d["mmlu"] = [{"id": i, "subject": r["subject"], "question": r["question"], "choices": r["choices"],
                  "answer": r["answer"]} for i, r in enumerate(mt)]
    d["mmlu_dev"] = [{"subject": r["subject"], "question": r["question"], "choices": r["choices"], "answer": r["answer"]}
                     for r in md]
    gtr, gte = load_split("openai/gsm8k", "main", "train"), load_split("openai/gsm8k", "main", "test")
    pick = random.Random(FEWSHOT_SEED).sample(range(len(gtr)), 4)
    d["gsm_shots"] = [{"i": i, "question": gtr[i]["question"], "answer": gtr[i]["answer"]} for i in pick]
    d["gsm"] = [{"id": i, "question": r["question"], "gold": r["answer"].split("####")[-1].strip()} for i, r in enumerate(gte)]
    hs = load_split("Rowan/hellaswag", None, "validation")
    d["hellaswag"] = [{"id": i, **{k: r[k] for k in ("activity_label", "ctx_a", "ctx_b", "endings", "label")}}
                      for i, r in enumerate(hs)]
    arc = load_split("allenai/ai2_arc", "ARC-Challenge", "test")
    d["arc_c"] = [{"id": r["id"], "question": r["question"], "choices": r["choices"], "answerKey": r["answerKey"]} for r in arc]
    wtr, wva = load_split("allenai/winogrande", "winogrande_xl", "train"), load_split("allenai/winogrande", "winogrande_xl", "validation")
    rng = random.Random(FEWSHOT_SEED)
    keys = ("sentence", "option1", "option2", "answer")
    d["winogrande"] = [{"id": i, **{k: r[k] for k in keys},
                        "shots": [{k: wtr[j][k] for k in keys} for j in rng.sample(range(len(wtr)), 5)]}
                       for i, r in enumerate(wva)]
    he = load_split("evalplus/humanevalplus", None, "test")
    d["humaneval_plus"] = [{"id": r["task_id"], **{k: r[k] for k in ("prompt", "entry_point", "test")}} for r in he]
    mb = load_split("evalplus/mbppplus", None, "test")
    d["mbpp_plus"] = [{"id": r["task_id"], **{k: r[k] for k in ("code", "prompt", "test_imports", "test_list", "test")}}
                      for r in mb]
    meta["n"] = {k: len(v) for k, v in d.items()}
    meta["sources"] = {"mmlu": "cais/mmlu all test (shots: dev, same subject, first 5)",
                       "gsm8k": "openai/gsm8k main test (shots: 4 from train, seed 1234)",
                       "hellaswag": "Rowan/hellaswag validation", "arc_c": "allenai/ai2_arc ARC-Challenge test",
                       "winogrande": "allenai/winogrande winogrande_xl validation (shots: 5 from train per item, seed 1234)",
                       "humaneval_plus": "evalplus/humanevalplus test", "mbpp_plus": "evalplus/mbppplus test"}
    d["meta"] = meta
    log("data built", meta["n"])
    return d


def get_data():
    if not os.path.exists(DATA_PATH):
        json.dump(build_data(), open(DATA_PATH + ".tmp", "w"), ensure_ascii=False); os.replace(DATA_PATH + ".tmp", DATA_PATH)
    d = json.load(open(DATA_PATH))
    assert len(d["gsm_shots"]) == 4 and all(len(r["shots"]) == 5 for r in d["winogrande"][:5])
    return d


def mmlu_items(data):
    if MMLU_FULL:
        return data["mmlu"]
    by = {}
    for r in data["mmlu"]:
        by.setdefault(r["subject"], []).append(r)
    rng = random.Random(MMLU_SEED)
    out = []
    for s in sorted(by):
        out += rng.sample(by[s], min(MMLU_PER_SUBJECT, len(by[s])))
    return sorted(out, key=lambda r: r["id"])


# ---------------------------------------------------------------- model access
class Tok:
    """Plain encoding without special tokens, plus the tokenizer's own leading special tokens (BOS if it adds one)."""
    def __init__(self, tok):
        self.tok = tok
        a = tok("hello world")["input_ids"]
        b = tok("hello world", add_special_tokens=False)["input_ids"]
        k = next((i for i in range(len(a) - len(b) + 1) if a[i:i + len(b)] == b), 0)
        self.prefix = a[:k]
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    def enc(self, texts):
        out = []
        for i in range(0, len(texts), 2000):
            out += self.tok(texts[i:i + 2000], add_special_tokens=False)["input_ids"]
        return out


def hidden(m, ids, am):
    out = m.model(input_ids=ids, attention_mask=am, use_cache=False)
    return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]


@torch.no_grad()
def forward_batch(m, reqs, pad):
    """Right-padded batch (real tokens start at position 0, so padding never touches them); log-probs read only at the
    requested positions, the lm_head applied in chunks."""
    T = max(len(r["ids"]) for r in reqs)
    ids = torch.full((len(reqs), T), pad, dtype=torch.long)
    am = torch.zeros((len(reqs), T), dtype=torch.long)
    rows, pos, tid, owner = [], [], [], []
    K = max(len(t) for r in reqs for t in r["tid"])
    for i, r in enumerate(reqs):
        ids[i, :len(r["ids"])] = torch.tensor(r["ids"]); am[i, :len(r["ids"])] = 1
        for p, t in zip(r["pos"], r["tid"]):
            rows.append(i); pos.append(p); tid.append(list(t) + [t[0]] * (K - len(t))); owner.append(i)
    h = hidden(m, ids.cuda(), am.cuda())
    head = m.get_output_embeddings()
    rows_t, pos_t, tid_t = torch.tensor(rows, device="cuda"), torch.tensor(pos, device="cuda"), torch.tensor(tid, device="cuda")
    vals = []
    for s in range(0, len(rows), LM_HEAD_CHUNK):
        hs = h[rows_t[s:s + LM_HEAD_CHUNK], pos_t[s:s + LM_HEAD_CHUNK]]
        lp = head(hs).float().log_softmax(-1)
        if not torch.isfinite(lp).all():
            raise RuntimeError("non-finite log-probs")
        vals.append(lp.gather(1, tid_t[s:s + LM_HEAD_CHUNK]).cpu())
    vals = torch.cat(vals).tolist()
    out = [[] for _ in reqs]
    for o, v in zip(owner, vals):
        out[o].append(v)
    return [[v[:len(t)] for v, t in zip(out[i], r["tid"])] for i, r in enumerate(reqs)]


def run_requests(m, T, reqs, what):
    """Requests sorted by length (longest first), batches filled up to the token budget; OOM halves the budget."""
    global BUDGET
    out = [None] * len(reqs)
    order = sorted(range(len(reqs)), key=lambda i: -len(reqs[i]["ids"]))
    i, t0, ntok, nb, last = 0, time.time(), 0, 0, time.time()
    while i < len(order):
        L = len(reqs[order[i]]["ids"])
        b = order[i:i + max(1, BUDGET // L)]
        try:
            res = forward_batch(m, [reqs[j] for j in b], T.pad)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(b) == 1:
                raise
            BUDGET = max(L, BUDGET // 2)
            log(f"  OOM in {what}; token budget -> {BUDGET}")
            continue
        for j, r in zip(b, res):
            out[j] = r
        i += len(b); nb += 1; ntok += sum(len(reqs[j]["ids"]) for j in b)
        if time.time() - last > 60:
            log(f"  {what}: {i}/{len(reqs)} requests, {ntok / (time.time() - t0):.0f} tok/s"); last = time.time()
    return out, {"tokens": ntok, "batches": nb, "tok_per_s": round(ntok / max(1e-9, time.time() - t0))}


@torch.no_grad()
def sanity(m, T):
    """The batched right-padded hidden-state path must match a plain unpadded forward's logits."""
    a, b = T.enc(["The quick brown fox jumps over the lazy dog because it wants to reach the river before dark.",
                  "def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n" * 3])
    a = T.prefix + a
    ref = m(input_ids=torch.tensor([a], device="cuda")).logits[0].float().log_softmax(-1)
    want = [ref[p, a[p + 1]].item() for p in range(len(a) - 1)]
    req = {"ids": a[:-1], "pos": list(range(len(a) - 1)), "tid": [[t] for t in a[1:]]}
    other = {"ids": T.prefix + b, "pos": [0], "tid": [[0]]}
    got = [v[0] for v in forward_batch(m, [other, req], T.pad)[1]]
    diff = max(abs(x - y) for x, y in zip(want, got))
    log("  sanity: max |log-prob diff| padded batch vs plain forward", round(diff, 4))
    if diff > 0.75:   # bf16 batch noise reaches ~0.2 per token; a wrong position gives several nats
        raise RuntimeError(f"scoring path disagrees with the plain forward by {diff:.3f}")
    return {"max_abs_diff": diff, "n": len(want)}


class StopText(StoppingCriteria):
    """Per-row stop once the generated tail holds a stop string (only new tokens are decoded)."""
    def __init__(self, tok, L, stops):
        self.tok, self.L, self.stops = tok, L, stops

    def __call__(self, input_ids, scores, **kw):
        g = input_ids[:, self.L:]
        if g.shape[1] == 0:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        texts = self.tok.batch_decode(g[:, -16:], skip_special_tokens=True)
        return torch.tensor([any(s in t for s in self.stops) for t in texts], dtype=torch.bool, device=input_ids.device)


@torch.no_grad()
def generate(m, T, prompts, max_new, stops, what):
    """Greedy, left-padded, rows sorted by length, batch size from the token budget, cut at the first stop string."""
    enc = [(T.prefix + x)[-(MAX_LEN - max_new):] for x in T.enc(prompts)]
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(enc[i]))
    i, cap, t0 = 0, GEN_MAX_ROWS, time.time()
    while i < len(order):
        L = len(enc[order[i]])
        b = order[i:i + max(1, min(cap, BUDGET // (L + max_new)))]
        ids = torch.full((len(b), L), T.pad, dtype=torch.long)
        am = torch.zeros((len(b), L), dtype=torch.long)
        for k, j in enumerate(b):
            ids[k, L - len(enc[j]):] = torch.tensor(enc[j]); am[k, L - len(enc[j]):] = 1
        try:
            g = m.generate(input_ids=ids.cuda(), attention_mask=am.cuda(), max_new_tokens=max_new, do_sample=False,
                           temperature=None, top_p=None, top_k=None, pad_token_id=T.pad,
                           stopping_criteria=StoppingCriteriaList([StopText(T.tok, L, stops)]))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(b) == 1:
                raise
            cap = max(1, len(b) // 2)
            log(f"  OOM in {what}; rows -> {cap}")
            continue
        for k, j in enumerate(b):
            out[j] = cut_at_stops(T.tok.decode(g[k, L:], skip_special_tokens=True), stops)
        i += len(b)
        log(f"  {what}: {i}/{len(prompts)} generated, {time.time() - t0:.0f}s")
    return out


# ---------------------------------------------------------------- tasks
def task_mmlu(m, T, data):
    items = mmlu_items(data)
    dev = {}
    for r in data["mmlu_dev"]:
        dev.setdefault(r["subject"], []).append(r)
    ctx = [mmlu_prompt(r["subject"], dev[r["subject"]][:5], r) for r in items]
    tail = "D. x\nAnswer:"
    tail_ids = T.enc([tail])[0]
    letters = []
    for l in "ABCD":
        w = T.enc([tail + " " + l])[0]
        letters.append(w[len(tail_ids):] if w[:len(tail_ids)] == tail_ids else w)
    single = all(len(x) == 1 for x in letters)
    cids = T.enc(ctx)
    if single:
        reqs = [next_req(T.prefix, c, [x[0] for x in letters]) for c in cids]
        out, st = run_requests(m, T, reqs, "mmlu")
        scores = [o[0] for o in out]
    else:
        reqs = []
        for c in ctx:
            for l in "ABCD":
                ci, ki = encode_pair(T.enc, c, " " + l)
                reqs.append(loglik_req(T.prefix, ci, ki))
        out, st = run_requests(m, T, reqs, "mmlu")
        sums = [sum(v[0] for v in o) for o in out]
        scores = [sums[4 * k:4 * k + 4] for k in range(len(items))]
    ok = [int(choose(s) == r["answer"]) for s, r in zip(scores, items)]
    per = {}
    for r, o in zip(items, ok):
        p = per.setdefault(r["subject"], [0, 0]); p[0] += o; p[1] += 1
    return dict(acc=sum(ok) / len(ok), n=len(ok), shots=5, scoring="next_token" if single else "continuation",
                truncated=sum(len(T.prefix) + len(c) > MAX_LEN for c in cids), stats=st,
                per_subject={k: v[0] / v[1] for k, v in sorted(per.items())},
                per_item={"acc": {"ids": [r["id"] for r in items], "ok": ok}})


def multichoice(m, T, items, what):
    """items: [(id, [contexts], [continuations], [choice texts for the byte norm], gold)]; one request per choice."""
    reqs, spans = [], []
    for _, ctxs, conts, _, _ in items:
        s = len(reqs)
        for c, k in zip(ctxs, conts):
            ci, ki = encode_pair(T.enc, c, k)
            reqs.append(loglik_req(T.prefix, ci, ki))
        spans.append((s, len(reqs)))
    out, st = run_requests(m, T, reqs, what)
    lls = [sum(v[0] for v in o) for o in out]
    acc, accn = [], []
    for (s, e), (_, _, _, texts, g) in zip(spans, items):
        ll = lls[s:e]
        acc.append(int(choose(ll) == g))
        accn.append(int(choose([x / max(1, len(t.encode("utf-8"))) for x, t in zip(ll, texts)]) == g))
    ids = [it[0] for it in items]
    return acc, accn, ids, st


def task_arc(m, T, data):
    items = []
    for r in data["arc_c"]:
        q, conts, ch, g = arc_item(r)
        items.append((r["id"], [q] * len(conts), conts, ch, g))
    acc, accn, ids, st = multichoice(m, T, items, "arc_c")
    return dict(acc=sum(acc) / len(acc), acc_norm=sum(accn) / len(accn), n=len(acc), shots=0, note="0-shot", stats=st,
                per_item={"acc": {"ids": ids, "ok": acc}, "acc_norm": {"ids": ids, "ok": accn}})


def task_hellaswag(m, T, data):
    items = []
    for r in data["hellaswag"]:
        q, conts, ch, g = hellaswag_item(r)
        items.append((r["id"], [q] * len(conts), conts, ch, g))
    acc, accn, ids, st = multichoice(m, T, items, "hellaswag")
    return dict(acc=sum(acc) / len(acc), acc_norm=sum(accn) / len(accn), n=len(acc), shots=0, note="0-shot",
                acc_norm_rule="log-prob / UTF-8 byte length of the ending", stats=st,
                per_item={"acc": {"ids": ids, "ok": acc}, "acc_norm": {"ids": ids, "ok": accn}})


def task_winogrande(m, T, data):
    items = []
    for r in data["winogrande"]:
        ctxs, cont, g = winogrande_item(r["shots"], r)
        items.append((r["id"], ctxs, [cont, cont], [cont, cont], g))
    acc, _, ids, st = multichoice(m, T, items, "winogrande")
    return dict(acc=sum(acc) / len(acc), n=len(acc), shots=5, form="partial scoring", stats=st,
                per_item={"acc": {"ids": ids, "ok": acc}})


def task_gsm8k(m, T, data):
    outs = generate(m, T, [gsm_prompt(data["gsm_shots"], r["question"]) for r in data["gsm"]], GSM_MAXNEW, GSM_STOPS, "gsm8k")
    ok, strict = [], []
    for o, r in zip(outs, data["gsm"]):
        s, f = gsm_extract(o)
        g = en_num(r["gold"])
        ok.append(int(same_num(f, g))); strict.append(int(same_num(s, g)))
    ids = [r["id"] for r in data["gsm"]]
    return dict(acc=sum(ok) / len(ok), acc_strict=sum(strict) / len(strict), n=len(ok), shots=4,
                shot_train_ids=[s["i"] for s in data["gsm_shots"]], extract="'####' number, else the last number",
                per_item={"acc": {"ids": ids, "ok": ok}, "acc_strict": {"ids": ids, "ok": strict}},
                samples=[{"gold": r["gold"], "pred": o[:300]} for r, o in zip(data["gsm"][:4], outs[:4])])


def task_humaneval(m, T, data):
    rows = data["humaneval_plus"]
    comps = generate(m, T, [r["prompt"] for r in rows], CODE_MAXNEW, CODE_STOPS, "humaneval_plus")
    t1 = time.time()
    res = run_programs([(he_programs(r, c)["plus"], plus_timeout(r["test"])) for r, c in zip(rows, comps)])
    ok = [int(o) for o, _ in res]
    ids = [r["id"] for r in rows]
    return dict(pass_plus=sum(ok) / len(ok), n=len(ok), exec_seconds=round(time.time() - t1),
                note="the dataset's test merges base and plus inputs, so only the plus pass@1 is reported",
                per_item={"pass_plus": {"ids": ids, "ok": ok}},
                failures=[{"id": i, "reason": why, "completion": c[:300]} for i, c, (o, why) in zip(ids, comps, res) if not o])


def task_mbpp(m, T, data):
    rows = data["mbpp_plus"]
    prompts = [mbpp_prompt(r)[0] for r in rows]
    comps = generate(m, T, prompts, CODE_MAXNEW, CODE_STOPS, "mbpp_plus")
    t1 = time.time()
    progs = [mbpp_programs(r, p, c) for r, p, c in zip(rows, prompts, comps)]
    res = run_programs([(pg["plus"], plus_timeout(r["test"])) for r, pg in zip(rows, progs)]
                       + [(pg["base"], EXEC_TIMEOUT_BASE) for pg in progs])
    plus, base = [int(o) for o, _ in res[:len(rows)]], [int(o) for o, _ in res[len(rows):]]
    ids = [r["id"] for r in rows]
    return dict(pass_plus=sum(plus) / len(plus), pass_base=sum(base) / len(base), n=len(plus),
                exec_seconds=round(time.time() - t1), prompt_form="comment with task and first assert, reference imports, "
                "entry-point def line from the reference code", sample_prompt=prompts[0],
                per_item={"pass_plus": {"ids": ids, "ok": plus}, "pass_base": {"ids": ids, "ok": base}},
                failures=[{"id": i, "reason": why, "base_pass": bool(b), "completion": c[:300]}
                          for i, c, (o, why), b in zip(ids, comps, res[:len(rows)], base) if not o])


def task_cfg(task):
    """A stored task is reused only when its settings match these."""
    c = {"version": 1, "max_len": MAX_LEN}
    if task == "mmlu":
        c.update(mode="full" if MMLU_FULL else f"subset{MMLU_PER_SUBJECT}_seed{MMLU_SEED}", shots=5)
    if task in ("gsm8k", "winogrande"):
        c.update(fewshot_seed=FEWSHOT_SEED)
    if task in ("humaneval_plus", "mbpp_plus", "gsm8k"):
        c.update(max_new=CODE_MAXNEW if task != "gsm8k" else GSM_MAXNEW)
    return c


# ---------------------------------------------------------------- run
def load(name):
    t0 = time.time()
    if name == "qwen_base":
        row = next(x for x in B.MODELS if x[3] == QWEN_REPO)
        m, tok, how = B.load(row[3], row[4], torch.bfloat16)
        info = {"repo": row[3], "revision": row[4], "loader": how}
    else:
        m, tok, info = F.load_model(name, "ckpt", (name,), (1.0,))
        m = m.to(torch.bfloat16)
    m.eval()
    info["load_seconds"] = round(time.time() - t0)
    return m, tok, info


def spec_of(name):
    return {"name": name, "source": f"{QWEN_REPO} (revision pinned in bench.py)" if name == "qwen_base" else CKPT_KEYS[name],
            "tokenizer": "own" if name == "qwen_base" else "ufakzeka-2 65,536-token tokenizer (step2 warmup_b start)"}


def result_for(name):
    path, key = f"{RES}/{name}.json", OUT_PREFIX + f"{name}.json"
    res = json.load(open(path)) if os.path.exists(path) else None
    if F.exists(key):
        F.fetch(key, path + ".store", force=True)
        rb = json.load(open(path + ".store"))
        if res is None:
            res = rb
        else:
            for t in TASKS:
                if t in rb and t not in res:
                    res[t] = rb[t]
    if res is not None and res.get("spec") != spec_of(name):
        raise SystemExit(f"{key} was made with another spec ({res.get('spec')}); move it away first")
    return res or {"name": name, "spec": spec_of(name), "errors": {}}


def main():
    global BUDGET
    data = get_data()
    cap = torch.cuda.get_device_capability()
    if cap[0] < 8:
        log("bf16 needs compute capability 8+; got", cap, torch.cuda.get_device_name()); sys.exit(2)
    gpu = torch.cuda.get_device_name()
    BUDGET = card_budget()
    log("EN bench start", gpu, "token budget", BUDGET, "mmlu", "full" if MMLU_FULL else "subset", "data", data["meta"]["n"])
    results = {}
    for name in MODEL_ORDER:
        res = result_for(name)
        path, key = f"{RES}/{name}.json", OUT_PREFIX + f"{name}.json"
        todo = [t for t in TASKS if (res.get(t) or {}).get("cfg") != task_cfg(t)]
        if not todo:
            res["done"] = not res.get("errors"); results[name] = res
            log(name, "all tasks on the object store; skipped"); continue
        res["errors"], res["done"] = {}, False

        def save():
            json.dump(res, open(path + ".tmp", "w"), ensure_ascii=False, indent=1); os.replace(path + ".tmp", path)
            F.put(path, key)
        t0 = time.time()
        try:
            m, tok, how = load(name)
            T = Tok(tok)
            res.update(gpu=gpu, load=how, torch=torch.__version__, dtype="torch.bfloat16", **B.param_info(m))
            res["sanity"] = sanity(m, T)
            res["tokenizer_prefix"] = T.prefix
            save()
        except Exception:
            res["errors"]["load"] = traceback.format_exc()[-2000:]; save()
            log(name, "LOAD FAILED", res["errors"]["load"][-400:]); results[name] = res
            gc.collect(); torch.cuda.empty_cache(); continue
        log(name, "loaded", f"{time.time() - t0:.0f}s", "todo", todo)
        fns = {"mmlu": task_mmlu, "arc_c": task_arc, "winogrande": task_winogrande, "hellaswag": task_hellaswag,
               "humaneval_plus": task_humaneval, "mbpp_plus": task_mbpp, "gsm8k": task_gsm8k}
        for t in TASKS:
            if t not in todo:
                continue
            t1 = time.time(); torch.cuda.reset_peak_memory_stats()
            try:
                r = fns[t](m, T, data)
                r.update(cfg=task_cfg(t), seconds=round(time.time() - t1),
                         peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
                res[t] = r
            except Exception:
                res["errors"][t] = traceback.format_exc()[-2000:]
                torch.cuda.empty_cache()
            save()
            r = res.get(t) if t not in res["errors"] else None
            log(name, t, {k: v for k, v in r.items() if k not in ("per_item", "per_subject", "failures", "samples",
                                                                   "sample_prompt")}
                if r else "ERROR " + res["errors"][t][-300:], round(time.time() - t0))
        res["seconds"] = res.get("seconds", 0) + round(time.time() - t0)
        res["done"] = not res["errors"] and all((res.get(t) or {}).get("cfg") == task_cfg(t) for t in TASKS); save()
        log(name, "result on the object store", key, "done" if res["done"] else "WITH ERRORS")
        results[name] = res
        del m, tok, T; gc.collect(); torch.cuda.empty_cache()
    sm = build_summary(results)
    table = format_table(sm)
    sm["table"] = table.split("\n")
    sm.update(models={n: spec_of(n) for n in MODEL_ORDER}, data=data["meta"], mmlu_full=MMLU_FULL,
              done={n: bool(r.get("done")) for n, r in results.items()},
              errors={n: list(r.get("errors", {})) for n, r in results.items()})
    for f, body in (("summary.json", json.dumps(sm, ensure_ascii=False, indent=1)), ("summary.txt", table + "\n")):
        open(f"{RES}/{f}", "w").write(body); F.put(f"{RES}/{f}", OUT_PREFIX + f)
    if os.path.exists(f"{ROOT}/run_en.log"):
        F.put(f"{ROOT}/run_en.log", OUT_PREFIX + "run_en.log")
    print(table, flush=True)
    log("EN BENCH DONE" if all(sm["done"].values()) and len(results) == len(MODEL_ORDER) else "EN BENCH ENDED WITH GAPS")


if __name__ == "__main__":
    main()
