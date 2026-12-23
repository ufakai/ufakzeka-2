# Final base-model comparison for Step 3: the control tail, the gold branch and two linear soups of them, on full
# Turkish sets as plain few-shot completions (the fair form for a base model; no chat template), plus bits per byte
# on the Step 2 evaluation documents with the trainer's own code. Runs in a GPU machine at /workspace/bench next
# to bench.py (Step 1 helpers) and cpt_eval.py (ufakzeka2/train/cpt_eval.py). Each model's JSON is rewritten and
# copied to the object store after every task; a model whose object-store JSON says done is skipped.
#   python bench_final.py               run
#   python bench_final.py --selftest    pure-Python checks: soup arithmetic, unseen-maths prompt and scoring,
#                                       McNemar, interval, table (no torch, transformers or boto3 needed)
# Rehearsal on earlier checkpoints (results go under a rehearsal prefix, never under the final one):
#   BENCH_STEP_CONTROL=31500 BENCH_STEP_GOLD=31500 python bench_final.py
import os, sys, json, re, time, gc, math, random, traceback, ast

SELFTEST = "--selftest" in sys.argv
sys.argv = sys.argv[:1]
ROOT = "/workspace/bench"
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- what is compared (one edit per step or weight)
RUNS = {"control": "ufakzeka-2/step3/cpt_lr4e5/", "gold": "ufakzeka-2/step3/cpt_gold_v1/"}
FINAL_STEP = 33378
STEPS = {s: int(re.sub(r"\D", "", os.environ.get(f"BENCH_STEP_{s.upper()}", "")) or FINAL_STEP) for s in RUNS}
MODELS = [  # (name, kind, sources, weights)
    ("control", "ckpt", ("control",), (1.0,)),
    ("gold", "ckpt", ("gold",), (1.0,)),
    ("soup70", "soup", ("gold", "control"), (0.7, 0.3)),
    ("soup50", "soup", ("gold", "control"), (0.5, 0.5)),
]
PAIRS = [("gold", "control"), ("soup70", "control"), ("soup50", "control")]
START_PREFIX = "ufakzeka-2/step2/tokenizer/warmup_b/final/"
EVAL_PREFIX = "ufakzeka-2/step2/tokenizer/eval/"          # {tr,en,math,code}.jsonl, the trainer's EVAL line
UNSEEN_KEY = "ufakzeka-2/step5/eval/maths_unseen_v1/problems.jsonl"
OUT_BASE = "ufakzeka-2/step3/bench_final/"
DATA_KEY = OUT_BASE + "data_final_v1.json"                # items shared by every model and session
TAG = "" if all(v == FINAL_STEP for v in STEPS.values()) else f"rehearsal-c{STEPS['control']}-g{STEPS['gold']}"
OUT_PREFIX = OUT_BASE + (f"{TAG}/" if TAG else "")
RES = f"{ROOT}/results_final" + (f"/{TAG}" if TAG else "")
BS = {"gsm_fs": 32, "maths_unseen": 32, "qa_fs": 16}      # 40 GB card; bench.generate halves on OOM
MAXNEW = {"gsm_fs": 256, "maths_unseen": 384, "qa_fs": 48}
N_UNANS = 300
TASKS = ("bpb", "mmlu", "gsm_fs", "maths_unseen", "qa_fs")
# accuracy metrics with per-item correctness: (column, task, key in the task result and in its per_item)
ACC = [("mmlu", "mmlu", "acc"), ("gsm_fs", "gsm_fs", "acc"), ("maths_unseen", "maths_unseen", "acc"),
       ("qa_em", "qa_fs", "em"), ("qa_unans", "qa_fs", "unans_metinde_yok")]
TR_MEAN = [("mmlu", "acc"), ("gsm_fs", "acc"), ("maths_unseen", "acc"), ("qa_fs", "f1")]


def ckpt_key(src):
    return f"{RUNS[src]}ckpt/step-{STEPS[src]:09d}/model.pt"


def spec_of(name, kind, sources, weights):
    return {"name": name, "kind": kind, "sources": list(sources), "weights": list(weights),
            "keys": [ckpt_key(s) for s in sources], "start": START_PREFIX}


# ---------------------------------------------------------------- pure parts (tested by --selftest)
def soup_core(sds, weights, ops):
    """Linear soup of state dicts: identical key sets and shapes required; floating tensors averaged in float32 with
    the weights (ops.wsum), integer tensors copied from the first source. Returns (soup, report)."""
    assert len(sds) == len(weights) >= 2, (len(sds), weights)
    assert all(w > 0 for w in weights) and abs(sum(weights) - 1) < 1e-9, weights
    keys = set(sds[0])
    for i, sd in enumerate(sds[1:], 1):
        if set(sd) != keys:
            raise ValueError(f"key sets differ: only in 0 {sorted(keys - set(sd))[:5]}, only in {i} {sorted(set(sd) - keys)[:5]}")
    bad = [k for k in sorted(keys) if len({ops.shape(sd[k]) for sd in sds}) != 1]
    if bad:
        raise ValueError(f"shapes differ: {[(k, [ops.shape(sd[k]) for sd in sds]) for k in bad[:5]]}")
    out, ints, ints_differ = {}, [], []
    for k in sorted(keys):
        if ops.is_float(sds[0][k]):
            out[k] = ops.wsum([sd[k] for sd in sds], weights)
        else:
            out[k] = sds[0][k]; ints.append(k)
            if not all(ops.equal(sds[0][k], sd[k]) for sd in sds[1:]):
                ints_differ.append(k)
    return out, {"weights": list(weights), "n_keys": len(keys), "int_keys": ints, "int_keys_differ": ints_differ}


def checksum(sd, ops):
    """float64 sums of a few named tensors (first, middle, last float key and the embedding) and of all floats."""
    fk = sorted(k for k in sd if ops.is_float(sd[k]))
    named = [fk[0], fk[len(fk) // 2], fk[-1]] + [k for k in fk if "embed_tokens" in k][:1]
    named = list(dict.fromkeys(named))
    tot = ab = 0.0
    for k in fk:
        tot += ops.sum64(sd[k]); ab += ops.abssum64(sd[k])
    return {"named": {k: ops.sum64(sd[k]) for k in named}, "all_float_sum": tot, "all_float_abssum": ab}


def soup_linear_check(src_sums, weights, soup_sum):
    """The soup's sums must equal the weighted sums of its sources (the soup is linear); float32 rounding only."""
    lin = sum(w * s["all_float_sum"] for w, s in zip(weights, src_sums))
    scale = sum(w * s["all_float_abssum"] for w, s in zip(weights, src_sums)) or 1.0
    named = {k: sum(w * s["named"][k] for w, s in zip(weights, src_sums)) for k in soup_sum["named"]}
    err = max([abs(soup_sum["all_float_sum"] - lin) / scale]
              + [abs(soup_sum["named"][k] - v) / max(1.0, abs(v)) for k, v in named.items()])
    return err < 1e-6, err


def bench_number_helpers():
    """to_num and last_number from bench.py. The selftest reads them from the source, since importing bench.py needs
    torch and /workspace/bench/hub.env."""
    if "bench" in sys.modules:
        B = sys.modules["bench"]
        return B.to_num, B.last_number
    for p in (os.path.join(HERE, "bench.py"), os.path.join(HERE, "..", "bench_step1", "bench.py")):
        if os.path.exists(p):
            break
    tree = ast.parse(open(p, encoding="utf-8").read())
    keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in ("to_num", "last_number"))
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "NUM" for t in n.targets))]
    ns = {"re": re}
    exec(compile(ast.Module(body=keep, type_ignores=[]), p, "exec"), ns)
    return ns["to_num"], ns["last_number"]


def fmt_num(v):
    v = float(v)
    return str(int(v)) if v == int(v) else f"{v:.10g}".replace(".", ",")


def unseen_shot_answer(r, last_number):
    """The row's own answer text when it reads back as its value, else the value written out."""
    c = str(r.get("cevap", "")).strip()
    v = last_number(c) if c else None
    return c if v is not None and close(v, r["cevap_value"]) else fmt_num(r["cevap_value"])


def unseen_prompt(shots, soru, last_number):
    def sol(r):
        z = r["cozum"]
        return "\n".join(s.strip() for s in z) if isinstance(z, list) else str(z).strip()
    head = "".join(f"Soru: {s['soru'].strip()}\nÇözüm: {sol(s)}\nCevap: {unseen_shot_answer(s, last_number)}\n\n"
                   for s in shots)
    return head + f"Soru: {soru.strip()}\nÇözüm:"


def close(v, g):
    return v is not None and g is not None and (abs(v - g) <= 1e-6 or abs(v - g) <= 1e-6 * abs(g))


def read_answer(o, last_number):
    """gsm_fs extraction of bench_ckpt: cut at the next shot, the number on the 'Cevap:' line, else the last number."""
    o = o.split("\n\nSoru:")[0]
    mm = re.search(r"Cevap:\s*([^\n]+)", o)
    return last_number(mm.group(1) if mm else o), o


def unseen_split(rows, seed=0):
    """The first 4 rows of a fixed-seed shuffle are the shots; the rest are scored. Ids are line numbers."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    return [dict(rows[i], id=i) for i in idx[:4]], [dict(rows[i], id=i) for i in sorted(idx[4:])]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value: binomial test of b against n = b + c at 1/2."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def wilson_hw(p, n, z=1.959963984540054):
    """Half-width of the 95% Wilson binomial interval."""
    if not n:
        return float("nan")
    return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)


def paired(a, b):
    """a, b: {'ids': [...], 'ok': [...]}; counts over the shared ids."""
    ma, mb = dict(zip(a["ids"], a["ok"])), dict(zip(b["ids"], b["ok"]))
    common = [i for i in a["ids"] if i in mb]
    only_a = sum(1 for i in common if ma[i] and not mb[i])
    only_b = sum(1 for i in common if mb[i] and not ma[i])
    return {"n": len(common), "only_a_right": only_a, "only_b_right": only_b,
            "delta_points": 100 * (sum(ma[i] for i in common) - sum(mb[i] for i in common)) / max(1, len(common)),
            "p_mcnemar": mcnemar_exact(only_a, only_b), "ids_match": len(common) == len(a["ids"]) == len(b["ids"])}


def build_summary(results):
    rows = {}
    for name, res in results.items():
        row = {}
        for col, task, key in ACC:
            t = res.get(task) or {}
            if key in t:
                n = len(t["per_item"][key]["ok"])
                row[col] = {"value": t[key], "n": n, "hw95": wilson_hw(t[key], n)}
        if "qa_fs" in res:
            row["qa_f1"] = {"value": res["qa_fs"]["f1"], "n": len(res["qa_fs"]["per_item"]["em"]["ids"])}
        if "bpb" in res:
            for d, v in res["bpb"]["bpb"].items():
                row[f"bpb_{d}"] = {"value": v}
        if all(t in res and k in res[t] for t, k in TR_MEAN):
            row["tr_mean"] = {"value": sum(res[t][k] for t, k in TR_MEAN) / len(TR_MEAN)}
        rows[name] = row
    pairs = {}
    for a, b in PAIRS:
        if a not in results or b not in results:
            continue
        for col, task, key in ACC:
            ta, tb = results[a].get(task) or {}, results[b].get(task) or {}
            if "per_item" in ta and "per_item" in tb:
                pairs.setdefault(f"{a}_vs_{b}", {})[col] = paired(ta["per_item"][key], tb["per_item"][key])
    pick = {}
    if "gold" in rows and "control" in rows:
        g, c = rows["gold"], rows["control"]
        if "gsm_fs" in g and "gsm_fs" in c:
            pick["gsm_fs_gold_minus_control_points"] = 100 * (g["gsm_fs"]["value"] - c["gsm_fs"]["value"])
        if "tr_mean" in g and "tr_mean" in c:
            pick["tr_mean_gold_minus_control_points"] = 100 * (g["tr_mean"]["value"] - c["tr_mean"]["value"])
        pick["note"] = ("rule written before the comparison, gold if gsm8k-tr few-shot is at least 3 points above control and the "
                        "Turkish task mean at most 1 point below; a soup wins if it beats both. tr_mean here is the mean "
                        "of mmlu, gsm_fs, maths_unseen accuracy and qa_fs F1 only.")
    return {"rows": rows, "paired": pairs, "pick_rule_inputs": pick}


COLS = ["mmlu", "gsm_fs", "maths_unseen", "qa_f1", "qa_em", "qa_unans", "tr_mean",
        "bpb_tr", "bpb_en", "bpb_math", "bpb_code"]


def format_table(summary):
    rows = summary["rows"]
    ncol = {c: next((r[c]["n"] for r in rows.values() if c in r and "n" in r[c]), None) for c in COLS}

    def cell(r, c):
        if c not in r:
            return "-"
        v = r[c]
        if c.startswith("bpb"):
            return f"{v['value']:.4f}"
        s = f"{100 * v['value']:.1f}"
        if "hw95" in v:
            s += f"±{100 * v['hw95']:.1f}"
        if "n" in v and v["n"] != ncol[c]:
            s += f"/n{v['n']}"
        return s
    table = [["model"] + COLS, ["n"] + [str(ncol[c]) if ncol[c] else "" for c in COLS]]
    table += [[name] + [cell(r, c) for c in COLS] for name, r in rows.items()]
    w = [max(len(t[i]) for t in table) for i in range(len(table[0]))]
    lines = ["  ".join(x.rjust(w[i]) if i else x.ljust(w[i]) for i, x in enumerate(t)) for t in table]
    lines.insert(2, "-" * len(lines[0]))
    lines.append("")
    lines.append("accuracies in %, ± = 95% Wilson half-width; qa_unans = unanswerable said 'metinde yok'; bpb lower is better")
    for pair, cols in summary["paired"].items():
        for c, p in cols.items():
            lines.append(f"{pair:18} {c:13} delta {p['delta_points']:+5.1f}  only_a {p['only_a_right']:4d}  "
                         f"only_b {p['only_b_right']:4d}  n {p['n']:5d}  McNemar p {p['p_mcnemar']:.4f}"
                         + ("" if p["ids_match"] else "  (ids differ)"))
    for k, v in summary.get("pick_rule_inputs", {}).items():
        lines.append(f"{k}: {v:+.2f}" if isinstance(v, float) else f"{k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------- selftest (no torch, transformers or boto3)
class FakeT:
    def __init__(self, data, dtype="f32"):
        self.data, self.dtype, self.shape = list(data), dtype, (len(data),)


class PyOps:
    shape = staticmethod(lambda t: t.shape)
    is_float = staticmethod(lambda t: t.dtype.startswith("f"))
    equal = staticmethod(lambda a, b: a.shape == b.shape and a.data == b.data)
    sum64 = staticmethod(lambda t: float(sum(t.data)))
    abssum64 = staticmethod(lambda t: float(sum(abs(x) for x in t.data)))

    @staticmethod
    def wsum(ts, ws):
        return FakeT([sum(w * t.data[i] for t, w in zip(ts, ws)) for i in range(len(ts[0].data))], "f32")


def selftest():
    fails = []

    def check(name, ok, info=""):
        print(("ok   " if ok else "FAIL ") + name + (f"  {info}" if info and not ok else ""))
        if not ok:
            fails.append(name)
    # soup
    g = {"model.embed_tokens.weight": FakeT([1.0, 2.0, 3.0]), "model.norm.weight": FakeT([1.0, 1.0]),
         "model.layers.0.w": FakeT([0.5, -0.5]), "model.step": FakeT([7], "i64")}
    c = {"model.embed_tokens.weight": FakeT([3.0, 2.0, 1.0]), "model.norm.weight": FakeT([0.0, 2.0]),
         "model.layers.0.w": FakeT([1.5, 0.5]), "model.step": FakeT([9], "i64")}
    s, rep = soup_core([g, c], (0.7, 0.3), PyOps)
    exp = {"model.embed_tokens.weight": [1.6, 2.0, 2.4], "model.norm.weight": [0.7, 1.3], "model.layers.0.w": [0.8, -0.2]}
    check("soup 0.7/0.3 values", all(all(abs(a - b) < 1e-12 for a, b in zip(s[k].data, v)) for k, v in exp.items()),
          {k: s[k].data for k in exp})
    check("soup int copied from first", s["model.step"].data == [7] and rep["int_keys_differ"] == ["model.step"])
    s5, _ = soup_core([g, c], (0.5, 0.5), PyOps)
    check("soup 0.5/0.5 values", s5["model.embed_tokens.weight"].data == [2.0, 2.0, 2.0])
    for bad, why in (({**c, "extra": FakeT([1.0])}, "key"), ({**c, "model.norm.weight": FakeT([1.0, 2.0, 3.0])}, "shape")):
        try:
            soup_core([g, bad], (0.5, 0.5), PyOps); check(f"soup rejects {why} mismatch", False)
        except ValueError:
            check(f"soup rejects {why} mismatch", True)
    try:
        soup_core([g, c], (0.6, 0.6), PyOps); check("soup rejects weights not summing to 1", False)
    except AssertionError:
        check("soup rejects weights not summing to 1", True)
    cs = [checksum(g, PyOps), checksum(c, PyOps)]
    ok, err = soup_linear_check(cs, (0.7, 0.3), checksum(s, PyOps))
    check("checksum linear check passes", ok, err)
    check("checksum names", sorted(cs[0]["named"]) == ["model.embed_tokens.weight", "model.layers.0.w", "model.norm.weight"],
          cs[0]["named"])
    ok, err = soup_linear_check(cs, (0.5, 0.5), checksum(s, PyOps))
    check("checksum linear check catches wrong weights", not ok, err)
    # unseen maths prompt and scoring
    to_num, last_number = bench_number_helpers()
    rows = [{"soru": "Ali'nin 3 elması var, 2 tane daha alıyor. Kaç elması olur?", "cozum": ["3 + 2 = 5"], "cevap": "5",
             "cevap_value": 5},
            {"soru": "Bir kalem 2,5 TL. 4 kalem kaç TL?", "cozum": ["2,5 x 4 = 10"], "cevap": "10 TL", "cevap_value": 10},
            {"soru": "12'nin yarısı kaçtır?", "cozum": ["12 / 2 = 6"], "cevap": "altı", "cevap_value": 6},
            {"soru": "1.200 TL'nin %10'u kaç TL?", "cozum": ["1.200 x 0,10 = 120"], "cevap": "120", "cevap_value": 120},
            {"soru": "7 metrenin 3'te 1'i?", "cozum": ["7 / 3 = 2,333..."], "cevap": "2,5", "cevap_value": 2.5},
            {"soru": "Sıcaklık 3 dereceden 8 derece düştü. Kaç derece oldu?", "cozum": ["3 - 8 = -5"], "cevap": "-5",
             "cevap_value": -5}]
    shots, items = unseen_split(rows, 0)
    check("unseen split 4 shots + rest", len(shots) == 4 and len(items) == 2
          and sorted(r["id"] for r in shots + items) == list(range(6)))
    check("unseen split fixed by seed", unseen_split(rows, 0) == (shots, items))
    p = unseen_prompt(rows[:4], "Yeni soru?", last_number)
    check("unseen prompt form", p.startswith("Soru: Ali'nin") and p.endswith("Soru: Yeni soru?\nÇözüm:")
          and p.count("\nCevap: ") == 4 and "\nCevap: 10 TL\n" in p and "\nCevap: 6\n" in p, p)
    check("unseen shot answer falls back to value", unseen_shot_answer(rows[4], last_number) == "2,5"
          and fmt_num(2.25) == "2,25" and fmt_num(-5.0) == "-5")
    outs = [(" 3 + 2 = 5 elma.\nCevap: 5\n\nSoru: başka bir soru\nÇözüm: 9\nCevap: 9", 5, True),
            (" 2,5 x 4 = 10\nCevap: 10 TL", 10, True),
            (" 12 / 2 = 6\nCevap: 7\n\nSoru: x\nCevap: 6", 6, False),
            (" 1.200 x 0,10 = 120", 120, True),
            (" 7 / 3\nCevap: 2,5000001", 2.5, True),
            (" 3 - 8 = -5\nCevap: 5", -5, False)]
    got = [close(read_answer(o, last_number)[0], g) for o, g, _ in outs]
    check("unseen scoring on 6 rows", got == [e for _, _, e in outs], got)
    check("bench to_num", to_num("1.200") == 1200 and to_num("2,5") == 2.5)
    # McNemar and interval
    for (b, cc), want in (((1, 5), 0.21875), ((10, 2), 0.03857421875), ((0, 0), 1.0), ((3, 3), 1.0)):
        check(f"mcnemar {b},{cc}", abs(mcnemar_exact(b, cc) - want) < 1e-12, mcnemar_exact(b, cc))
    check("mcnemar large n", 0 <= mcnemar_exact(10, 2990) < 1e-300 and mcnemar_exact(700, 700) == 1.0)
    check("wilson half-width", abs(wilson_hw(0.5, 100) - 0.0961) < 1e-3 and abs(wilson_hw(0.285, 1319) - 0.0243) < 1e-3,
          (wilson_hw(0.5, 100), wilson_hw(0.285, 1319)))
    # summary and table on fake results
    def fake(accs, seed):
        rng = random.Random(seed)
        res = {}
        for task, key, n, p in (("mmlu", "acc", 900, accs[0]), ("gsm_fs", "acc", 1319, accs[1]),
                                ("maths_unseen", "acc", 296, accs[2])):
            ok = [int(rng.random() < p) for _ in range(n)]
            res[task] = {key: sum(ok) / n, "per_item": {key: {"ids": list(range(n)), "ok": ok}}}
        em = [int(rng.random() < 0.35) for _ in range(1175)]
        un = [int(rng.random() < 0.8) for _ in range(300)]
        res["qa_fs"] = {"f1": 0.55, "em": sum(em) / len(em), "unans_metinde_yok": sum(un) / len(un),
                        "per_item": {"em": {"ids": list(range(1175)), "ok": em},
                                     "unans_metinde_yok": {"ids": [f"u{i}" for i in range(300)], "ok": un}}}
        res["bpb"] = {"bpb": {"tr": 0.62, "en": 0.98, "math": 0.42, "code": 0.51}}
        return res
    fr = {"control": fake((0.45, 0.30, 0.25), 1), "gold": fake((0.45, 0.36, 0.30), 2),
          "soup70": fake((0.46, 0.35, 0.29), 3), "soup50": fake((0.46, 0.34, 0.28), 4)}
    del fr["soup50"]["maths_unseen"]
    sm = build_summary(fr)
    t = format_table(sm)
    print(t)
    check("table rows and columns", all(n in t for n in ("control", "gold", "soup70", "soup50", "maths_unseen", "bpb_code"))
          and "1319" in t and "±" in t)
    check("paired pairs", sorted(sm["paired"]) == ["gold_vs_control", "soup50_vs_control", "soup70_vs_control"]
          and "maths_unseen" not in sm["paired"]["soup50_vs_control"])
    pg = sm["paired"]["gold_vs_control"]["gsm_fs"]
    a, b = fr["gold"]["gsm_fs"]["per_item"]["acc"]["ok"], fr["control"]["gsm_fs"]["per_item"]["acc"]["ok"]
    check("paired counts", pg["only_a_right"] == sum(x and not y for x, y in zip(a, b))
          and pg["only_b_right"] == sum(y and not x for x, y in zip(a, b)) and pg["ids_match"])
    check("summary is JSON", bool(json.dumps(sm)))
    print("SELFTEST", "FAIL " + ", ".join(fails) if fails else "PASS")
    return 1 if fails else 0


if SELFTEST:
    sys.exit(selftest())

# ---------------------------------------------------------------- GPU run (heavy imports only here)
sys.path.insert(0, ROOT)
import bench as B
import cpt_eval as E
import torch, boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from botocore.exceptions import ClientError
from transformers import AutoTokenizer, AutoModelForCausalLM

os.makedirs(RES, exist_ok=True)
env = dict(l.strip().split("=", 1) for l in open(f"{ROOT}/store.env") if "=" in l)
s3 = boto3.client("s3", endpoint_url=env["STORE_ENDPOINT"], aws_access_key_id=env["STORE_KEY_ID"],
                  aws_secret_access_key=env["STORE_APP_KEY"],
                  config=Config(retries={"max_attempts": 10, "mode": "adaptive"}, max_pool_connections=4))
BUCKET = env["STORE_BUCKET"]
del env
log = B.log
UP = TransferConfig(max_concurrency=2)


def missing_key(e):
    return isinstance(e, ClientError) and e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound")


def retry(what, fn):
    for attempt in range(40):  # the lab account is rate-limited at times (SlowDown): wait and try again
        try:
            return fn()
        except Exception as e:
            if missing_key(e):
                raise
            log("ObjectStore retry", attempt, what, repr(e)[:160])
            time.sleep(min(30 * (attempt + 1), 300))
    raise RuntimeError(f"gave up on {what}")


def exists(key):
    try:
        retry(key, lambda: s3.head_object(Bucket=BUCKET, Key=key))
        return True
    except ClientError as e:
        if missing_key(e):
            return False
        raise


def fetch(key, path, size=None, force=False):
    if size is None:
        size = retry(key, lambda: s3.head_object(Bucket=BUCKET, Key=key))["ContentLength"]
    if not force and os.path.exists(path) and os.path.getsize(path) == size:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t0 = time.time()
    retry(key, lambda: s3.download_file(BUCKET, key, path + ".part", Config=TransferConfig(max_concurrency=4)))
    assert os.path.getsize(path + ".part") == size, (key, size)
    os.replace(path + ".part", path)
    log("fetched", key, size, f"{time.time() - t0:.0f}s")


def fetch_prefix(prefix, dest):
    for o in retry(prefix, lambda: s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix)).get("Contents", []):
        fetch(o["Key"], os.path.join(dest, o["Key"][len(prefix):]), o["Size"])


def put(path, key):
    retry(key, lambda: s3.upload_file(path, BUCKET, key, Config=UP))


class TorchOps:
    shape = staticmethod(lambda t: tuple(t.shape))
    is_float = staticmethod(lambda t: t.is_floating_point())
    equal = staticmethod(lambda a, b: torch.equal(a, b))
    sum64 = staticmethod(lambda t: float(t.double().sum()))
    abssum64 = staticmethod(lambda t: float(t.double().abs().sum()))

    @staticmethod
    def wsum(ts, ws):
        acc = ts[0].float() * ws[0]
        for t, w in zip(ts[1:], ws[1:]):
            acc.add_(t.float(), alpha=w)
        return acc


# ---------------------------------------------------------------- data, built once and shared through the object store
def build_data():
    from datasets import load_dataset
    d, meta = {}, {"built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    mm = load_dataset("AYueksel/TurkishMMLU", "All", split="test")
    d["mmlu"] = [{"id": i, "subject": r["subject"], "question": r["question"], "choices": r["choices"],
                  "answer": r["answer"]} for i, r in enumerate(mm)]
    g = load_dataset("mukayese/gsm8k-tr", split="test")

    def gshots(ds, skip=()):
        out = []
        for i in range(len(ds)):
            if i in skip:
                continue
            sol, ans = ds[i]["answer"].split("####")
            sol = re.sub(r"<<[^>]*>>", "", sol).strip()
            if 80 < len(sol) < 500:
                out.append({"i": i, "q": ds[i]["question"].strip(), "sol": sol, "ans": ans.strip().replace(",", "")})
            if len(out) == 4:
                return out
    try:  # shots from the train split keep all 1,319 test items scored
        d["gsm_shots"] = gshots(load_dataset("mukayese/gsm8k-tr", split="train")); meta["gsm_shots_from"] = "train"
        held = set()
    except Exception as e:
        log("gsm8k-tr train split not usable, shots from test (excluded from scoring):", repr(e)[:200])
        d["gsm_shots"] = gshots(g); meta["gsm_shots_from"] = "test"
        held = {s["i"] for s in d["gsm_shots"]}
    d["gsm"] = [{"id": i, "question": g[i]["question"], "gold": g[i]["answer"].split("####")[-1].strip().replace(",", "")}
                for i in range(len(g)) if i not in held]
    xq = load_dataset("google/xquad", "xquad.tr", split="validation")
    order = list(range(len(xq))); random.Random(0).shuffle(order)
    qs = []
    for i in order:  # bench_ckpt's shot rule: short passages, distinct
        r = xq[i]
        if len(r["context"]) <= 900 and not any(r["context"] == s["c"] for s in qs):
            qs.append({"c": r["context"], "q": r["question"], "a": r["answers"]["text"][0]})
        if len(qs) == 4:
            break
    qs[3] = {"c": qs[0]["c"], "q": qs[3]["q"], "a": "metinde yok"}  # the "not in the text" example
    d["qa_shots"] = qs
    shot_ctx = {s["c"] for s in qs}
    ans = [i for i in range(len(xq)) if xq[i]["context"] not in shot_ctx]
    d["qa"] = [{"id": xq[i]["id"], "context": xq[i]["context"], "question": xq[i]["question"],
                "answers": xq[i]["answers"]["text"]} for i in ans]
    contexts = sorted(set(xq["context"]) - shot_ctx)
    rng = random.Random(0)
    un = []
    for i in rng.sample(ans, N_UNANS):  # bench.py's rule: the question paired with a passage without its answer
        while True:
            c = rng.choice(contexts)
            if c != xq[i]["context"] and not any(a.lower() in c.lower() for a in xq[i]["answers"]["text"]):
                break
        un.append({"id": "u:" + xq[i]["id"], "context": c, "question": xq[i]["question"]})
    d["qa_unans"] = un
    p = f"{ROOT}/maths_unseen_v1.jsonl"
    fetch(UNSEEN_KEY, p)
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    d["unseen_shots"], d["unseen"] = unseen_split(rows, 0)
    meta.update(n={k: len(v) for k, v in d.items()}, xquad_total=len(xq), xquad_shot_passages=len(shot_ctx),
                gsm_total=len(g), unseen_rows=len(rows), sources={"mmlu": "AYueksel/TurkishMMLU All test",
                "gsm": "mukayese/gsm8k-tr test", "qa": "google/xquad xquad.tr validation", "unseen": UNSEEN_KEY})
    d["meta"] = meta
    log("data built", meta)
    return d


def get_data():
    p = f"{ROOT}/data_final_v1.json"
    if not os.path.exists(p):
        if exists(DATA_KEY):
            fetch(DATA_KEY, p)
        else:
            json.dump(build_data(), open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p)
            put(p, DATA_KEY)
    d = json.load(open(p))
    assert len(d["gsm_shots"]) == 4 and len(d["qa_shots"]) == 4 and len(d["unseen_shots"]) == 4
    return d


_EVAL = {}


def eval_sets(tok):
    if not _EVAL:
        fetch_prefix(EVAL_PREFIX, f"{ROOT}/eval")
        docs = E.load_docs(f"{ROOT}/eval")
        _EVAL["docs"], _EVAL["enc"] = docs, E.encode_all(tok, docs, tok.convert_tokens_to_ids("<|endoftext|>"))
    return _EVAL["docs"], _EVAL["enc"]


# ---------------------------------------------------------------- model: bench_ckpt's load_ckpt, soup optional
def load_sd(path):
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return {k.removeprefix("_orig_mod."): v for k, v in sd.items()}


def load_model(name, kind, sources, weights):
    d = f"{ROOT}/start"
    fetch_prefix(START_PREFIX, d)
    paths = []
    for s in sources:
        paths.append(f"{ROOT}/ckpt/{s}/step-{STEPS[s]:09d}/model.pt")
        fetch(ckpt_key(s), paths[-1])
    info = {"from": [ckpt_key(s) for s in sources], "weights": list(weights)}
    info["source_etags"] = [retry(k, lambda k=k: s3.head_object(Bucket=BUCKET, Key=k))["ETag"].strip('"') for k in info["from"]]
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, low_cpu_mem_usage=True)
    sds = [load_sd(p) for p in paths]
    info["source_checksums"] = [checksum(sd, TorchOps) for sd in sds]
    if kind == "soup":
        sd, rep = soup_core(sds, weights, TorchOps)
        info["soup"] = rep
        info["checksum"] = checksum(sd, TorchOps)
        ok, err = soup_linear_check(info["source_checksums"], weights, info["checksum"])
        info["soup"]["linear_check"] = {"ok": ok, "rel_err": err}
        assert ok, ("soup checksum is not the weighted sum of its sources", err)
    else:
        sd = sds[0]
        info["checksum"] = info["source_checksums"][0]
    r = m.load_state_dict(sd, strict=False)
    missing, unexpected = list(r.missing_keys), list(r.unexpected_keys)
    assert not unexpected, unexpected[:5]
    assert all("lm_head" in k for k in missing), missing[:5]
    m.lm_head.weight = m.get_input_embeddings().weight
    info["missing"] = missing
    del sd, sds; gc.collect()
    tok = AutoTokenizer.from_pretrained(d)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return m.cuda().eval(), tok, info


def trainer_eval_row(src):
    p = f"{ROOT}/ckpt/{src}/evals.jsonl"
    try:
        fetch(RUNS[src] + "evals.jsonl", p, force=True)
    except Exception as e:
        log("no trainer evals.jsonl for", src, repr(e)[:120]); return None
    rows = [json.loads(l) for l in open(p) if l.strip()]
    return next((r for r in reversed(rows) if r.get("step") == STEPS[src]), None)


# ---------------------------------------------------------------- tasks (per-item correctness kept for the paired test)
def task_bpb(m, tok, kind, sources):
    """The trainer's EVAL numbers: fp32 weights under bf16 autocast, ufakzeka2/train/cpt_eval.py code path."""
    docs, enc = eval_sets(tok)
    r = E.bpb_all(m.model, m.lm_head, enc, docs, torch.device("cuda"))
    out = {"bpb": {k: v["bpb"] for k, v in r.items()}, "detail": r, "weights_dtype": "float32", "autocast": "bfloat16"}
    if kind == "ckpt":
        row = trainer_eval_row(sources[0])
        if row:
            out["trainer_eval"] = {"step": row["step"], "bpb": row["bpb"]}
            out["max_abs_diff_vs_trainer"] = max(abs(out["bpb"][k] - row["bpb"][k]) for k in out["bpb"])
    return out


@torch.no_grad()
def task_mmlu(m, tok, data):
    """B.task_mmlu with per-item correctness."""
    ok, per = [], {}
    for r in data:
        ch = r["choices"]
        p = r["question"].strip() + "\n" + "\n".join(f"{'ABCDE'[i]}) {c}" for i, c in enumerate(ch)) + "\nCevap:"
        enc = tok(p, return_tensors="pt").to("cuda")
        logits = m(**enc, logits_to_keep=1).logits[0, -1].float()
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits")
        sc = [max(logits[t].item() for t in ids) if ids else -1e9 for ids in B.letter_ids(tok, len(ch))]
        ok.append(int(max(range(len(sc)), key=lambda i: sc[i]) == r["answer"]))
        s = per.setdefault(r["subject"], [0, 0]); s[0] += ok[-1]; s[1] += 1
    return dict(acc=sum(ok) / len(ok), n=len(ok), per_subject={k: v[0] / v[1] for k, v in per.items()},
                per_item={"acc": {"ids": [r["id"] for r in data], "ok": ok}})


def task_gsm_fs(m, tok, data, shots, bs):
    """bench_ckpt's gsm_fs with per-item correctness."""
    head = "".join(f"Soru: {s['q']}\nÇözüm: {s['sol']}\nCevap: {s['ans']}\n\n" for s in shots)
    outs = B.generate(m, tok, [head + f"Soru: {r['question'].strip()}\nÇözüm:" for r in data], MAXNEW["gsm_fs"], bs, False)
    ok, cut = [], []
    for o, r in zip(outs, data):
        v, o = read_answer(o, B.last_number)
        g = B.to_num(r["gold"])
        ok.append(int(v is not None and g is not None and abs(v - g) < 1e-6)); cut.append(o)
    return dict(acc=sum(ok) / len(ok), n=len(ok), shots=len(shots),
                per_item={"acc": {"ids": [r["id"] for r in data], "ok": ok}},
                samples=[{"gold": r["gold"], "pred": o[-300:]} for r, o in zip(data[:4], cut[:4])])


def task_unseen(m, tok, data, shots, bs):
    outs = B.generate(m, tok, [unseen_prompt(shots, r["soru"], B.last_number) for r in data],
                      MAXNEW["maths_unseen"], bs, False)
    ok, cut = [], []
    for o, r in zip(outs, data):
        v, o = read_answer(o, B.last_number)
        ok.append(int(close(v, float(r["cevap_value"])))); cut.append(o)
    return dict(acc=sum(ok) / len(ok), n=len(ok), shots=len(shots), shot_ids=[s["id"] for s in shots],
                per_item={"acc": {"ids": [r["id"] for r in data], "ok": ok}},
                samples=[{"gold": r["cevap_value"], "pred": o[-300:]} for r, o in zip(data[:4], cut[:4])])


def task_qa_fs(m, tok, data, unans, shots, bs):
    """bench_ckpt's qa_fs with per-item EM, F1 and 'metinde yok'."""
    head = ("Metni oku ve soruyu yalnızca metindeki bilgiyle, birkaç kelimeyle yanıtla. Cevap metinde yoksa "
            "\"metinde yok\" yaz.\n\n" + "".join(f"Metin: {s['c']}\nSoru: {s['q']}\nCevap: {s['a']}\n\n" for s in shots))
    outs = B.generate(m, tok, [head + f"Metin: {r['context']}\nSoru: {r['question']}\nCevap:" for r in data + unans],
                      MAXNEW["qa_fs"], bs, False)
    outs = [o.strip().split("\n")[0].strip() for o in outs]
    a, u = outs[:len(data)], outs[len(data):]
    f1s = [max(B.f1(o, g) for g in r["answers"]) for o, r in zip(a, data)]
    em = [int(max(B.norm(o) == B.norm(g) for g in r["answers"])) for o, r in zip(a, data)]
    nay = [int("metinde yok" in B.norm(o)) for o in u]
    return dict(f1=sum(f1s) / len(f1s), em=sum(em) / len(em), n=len(a), n_unans=len(u),
                unans_metinde_yok=sum(nay) / len(nay),
                answerable_said_metinde_yok=sum(int("metinde yok" in B.norm(o)) for o in a) / len(a), shots=len(shots),
                per_item={"em": {"ids": [r["id"] for r in data], "ok": em},
                          "unans_metinde_yok": {"ids": [r["id"] for r in unans], "ok": nay},
                          "f1": {"ids": [r["id"] for r in data], "ok": f1s}},
                samples=[{"q": r["question"], "gold": r["answers"], "pred": o} for r, o in zip(data[:8], a[:8])]
                + [{"q": r["question"], "pred": o} for r, o in zip(unans[:4], u[:4])])


# ---------------------------------------------------------------- run
def result_for(name, spec):
    """Local copy if present, else the object-store copy; refuse a result made with another spec."""
    path, key = f"{RES}/{name}.json", OUT_PREFIX + f"{name}.json"
    res = json.load(open(path)) if os.path.exists(path) else None
    if exists(key):
        fetch(key, path + ".store", force=True)
        rb = json.load(open(path + ".store"))
        if rb.get("done") or res is None:
            res = rb
    if res is not None and res.get("spec") != spec:
        raise SystemExit(f"{key} was made with another spec ({res.get('spec')}); move it away first")
    return res or {"name": name, "spec": spec, "errors": {}}


def main():
    data = get_data()
    cap = torch.cuda.get_device_capability()
    if cap[0] < 8:
        log("bf16 needs compute capability 8+; got", cap, torch.cuda.get_device_name()); sys.exit(2)
    gpu = torch.cuda.get_device_name()
    log("final bench start", gpu, "tag", TAG or "final", "steps", STEPS, "data", data["meta"]["n"])
    results = {}
    for name, kind, sources, weights in MODELS:
        spec = spec_of(name, kind, sources, weights)
        res = result_for(name, spec)
        path, key = f"{RES}/{name}.json", OUT_PREFIX + f"{name}.json"
        if res.get("done"):
            log(name, "done on the object store; skipped"); results[name] = res; continue
        res["errors"] = {}

        def save():
            json.dump(res, open(path + ".tmp", "w"), ensure_ascii=False, indent=1); os.replace(path + ".tmp", path)
            put(path, key)
        t0 = time.time()
        try:
            m, tok, how = load_model(name, kind, sources, weights)
        except Exception:
            res["errors"]["load"] = traceback.format_exc()[-2000:]; save()
            log(name, "LOAD FAILED", res["errors"]["load"][-400:]); results[name] = res; continue
        res.update(gpu=gpu, load=how, torch=torch.__version__, **B.param_info(m)); save()
        log(name, "loaded", f"{time.time() - t0:.0f}s", "checksum", how["checksum"]["all_float_sum"])
        tasks = [("bpb", lambda: task_bpb(m, tok, kind, sources)),
                 ("mmlu", lambda: task_mmlu(m, tok, data["mmlu"])),
                 ("gsm_fs", lambda: task_gsm_fs(m, tok, data["gsm"], data["gsm_shots"], BS["gsm_fs"])),
                 ("maths_unseen", lambda: task_unseen(m, tok, data["unseen"], data["unseen_shots"], BS["maths_unseen"])),
                 ("qa_fs", lambda: task_qa_fs(m, tok, data["qa"], data["qa_unans"], data["qa_shots"], BS["qa_fs"]))]
        for tname, fn in tasks:
            if tname != "bpb" and next(m.parameters()).dtype != torch.bfloat16:
                m = m.to(torch.bfloat16)   # bpb runs on fp32 weights like the trainer; generation in bf16
                res["dtype"] = "torch.bfloat16"
            if tname in res:
                continue
            t1 = time.time(); torch.cuda.reset_peak_memory_stats()
            try:
                res[tname] = fn()
                res[tname].update(seconds=round(time.time() - t1), peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            except Exception:
                res["errors"][tname] = traceback.format_exc()[-2000:]
            save()
            r = res.get(tname)
            log(name, tname, {k: v for k, v in r.items() if k not in ("samples", "per_subject", "per_item", "detail")}
                if r else "ERROR " + res["errors"][tname][-300:], round(time.time() - t0))
        res["seconds"] = res.get("seconds", 0) + round(time.time() - t0)
        res["done"] = not res["errors"] and all(t in res for t in TASKS); save()
        log(name, "result on the object store", key, "done" if res["done"] else "WITH ERRORS")
        results[name] = res
        del m, tok; gc.collect(); torch.cuda.empty_cache()
    sm = build_summary(results)
    table = format_table(sm)
    sm["table"] = table.split("\n")
    sm.update(tag=TAG or "final", steps=STEPS, models=[spec_of(*s) for s in MODELS], data=data["meta"],
              done={n: bool(r.get("done")) for n, r in results.items()})
    for f, body in (("summary.json", json.dumps(sm, ensure_ascii=False, indent=1)), ("summary.txt", table + "\n")):
        open(f"{RES}/{f}", "w").write(body); put(f"{RES}/{f}", OUT_PREFIX + f)
    put(f"{ROOT}/progress.log", OUT_PREFIX + "progress.log")
    print(table, flush=True)
    log("FINAL BENCH DONE" if all(sm["done"].values()) and len(results) == len(MODELS) else "FINAL BENCH ENDED WITH GAPS")


if __name__ == "__main__":
    main()
