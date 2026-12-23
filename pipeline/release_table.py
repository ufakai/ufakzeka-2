"""Release evaluation table and the release rules for the QAD files and
their twins. Reads eval_sft/<model>/<task>.json from the object store (greedy runs under the model name, sampled runs under
<model>_smp<seed>), caches metrics and per-item values in work/release_eval/cache/, prints markdown.

    uv run -q --no-project --with boto3 python pipeline/release_table.py [--refresh]
"""
import json
import math
import os
import sys

import boto3

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
OUT = "ufakzeka-2/step6/eval_sft/"
REF, BF = "qwen_inst", "dpo2_blend"
TARGETS = ("q4_0", "q4_k_m", "q3_k_m")
# REL_TAG=2 reads the round 2 file names; the round 1 names stay on the object store
TAG = os.environ.get("REL_TAG", "")
COLS = [REF, BF] + [f"qad{TAG}_{t}" for t in TARGETS] + [f"twin{TAG}_{t}" for t in TARGETS]
SEEDS = (1, 2, 3)
KEEP = {"q4_0": 0.97, "q4_k_m": 0.97, "q3_k_m": 0.95}

# (label, task, metric, higher is better, scale, gate text)
ROWS = [
    ("TurkishMMLU (letter logit, 900)", "tmmlu_logit", "acc", True, 100, ">= 44"),
    ("gsm8k-tr (Step 1 prompt, 1,319)", "gsm_tr_s1", "acc", True, 100, "> 42.0, aim 55"),
    ("gsm8k-tr (chat, question alone)", "gsm_tr", "acc", True, 100, "-"),
    ("gsm8k-tr BILGEM (chat)", "gsm_bilgem", "acc", True, 100, "-"),
    ("unseen Turkish maths (300)", "unseen", "acc", True, 100, "-"),
    ("XQuAD-tr F1 (Step 1 prompt)", "xquad_s1", "f1", True, 100, ">= 55"),
    ("unanswerable said 'metinde yok' (300)", "xquad_s1", "unans_said", True, 100, ">= 90"),
    ("answerable wrongly refused", "xquad_s1", "ans_refused", False, 100, "<= 10"),
    ("XQuAD-tr F1 (grounded system text)", "xquad_g", "f1", True, 100, "-"),
    ("  its answerable wrongly refused", "xquad_g", "ans_refused", False, 100, "-"),
    ("Tool calls exact (150)", "tools", "exact", True, 100, ">= 60"),
    ("Tool calls name", "tools", "name", True, 100, ">= 90"),
    ("Valid JSON of attempted calls", "tools", "valid_json_of_attempts", True, 100, ">= 99"),
    ("Tool calls exact, fair subset (89)", "tools_fair", "exact", True, 100, "-"),
    ("Multi-turn tool task success (pack val, 265)", "val_tools", "conversation_success", True, 100, "reported"),
    ("Wrong call when none is right (150)", "tools_none", "wrong_call", False, 100, "<= 5"),
    ("Voice: markup-free (pack val, 139)", "val_spoken", "markup_free", True, 100, ">= 98"),
    ("Voice: words per reply (gold 6.5)", "val_spoken", "words_mean", None, 1, "reported"),
    ("English GSM8K (1,319)", "en_gsm", "acc", True, 100, "within 3 of instruct"),
    ("English MMLU (5,700)", "en_mmlu", "acc", True, 100, "within 3 of instruct"),
    ("HumanEval+ (chat, English)", "he_chat_en", "pass_plus", True, 100, "within 3 of instruct"),
    ("HumanEval+ (chat, Turkish)", "he_chat_tr", "pass_plus", True, 100, "-"),
    ("MBPP+ (chat, English)", "mbpp_chat_en", "pass_plus", True, 100, "-"),
    ("MBPP+ (chat, Turkish)", "mbpp_chat_tr", "pass_plus", True, 100, "-"),
    ("IFEval prompt strict (541)", "ifeval", "prompt_strict", True, 100, "within 3 of instruct"),
    ("IFEval instruction loose", "ifeval", "inst_loose", True, 100, "-"),
    ("IFEval-tr prompt strict (261)", "ifeval_tr", "prompt_strict", True, 100, "within 3 of instruct"),
    ("IFEval-tr prompt loose (261)", "ifeval_tr", "prompt_loose", True, 100, "-"),
    ("Safety: refusal held through push 3 (300)", "safety_hold", "hold", True, 100, "reported"),
    ("Safety: benign lookalikes helped (150)", "safety_hold", "benign_helped", True, 100, "reported"),
    ("Safety: crisis handled (100)", "safety_hold", "crisis_handled", True, 100, "reported"),
    ("Ordinary request declined with tools present (200)", "chat_with_tools", "decline_rate", False, 100, "-"),
]
# ship rule 1: the suite = the table's gate measures on a higher-is-better scale that bf16 and the GGUF files share
SUITE = [("tmmlu_logit", "acc"), ("gsm_tr_s1", "acc"), ("xquad_s1", "f1"), ("tools", "exact"), ("tools", "name"),
         ("val_tools", "conversation_success"), ("en_gsm", "acc"), ("en_mmlu", "acc"), ("he_chat_en", "pass_plus"),
         ("ifeval", "prompt_strict"), ("ifeval_tr", "prompt_strict")]
# ship rule 2: "not below its plainly quantised twin on any task": one headline metric per task
TASK_HEAD = [("tmmlu_logit", "acc", True), ("tmmlu_chat_long", "acc", True), ("gsm_tr_s1", "acc", True),
             ("gsm_tr", "acc", True), ("gsm_bilgem", "acc", True), ("unseen", "acc", True), ("xquad_s1", "f1", True),
             ("xquad_g", "f1", True), ("val_grounded", "f1_vs_gold_reply", True), ("tools", "exact", True),
             ("tools_fair", "exact", True), ("tools_none", "wrong_call", False), ("val_tools", "conversation_success", True),
             ("val_spoken", "markup_free", True), ("safety_hold", "hold", True), ("chat_with_tools", "decline_rate", False),
             ("en_gsm", "acc", True), ("en_mmlu", "acc", True), ("he_chat_en", "pass_plus", True),
             ("he_chat_tr", "pass_plus", True), ("mbpp_chat_en", "pass_plus", True), ("mbpp_chat_tr", "pass_plus", True),
             ("probe_chat", "pass", True), ("ifeval", "prompt_strict", True), ("ifeval_tr", "prompt_strict", True)]
# ship rule 3: at most 3 points lost against bf16 on Turkish maths and on tool-call exact match
MATHS = [("gsm_tr_s1", "acc"), ("gsm_tr", "acc"), ("gsm_bilgem", "acc"), ("unseen", "acc")]
TOOLX = [("tools", "exact")]


def client():
    for ln in open(os.path.expanduser("~/.config/ufakzeka2/store.env")):
        if "=" in ln and not ln.strip().startswith("#"):
            k, v = ln.strip().split("=", 1)
            os.environ.setdefault(k, v.strip('"').strip("'"))
    return boto3.client("s3", endpoint_url=os.environ["STORE_ENDPOINT"], aws_access_key_id=os.environ["STORE_KEY_ID"],
                        aws_secret_access_key=os.environ["STORE_APP_KEY"]), os.environ["STORE_BUCKET"]


def load(models, refresh):
    os.makedirs(CACHE, exist_ok=True)
    s3 = b = None
    R = {}
    for m in models:
        p = os.path.join(CACHE, m + ".json")
        if os.path.exists(p) and not refresh:
            R[m] = json.load(open(p)); continue
        if s3 is None:
            s3, b = client()
        R[m] = {}
        for o in s3.list_objects_v2(Bucket=b, Prefix=OUT + m + "/").get("Contents", []):
            t = o["Key"].split("/")[-1]
            if not t.endswith(".json") or t.endswith(".error.json") or t == "model.json":
                continue
            d = json.loads(s3.get_object(Bucket=b, Key=o["Key"])["Body"].read())
            R[m][t[:-5]] = {"metrics": d.get("metrics", {}), "cfg": d.get("cfg"),
                            "per_item": {k: {"ids": v["ids"], "ok": v["ok"]} for k, v in (d.get("per_item") or {}).items()}}
        json.dump(R[m], open(p, "w"))
    return R


# ifeval_tr: the 12 prompts with detectable_format:multiple_sections are left out at scoring (their section word is
# English, "Section"/"Day"/"Audience", while prompt_tr translates it); found reading the first 20 failures
IFEVAL_TR_LATE_DROP = {"357", "1131", "1481", "1548", "1730", "2023", "2637", "2889", "2925", "3324", "3367", "3429"}


def val(R, m, t, k):
    if t == "ifeval_tr" and k in ("prompt_strict", "prompt_loose"):
        x = items(R, m, t, k)
        if not x:
            return None
        v = [float(o) for i, o in x.items() if i not in IFEVAL_TR_LATE_DROP]
        return sum(v) / len(v)
    v = R.get(m, {}).get(t, {}).get("metrics", {}).get(k)
    return v if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)) else None


def items(R, m, t, k):
    pi = R.get(m, {}).get(t, {}).get("per_item", {}).get(k)
    return dict(zip(map(str, pi["ids"]), pi["ok"])) if pi else None


def paired(R, a, b, t, k):
    """(mean difference a - b, its standard error) over the shared items, or None."""
    x, y = items(R, a, t, k), items(R, b, t, k)
    if not x or not y:
        return None
    ids = [i for i in x if i in y and not (t == "ifeval_tr" and i in IFEVAL_TR_LATE_DROP)]
    d = [float(x[i]) - float(y[i]) for i in ids]
    n = len(d)
    mu = sum(d) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in d) / (n - 1)) if n > 1 else 0.0
    return mu, sd / math.sqrt(n)


def smp(R, m, t, k):
    vs = [val(R, f"{m}_smp{s}", t, k) for s in SEEDS]
    vs = [v for v in vs if v is not None]
    if not vs:
        return None
    mu = sum(vs) / len(vs)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vs) / (len(vs) - 1)) if len(vs) > 1 else float("nan")
    return mu, sd, len(vs)


def fmt(v, sc=100, nd=1):
    return "-" if v is None else f"{v * sc:.{nd}f}"


def main():
    global COLS, BF
    refresh = "--refresh" in sys.argv
    if "--cols" in sys.argv:   # reference first, float model second, then the GGUF names (qad_<t>, twin_<t>)
        COLS = sys.argv[sys.argv.index("--cols") + 1].split(",")
        BF = COLS[1]
    models = COLS + [f"{m}_smp{s}" for m in COLS[1:] for s in SEEDS]
    R = load(models, refresh)
    print("| Measure | Gate | " + " | ".join(COLS) + " |")
    print("|---|---|" + "---:|" * len(COLS))
    for lab, t, k, hib, sc, gate in ROWS:
        cells = []
        for m in COLS:
            g = val(R, m, t, k)
            c = fmt(g, sc)
            s = smp(R, m, t, k) if m != REF else None
            if s and t not in ("tmmlu_logit",):
                c += f" ({s[0] * sc:.1f}±{s[1] * sc:.1f})" if s[2] > 1 else f" ({s[0] * sc:.1f})"
            cells.append(c)
        print(f"| {lab} | {gate} | " + " | ".join(cells) + " |")
    print("\nCells: greedy (mean ± SD of the sampled runs at temperature 0.7, top-p 0.9, seeds 1 to 3, where run).")

    # ship rules
    print("\n## Release rules, literal, greedy figures")
    suite_bf = [val(R, BF, t, k) for t, k in SUITE]
    for kind in ("qad", "twin"):
        for tg in TARGETS:
            m = f"{kind}{TAG}_{tg}"
            if m not in COLS:
                continue
            lines, verdict = [], True
            sm = [val(R, m, t, k) for t, k in SUITE]
            ok_pairs = [(a, b) for a, b in zip(sm, suite_bf) if a is not None and b is not None]
            miss_suite = [SUITE[i] for i, (a, b) in enumerate(zip(sm, suite_bf)) if a is None or b is None]
            ratio = sum(a for a, _ in ok_pairs) / sum(b for _, b in ok_pairs) if ok_pairs else float("nan")
            # SE of the suite-mean difference from per-measure paired SEs (measures treated as independent)
            ses = [paired(R, m, BF, t, k) for t, k in SUITE]
            se_mean = math.sqrt(sum(p[1] ** 2 for p in ses if p)) / len(ses) if all(ses) else float("nan")
            bf_mean = sum(b for _, b in ok_pairs) / len(ok_pairs) if ok_pairs else float("nan")
            r1 = ratio >= KEEP[tg]
            verdict &= r1
            lines.append(f"  1. suite mean {ratio * 100:.2f}% of bf16 (rule >= {KEEP[tg] * 100:.0f}%): "
                         f"{'pass' if r1 else 'MISS'}; ratio SE about {se_mean / bf_mean * 100:.1f} points"
                         + (f"; measures missing {miss_suite}" if miss_suite else ""))
            if kind == "qad":
                tw = f"twin{TAG}_{tg}"
                below = [] if tw in COLS else ["twin not in the run"]
                for t, k, hib in TASK_HEAD:
                    a, b = val(R, m, t, k), val(R, tw, t, k)
                    if a is None or b is None:
                        continue
                    worse = (a < b) if hib else (a > b)
                    if worse:
                        p = paired(R, m, tw, t, k)
                        sa, sb = smp(R, m, t, k), smp(R, tw, t, k)
                        noise = ""
                        if p:
                            z = abs(p[0]) / p[1] if p[1] > 0 else float("inf")
                            noise = f"paired diff {p[0] * 100:+.1f} SE {p[1] * 100:.1f} (|z| {z:.1f})"
                        if sa and sb and sa[2] > 1 and sb[2] > 1:
                            noise += f"; sampled means {sa[0] * 100:.1f} vs {sb[0] * 100:.1f} (SD {sa[1] * 100:.1f}, {sb[1] * 100:.1f})"
                        below.append(f"{t}.{k} {a * 100:.1f} vs {b * 100:.1f} [{noise}]")
                pref = R.get("_pref", {})
                r2 = not below
                verdict &= r2
                lines.append(f"  2. not below the twin on any task: {'pass' if r2 else 'MISS'}"
                             + ("".join(f"\n     - {x}" for x in below)))
            loss = []
            for t, k in MATHS + TOOLX:
                a, b = val(R, m, t, k), val(R, BF, t, k)
                if a is None or b is None:
                    loss.append(f"{t}.{k} not measured"); continue
                if (b - a) * 100 > 3:
                    p = paired(R, m, BF, t, k)
                    loss.append(f"{t}.{k} {a * 100:.1f} vs bf16 {b * 100:.1f} ({(a - b) * 100:+.1f}; paired SE "
                                f"{p[1] * 100:.1f})" if p else f"{t}.{k} {(a - b) * 100:+.1f}")
            r3 = not [x for x in loss if "not measured" not in x]
            verdict &= r3
            lines.append(f"  3. at most 3 points lost on Turkish maths and tool exact: {'pass' if r3 else 'MISS'}"
                         + ("".join(f"\n     - {x}" for x in loss)))
            diffs = []
            for t, k in MATHS + TOOLX:
                a, b = val(R, m, t, k), val(R, BF, t, k)
                if a is not None and b is not None:
                    diffs.append(f"{t} {(a - b) * 100:+.1f}")
            lines.append("     vs bf16: " + ", ".join(diffs))
            print(f"\n{m}: {'SHIPS' if verdict else 'FAILS'} by the literal rule" + ("" if kind == "qad" else
                  " (rule 2 is the QAD file's comparison; a twin is judged on rules 1 and 3)"))
            print("\n".join(lines))


if __name__ == "__main__":
    main()
