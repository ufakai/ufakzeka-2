"""Checker agreement on real replies: our ifc checkers against the published IFEval checker's stored verdicts.

    python pipeline/agree.py --dir <folder with {dpo2_blend,qwen_inst}_{ifeval,ifeval_tr}.json and ifeval_v1.json>

The stored evaluation results (the object store ufakzeka-2/step6/eval_sft/<model>/ifeval*.json) hold, per prompt, the reply (cut at
2,500 characters) and the published checker's strict verdict per instruction on the full reply. For every IFEval
instruction id that has a counterpart here, the arguments are converted and our checker runs on the stored reply
(replies cut in storage are skipped). Evaluation replies are used only to test checker semantics, never for training.
Exit 1 if a type's agreement is under its floor (FLOOR, default 0.95; types whose rules differ on purpose are listed
in LOWER with the reason)."""
import argparse, collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ufakzeka2.train import ifc

REL = {"at least": "at_least", "less than": "less_than"}
MAP = {
    "punctuation:no_comma": lambda k: ("no_comma", {}),
    "change_case:english_lowercase": lambda k: ("case_lower", {}),
    "change_case:english_capital": lambda k: ("case_upper", {}),
    "detectable_format:number_highlighted_sections": lambda k: ("highlights", {"n": k["num_highlights"]}),
    "detectable_format:number_bullet_lists": lambda k: ("bullets", {"n": k["num_bullets"]}),
    "detectable_format:title": lambda k: ("title", {}),
    "detectable_format:json_format": lambda k: ("json", {}),
    "detectable_content:number_placeholders": lambda k: ("placeholders", {"n": k["num_placeholders"]}),
    "combination:two_responses": lambda k: ("two_responses", {}),
    "length_constraints:number_paragraphs": lambda k: ("paragraphs", {"n": k["num_paragraphs"]}),
    "startend:quotation": lambda k: ("quote_wrap", {}),
    "startend:end_checker": lambda k: ("end_phrase", {"phrase": k["end_phrase"]}),
    "keywords:forbidden_words": lambda k: ("kw_forbidden", {"words": k["forbidden_words"]}),
    "keywords:frequency": lambda k: ("kw_frequency", {"word": k["keyword"], "rel": REL[k["relation"]], "n": k["frequency"]}),
    "keywords:existence": lambda k: ("kw_include", {"words": k["keywords"]}),
    "keywords:letter_frequency": lambda k: ("letter_frequency", {"letter": k["letter"], "rel": REL[k["let_relation"]], "n": k["let_frequency"]}),
    "length_constraints:number_words": lambda k: ("len_words", {"rel": REL[k["relation"]], "n": k["num_words"]}),
    "length_constraints:number_sentences": lambda k: ("len_sentences", {"rel": REL[k["relation"]], "n": k["num_sentences"]}),
    "change_case:capital_word_frequency": lambda k: ("capital_words", {"rel": REL[k["capital_relation"]], "n": k["capital_frequency"]}),
    "detectable_format:multiple_sections": lambda k: ("sections", {"word": k["section_spliter"], "n": k["num_sections"]}),
    "detectable_content:postscript": lambda k: ("postscript", {"marker": k["postscript_marker"]}),
}
# Rules that differ on purpose (lower floor, reason):
LOWER = {
    "len_sentences": (0.80, "Turkish-aware splitter (ordinals, list numbers, abbreviations) against an English splitter"),
    "two_responses": (0.90, "ours also needs 5 words in each answer"),
    "capital_words": (0.85, "ours counts words of 2 or more letters (the published one counts 'I' and 'A')"),
    "kw_include": (0.90, "ours needs the keyword at a word start; the published check matches inside words"),
    "kw_frequency": (0.90, "Turkish stems match words that start with them"),
    "len_words": (0.90, "apostrophe suffixes stay in their word (\"Ankara'da\" is one word)"),
    "letter_frequency": (0.90, "Turkish case folding"),
    "case_lower": (0.90, "ours does not also require the reply to be detected as English"),
    "case_upper": (0.85, "ours does not also require the reply to be detected as English; the 5 differences are"
                         " one-word or one-line replies the published language detector rejects"),
}
FLOOR = 0.95


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    V = json.load(open(os.path.join(a.dir, "ifeval_v1.json"), encoding="utf-8"))
    KW = {(l, it["key"]): it for l in ("en", "tr") for it in V[l]}
    agree, n, dis = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    for m in ("dpo2_blend", "qwen_inst"):
        for t, lang in (("ifeval", "en"), ("ifeval_tr", "tr")):
            d = json.load(open(os.path.join(a.dir, f"{m}_{t}.json"), encoding="utf-8"))
            for it in d["items"]:
                r = it["reply"]
                if re.search(r"\.\.\.\[\d+ more chars\]$", r):
                    continue
                r = re.sub(r"^<think>\s*</think>\s*", "", r)
                src = KW[(lang, int(it["id"]))]
                for i, iid in enumerate(it["ids"]):
                    if iid not in MAP:
                        continue
                    cid, args = MAP[iid](src["kwargs"][i])
                    ours = ifc.check(cid, args, r, lang)
                    ref = bool(it["strict"][i])
                    n[cid] += 1
                    agree[cid] += ours == ref
                    if ours != ref:
                        dis[cid].append((m, lang, it["id"], ref, ours))
    bad = 0
    for cid in sorted(n):
        fl, why = LOWER.get(cid, (FLOOR, ""))
        rate = agree[cid] / n[cid]
        ok = rate >= fl
        bad += not ok
        print(f"{'ok ' if ok else 'LOW'} {cid:18s} {agree[cid]:4d}/{n[cid]:4d} = {rate:.3f} (floor {fl}) {why}")
        if not ok:
            print("     disagreements (model, lang, id, published, ours):", dis[cid][:8])
    tot = sum(agree.values()) / sum(n.values())
    print(f"overall {sum(agree.values())}/{sum(n.values())} = {tot:.3f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
