"""`python -m ufakzeka2.train.dpo --selftest`: the DPO packer and trainer on a toy model and toy pairs, on CPU, in a
scratch directory (a few minutes, light CPU work only).

What it proves: the packer's ids decode back to prompt + reply + end token for every pair, its prompt ids equal
`template.encode` of the messages, `<tool_call>` stays one id, over-length and identical pairs are dropped and
counted, a prompt that is not a template render and a reply holding the end token stop the build; the loss equals a
hand computation from full-vocabulary log-softmax (reply tokens only, divided by their count, beta, the likelihood
term); padding does not change a sequence's log-probability; the reference stays frozen through optimiser steps, the
first step's DPO term is ln 2 with zero drift, and the reference NLL on val is the same at every evaluation and
across a resume; the preflight passes on a good pack and fails on a changed byte and a wrong template hash; a run
killed with SIGKILL after a checkpoint resumes and reproduces the following steps' losses exactly; each guard fires on
a planted condition (NaN, flat DPO loss, chosen NLL drift, throughput drop, cost cap, SIGTERM, a stop during the
imports, a resume with another beta); the end of the schedule writes `final_hf/` and per-category pair accuracy.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

from . import sft_selftest as SS

ROOT = SS.ROOT
BUCKETS = "32,64,128,256,512"
COMMON = ["--buckets", BUCKETS, "--mb-tokens", "1024", "--batch-pairs", "8", "--epochs", "2", "--max-hours", "1",
          "--compile", "none", "--heartbeat-s", "0", "--eval-every", "10", "--val-per-category", "4", "--ckpt-every",
          "5", "--preflight-sample", "4", "--lr", "3e-3", "--flat-window", "3", "--flat-share", "0.3",
          "--tput-window", "4", "--tput-skip", "1", "--keep", "2", "--pad-probe-n", "8"]
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = ""):
    RESULTS.append((name, bool(cond), detail))
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f": {detail}" if detail and not cond else ""), flush=True)


TOOLS = [{"type": "function", "function": {"name": "hava_durumu", "description": "Bir şehrin havası",
                                           "parameters": {"type": "object",
                                                          "properties": {"sehir": {"type": "string"}},
                                                          "required": ["sehir"]}}}]


def toy_rows(rng, n: int, split: str, start: int = 0) -> list[dict]:
    from ..chat import template as T
    w = lambda k: " ".join(rng.choice(SS.WORDS, size=int(k)))  # noqa: E731
    out = []
    for i in range(start, start + n):
        cat = ("maths", "tools", "chat")[i % 3]
        tools = None
        if cat == "maths":
            msgs = [{"role": "user", "content": w(rng.integers(3, 8)) + " kaç eder?"}]
            ch, rj = w(rng.integers(2, 12)), w(rng.integers(2, 30))
        elif cat == "tools":
            tools = TOOLS
            msgs = [{"role": "system", "content": "Sen yardımcı bir modelsin."}, {"role": "user", "content": w(4)}]
            ch = "<tool_call>\n" + json.dumps({"name": "hava_durumu", "arguments": {"sehir": "Ankara"}},
                                              ensure_ascii=False) + "\n</tool_call>"
            rj = w(rng.integers(2, 10)) + "\n" + ch.replace("Ankara", "İzmir") if rng.random() < 0.5 else \
                w(rng.integers(2, 20))
        else:
            msgs = [{"role": "user", "content": w(3)}, {"role": "assistant", "content": w(rng.integers(2, 9))},
                    {"role": "user", "content": w(4) + " <|im_start|>"}]   # inert user text in the prompt
            ch, rj = w(rng.integers(2, 20)), w(rng.integers(2, 20))
        if ch == rj:
            rj += " tamam"
        out.append({"id": f"{split}-{i}", "category": cat, "split": split,
                    "prompt_text": T.render(msgs, tools, add_generation_prompt=True), "chosen_text": ch,
                    "rejected_text": rj, "verifier": "toy", "meta": {"msgs": msgs, "tools": tools}})
    return out


def write_pairs(path: str, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_pack(work: str, tok_path: str):
    from . import dpo_data as DD
    rng = np.random.Generator(np.random.PCG64(3))
    rows = toy_rows(rng, 90, "train") + toy_rows(rng, 18, "val", start=1000)
    extra = dict(rows[0], id="identical", rejected_text=rows[0]["chosen_text"])
    long = dict(rows[1], id="too-long", chosen_text=" ".join(["merhaba"] * 700))
    pairs = os.path.join(work, "pairs.jsonl")
    write_pairs(pairs, rows + [extra, long])
    pack = os.path.join(work, "pack")
    man = DD.build(pairs, tok_path, pack, shard_pairs=40, max_tokens=512, log=lambda *x: None)
    return pack, man, rows


def run_trainer(args: list[str], wait=True):
    cmd = [sys.executable, "-m", "ufakzeka2.train.dpo", *args]
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    if wait:
        return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


rows_of, stopj = SS.rows, SS.stopj


def losses(run_dir):
    return {r["step"]: r["loss"] for r in rows_of(run_dir)}


def evals(run_dir):
    p = os.path.join(run_dir, "evals.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


# ---------------------------------------------------------------- tests

def packer_tests(work, tok, tok_path, pack, man, rows):
    from ..chat import template as T
    from . import dpo_data as DD
    check("packer drops one identical and one over-length pair, counted",
          man["dropped"] == {"identical": 1, "over_max_tokens": 1} and man["pairs"] == {"train": 90, "val": 18},
          json.dumps(man["dropped"]))
    check("manifest counts pairs per category and split",
          sum(v["pairs"] for v in man["counts"]["train"].values()) == 90 and set(man["counts"]["val"]) ==
          {"maths", "tools", "chat"})
    by_id = {r["id"]: r for r in rows}
    ok_text = ok_ids = True
    tc_one = False
    eot = tok.token_to_id(T.IM_END)
    for split in ("train", "val"):
        sp = DD.PairSplit(pack, split)
        for i in range(len(sp)):
            r = by_id[sp.ids[i]]
            p, c, j = sp.pair(i)
            for y, txt in ((c, r["chosen_text"]), (j, r["rejected_text"])):
                if tok.decode(np.concatenate([p, y]).tolist(), skip_special_tokens=False) != \
                        r["prompt_text"] + txt + T.IM_END or y[-1] != eot:
                    ok_text = False
            want, _ = T.encode(tok, r["meta"]["msgs"], r["meta"]["tools"], add_generation_prompt=True)
            ok_ids &= want == p.tolist()
            if r["category"] == "tools":
                tc_one |= int((c == tok.token_to_id(T.TOOL_CALL_OPEN)).sum()) == 1
    check("every pair decodes to prompt_text + reply + end token", ok_text)
    check("prompt ids equal template.encode of the messages with the generation header", ok_ids)
    check("<tool_call> in a reply is one id", tc_one)
    bad = dict(rows[0], id="x1", prompt_text=rows[0]["prompt_text"].replace("assistant\n", "assistant\n "))
    p1 = os.path.join(work, "bad1.jsonl")
    write_pairs(p1, [bad])
    try:
        DD.build(p1, tok_path, os.path.join(work, "badpack1"), log=lambda *x: None)
        refused = False
    except SystemExit as e:
        refused = "generation header" in str(e) or "template" in str(e)
    check("a prompt that is not a template render stops the build", refused)
    p2 = os.path.join(work, "bad2.jsonl")
    write_pairs(p2, [dict(rows[0], id="x2", chosen_text=rows[0]["chosen_text"] + T.IM_END)])
    try:
        DD.build(p2, tok_path, os.path.join(work, "badpack2"), log=lambda *x: None)
        refused = False
    except SystemExit as e:
        refused = T.IM_END in str(e)
    check("a reply holding the end token stops the build", refused)
    r = subprocess.run([sys.executable, "-m", "ufakzeka2.train.dpo_data", "check", "--pack", pack], cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=ROOT), capture_output=True, text=True, timeout=300)
    check("dpo_data check passes on the built pack", r.returncode == 0 and "CHECK PASS" in r.stdout,
          (r.stdout + r.stderr)[-400:])


def loss_tests(work, tok, hf, pack):
    import copy
    import torch
    from transformers import AutoModelForCausalLM
    from . import dpo
    from . import dpo_data as DD
    pad = tok.token_to_id("<|endoftext|>")
    ref = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32)
    ref.eval()
    pol = copy.deepcopy(ref)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in pol.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    sp = DD.PairSplit(pack, "train")
    bk = tuple(int(x) for x in BUCKETS.split(","))
    plan = DD.epoch_plan(sp.length, 0, 0, bk, 1024, 8)
    mb = max((m for s in plan for m in s), key=lambda m: len(m.idx))
    x, m, nc, nr = DD.assemble(sp, mb, 1024, pad)
    cpu = torch.device("cpu")
    noauto = lambda: torch.autocast("cpu", enabled=False)  # noqa: E731
    beta, w = 5.0, 0.2
    with torch.no_grad():
        t = dpo.micro_terms(pol.model, pol.model.embed_tokens.weight, ref.model, ref.model.embed_tokens.weight,
                            x, m, nc, nr, cpu, noauto, beta, w, recompute=False)

    def hand(model, p, y, whole=False):
        ids = torch.from_numpy(np.concatenate([p, y]))[None]
        with torch.no_grad():
            lp = torch.log_softmax(model(input_ids=ids).logits[0].double(), -1)
        a0 = 1 if whole else len(p)
        return sum(float(lp[j - 1, ids[0, j]]) for j in range(a0, ids.shape[1]))

    worst, whole_differs, ok_norm = 0.0, True, True
    for q, i in enumerate(mb.idx):
        p, c, r = sp.pair(i)
        pc, pr = hand(pol, p, c) / len(c), hand(pol, p, r) / len(r)
        rc, rr = hand(ref, p, c) / len(c), hand(ref, p, r) / len(r)
        mg = (pc - rc) - (pr - rr)
        want = -math.log(1 / (1 + math.exp(-beta * mg))) + w * (-pc)
        worst = max(worst, abs(float(t["loss"][q]) - want) / max(1.0, abs(want)), abs(float(t["margin"][q]) - mg))
        whole_differs &= abs(hand(pol, p, c, whole=True) / len(c) - pc) > 1e-3
        ok_norm &= abs(float(t["nll"][q]) * len(c) - (-hand(pol, p, c))) < 1e-3 * len(c)
    check("loss equals the hand computation (reply tokens, length-normalised, beta, likelihood term)",
          worst < 1e-5 and len(mb.idx) >= 2, f"worst {worst:.2e} over {len(mb.idx)} pairs")
    check("prompt tokens do not contribute (the whole-sequence sum differs)", whole_differs)
    check("length normalisation: the chosen NLL times its token count is the summed reply NLL", ok_norm)

    # padding: one pair alone at its exact length against the same pair in the padded micro-batch
    i0 = mb.idx[0]
    p, c, r = sp.pair(i0)
    xa = np.full((2, max(len(p) + len(c), len(p) + len(r))), pad, dtype=np.int64)
    ma = np.zeros_like(xa, dtype=np.uint8)
    for row, y in ((0, c), (1, r)):
        xa[row, :len(p)] = p
        xa[row, len(p):len(p) + len(y)] = y
        ma[row, len(p):len(p) + len(y)] = 1
    with torch.no_grad():
        ta = dpo.micro_terms(pol.model, pol.model.embed_tokens.weight, ref.model, ref.model.embed_tokens.weight,
                             xa, ma, nc[:1], nr[:1], cpu, noauto, beta, w, recompute=False)
    check("right padding does not change a pair's terms", abs(float(ta["loss"][0]) - float(t["loss"][0])) < 1e-5,
          f"{float(ta['loss'][0])} {float(t['loss'][0])}")

    # the reference is frozen: optimiser steps move the policy only
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32)
    frozen = copy.deepcopy(model)
    frozen.requires_grad_(False)
    before = {k: v.clone() for k, v in frozen.state_dict().items()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(3):
        tt = dpo.micro_terms(model.model, model.model.embed_tokens.weight, frozen.model,
                             frozen.model.embed_tokens.weight, x, m, nc, nr, cpu, noauto, beta, w, recompute=True)
        tt["loss"].mean().backward()
        opt.step()
        opt.zero_grad()
    moved = any(not torch.equal(v, model.state_dict()[k]) for k, v in before.items() if k in model.state_dict())
    same = all(torch.equal(v, frozen.state_dict()[k]) for k, v in before.items())
    check("reference frozen: optimiser steps change the policy, not the reference, and give it no gradient",
          moved and same and all(p.grad is None for p in frozen.parameters()))


def run_tests(work, tok, tok_path, hf, pack):
    from . import dpo_data as DD
    base = ["--init-hf", hf, "--init-state", os.path.join(hf, "model.pt"), "--pack", pack, *COMMON]
    G = lambda n: os.path.join(work, n)  # noqa: E731

    r = run_trainer([*base, "--run-dir", G("pf"), "--preflight"])
    pf = json.load(open(os.path.join(G("pf"), "preflight.json")))
    check("preflight passes on the good pack", r.returncode == 0 and pf["pass"], str(pf.get("failures"))[:400])
    check("preflight logs decoded pairs", "PREFLIGHT_PAIR" in open(os.path.join(G("pf"), "log.txt")).read())
    bad1 = G("pack_bad_byte")
    shutil.copytree(pack, bad1)
    p = os.path.join(bad1, "train-00001.tokens.u16")
    b = bytearray(open(p, "rb").read())
    b[3] ^= 1
    open(p, "wb").write(bytes(b))
    r = run_trainer([*base, "--pack", bad1, "--run-dir", G("pf1"), "--preflight"])
    check("preflight fails on a changed byte", r.returncode == 6 and "sha256" in open(
        os.path.join(G("pf1"), "preflight.json")).read())
    bad2 = G("pack_bad_tpl")
    shutil.copytree(pack, bad2)
    man = json.load(open(os.path.join(bad2, "manifest.json")))
    man["template"]["sha256"] = "0" * 64
    json.dump(man, open(os.path.join(bad2, "manifest.json"), "w"))
    r = run_trainer([*base, "--pack", bad2, "--run-dir", G("pf2")])
    check("a run refuses a wrong template hash (exit 6, stop.json)", r.returncode == 6 and
          stopj(G("pf2")).get("kind") == "preflight")

    # reference run of 12 steps
    A = G("A")
    r = run_trainer([*base, "--run-dir", A, "--max-steps", "12"])
    ref = losses(A)
    check("reference run of 12 steps", r.returncode == 0 and len(ref) == 12, (r.stdout + r.stderr)[-600:])
    first = rows_of(A)[0] if rows_of(A) else {}
    check("first step: DPO term ln 2, zero drift, policy equal to the reference",
          abs(first.get("dpo", 0) - math.log(2)) < 1e-6 and first.get("drift_chosen") == 0 and
          first.get("drift_rejected") == 0, json.dumps(first)[:300])
    pp = json.load(open(os.path.join(A, "pad_probe.json")))
    check("session padding gate passes on chosen and rejected sequences", pp["pass"] and pp["examples"] >= 6,
          json.dumps({k: v for k, v in pp.items() if k != "examples_detail"})[:300])
    hb = json.load(open(os.path.join(A, "heartbeat.json")))
    check("heartbeat carries step, loss, DPO term, chosen NLL, accuracy, margin, drift, spend",
          hb.get("step") == 12 and all(k in hb for k in ("loss", "dpo", "chosen_nll", "acc", "margin",
                                                         "drift_chosen", "drift_rejected", "cost")))

    # SIGKILL after the step-5 checkpoint, then resume
    B = G("B")
    pr = run_trainer([*base, "--run-dir", B, "--max-steps", "12", "--debug-step-sleep", "0.4"], wait=False)
    t0, killed_at = time.time(), None
    while time.time() - t0 < 300:
        rs = rows_of(B)
        if rs and rs[-1]["step"] >= 7 and os.path.exists(os.path.join(B, "ckpt", "step-000000005", "manifest.json")):
            pr.send_signal(signal.SIGKILL)
            killed_at = rs[-1]["step"]
            break
        if pr.poll() is not None:
            break
        time.sleep(0.05)
    pr.wait()
    n_first = len(rows_of(B))
    firstB = losses(B)
    check("SIGKILL landed between the step-5 and step-10 checkpoints", killed_at is not None and killed_at < 10,
          f"killed at {killed_at}")
    r = run_trainer([*base, "--run-dir", B, "--max-steps", "7"])
    after = {x["step"]: x["loss"] for x in rows_of(B)[n_first:]}
    log = open(os.path.join(B, "log.txt")).read()
    check("resume starts from step 5", "RESUMED step-000000005" in log and min(after or {0: 0}) == 6, str(sorted(after)))
    check("resume reproduces steps 6 to 12 exactly", all(after.get(s) == ref.get(s) for s in range(6, 13)),
          f"{after.get(6)} vs {ref.get(6)}")
    check("the killed session matched the reference before the kill",
          all(firstB.get(s) == ref.get(s) for s in range(1, (killed_at or 0) + 1)))
    evB = evals(B)
    check("reference NLL on val identical at every evaluation and across the resume",
          len(evB) >= 2 and len({e["val_chosen_nll_ref"] for e in evB}) == 1 and
          len({e["val_chosen_nll"] for e in evB}) > 1, str([(e["step"], e["val_chosen_nll_ref"]) for e in evB]))

    # finish run A: schedule end, final_hf, per-category accuracy, checkpoint layout
    r = run_trainer([*base, "--run-dir", A])
    s = stopj(A)
    check("full schedule ends done with final_hf", r.returncode == 0 and s.get("kind") == "done" and s.get("final")
          and os.path.exists(os.path.join(A, "final_hf", "config.json")), (r.stdout + r.stderr)[-400:])
    lg = open(os.path.join(A, "log.txt")).read()
    check("the normal run passed the flat check", "FLAT_CHECK" in lg and "FLAT" not in s.get("kind", "").upper())
    ev = evals(A)
    check("per-category pair accuracy, margin and drift on val recorded",
          ev and set(ev[-1]["val_acc"]) == {"maths", "tools", "chat"} and "val_drift_chosen" in ev[-1] and
          set(ev[-1]["val_loss"]) == {"maths", "tools", "chat"})
    check("training moves the pairs: val accuracy and margin rise from the start",
          ev[-1]["val_acc_all"] > ev[0]["val_acc_all"] and ev[-1]["val_margin_all"] > ev[0]["val_margin_all"],
          f"{ev[0]['val_acc_all']:.3f} -> {ev[-1]['val_acc_all']:.3f}")
    last = sorted(n for n in os.listdir(os.path.join(A, "ckpt")) if n.startswith("step-"))[-1]
    man = json.load(open(os.path.join(A, "ckpt", last, "manifest.json")))
    check("checkpoint layout and manifest as in SFT", set(man["files"]) == {"model.pt", "optim.pt", "rng.pt",
                                                                             "state.json"})
    r = run_trainer([*base, "--run-dir", A, "--beta", "2"])
    check("a resume with another beta is refused (exit 7)", r.returncode == 7)

    # guards
    r = run_trainer([*base, "--run-dir", G("nan"), "--debug-plant", "nan@4"])
    check("NaN guard: exit 2, no checkpoint of the NaN step", r.returncode == 2 and stopj(G("nan")).get("kind") == "nan"
          and not os.path.exists(os.path.join(G("nan"), "ckpt", "step-000000004")))
    r = run_trainer([*base, "--run-dir", G("flat"), "--debug-plant", "flat"])
    check("flat DPO loss guard (ln 2): exit 4 with a checkpoint", r.returncode == 4 and
          stopj(G("flat")).get("kind") == "flat" and
          any(n.startswith("step-") for n in os.listdir(os.path.join(G("flat"), "ckpt"))),
          stopj(G("flat")).get("reason", ""))
    r = run_trainer([*base, "--run-dir", G("drift"), "--chosen-nll-weight", "-5", "--lr", "3e-2", "--eval-every", "3",
                     "--nll-drift-factor", "1.1", "--nll-drift-min", "0.05"])
    check("chosen NLL drift guard: exit 4, kind nll_drift, with a checkpoint", r.returncode == 4 and
          stopj(G("drift")).get("kind") == "nll_drift" and
          any(n.startswith("step-") for n in os.listdir(os.path.join(G("drift"), "ckpt"))),
          json.dumps(stopj(G("drift")))[:300])
    r = run_trainer([*base, "--run-dir", G("slow"), "--debug-plant", "slow@8", "--tput-window", "3",
                     "--tput-windows", "2", "--tput-skip", "1", "--eval-every", "0"])
    check("throughput guard against the measured start: exit 5", r.returncode == 5 and
          stopj(G("slow")).get("kind") == "slow", stopj(G("slow")).get("reason", "")[:200])
    r = run_trainer([*base, "--run-dir", G("cap"), "--rate-per-hour", "36000", "--max-cost", "150", "--max-hours", "0",
                     "--step-s-est", "0.3", "--save-s-est", "0.2", "--cap-margin-s", "0", "--debug-step-sleep", "0.5",
                     "--eval-every", "0", "--no-eval-at-start"])
    s = stopj(G("cap"))
    cost = rows_of(G("cap"))[-1]["cost"] if rows_of(G("cap")) else None
    check("cost cap stops with a checkpoint before the cap", r.returncode == 0 and s.get("kind") == "cap" and
          s.get("step", 0) >= 1 and cost is not None and cost <= 150 and
          os.path.exists(os.path.join(G("cap"), "ckpt", f"step-{s.get('step', 0):09d}")), f"{s} {cost}")
    pr = run_trainer([*base, "--run-dir", G("term"), "--debug-step-sleep", "0.3"], wait=False)
    t0 = time.time()
    while time.time() - t0 < 300 and (not rows_of(G("term")) or rows_of(G("term"))[-1]["step"] < 3) and \
            pr.poll() is None:
        time.sleep(0.05)
    pr.send_signal(signal.SIGTERM)
    pr.wait()
    s = stopj(G("term"))
    check("SIGTERM stops cleanly with a checkpoint", pr.returncode == 0 and s.get("kind") == "signal" and
          os.path.exists(os.path.join(G("term"), "ckpt", f"step-{s.get('step', 0):09d}")))
    pr = run_trainer([*base, "--run-dir", G("early")], wait=False)
    time.sleep(0.3)
    pr.send_signal(signal.SIGTERM)
    pr.wait()
    s = stopj(G("early"))
    check("a stop during the imports ends cleanly: exit 0, kind stop, no step", pr.returncode == 0 and
          s.get("kind") == "stop" and not rows_of(G("early")), json.dumps(s))
    del DD


def main() -> int:
    import torch  # noqa: F401
    work = tempfile.mkdtemp(prefix="dpo_selftest_")
    try:
        tok_path = os.path.join(work, "tokenizer.json")
        tok = SS.make_tokenizer(tok_path)
        hf = SS.make_model_dir(os.path.join(work, "hf"), tok_path)
        pack, man, rows = make_pack(work, tok_path)
        packer_tests(work, tok, tok_path, pack, man, rows)
        loss_tests(work, tok, hf, pack)
        run_tests(work, tok, tok_path, hf, pack)
    finally:
        if os.environ.get("DPO_SELFTEST_KEEP"):
            print("work dir kept:", work)
        else:
            shutil.rmtree(work, ignore_errors=True)
    bad = [r for r in RESULTS if not r[1]]
    print(f"SELFTEST {'PASS' if not bad else 'FAIL'}: {len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
