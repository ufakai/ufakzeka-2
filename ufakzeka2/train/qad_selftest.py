"""`python -m ufakzeka2.train.qad --selftest`: the QAD packer and trainer on a toy Qwen3.5 model and a toy pack, on CPU,
in a scratch directory (a few minutes of light CPU work).

What it proves: the packer writes the SFT pack layout with the reply as the loss mask, counts over-length drops and
stops on a duplicate id or an unknown mode; the preflight passes on a good pack and fails on a changed byte; the KL of
a micro-batch equals a hand computation from full-vocabulary log-softmax over the reply positions with the student's
weights quantised; a full run lowers the validation KL below the plain quantisation of the start model, keeps the
teacher frozen (its NLL is the same at every evaluation), writes final_hf with the master weights (not the quantised
ones, no cache buffers) and the export commands; a run killed with SIGKILL after a checkpoint resumes and reproduces
the following steps' losses exactly, with the exact simulator and with cached scales; each guard fires on a planted
condition (NaN, flat KL, KL rise, cost cap, a missing or failing verify report, a resume with another learning rate);
the release options run with an importance matrix and record it in the export commands.

The bit-for-bit equality of the simulator with llama.cpp is tested in tests/quant (it needs the pinned llama.cpp
build); this selftest needs only the training image.
"""

from __future__ import annotations

import gzip
import json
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
BUCKETS = "32,64,128"
COMMON = ["--buckets", BUCKETS, "--mb-tokens", "256", "--batch-tokens", "512", "--epochs", "2", "--max-hours", "1",
          "--compile", "none", "--heartbeat-s", "0", "--eval-every", "5", "--val-per-family", "3", "--ckpt-every",
          "4", "--lr", "3e-5", "--warmup-frac", "0.1", "--flat-window", "3", "--flat-start-steps", "2",
          "--flat-share", "0.3", "--tput-window", "4", "--tput-skip", "1", "--keep", "2", "--pad-probe-n", "8",
          "--kl-chunk", "64", "--sim-chunk-elems", "262144", "--group", "64"]
RESULTS: list[tuple[str, bool, str]] = []
MODES = ("chat", "spoken", "tools", "no_tool", "grounded", "maths", "code")


def check(name: str, cond: bool, detail: str = ""):
    RESULTS.append((name, bool(cond), detail))
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f": {detail}" if detail and not cond else ""), flush=True)


def make_model_dir(d: str, tok_path: str):
    import torch
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
    from ..quant import toy
    V = Tokenizer.from_file(tok_path).get_vocab_size()
    m = toy.model(seed=0, n_layers=4, vocab=V)
    m.save_pretrained(d, safe_serialization=True)
    PreTrainedTokenizerFast(tokenizer_file=tok_path, eos_token="<|endoftext|>", pad_token="<|pad|>").save_pretrained(d)
    torch.save({k: v.detach().clone() for k, v in m.state_dict().items() if k != "lm_head.weight"},
               os.path.join(d, "model.pt"))
    return d


def write_rows(path: str, V: int, rng, n_train=70, n_val=21, extra=()):
    rows = []
    for split, n in (("train", n_train), ("val", n_val)):
        for i in range(n):
            p = rng.integers(0, V, int(rng.integers(4, 30))).tolist()
            r = rng.integers(0, V, int(rng.integers(3, 60))).tolist()
            rows.append({"id": f"{split}-{i}", "mode": MODES[i % len(MODES)], "split": split, "prompt_ids": p,
                         "reply_ids": r})
    rows += list(extra)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_trainer(args: list[str], wait=True):
    cmd = [sys.executable, "-m", "ufakzeka2.train.qad", *args]
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    if wait:
        return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def rows(run_dir):
    p = os.path.join(run_dir, "train.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def evals(run_dir):
    p = os.path.join(run_dir, "evals.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def stopj(run_dir):
    p = os.path.join(run_dir, "stop.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def unit_tests(work, tok_path, hf, pack):
    import torch
    from ..quant import qad_sim as QS
    from ..quant import type_map as TM
    from . import qad as Q
    from . import qad_data as QD
    from . import sft_data as D
    # packer refusals and drops
    V = json.load(open(os.path.join(hf, "config.json")))["vocab_size"]
    rng = np.random.default_rng(5)
    for name, extra in (("duplicate id", [{"id": "train-0", "mode": "chat", "split": "train", "prompt_ids": [1],
                                           "reply_ids": [2]}]),
                        ("unknown mode", [{"id": "x", "mode": "poetry", "split": "train", "prompt_ids": [1],
                                           "reply_ids": [2]}])):
        p = os.path.join(work, "bad.jsonl.gz")
        write_rows(p, V, rng, 5, 2, extra)
        try:
            QD.build(p, tok_path, os.path.join(work, "bad_pack"))
            check(f"packer stops on a {name}", False)
        except ValueError:
            check(f"packer stops on a {name}", True)
        shutil.rmtree(os.path.join(work, "bad_pack.tmp"), ignore_errors=True)
    man = json.load(open(os.path.join(pack, "manifest.json")))
    check("over-length samples dropped and counted", man["drops"]["over_max_tokens"] == 2, json.dumps(man["drops"]))
    tr = D.PackSplit(pack, "train")
    i = 0
    t, m = tr.example(i)
    check("the loss mask is the reply", int(m.sum()) > 0 and m[0] == 0 and m[-1] == 1 and
          np.all(np.diff(m.astype(int)) >= 0))
    splits = {"train": tr, "val": D.PackSplit(pack, "val")}
    pf = QD.preflight(pack, os.path.join(hf, "tokenizer.json"), splits, V, log=lambda *a: None)
    check("preflight passes on the good pack", pf["pass"], json.dumps(pf["failures"]))
    bad = os.path.join(work, "pack_bad")
    shutil.copytree(pack, bad)
    f0 = sorted(x for x in os.listdir(bad) if x.endswith(".tokens.u16"))[0]
    b = bytearray(open(os.path.join(bad, f0), "rb").read())
    b[3] ^= 1
    open(os.path.join(bad, f0), "wb").write(bytes(b))
    pf = QD.preflight(bad, os.path.join(hf, "tokenizer.json"), splits, V, log=lambda *a: None)
    check("preflight fails on a changed byte", not pf["pass"])

    # the KL of a micro-batch against a hand computation (fp32, quantised student, frozen teacher)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32)
    model.config.use_cache = False
    teacher = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32).to(torch.bfloat16)
    teacher.config.use_cache = False
    plan = QS.QuantPlan(model, json.load(open(os.path.join(hf, "config.json"))), TM.TARGETS["q4_k_m"], cache=False)
    stash = plan.apply(exact=True)
    mb = D.Micro(64, tuple(range(4)))
    x, mm = D.assemble(tr, mb, 256, 0)
    import torch.nn.functional as F
    from . import sft as S
    inp, tgt, sel, n = S.to_device(x, mm, torch.device("cpu"))
    off = lambda: torch.autocast("cpu", enabled=False)  # noqa: E731
    with torch.no_grad():
        got = Q.micro_kl_sum(model.model, model.model.embed_tokens.weight, teacher.model,
                             teacher.model.embed_tokens.weight, inp, sel, off, 7, False).item() / n
        ls = F.log_softmax(model(input_ids=inp).logits.float(), -1).reshape(-1, V)[sel]
        lt = F.log_softmax(teacher(input_ids=inp).logits.float(), -1).reshape(-1, V)[sel]
        want = (lt.exp() * (lt - ls)).sum(-1).mean().item()
    check("micro-batch KL equals the hand computation", abs(got - want) <= 1e-5 * max(1e-6, abs(want)),
          f"{got} vs {want}")
    plan.restore(stash)


def run_tests(work, tok_path, hf, pack, imat):
    base = ["--init-hf", hf, "--init-state", os.path.join(hf, "model.pt"), "--pack", pack, *COMMON]
    plain = ["--target", "q4_k_m", "--no-verify-gate"]

    # ---- a full run, exact simulator
    rd = os.path.join(work, "runs", "full")
    r = run_trainer([*base, *plain, "--run-dir", rd])
    st = stopj(rd)
    check("full run exits 0 with the schedule done", r.returncode == 0 and st.get("kind") == "done",
          (r.stdout + r.stderr)[-1500:])
    ev = evals(rd)
    check("evaluation at step 0 and at the end, KL and agreement per mode",
          len(ev) >= 2 and ev[0]["step"] == 0 and set(ev[0]["val_kl"]) == set(MODES) and "val_agree_all" in ev[-1])
    if len(ev) >= 2:
        check("QAD lowers the validation KL below the plain quantisation",
              ev[-1]["val_kl_all"] < ev[0]["val_kl_all"], f"{ev[0]['val_kl_all']} -> {ev[-1]['val_kl_all']}")
        check("the teacher stays frozen (its NLL equal at every evaluation)",
              len({round(e["val_nll_teacher_all"], 10) for e in ev}) == 1)
    tr = rows(rd)
    check("train rows carry the simulator time and every step is exact", tr and all(x["sim_exact"] for x in tr) and
          all("sim_s" in x for x in tr))
    fh = os.path.join(rd, "final_hf")
    ex = json.load(open(os.path.join(rd, "export.json"))) if os.path.exists(os.path.join(rd, "export.json")) else {}
    check("final_hf and the export commands written", os.path.isdir(fh) and len(ex.get("commands", [])) == 3 and
          "--no-mtp" in ex["commands"][0] and "Q4_K_M" in ex["commands"][1])
    if os.path.isdir(fh):
        import torch
        from safetensors.torch import load_file
        sd = {}
        for f in os.listdir(fh):
            if f.endswith(".safetensors"):
                sd.update(load_file(os.path.join(fh, f)))
        ck = sorted(x for x in os.listdir(os.path.join(rd, "ckpt")) if x.startswith("step-"))[-1]
        msd = torch.load(os.path.join(rd, "ckpt", ck, "model.pt"), map_location="cpu", weights_only=True)
        k = "model.layers.0.mlp.down_proj.weight"
        check("final_hf holds the masters in bf16 (not the quantised weights), no cache buffers",
              torch.equal(sd[k], msd[k].to(torch.bfloat16)) and not any("qad_cache" in x for x in sd))
        check("the masters moved off their quantised values (straight-through updates)",
              any("qad_cache" in x for x in msd) is False and not torch.equal(
                  msd[k], torch.load(os.path.join(hf, "model.pt"), weights_only=True)[k]))

    # ---- kill and resume, exact and cached
    for mode, extra in (("exact", []), ("cached", ["--sim-refresh-every", "2"])):
        rk = os.path.join(work, "runs", f"kill_{mode}")
        args = [*base, *plain, *extra, "--run-dir", rk, "--ckpt-at", "3", "--ckpt-every", "100", "--eval-every", "0",
                "--debug-step-sleep", "0.3"]
        p = run_trainer(args, wait=False)
        ck3 = os.path.join(rk, "ckpt", "step-000000003", "manifest.json")
        t0 = time.time()
        while time.time() - t0 < 600:
            rr = rows(rk)
            if rr and rr[-1]["step"] >= 6 and os.path.exists(ck3):
                break
            if p.poll() is not None:
                break
            time.sleep(0.2)
        p.send_signal(signal.SIGKILL)
        p.wait()
        first = {x["step"]: x["loss"] for x in rows(rk)}
        n_first = len(rows(rk))
        r = run_trainer([*args[:-2], "--max-steps", "3"])
        after = {x["step"]: x["loss"] for x in rows(rk)[n_first:]}
        same = [s for s in (4, 5, 6) if s in first and s in after]
        check(f"{mode}: a SIGKILL after the step-3 checkpoint resumes and repeats steps 4 to 6 exactly",
              r.returncode == 0 and len(same) == 3 and all(first[s] == after[s] for s in same),
              f"{first} / {after} / {(r.stdout + r.stderr)[-800:]}")
        if mode == "cached":
            rr = rows(rk)
            check("cached: the exact search runs every 2 steps and its drift is recorded",
                  [x["sim_exact"] for x in rr[:4]] == [True, False, True, False] and "sim_drift" in rr[2])

    # ---- guards
    def guard(name, extra, want_rc, want_kind=None):
        g = os.path.join(work, "runs", "g_" + name.replace(" ", "_"))
        r = run_trainer([*base, *extra, "--run-dir", g])
        st = stopj(g)
        ok = r.returncode == want_rc and (want_kind is None or st.get("kind") == want_kind)
        check(f"guard: {name}", ok, f"rc {r.returncode} stop {st} {(r.stdout + r.stderr)[-600:]}")
        return g

    guard("NaN loss", [*plain, "--debug-plant", "nan@3"], 2, "nan")
    guard("flat KL", [*plain, "--debug-plant", "flat"], 4, "flat")
    guard("KL rise", [*plain, "--kl-rise-factor", "0.01"], 4, "kl_rise")
    guard("cost cap", [*plain, "--max-hours", "0", "--rate-per-hour", "3600", "--max-cost", "30"], 0, "cap")
    guard("verify report missing", ["--target", "q4_k_m"], 6, "preflight")
    bad = os.path.join(work, "verify_bad.json")
    json.dump({"pass": False, "failures": ["x"], "options": {}, "pin": "?"}, open(bad, "w"))
    guard("verify report failing", ["--target", "q4_k_m", "--verify-report", bad], 6, "preflight")
    from ..quant import ggml_sim as G
    from ..quant import type_map as TM
    good = os.path.join(work, "verify_good.json")
    o = TM.TARGETS["q4_k_m"]
    json.dump({"pass": True, "failures": [], "options": vars(o) | {"tensor_types": list(o.tensor_types)},
               "pin": G.PIN}, open(good, "w"))
    g = os.path.join(work, "runs", "g_verify_good")
    r = run_trainer([*base, "--target", "q4_k_m", "--verify-report", good, "--run-dir", g, "--preflight"])
    check("a passing verify report for these options lets the preflight pass", r.returncode == 0,
          (r.stdout + r.stderr)[-600:])
    r = run_trainer([*base, "--target", "q3_k_m", "--verify-report", good, "--run-dir", g + "_q3", "--preflight"])
    check("a verify report for other options fails the preflight", r.returncode == 6)
    gc = os.path.join(work, "runs", "g_config")
    run_trainer([*base, *plain, "--run-dir", gc, "--max-steps", "2", "--eval-every", "0"])
    r = run_trainer([*base, *plain, "--run-dir", gc, "--lr", "1e-4", "--eval-every", "0"])
    check("guard: resume with another learning rate refused", r.returncode == 7 and stopj(gc).get("kind") == "config")
    r = run_trainer([*base, *plain, "--run-dir", gc, "--sim-refresh-every", "3", "--eval-every", "0"])
    check("guard: resume with other simulator settings refused (exit 7, before loading other cache buffers)",
          r.returncode == 7 and stopj(gc).get("kind") == "config", (r.stdout + r.stderr)[-600:])

    # ---- release options: importance matrix, Q8_0 embeddings, Q4_0 ffn_down, cached scales
    rq = os.path.join(work, "runs", "q4_0_release")
    r = run_trainer([*base, "--target", "q4_0", "--release-options", "--imatrix", imat, "--no-verify-gate",
                     "--sim-refresh-every", "3", "--run-dir", rq])
    ex = json.load(open(os.path.join(rq, "export.json"))) if os.path.exists(os.path.join(rq, "export.json")) else {}
    check("release options run to the end with the importance matrix and record it in the export commands",
          r.returncode == 0 and ex.get("imatrix") == imat and "--token-embedding-type q8_0" in ex["commands"][1]
          and "--tensor-type ffn_down=q4_0" in ex["commands"][1] and "--imatrix" in ex["commands"][1],
          (r.stdout + r.stderr)[-1200:])


def main() -> int:
    work = tempfile.mkdtemp(prefix="qad_selftest_")
    try:
        from tokenizers import Tokenizer
        from ..quant import imatrix as IM
        from ..quant import type_map as TM
        from . import qad_data as QD
        tok_path = os.path.join(work, "tokenizer.json")
        SS.make_tokenizer(tok_path)
        hf = make_model_dir(os.path.join(work, "hf"), tok_path)
        V = Tokenizer.from_file(tok_path).get_vocab_size()
        rng = np.random.default_rng(0)
        long = [{"id": f"long-{i}", "mode": "chat", "split": "train", "prompt_ids": [1] * 100, "reply_ids": [2] * 80}
                for i in range(2)]
        rows_p = os.path.join(work, "rows.jsonl.gz")
        write_rows(rows_p, V, rng, extra=long)
        pack = os.path.join(work, "pack")
        QD.build(rows_p, os.path.join(hf, "tokenizer.json"), pack, shard_rows=40, max_tokens=129)
        cfg = json.load(open(os.path.join(hf, "config.json")))
        imat = os.path.join(work, "toy.imatrix")
        IM.write(imat, {t.name: (rng.gamma(0.5, 2.0, t.ne[0]) + 1e-4).astype(np.float32)
                        for t in TM.qwen35_layout(cfg) if len(t.ne) == 2 and t.dtype == "BF16"
                        and t.name != "token_embd.weight"})
        unit_tests(work, tok_path, hf, pack)
        run_tests(work, tok_path, hf, pack, imat)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    n_ok = sum(ok for _, ok, _ in RESULTS)
    print(f"QAD SELFTEST {n_ok} of {len(RESULTS)} passed")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
