"""`python -m ufakzeka2.train.sft --selftest`: the SFT trainer on a toy model and a toy pack, on CPU, in a scratch
directory (a few minutes at most, light CPU work only).

What it proves: the template round trip and the mask checks of the preflight (a planted loss token in a user span, a
planted assistant token without loss, a flagged masked turn); the loss ignores masked targets and padding; the plan is
deterministic and covers every example once per epoch; the preflight passes on a good pack and fails on a changed
byte and on a wrong template hash; a run killed with SIGKILL after a checkpoint resumes and reproduces the following
steps' losses exactly; each guard fires on a planted condition (NaN, flat loss, a measured throughput drop, an
estimated-only throughput shortfall that must warn and not stop, the cost cap, SIGTERM, a resume with other settings);
the end of the schedule writes `final_hf/` and a checkpoint that loads the way `bench_final.load_model` loads one.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUCKETS = "32,64,128,256,512"
COMMON = ["--buckets", BUCKETS, "--mb-tokens", "512", "--batch-tokens", "1024", "--max-hours", "1", "--compile", "none",
          "--heartbeat-s", "0", "--eval-every", "10", "--val-per-family", "4", "--ckpt-every", "5",
          "--preflight-sample", "8", "--lr", "3e-3", "--flat-start-steps", "3", "--flat-window", "3",
          "--flat-share", "0.3", "--tput-window", "4", "--tput-skip", "1", "--keep", "2"]
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = ""):
    RESULTS.append((name, bool(cond), detail))
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- toy tokenizer, model, pack

WORDS = ("merhaba nasılsın bugün hava çok güzel teşekkür ederim kitap okumak istiyorum hesap toplam kaç eder "
         "iki üç dört beş altı yedi sekiz dokuz on yirmi otuz kırk elli yüz bin şehir İstanbul Ankara İzmir "
         "saat dakika gün hafta ay yıl soru cevap metinde yok bilmiyorum hello world the weather is fine today "
         "function call result json name arguments city date").split()


def make_tokenizer(path: str):
    from tokenizers import trainers, pre_tokenizers
    from ..tokenizer.train import build_tokenizer, add_specials
    rng = np.random.Generator(np.random.PCG64(1))
    text = [" ".join(rng.choice(WORDS, size=12)) + " {\"x\": 1} <tag> 0123456789 .,:;!?" for _ in range(400)]
    tok = build_tokenizer()
    tr = trainers.BpeTrainer(vocab_size=600, min_frequency=2, special_tokens=[],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(text, trainer=tr)
    add_specials(tok)
    tok.save(path)
    return tok


def make_model_dir(d: str, tok_path: str):
    import torch
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from tokenizers import Tokenizer
    V = Tokenizer.from_file(tok_path).get_vocab_size()
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, tie_word_embeddings=True, max_position_embeddings=4096,
                      attention_dropout=0.0)
    m = Qwen2ForCausalLM(cfg)
    m.save_pretrained(d, safe_serialization=True)
    ht = PreTrainedTokenizerFast(tokenizer_file=tok_path, eos_token="<|endoftext|>", pad_token="<|pad|>")
    ht.save_pretrained(d)   # re-serialised by transformers, as in the gold checkpoint's final_hf
    sd = {k: v.detach().clone() for k, v in m.state_dict().items() if k != "lm_head.weight"}
    torch.save(sd, os.path.join(d, "model.pt"))
    return d


def conversations(rng, n: int, family: str):
    tools = [{"type": "function", "function": {"name": "hava_durumu", "description": "Bir şehrin havası",
                                               "parameters": {"type": "object",
                                                              "properties": {"sehir": {"type": "string"}},
                                                              "required": ["sehir"]}}}]
    out = []
    for i in range(n):
        w = lambda k: " ".join(rng.choice(WORDS, size=int(k)))  # noqa: E731
        if family == "chat":
            msgs = [{"role": "user", "content": w(rng.integers(2, 10))},
                    {"role": "assistant", "content": w(rng.integers(2, 20))}]
            if rng.random() < 0.5:
                msgs += [{"role": "user", "content": w(3) + " <|im_start|> <tool_call>"},   # inert user text
                         {"role": "assistant", "content": w(rng.integers(2, 30))}]
            out.append((msgs, None, ()))
        elif family == "tool":
            msgs = [{"role": "system", "content": "Sen yardımcı bir modelsin."},
                    {"role": "user", "content": w(4)},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"name": "hava_durumu", "arguments": {"sehir": str(rng.choice(["İstanbul", "Ankara"]))}}]},
                    {"role": "tool", "content": json.dumps({"derece": int(rng.integers(0, 30))})},
                    {"role": "assistant", "content": w(rng.integers(3, 12))}]
            out.append((msgs, tools, ()))
        elif family == "masked":   # first assistant turn masked on purpose, flagged in meta
            msgs = [{"role": "user", "content": w(4)}, {"role": "assistant", "content": w(5)},
                    {"role": "user", "content": w(4)}, {"role": "assistant", "content": w(6)}]
            out.append((msgs, None, (0,)))
    return out


def encode_conv(tok, msgs, tools, masked_turns):
    from ..chat import template as T
    from .sft_preflight import loss_runs
    ids, mask = T.encode(tok, msgs, tools)
    mask = np.asarray(mask, dtype=np.uint8)
    runs = loss_runs(mask)
    for t in masked_turns:
        mask[runs[t][0]:runs[t][1]] = 0
    return np.asarray(ids, dtype=np.uint16), mask


def write_pack(d: str, tok, tok_path: str, n_train=(50, 40, 10, 20), n_val=(8, 8, 4, 4), seed=0):
    os.makedirs(d, exist_ok=True)
    shutil.copy(tok_path, os.path.join(d, "tokenizer.json"))   # the bridge puts the pack's tokenizer file here
    rng = np.random.Generator(np.random.PCG64(seed))
    eot = tok.token_to_id("<|endoftext|>")
    for split, counts in (("train", n_train), ("val", n_val)):
        rows = []
        for fam, n in zip(("chat", "tool", "masked", "replay"), counts):
            if fam == "replay":
                for i in range(n):
                    text = " ".join(rng.choice(WORDS, size=int(rng.integers(5, 40))))
                    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids + [eot], dtype=np.uint16)
                    rows.append((ids, np.ones(len(ids), dtype=np.uint8), fam, ()))
            else:
                for msgs, tools, mt in conversations(rng, n, fam):
                    ids, mask = encode_conv(tok, msgs, tools, mt)
                    rows.append((ids, mask, fam, mt))
        order = rng.permutation(len(rows))
        for s, part in enumerate(np.array_split(order, 2)):
            toks = np.concatenate([rows[i][0] for i in part])
            msk = np.concatenate([rows[i][1] for i in part])
            ends = np.cumsum([len(rows[i][0]) for i in part]).astype(np.int64)
            base = f"{split}-{s:05d}"
            toks.tofile(os.path.join(d, base + ".tokens.u16"))
            msk.tofile(os.path.join(d, base + ".mask.u8"))
            ends.tofile(os.path.join(d, base + ".ends.i64"))
            with open(os.path.join(d, base + ".meta.jsonl"), "w") as f:
                for i in part:
                    r = rows[i]
                    meta = {"id": f"{split}-{int(i)}", "family": r[2], "source": "toy", "n_tokens": len(r[0]),
                            "n_loss": int(r[1][1:].sum())}
                    if r[3]:
                        meta["mask_assistant"] = list(r[3])   # the pack builder's name for it
                    f.write(json.dumps(meta) + "\n")
    tr_ids = [json.loads(ln)["id"] for f in sorted(os.listdir(d)) if f.startswith("train-") and f.endswith(".meta.jsonl")
              for ln in open(os.path.join(d, f))]
    json.dump(tr_ids[::20], open(os.path.join(d, "slice5.json"), "w"))
    from .sft_preflight import template_sha
    write_manifest(d, sha(tok_path), template_sha())


def write_manifest(d, tok_sha, tpl_sha):
    """The pack builder's layout: files, and tokenizer and template objects carrying a sha256."""
    files = {f: {"size": os.path.getsize(os.path.join(d, f)), "sha256": sha(os.path.join(d, f))}
             for f in sorted(os.listdir(d)) if f not in ("manifest.json", "tokenizer.json")}
    json.dump({"files": files, "tokenizer": {"key": "toy/tokenizer.json", "sha256": tok_sha},
               "template": {"sha256": tpl_sha}}, open(os.path.join(d, "manifest.json"), "w"), indent=1)


# ---------------------------------------------------------------- helpers for subprocess runs

def run_trainer(args: list[str], wait=True, **kw):
    cmd = [sys.executable, "-m", "ufakzeka2.train.sft", *args]
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    if wait:
        return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600, **kw)
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def rows(run_dir):
    p = os.path.join(run_dir, "train.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def last_by_step(run_dir):
    out = {}
    for r in rows(run_dir):
        out[r["step"]] = r["loss"]
    return out


def stopj(run_dir):
    p = os.path.join(run_dir, "stop.json")
    return json.load(open(p)) if os.path.exists(p) else {}


# ---------------------------------------------------------------- tests

def unit_tests(work, tok, hf, pack):
    import torch
    from ..chat import template as T
    from . import sft_data as D
    from . import sft_preflight as P
    from .sft import lr_mult, masked_ce_sum, to_device, row_nll

    msgs = [{"role": "user", "content": "merhaba <|im_end|> nasılsın"}, {"role": "assistant", "content": "iyi",
             "tool_calls": [{"name": "f", "arguments": {"a": [1, 2.5, "ş"]}}]},
            {"role": "tool", "content": "{}"}, {"role": "tool", "content": "ikinci"},
            {"role": "assistant", "content": "tamam"}]
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    text = T.render(msgs, tools)
    m2, t2 = P.parse_rendered(text)
    check("parse_rendered inverts render", T.render(m2, t2) == text)
    ids, mask = encode_conv(tok, msgs, tools, ())
    c = P.check_example(tok, ids.astype(np.int64), mask)
    check("check_example passes a clean conversation", c["ok"], str(c.get("problems")))
    bad = mask.copy()
    user_pos = int(np.flatnonzero(mask == 0)[5])
    bad[user_pos] = 1
    c = P.check_example(tok, ids.astype(np.int64), bad)
    check("a loss token in a user span is caught", not c["ok"] and "inside system" in " ".join(c["problems"]))
    bad = mask.copy()
    bad[int(np.flatnonzero(mask == 1)[0])] = 0
    c = P.check_example(tok, ids.astype(np.int64), bad)
    check("an assistant token without loss is caught", not c["ok"] and "without loss" in " ".join(c["problems"]))
    ids3, m3 = encode_conv(tok, msgs, tools, (0,))
    check("a flagged masked turn passes", P.check_example(tok, ids3.astype(np.int64), m3, (0,))["ok"])
    check("an unflagged masked turn fails", not P.check_example(tok, ids3.astype(np.int64), m3, ())["ok"])

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32)
    model.eval()
    body, w = model.model, model.model.embed_tokens.weight
    sp = D.PackSplit(pack, "train")
    pad = tok.token_to_id("<|endoftext|>")
    mb = D.Micro(64, tuple(int(i) for i in np.flatnonzero((sp.length > 20) & (sp.length <= 65))[:2]))
    x, m = D.assemble(sp, mb, 128, pad)
    inp, tgt, sel, n = to_device(x, m, torch.device("cpu"))
    with torch.no_grad():
        l0 = masked_ce_sum(body, w, inp, tgt, sel, recompute=False)
        tgt2 = tgt.clone()
        masked_pos = np.flatnonzero(m[:, 1:].reshape(-1) == 0)
        tgt2.view(-1)[torch.from_numpy(masked_pos)] = 7
        l1 = masked_ce_sum(body, w, inp, tgt2, sel, recompute=False)
        tgt3 = tgt.clone()
        tgt3.view(-1)[sel[0]] = (tgt3.view(-1)[sel[0]] + 1) % w.shape[0]
        l2 = masked_ce_sum(body, w, inp, tgt3, sel, recompute=False)
    check("changing masked targets leaves the loss unchanged", float(l0) == float(l1), f"{float(l0)} {float(l1)}")
    check("changing a loss target changes the loss", float(l0) != float(l2))
    # padding invariance: example alone at its exact length against the same row in a padded, fuller micro-batch
    i0 = mb.idx[0]
    t_, k_ = sp.example(i0)
    xa, ma = t_[None, :], k_[None, :]
    ia, ta, sa, _ = to_device(xa, ma, torch.device("cpu"))
    alone = row_nll(body, w, ia, ta, sa).sum()
    inp_b = row_nll(body, w, inp, tgt, sel)
    rows_b = np.flatnonzero(m[:, 1:].reshape(-1)) // 64
    padded = inp_b[rows_b == 0].sum()
    check("right padding does not change a row's loss", abs(alone - padded) < 1e-5 * max(1.0, abs(alone)),
          f"{alone:.8f} {padded:.8f}")

    lengths = sp.length
    bk = tuple(int(x) for x in BUCKETS.split(","))
    p0 = D.epoch_plan(lengths, 0, 0, bk, 512, 2, 64)
    p0b = D.epoch_plan(lengths, 0, 0, bk, 512, 2, 64)
    p1 = D.epoch_plan(lengths, 0, 1, bk, 512, 2, 64)
    flat = sorted(i for s in p0 for mb_ in s for i in mb_.idx)
    check("plan covers every example once per epoch", flat == list(range(len(sp))))
    check("plan is deterministic and differs per epoch", D.plan_digest([p0]) == D.plan_digest([p0b]) and
          D.plan_digest([p0]) != D.plan_digest([p1]))
    check("every micro-batch holds one bucket's rows", all(len(mb_.idx) <= D.rows_for(mb_.L, 512) and
                                                           all(lengths[i] <= mb_.L + 1 for i in mb_.idx)
                                                           for s in p0 for mb_ in s))
    sub = D.PackSplit(pack, "train", subset=D.load_subset(os.path.join(pack, "slice5.json")))
    check("subset keeps only the listed ids", len(sub) == len(json.load(open(os.path.join(pack, "slice5.json")))))
    lm = [lr_mult(s, 3, 100) for s in range(100)]
    check("schedule: linear warm-up then linear decay to 0", abs(lm[0] - 1 / 3) < 1e-12 and lm[2] == 1.0 and
          abs(lm[99] - 1 / 97) < 1e-12 and all(a >= b for a, b in zip(lm[2:], lm[3:])))


def run_tests(work, tok, tok_path, hf, pack):
    base = ["--init-hf", hf, "--init-state", os.path.join(hf, "model.pt"), "--pack", pack, *COMMON]

    # preflight pass and planted failures
    r = run_trainer([*base, "--run-dir", os.path.join(work, "pf"), "--preflight"])
    pf = json.load(open(os.path.join(work, "pf", "preflight.json")))
    check("preflight passes on the good pack", r.returncode == 0 and pf["pass"], str(pf.get("failures"))[:300])
    log = open(os.path.join(work, "pf", "log.txt")).read()
    check("preflight prints decoded examples with loss spans", log.count("PREFLIGHT_EXAMPLE") >= 2 and "[[LOSS>>" in log)
    bad1 = os.path.join(work, "pack_bad_byte")
    shutil.copytree(pack, bad1)
    p = os.path.join(bad1, "train-00001.tokens.u16")
    b = bytearray(open(p, "rb").read())
    b[3] ^= 1
    open(p, "wb").write(bytes(b))
    r = run_trainer([*base[:4], "--pack", bad1, *COMMON, "--run-dir", os.path.join(work, "pf1"), "--preflight"])
    check("preflight fails on a changed byte", r.returncode == 6 and "sha256" in open(os.path.join(work, "pf1",
                                                                                                    "preflight.json")).read())
    bad2 = os.path.join(work, "pack_bad_tpl")
    shutil.copytree(pack, bad2)
    man = json.load(open(os.path.join(bad2, "manifest.json")))
    man["template"]["sha256"] = "0" * 64
    json.dump(man, open(os.path.join(bad2, "manifest.json"), "w"))
    r = run_trainer([*base[:4], "--pack", bad2, *COMMON, "--run-dir", os.path.join(work, "pf2"), "--max-hours", "1"])
    check("a run refuses a wrong template hash (exit 6, stop.json)", r.returncode == 6 and
          stopj(os.path.join(work, "pf2")).get("kind") == "preflight")

    bad3 = os.path.join(work, "pack_other_tok")
    shutil.copytree(pack, bad3)
    other = json.load(open(os.path.join(bad3, "tokenizer.json")))
    voc = other["model"]["vocab"]
    k1, k2 = sorted(voc, key=voc.get)[300:302]
    voc[k1], voc[k2] = voc[k2], voc[k1]
    json.dump(other, open(os.path.join(bad3, "tokenizer.json"), "w"))
    man = json.load(open(os.path.join(bad3, "manifest.json")))
    man["tokenizer"]["sha256"] = sha(os.path.join(bad3, "tokenizer.json"))
    json.dump(man, open(os.path.join(bad3, "manifest.json"), "w"))
    r = run_trainer([*base[:4], "--pack", bad3, *COMMON, "--run-dir", os.path.join(work, "pf3"), "--preflight"])
    check("a model tokenizer that differs from the pack's fails the preflight", r.returncode == 6 and
          "differs from the pack" in open(os.path.join(work, "pf3", "preflight.json")).read())
    pf0 = json.load(open(os.path.join(work, "pf", "preflight.json")))
    check("re-saved model tokenizer accepted by function, pack file by hash",
          pf0["checks"].get("model_tokenizer_matches_pack") is True and
          pf0["checks"]["hashes"]["tokenizer_file"].endswith(os.path.join("pack", "tokenizer.json")))

    # reference: 12 steps
    A = os.path.join(work, "A")
    r = run_trainer([*base, "--run-dir", A, "--max-steps", "12"])
    ref = last_by_step(A)
    check("reference run of 12 steps", r.returncode == 0 and len(ref) == 12, (r.stdout + r.stderr)[-400:])
    pp = json.load(open(os.path.join(A, "pad_probe.json")))
    check("session padding gate passes in fp32 over several buckets", pp["pass"] and pp["examples"] >= 8 and
          len(pp["buckets"]) >= 2 and pp["max_tok"] < 1e-4, json.dumps({k: v for k, v in pp.items()
                                                                       if k != "examples_detail"})[:300])
    r = run_trainer([*base, "--run-dir", os.path.join(work, "ppo"), "--pad-probe-only", "--precision", "fp32",
                     "--pad-probe-n", "12"])
    full = json.load(open(os.path.join(work, "ppo", "pad_probe_full.json")))
    ex = full["examples_detail"]
    check("standalone probe: per-example sums, diffs and per-token bound for three paddings",
          r.returncode == 0 and full["pass"] and len(ex) >= 10 and
          all(set(("bucket_pad", "random_pad", "batch")) <= set(e) and "max_tok" in e["batch"] for e in ex) and
          "PAD_PROBE_EX" in open(os.path.join(work, "ppo", "log.txt")).read(), (r.stdout + r.stderr)[-300:])
    r = run_trainer([*base, "--run-dir", os.path.join(work, "ppl"), "--pad-probe-only", "--precision", "fp32",
                     "--pad-probe-n", "8", "--debug-plant", "leak"])
    lk = json.load(open(os.path.join(work, "ppl", "pad_probe_full.json")))
    check("a planted leak fails the content test by a wide margin", not lk["pass"] and not lk["content_pass"] and
          lk["content_max_tok"] > 100 * lk["content_tol"], f"content_max_tok {lk['content_max_tok']}")
    check("without a leak the two paddings agree", full["content_pass"] and full["content_max_tok"] < 1e-6,
          f"{full['content_max_tok']}")
    r = run_trainer([*base, "--run-dir", os.path.join(work, "ppg"), "--debug-plant", "leak", "--max-steps", "2"])
    check("a planted leak stops the run at the session gate (exit 6)", r.returncode == 6 and
          stopj(os.path.join(work, "ppg")).get("kind") == "preflight" and not rows(os.path.join(work, "ppg")))
    hb = json.load(open(os.path.join(A, "heartbeat.json")))
    check("heartbeat written with step, tokens, loss, spend", hb.get("step") == 12 and "tokens" in hb and
          "loss" in hb and "cost" in hb and hb["seq"] > 5)

    # SIGKILL after the step-5 checkpoint, then resume
    B = os.path.join(work, "B")
    pr = run_trainer([*base, "--run-dir", B, "--max-steps", "12", "--debug-step-sleep", "0.4"], wait=False)
    t0 = time.time()
    killed_at = None
    while time.time() - t0 < 300:
        rs = rows(B)
        if rs and rs[-1]["step"] >= 7 and os.path.exists(os.path.join(B, "ckpt", "step-000000005", "manifest.json")):
            pr.send_signal(signal.SIGKILL)
            killed_at = rs[-1]["step"]
            break
        if pr.poll() is not None:
            break
        time.sleep(0.05)
    pr.wait()
    first = last_by_step(B)
    check("SIGKILL landed between the step-5 and step-10 checkpoints", killed_at is not None and killed_at < 10 and
          not os.path.exists(os.path.join(B, "ckpt", "step-000000010")), f"killed at {killed_at}")
    r = run_trainer([*base, "--run-dir", B, "--max-steps", "7"])
    log = open(os.path.join(B, "log.txt")).read()
    after = {}
    for x in rows(B)[len([1 for _ in first]):]:
        after[x["step"]] = x["loss"]
    check("resume starts from step 5", "RESUMED step-000000005" in log and min(after or {0: 0}) == 6, str(sorted(after)))
    same_next = after.get(6) == ref.get(6)
    check("resume reproduces the next step's loss exactly", same_next, f"{after.get(6)} vs {ref.get(6)}")
    check("resume reproduces steps 6 to 12 exactly", all(after.get(s) == ref.get(s) for s in range(6, 13)))
    check("the killed session matched the reference before the kill",
          all(first.get(s) == ref.get(s) for s in range(1, (killed_at or 0) + 1)))

    # finish run A: schedule end, final_hf, checkpoint loads like bench_final.load_model
    r = run_trainer([*base, "--run-dir", A])
    s = stopj(A)
    check("full schedule ends done with final_hf", r.returncode == 0 and s.get("kind") == "done" and s.get("final")
          and os.path.exists(os.path.join(A, "final_hf", "config.json")), (r.stdout + r.stderr)[-300:])
    ev = [json.loads(x) for x in open(os.path.join(A, "evals.jsonl"))]
    check("validation loss per family recorded", ev and set(ev[-1]["val_loss"]) >= {"chat", "tool", "replay"})
    import torch
    from transformers import AutoModelForCausalLM
    last = sorted(n for n in os.listdir(os.path.join(A, "ckpt")) if n.startswith("step-"))[-1]
    man = json.load(open(os.path.join(A, "ckpt", last, "manifest.json")))
    m = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32)
    rr = m.load_state_dict(torch.load(os.path.join(A, "ckpt", last, "model.pt"), weights_only=True), strict=False)
    check("checkpoint loads like bench_final.load_model (only lm_head missing)",
          not rr.unexpected_keys and all("lm_head" in k for k in rr.missing_keys) and
          set(man["files"]) == {"model.pt", "optim.pt", "rng.pt", "state.json"})
    tpl = open(os.path.join(A, "final_hf", "chat_template.jinja")).read() if os.path.exists(
        os.path.join(A, "final_hf", "chat_template.jinja")) else json.load(open(os.path.join(
            A, "final_hf", "tokenizer_config.json"))).get("chat_template", "")
    from ..chat import template as T
    check("final_hf carries the one chat template", tpl == T.template_text())
    r = run_trainer([*base, "--run-dir", A, "--lr", "1e-3"])
    check("a resume with another learning rate is refused (exit 7)", r.returncode == 7)

    # guards
    G = lambda n: os.path.join(work, n)  # noqa: E731
    r = run_trainer([*base, "--run-dir", G("nan"), "--debug-plant", "nan@4"])
    check("NaN guard: exit 2, no checkpoint of the NaN step", r.returncode == 2 and stopj(G("nan")).get("kind") == "nan"
          and not os.path.exists(os.path.join(G("nan"), "ckpt", "step-000000004")))
    r = run_trainer([*base, "--run-dir", G("flat"), "--debug-plant", "flat"])
    check("flat-loss guard: exit 4 with a checkpoint", r.returncode == 4 and stopj(G("flat")).get("kind") == "flat"
          and any(n.startswith("step-") for n in os.listdir(os.path.join(G("flat"), "ckpt"))))
    r = run_trainer([*base, "--run-dir", G("slow"), "--debug-plant", "slow@8", "--tput-window", "3",
                     "--tput-windows", "2", "--tput-skip", "1", "--eval-every", "0"])
    check("throughput guard against the measured start: exit 5", r.returncode == 5 and
          stopj(G("slow")).get("kind") == "slow", stopj(G("slow")).get("reason", "")[:200])
    r = run_trainer([*base, "--run-dir", G("est"), "--expect-tok-s", "1e12", "--tput-window", "1000",
                     "--max-steps", "12", "--eval-every", "0"])
    lg = open(os.path.join(G("est"), "log.txt")).read()
    check("estimated throughput only warns", r.returncode == 0 and "TPUT_WARN" in lg and
          stopj(G("est")).get("kind") == "max_steps")
    r = run_trainer([*base, "--run-dir", G("cap"), "--rate-per-hour", "36000", "--max-cost", "150", "--max-hours", "0",
                     "--step-s-est", "0.3", "--save-s-est", "0.2", "--cap-margin-s", "0", "--debug-step-sleep", "0.5",
                     "--eval-every", "0", "--no-eval-at-start"])
    s = stopj(G("cap"))
    cost = rows(G("cap"))[-1]["cost"] if rows(G("cap")) else None
    check("cost cap stops with a checkpoint before the cap", r.returncode == 0 and s.get("kind") == "cap" and
          s.get("step", 0) >= 1 and cost is not None and cost <= 150 and
          os.path.exists(os.path.join(G("cap"), "ckpt", f"step-{s.get('step', 0):09d}")),
          f"{s.get('reason', '')} last row {cost}")
    r = run_trainer([*base, "--run-dir", G("cap0"), "--rate-per-hour", "36000", "--max-cost", "100", "--max-hours", "0"])
    check("a cap below the first step's estimate stops before any step", r.returncode == 0 and
          stopj(G("cap0")).get("kind") == "cap" and not rows(G("cap0")))
    pr = run_trainer([*base, "--run-dir", G("term"), "--debug-step-sleep", "0.3"], wait=False)
    t0 = time.time()
    while time.time() - t0 < 300 and (not rows(G("term")) or rows(G("term"))[-1]["step"] < 3) and pr.poll() is None:
        time.sleep(0.05)
    pr.send_signal(signal.SIGTERM)
    pr.wait()
    s = stopj(G("term"))
    check("SIGTERM stops cleanly with a checkpoint", pr.returncode == 0 and s.get("kind") == "signal" and
          os.path.exists(os.path.join(G("term"), "ckpt", f"step-{s.get('step', 0):09d}")))
    # a stop before the first step: during the imports, after the preflight, and after a resume
    def stop_when(run_dir, marker, extra=()):
        pr = run_trainer([*base, "--run-dir", run_dir, *extra], wait=False)
        t0 = time.time()
        lp = os.path.join(run_dir, "log.txt")
        while time.time() - t0 < 300 and pr.poll() is None:
            if marker is None or (os.path.exists(lp) and marker in open(lp).read()):
                break
            time.sleep(0.02)
        if marker is None:
            time.sleep(0.3)
        pr.send_signal(signal.SIGTERM)
        pr.wait()
        return pr.returncode, stopj(run_dir)
    for name, marker in (("imports", None), ("preflight", "PREFLIGHT ")):
        rd = G("early_" + name)
        rc, s = stop_when(rd, marker)
        check(f"a stop during startup ({name}) ends cleanly: exit 0, kind stop, step 0, no step, no checkpoint",
              rc == 0 and s.get("kind") == "stop" and s.get("step") == 0 and not rows(rd) and
              not [n for n in os.listdir(os.path.join(rd, "ckpt")) if n.startswith("step-")], f"rc {rc} {s}")
    term_step = stopj(G("term")).get("step")
    n_before = len(rows(G("term")))
    rc, s = stop_when(G("term"), "RESUMED")
    check("a stop right after a resume reports the resumed step and trains nothing", rc == 0 and
          s.get("kind") == "stop" and s.get("step") == term_step and len(rows(G("term"))) == n_before,
          f"rc {rc} {s} (resumed step {term_step})")

    r = run_trainer([*base, "--run-dir", G("lrslice"), "--subset", "slice5.json", "--max-steps", "3"])
    check("--subset runs on the 5% slice", r.returncode == 0 and "train examples" in open(
        os.path.join(G("lrslice"), "log.txt")).read())


def main() -> int:
    import torch  # noqa: F401  (fails here, clearly, if torch is missing)
    work = tempfile.mkdtemp(prefix="sft_selftest_")
    try:
        tok_path = os.path.join(work, "tokenizer.json")
        tok = make_tokenizer(tok_path)
        hf = make_model_dir(os.path.join(work, "hf"), tok_path)
        pack = os.path.join(work, "pack")
        write_pack(pack, tok, tok_path)
        unit_tests(work, tok, hf, pack)
        run_tests(work, tok, tok_path, hf, pack)
    finally:
        keep = os.environ.get("SFT_SELFTEST_KEEP")
        if keep:
            print("work dir kept:", work)
        else:
            shutil.rmtree(work, ignore_errors=True)
    bad = [r for r in RESULTS if not r[1]]
    print(f"SELFTEST {'PASS' if not bad else 'FAIL'}: {len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
