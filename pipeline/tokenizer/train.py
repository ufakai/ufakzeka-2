"""Embedding-only warm-up of one arm on a cloud machine (one compact warm-up on arm (b);
arm (a) keeps the exact pretrained weights and is evaluated at step 0).

Trainable: the tied embedding matrix only (input rows and output head, 65,536 x 2048), fp32 master copy and AdamW
(betas 0.9/0.95, no weight decay, clip 1.0); the body is frozen in bf16. Packed sequences of 2048 tokens from
out/stream_<arm>.bin in file order (same documents and order for every arm). LR: linear warm-up then cosine to 10%.
The number of steps is set after the first timed steps from the measured tokens/s and the compute budget
(--budget-h), capped by --max-tokens and the data; it is stored in the state, so a resume keeps it.
Evaluations (bits per byte on the four held-out sets) at fixed fractions of the run; at the start of a fresh run
the unpruned model and arm (a) are evaluated too with the same code and dtype (--ref-evals).
State (master rows, AdamW moments, step, sizing) is saved every --ckpt-min minutes and uploaded to the object store in the
background; a new session resumes from it.

    python train.py --arm b --budget-h 2.6 --max-tokens 3.0e8 --ref-evals
"""
import argparse, json, math, os, sys, threading, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/tok")
import store  # noqa: E402
import evalbpb as E  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--seq", type=int, default=2048)
ap.add_argument("--gbs", type=int, default=128, help="sequences per optimizer step")
ap.add_argument("--mbs", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--warmup-frac", type=float, default=0.03)
ap.add_argument("--min-lr-frac", type=float, default=0.1)
ap.add_argument("--budget-h", type=float, default=2.5, help="training compute hours (evals excluded)")
ap.add_argument("--max-tokens", type=float, default=3.0e8)
ap.add_argument("--units", type=float, default=0, help="if set: budget-h = units / unit rate of the GPU - overhead")
ap.add_argument("--fixed-steps", type=int, default=0)
ap.add_argument("--sched-steps", type=int, default=0, help="LR schedule length when it differs from the run length")
ap.add_argument("--evals", default="0,0.05,0.1,0.2,0.35,0.5,0.7,0.85,1.0")
ap.add_argument("--ckpt-min", type=float, default=17)
ap.add_argument("--ref-evals", action="store_true")
ap.add_argument("--save-final", action="store_true")
args = ap.parse_args()

ROOT = "/workspace/tok"
RUN = f"{ROOT}/run_{args.arm}"
os.makedirs(RUN, exist_ok=True)
REL = f"warmup_{args.arm}/"
LOG = open(f"{RUN}/train.log", "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


torch.manual_seed(0)
dev = "cuda"
gpu = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16
log("gpu", gpu, "dtype", dtype)
RATES = {"H100": 15.0, "A100-SXM4-80GB": 8.88, "A100": 7.08, "RTX PRO 6000": 10.05, "L4": 1.9, "T4": 1.1}
if args.units:
    rate = next((v for k, v in RATES.items() if k in gpu), 15.0)
    args.budget_h = min(7.0, args.units / rate - 0.45)
    log("unit rate", rate, "-> training budget h", round(args.budget_h, 2))

# ---------------- inputs (from the object store when this session does not have them)
for rel in (f"{args.arm}/model.safetensors", f"{args.arm}/config.json", f"{args.arm}/tokenizer.json",
            f"{args.arm}/tokenizer_config.json", f"stream_{args.arm}.bin"):
    p = f"{ROOT}/out/{rel}"
    for _ in range(90):  # the build session may still be uploading
        if os.path.exists(p):
            break
        try:
            store.get(store.WRITE_ROOT + rel, p)
        except Exception:  # noqa: BLE001
            log("waiting for", rel); time.sleep(60)
for d in E.DOMAINS:
    p = f"{ROOT}/eval/{d}.jsonl"
    if not os.path.exists(p):
        store.get(store.WRITE_ROOT + f"eval/{d}.jsonl", p)
docs = E.load_docs(ROOT)

tok = AutoTokenizer.from_pretrained(f"{ROOT}/out/{args.arm}")
eot = tok.convert_tokens_to_ids("<|endoftext|>")
EVALS = f"{RUN}/evals.jsonl"


def eval_point(model, tk, name, step, tokens_seen, bytes_seen):
    t0 = time.time()
    model.eval()
    r = E.bpb_all(model, tk, docs, tk.convert_tokens_to_ids("<|endoftext|>"))
    model.train()
    row = {"arm": name, "step": step, "tokens_seen": tokens_seen, "bytes_seen": bytes_seen,
           "bpb": {d: v["bpb"] for d, v in r.items()}, "detail": r, "seconds": round(time.time() - t0, 1),
           "gpu": gpu, "dtype": str(dtype)}
    with open(EVALS, "a") as f:
        f.write(json.dumps(row) + "\n")
    log("EVAL", name, step, {d: round(v["bpb"], 4) for d, v in r.items()}, f"{row['seconds']}s")
    try:
        store.put(EVALS, REL + "evals.jsonl")
    except Exception as e:  # noqa: BLE001
        log("eval upload failed", repr(e))


# ---------------- state
state_p = f"{RUN}/state.pt"
state = None
if not os.path.exists(state_p):
    try:
        store.s3().head_object(Bucket=store.BUCKET, Key=store.WRITE_ROOT + REL + "state.pt")
        store.get(store.WRITE_ROOT + REL + "state.pt", state_p)
        try:
            store.get(store.WRITE_ROOT + REL + "evals.jsonl", EVALS)
        except Exception:  # noqa: BLE001
            pass
        log("resume state downloaded")
    except Exception:  # noqa: BLE001
        pass
if os.path.exists(state_p):
    state = torch.load(state_p, map_location="cpu", weights_only=False)
    log("resuming at step", state["step"], "of", state["total_steps"])

# reference evaluations on a fresh run: unpruned model and arm (a), same code and dtype
if state is None and args.ref_evals:
    for name, path, tp in (("orig", f"{ROOT}/base", f"{ROOT}/base"), ("a", f"{ROOT}/out/a", f"{ROOT}/out/a")):
        need = ["model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"]
        for f in need:
            if not os.path.exists(f"{path}/{f}"):
                src = ("ufakzeka-2/step2/qwen3.5-2b-text/" + f) if name == "orig" else (store.WRITE_ROOT + f"a/{f}")
                store.get(src, f"{path}/{f}")
        m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(dev)
        eval_point(m, AutoTokenizer.from_pretrained(tp), name, 0, 0, 0)
        del m; torch.cuda.empty_cache()

model = AutoModelForCausalLM.from_pretrained(f"{ROOT}/out/{args.arm}", dtype=dtype).to(dev)
for p in model.parameters():
    p.requires_grad_(False)
emb = model.get_input_embeddings().weight
assert model.lm_head.weight is emb, "tied output head expected"
emb.requires_grad_(True)
master = emb.detach().float().clone().requires_grad_(False)
master = torch.nn.Parameter(master)
opt = torch.optim.AdamW([master], lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
if state is not None:
    master.data.copy_(state["master"].to(dev))
    opt.load_state_dict(state["opt"])
    emb.data.copy_(master.data.to(emb.dtype))
model.train()
model.config.use_cache = False

data = np.memmap(f"{ROOT}/out/stream_{args.arm}.bin", dtype=np.uint16, mode="r")
tps = args.gbs * args.seq           # tokens per step
max_steps_data = (len(data) - 1) // tps
idx_p = f"{ROOT}/out/stream_{args.arm}.json"
cum = json.load(open(idx_p))["cum_tokens_docs_bytes_every_1000_docs"] if os.path.exists(idx_p) else []


def bytes_at(ntok):
    for t, d, b in cum:
        if t >= ntok:
            return b
    return cum[-1][2] if cum else 0


step = state["step"] if state else 0
total = state["total_steps"] if state else 0
evals_done = set(state["evals_done"]) if state else set()
measured = state.get("tok_s") if state else None
fracs = [float(x) for x in args.evals.split(",")]


def lr_at(s):
    T = args.sched_steps or total
    w = max(1, int(args.warmup_frac * max(T, 1)))
    if s < w:
        return args.lr * (s + 1) / w
    pr = min(1.0, (s - w) / max(1, T - w))
    return args.lr * (args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * pr)))


upl = {"thread": None}


def save_state(final=False):
    st = {"step": step, "total_steps": total, "master": master.detach().cpu(), "opt": opt.state_dict(),
          "evals_done": sorted(evals_done), "tok_s": measured, "args": vars(args)}
    torch.save(st, state_p + ".tmp"); os.replace(state_p + ".tmp", state_p)
    if upl["thread"] is not None:
        upl["thread"].join()

    def up():
        try:
            r = store.put(state_p, REL + "state.pt")
            log("state uploaded", step, r["seconds"], "s")
        except Exception as e:  # noqa: BLE001
            log("state upload failed", repr(e))
    upl["thread"] = threading.Thread(target=up, daemon=True)
    upl["thread"].start()
    if final:
        upl["thread"].join()


def maybe_eval():
    if total <= 0:
        return
    for i, fr in enumerate(fracs):
        s = int(round(fr * total))
        if s == step and i not in evals_done:
            emb.data.copy_(master.data.to(emb.dtype))
            eval_point(model, tok, args.arm, step, step * tps, bytes_at(step * tps))
            evals_done.add(i)


if step == 0 and 0 not in evals_done:
    eval_point(model, tok, args.arm, 0, 0, 0)
    evals_done.add(0)


def run_step(base):
    tot = 0.0
    nm = args.gbs // args.mbs
    for k in range(nm):
        o = base + k * args.mbs * args.seq
        x = torch.from_numpy(data[o:o + args.mbs * args.seq + 1].astype(np.int64))
        inp = x[:-1].view(args.mbs, args.seq).to(dev, non_blocking=True)
        tgt = x[1:].view(args.mbs, args.seq).to(dev, non_blocking=True)
        h = model.model(input_ids=inp).last_hidden_state
        lsum = 0.0
        for c0 in range(0, args.seq, 1024):
            lg = model.lm_head(h[:, c0:c0 + 1024]).float()
            l = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt[:, c0:c0 + 1024].reshape(-1), reduction="sum")
            lsum = lsum + l
        (lsum / (args.mbs * args.seq * nm)).backward()
        tot += lsum.item()
    return tot


last_ck = time.time()
t_train = 0.0
n_mb = args.gbs // args.mbs
log("tokens/step", tps, "data steps", max_steps_data)
while True:
    if total and step >= total:
        break
    t0 = time.time()
    lr = lr_at(step)
    for g in opt.param_groups:
        g["lr"] = lr
    base = step * tps
    loss_sum = 0.0
    try:
        loss_sum = run_step(base)
    except torch.cuda.OutOfMemoryError:
        emb.grad = None; torch.cuda.empty_cache()
        args.mbs //= 2; n_mb = args.gbs // args.mbs
        log("OOM: micro-batch now", args.mbs)
        if args.mbs < 1:
            raise
        continue
    g = emb.grad.float()
    g = emb.grad.float()
    gn = g.norm().item()
    if gn > 1.0:
        g.mul_(1.0 / gn)
    master.grad = g
    opt.step(); opt.zero_grad(set_to_none=True)
    emb.grad = None
    emb.data.copy_(master.data.to(emb.dtype))
    torch.cuda.synchronize()
    dt = time.time() - t0
    step += 1
    if step > 2:
        t_train += dt
    if not total:
        if args.fixed_steps:
            measured = None
            total = min(args.fixed_steps, max_steps_data)
        elif step == 12:
            measured = 10 * tps / t_train
            total = int(min(args.budget_h * 3600 * measured / tps, args.max_tokens / tps, max_steps_data))
            log("MEASURED tok/s", round(measured), "-> total steps", total, "tokens", total * tps)
            with open(f"{RUN}/sizing.json", "w") as f:
                json.dump({"tok_s": measured, "total_steps": total, "tokens": total * tps, "gpu": gpu,
                           "budget_h": args.budget_h, "max_tokens": args.max_tokens}, f)
            store.put(f"{RUN}/sizing.json", REL + "sizing.json")
    if step % 10 == 0 or step < 15:
        log(f"step {step}/{total} loss/tok {loss_sum / (tps):.4f} lr {lr:.2e} gn {gn:.3f} {tps / dt:.0f} tok/s")
    maybe_eval()
    if time.time() - last_ck > args.ckpt_min * 60:
        save_state(); last_ck = time.time()
save_state(final=True)
if args.save_final:
    model.save_pretrained(f"{RUN}/final", safe_serialization=True)
    tok.save_pretrained(f"{RUN}/final")
    for f in os.listdir(f"{RUN}/final"):
        store.put(f"{RUN}/final/{f}", REL + f"final/{f}")
store.put(f"{RUN}/train.log", REL + "train.log")
store.put(EVALS, REL + "evals.jsonl")
log("TRAIN_DONE", step)
