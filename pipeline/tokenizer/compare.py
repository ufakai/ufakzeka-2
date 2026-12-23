"""Step 2 gate, item 3: greedy raw completion in llama-completion (bf16 and Q4_0 GGUF) against the transformers
greedy reference (ref.json), plus llama-bench on Q4_0. Writes compare.json."""
import json, os, re, subprocess, sys

ROOT = "/workspace/gate"
B = f"{ROOT}/llama.cpp/build/bin"
T = str(os.cpu_count())
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(f"{ROOT}/text")
ref = json.load(open(f"{ROOT}/ref.json"))
out = {"threads": int(T), "runs": {}}
for q, path in (("bf16", f"{ROOT}/gguf/text-bf16.gguf"), ("q4_0", f"{ROOT}/gguf/qwen3.5-2b-text-q4_0.gguf")):
    for k, r in ref.items():
        cmd = [f"{B}/llama-completion", "-m", path, "-p", r["prompt"], "-n", str(len(r["greedy_ids"])),
               "--temp", "0", "--top-k", "1", "-s", "0", "-t", T, "-c", "512", "-no-cnv", "--no-warmup"]
        p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=900)
        so = p.stdout
        gen = so.split(r["prompt"], 1)[1] if r["prompt"] in so else so
        gen = gen.replace("[end of text]", "").rstrip("\n")
        m = re.search(r"eval time =\s*([\d.]+) ms /\s*(\d+) runs.*?([\d.]+) tokens per second", p.stderr)
        pm = re.search(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second", p.stderr)
        ids = r["greedy_ids"]
        k_match = max([j for j in range(len(ids) + 1) if gen.startswith(tok.decode(ids[:j]))] or [0])
        out["runs"][f"{q}/{k}"] = {
            "rc": p.returncode, "llama_text": gen, "hf_text": r["greedy_text"],
            "exact_text_match": gen == r["greedy_text"], "matching_prefix_tokens": k_match, "of": len(ids),
            "gen_tok_s": float(m.group(3)) if m else None, "prompt_tok_s": float(pm.group(3)) if pm else None,
            "stderr_tail": p.stderr[-600:] if p.returncode else ""}
        print(q, k, out["runs"][f"{q}/{k}"]["exact_text_match"], k_match, flush=True)
b = subprocess.run([f"{B}/llama-bench", "-m", f"{ROOT}/gguf/qwen3.5-2b-text-q4_0.gguf", "-t", T, "-p", "128",
                    "-n", "64", "-r", "3", "-o", "json"], capture_output=True, text=True, timeout=1800)
try:
    out["llama_bench_q4_0"] = [{"n_prompt": x["n_prompt"], "n_gen": x["n_gen"], "avg_ts": x["avg_ts"],
                                "stddev_ts": x["stddev_ts"], "cpu": x.get("cpu_info"), "threads": x["n_threads"],
                                "build_commit": x.get("build_commit")} for x in json.loads(b.stdout)]
except Exception as e:  # noqa: BLE001
    out["llama_bench_q4_0"] = {"error": repr(e), "stderr": b.stderr[-800:]}
json.dump(out, open(f"{ROOT}/compare.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False)[:4000])
