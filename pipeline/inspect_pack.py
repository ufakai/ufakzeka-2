"""Read an SFT pack (sft_pack_v1 format) and check it.

    python inspect_pack.py --pack /workspace/sft/work/pack --tokenizer /workspace/sft/work/raw/tokenizer.json [--n 3]
    python inspect_pack.py --store-env /workspace/sft/store.env --n 3          # downloads the pack from the object store first
    python inspect_pack.py --selftest

Prints, for N random train examples per family, the decoded text with the loss spans inside ⟦ ⟧ (everything outside
takes no loss), followed by the special ids the example holds, so a reader can check the template text, that
`<tool_call>` and the other tags are single tokens, and that user turns, system text and tool results never carry
loss. Then checks the whole pack and prints PASS or every failure:

- every file of the manifest is present with its size and sha256; tokens, mask, ends and meta agree per shard;
  every example has at most 4,096 tokens and its meta counts match;
- chat examples: turns start with `<|im_start|>`; system and user turns (tool results are inside user turns) and the
  `<|im_start|>assistant\\n` header take no loss; an assistant body up to its `<|im_end|>` takes loss on all its
  tokens or on none, and the turns with none are exactly the meta line's `mask_assistant`; the newline after it
  takes none; at least one token takes loss;
- the tags `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<|im_start|>` and `<|im_end|>`
  occur in the decoded text exactly as often as their single ids (none is spelled out by ordinary tokens);
- replay examples: no chat markup, loss on every token, the last token is `<|endoftext|>`;
- ids are unique, val ids never in train, slice5 ids are train ids;
- no assistant text names itself or its maker as anything but ufakzeka / ufak AI (`sources.claimed_identities`), and
  every `<tool_call>` body is strict JSON.

    python inspect_pack.py --aug cross_passage --n 50 --work /workspace/sft/work_v2 --tokenizer T   # rows of one kind

"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.abspath(os.path.join(HERE, "..", "..")), HERE):
    if os.path.isdir(os.path.join(_p, "ufakzeka2")) and _p not in sys.path:
        sys.path.insert(0, _p)

MAX_LEN = 4096
TAGS = ("<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_split(pack: str, split: str, files: dict) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, list[dict]]]:
    out = []
    k = 0
    while f"{split}-{k:05d}.tokens.u16" in files:
        stem = os.path.join(pack, f"{split}-{k:05d}")
        toks = np.fromfile(stem + ".tokens.u16", dtype="<u2")
        mask = np.fromfile(stem + ".mask.u8", dtype=np.uint8)
        ends = np.fromfile(stem + ".ends.i64", dtype="<i8")
        meta = [json.loads(ln) for ln in open(stem + ".meta.jsonl", encoding="utf-8")]
        out.append((f"{split}-{k:05d}", toks, mask, ends, meta))
        k += 1
    return out


def role_of(tok, toks: np.ndarray, s: int, nl_id: int) -> tuple[str, int]:
    """The role word after `<|im_start|>` at s and the index just past its newline."""
    j = s + 1
    while j < len(toks) and j < s + 24:
        if "\n" in tok.decode([int(toks[j])]):
            return tok.decode([int(t) for t in toks[s + 1:j + 1]]).strip(), j + 1
        j += 1
    return "", s + 1


def check_chat(tok, ids, toks: np.ndarray, mask: np.ndarray, masked_turns=()) -> list[str]:
    """Chat structure and loss mask; `masked_turns` are the assistant ordinals the meta line lists as masked."""
    bad = []
    nth, no_loss = -1, []
    if len(toks) == 0 or toks[0] != ids["<|im_start|>"]:
        return ["does not start with <|im_start|>"]
    starts = np.flatnonzero(toks == ids["<|im_start|>"]).tolist() + [len(toks)]
    for a, b in zip(starts[:-1], starts[1:]):
        role, body = role_of(tok, toks, a, 0)
        if role in ("system", "user"):
            if mask[a:b].any():
                bad.append(f"{role} turn takes loss")
        elif role == "assistant":
            if mask[a:body].any():
                bad.append("assistant header takes loss")
            ends = np.flatnonzero(toks[body:b] == ids["<|im_end|>"])
            if not len(ends):
                bad.append("assistant turn without <|im_end|>")
                continue
            e = body + int(ends[0]) + 1
            seg = mask[body:e]
            nth += 1
            if not (seg.all() or not seg.any()):
                bad.append("assistant body partly masked")
            elif not seg.any():
                no_loss.append(nth)
            if mask[e:b].any():
                bad.append("text after the assistant <|im_end|> takes loss")
        else:
            bad.append(f"unknown role {role!r}")
    if not mask.any():
        bad.append("no token takes loss")
    if sorted(no_loss) != sorted(masked_turns):
        bad.append(f"assistant turns without loss {no_loss} differ from mask_assistant {list(masked_turns)}")
    return bad


def check_tags(tok, ids, toks: np.ndarray) -> list[str]:
    text = tok.decode(toks.tolist(), skip_special_tokens=False)
    bad = check_text(text)
    for t in TAGS:
        n_id, n_txt = int((toks == ids[t]).sum()), text.count(t)
        if n_txt != n_id:
            bad.append(f"{t}: {n_txt} in text, {n_id} as its id")
    return bad


_ASSIST = __import__("re").compile(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", __import__("re").S)
_CALL = __import__("re").compile(r"<tool_call>\n(.*?)\n</tool_call>", __import__("re").S)
try:
    import sources as _SR
except Exception:  # noqa: BLE001
    _SR = None


def check_text(text: str) -> list[str]:
    """Assistant text of a decoded example: no self-identification with a name other than ufakzeka / ufak AI, and
    every `<tool_call>` body strict JSON (no NaN or Infinity) with exactly a string name and an object arguments."""
    bad = []
    for seg in _ASSIST.findall(text):
        if _SR is not None:
            claims = _SR.claimed_identities(_CALL.sub(" ", seg))
            if claims:
                bad.append(f"claims another identity {sorted({n for _, n in claims})}: {seg[:160]!r}")

    def no_const(x):
        raise ValueError(x)
    for body in _CALL.findall(text):
        try:
            o = json.loads(body, parse_constant=no_const)
            ok = isinstance(o, dict) and set(o) == {"name", "arguments"} and isinstance(o["arguments"], dict)
        except ValueError:
            ok = False
        if not ok:
            bad.append(f"tool call is not strict JSON: {body[:120]!r}")
    return bad


def check_pack(pack: str, tok, quiet: bool = False, n_show: int = 0, seed: int = 0) -> list[str]:
    """Every failure found in the pack (empty list: PASS); with n_show, prints examples per family first."""
    bad = []
    man = json.load(open(os.path.join(pack, "manifest.json"), encoding="utf-8"))
    files = man["files"]
    for name, f in files.items():
        p = os.path.join(pack, name)
        if not os.path.exists(p):
            bad.append(f"missing {name}")
        elif os.path.getsize(p) != f["size"] or sha_file(p) != f["sha256"]:
            bad.append(f"{name}: size or sha256 differs from the manifest")
    if bad:
        return bad
    ids = {t: tok.token_to_id(t) for t in TAGS + ("<|endoftext|>",)}
    vocab = tok.get_vocab_size()
    seen = {}
    rng = random.Random(seed)
    for split in ("train", "val"):
        shards = load_split(pack, split, files)
        if not shards:
            bad.append(f"no {split} shards")
        by_fam = collections.defaultdict(list)
        for name, toks, mask, ends, meta in shards:
            if len(toks) != len(mask) or (len(ends) and ends[-1] != len(toks)) or len(ends) != len(meta):
                bad.append(f"{name}: tokens, mask, ends and meta disagree")
                continue
            if len(toks) * 2 > 256 << 20:
                bad.append(f"{name}: over 256 MB of tokens")
            if len(toks) and int(toks.max()) >= vocab:
                bad.append(f"{name}: id outside the vocabulary")
            if np.any(np.diff(np.r_[0, ends]) <= 0):
                bad.append(f"{name}: ends not increasing")
            starts = np.r_[0, ends[:-1]]
            for j, (a, b, m) in enumerate(zip(starts.tolist(), ends.tolist(), meta)):
                t, k = toks[a:b], mask[a:b]
                where = f"{name}#{j} {m['id']}"
                if m["id"] in seen:
                    bad.append(f"{where}: id also in {seen[m['id']]}")
                seen[m["id"]] = split
                if b - a > MAX_LEN or m["n_tokens"] != b - a or m["n_loss"] != int(k.sum()):
                    bad.append(f"{where}: length or meta counts wrong")
                if m["family"] == "replay":
                    if (t == ids["<|im_start|>"]).any() or not k.all() or t[-1] != ids["<|endoftext|>"]:
                        bad.append(f"{where}: replay document malformed")
                else:
                    bad += [f"{where}: {x}" for x in check_chat(tok, ids, t, k, m.get("mask_assistant") or ())
                            + check_tags(tok, ids, t)]
                by_fam[m["family"]].append((name, a, b, m))
                if len(bad) > 200:
                    return bad
        if n_show and split == "train":
            shard_of = {name: (toks, mask) for name, toks, mask, _, _ in shards}
            for fam in sorted(by_fam):
                for name, a, b, m in rng.sample(by_fam[fam], min(n_show, len(by_fam[fam]))):
                    toks, mask = shard_of[name]
                    print(show(tok, ids, toks[a:b], mask[a:b], m))
    sl = json.load(open(os.path.join(pack, "slice5.json")))
    if any(seen.get(i) != "train" for i in sl["ids"]):
        bad.append("slice5 holds an id that is not a train example")
    if not quiet:
        print("PASS" if not bad else "FAIL")
        for x in bad:
            print("  ", x)
    return bad


def _in_session_sources() -> set:
    """Sources opened only inside the session: their text is never printed, only counts."""
    try:
        import sources as SR
        return {s.key for s in SR.SOURCES if s.in_session}
    except Exception:  # noqa: BLE001 - inspect_pack can run without sources.py beside it
        return {"nemotron_sft_safety_v2", "tr_alignment_chosen"}


IN_SESSION = _in_session_sources()


def show(tok, ids, toks: np.ndarray, mask: np.ndarray, meta: dict) -> str:
    """Decoded text with loss spans in ⟦ ⟧ and the special ids the example holds."""
    if meta["source"] in IN_SESSION:
        return (f"===== {meta['family']} | {meta['source']} | {meta['id']} | tokens {meta['n_tokens']} loss {meta['n_loss']}"
                "\n[text not printed: this set is opened inside the session only]")
    out, run, cur = [], [], None
    for t, k in zip(toks.tolist(), mask.tolist()):
        if cur is not None and k != cur:
            s = tok.decode(run, skip_special_tokens=False)
            out.append("⟦" + s + "⟧" if cur else s)
            run = []
        run.append(t)
        cur = k
    if run:
        s = tok.decode(run, skip_special_tokens=False)
        out.append("⟦" + s + "⟧" if cur else s)
    specials = {t: int((toks == i).sum()) for t, i in ids.items() if (toks == i).any()}
    head = f"===== {meta['family']} | {meta['source']} | {meta['id']} | tokens {meta['n_tokens']} loss {meta['n_loss']}"
    tail = "special ids: " + ", ".join(f"{t} x{n} (id {ids[t]})" for t, n in specials.items())
    return head + "\n" + "".join(out) + "\n" + tail


def _kind_match(aug: str | None, source: str, kind: str) -> bool:
    """A kind given as the meta kind (cue_hint, json_bool) or as its pool (aug_json_cover, json_cover)."""
    return aug == kind or source == kind or source == "aug_" + kind


def _stratified(items: list, n: int, rng, key) -> list:
    """n items drawn round-robin over the strata `key` gives (row variants, sources), each stratum shuffled."""
    strata = collections.defaultdict(list)
    for x in items:
        strata[key(x)].append(x)
    for v in strata.values():
        rng.shuffle(v)
    out, order = [], sorted(strata, key=str)
    while len(out) < n and any(strata[k] for k in order):
        for k in order:
            if strata[k] and len(out) < n:
                out.append(strata[k].pop())
    return out


def show_aug(kind: str, n: int, tok, pack: str | None = None, work: str | None = None, seed: int = 0) -> int:
    """Print n decoded examples of one augmentation kind: from a built pack (meta `aug`), or before packing from the
    augmentation pools under a work dir (rendered and tokenised here exactly as the builder does)."""
    import glob
    import gzip
    rng = random.Random(seed)
    ids = {t: tok.token_to_id(t) for t in TAGS + ("<|endoftext|>",)}
    shown = 0
    if pack:
        man = json.load(open(os.path.join(pack, "manifest.json")))
        found = []
        for split in ("train", "val"):
            for name, toks, mask, ends, meta in load_split(pack, split, man["files"]):
                starts = np.r_[0, ends[:-1]]
                found += [(toks, mask, a, b, m) for a, b, m in zip(starts.tolist(), ends.tolist(), meta)
                          if _kind_match(m.get("aug"), m["source"], kind)]
        for toks, mask, a, b, m in _stratified(found, n, rng, lambda x: (x[4]["source"], x[4]["id"].rsplit("#", 1)[-1] if "#" in x[4]["id"] else "")):
            print(show(tok, ids, toks[a:b], mask[a:b], m))
            shown += 1
    else:
        import build_pack as BP
        recs = []
        for p in sorted(glob.glob(os.path.join(work, "pool", "aug_*", "part-*.jsonl.gz"))):
            with gzip.open(p, "rt", encoding="utf-8") as f:
                recs += [r for r in map(json.loads, f) if _kind_match(r["meta"].get("aug"), r["source"], kind)]
        for r in _stratified(recs, n, rng, lambda x: (x["source"], x["meta"].get("aug"), x["id"].rsplit("#", 1)[-1],
                                                       x["messages"][-1]["content"][:12] if x["family"] == "grounded" else "")):
            t, k = BP.encode_record(tok, r)
            m = {"family": r["family"], "source": r["source"], "id": r["id"], "n_tokens": len(t), "n_loss": int(sum(k))}
            print(show(tok, ids, np.asarray(t), np.asarray(k, np.uint8), m))
            shown += 1
    print(f"{shown} examples of {kind}")
    return shown


def fetch_from_store(env_path: str, dest: str) -> str:
    from ufakzeka2.posttrain.gold_store import Store
    import build_pack as BP
    st = BP.Store6(env_path, dry=True)
    os.makedirs(dest, exist_ok=True)
    st.get(BP.OUT_PREFIX + "manifest.json", os.path.join(dest, "manifest.json"))
    man = json.load(open(os.path.join(dest, "manifest.json")))
    for name in man["files"]:
        st.get(BP.OUT_PREFIX + name, os.path.join(dest, name))
    tokp = os.path.join(dest, "tokenizer.json")
    if not os.path.exists(tokp):
        st.get(BP.TOKENIZER_KEY, tokp)
    del Store
    return dest


def selftest() -> None:
    """Builds the toy pack of build_pack's self-test, checks it passes, then breaks it in three ways."""
    import shutil
    import tempfile
    sys.path.insert(0, HERE)
    import build_pack as BP
    tmp = tempfile.mkdtemp(prefix="sftinspect_")
    env = BP.toy_world(tmp)
    sets = [("toyeval|default|test", [BP.EVAL_TOY])]
    idx = BP.build_eval_index(sets, [])
    idx["fc20k_eval"] = []
    import pickle
    os.makedirs(os.path.join(env.work.root, "evalidx"), exist_ok=True)
    pickle.dump(idx, open(os.path.join(env.work.root, "evalidx/index.pkl"), "wb"))
    json.dump([], open(os.path.join(env.work.root, "evalidx/manifest.json"), "w"))
    env.work.finish("evalidx", ["evalidx/index.pkl", "evalidx/manifest.json"], {})
    BP.run(env)
    pack = os.path.join(env.work.root, "pack")
    fails = []
    res = check_pack(pack, env.tok, quiet=True, n_show=1)
    if res:
        fails.append(f"toy pack fails: {res[:3]}")

    def rewrite(name, fn):
        p = os.path.join(pack, name)
        arr = np.fromfile(p, dtype=np.uint8 if name.endswith(".u8") else "<u2")
        fn(arr)
        arr.tofile(p)
        man = json.load(open(os.path.join(pack, "manifest.json")))
        man["files"][name] = {"size": os.path.getsize(p), "sha256": sha_file(p)}
        json.dump(man, open(os.path.join(pack, "manifest.json"), "w"))
    backup = {n: open(os.path.join(pack, n), "rb").read() for n in ("train-00000.mask.u8", "train-00000.tokens.u16", "manifest.json")}
    # 1. loss on a user turn
    toks = np.fromfile(os.path.join(pack, "train-00000.tokens.u16"), dtype="<u2")
    user_pos = int(np.flatnonzero(toks == env.tok.token_to_id("<|im_start|>"))[1]) + 2
    rewrite("train-00000.mask.u8", lambda a: a.__setitem__(user_pos, 1))
    if not any("turn takes loss" in x for x in check_pack(pack, env.tok, quiet=True)):
        fails.append("loss on a user turn not found")
    # 2. a tag spelled out by ordinary tokens
    for n, b in backup.items():
        open(os.path.join(pack, n), "wb").write(b)
    spelled = (env.tok.encode("<tool", add_special_tokens=False).ids     # the tag written with ordinary tokens
               + env.tok.encode("_call>", add_special_tokens=False).ids)
    pos = user_pos
    rewrite("train-00000.tokens.u16", lambda a: a.__setitem__(slice(pos, pos + len(spelled)), spelled))
    r = check_pack(pack, env.tok, quiet=True)
    if not any("<tool_call>" in x for x in r):
        fails.append("spelled-out <tool_call> not found")
    # 3. a file whose sha256 differs from the manifest
    for n, b in backup.items():
        open(os.path.join(pack, n), "wb").write(b)
    with open(os.path.join(pack, "val-00000.mask.u8"), "r+b") as f:
        f.write(b"\x07")
    if not any("sha256" in x for x in check_pack(pack, env.tok, quiet=True)):
        fails.append("changed file not found")
    shutil.rmtree(tmp, ignore_errors=True)
    if fails:
        print("SELFTEST FAILED")
        for x in fails:
            print("  ", x)
        sys.exit(1)
    print("inspect_pack selftest PASS")


def main():
    ap = argparse.ArgumentParser(description="print and check an SFT pack")
    ap.add_argument("--pack", help="local pack directory (manifest.json and the shards)")
    ap.add_argument("--tokenizer", help="tokenizer.json (default: <pack>/tokenizer.json)")
    ap.add_argument("--store-env", help="download the pack from the object store into --pack (default /workspace/sft/pack_check)")
    ap.add_argument("--n", type=int, default=3, help="examples shown per family")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--aug", help="print --n examples of this augmentation kind (pack v2) and exit")
    ap.add_argument("--work", help="with --aug and no --pack: the builder's work dir (augmentation pools, before packing)")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    if a.store_env:
        a.pack = fetch_from_store(a.store_env, a.pack or "/workspace/sft/pack_check")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer or os.path.join(a.pack or a.work, "tokenizer.json"))
    if a.aug:
        return 0 if show_aug(a.aug, a.n, tok, a.pack, a.work, a.seed) else 1
    bad = check_pack(a.pack, tok, quiet=False, n_show=a.n, seed=a.seed)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
