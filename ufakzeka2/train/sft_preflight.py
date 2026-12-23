"""SFT preflight: every check that must pass before a paid SFT step.

1. Pack integrity: size and sha256 of every pack file the run will read, against `manifest.json`.
2. Tokenizer and template: the sha256 of the pack's tokenizer file (the one the pack was encoded with, copied beside
   the pack by the bridge) and of the repo's chat template text equal the manifest's; and the model's own tokenizer
   (`final_hf/tokenizer.json`, re-serialised by transformers when the checkpoint was saved, so its bytes may differ)
   has the same vocabulary, added tokens and ids on a probe text as the pack's.
3. Control strings: `<|im_start|>`, `<|im_end|>`, `<tool_call>`, `</tool_call>`, `<tool_response>`,
   `</tool_response>` each encode to exactly one id (with special strings parsed, as llama-server and transformers
   do), and the model's embedding matrix has a finite, non-zero row for each.
4. Structure of every example: lengths, meta counts against the arrays, ids inside the vocabulary.
5. Round trip on a sample from every family: the ids are decoded, the text is parsed back into messages and tools,
   re-rendered through the one template and re-encoded with `template.encode`; the rendered text must equal the
   decoded text and the ids must be equal. The pack's mask is then held against the template's: no loss token may lie
   in a system, user or tool-response span, and every assistant span must carry loss unless that assistant turn is
   flagged in `masked_turns`. Plain-text replay rows (no `<|im_start|>`) must carry loss on every target and hold no
   chat markup.
6. Three decoded examples with their loss spans marked are written to the log.

Results go to `preflight.json` in the run directory; the trainer refuses to start unless `pass` is true.
"""

from __future__ import annotations

import hashlib
import json
import os
import re

import numpy as np

from ..chat import template as T
from .sft_data import PackSplit, shard_files

CONTROL_STRINGS = (T.IM_START, T.IM_END, T.TOOL_CALL_OPEN, T.TOOL_CALL_CLOSE, T.TOOL_RESP_OPEN, T.TOOL_RESP_CLOSE)
TOKENIZER_KEYS = ("tokenizer_sha256", "tokenizer_hash", "tokenizer")
TEMPLATE_KEYS = ("template_sha256", "template_hash", "chat_template_sha256", "template")
LOSS_OPEN, LOSS_CLOSE = "[[LOSS>>", "<<LOSS]]"


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def manifest_files(man: dict) -> dict[str, dict]:
    """The manifest's per-file rows as name -> {size, sha256}; accepts a dict or a list of rows."""
    fl = man.get("files", {})
    if isinstance(fl, dict):
        return {k: {"size": int(v["size"]), "sha256": v["sha256"]} for k, v in fl.items()}
    out = {}
    for r in fl:
        name = r.get("path") or r.get("name") or r.get("file")
        out[name] = {"size": int(r["size"]), "sha256": r["sha256"]}
    return out


def manifest_value(man: dict, keys) -> str | None:
    for k in keys:
        v = man.get(k)
        if isinstance(v, dict):
            v = v.get("sha256")
        if isinstance(v, str) and v:
            return v
    return None


# ---------------------------------------------------------------- parsing a rendered conversation back

class ParseError(ValueError):
    pass


_CALL_BLOCK = re.compile(re.escape(T.TOOL_CALL_OPEN) + r"\n(.*?)\n" + re.escape(T.TOOL_CALL_CLOSE), re.S)
_RESP_BLOCK = re.compile(r"\n" + re.escape(T.TOOL_RESP_OPEN) + r"\n(.*?)\n" + re.escape(T.TOOL_RESP_CLOSE), re.S)


def parse_rendered(text: str) -> tuple[list[dict], list | None]:
    """Messages and tools of a conversation rendered by the one template (the inverse of `template.render`). The
    template makes every untrusted field inert, so the exact control strings occur only as markup."""
    S, E = T.IM_START, T.IM_END
    head = S + "system\n"
    if not text.startswith(head):
        raise ParseError("does not start with the system turn")
    end = text.find(E)
    body = text[len(head):end]
    tools = None
    k = body.find("\n\n" + T.TOOLS_OPEN + "\n")
    if k >= 0 and body.endswith("\n" + T.TOOLS_CLOSE):
        lines = body[k + len("\n\n" + T.TOOLS_OPEN + "\n"):-len("\n" + T.TOOLS_CLOSE)].split("\n")
        tools = [json.loads(x) for x in lines]
        body = body[:k]
    msgs = [{"role": "system", "content": body}]
    pos = end + len(E)
    if text[pos:pos + 1] != "\n":
        raise ParseError("no newline after the system turn")
    pos += 1
    while pos < len(text):
        if not text.startswith(S, pos):
            raise ParseError(f"expected a turn at {pos}: {text[pos:pos + 40]!r}")
        end = text.find(E, pos)
        if end < 0:
            raise ParseError("unclosed turn")
        if text.startswith(S + "assistant\n", pos):
            b = text[pos + len(S + "assistant\n"):end]
            first = b.find(T.TOOL_CALL_OPEN)
            calls = []
            if first >= 0:
                content, rest = b[:first], b[first:]
                if content:
                    if not content.endswith("\n"):
                        raise ParseError("assistant text not separated from its call")
                    content = content[:-1]
                seen = ""
                for i, m in enumerate(_CALL_BLOCK.finditer(rest)):
                    obj = json.loads(m.group(1))
                    calls.append({"name": obj["name"], "arguments": obj["arguments"]})
                    seen += ("\n" if i else "") + m.group(0)
                if seen != rest:
                    raise ParseError("assistant call blocks do not cover the rest of the turn")
            else:
                content = b
            m = {"role": "assistant", "content": content}
            if calls:
                m["tool_calls"] = calls
            msgs.append(m)
        elif text.startswith(S + "user\n" + T.TOOL_RESP_OPEN + "\n", pos):
            b = text[pos + len(S + "user"):end]
            parts = _RESP_BLOCK.findall(b)
            if "".join(f"\n{T.TOOL_RESP_OPEN}\n{p}\n{T.TOOL_RESP_CLOSE}" for p in parts) != b:
                raise ParseError("tool responses do not cover the turn")
            msgs += [{"role": "tool", "content": p} for p in parts]
        elif text.startswith(S + "user\n", pos):
            msgs.append({"role": "user", "content": text[pos + len(S + "user\n"):end]})
        else:
            raise ParseError(f"unknown turn {text[pos:pos + 30]!r}")
        pos = end + len(E)
        if text[pos:pos + 1] != "\n":
            raise ParseError("no newline after a turn")
        pos += 1
    return msgs, tools


def loss_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of 1 in a mask as [a, b) pairs."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def marked_text(tok, ids: np.ndarray, mask: np.ndarray, limit: int = 1500) -> str:
    out = []
    for a, b in _segments(mask):
        s = tok.decode(ids[a:b].tolist(), skip_special_tokens=False)
        out.append(LOSS_OPEN + s + LOSS_CLOSE if mask[a] else s)
    s = "".join(out)
    return s if len(s) <= limit else s[:limit] + f" ...[{len(s) - limit} more chars]"


def _segments(mask: np.ndarray):
    a = 0
    for i in range(1, len(mask) + 1):
        if i == len(mask) or mask[i] != mask[a]:
            yield a, i
            a = i


def check_example(tok, ids: np.ndarray, mask: np.ndarray, masked_turns=()) -> dict:
    """The round trip and mask checks of one example (point 5 of the module docstring)."""
    im_start = tok.token_to_id(T.IM_START)
    chat = bool(np.any(ids == im_start))
    if not chat:
        controls = [tok.token_to_id(s) for s in CONTROL_STRINGS]
        bad_ctrl = bool(np.isin(ids, controls).any())
        all_loss = bool(mask[1:].all())
        text = tok.decode(ids.tolist(), skip_special_tokens=False)
        same = tok.encode(text, add_special_tokens=False).ids == ids.tolist()
        probs = []
        if bad_ctrl:
            probs.append("replay row holds chat markup ids")
        if not all_loss:
            probs.append("replay row has targets without loss")
        return {"kind": "replay", "ok": not probs, "problems": probs,
                "warn": [] if same else ["replay text does not re-encode to the same ids"]}
    text = tok.decode(ids.tolist(), skip_special_tokens=False)
    try:
        msgs, tools = parse_rendered(text)
        rendered = T.render(msgs, tools)
        ids2, mask2 = T.encode(tok, msgs, tools)
    except (ParseError, T.TemplateError, json.JSONDecodeError, KeyError) as e:
        return {"kind": "chat", "ok": False, "problems": [f"parse or render failed: {type(e).__name__}: {e}"[:300]]}
    probs = []
    if rendered != text:
        k = next((i for i, (a, b) in enumerate(zip(rendered, text)) if a != b), min(len(rendered), len(text)))
        probs.append(f"template text does not round-trip at char {k}: {text[max(0, k - 30):k + 30]!r}")
    if ids2 != ids.tolist():
        k = next((i for i, (a, b) in enumerate(zip(ids2, ids.tolist())) if a != b), min(len(ids2), len(ids)))
        probs.append(f"ids differ from template.encode at token {k}")
        return {"kind": "chat", "ok": False, "problems": probs}
    m2 = np.asarray(mask2, dtype=np.uint8)
    runs = loss_runs(m2)  # one run per assistant turn: turns are separated by unmasked markup
    want = m2.copy()
    for t in masked_turns:
        if 0 <= t < len(runs):
            want[runs[t][0]:runs[t][1]] = 0
    extra = np.flatnonzero((mask == 1) & (m2 == 0))
    if len(extra):
        probs.append(f"{len(extra)} loss tokens inside system, user or tool-response spans (first at {int(extra[0])})")
    for t, (a, b) in enumerate(runs):
        got = mask[a:b]
        if t in masked_turns:
            if got.any():
                probs.append(f"assistant turn {t} is flagged as masked but carries loss")
        elif not got.all():
            probs.append(f"assistant turn {t} has {int((got == 0).sum())} of {b - a} tokens without loss")
    if len(runs) == 0:
        probs.append("no assistant span")
    return {"kind": "chat", "ok": not probs, "problems": probs, "turns": len(runs),
            "tool_calls": int(np.sum(ids == tok.token_to_id(T.TOOL_CALL_OPEN)))}


# ---------------------------------------------------------------- the whole preflight

def template_sha() -> str:
    """The template hash as the pack builder writes it: sha256 of the template text in UTF-8."""
    return hashlib.sha256(T.template_text().encode("utf-8")).hexdigest()


def tokenizer_differences(a, b, probe_texts: list[str]) -> list[str]:
    """Functional differences between two tokenizers: vocabulary with added tokens, then ids on probe texts."""
    out = []
    va, vb = a.get_vocab(with_added_tokens=True), b.get_vocab(with_added_tokens=True)
    if va != vb:
        diff = [k for k in set(va) | set(vb) if va.get(k) != vb.get(k)]
        out.append(f"vocabularies differ in {len(diff)} entries, e.g. {diff[:3]}")
    for t in probe_texts:
        ia, ib = a.encode(t, add_special_tokens=False).ids, b.encode(t, add_special_tokens=False).ids
        if ia != ib:
            out.append(f"ids differ on {t[:60]!r}")
            break
    return out


def run(pack_root: str, tokenizer_json: str, splits: dict[str, PackSplit], emb=None, sample_per_family: int = 64,
        val_sample_per_family: int = 16, seed: int = 0, subset_file: str | None = None, log=print,
        vocab_size: int | None = None, pack_tokenizer_json: str | None = None) -> dict:
    """tokenizer_json: the model's (final_hf); pack_tokenizer_json: the file the pack was encoded with, if present."""
    from tokenizers import Tokenizer
    res: dict = {"checks": {}, "failures": [], "warnings": []}

    def fail(name, msg):
        res["failures"].append(f"{name}: {msg}")

    # 1. pack integrity
    man_p = os.path.join(pack_root, "manifest.json")
    man = json.load(open(man_p, encoding="utf-8"))
    res["pack_manifest_sha256"] = sha_file(man_p)
    mf = manifest_files(man)
    need = []
    for split in splits:
        for fs in shard_files(pack_root, split):
            need += list(fs.values())
    if subset_file:
        need.append(os.path.basename(subset_file))
    bad = []
    for f in need:
        p = os.path.join(pack_root, f)
        row = mf.get(f)
        if row is None:
            bad.append(f"{f} not in manifest")
        elif os.path.getsize(p) != row["size"]:
            bad.append(f"{f} size {os.path.getsize(p)} != {row['size']}")
        elif sha_file(p) != row["sha256"]:
            bad.append(f"{f} sha256 differs")
    res["checks"]["pack_files"] = {"files": len(need), "bad": bad}
    for b in bad:
        fail("pack", b)

    # 2. tokenizer and template hashes
    from tokenizers import Tokenizer as _Tk
    src = pack_tokenizer_json if pack_tokenizer_json and os.path.exists(pack_tokenizer_json) else tokenizer_json
    tok_sha, tpl_sha = sha_file(src), template_sha()
    m_tok, m_tpl = manifest_value(man, TOKENIZER_KEYS), manifest_value(man, TEMPLATE_KEYS)
    res["checks"]["hashes"] = {"tokenizer_file": src, "tokenizer": tok_sha, "manifest_tokenizer": m_tok,
                               "template": tpl_sha, "manifest_template": m_tpl}
    if m_tok != tok_sha:
        fail("tokenizer", f"{os.path.basename(src)} sha256 {tok_sha[:12]} != manifest {str(m_tok)[:12]}"
             + ("" if src != tokenizer_json else " (no pack tokenizer file beside the pack; the model's file was "
                "re-saved by transformers, so copy the manifest's tokenizer file to <pack>/tokenizer.json)"))
    if m_tpl != tpl_sha:
        fail("template", f"chat template sha256 {tpl_sha[:12]} != manifest {str(m_tpl)[:12]}")
    tok = _Tk.from_file(src)
    if src != tokenizer_json:
        probe = [T.render([{"role": "user", "content": "Merhaba! 12 + 30 kaç eder? İ ı ş ğ ü ö ç"},
                           {"role": "assistant", "content": "42.", "tool_calls": [
                               {"name": "hesap", "arguments": {"ifade": "12+30"}}]},
                           {"role": "tool", "content": "{\"sonuc\": 42}"},
                           {"role": "assistant", "content": "Sonuç 42."}]),
                 "def f(x):\n    return x ** 2  # kod\n", "<|endoftext|>Plain text replay."]
        d = tokenizer_differences(tok, _Tk.from_file(tokenizer_json), probe)
        res["checks"]["model_tokenizer_matches_pack"] = not d
        for x in d:
            fail("tokenizer", f"the model's tokenizer differs from the pack's: {x}")

    # 3. control strings
    ctrl = {}
    norms = None
    if emb is not None:
        import torch
        with torch.no_grad():
            norms = emb.detach().float().norm(dim=1).cpu().numpy()
    for s in CONTROL_STRINGS:
        tid = tok.token_to_id(s)
        enc = tok.encode(s, add_special_tokens=False).ids
        row = {"id": tid, "encodes_to": enc}
        if tid is None or enc != [tid]:
            fail("control", f"{s} does not encode to exactly one id ({enc})")
        if norms is not None and tid is not None:
            if tid >= len(norms):
                fail("control", f"{s} id {tid} has no embedding row ({len(norms)} rows)")
            else:
                n = float(norms[tid])
                row.update(norm=round(n, 4), median_norm=round(float(np.median(norms)), 4))
                if not np.isfinite(n) or n == 0.0:
                    fail("control", f"{s} embedding row is zero or not finite")
        ctrl[s] = row
    res["checks"]["control_strings"] = ctrl

    # 4. structure of every example
    V = vocab_size or tok.get_vocab_size(with_added_tokens=True)
    st = {}
    for name, sp in splits.items():
        fams: dict[str, dict] = {}
        bad_meta = zero = 0
        for s, mm in enumerate(sp.tok_maps):
            if int(np.asarray(mm).max()) >= V:
                fail("structure", f"{name} shard {s} holds an id >= vocab {V}")
        for i in range(len(sp)):
            t, m = sp.example(i)
            nl = int(m[1:].sum())
            if sp.n_loss_meta[i] >= 0 and sp.n_loss_meta[i] not in (nl, int(m.sum())):
                bad_meta += 1
            if nl == 0:
                zero += 1
            f = sp.families[int(sp.family[i])]
            r = fams.setdefault(f, {"examples": 0, "tokens": 0, "loss_tokens": 0})
            r["examples"] += 1
            r["tokens"] += len(t)
            r["loss_tokens"] += nl
        st[name] = {"examples": len(sp), "families": fams, "meta_n_loss_mismatch": bad_meta,
                    "zero_loss_examples": zero, "max_len": int(sp.length.max())}
        if bad_meta:
            fail("structure", f"{name}: {bad_meta} examples whose meta n_loss differs from the mask")
        if zero:
            res["warnings"].append(f"{name}: {zero} examples carry no loss token (compute only)")
    res["checks"]["structure"] = st

    # 5. round trip and masks on a sample of every family
    rng = np.random.Generator(np.random.PCG64([seed, 77]))
    rt = {}
    shown: dict[str, int] = {}
    for name, sp in splits.items():
        k = sample_per_family if name == "train" else val_sample_per_family
        for f_i, f in enumerate(sp.families):
            members = np.flatnonzero(sp.family == f_i)
            pick = rng.choice(members, size=min(k, len(members)), replace=False)
            r = rt.setdefault(f"{name}/{f}", {"checked": 0, "failed": 0, "problems": [], "warnings": 0})
            for i in pick:
                t, m = sp.example(int(i))
                c = check_example(tok, t, m, sp.masked_turns[int(i)])
                r["checked"] += 1
                r["warnings"] += len(c.get("warn", []))
                if not c["ok"]:
                    r["failed"] += 1
                    if len(r["problems"]) < 5:
                        r["problems"].append({"id": sp.ids[int(i)], "problems": c["problems"]})
                kind = ("tool" if c.get("tool_calls") else c["kind"])
                if name == "train" and c["ok"] and kind not in shown and len(shown) < 3:
                    shown[kind] = int(i)
            if r["failed"]:
                fail("round_trip", f"{name}/{f}: {r['failed']} of {r['checked']} examples fail, e.g. "
                     f"{r['problems'][0]}")
            if r["warnings"]:
                res["warnings"].append(f"{name}/{f}: {r['warnings']} replay rows do not re-encode identically")
    res["checks"]["round_trip"] = rt

    # 6. three decoded examples with their loss spans marked
    sp = splits.get("train")
    for kind, i in shown.items():
        t, m = sp.example(i)
        log(f"PREFLIGHT_EXAMPLE {kind} id={sp.ids[i]} family={sp.families[int(sp.family[i])]} tokens={len(t)} "
            f"loss={int(m[1:].sum())} (loss spans between {LOSS_OPEN} and {LOSS_CLOSE}):\n"
            + marked_text(tok, t, m))
    res["examples_shown"] = {k: sp.ids[v] for k, v in shown.items()} if sp is not None else {}
    res["pass"] = not res["failures"]
    return res
