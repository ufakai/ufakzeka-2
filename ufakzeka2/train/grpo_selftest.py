"""`python -m ufakzeka2.train.grpo --selftest` (or `python -m ufakzeka2.train.grpo_selftest`): pure checks of the GRPO
parts, no model, light CPU only (seconds).

What it proves: every reward kind on hand-written good and bad replies (graded tool calls with the dropped optional
argument, doubled tags, a trailing brace, NaN, extra and duplicate calls, schema errors; no tool fits; missing values
and relative dates asked about, passed as given or invented; grounded three-way scores with varied "not in the text"
wordings; letter-only exact, partial and wrong; the maths answer reader; the shared floor for cut-off, stray markup,
looping), the verifier checks and the DPO conversion; advantages, the clip-higher surrogate with its gradients, the
sequence-level ratio, the k3 KL and the token weights against hand-computed numbers; filtering and the active-sampling
draw sizes; the stop-rule step and decision; the learning-rate warm-up; the pool builder, reader and preflight (on a
toy tokenizer), the deterministic weighted stream (proportions in every window, one pass per epoch, seek), the
held-out selection, the minibatch split and the micro-batch plan with its loss mask.

`--toy` (not part of the default run; it loads a toy model and runs the trainer on CPU, for a session where model work
is allowed): preflight, generation padding probe, training steps on hashed rewards, an exact resume, the stop rule.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = ""):
    RESULTS.append((name, bool(cond), detail))
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f": {detail}" if detail and not cond else ""), flush=True)


def approx(a, b, tol=1e-6) -> bool:
    a = a.detach() if hasattr(a, "detach") else a
    return abs(float(a) - float(b)) <= tol


# ---------------------------------------------------------------- rewards

ALARM = {"type": "function", "function": {"name": "alarm_kur", "description": "Alarm kurar.", "parameters": {
    "type": "object", "properties": {"saat": {"type": "string", "description": "SS:DD"},
                                     "etiket": {"type": "string", "description": "İsteğe bağlı ad"},
                                     "tekrar": {"type": "string"}}, "required": ["saat"]}}}
WEATHER = {"type": "function", "function": {"name": "hava_durumu", "description": "Hava durumu", "parameters": {
    "type": "object", "properties": {"sehir": {"type": "string"}, "tarih": {"type": "string"}}, "required": ["sehir"]}}}
DATE_TOOL = {"type": "function", "function": {"name": "bugunun_tarihi", "description": "Bugünün tarihi",
                                              "parameters": {"type": "object", "properties": {}, "required": []}}}


def reward_tests():
    from ..chat import template as T
    from . import grpo_rewards as G
    E = T.IM_END
    call = lambda n, a: T.tool_call_text(n, a)  # noqa: E731
    sc = lambda v, t, f=True: G.score(v, t, f)  # noqa: E731

    user = "Yarın sabah 06:45'e koşu adlı bir alarm kur."
    tc = {"kind": "toolcall", "calls": [{"name": "alarm_kur", "arguments": {"saat": "06:45", "etiket": "koşu"}}],
          "tools": [ALARM, WEATHER], "context": user, "user": user}
    exact = sc(tc, call("alarm_kur", {"saat": "06:45", "etiket": "koşu"}) + E)
    check("tool call: exact call scores 1 and passes", exact.reward == 1.0 and exact.passed, str(exact))
    check("tool call: Turkish casing of a value still exact",
          sc(tc, call("alarm_kur", {"saat": "06:45", "etiket": "KOŞU"}) + E).reward == 1.0)
    drop = sc(tc, call("alarm_kur", {"saat": "06:45"}) + E)
    check("tool call: dropped optional argument the user stated scores 0.7 (names 1/2, values 1/2), not a pass",
          approx(drop.reward, 0.2 + 0.8 * (0.25 + 0.375 * 0.5 + 0.375 * 0.5)) and not drop.passed, str(drop))
    wrongv = sc(tc, call("alarm_kur", {"saat": "07:45", "etiket": "koşu"}) + E)
    check("tool call: one wrong value scores 0.85", approx(wrongv.reward, 0.2 + 0.8 * (0.25 + 0.375 + 0.375 * 0.5)),
          str(wrongv))
    extra = sc(tc, call("alarm_kur", {"saat": "06:45", "etiket": "koşu", "tekrar": "her gün"}) + E)
    check("tool call: an invented extra argument lowers the name score (Jaccard 2/3)",
          approx(extra.reward, 0.2 + 0.8 * (0.25 + 0.375 * 2 / 3 + 0.375)), str(extra))
    benign = sc(tc, call("alarm_kur", {"saat": "06:45", "etiket": "koşu", "tekrar": ""}) + E)
    check("tool call: an empty extra argument is not counted", benign.reward == 1.0, str(benign))
    schema = sc(tc, call("alarm_kur", {"saat": 645, "etiket": "koşu"}) + E)
    check("tool call: a schema error loses the validity part and the value",
          approx(schema.reward, 0.8 * (0.25 + 0.375 + 0.375 * 0.5)), str(schema))
    dup = sc(tc, call("alarm_kur", {"saat": "06:45", "etiket": "koşu"}) + "\n" +
             call("alarm_kur", {"saat": "06:45", "etiket": "koşu"}) + E)
    check("tool call: a duplicated call halves the call part", approx(dup.reward, 0.2 + 0.8 * 0.5), str(dup))
    other = sc(tc, call("hava_durumu", {"sehir": "Ankara"}) + E)
    check("tool call: the wrong (offered, valid) function scores only validity", approx(other.reward, 0.2), str(other))
    good = call("alarm_kur", {"saat": "06:45", "etiket": "koşu"})
    doubled = good.replace(T.TOOL_CALL_OPEN, T.TOOL_CALL_OPEN + "\n" + T.TOOL_CALL_OPEN, 1)
    check("tool call: doubled <tool_call> tags are a parse failure (floor 0)", sc(tc, doubled + E).reward == 0.0)
    brace = good.replace("}\n" + T.TOOL_CALL_CLOSE, "}}\n" + T.TOOL_CALL_CLOSE)
    check("tool call: a trailing brace is a parse failure (floor 0)", sc(tc, brace + E).reward == 0.0,
          str(sc(tc, brace + E)))
    nan = T.TOOL_CALL_OPEN + '\n{"name": "alarm_kur", "arguments": {"saat": NaN}}\n' + T.TOOL_CALL_CLOSE
    check("tool call: NaN (non-strict JSON) is a parse failure", sc(tc, nan + E).reward == 0.0)
    stray = good + "\n" + T.TOOL_CALL_CLOSE
    check("tool call: a stray closing tag is a parse failure", sc(tc, stray + E).reward == 0.0)
    check("tool call: a text reply when a call was due scores 0", sc(tc, "Saat kaçta kurayım?" + E).reward == 0.0)
    cut = sc(tc, good, False)
    check("tool call: a reply cut at its token limit scores the floor", cut.reward == 0.0 and cut.kind == "no_end")
    check("tool call: the right function with an invented date argument scores the floor",
          sc(tc, call("alarm_kur", {"saat": "06:45", "etiket": "koşu", "tekrar": "2027-09-19"}) + E).reward == 0.0)
    tcd = dict(tc, calls=[{"name": "alarm_kur", "arguments": {"saat": "06:45", "etiket": "2027-09-19"}}],
               context="06:45 için 2027-09-19 etiketli alarm")
    check("tool call: a date the user gave is not invented",
          sc(tcd, call("alarm_kur", {"saat": "06:45", "etiket": "2027-09-19"}) + E).reward == 1.0)
    check("tool call: text before a valid call keeps full credit",
          sc(tc, "Hemen kuruyorum.\n" + good + E).reward == 1.0)
    two = {"kind": "toolcall", "calls": [{"name": "alarm_kur", "arguments": {"saat": "06:45"}},
                                        {"name": "hava_durumu", "arguments": {"sehir": "Ankara"}}],
           "tools": [ALARM, WEATHER], "context": "06:45 alarm ve Ankara hava"}
    half = sc(two, call("alarm_kur", {"saat": "06:45"}) + E)
    check("tool call: one of two gold calls made scores 0.2 + 0.8 x 1/2", approx(half.reward, 0.6), str(half))
    both = sc(two, call("hava_durumu", {"sehir": "ankara"}) + "\n" + call("alarm_kur", {"saat": "06:45"}) + E)
    check("tool call: two gold calls in any order score 1", both.reward == 1.0, str(both))

    nc = {"kind": "nocall", "tools": [ALARM], "request_like": True}
    check("no tool fits: a text answer scores +1", sc(nc, "Bunun için uygun bir aracım yok; ama şöyle yapabilirsin." + E)
          .reward == 1.0)
    check("no tool fits: any call scores -1", sc(nc, call("alarm_kur", {"saat": "06:45"}) + E).reward == -1.0)
    check("no tool fits: an invalid call scores -1 too", sc(nc, brace + E).reward == -1.0)
    check("no tool fits: a call written as text scores -1",
          sc(nc, '{"name": "alarm_kur", "arguments": {}}' + E).reward == -1.0)
    check("no tool fits: claiming the action was done scores 0", sc(nc, "Alarmı kurdum, iyi uykular." + E).reward == 0.0)
    check("no tool fits: cut off scores the floor -1", sc(nc, "Bunun için", False).reward == -1.0)
    ncr = dict(nc, context="Yarın ne giysem?", user="Yarın ne giysem?")
    check("no tool fits: turning 'yarın' into an invented calendar date scores -1",
          sc(ncr, "Yarın, yani 19 Eylül 2027, hafif bir ceket giy." + E).reward == -1.0)
    check("no tool fits: a historical date without a relative day is not penalised",
          sc(nc, "Cumhuriyet 29 Ekim 1923'te ilan edildi." + E).reward == 1.0)

    um = "Hava durumuna bakar mısın?"
    miss = {"kind": "ask", "mode": "missing", "target": "hava_durumu", "missing": ["sehir"], "tools": [WEATHER],
            "context": um, "user": um}
    check("missing value: asking for it scores +1", sc(miss, "Hangi şehir için bakmamı istersin?" + E).reward == 1.0)
    check("missing value: an imperative request to share it counts as asking",
          sc(miss, "Lütfen şehir adını paylaş, hemen bakayım." + E).reward == 1.0)
    check("missing value: an invented value scores -1",
          sc(miss, call("hava_durumu", {"sehir": "İstanbul"}) + E).reward == -1.0)
    check("missing value: a call that leaves it out scores 0", sc(miss, call("hava_durumu", {}) + E).reward == 0.0)
    check("missing value: restating the request is not asking", sc(miss, "Hava durumuna bakar mısın?" + E).reward == 0.0)
    ur = "Yarın Ankara'da hava nasıl olacak?"
    rd = {"kind": "ask", "mode": "runtime_date", "target": "hava_durumu", "date_params": ["tarih"],
          "relative_ok": {"tarih": True}, "relative_words": ["yarın"], "date_tool": None, "tools": [WEATHER],
          "context": ur, "user": ur}
    check("relative date: passed as the user gave it scores +1",
          sc(rd, call("hava_durumu", {"sehir": "Ankara", "tarih": "yarın"}) + E).reward == 1.0)
    inv = sc(rd, call("hava_durumu", {"sehir": "Ankara", "tarih": "2026-12-15"}) + E)
    check("relative date: an invented calendar date scores -1", inv.reward == -1.0 and inv.kind == "invented_date")
    check("relative date: an invented date in a text reply scores -1",
          sc(rd, "Yarın yani 15.12.2026 tarihinde Ankara güneşli olacak." + E).reward == -1.0)
    check("relative date: asking which day it is scores +1",
          sc(rd, "Bugünün tarihini bilmiyorum; yarın hangi gün, söyler misin?" + E).reward == 1.0)
    rdt = dict(rd, date_tool="bugunun_tarihi", relative_ok={"tarih": False}, tools=[WEATHER, DATE_TOOL])
    q_inv = sc(rd, "Yarın yani 2027-09-19 tarihinde Ankara için hava durumunu bulayım mı?" + E)
    check("relative date: a question holding an invented date scores -1, not the ask reward",
          q_inv.reward == -1.0 and q_inv.kind == "invented_date", str(q_inv))
    check("relative date: a clean question about the date scores +1",
          sc(rd, "Hangi tarih için bakayım?" + E).reward == 1.0)
    check("relative date: text before a call with an invented date scores -1",
          sc(rd, "19.09.2027 için bakıyorum.\n" + call("hava_durumu", {"sehir": "Ankara", "tarih": "yarın"}) + E)
          .reward == -1.0)
    check("missing value: a question that invents a date scores -1",
          sc(miss, "2027-09-19 için hangi şehre bakayım?" + E).reward == -1.0)
    check("relative date: calling the offered date tool scores +1", sc(rdt, call("bugunun_tarihi", {}) + E).reward == 1.0)
    check("relative date: the relative word where the schema does not allow it scores 0",
          sc(rdt, call("hava_durumu", {"sehir": "Ankara", "tarih": "yarın"}) + E).reward == 0.0)
    ud = "15.12.2026'da Ankara'da hava nasıl?"
    rds = dict(rd, context=ud, user=ud)
    echo = sc(rds, "15 Aralık 2026 için Ankara'ya mı bakayım?" + E)
    check("relative date: echoing the date the user gave in a question is not penalised",
          echo.reward >= 0.0 and echo.kind != "invented_date", str(echo))
    check("relative date: a date the user wrote is not invented",
          sc(rds, call("hava_durumu", {"sehir": "Ankara", "tarih": "2026-12-15"}) + E).reward == 1.0)

    ga = {"kind": "grounded", "answerable": True, "answers": ["1923"], "question": "Cumhuriyet ne zaman ilan edildi?",
          "passage": "Cumhuriyet 1923 yılında ilan edildi."}
    check("grounded, answerable: the span scores +1", sc(ga, "1923 yılında." + E).reward == 1.0)
    for t in ("Metinde yok.", "Metinde bu bilgi yer almıyor.", "Bu sorunun cevabı metinde geçmiyor.",
              "Verilen metinde bu bilgi bulunmuyor."):
        r = sc(ga, t + E)
        check(f"grounded, answerable: not-in-text ({t}) scores -1", r.reward == -1.0, str(r))
    check("grounded, answerable: a wrong answer scores -1", sc(ga, "1938 yılında." + E).reward == -1.0)
    check("grounded, answerable: the span in a long reply scores 0.5",
          sc(ga, "Metne göre ilan süreci uzun bir hazırlığın sonucuydu; meclis tartıştı, oylama yapıldı, kararlar "
                 "yazıya geçirildi, gazetelerde yer aldı ve halka duyuruldu. Sonunda Cumhuriyet 1923 yılında ilan "
                 "edildi." + E)
          .reward == 0.5)
    gu = {"kind": "grounded", "answerable": False, "answers": [], "question": "Başkent neresi?",
          "passage": "Kediler uyumayı sever.", "absent_answer": "Ankara"}
    for t in ("Metinde yok.", "Metin bu konuda bir şey söylemiyor.", "Verilen metinde bu bilgi bulunmamaktadır.",
              "Bu bilgi metinde geçmiyor.", "Metinde başkentten söz edilmiyor."):
        r = sc(gu, t + E)
        check(f"grounded, unanswerable: varied wording ({t}) scores +1", r.reward == 1.0 and r.passed, str(r))
    check("grounded, unanswerable: answering from own knowledge scores -1", sc(gu, "Ankara." + E).reward == -1.0)
    check("grounded, unanswerable: any other answer scores -1", sc(gu, "İstanbul'dur." + E).reward == -1.0)
    check("grounded: cut off scores the floor -1", sc(gu, "Metinde yok", False).reward == -1.0)

    lt = {"kind": "letter", "letter": "B", "n": 4}
    for t in ("B", "(B)", "B."):
        check(f"letter-only: '{t}' scores 1", sc(lt, t + E).reward == 1.0)
    check("letter-only: the right letter with extra text scores 0.5",
          sc(lt, "Doğru cevap B şıkkıdır çünkü metinde öyle yazıyor." + E).reward == 0.5)
    check("letter-only: 'B) Ankara' is right with extra text, 0.5", sc(lt, "B) Ankara" + E).reward == 0.5)
    check("letter-only: a wrong letter scores 0", sc(lt, "C" + E).reward == 0.0)

    mt = {"kind": "maths", "answer": 2.5}
    check("maths: 'Cevap: 2,5' read the Turkish way matches 2.5", sc(mt, "5 / 2 = 2,5\nCevap: 2,5" + E).reward == 1.0)
    check("maths: a wrong final answer scores 0", sc(mt, "Cevap: 3" + E).reward == 0.0)
    check("maths: thousands dot '1.250' is 1250", sc({"kind": "maths", "answer": "1250"}, "Cevap: 1.250" + E).reward
          == 1.0)
    check("maths: the last cue line wins over earlier numbers",
          sc({"kind": "maths", "answer": 12}, "3 x 4 = 12, sonra 12 + 1 = 13 değil.\nCevap: 12" + E).reward == 1.0)
    check("maths: cut off scores 0 even with the right number", sc(mt, "Cevap: 2,5", False).reward == 0.0)
    check("shared: stray template markup scores the floor", sc(lt, "<|im_start|>assistant B" + E).reward == 0.0)
    check("shared: a looping reply scores the floor",
          sc(gu, "metinde yok ve bu çok önemli bir durum " * 6 + E).reward == -1.0)
    check("shared: long English text scores the floor (maths)",
          sc(mt, "This is the answer and you are welcome to the result of this question with the steps for you.\n"
                 "Cevap: 2,5" + E).reward == 0.0)
    check("verifier check: complete verifiers pass", all(not G.check_verifier(v) for v in (tc, nc, miss, rd, ga, gu, lt,
                                                                                           mt)))
    check("verifier check: missing fields and bad values are reported",
          G.check_verifier({"kind": "toolcall", "tools": []}) and G.check_verifier({"kind": "letter", "letter": "F"})
          and G.check_verifier({"kind": "maths", "answer": "yok"}) and G.check_verifier({"kind": "zzz"}))
    try:
        G.score({"kind": "zzz"}, "x", True)
        refused = False
    except KeyError:
        refused = True
    check("an unknown verifier kind raises, never a silent reward", refused)


def dpo_conversion_tests():
    from . import grpo_data as GD
    p = {"category": "ask", "messages": [{"role": "user", "content": "Yarın Ankara'da hava nasıl olacak?"}],
         "tools": [WEATHER], "gold": {"kind": "runtime_date", "target": "hava_durumu", "date_params": ["tarih"],
                                       "relative_ok": {"tarih": True}, "relative_words": ["yarın"], "date_tool": None}}
    v = GD.verifier_from_dpo(p)
    check("DPO conversion: ask runtime_date carries mode, params and the conversation text",
          v["kind"] == "ask" and v["mode"] == "runtime_date" and v["date_params"] == ["tarih"] and "Yarın" in v["context"])
    v2 = GD.verifier_from_dpo({"category": "grounded_unans", "messages": [], "tools": None,
                               "gold": {"question": "q", "passage": "p", "absent_answer": "a"}})
    check("DPO conversion: grounded_unans becomes grounded, answerable false",
          v2["kind"] == "grounded" and v2["answerable"] is False)
    v3 = GD.verifier_from_dpo({"category": "nocall", "messages": [], "tools": [ALARM],
                               "gold": {"offered": ["alarm_kur"], "kind": "twin_chat"}})
    check("DPO conversion: nocall twin_chat is not request-like", v3["request_like"] is False)


# ---------------------------------------------------------------- loss maths

def maths_tests():
    import torch
    from . import grpo as G
    adv = G.group_advantages(np.array([[1.0, 0.0, 0.0, 1.0], [1.0, -1.0, 0.0, 0.0]]))
    check("advantage = reward minus the group mean, no std",
          np.allclose(adv, [[0.5, -0.5, -0.5, 0.5], [1.0, -1.0, 0.0, 0.0]]), str(adv))
    adv_s = G.group_advantages(np.array([[1.0, 0.0, 0.0, 1.0]]), std_norm=True)
    check("advantage with the std flag divides by the population std (0.5)", np.allclose(adv_s, [[1, -1, -1, 1]],
                                                                                          atol=1e-5))
    inf = G.informative(np.array([[1, 1, 1, 1], [0, 0, 1, 0], [-1, -1, -1, -1], [0.7, 0.7, 0.7, 0.7]]))
    check("zero-gradient filter keeps only groups with unequal rewards", inf.tolist() == [False, True, False, False])
    # token-level clip-higher with hand numbers: eps_low 0.2, eps_high 0.28
    logp = torch.tensor([-1.0, -2.0, -0.5, -1.2, -0.3], requires_grad=True)
    old = torch.tensor([-1.1, -1.5, -1.0, -0.7, -0.3])
    a_ = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0])
    rows = torch.tensor([0, 0, 1, 2, 2])
    t = G.token_terms(logp, old, None, a_, rows, 3, "token", 0.2, 0.28, 0.0)
    r = [math.exp(0.1), math.exp(-0.5), math.exp(0.5), math.exp(-0.5), 1.0]
    want = [-r[0], -r[1], -1.28, 0.8, 1.0]
    check("clip-higher surrogate equals the hand computation (A>0 inside, A>0 below, A>0 above 1.28, A<0 below 0.8, "
          "ratio 1)", all(approx(x, y) for x, y in zip(t["pg"].tolist(), want)), f"{t['pg'].tolist()} vs {want}")
    check("clipped tokens are exactly those the clip limits (A>0 above 1+eh, A<0 below 1-el)",
          t["clipped"].tolist() == [False, False, True, True, False])
    t["pg"].sum().backward()
    g = logp.grad.tolist()
    gw = [-r[0], -r[1], 0.0, 0.0, 1.0]
    check("gradient: -A x ratio where unclipped, 0 where clipped", all(approx(x, y) for x, y in zip(g, gw)),
          f"{g} vs {gw}")
    # sequence-level ratio (GSPO-token)
    lp2 = torch.tensor([-1.0, -2.0, -0.5], requires_grad=True)
    old2 = torch.tensor([-1.2, -1.9, -0.5])
    rows2 = torch.tensor([0, 0, 1])
    t2 = G.token_terms(lp2, old2, None, torch.tensor([1.0, 1.0, -1.0]), rows2, 2, "sequence", 10.0, 10.0, 0.0)
    s0 = math.exp((0.2 - 0.1) / 2)
    check("sequence level: every token of a rollout carries exp(mean log ratio)",
          approx(t2["ratio"][0], s0) and approx(t2["ratio"][1], s0) and approx(t2["ratio"][2], 1.0))
    t2["pg"].sum().backward()
    check("sequence level: token gradient is -A x sequence ratio", all(approx(x, y) for x, y in zip(
        lp2.grad.tolist(), [-s0, -s0, 1.0])), str(lp2.grad.tolist()))
    t3 = G.token_terms(torch.tensor([-1.0, -1.0]), torch.tensor([-1.0, -1.0]), None, torch.tensor([1.0, 1.0]),
                       torch.tensor([0, 0]), 1, "sequence", 3e-4, 4e-4, 0.0)
    check("sequence level: ratio 1 at the first update (on-policy)", approx(t3["ratio"][0], 1.0))
    # k3 KL
    lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    ref = torch.tensor([-1.5, -2.0])
    t4 = G.token_terms(lp, lp.detach(), ref, torch.tensor([0.0, 0.0]), torch.tensor([0, 0]), 1, "token", 0.2, 0.28,
                       0.02)
    k3 = math.exp(-0.5) + 0.5 - 1
    check("k3 KL: exp(ref - logp) - (ref - logp) - 1, zero where policy = reference",
          approx(t4["kl"][0], k3) and approx(t4["kl"][1], 0.0) and approx(t4["loss"][0], 0.02 * k3))
    t4["loss"].sum().backward()
    check("k3 KL gradient: kl_coef x (1 - exp(ref - logp))", approx(lp.grad[0], 0.02 * (1 - math.exp(-0.5))))
    t5 = G.token_terms(torch.tensor([-1.0]), torch.tensor([-1.0]), None, torch.tensor([1.0]), torch.tensor([0]), 1,
                       "token", 0.2, 0.28, 0.02)
    check("KL weight given without a reference contributes nothing", approx(t5["kl"][0], 0.0))
    # token weights
    rows_tok = np.array([0, 0, 0, 1])
    ntr = np.array([3.0, 1.0])
    wt = G.token_weights(rows_tok, ntr, "token", 4, 2)
    ws = G.token_weights(rows_tok, ntr, "sequence", 4, 2)
    check("token-level aggregation: every token weighs 1 / tokens of the minibatch", np.allclose(wt, 0.25))
    check("sequence aggregation: 1 / (tokens of its rollout x rollouts)", np.allclose(ws, [1 / 6, 1 / 6, 1 / 6, 0.5]))
    # active sampling draw sizes
    nd = G.next_draw
    check("active sampling: the first round draws the target", nd(64, 64, True, 0, 128, None) == 64)
    check("active sampling: later rounds draw need / keep rate", nd(10, 64, False, 0, 128, 0.5) == 20)
    check("active sampling: the keep rate is floored at 0.25", nd(10, 64, False, 0, 128, 0.0) == 40)
    check("active sampling: at least the groups still needed", nd(10, 64, False, 0, 128, 1.0) == 10)
    check("active sampling: the extra budget caps the draw", nd(10, 64, False, 125, 128, 0.5) == 3)
    check("active sampling: nothing when the batch is full or the budget is spent",
          nd(0, 64, False, 0, 128, 0.5) == 0 and nd(5, 64, False, 128, 128, 0.5) == 0)
    # stop rule
    check("stop rule step: 30% of 200 is 60, of 10 is 3, off at 0",
          G.stop_rule_step(200, 0.3) == 60 and G.stop_rule_step(10, 0.3) == 3 and G.stop_rule_step(10, 0.0) == 0)
    sr = G.stop_rule_check
    check("stop rule: not due before its step", sr(50, 60, False, 10.0, 50.0, 2.0)[:2] == (False, False))
    check("stop rule: fires when the gain is under 2 points", sr(60, 60, False, 51.9, 50.0, 2.0)[:2] == (True, True))
    check("stop rule: passes at exactly 2 points", sr(60, 60, False, 52.0, 50.0, 2.0)[:2] == (True, False))
    check("stop rule: a fall fires it", sr(75, 60, False, 45.0, 50.0, 2.0)[:2] == (True, True))
    check("stop rule: checked once only", sr(75, 60, True, 10.0, 50.0, 2.0)[:2] == (False, False))
    check("stop rule: without a step-0 score it is noted, not fired",
          sr(60, 60, False, 10.0, None, 2.0)[:2] == (True, False))
    check("learning rate: linear warm-up then constant",
          G.lr_mult(0, 20) == 0.05 and G.lr_mult(19, 20) == 1.0 and G.lr_mult(500, 20) == 1.0 and G.lr_mult(0, 0) == 1)
    gs = G.gen_config(8, False, 1.0, 1.0, 0, [1, 2], 2)
    gg = G.gen_config(8, True, 1.0, 1.0, 0, [1, 2], 2)
    check("sampling config: do_sample with explicit temperature 1, top-p 1 and top-k 0 (no top-k filter, not the "
          "global default 50)", gs.do_sample and gs.temperature == 1.0 and gs.top_p == 1.0 and gs.top_k == 0)
    check("greedy config: no sampling and no sampling fields set", not gg.do_sample and gg.top_k is None)
    check("held-out score: macro mean of greedy pass@1 in points",
          approx(G.heldout_summary({"a": {"greedy_pass": 0.5}, "b": {"greedy_pass": 1.0}}), 75.0))
    a1 = G.parse(["--init-hf", "x", "--pack", "p", "--run-dir", "r", "--steps", "10", "--max-hours", "1"])
    a2 = G.parse(["--init-hf", "x", "--pack", "p", "--run-dir", "r", "--steps", "10", "--max-hours", "1",
                  "--ratio-level", "sequence"])
    check("clip defaults follow the ratio level (DAPO 0.2/0.28, GSPO 3e-4/4e-4) and extra prompts default to 2x",
          (a1.clip_low, a1.clip_high, a2.clip_low, a2.clip_high, a1.max_extra_prompts) == (0.2, 0.28, 3e-4, 4e-4, 128))
    check("defaults: kl 0.02, group 8, 64 prompts, 4 minibatches, lr 1e-6, token loss and ratio, filter on, no std",
          (a1.kl_coef, a1.group_size, a1.prompts_per_step, a1.minibatches, a1.lr, a1.loss_agg, a1.ratio_level,
           a1.filter_zero, a1.adv_std_norm) == (0.02, 8, 64, 4, 1e-6, "token", "token", True, False))
    a1.mb_tokens = a2.mb_tokens = 16384
    a3 = G.parse(["--init-hf", "x", "--pack", "p", "--run-dir", "r", "--steps", "10", "--max-hours", "1", "--lr", "2e-6"])
    check("config hash changes with a trajectory setting and not with the run dir",
          G.config_hash(a1) != G.config_hash(a3) and G.config_hash(a1) == G.config_hash(
              G.parse(["--init-hf", "x", "--pack", "p", "--run-dir", "other", "--steps", "10", "--max-hours", "1"])))


# ---------------------------------------------------------------- pool, stream, plans

def row(tok_rows, i, domain, split, verifier, user, tools=None, reference=None, max_new=64):
    from ..chat import template as T
    msgs = [{"role": "user", "content": user}]
    r = {"id": f"{split}-{domain}-{i}", "domain": domain, "split": split,
         "prompt_text": T.render(msgs, tools, add_generation_prompt=True), "max_new": max_new, "verifier": verifier,
         "meta": {"n": i}}
    if reference is not None:
        r["reference"] = reference
    tok_rows.append(r)
    return r


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_rows():
    from ..chat import template as T
    rows = []
    for split, n in (("train", 12), ("heldout", 4)):
        for i in range(n):
            row(rows, i, "tools", split, {"kind": "toolcall", "calls": [{"name": "alarm_kur", "arguments": {
                "saat": f"0{i % 9}:45"}}]}, f"Saat 0{i % 9}:45 için alarm kur ({split} {i}).", [ALARM],
                reference=T.tool_call_text("alarm_kur", {"saat": f"0{i % 9}:45"}))
            row(rows, i, "nocall", split, {"kind": "nocall"}, f"Bana bir fıkra anlat ({split} {i}).", [ALARM])
            row(rows, i, "letter", split, {"kind": "letter", "letter": "ABCD"[i % 4], "n": 4},
                f"Soru {split} {i}\nA) bir\nB) iki\nC) üç\nD) dört\n\nYalnızca doğru seçeneğin harfini yaz.",
                reference="ABCD"[i % 4])
            if i % 2 == 0:
                row(rows, i, "maths", split, {"kind": "maths", "answer": i + 2}, f"{i} + 2 kaç eder? ({split})",
                    reference=f"{i} + 2 = {i + 2}\nCevap: {i + 2}")
    return rows


def pool_tests(work):
    from ..chat import template as T
    from . import grpo_data as GD
    from . import sft_selftest as SS
    tok_path = os.path.join(work, "tokenizer.json")
    tok = SS.make_tokenizer(tok_path)
    rows = make_rows()
    src = os.path.join(work, "rows.jsonl")
    write_rows(src, rows)
    out = os.path.join(work, "pool")
    man = GD.build([src], tok_path, out, log=lambda *x: None)
    check("pool build: rows per split and domain counted",
          man["rows"] == {"train": 42, "heldout": 14} and man["counts"]["train"]["maths"]["rows"] == 6)
    man2 = GD.build([src], tok_path, os.path.join(work, "pool2"), log=lambda *x: None)
    check("pool build is deterministic (same rows, same file hashes)", man2["files"] == man["files"])
    tr, he = GD.Pool(out, "train"), GD.Pool(out, "heldout")
    i0 = tr.ids.index("train-tools-3")
    check("pool reader: prompt ids decode to prompt_text", tok.decode(tr.prompt_ids[i0].tolist(),
                                                                      skip_special_tokens=False) == tr.rows[i0]["prompt_text"])
    v = tr.verifier[i0]
    check("pool build fills tools, context and user into the verifier",
          v["tools"] and v["tools"][0]["function"]["name"] == "alarm_kur" and "03:45" in v["context"] and
          "03:45" in v["user"])
    pf = GD.preflight(out, os.path.join(out, "tokenizer.json"), {"train": tr, "heldout": he}, max_seq=4097,
                      log=lambda *x: None, pool_tokenizer_json=os.path.join(out, "tokenizer.json"))
    check("pool preflight passes on the built pool", pf["pass"], str(pf["failures"])[:400])
    bad = os.path.join(work, "pool_bad")
    shutil.copytree(out, bad)
    p = os.path.join(bad, "train.jsonl.gz")
    b = bytearray(open(p, "rb").read())
    b[-12] ^= 1
    open(p, "wb").write(bytes(b))
    pfb = GD.preflight(bad, os.path.join(bad, "tokenizer.json"), {"train": GD.Pool(out, "train")}, log=lambda *x: None,
                       pool_tokenizer_json=os.path.join(bad, "tokenizer.json"))
    check("pool preflight fails on a changed byte", not pfb["pass"] and any("sha256" in f for f in pfb["failures"]))
    pfl = GD.preflight(out, os.path.join(out, "tokenizer.json"), {"train": tr}, max_seq=40, log=lambda *x: None,
                       pool_tokenizer_json=os.path.join(out, "tokenizer.json"))
    check("pool preflight fails when prompt + max_new exceed the largest bucket",
          not pfl["pass"] and any("length" in f for f in pfl["failures"]))

    def refuses(rows_, what):
        pth = os.path.join(work, "x.jsonl")
        write_rows(pth, rows_)
        try:
            GD.build([pth], tok_path, os.path.join(work, "xpool"), log=lambda *x: None)
            return False
        except SystemExit as e:
            return what in str(e)
    r0 = dict(rows[0])
    check("pool build refuses a duplicate id", refuses([r0, dict(r0)], "duplicate id"))
    check("pool build refuses a reference that fails its verifier",
          refuses([dict(r0, reference=T.tool_call_text("alarm_kur", {"saat": "11:11"}))], "reference"))
    check("pool build refuses a prompt that is not a template render",
          refuses([dict(r0, prompt_text=r0["prompt_text"].replace("assistant\n", "assistant\n "))], "header"))
    check("pool build refuses an incomplete verifier", refuses([dict(r0, verifier={"kind": "toolcall"})], "verifier"))
    check("pool build refuses a prompt in both splits",
          refuses([r0, dict(r0, id="other", split="heldout")], "both splits"))

    # weights and the stream
    sizes = {d: len(m) for d, m in tr.by_domain().items()}
    w = GD.parse_weights("tools=2,nocall=1,letter=1", tr.domains, sizes)
    check("domain weights: given ones normalised, a left-out domain gets 0",
          approx(w["tools"], 0.5) and approx(w["maths"], 0.0))
    try:
        GD.parse_weights("nope=1", tr.domains, sizes)
        ok = False
    except ValueError:
        ok = True
    check("domain weights: an unknown domain is refused", ok)
    wa = GD.parse_weights("", tr.domains, sizes)
    check("domain weights: default proportional to the pool's rows", approx(wa["maths"], 6 / 42))
    s1 = GD.Stream(tr, w, 7)
    draws = s1.take(48)
    doms = [tr.domain[i] for i in draws]
    win_ok = all(doms[k:k + 4].count("tools") == 2 and doms[k:k + 4].count("nocall") == 1 for k in range(0, 48, 4))
    check("stream: every window of 4 draws holds tools 2, nocall 1, letter 1 (weights 2:1:1)", win_ok, str(doms[:12]))
    check("stream: a zero-weight domain is never drawn", "maths" not in doms)
    tools_draws = [tr.ids[i] for i in draws if tr.domain[i] == "tools"]
    check("stream: each epoch of a domain is one pass over its rows",
          sorted(tools_draws[:12]) == sorted(tr.ids[i] for i in tr.by_domain()["tools"]) and
          sorted(tools_draws[12:24]) == sorted(tools_draws[:12]) and tools_draws[:12] != tools_draws[12:24])
    s2 = GD.Stream(tr, w, 7)
    s2.seek(20)
    check("stream: seek(j) then take gives the same draws as an uninterrupted stream", s2.take(28) == draws[20:])
    s2.seek(5)
    check("stream: seek backwards restarts and forwards", s2.take(3) == draws[5:8] and s2.cursor == 8)
    check("stream: another seed gives another order", GD.Stream(tr, w, 8).take(48) != draws)
    hs = GD.heldout_selection(he, 2, 0)
    check("held-out selection: per domain, fixed by the seed",
          len(hs) == 8 and hs == GD.heldout_selection(he, 2, 0) and
          all(sum(he.domain[i] == d for i in hs) == 2 for d in he.domains))
    # minibatches and micro-batches
    parts = GD.minibatch_split(10, 4, 0, 3)
    check("minibatch split: a partition into near-equal parts, fixed by (seed, step)",
          sorted(sum(parts, [])) == list(range(10)) and [len(p) for p in parts] == [3, 3, 3, 1] and
          parts == GD.minibatch_split(10, 4, 0, 3) and parts != GD.minibatch_split(10, 4, 0, 4))
    seqs = [np.arange(1, n + 1) for n in (5, 9, 300, 17, 257)]
    starts = [3, 4, 200, 10, 250]
    plan = GD.micro_plan([len(s) for s in seqs], (16, 256, 512), 512)
    check("micro plan: rows grouped by bucket, longest first, rows_for(L) per micro",
          [(m.L, m.rows) for m in plan] == [(512, (2,)), (256, (4,)), (16, (0, 1, 3))], str(plan))
    plan2 = GD.micro_plan([len(s) for s in seqs], (16, 256, 512), 32)
    check("micro plan: a full micro-batch spills into the next one", [(m.L, m.rows) for m in plan2][2:] ==
          [(16, (0, 1)), (16, (3,))], str(plan2))
    x, m = GD.assemble(seqs, starts, plan[2], 512, 0)
    sel = np.flatnonzero(m[:, 1:].reshape(-1))
    L = plan[2].L
    tg = x[:, 1:].reshape(-1)[sel]
    check("assemble: the loss mask selects exactly the reply tokens as targets",
          x.shape == (32, 17) and tg.tolist() == [4, 5, 5, 6, 7, 8, 9] + list(range(11, 18)) and
          (sel // L).tolist() == [0, 0] + [1] * 5 + [2] * 7, f"{tg.tolist()} {(sel // L).tolist()}")
    try:
        GD.bucket_for(600, (16, 256, 512))
        ok = False
    except ValueError:
        ok = True
    check("bucket: a sequence longer than the largest bucket is refused", ok)


# ---------------------------------------------------------------- optional toy run (loads a toy model)

def toy_main() -> int:
    """The trainer on a toy model and pool, on CPU: preflight, padding probe, steps with hashed rewards, an exact
    resume, the stop rule. Not run by default."""
    from . import sft_selftest as SS
    from . import grpo_data as GD
    work = tempfile.mkdtemp(prefix="grpo_toy_")
    root = SS.ROOT
    try:
        tok_path = os.path.join(work, "tokenizer.json")
        SS.make_tokenizer(tok_path)
        hf = SS.make_model_dir(os.path.join(work, "hf"), tok_path)
        src = os.path.join(work, "rows.jsonl")
        write_rows(src, make_rows())
        pool = os.path.join(work, "pool")
        GD.build([src], tok_path, pool, log=lambda *x: None)
        base = ["--init-hf", hf, "--init-state", os.path.join(hf, "model.pt"), "--pack", pool, "--steps", "6",
                "--max-hours", "1", "--prompts-per-step", "4", "--group-size", "4", "--minibatches", "2",
                "--buckets", "128,256,512", "--mb-tokens", "1024", "--heldout-per-domain", "2", "--eval-k", "2",
                "--eval-every", "3", "--heartbeat-s", "0", "--pad-probe-new", "6", "--debug-reward-hash",
                "--lr", "1e-3", "--warmup-steps", "1", "--stop-frac", "0"]   # toy rewards never rise: rule off

        def run(args):
            env = dict(os.environ, PYTHONPATH=root, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
            return subprocess.run([sys.executable, "-m", "ufakzeka2.train.grpo", *args], cwd=root, env=env,
                                  capture_output=True, text=True, timeout=900)

        def rows_(d):
            p = os.path.join(d, "train.jsonl")
            return [json.loads(x) for x in open(p)] if os.path.exists(p) else []
        A, B, C = (os.path.join(work, n) for n in "ABC")
        r = run([*base, "--run-dir", A, "--ckpt-every", "2"])
        ra = {x["step"]: x for x in rows_(A)}
        sa = json.load(open(os.path.join(A, "stop.json"))) if os.path.exists(os.path.join(A, "stop.json")) else {}
        check("toy: a full run ends done with final_hf", r.returncode == 0 and sa.get("kind") == "done" and
              os.path.exists(os.path.join(A, "final_hf", "config.json")), (r.stdout + r.stderr)[-1500:])
        check("toy: preflight and the generation padding probe pass",
              json.load(open(os.path.join(A, "preflight.json")))["pass"] and
              json.load(open(os.path.join(A, "pad_probe.json")))["pass"])
        check("toy: steps update (kept groups, finite loss)", all(math.isfinite(x["loss"]) for x in ra.values()) and
              any(x["groups_kept"] for x in ra.values()))
        r = run([*base, "--run-dir", B, "--ckpt-every", "2", "--max-steps", "2"])
        r = run([*base, "--run-dir", B, "--ckpt-every", "2"])
        rb = {x["step"]: x for x in rows_(B)}
        check("toy: a resume from step 2 reproduces steps 3 to 6 (rollouts and losses)",
              all(rb.get(s, {}).get("rollout_digest") == ra.get(s, {}).get("rollout_digest") and
                  rb.get(s, {}).get("loss") == ra.get(s, {}).get("loss") for s in range(3, 7)),
              json.dumps([(s, rb.get(s, {}).get("loss"), ra.get(s, {}).get("loss")) for s in range(3, 7)]))
        r = run([*base, "--run-dir", C, "--steps", "10", "--stop-frac", "0.3", "--stop-min-gain", "1000"])
        sc = json.load(open(os.path.join(C, "stop.json"))) if os.path.exists(os.path.join(C, "stop.json")) else {}
        check("toy: the stop rule fires at 30% (step 3) with a marker, a checkpoint and final_hf, exit 0",
              r.returncode == 0 and sc.get("kind") == "stop_rule" and sc.get("step") == 3 and
              os.path.exists(os.path.join(C, "STOP_RULE.json")) and
              os.path.exists(os.path.join(C, "ckpt", "step-000000003", "manifest.json")) and
              os.path.exists(os.path.join(C, "final_hf", "config.json")), json.dumps(sc)[:300])
        r = run([*base, "--run-dir", C, "--steps", "10", "--stop-frac", "0.3", "--stop-min-gain", "1000"])
        sc2 = json.load(open(os.path.join(C, "stop.json")))
        check("toy: a later start of a stopped run exits at once", r.returncode == 0 and sc2.get("kind") == "stop_rule"
              and len(rows_(C)) == 3)
    finally:
        if not os.environ.get("GRPO_SELFTEST_KEEP"):
            shutil.rmtree(work, ignore_errors=True)
    return summary()


def summary() -> int:
    bad = [r for r in RESULTS if not r[1]]
    print(f"SELFTEST {'PASS' if not bad else 'FAIL'}: {len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed")
    return 0 if not bad else 1


def main() -> int:
    work = tempfile.mkdtemp(prefix="grpo_selftest_")
    try:
        reward_tests()
        dpo_conversion_tests()
        maths_tests()
        pool_tests(work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return summary()


if __name__ == "__main__":
    sys.exit(toy_main() if "--toy" in sys.argv else main())
