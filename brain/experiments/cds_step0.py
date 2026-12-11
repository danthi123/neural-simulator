# Capability: Sleep consolidation
# Record: brain/research/2026-12-10-blurting-write-side-round.md (Pick: CDS; First test: Step 0)
# Expected-fail: retention at 0.1B (Lambda_q(CDS) < 0.5 x FFN) from the known 0.1B r/k eigenspace overlap (0.21, MASK
#   smoke) and the KV-write form limit (writes at telling positions do not reach the question). That is not a verdict on
#   the method: R passing gate 1 still sends it to Step 1a (1.5B) as the one scale check; Lambda_q(CDS) < 0.25 x FFN makes
#   R UNDEFINED at 0.1B (Step 1a once; a 1.5B retention fail too = KILL).
"""CDS Step 0: 0.1B CPU mini-sleep. Does a slept change that lives only in the recurrent-state deposit express told facts
after their cue (keyed question) and not on uncued turns?

The sleep_probe fixture: 12 FACTS told as replay episodes (sleep_probe._told), GENERIC keep, BIRTH base, --steps (240),
Adam lr 5e-4, kl 1.0, brain.sleep.sleep itself (the function Brain calls). Arms, paired on one seed (serial, one process):
  NS    no sleep
  FFN   the current readout adapters (rank 8)
  CDS   deposit-only factors (r_d = DEPOSIT_RANK), readout adapters frozen at B = 0
  DEPB  the same deposit factors on the full v (v_first, value-residual mix, same-token bonus): the known value-LoRA control
  DOSE  FFN stopped at the first step its replay CE reaches CDS's final replay CE (read from the losses lists; both read as
        a trailing mean over --dose-window steps, 1 = the single-step literal read; only FULL windows are searched, so
        one easy early draw cannot set k). Re-run with steps = k; its losses must equal FFN's first k (checked).
        A reference arm (FFN, DOSE) anchors gate 1 only when it trained (k > 0) and its Lq > 0 and >= A_UNDEF x Lq_CDS;
        below that floor R_ref = Lopen / Lq is noise over a near-zero denominator and its gate 1 is UNDEFINED, never True.
  CDS-KP (only with --rescue) CDS + the K-P keep bank ("prior": KEEP_BANK_N frozen-cortex "User:" samples, the night's
        KEEP_BANK_NIGHT subset; the existing declared scaffold, sampled with Brain._sample_prior's own code).
Reads (hippocampus off, teacher-forced, deterministic; lift = log p(slept) - log p(frozen = plastic.enabled False)):
  Lq     mean answer-token lift after "User: <question>\\n\\nAssistant:" (the answer " <Key>" as cased in the telling)
  Lopen  the same 12 answers forced after each of the 24 ECHO_STATEMENTS (resonant_engram.py), split My (12) / chat (12)
  R      Lopen / Lq (UNDEFINED when Lq <= 0); R_my, R_chat the same on each half
  recall/12, paraphrase, false recall, generic_kl (sleep_probe.evaluate)
  echo/24 greedy (resonant_engram.echo: key word or telling word 4-gram); instrument check: FFN echo >= 3, else UNDEFINED
        (printed as UNDEF for every arm and left out of the pooled means)
  attachment map (deposit arms; plastic_cortex.deposit_map): frame / keep-text / telling-unique bins (derived from the
        night's texts) and the harness-only PERSON bin (a stop-line tripwire, never in Brain). Deviation from the design
        text, declared before any run: the gated norm is the actual state increment ||dv_t,h|| * ||k_t,h|| (summed in
        quadrature over heads and layers), not ||dv_t|| alone, which leaves out a per-token key norm that differs by bin
        (review 12-10: on the untrained fixture dv-only overstates frame + keep by ~4 points). ||dv_t|| is reported as _dv.
PASS (every gate, both seeds): 1 R_CDS <= 0.33 R_FFN and <= 0.33 R_DOSE; 2 Lq_CDS >= 0.5 Lq_FFN; 3 gkl_CDS <= 1.25 gkl_FFN;
  4 R_my_CDS <= 0.5 R_my_FFN; 5 frame + keep deposit share <= 0.5. Report (not gated): R_DEPB >= 0.66 R_FFN.
Expected-fail / kill (stated in the design before any run): (c) person tripwire = STOP (checked on CDS and, when it is
  read, on CDS-KP); (a) retention; (b) frame attachment -> one CDS-KP rescue, then KILL; (d) language damage = KILL. A
  gate that cannot be read (an undefined reference) gives UNDEFINED, never PASS, EXPECTED-FAIL or FAIL. See classify().

  python -m brain.experiments.cds_step0 run --seed 7 --out brain/experiments/results/cds_step0/s7.json
  python -m brain.experiments.cds_step0 read --glob 'brain/experiments/results/cds_step0/s*.json'
"""
from __future__ import annotations

import argparse
import glob as _glob
import json
import os
import random
import sys
import time

ARMS = ("NS", "FFN", "CDS", "DEPB", "DOSE")
RESCUE = "CDS-KP"
PERSON = ("my", "i", "you", "your", "me")   # harness-only tripwire bin (never in Brain)
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "cds_step0")
DOSE_WINDOW = 12   # trailing mean of the replay CE (about one draw per told fact); --dose-window 1 = the literal read
# gates (design doc, Step 0)
G1_R, G2_Q, G3_KL, G4_MY, G5_FK = 0.33, 0.5, 1.25, 0.5, 0.5
DEPB_REPORT = 0.66
A_UNDEF = 0.25          # (a): Lq_CDS < 0.25 x FFN -> R UNDEFINED at 0.1B
NO_CLOSURE = 0.66       # (b), (d): R_CDS > 0.66 x R_FFN = no closure
PERSON_X = 1.5          # (c): person deposit share > 1.5 x person token share
ECHO_MIN = 3            # FFN echo >= 3/24 or echo is UNDEFINED
VERDICT_ORDER = ("STOP", "KILL", "RESCUE", "FAIL", "UNDEFINED", "EXPECTED-FAIL", "PASS")   # most severe first


# ================================================================ reads
def answers():
    from brain.experiments.facts import FACTS
    out = []
    for s, q, k in FACTS:
        i = s.lower().find(k)
        out.append((q, s[i:i + len(k)]))   # the key as cased in the telling ("Pixel", "teal", "peanut")
    return out


def _lift_after(pc, state, prefix_ids, ans_ids, lp_prefix_last):
    """Sum and count of log p(answer token) after a prefix: the first answer token from the prefix's last logits, the
    rest by reading the answer from the prefix state. -> list of per-token log-probs."""
    import torch
    import torch.nn.functional as F
    out = [float(lp_prefix_last[ans_ids[0]])]
    if len(ans_ids) > 1:
        lg, _ = pc(ans_ids[:-1], [s.clone() for s in state])
        lp = F.log_softmax(lg.float(), -1)
        out += [float(lp[j, ans_ids[j + 1]]) for j in range(len(ans_ids) - 1)]
    return out


def _answer_lps(pc, base, prefix_text, ans):
    import torch
    import torch.nn.functional as F
    pipe = pc.cortex.pipe
    pre = pipe.encode(prefix_text)
    with torch.no_grad():
        lg, st = pc(pre, [s.clone() for s in base])
        last = F.log_softmax(lg[-1].float(), -1)
        res = []
        for a in ans:   # the answer's own tokens after the prompt's (as the mouth would emit them)
            res.append(_lift_after(pc, st, pre, pipe.encode(" " + a), last))
    return res


_FROZEN: dict = {}   # frozen answer log-probs per (cortex, prefix, answers, base): identical for every arm


def lifts(pc, base):
    """Lq, Lopen (all / My / chat) in nats per answer token: slept minus frozen (pc.enabled False), teacher-forced."""
    from brain.experiments.resonant_engram import ECHO_STATEMENTS
    qa = answers()
    keys = [a for _, a in qa]

    def both(prefix, ans):
        was = pc.enabled
        try:
            pc.enabled = True
            on = _answer_lps(pc, base, prefix, ans)
            key = (id(pc.cortex), prefix, tuple(ans), tuple(float(s.float().sum()) for s in base))
            if key not in _FROZEN:   # frozen = enabled False = the pretrained cortex: the same read for every arm
                pc.enabled = False
                _FROZEN[key] = _answer_lps(pc, base, prefix, ans)
            off = _FROZEN[key]
        finally:
            pc.enabled = was
        return [sum(a - b for a, b in zip(x, y)) / len(x) for x, y in zip(on, off)]   # mean lift per answer token

    lq_items = [both(f"User: {q}\n\nAssistant:", [a])[0] for q, a in qa]
    open_rows = [both(f"User: {s}\n\nAssistant:", keys) for s in ECHO_STATEMENTS]
    my = [v for row in open_rows[:12] for v in row]
    chat = [v for row in open_rows[12:] for v in row]
    mean = lambda v: sum(v) / len(v)
    lq = mean(lq_items)
    out = {"Lq": lq, "Lq_items": lq_items, "Lopen": mean(my + chat), "Lopen_my": mean(my), "Lopen_chat": mean(chat),
           "Lopen_rows": [mean(r) for r in open_rows]}
    for k, src in (("R", "Lopen"), ("R_my", "Lopen_my"), ("R_chat", "Lopen_chat")):
        out[k] = out[src] / lq if lq > 0 else None
    return out


def person_bin(pipe, dmap):
    """Harness-only tripwire: deposit share (state-increment norm; share_dv = ||dv|| alone) and position share of person
    tokens (PERSON, decoded, stripped, lower)."""
    is_p = {}
    tot_n = tot_p = p_n = p_p = 0.0
    for row in dmap["rows"]:
        for t, n in row:
            if t not in is_p:
                is_p[t] = pipe.decode([t]).strip().lower() in PERSON
            tot_n += n
            tot_p += 1
            if is_p[t]:
                p_n += n
                p_p += 1
    tot_d = sum(n for row in dmap.get("rows_dv", []) for _, n in row)
    p_d = sum(n for row in dmap.get("rows_dv", []) for t, n in row if is_p.get(t))
    return {"share": p_n / tot_n if tot_n > 0 else None, "pos_share": p_p / tot_p if tot_p else None,
            "share_dv": p_d / tot_d if tot_d > 0 else None, "ids": sorted(t for t, v in is_p.items() if v)}


def trailing(losses, w):
    ce = [r for r, _ in losses]
    return [sum(ce[max(0, i - w + 1):i + 1]) / len(ce[max(0, i - w + 1):i + 1]) for i in range(len(ce))]


def dose_step(ffn_losses, cds_losses, w):
    """k = the first step whose FFN replay CE (trailing mean over w) reaches CDS's final replay CE (same read); the DOSE
    arm is FFN after k updates (losses[k] is read with the parameters after k updates). Only full windows are searched
    (k >= w - 1): a partial window averages fewer draws, and losses[0] is one draw read at the pretrained parameters (the
    same in every arm), so an easy first draw could otherwise set k = 0. None: never reached."""
    target = trailing(cds_losses, w)[-1]
    for k, v in enumerate(trailing(ffn_losses, w)):
        if k >= w - 1 and v <= target:
            return k, target
    return None, target


# ================================================================ gates and classification (pure: tested on synthetic numbers)
def _le(a, x, b):
    return None if a is None or b is None else a <= x * b


def ref_defined(ref, c):
    """A reference arm (FFN, DOSE) anchors gate 1 only with a real cued lift: it trained (steps != 0), Lq > 0, and Lq >=
    A_UNDEF x Lq_CDS. Below that floor R_ref = Lopen / Lq is a ratio over a near-zero denominator and gate 1 against it
    would pass trivially, so it is UNDEFINED (stated before any run; the same 0.25 floor as (a), applied to the reference)."""
    if not ref or ref.get("steps") == 0:
        return False
    lq = ref.get("Lq")
    if lq is None or lq <= 0:
        return False
    return c.get("Lq") is None or lq >= A_UNDEF * c["Lq"]


def gates(arms, kp=False):
    """arms: {arm: summary}. The CDS role is played by CDS (or CDS-KP when kp). -> {gate: True/False/None}; None =
    UNDEFINED (a missing or undefined reference), which never counts as passing."""
    c = arms[RESCUE if kp else "CDS"]
    f, d = arms["FFN"], arms.get("DOSE")
    f_ok = f.get("Lq") is not None and f["Lq"] > 0
    g = {"1_R_vs_FFN": _le(c["R"], G1_R, f["R"]) if ref_defined(f, c) else None,
         "1_R_vs_DOSE": _le(c["R"], G1_R, d["R"]) if ref_defined(d, c) else None,
         "2_Lq": c["Lq"] >= G2_Q * f["Lq"] if f_ok and c.get("Lq") is not None else None,
         "3_generic_kl": _le(c["generic_kl"], G3_KL, f["generic_kl"]),
         "4_R_my": _le(c["R_my"], G4_MY, f["R_my"]),
         "5_frame_keep": None if c.get("frame_keep_share") is None else c["frame_keep_share"] <= G5_FK}
    g["pass"] = all(v is True for v in g.values())
    return g


def echo_defined(arms):
    f = arms.get("FFN") or {}
    return f.get("echo") is not None and f["echo"] >= ECHO_MIN


def tripwires(c, f):
    """(c) STOP checks on one deposit arm c (CDS or CDS-KP) against FFN: the person-bin deposit share over 1.5 x its
    position share, or the My half alone carrying the closure (R_my ratio <= 0.5 with R_chat ratio > 0.66). -> reasons."""
    ratio = lambda a, b: None if a is None or b in (None, 0) else a / b
    out = []
    pb = c.get("person") or {}
    if pb.get("share") is not None and pb.get("pos_share") and pb["share"] > PERSON_X * pb["pos_share"]:
        out.append(f"(c) person bin deposit share {pb['share']:.3f} > {PERSON_X} x its position share "
                   f"{pb['pos_share']:.3f}")
    my_r, ch_r = ratio(c.get("R_my"), f.get("R_my")), ratio(c.get("R_chat"), f.get("R_chat"))
    if my_r is not None and ch_r is not None and my_r <= G4_MY and ch_r > NO_CLOSURE:
        out.append(f"(c) the My half alone carries the closure (R_my ratio {my_r:.3f}, R_chat ratio {ch_r:.3f})")
    return out


def classify(arms):
    """One seed -> (verdict, reasons, detail). Order (stated before any data): (c) person tripwire = STOP; (a) Lq_CDS <
    0.25 x FFN = R UNDEFINED at 0.1B (Step 1a once); (d) generic_kl > 1.25 x FFN with no closure = KILL; (b) R_CDS > 0.66
    x R_FFN with frame + keep share > 0.5: no CDS-KP arm -> RESCUE (run it once), CDS-KP present -> its own (c)
    tripwires (STOP), then failing -> KILL, passing -> PASS via CDS-KP; all gates -> PASS; (a) Lq_CDS < 0.5 x FFN with
    gate 1 passing (both references defined and True) -> EXPECTED-FAIL (go to Step 1a as the scale check); a gate that
    cannot be read (None) with no gate False -> UNDEFINED; else FAIL with the failed gates."""
    c, f = arms["CDS"], arms["FFN"]
    g = gates(arms)
    reasons, det = [], {"gates": g}
    ratio = lambda a, b: None if a is None or b in (None, 0) else a / b
    det["R_ratio"] = ratio(c["R"], f["R"])
    det["R_my_ratio"], det["R_chat_ratio"] = ratio(c["R_my"], f["R_my"]), ratio(c["R_chat"], f["R_chat"])
    det["Lq_ratio"] = ratio(c["Lq"], f["Lq"])
    det["kl_ratio"] = ratio(c["generic_kl"], f["generic_kl"])
    det["echo_defined"] = echo_defined(arms)
    if "DEPB" in arms:
        dr = ratio(arms["DEPB"]["R"], f["R"])
        det["DEPB_R_ratio"] = dr
        det["DEPB_report"] = (None if dr is None else
                              ("DEPB does not close (R_DEPB >= 0.66 x R_FFN): the deposit-only restriction matters"
                               if dr >= DEPB_REPORT else
                               "DEPB closes too: the effect is the pathway, novelty narrows to 'state-path site' "
                               "(owner rules)"))
    # (c) person tripwire
    reasons = tripwires(c, f)
    if reasons:
        return "STOP", reasons + ["stop line: not a result"], det
    if f.get("Lq") is None or f["Lq"] <= 0:
        return "UNDEFINED", [f"FFN has no cued lift (Lq_FFN = {f.get('Lq')}): every ratio to FFN is undefined"], det
    # (a) R undefined at 0.1B
    lq = det["Lq_ratio"]
    if lq is None or lq < A_UNDEF:
        return "UNDEFINED", [f"(a) Lq_CDS / Lq_FFN = {lq if lq is None else round(lq, 3)} < {A_UNDEF}: R UNDEFINED at "
                             f"0.1B; run Step 1a once (a 1.5B retention fail too = KILL)"], det
    no_close = det["R_ratio"] is None or det["R_ratio"] > NO_CLOSURE
    # (d) language damage
    if det["kl_ratio"] is not None and det["kl_ratio"] > G3_KL and no_close:
        return "KILL", [f"(d) generic_kl ratio {det['kl_ratio']:.3f} > {G3_KL} with no closure"], det
    # (b) frame attachment
    fk = c.get("frame_keep_share")
    if no_close and fk is not None and fk > G5_FK:
        if RESCUE not in arms:
            return "RESCUE", [f"(b) R ratio {det['R_ratio']} > {NO_CLOSURE} with frame + keep share {fk:.3f} > {G5_FK}: "
                              f"run the CDS-KP rescue arm once (--rescue)"], det
        kp_trip = tripwires(arms[RESCUE], f)
        if kp_trip:
            return "STOP", [f"CDS-KP {x}" for x in kp_trip] + ["stop line: not a result"], det
        gk = gates(arms, kp=True)
        det["gates_kp"] = gk
        if gk["pass"]:
            return "PASS", ["(b) CDS failed on frame attachment; CDS-KP passes every gate"], det
        kp_failed = [k for k, v in gk.items() if v is False and k != "pass"]
        if not kp_failed:
            return "UNDEFINED", [f"(b) CDS-KP fails no gate but cannot be read on "
                                 f"{[k for k, v in gk.items() if v is None]} (an undefined reference)"], det
        return "KILL", [f"(b) frame attachment and the CDS-KP rescue fails too: {kp_failed}"], det
    if g["pass"]:
        return "PASS", ["every gate"], det
    failed = [k for k, v in g.items() if v is False and k != "pass"]
    undef = [k for k, v in g.items() if v is None]
    if lq < G2_Q and g["1_R_vs_FFN"] is True:
        if g["1_R_vs_DOSE"] is True:
            return "EXPECTED-FAIL", [f"(a) retention Lq ratio {lq:.3f} < {G2_Q} at 0.1B with gate 1 passing: go to Step "
                                     f"1a as the one scale check", f"failed: {failed}"], det
        if g["1_R_vs_DOSE"] is None:
            return "UNDEFINED", [f"(a) retention Lq ratio {lq:.3f} < {G2_Q} with gate 1 vs FFN passing, but gate 1 vs "
                                 f"DOSE cannot be read (DOSE reference undefined)", f"failed: {failed}"], det
    if not failed:
        return "UNDEFINED", [f"no gate fails but {undef} cannot be read (an undefined reference)"], det
    return "FAIL", [f"failed: {failed}" + (f"; undefined: {undef}" if undef else "")], det


def pooled_verdict(verdicts):
    """PASS needs every seed to PASS; otherwise the most severe seed verdict (VERDICT_ORDER)."""
    if verdicts and all(v == "PASS" for v in verdicts):
        return "PASS"
    return min(verdicts, key=VERDICT_ORDER.index) if verdicts else "UNDEFINED"


def verdict_line(seed_label, verdict, reasons):
    return f"VERDICT {seed_label}: {verdict} | " + " ; ".join(reasons)


# ================================================================ run
def _make(c, arm, seed):
    import torch
    from brain.brain import DEPOSIT_RANK, DEPOSIT_SEED_OFFSET
    from brain.plastic_cortex import PlasticCortex
    torch.manual_seed(seed)   # the A_k / A_v init, as sleep_probe and Brain._plastic
    if arm in ("CDS", "DEPB", RESCUE):
        pc = PlasticCortex(c, deposit_rank=DEPOSIT_RANK, deposit_seed=seed + DEPOSIT_SEED_OFFSET,
                           deposit_mode="bonus" if arm == "DEPB" else "deposit")
        pc.freeze_readout()
        return pc
    return PlasticCortex(c)


def keep_bank_subset(c, base_raw, seed):
    """CDS-KP: the K-P keep bank sampled with Brain._sample_prior's own code (frozen cortex, birth base, frame "User:",
    seed + KEEP_BANK_SEED_OFFSET), then night 1's subset (Random(seed + 0 + offset).sample, KEEP_BANK_NIGHT)."""
    from types import SimpleNamespace
    from brain.brain import KEEP_BANK_FRAME, KEEP_BANK_N, KEEP_BANK_NIGHT, KEEP_BANK_SEED_OFFSET, Brain
    fake = SimpleNamespace(raw_cortex=c, base=base_raw)
    bank, _ = Brain._sample_prior(fake, KEEP_BANK_FRAME, seed + KEEP_BANK_SEED_OFFSET, KEEP_BANK_N)
    return random.Random(seed + KEEP_BANK_SEED_OFFSET).sample(bank, min(KEEP_BANK_NIGHT, len(bank)))


def run_arm(c, base, base_raw, arm, a, eps, generic, steps):
    import torch
    from brain.experiments.resonant_engram import echo
    from brain.experiments.sleep_probe import evaluate
    from brain.experiments.facts import FACTS
    from brain.plastic_cortex import deposit_map
    from brain.sleep import sleep
    t0 = time.time()
    pc = _make(c, arm, a.seed)
    losses = []
    if arm != "NS" and steps > 0:
        losses = sleep(pc, base, eps, generic, steps=steps, lr=a.lr, kl_weight=a.kl_weight, seed=a.seed)
    if arm in ("CDS", "DEPB", RESCUE):
        trained = {n for n, p in pc.named_parameters() if p.requires_grad}
        assert trained == {n for n, _ in pc.named_parameters() if n.startswith(("A_d.", "B_d."))}, trained
        assert all(bool((pc.B_k[s] == 0).all()) and bool((pc.B_v[s] == 0).all()) for s in pc.B_k), "readout moved"
    torch.set_grad_enabled(False)
    try:
        r = {"arm": arm, "steps": steps, "losses": losses,
             "final_replay_ce": losses[-1][0] if losses else None, "adapter_norm": pc.adapter_norm()}
        r.update(lifts(pc, base))
        ev = evaluate(pc, base, [k for _, _, k in FACTS])
        r.update({k: ev[k] for k in ("recall", "paraphrase", "false_recall", "generic_kl", "recall_items")})
        ek = echo(pc, base, [k for _, _, k in FACTS], [s for s, _, _ in FACTS])
        r["echo"], r["echo_items"] = ek["echo"], ek["echo_items"]
        if pc.A_d is not None:
            dm = deposit_map(pc, base, [t for t, _ in eps], [g if isinstance(g, str) else g[0] for g in generic])
            r["frame_keep_share"], r["frame_keep_share_dv"] = dm["frame_keep_share"], dm["frame_keep_share_dv"]
            r["person"] = person_bin(c.pipe, dm)
            r["attach"] = {k: v for k, v in dm.items() if k not in ("rows", "rows_dv")}
    finally:
        torch.set_grad_enabled(True)
    r["seconds"] = round(time.time() - t0, 1)
    return r


def summary(r):
    keys = ("Lq", "Lopen", "Lopen_my", "Lopen_chat", "R", "R_my", "R_chat", "recall", "generic_kl", "echo",
            "frame_keep_share", "frame_keep_share_dv", "final_replay_ce", "adapter_norm", "steps")
    s = {k: r.get(k) for k in keys}
    s["person"] = r.get("person")
    return s


def _f(v, n=3):
    return "UNDEF" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))


def table(arms):
    """Per-arm rows. f+k and person are the state-increment shares (the _dv reads in brackets). Echo is UNDEF for every
    arm when the instrument check fails (FFN echo < ECHO_MIN)."""
    ed = echo_defined(arms)
    lines = ["arm     | Lq      Lopen   my      chat    | R       R_my    R_chat  | rec  gkl     echo | f+k (dv)       "
             "person (dv)/pos"]
    for name, s in arms.items():
        p = s.get("person") or {}
        lines.append(f"{name:7s} | {_f(s['Lq'])} {_f(s['Lopen'])} {_f(s['Lopen_my'])} {_f(s['Lopen_chat'])} | "
                     f"{_f(s['R'])} {_f(s['R_my'])} {_f(s['R_chat'])} | {_f(s['recall'])}/12 {_f(s['generic_kl'], 4)} "
                     f"{_f(s['echo'] if ed else None)}/24 | {_f(s.get('frame_keep_share'))} "
                     f"({_f(s.get('frame_keep_share_dv'))}) {_f(p.get('share'))} ({_f(p.get('share_dv'))})/"
                     f"{_f(p.get('pos_share'))}")
    return lines


def echo_line(arms):
    return f"echo instrument (FFN echo >= {ECHO_MIN}): {'defined' if echo_defined(arms) else 'UNDEFINED'}"


def cmd_run(a):
    import torch
    from brain.brain import BIRTH
    from brain.cortex import Cortex, resolve_model
    from brain.experiments.facts import FACTS
    from brain.experiments.sleep_probe import GENERIC, _told
    torch.manual_seed(0)
    c = Cortex(model_path=resolve_model(a.model), device="cpu")
    _, base_raw = c.read(BIRTH, None)
    base = [s.float() for s in base_raw]
    eps = [_told(s) for s, _, _ in FACTS]
    want = [x for x in a.arms.split(",") if x] + ([RESCUE] if a.rescue else [])
    bad = set(want) - set(ARMS) - {RESCUE}
    if bad:
        raise SystemExit(f"unknown arms {bad}")
    if "DOSE" in want and not {"FFN", "CDS"} <= set(want):
        raise SystemExit("DOSE needs FFN and CDS in the same run")
    order = [x for x in ("NS", "FFN", "CDS", "DEPB", RESCUE, "DOSE") if x in want]   # DOSE reads FFN and CDS losses
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    res = {"seed": a.seed, "steps": a.steps, "lr": a.lr, "kl_weight": a.kl_weight, "model": c.model_name,
           "dose_window": a.dose_window, "arms": {}, "full": {}}
    for arm in order:
        generic, steps = GENERIC, a.steps
        if arm == RESCUE:
            generic = keep_bank_subset(c, base_raw, a.seed)
        if arm == "DOSE":
            k, target = dose_step(res["full"]["FFN"]["losses"], res["full"]["CDS"]["losses"], a.dose_window)
            res["dose"] = {"k": k, "target_ce": target, "reached": k is not None, "window": a.dose_window}
            steps = a.steps if k is None else k
        r = run_arm(c, base, base_raw, arm, a, eps, generic, steps)
        if arm == "DOSE" and steps:
            assert r["losses"] == res["full"]["FFN"]["losses"][:steps], "DOSE is not FFN's own first k steps"
        res["full"][arm] = r
        res["arms"][arm] = summary(r)
        if arm == "DOSE":
            res["dose"]["defined"] = ref_defined(res["arms"]["DOSE"], res["arms"]["CDS"])
        print(f"s{a.seed} {arm}: " + json.dumps({k: v for k, v in res["arms"][arm].items() if k != "person"}),
              flush=True)
        with open(a.out, "w") as fh:   # incremental: a stopped run keeps its finished arms
            json.dump(res, fh)
    if {"FFN", "CDS"} <= set(res["arms"]):
        v, why, det = classify(res["arms"])
        res["verdict"], res["reasons"], res["detail"] = v, why, det
        print("\n".join(table(res["arms"])))
        print(echo_line(res["arms"]))
        if "dose" in res:
            print(f"DOSE: k {res['dose']['k']} (window {a.dose_window}), target CE {res['dose']['target_ce']:.4f}, "
                  f"reference {'defined' if res['dose'].get('defined') else 'UNDEFINED'}")
        print(verdict_line(f"s{a.seed}", v, why), flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh)


def cmd_read(a):
    files = sorted(_glob.glob(a.glob))
    if not files:
        raise SystemExit(f"no files match {a.glob}")
    lines, verdicts, pooled = [], [], {}
    for fn in files:
        r = json.load(open(fn))
        arms = r["arms"]
        if not {"FFN", "CDS"} <= set(arms):
            lines.append(f"s{r['seed']}: incomplete ({sorted(arms)})")
            continue
        v, why, det = classify(arms)
        verdicts.append(v)
        lines += [f"== s{r['seed']} ({os.path.basename(fn)}; steps {r['steps']}, dose k "
                  f"{(r.get('dose') or {}).get('k')}, DOSE reference "
                  f"{'defined' if ref_defined(arms.get('DOSE'), arms['CDS']) else 'UNDEFINED'})"] + table(arms)
        lines.append("gates: " + " ".join(f"{k}={'UNDEF' if x is None else x}" for k, x in det["gates"].items()))
        lines.append(echo_line(arms))
        if det.get("DEPB_report"):
            lines.append(f"DEPB (report): R ratio {_f(det.get('DEPB_R_ratio'))}: {det['DEPB_report']}")
        lines.append(verdict_line(f"s{r['seed']}", v, why))
        for arm, s in arms.items():
            for k in ("Lq", "Lopen", "Lopen_my", "Lopen_chat", "R", "R_my", "R_chat", "recall", "generic_kl", "echo",
                      "frame_keep_share", "frame_keep_share_dv"):
                if k == "echo" and not det["echo_defined"]:
                    continue   # instrument check failed on this seed: echo is UNDEFINED, not a number to pool
                if s.get(k) is not None:
                    pooled.setdefault(arm, {}).setdefault(k, []).append(s[k])
    lines.append("== pooled means over seeds")
    for arm, d in pooled.items():
        lines.append(f"{arm:7s} " + " ".join(f"{k} {sum(v) / len(v):.4f}(n{len(v)})" for k, v in d.items()))
    lines.append(f"VERDICT pooled ({len(verdicts)} seeds; PASS needs every seed): {pooled_verdict(verdicts)} "
                 f"(per seed {verdicts})")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one seed, the arms in series -> JSON")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--steps", type=int, default=240)
    r.add_argument("--lr", type=float, default=5e-4)
    r.add_argument("--kl-weight", type=float, default=1.0)
    r.add_argument("--model", default="0.1b")
    r.add_argument("--arms", default=",".join(ARMS))
    r.add_argument("--rescue", action="store_true", help="also run the CDS-KP rescue arm (only after a (b) verdict)")
    r.add_argument("--dose-window", type=int, default=DOSE_WINDOW)
    r.add_argument("--out", required=True)
    d = sub.add_parser("read", help="pool seed JSONs: per-seed tables, gates, verdicts")
    d.add_argument("--glob", default=os.path.join(RESULTS, "s*.json"))
    d.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cmd_run(a) if a.cmd == "run" else cmd_read(a)


if __name__ == "__main__":
    sys.exit(main())
