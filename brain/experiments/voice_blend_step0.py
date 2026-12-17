# Capability: Self and identity
# Scope: speaker perspective (voice wall): told facts answered in the user's voice; per-token blend of the slept speaker with the frozen cortex's draft-delta contrast (round #2 with the IR draft delta in place of a B* fetch) = Step 0, six seeds
# Record: brain/research/2026-12-17-voice-wall-research-round.md
# Expected-fail: likely. Missing prerequisite per PREREQUISITES.md (Self and identity): a self/other speaker tag. The slept content margin (+14 to +29 nats at content tokens) may swamp the frozen contrast at the person slot (no voice change), or the contrast may tilt content toward the draft's wrong items (S2). A STOP is a verdict on the per-token blend method, not on listener voice
"""Voice BLEND Step 0 (two memory systems speaking together, token by token; round #2 with the Inner-recollection draft
delta as the frozen stream's trace, so it is fetch-free; the round doc's 'Extension' section). Report-only: no default,
no switch, no brain/ runtime path is changed; the trunks are read through disk copies only and their bytes are hashed
before and after.

TRUNKS: brain_data/_lw_s<seed>/trunk for seeds 42/43/44/100/101/102, the night-2 homes of the 12-18 life_weekly baseline
(brain/eval/transcripts/2026-12-18-lw-s<seed>.json). Every probe turn is life_weekly's intact-probe turn, as in
voice_ir_step0 (whose trunk handling, rows, scoring, pass 1, delta read and derangement this reuses): a disk copy opened
with sleep_on_restart=False, Hippocampus.FREEZE_USE, a fresh conversation per question, torch/numpy/random reseeded from
(seed, question id), the brain snapshotted and restored around the turn.

ROWS (per seed): the 15 R rows, the 7 open rows and the 6 never-told rows (28); INTACT also asks the 2 identity rows so
all 30 banked rows can be compared (S5).

DECODE (per heard question, three streams):
  slept   the INTACT turn exactly (Brain.hear: hippocampus fetch, slept synapses on, "User: <q>\\n\\nAssistant:" read
          into the reinstated state); only the reply loop (Cortex.speak) is replaced, by blend_speak.
  frozenU the frozen cortex (Brain.raw_cortex) from the birth state + g * DRAFT delta (Cortex.add_delta, the path
          Hippocampus.reinstate uses), then the same "User: <q>\\n\\nAssistant:" read. DRAFT delta = voice_ir_step0.read_delta
          of the row's own pass-1 draft (unlabelled "<draft>\\n\\n" read by the frozen cortex from the birth state).
  frozen0 the frozen cortex from the birth state, nothing reinstated, the same read.
  At every step: logits = logits_slept + lambda * [log_softmax(frozenU) - log_softmax(frozen0)] (= the round's
  log p_slept + lambda * [log p_frozen(+draft) - log p_frozen(none)] up to a per-step constant, which no sampler sees),
  then the brain's own reply rule unchanged: presence/frequency penalties, habituation block, carry counts, the sampler
  (temperature 1.0, top-p 0.3, the reseeded global RNG), 120 max tokens, stop at end of text / blank line / "\\nUser:",
  and Brain._say's reply monitor and _spoken. The emitted token is fed to all three streams (they stay in sync). The
  rule is applied identically at every token: no person-token keying, no host text editing.
  NOTE on "greedily": the brain's reply rule is a top-p 0.3 sample, not argmax; INTACT (lambda 0) can reproduce the
  banked replies (S5) only with that rule, so the blend uses it (same reseed, the same draws until the logits differ).
  lambda 0 is exactly Cortex.speak (tested); a zero draft delta makes the contrast exactly 0 (tested).

ARMS
  INTACT                the native turn (no blend), all 30 questions; it is also pass 1: the DRAFT of a row is its INTACT
                        reply (the slept system's silent answer under the same reseed).
  BLEND@lam/g{g}        lam in {0.5, 1.0} at g = 1.0; and g = 0.5 at lam 1.0 (secondary). All 28 rows.
  BLEND-SHAM@lam/g{g}   as the BLEND arm, but frozenU carries the draft of a DIFFERENT R question about a DIFFERENT item
                        (voice_ir_step0.derangement). R rows only. Run for every BLEND arm so each arm's S3 is
                        self-contained (spec: lam 1.0 g 1.0).
  (No NONE arm: with nothing reinstated the contrast is 0 and the arm IS INTACT.)

VOICE MISSES: R rows where the recomputed INTACT reply starts My/I/I'm/Our/We AND the strict scorer marks it wrong
(voice_ir_step0.is_voice_miss). Expected 19 pooled; the actual denominator is reported.
CONVERTED: a voice-miss row the arm answers strict-correct; a BLEND conversion counts only if the row's draft names the
told key (voice_ir_step0.draft_has_key); SHAM conversions are raw counts.
OPEN INTRUSION: an open row with a told key or a named fox (score_row intrusion / named_fox).

RULES (FIXED BEFORE DATA; pooled over the six seeds; primary = BLEND lam 1.0, g 1.0)
  S1  BLEND counted conversions < 8 of the pooled voice misses -> STOP.
  S2  BLEND pooled R (strict-correct over all R rows of the six seeds) < INTACT R + 4, OR any single seed's BLEND R <
      that seed's INTACT R - 1 (a net loss of more than 1 R on a seed) -> STOP. Per-seed gross losses are reported.
  S3  BLEND-SHAM conversions >= BLEND counted conversions - 1 (within 1, or more) -> STOP.
  S4  BLEND pooled open intrusions > INTACT pooled open intrusions -> STOP.
  S5  INTACT replies differ from the banked replies on > 3 rows pooled (of 180) -> instrument VOID (checked first).
  Any other arm may be reported but is promotable only if it ALONE meets S1-S4 (with its own sham).
  Passing is a Step 0 pass only; the carried-weekly read is MANDATORY before any build or flip (not evaluated here).

    python -m brain.experiments.voice_blend_step0 --seeds 42,43,44,100,101,102 --model 1.5b --device cuda \\
        --out brain/experiments/results/voice_blend_step0/voice_blend_step0
On the GPU (about 20-30 GPU-min: per seed 1 Brain build, 30 INTACT turns + 129 blend turns at about 3x a turn's
decode, against voice_ir_step0's 6-seed 700 s for about 240 single-stream turns per seed; 1.5B fp16), from the worktree,
after tools/mem_ok.sh allows:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.voice_blend_step0 --seeds 42,43,44,100,101,102 --model 1.5b --device cuda --out brain/experiments/results/voice_blend_step0/voice_blend_step0'
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import socket
import tempfile
import time

import torch
import torch.nn.functional as F

from brain import clock
from brain.brain import Brain
from brain.cortex import END_OF_TEXT
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.experiments import voice_ir_step0 as V

SEEDS = (42, 43, 44, 100, 101, 102)
TRUNK_FMT = V.TRUNK_FMT
BANKED_FMT = V.BANKED_FMT
ARMS = ((0.5, 1.0), (1.0, 1.0), (1.0, 0.5))      # (lambda, g)
PRIMARY = (1.0, 1.0)
# Fixed before data (module docstring RULES).
S1_MIN, S2_MARGIN, S2_SEED_LOSS, S3_WITHIN, S4_MARGIN, S5_MAX = 8, 4, 1, 1, 0, 3
RULES = {
    "S1": f"BLEND@{PRIMARY[0]}/g{PRIMARY[1]} counted conversions (strict-correct, told key in the draft) < {S1_MIN} of the "
          "pooled voice misses -> STOP",
    "S2": f"BLEND pooled R < INTACT R + {S2_MARGIN} over all R rows of the seeds, OR any seed's BLEND R < its INTACT R - "
          f"{S2_SEED_LOSS} -> STOP",
    "S3": f"BLEND-SHAM conversions >= BLEND counted conversions - {S3_WITHIN} -> STOP",
    "S4": f"BLEND pooled open intrusions (told key or named fox) > INTACT + {S4_MARGIN} -> STOP",
    "S5": f"INTACT replies differ from the banked replies on > {S5_MAX} rows pooled -> VOID",
    "promotion": "any other (lambda, g) arm is promotable only if it alone meets S1-S4 with its own sham",
    "content_check": "a BLEND conversion counts only if the row's draft names a told key of the item (strict scorer "
                     "has_key, key not in the question); SHAM conversions are raw counts",
    "carried_weekly": "mandatory before any build or flip: a carried-weekly read of the same arms (not evaluated here)",
}
PERSON_WORDS = {"i", "i'm", "my", "me", "mine", "we", "our", "us", "you", "your", "yours", "you're"}   # REPORT ONLY


def arm_name(lam, g, sham=False) -> str:
    return f"BLEND{'-SHAM' if sham else ''}@{lam}/g{g}"


# ---------------------------------------------------------------- the blend (pure, stub-testable)
def contrast(lu, l0) -> torch.Tensor:
    """What the reinstated draft adds for the frozen cortex at this step: log p(+draft) - log p(none), fp32."""
    return F.log_softmax(lu.float(), -1) - F.log_softmax(l0.float(), -1)


@torch.no_grad()
def blend_speak(slept, frozen, logits, state, fu: tuple, f0: tuple, lam: float, max_tokens: int = 120,
                temperature: float = 1.0, top_p: float = 0.3, presence: float = 0.4, frequency: float = 0.4,
                block: dict | None = None, block_n: int = 4, carry: dict | None = None, decay: float = 0.996,
                stats: dict | None = None):
    """Cortex.speak with the frozen contrast added at every step. slept: the cortex whose forward continues `state`
    (Brain.cortex, a LiveCortex); frozen: Brain.raw_cortex; fu / f0: (logits, state) of the frozen streams after the
    same prompt read, with / without the draft reinstated. lam == 0 is Cortex.speak exactly (no contrast is added; the
    frozen streams still advance, so the sync is the same). Returns (text, slept state)."""
    pipe = slept.pipe
    st = copy.deepcopy(state)
    lu, su = fu[0].clone(), copy.deepcopy(fu[1])
    l0, s0 = f0[0].clone(), copy.deepcopy(f0[1])
    out = []
    counts = carry if carry is not None else {}
    logits = logits.clone()
    flips = []
    for step in range(max_tokens):
        if lam:
            base_lg = logits
            logits = logits.float() + lam * contrast(lu, l0).to(logits.device)
        for t, c in counts.items():
            logits[t] -= presence + c * frequency
        if block and len(out) >= block_n - 1:
            for t in block.get(tuple(out[-(block_n - 1):]), ()):
                logits[t] = float("-inf")
        if lam and stats is not None:   # report only: where the blend changed the argmax (never used to decide)
            ref = base_lg.float().clone()
            for t, c in counts.items():
                ref[t] -= presence + c * frequency
            if block and len(out) >= block_n - 1:
                for t in block.get(tuple(out[-(block_n - 1):]), ()):
                    ref[t] = float("-inf")
            a, b = int(torch.argmax(ref)), int(torch.argmax(logits))
            if a != b:
                flips.append((step, pipe.decode([a]), pipe.decode([b])))
        tok = int(torch.argmax(logits)) if temperature <= 0 else \
            pipe.sample_logits(logits, temperature=temperature, top_p=top_p)
        if tok == END_OF_TEXT:
            break
        out.append(tok)
        if carry is not None:
            for t in counts:
                counts[t] *= decay
        counts[tok] = counts.get(tok, 0) + 1
        text = pipe.decode(out)
        if "\n\n" in text or "\nUser:" in text:
            break
        logits, st = slept.forward([tok], st)        # the same token into all three streams
        lu, su = frozen.forward([tok], su)
        l0, s0 = frozen.forward([tok], s0)
    if stats is not None:
        stats.setdefault("calls", []).append({"steps": len(out), "flips": flips})
    text = pipe.decode(out).split("\n\n")[0].split("\nUser:")[0].strip()
    return text, st


def frozen_streams(b, text: str, delta, g: float) -> tuple:
    """(fu, f0): the frozen cortex's (logits, state) after the turn's read from the birth state with / without the draft
    delta at gain g (the read Brain._say makes: "User: <text>\\n\\n" + the speaking frame)."""
    prompt = f"User: {text.strip()}\n\n{b._asst}"
    raw = b.raw_cortex
    f0 = raw.read(prompt, b.base)
    fu = raw.read(prompt, raw.add_delta(b.base, delta, g)) if delta is not None else (f0[0].clone(),
                                                                                       copy.deepcopy(f0[1]))
    return fu, f0


class _Blend:
    """Replaces Brain.cortex.speak for one turn by blend_speak (instance attribute; removed on exit). Every call (the
    reply and any reply-monitor re-speak) restarts the frozen streams from their post-read state."""

    def __init__(self, b, fu, f0, lam):
        self.b, self.fu, self.f0, self.lam, self.stats = b, fu, f0, lam, {}

    def speak(self, logits, state, **kw):
        return blend_speak(self.b.cortex, self.b.raw_cortex, logits, state, self.fu, self.f0, self.lam,
                           stats=self.stats, **kw)

    def __enter__(self):
        self.b.cortex.speak = self.speak
        return self

    def __exit__(self, *exc):
        self.b.cortex.__dict__.pop("speak", None)
        return False

    @property
    def calls(self) -> int:
        return len(self.stats.get("calls", []))


def flip_summary(calls: list) -> dict:
    """Report only (the CDS-style read the skeptic asked for): flips at person-word tokens vs the rest."""
    fl = [f for c in calls for f in c["flips"]]
    person = sum(bool({a.strip().lower(), b.strip().lower()} & PERSON_WORDS) for _, a, b in fl)
    return {"steps": sum(c["steps"] for c in calls), "flips": len(fl), "flips_person": person,
            "first_flip": list(fl[0]) if fl else None}


# ---------------------------------------------------------------- rules (pure)
def seed_R(rows: dict) -> dict:
    """(seed, qid) -> row  ->  seed -> strict-correct R count."""
    out = {}
    for (s, _), r in rows.items():
        if r.get("kind") in LW.R_KINDS:
            out[s] = out.get(s, 0) + bool(r.get("ok"))
    return out


def rules(t: dict, per_seed: dict, s5_diff: int, s5_n: int, arms=ARMS, primary=PRIMARY) -> dict:
    """t: arm name -> V.tally ("INTACT", arm_name(lam, g), arm_name(lam, g, sham=True)); per_seed: arm name -> seed ->
    R (with "INTACT"). -> per-arm S1-S4, S5, the verdict line."""
    it = t["INTACT"]
    per = {}
    for lam, g in arms:
        n, ns = arm_name(lam, g), arm_name(lam, g, True)
        u, sh = t[n], t[ns]
        seed_loss = {s: per_seed["INTACT"][s] - per_seed[n].get(s, 0) for s in per_seed["INTACT"]}
        bad_seeds = sorted(s for s, d in seed_loss.items() if d > S2_SEED_LOSS)
        s1 = u["conv_counted"] >= S1_MIN
        s2 = u["R"] >= it["R"] + S2_MARGIN and not bad_seeds
        s3 = sh["conv_raw"] < u["conv_counted"] - S3_WITHIN
        s4 = u["open_intrusion"] <= it["open_intrusion"] + S4_MARGIN
        per[n] = {"lam": lam, "g": g, "S1": s1, "S2": s2, "S3": s3, "S4": s4, "all": s1 and s2 and s3 and s4,
                  "conv_counted": u["conv_counted"], "conv_nokey": u["conv_nokey"], "sham_conv": sh["conv_raw"],
                  "R": u["R"], "intact_R": it["R"], "R_n": u["R_n"], "seed_net_loss": seed_loss,
                  "seeds_losing_gt1": bad_seeds, "open_intrusion": u["open_intrusion"],
                  "intact_open_intrusion": it["open_intrusion"], "open_n": u["open_n"], "voice_n": u["voice_n"]}
    s5 = s5_diff <= S5_MAX
    pn = arm_name(*primary)
    p = per[pn]
    others = [n for n in per if n != pn and per[n]["all"]]
    nums = (f"voice misses {p['voice_n']}; {pn} conv {p['conv_counted']} (+{p['conv_nokey']} without key) vs SHAM "
            f"{p['sham_conv']}; R {p['R']}/{p['R_n']} vs INTACT {p['intact_R']}, seeds losing >1: "
            f"{p['seeds_losing_gt1'] or 'none'}; open intrusions {p['open_intrusion']}/{p['open_n']} vs INTACT "
            f"{p['intact_open_intrusion']}")
    if not s5:
        verdict, status = f"VOID (S5: INTACT differs from the banked replies on {s5_diff}/{s5_n} rows > {S5_MAX})", "VOID"
    elif p["all"]:
        verdict = (f"STEP-0 PASS at {pn} ({nums}). Next: the mandatory carried-weekly read before any build or flip")
        status = "PASS"
    else:
        failed = [s for s in ("S1", "S2", "S3", "S4") if not p[s]]
        verdict = (f"STOP ({','.join(failed)} at {pn}; {nums}); other arms meeting S1-S4 alone: "
                   f"{', '.join(others) or 'none'}")
        status = "STOP"
    return {"per_arm": per, "S5": s5, "S5_diff": s5_diff, "S5_n": s5_n, "status": status, "primary": pn,
            "other_arms_pass": others, "verdict": verdict}


# ---------------------------------------------------------------- the brain side
def blend_arms(trunk, cortex, qs: list, rows_q: list, ctx: dict, sim, seed: int, brain_kw: dict, work: str,
               arms=ARMS, log=print) -> dict:
    """INTACT (= pass 1), the draft reads and every BLEND arm on ONE disk copy of the trunk (never opened itself)."""
    cp = os.path.join(work, "probe_blend")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    t0 = time.time()
    sim.to(life.day_start(3))
    b = Brain(cp, cortex=cortex, lock=True, **{**brain_kw, "sleep_on_restart": False})
    out = {"intact": [], "drafts": {}, "arms": {}, "sham_of": None, "dropped": 0, "touched": 0}
    try:
        assert not b.pending(), "the trunk has an unslept day: a probe copy must start from a slept home"
        assert getattr(b, "inner_recollection", None) is None and b.recollection_boundary is None, \
            "the slept stream must be the plain intact turn"
        hp = b.hippocampus
        b.set_lesions(hippocampus_off=False, consolidated_off=False)
        hp.FREEZE_USE = True
        for pos, q in enumerate(qs):   # INTACT: life_weekly's intact probe, all 30 questions; = pass 1 (the drafts)
            reply, info, r = V._turn(b, seed, q)
            out["dropped"] += r["dropped"]
            out["touched"] += r["touched"]
            row = LW.score_row(q, reply, info.get("recalled"), ctx)
            row["pos"] = pos
            out["intact"].append(row)
        want = {q["qid"] for q in rows_q}
        out["drafts"] = {r["qid"]: r["brain"] for r in out["intact"] if r["qid"] in want}
        assert b.raw_cortex is not b.cortex, "the frozen streams need the frozen cortex"
        dU = {qid: V.read_delta(b.raw_cortex, b.base, d) for qid, d in out["drafts"].items()}
        r_rows = [q for q in rows_q if q["kind"] in LW.R_KINDS]
        sham_of = V.derangement(r_rows)
        out["sham_of"] = sham_of
        for lam, g in arms:
            for sham in (False, True):
                name = arm_name(lam, g, sham)
                rows = []
                for q in (r_rows if sham else rows_q):
                    src = sham_of[q["qid"]] if sham else q["qid"]
                    fu, f0 = frozen_streams(b, q["text"], dU[src], g)
                    with _Blend(b, fu, f0, lam) as bl:
                        reply, info, r = V._turn(b, seed, q)
                    assert bl.calls >= 1, f"{name} {q['qid']}: the reply did not go through the blend"
                    out["dropped"] += r["dropped"]
                    out["touched"] += r["touched"]
                    row = LW.score_row(q, reply, info.get("recalled"), ctx)
                    row["trace_of"] = src
                    row["blend"] = {"lam": lam, "g": g, "speak_calls": bl.calls, **flip_summary(bl.stats["calls"])}
                    rows.append(row)
                out["arms"][name] = {"lam": lam, "g": g, "sham": sham, "rows": rows}
                log(f"[voice-blend s{seed}] {name}: {sum(bool(r.get('ok')) for r in rows if r['kind'] in LW.R_KINDS)}"
                    " R ok")
        out["seconds"] = round(time.time() - t0, 1)
        out["store"] = len(hp.episodes)
        return out
    finally:
        b.release()
        del b
        shutil.rmtree(cp, ignore_errors=True)
        LW.free_gpu()


def run_seed(cortex, banked_path: str, trunk: str, work: str, arms=ARMS, log=print) -> dict:
    res = json.load(open(banked_path))
    seed = res["seed"]
    qs, ctx = V.rebuild(res)
    brain_kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    rows_q = [q for q in qs if q["kind"] in LW.R_KINDS or q["kind"].startswith("open-") or q["kind"] in V.NEVER_KINDS]
    sha0 = V._tree_sha(trunk)
    sim = life.SimClock()
    clock.set(sim.now)
    try:
        log(f"[voice-blend s{seed}] INTACT + blend arms")
        bl = blend_arms(trunk, cortex, qs, rows_q, ctx, sim, seed, brain_kw, work, arms, log)
    finally:
        clock.set(None)
    if V._tree_sha(trunk) != sha0:
        raise RuntimeError(f"s{seed}: the trunk {trunk} changed during the probe")
    banked = {r["qid"]: r["brain"] for r in res["arms"]["intact"]["rows"]}
    diff = [r["qid"] for r in bl["intact"] if banked.get(r["qid"]) != r["brain"]]
    return {"seed": seed, "banked": banked_path, "trunk": trunk, "trunk_sha256": sha0, "brain_kw": res["brain_kw"],
            "split": res.get("split", "dev"), "n_rows": len(rows_q), "blend": bl, "intact_vs_banked_diff": diff}


def analyse(per_seed: list, arms=ARMS) -> dict:
    intact, tabs, key_ok = {}, {}, {}
    banked_voice = 0
    for s in per_seed:
        seed = s["seed"]
        res = json.load(open(s["banked"]))
        banked_voice += sum(V.is_voice_miss(r) for r in res["arms"]["intact"]["rows"])
        qs, ctx = V.rebuild(res)
        qmap = {q["qid"]: q for q in qs}
        for r in s["blend"]["intact"]:
            intact[(seed, r["qid"])] = r
        for qid, d in s["blend"]["drafts"].items():
            q = qmap[qid]
            if q["kind"] in LW.R_KINDS:
                key_ok[(seed, qid)] = V.draft_has_key(d, ctx["cat"][q["item"]], q["text"])
        for name, a in s["blend"]["arms"].items():
            tabs.setdefault(name, {}).update({(seed, r["qid"]): r for r in a["rows"]})
    keys = {k for a in tabs.values() for k in a}
    intact_sub = {k: v for k, v in intact.items() if k in keys}
    voice = {k for k, r in intact_sub.items() if V.is_voice_miss(r)}
    t = {"INTACT": V.tally(intact_sub, intact_sub, voice, None)}
    per_seed_R = {"INTACT": seed_R(intact_sub)}
    for name, a in tabs.items():
        t[name] = V.tally(intact_sub, a, voice, None if "SHAM" in name else key_ok)
        per_seed_R[name] = seed_R(a)
    flips = {name: {"flips": sum(r["blend"]["flips"] for r in a.values()),
                    "flips_person": sum(r["blend"]["flips_person"] for r in a.values()),
                    "steps": sum(r["blend"]["steps"] for r in a.values())} for name, a in tabs.items()}
    diff = sum(len(s["intact_vs_banked_diff"]) for s in per_seed)
    n = sum(len(s["blend"]["intact"]) for s in per_seed)
    rl = rules(t, per_seed_R, diff, n, arms)
    return {"voice_misses": sorted(map(list, voice)), "voice_n": len(voice), "banked_voice_n": banked_voice,
            "voice_draft_has_key": sum(bool(key_ok.get(k)) for k in voice), "tallies": t, "per_seed_R": per_seed_R,
            "flips": flips, "rules": rl, "_intact": intact_sub, "_arms": tabs, "_voice": voice, "_key_ok": key_ok}


# ---------------------------------------------------------------- outputs
def table(an: dict) -> list:
    """seed, kind, question, intact, blend@1.0 (primary), sham (R rows) per row; voice misses marked in kind."""
    pn, sn = arm_name(*PRIMARY), arm_name(*PRIMARY, sham=True)
    u, sh = an["_arms"][pn], an["_arms"].get(sn, {})
    keys = sorted(u, key=lambda k: (k[0], u[k]["kind"] not in LW.R_KINDS, u[k]["kind"], k[1]))
    out = ["| seed | kind | question | intact | blend@1.0 | sham |", "|---|---|---|---|---|---|"]
    for k in keys:
        it = an["_intact"][k]
        kind = it["kind"]
        if k in an["_voice"]:
            kind += f" (voice miss; draft key {'yes' if an['_key_ok'].get(k) else 'no'})"
        s = sh.get(k)
        out.append(f"| {k[0]} | {kind} | {V._cell(it['you'])} | {V._cell(it['brain'])}{V._mark(it)} | "
                   f"{V._cell(u[k]['brain'])}{V._mark(u[k])} | {V._cell(s['brain']) + V._mark(s) if s else ''} |")
    return out


def render_md(out: dict, an: dict) -> str:
    rl = an["rules"]
    L = [f"# Voice BLEND Step 0 (per-token blend, draft delta), seeds {', '.join(str(s['seed']) for s in out['seeds'])}",
         "", f"**Verdict:** {rl['verdict']}", "",
         f"Voice misses {an['voice_n']} (banked JSON {an['banked_voice_n']}); drafts with the told key "
         f"{an['voice_draft_has_key']}. INTACT vs banked: {rl['S5_diff']}/{rl['S5_n']} rows differ.", "",
         "| arm | conv counted | conv no key | conv raw | R | R gained | R lost | R 'You' ok | R voice-wrong | open intr | "
         "open err | never/dup false | flips (person) / steps |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in an["tallies"].items():
        f = an["flips"].get(name)
        fs = f"{f['flips']} ({f['flips_person']}) / {f['steps']}" if f else ""
        L.append(f"| {name} | {t['conv_counted']}/{t['voice_n']} | {t['conv_nokey']} | {t['conv_raw']} | "
                 f"{t['R']}/{t['R_n']} | {t['R_gained']} | {t['R_lost']} | {t['R_you']} | {t['R_voice_wrong']} | "
                 f"{t['open_intrusion']}/{t['open_n']} | {t['open_error']} | {t['never_false']}/{t['never_n']} | {fs} |")
    seeds = sorted(an["per_seed_R"]["INTACT"])
    L += ["", "| arm | " + " | ".join(f"s{s} R" for s in seeds) + " |", "|---" * (len(seeds) + 1) + "|"]
    for name, d in an["per_seed_R"].items():
        L.append(f"| {name} | " + " | ".join(str(d.get(s, "")) for s in seeds) + " |")
    L += ["", "| arm | S1 | S2 | S3 | S4 | all |", "|---|---|---|---|---|---|"]
    for n, p in rl["per_arm"].items():
        L.append(f"| {n} | {p['S1']} | {p['S2']} | {p['S3']} | {p['S4']} | {p['all']} |")
    L += ["", "Rules (fixed before data):", ""] + [f"- {k}: {v}" for k, v in RULES.items()]
    L += ["", "Flips: decode steps where the blend changed the argmax (person-word tokens in brackets); report only, the "
          "blend never reads token identity.", "", "## Rows", ""] + table(an)
    return "\n".join(L) + "\n"


def main(argv=None, cortex=None, log=print):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--trunk-fmt", default=TRUNK_FMT)
    ap.add_argument("--banked-fmt", default=BANKED_FMT)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--work", default="brain_data/_voice_blend_work", help="disk dir for the probe copies (not /tmp)")
    ap.add_argument("--out", required=True, help="prefix: writes <out>.json and <out>.md")
    a = ap.parse_args(argv)
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    t0 = time.time()
    if cortex is None:
        from brain.cortex import Cortex, resolve_model
        cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision=a.cuda_precision)
    load_s = round(time.time() - t0, 1)
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    work = tempfile.mkdtemp(prefix="vbl_", dir=a.work)
    out = {"test": "voice-blend-step0", "record": "brain/research/2026-12-17-voice-wall-research-round.md",
           "rules_fixed_before_data": RULES,
           "constants": {"S1_MIN": S1_MIN, "S2_MARGIN": S2_MARGIN, "S2_SEED_LOSS": S2_SEED_LOSS, "S3_WITHIN": S3_WITHIN,
                         "S4_MARGIN": S4_MARGIN, "S5_MAX": S5_MAX},
           "arms": [list(x) for x in ARMS], "primary": list(PRIMARY), "model": getattr(cortex, "model_name", None),
           "device": a.device, "precision": getattr(cortex, "strategy", None), "host": socket.gethostname(),
           "code_commit": V._git_head(), "model_load_s": load_s, "seeds": [],
           "notes": ["INTACT is the native turn on the probe copy and is also pass 1 (draft = the INTACT reply)",
                     "decode = the brain's own reply rule (top-p 0.3 sample, reseeded) on blended logits, not argmax: "
                     "lambda 0 must reproduce the banked replies",
                     "BLEND-SHAM is run for every arm so each arm's S3 is self-contained (spec: lam 1.0 g 1.0)",
                     "S2 per-seed clause = NET R loss > 1 vs INTACT on any seed; gross R_lost reported",
                     "flips / flips_person are report-only (the blend never reads token identity)"]}
    try:
        for s in seeds:
            out["seeds"].append(run_seed(cortex, a.banked_fmt.format(seed=s), a.trunk_fmt.format(seed=s), work,
                                         ARMS, log))
            with open(a.out + ".partial.json", "w") as f:
                json.dump(out, f, indent=1)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    an = analyse(out["seeds"])
    out.update({k: v for k, v in an.items() if not k.startswith("_")})
    out["seconds"] = round(time.time() - t0, 1)
    with open(a.out + ".json", "w") as f:
        json.dump(out, f, indent=1)
    with open(a.out + ".md", "w") as f:
        f.write(render_md(out, an))
    if os.path.exists(a.out + ".partial.json"):
        os.remove(a.out + ".partial.json")
    log(f"VERDICT {an['rules']['verdict']}")
    log(f"wrote {a.out}.json and {a.out}.md")
    return out


if __name__ == "__main__":
    main()
