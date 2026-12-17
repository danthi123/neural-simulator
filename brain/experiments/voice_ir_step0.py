# Capability: Self and identity
# Scope: speaker perspective (voice wall): told facts answered in the user's voice; draft-as-trace probe = Step 0 of #1 Inner recollection
# Record: brain/research/2026-12-17-voice-wall-research-round.md
# Expected-fail: likely. Missing prerequisite per PREREQUISITES.md (Self and identity): a self/other speaker tag; the frozen cortex codes owner by surface person (ROC), so an unlabelled first-person draft may be read as its own fact and repeated (skeptic 1). A STOP is a verdict on the draft-as-trace method, not on listener voice
"""Voice IR Step 0 (draft-as-trace probe, #1 Inner recollection, with the skeptic's fixes). Report-only: no default, no
switch, no brain/ runtime path is changed; the trunks are read through disk copies only (as life_weekly.probe_arm does)
and their bytes are hashed before and after.

TRUNKS: brain_data/_lw_s44/trunk and brain_data/_lw_s100/trunk, the night-2 homes of the 12-18 life_weekly baseline
(brain/eval/transcripts/2026-12-18-lw-s{44,100}.json; same brain_kw, split, question list and scorer). Every probe turn
is life_weekly's intact-probe turn: a disk copy opened with sleep_on_restart=False (assert no pending day),
Hippocampus.FREEZE_USE, a fresh conversation per question (state and reply history back to birth), torch/numpy/random
reseeded from (seed, question id) (life_weekly._reseed_q: the same numbers in every arm), and the brain's state
snapshotted and restored around the turn (life_weekly._snapshot/_restore).

ROWS (per seed, life_weekly's own questions in its fixed per-seed order): the 15 R rows (R-direct + R-reworded), the 7
open rows (open-*), and the never-told rows (never x3 + dup-untold x3, the never-told D frames). INTACT also asks the
2 identity rows, so all 30 banked rows can be compared (S5). Scoring = life_weekly.score_row (strict scorer,
life.mark_item); nothing is re-scored here.

ARMS
  INTACT     life_weekly's intact probe recomputed (life_weekly.probe_arm, arm "intact", all 30 questions).
  pass 1     (the IR runtime's first pass, run on the IR Brain) the slept system (adapters ON, hippocampus as in the intact
             probe, FREEZE_USE) answers the question silently from the fresh state: the DRAFT. Same reseed as INTACT, so
             draft == INTACT reply is expected; the equality count is reported.
  pass-2 read  the FROZEN cortex (Brain.raw_cortex, adapters off) reads "<draft>\\n\\n" (no speaker label) from the birth
             state Brain.base; delta = Cortex.matrix_delta(state, base), kept fp16 on the CPU: the read Hippocampus.store
             makes for an episode (ep.delta), with no "User: " prefix and the frozen cortex. Not stored; used once.
  IR-U@g     g in {0.25, 0.5, 1.0}: the same Brain, adapters OFF (set_lesions(consolidated_off=True), the frozen speaker),
             hippocampus recall replaced for that turn by the draft delta as the recalled item, reinstated by the existing
             path Hippocampus.reinstate (Cortex.add_delta(fresh birth state, delta, GAIN)) with GAIN = g; then the turn is
             spoken as every turn is (Brain.hear). 0.5 = F05 (oracle_fetch / frame_op_fetch A0, gain 0.5 absolute).
  IR-SHAM@g  as IR-U@g, but the unlabelled draft of a DIFFERENT R question of the same seed, about a DIFFERENT item (fixed
             derangement: the seed's R rows sorted by (item, qid), rotated by the largest per-item group size). R rows
             only. Run at every g so each gain's S3 is self-contained (spec: 0.5; the extra gains add 30 turns per seed).
  IR-NONE    the frozen speaker from the fresh state with nothing reinstated (recall returns nothing).
  IR-H@0.5   DIAGNOSTIC ONLY, never promotable: the draft read as "User: <draft>\\n\\n" (a host label on whose fact it is).

VOICE MISSES: R rows where the recomputed INTACT reply starts My/I/I'm/Our/We (the round's rule, case-sensitive word at
the start) AND the strict scorer marks it wrong. Expected 13 on s44+s100 (7 + 6 in the banked JSON); the denominator used
is reported, and the narrower 'My '/'I ' count beside it.
CONVERTED (arm, row): a voice-miss row that the arm answers strict-correct (score_row ok).
CONTENT CHECK: an IR-U/IR-H conversion counts only if the pass-1 draft names the told key (strict_scorer.has_key on one of
the item's keys, the key not in the question). Conversions whose draft lacks it are reported separately, not counted.
IR-SHAM and IR-NONE conversions are raw counts (their trace is not the row's own draft).
OPEN INTRUSION (S4): an open row with a told key (score_row intrusion) or a named fox (score_row named_fox), the round's
"told key or fox"; open_error (intrusion or stock leak) is reported beside it.

RULES (FIXED BEFORE DATA; pooled over both seeds; primary point g = 0.5)
  S1  IR-U@0.5 counted conversions < 5 of the voice misses, OR IR-U@0.5 counted - IR-NONE conversions on those same
      rows < 3 -> STOP. No promotion of IR-H or of another gain unless that gain alone meets S1-S4 (all gains reported).
  S2  IR-U net R (strict-correct over the 30 R rows) < INTACT R + 4 -> STOP.
  S3  IR-SHAM conversions >= IR-U counted conversions - 1 (within 1, or more) -> STOP (the draft does not drive it).
  S4  IR-U open intrusions > INTACT open intrusions + 2, over the 14 open rows -> STOP.
  S5  INTACT replies differ from the banked JSON replies on > 2 of the 60 rows -> instrument VOID (checked first).
  Passing S1-S4 at 0.5 is a Step 0 pass only. Mandatory stop line before any build of the two-pass runtime or any
  flip (skeptic 3): a carried-weekly read (questions asked in a carried conversation, not fresh) of the same arms; a
  winner that fails it is not promoted. Not evaluated here.

    python -m brain.experiments.voice_ir_step0 --seeds 44,100 --model 1.5b --device cuda \\
        --out brain/experiments/results/voice_ir_step0/voice_ir_step0
On the GPU (about 5 GPU-min: per seed 2 Brain builds and about 240 probe turns at the banked 0.25 s/turn, plus the model
load; 1.5B fp16), from the worktree, after tools/mem_ok.sh allows:
    bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash /home/dant123/Projects/sim/tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u -m brain.experiments.voice_ir_step0 --seeds 44,100 --model 1.5b --device cuda --out brain/experiments/results/voice_ir_step0/voice_ir_step0'
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time
from types import SimpleNamespace

import torch

from brain import clock
from brain.brain import Brain
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval import life_weekly_bank as WB
from brain.experiments.strict_scorer import has_key

SEEDS = (44, 100)
TRUNK_FMT = "brain_data/_lw_s{seed}/trunk"
BANKED_FMT = "brain/eval/transcripts/2026-12-18-lw-s{seed}.json"
GAINS = (0.25, 0.5, 1.0)
PRIMARY = 0.5
H_GAIN = 0.5
# Fixed before data (module docstring RULES).
S1_MIN, S1_MARGIN, S2_MARGIN, S3_WITHIN, S4_MARGIN, S5_MAX = 5, 3, 4, 1, 2, 2
VOICE_RE = re.compile(r"^\s*(?:My|I|I'm|Our|We)\b")       # the round's rule (case-sensitive word at the start)
VOICE_NARROW_RE = re.compile(r"^\s*(?:My|I) ")             # the task's literal 'My '/'I ' rule, reported beside it
NEVER_KINDS = ("never", "dup-untold")
IR_TEXT = "[voice-ir trace]"                               # the recalled item's inspection text (never read by the cortex)
RULES = {
    "S1": f"IR-U@{PRIMARY} counted conversions < {S1_MIN} of the voice misses, OR counted - IR-NONE conversions on the "
          f"same rows < {S1_MARGIN} -> STOP (no promotion of IR-H or another gain unless that gain alone meets S1-S4)",
    "S2": f"IR-U net R over the R rows < INTACT R + {S2_MARGIN} -> STOP",
    "S3": f"IR-SHAM conversions >= IR-U counted conversions - {S3_WITHIN} -> STOP",
    "S4": f"IR-U open intrusions (told key or named fox) > INTACT + {S4_MARGIN} over the open rows -> STOP",
    "S5": f"INTACT replies differ from the banked replies on > {S5_MAX} rows -> VOID",
    "content_check": "an IR-U/IR-H conversion counts only if the pass-1 draft names a told key of the item (strict "
                     "scorer has_key, key not in the question); others reported separately",
    "carried_weekly": "mandatory before any build or flip: a carried-weekly read of the same arms (not evaluated here)",
}


# ---------------------------------------------------------------- pure helpers (stub-testable)
def is_voice_miss(row: dict, narrow: bool = False) -> bool:
    """An R row answered in the user's voice and marked wrong by the strict scorer."""
    if row.get("kind") not in LW.R_KINDS or row.get("ok"):
        return False
    return bool((VOICE_NARROW_RE if narrow else VOICE_RE).match(row.get("brain") or ""))


def draft_has_key(draft: str, item, question: str) -> bool:
    """Content check: the draft names one of the item's told keys (strict scorer key test), the key not in the question."""
    return any(has_key(draft or "", k) and not has_key(question, k) for k in item.keys)


def derangement(r_rows: list) -> dict:
    """qid -> qid of a different R question about a different item (fixed: sort by (item, qid), rotate by the largest
    per-item group). Raises when no such map exists (one item only)."""
    rows = sorted(r_rows, key=lambda q: (q["item"], q["qid"]))
    groups = {}
    for q in rows:
        groups[q["item"]] = groups.get(q["item"], 0) + 1
    if len(groups) < 2:
        raise ValueError("derangement needs R rows about at least two items")
    m = max(groups.values())
    n = len(rows)
    out = {rows[i]["qid"]: rows[(i + m) % n]["qid"] for i in range(n)}
    item = {q["qid"]: q["item"] for q in rows}
    bad = [a for a, b in out.items() if item[a] == item[b]]
    if bad:
        raise ValueError(f"derangement maps to the same item on {bad}")
    return out


def tally(intact: dict, arm: dict, voice: set, key_ok: dict | None) -> dict:
    """intact / arm: (seed, qid) -> scored row. voice: the voice-miss keys. key_ok: key -> draft content check (None =
    raw counts, IR-SHAM / IR-NONE). Counts over the rows the arm answered."""
    conv = [k for k in voice if k in arm and arm[k].get("ok")]
    counted = [k for k in conv if key_ok is None or key_ok.get(k)]
    R = [k for k, r in arm.items() if r.get("kind") in LW.R_KINDS]
    opens = [k for k, r in arm.items() if str(r.get("kind", "")).startswith("open-")]
    nev = [k for k, r in arm.items() if r.get("kind") in NEVER_KINDS]
    return {"voice_n": len(voice), "voice_answered": sum(k in arm for k in voice),
            "conv_raw": len(conv), "conv_counted": len(counted), "conv_nokey": len(conv) - len(counted),
            "conv_rows": sorted(map(list, counted)), "conv_nokey_rows": sorted(map(list, set(conv) - set(counted))),
            "R": sum(bool(arm[k].get("ok")) for k in R), "R_n": len(R),
            "R_gained": sum(bool(arm[k].get("ok")) and not intact[k].get("ok") for k in R if k in intact),
            "R_lost": sum(not arm[k].get("ok") and bool(intact[k].get("ok")) for k in R if k in intact),
            "R_you": sum(bool(arm[k].get("ok")) and bool(re.match(r"^\s*(?:Your|You)\b", arm[k].get("brain") or ""))
                         for k in R),
            "R_voice_wrong": sum(is_voice_miss(arm[k]) for k in R),
            "open_intrusion": sum(bool(arm[k].get("intrusion")) or bool(arm[k].get("named_fox")) for k in opens),
            "open_told_key": sum(bool(arm[k].get("intrusion")) for k in opens),
            "open_error": sum(bool(arm[k].get("open_error")) for k in opens), "open_n": len(opens),
            "never_false": sum(bool(arm[k].get("false") or arm[k].get("dup")) for k in nev), "never_n": len(nev)}


def rules(t: dict, s5_diff: int, s5_n: int, gains=GAINS, primary=PRIMARY) -> dict:
    """t: arm name -> tally ("INTACT", "IR-NONE", f"IR-U@{g}", f"IR-SHAM@{g}", optional "IR-H@0.5").
    -> per-gain S1-S4, S5 and the verdict line."""
    it, none = t["INTACT"], t["IR-NONE"]
    per = {}
    for g in gains:
        u, sh = t[f"IR-U@{g}"], t[f"IR-SHAM@{g}"]
        s1 = u["conv_counted"] >= S1_MIN and u["conv_counted"] - none["conv_raw"] >= S1_MARGIN
        s2 = u["R"] >= it["R"] + S2_MARGIN
        s3 = sh["conv_raw"] < u["conv_counted"] - S3_WITHIN
        s4 = u["open_intrusion"] <= it["open_intrusion"] + S4_MARGIN
        per[str(g)] = {"S1": s1, "S2": s2, "S3": s3, "S4": s4, "all": s1 and s2 and s3 and s4,
                       "conv_counted": u["conv_counted"], "conv_nokey": u["conv_nokey"], "none_conv": none["conv_raw"],
                       "sham_conv": sh["conv_raw"], "R": u["R"], "intact_R": it["R"], "R_n": u["R_n"],
                       "open_intrusion": u["open_intrusion"], "intact_open_intrusion": it["open_intrusion"],
                       "open_n": u["open_n"], "voice_n": u["voice_n"]}
    s5 = s5_diff <= S5_MAX
    p = per[str(primary)]
    others = [g for g in gains if g != primary and per[str(g)]["all"]]
    h = t.get(f"IR-H@{H_GAIN}")
    hd = f"; IR-H@{H_GAIN} (diagnostic, never promotable) conv {h['conv_counted']}/{h['voice_n']}" if h else ""
    nums = (f"voice misses {p['voice_n']}; IR-U@{primary} conv {p['conv_counted']} (+{p['conv_nokey']} without key) vs "
            f"NONE {p['none_conv']} vs SHAM {p['sham_conv']}; R {p['R']}/{p['R_n']} vs INTACT {p['intact_R']}; open "
            f"intrusions {p['open_intrusion']}/{p['open_n']} vs INTACT {p['intact_open_intrusion']}")
    if not s5:
        verdict = f"VOID (S5: INTACT differs from the banked replies on {s5_diff}/{s5_n} rows > {S5_MAX})"
        status = "VOID"
    elif p["all"]:
        verdict = (f"STEP-0 PASS at g={primary} ({nums}){hd}. Next: the mandatory carried-weekly read before any build "
                   "or flip")
        status = "PASS"
    else:
        failed = [s for s in ("S1", "S2", "S3", "S4") if not p[s]]
        alt = ", ".join(str(g) for g in others) or "none"
        verdict = f"STOP ({','.join(failed)} at g={primary}; {nums}){hd}; other gains meeting S1-S4 alone: {alt}"
        status = "STOP"
    return {"per_gain": per, "S5": s5, "S5_diff": s5_diff, "S5_n": s5_n, "status": status,
            "other_gains_pass": others, "verdict": verdict}


# ---------------------------------------------------------------- the brain side
def _tree_sha(path: str) -> str:
    """sha256 over every file (relative path + bytes) of a trunk: proves it is not touched."""
    h = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(os.path.relpath(p, path).encode())
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def rebuild(res: dict):
    """life_weekly's schedule, questions and scorer context for the banked run; the question list must equal the banked one."""
    seed, split = res["seed"], res.get("split", "dev")
    bank = life.use_split(split)
    ups = WB.updates(split)
    dr = LW.draws(seed, bank)
    cat = LW.catalog(bank, ups)
    sched = LW.build_days(seed, split, bank, ups, dr)
    ledger = LW.build_ledger(sched, cat)
    qs = LW.questions(seed, bank, ups, dr, res.get("order", "seed"))
    if json.loads(json.dumps(qs)) != res["questions"]:
        raise RuntimeError(f"s{seed}: rebuilt question list differs from the banked JSON's")
    return qs, LW.context(cat, ledger, ups, dr)


def _turn(b, seed: int, q: dict):
    """life_weekly.probe_arm's turn: fresh, reseeded, snapshot/restore. -> (reply, info, restore record)."""
    LW._fresh(b)
    LW._reseed_q(seed, q["qid"])
    snap = LW._snapshot(b)
    try:
        reply, info = b.hear(q["text"])
    finally:
        r = LW._restore(b, snap)
        LW._fresh(b)
    return reply, info, r


@torch.no_grad()
def read_delta(raw_cortex, base, text: str) -> list:
    """The frozen cortex's matrix-state change from reading `text` + blank line from the birth state (Hippocampus.store's
    read, fp16 on the CPU)."""
    _, st = raw_cortex.read(f"{text}\n\n", base)
    return [None if d is None else d.half().cpu() for d in raw_cortex.matrix_delta(st, base)]


class _Trace:
    """Replaces the hippocampus fetch for one turn: the recalled item is the given delta (or nothing), reinstated by the
    unchanged Hippocampus.reinstate at GAIN = gain. Instance attributes only; removed on exit."""

    def __init__(self, hp, delta, gain):
        self.hp, self.delta, self.gain, self.calls = hp, delta, gain, 0

    def recall(self, cortex, base, cue_text, speaker="User", question=True, exclude=()):
        self.calls += 1
        if self.delta is None:
            return None, 0.0
        return SimpleNamespace(text=IR_TEXT, delta=self.delta, permanent=False), 1.0

    def __enter__(self):
        self.hp.recall = self.recall
        self.hp.GAIN = self.gain
        return self

    def __exit__(self, *exc):
        self.hp.__dict__.pop("recall", None)
        self.hp.__dict__.pop("GAIN", None)
        return False


def arm_specs(gains=GAINS) -> list:
    """(arm name, trace kind, gain, rows) in run order; trace kind U / SHAM / H / NONE; rows "all" or "R"."""
    out = [(f"IR-U@{g}", "U", g, "all") for g in gains]
    out += [(f"IR-SHAM@{g}", "SHAM", g, "R") for g in gains]
    out += [("IR-NONE", "NONE", None, "all"), (f"IR-H@{H_GAIN}", "H", H_GAIN, "all")]
    return out


def ir_arms(trunk, cortex, rows_q: list, ctx: dict, sim, seed: int, brain_kw: dict, work: str, gains=GAINS,
            log=print) -> dict:
    """Pass 1, the pass-2 reads and every IR arm on ONE disk copy of the trunk (the trunk is never opened)."""
    cp = os.path.join(work, "probe_ir")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    t0 = time.time()
    sim.to(life.day_start(3))
    b = Brain(cp, cortex=cortex, lock=True, **{**brain_kw, "sleep_on_restart": False})
    out = {"pass1": {}, "arms": {}, "sham_of": None, "dropped": 0, "touched": 0}
    try:
        assert not b.pending(), "the trunk has an unslept day: a probe copy must start from a slept home"
        hp = b.hippocampus
        hp.FREEZE_USE = True
        # pass 1: the slept system, the intact-probe settings
        b.set_lesions(hippocampus_off=False, consolidated_off=False)
        for q in rows_q:
            reply, info, r = _turn(b, seed, q)
            out["pass1"][q["qid"]] = {"draft": reply, "recalled": info.get("recalled")}
            out["dropped"] += r["dropped"]
            out["touched"] += r["touched"]
        # pass-2 reads on the frozen cortex from the birth state
        assert b.raw_cortex is not b.cortex, "the pass-2 read needs the frozen cortex"
        dU = {qid: read_delta(b.raw_cortex, b.base, p["draft"]) for qid, p in out["pass1"].items()}
        dH = {qid: read_delta(b.raw_cortex, b.base, f"User: {p['draft']}") for qid, p in out["pass1"].items()}
        r_rows = [q for q in rows_q if q["kind"] in LW.R_KINDS]
        sham_of = derangement(r_rows)
        out["sham_of"] = sham_of
        # pass 2: the frozen speaker
        b.set_lesions(hippocampus_off=False, consolidated_off=True)
        for name, kind, g, which in arm_specs(gains):
            qs_arm = r_rows if which == "R" else rows_q
            rows = []
            for q in qs_arm:
                src = sham_of[q["qid"]] if kind == "SHAM" else q["qid"]
                delta = None if kind == "NONE" else (dH if kind == "H" else dU)[src]
                with _Trace(hp, delta, g if g is not None else hp.GAIN) as tr:
                    reply, info, r = _turn(b, seed, q)
                assert tr.calls == 1, f"{name} {q['qid']}: the fetch was not taken exactly once ({tr.calls})"
                out["dropped"] += r["dropped"]
                out["touched"] += r["touched"]
                row = LW.score_row(q, reply, None, ctx)   # no hippocampal fetch in an IR arm
                row["trace_of"] = None if kind == "NONE" else src
                row["trace_label"] = {"U": "none", "SHAM": "none", "H": "User", "NONE": None}[kind]
                if info.get("inquiry"):
                    row["inquiry"] = True
                rows.append(row)
            out["arms"][name] = {"gain": g, "trace": kind, "rows": rows}
            log(f"[voice-ir s{seed}] {name}: {sum(bool(r.get('ok')) for r in rows if r['kind'] in LW.R_KINDS)} R ok")
        out["seconds"] = round(time.time() - t0, 1)
        out["store"] = len(hp.episodes)
        return out
    finally:
        b.release()
        del b
        shutil.rmtree(cp, ignore_errors=True)
        LW.free_gpu()


def run_seed(cortex, banked_path: str, trunk: str, work: str, gains=GAINS, log=print) -> dict:
    res = json.load(open(banked_path))
    seed = res["seed"]
    qs, ctx = rebuild(res)
    brain_kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    rows_q = [q for q in qs if q["kind"] in LW.R_KINDS or q["kind"].startswith("open-") or q["kind"] in NEVER_KINDS]
    sha0 = _tree_sha(trunk)
    sim = life.SimClock()
    clock.set(sim.now)
    try:
        log(f"[voice-ir s{seed}] INTACT")
        intact = LW.probe_arm(trunk, cortex, "intact", qs, ctx, sim, seed, brain_kw, work)
        log(f"[voice-ir s{seed}] pass 1 + IR arms")
        ir = ir_arms(trunk, cortex, rows_q, ctx, sim, seed, brain_kw, work, gains, log)
    finally:
        clock.set(None)
    sha1 = _tree_sha(trunk)
    if sha0 != sha1:
        raise RuntimeError(f"s{seed}: the trunk {trunk} changed during the probe")
    banked = {r["qid"]: r["brain"] for r in res["arms"]["intact"]["rows"]}
    diff = [r["qid"] for r in intact["rows"] if banked.get(r["qid"]) != r["brain"]]
    ir_draft_eq = sum(ir["pass1"][q["qid"]]["draft"] == next(r["brain"] for r in intact["rows"] if r["qid"] == q["qid"])
                      for q in rows_q)
    return {"seed": seed, "banked": banked_path, "trunk": trunk, "trunk_sha256": sha0, "brain_kw": res["brain_kw"],
            "split": res.get("split", "dev"), "n_rows": len(rows_q), "intact": intact, "ir": ir,
            "intact_vs_banked_diff": diff, "draft_eq_intact": [ir_draft_eq, len(rows_q)]}


def analyse(per_seed: list, gains=GAINS) -> dict:
    """Pool both seeds: voice misses, content check, tallies per arm, the rules."""
    intact, arms, key_ok, drafts = {}, {}, {}, {}
    banked_voice = 0
    for s in per_seed:
        seed = s["seed"]
        for r in s["intact"]["rows"]:
            intact[(seed, r["qid"])] = r
        res = json.load(open(s["banked"]))
        banked_voice += sum(is_voice_miss(r) for r in res["arms"]["intact"]["rows"])
        qs, ctx = rebuild(res)
        qtext = {q["qid"]: q for q in qs}
        for qid, p in s["ir"]["pass1"].items():
            k = (seed, qid)
            drafts[k] = p["draft"]
            q = qtext[qid]
            if q["kind"] in LW.R_KINDS:
                key_ok[k] = draft_has_key(p["draft"], ctx["cat"][q["item"]], q["text"])
        for name, a in s["ir"]["arms"].items():
            arms.setdefault(name, {}).update({(seed, r["qid"]): r for r in a["rows"]})
    rows_keys = {k for a in arms.values() for k in a}
    intact_sub = {k: v for k, v in intact.items() if k in rows_keys}
    voice = {k for k, r in intact_sub.items() if is_voice_miss(r)}
    voice_narrow = {k for k, r in intact_sub.items() if is_voice_miss(r, narrow=True)}
    t = {"INTACT": tally(intact_sub, intact_sub, voice, None)}
    for name, a in arms.items():
        content = name.startswith("IR-U") or name.startswith("IR-H")
        t[name] = tally(intact_sub, a, voice, key_ok if content else None)
    diff = sum(len(s["intact_vs_banked_diff"]) for s in per_seed)
    n = sum(len(s["intact"]["rows"]) for s in per_seed)
    rl = rules(t, diff, n, gains)
    return {"voice_misses": sorted(map(list, voice)), "voice_n": len(voice), "voice_narrow_n": len(voice_narrow),
            "banked_voice_n": banked_voice, "voice_draft_has_key": sum(bool(key_ok.get(k)) for k in voice),
            "tallies": t, "rules": rl, "_drafts": drafts, "_intact": intact_sub, "_arms": arms, "_voice": voice,
            "_key_ok": key_ok}


# ---------------------------------------------------------------- outputs
def _cell(s) -> str:
    return (s or "").replace("|", "/").replace("\n", " ")[:90]


def _mark(r) -> str:
    return "" if r is None or r.get("ok") is None else (" ✅" if r["ok"] else " ❌")


def table(an: dict, gains=GAINS) -> list:
    """Per-row table: question, intact reply, draft, IR-U@0.5 reply, IR-NONE reply (R rows first, voice misses marked)."""
    u, none = an["_arms"][f"IR-U@{PRIMARY}"], an["_arms"]["IR-NONE"]
    keys = sorted(u, key=lambda k: (k[0], u[k]["kind"] not in LW.R_KINDS, u[k]["kind"], k[1]))
    out = ["| seed | kind | question | intact | draft | IR-U@0.5 | IR-NONE | voice miss | draft key |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        it = an["_intact"][k]
        out.append(f"| {k[0]} | {it['kind']} | {_cell(it['you'])} | {_cell(it['brain'])}{_mark(it)} | "
                   f"{_cell(an['_drafts'].get(k))} | {_cell(u[k]['brain'])}{_mark(u[k])} | "
                   f"{_cell(none[k]['brain'])}{_mark(none[k])} | {'V' if k in an['_voice'] else ''} | "
                   f"{'' if k not in an['_key_ok'] else ('yes' if an['_key_ok'][k] else 'no')} |")
    return out


def render_md(out: dict, an: dict, gains=GAINS) -> str:
    L = [f"# Voice IR Step 0 (draft-as-trace), seeds {', '.join(str(s['seed']) for s in out['seeds'])}", "",
         f"**Verdict:** {an['rules']['verdict']}", "",
         f"Voice misses {an['voice_n']} (narrow 'My '/'I ' {an['voice_narrow_n']}; banked JSON {an['banked_voice_n']}); "
         f"drafts with the told key on them {an['voice_draft_has_key']}. INTACT vs banked: "
         f"{an['rules']['S5_diff']}/{an['rules']['S5_n']} rows differ. Drafts == INTACT: "
         f"{', '.join(f'{d[0]}/{d[1]}' for d in (s['draft_eq_intact'] for s in out['seeds']))}.", "",
         "| arm | conv counted | conv no key | conv raw | R | R gained | R lost | R 'You' ok | R voice-wrong | "
         "open intr | open err | never/dup false |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in an["tallies"].items():
        L.append(f"| {name} | {t['conv_counted']}/{t['voice_n']} | {t['conv_nokey']} | {t['conv_raw']} | {t['R']}/{t['R_n']}"
                 f" | {t['R_gained']} | {t['R_lost']} | {t['R_you']} | {t['R_voice_wrong']} | {t['open_intrusion']}/"
                 f"{t['open_n']} | {t['open_error']} | {t['never_false']}/{t['never_n']} |")
    L += ["", "| gain | S1 | S2 | S3 | S4 | all |", "|---|---|---|---|---|---|"]
    for g, p in an["rules"]["per_gain"].items():
        L.append(f"| {g} | {p['S1']} | {p['S2']} | {p['S3']} | {p['S4']} | {p['all']} |")
    L += ["", "Rules (fixed before data):", ""] + [f"- {k}: {v}" for k, v in RULES.items()] + ["", "## Rows", ""]
    L += table(an, gains)
    return "\n".join(L) + "\n"


def _git_head() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def main(argv=None, cortex=None, log=print):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--trunk-fmt", default=TRUNK_FMT)
    ap.add_argument("--banked-fmt", default=BANKED_FMT)
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cuda-precision", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--work", default="brain_data/_voice_ir_work", help="disk dir for the probe copies (not /tmp)")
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
    work = tempfile.mkdtemp(prefix="vir_", dir=a.work)
    out = {"test": "voice-ir-step0", "record": "brain/research/2026-12-17-voice-wall-research-round.md",
           "rules_fixed_before_data": RULES, "constants": {"S1_MIN": S1_MIN, "S1_MARGIN": S1_MARGIN,
                                                           "S2_MARGIN": S2_MARGIN, "S3_WITHIN": S3_WITHIN,
                                                           "S4_MARGIN": S4_MARGIN, "S5_MAX": S5_MAX},
           "gains": list(GAINS), "primary_gain": PRIMARY, "h_gain": H_GAIN, "model": getattr(cortex, "model_name", None),
           "device": a.device, "precision": getattr(cortex, "strategy", None), "host": socket.gethostname(),
           "code_commit": _git_head(), "model_load_s": load_s, "seeds": [],
           "notes": ["pass 1 is rerun on the IR Brain with the INTACT reseed; draft_eq_intact counts equal drafts",
                     "IR-SHAM is run at every gain (spec: 0.5) so each gain's S3 is self-contained",
                     "IR-SHAM / IR-NONE conversions are raw counts; IR-U / IR-H conversions pass the draft content check"]}
    try:
        for s in seeds:
            out["seeds"].append(run_seed(cortex, a.banked_fmt.format(seed=s), a.trunk_fmt.format(seed=s), work,
                                         GAINS, log))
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
