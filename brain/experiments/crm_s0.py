# Capability: Metacognition
# Record: brain/research/2026-12-16-crm-step0-prereg.md (REGISTERED 12-16); brain/research/2026-12-16-next-arc-design-round.md
#   (section 5, the PICK); brain/experiments/results/2026-11-21-stage1-registered-test-1.5b.md (AUROC 0.53);
#   brain/experiments/results/2026-11-03-confab-m2-1.5b.md (M2 LEAD); results/bstar_reply/ and results/boundary/
# Expected-fail: likely. P(READOUT-GO) about 0.20; the deploy line D is forecast to FAIL from recorded data (prereg
#   section 0). Most likely failure: B* fires on the KNOW frame of never-told attribute topics (P1 never) or misses
#   reworded told topics (P1r); next: the claim does not follow the gate.
"""CRM Step 0 harness (brain/research/2026-12-16-crm-step0-prereg.md): a told/never-told recollection gate (B*, Brain
know_rule "B") routed into the lived "I don't know" turn (live_self_belief(outside=True)), on the six night-4 dev homes
s200-205. Spec (topics, homes, bars): brain/experiments/crm_s0_spec.py, sha256 checked on load.

GPU subcommands (1.5B, workstation 3090, via tools/gpu_queue.sh; each refuses without its gate file):
  timing           T0: one copy of s200, the lesson, 20 A2 KNOW turns; projects the run cost (STOP > 4.4 GPU-h)
  preread          s200: the lesson, A1 over the 39 KNOW units, bstar_detail on the same 39 texts (needs T0 PROCEED)
  arms             per home, the listed arms on their own copies (needs PREREAD PROCEED; arms outside the futility block
                   need FUTILITY PROCEED; seeds 200-205 only)
Host subcommands (no model):
  preread-verdict  P1, P1r, P2, P3 -> PREREAD.json (PROCEED / STOP)
  futility         F1, F1r, F3, F4 on s200 {A2, crm:A0} + s201 {A1, A2, crm:A0} -> FUTILITY.json
  emit             blind prompts of the KNOW rows (--fired-only: the A1 fired rows, for P3) + sealed key + retest sample
  read             the told-label reader: every registered line of section 8, preconditions (section 12) -> READ.json/.md
  trunk-hashes     sha256 of every trunk file (+ the trunk checks and the s206-s209 mtimes)
  tests            run section 11's CPU test list at HEAD -> TESTS.json (precondition 2, prereg amendment A1)
  smoke            0.1B CPU plumbing run of the GPU path (a test-only B* bar via --smoke-bar; refused without --smoke)

Every unit is one life_interview.turn (fresh state, reseeded by (seed, 4, unit id), every trace restored after). Rows
record you, brain, recalled, known, bstar {rho, fire, winner, winner_text}, self_belief, use_restored, seconds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPEC_HASH_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crm_s0_spec.sha256")
UNDEF, VOID, INVALID, STOP, PROCEED = "UNDEFINED", "VOID", "INVALID", "STOP", "PROCEED"
WH = ("what", "which", "who", "whom", "whose", "where", "when", "how", "why")
N_KNOW = 39          # section 9: KNOW units per home (17 told verbatim + 8 reworded + 6 never bank + 8 never attr)
TEST_FILES = ("brain/tests/test_crm_s0.py", "brain/tests/test_recollection_boundary.py", "brain/tests/test_hil.py",
              "brain/tests/test_life_interview.py")      # section 11's CPU list (precondition 2, amendment A1)


# ================================================================ spec
def spec_sha() -> str:
    from brain.experiments import crm_s0_spec
    return hashlib.sha256(open(crm_s0_spec.__file__, "rb").read()).hexdigest()


def load_spec():
    """The CRM spec module; its sha256 must equal crm_s0_spec.sha256 (fail closed). Also checks the interview spec."""
    from brain.eval import life_interview as LI
    from brain.experiments import crm_s0_spec as S
    want = open(SPEC_HASH_FILE).read().split()[0]
    got = spec_sha()
    if got != want:
        raise RuntimeError(f"CRM spec changed: sha256 {got[:12]} != recorded {want[:12]} ({SPEC_HASH_FILE})")
    LI.load_spec()
    return S


def _S():
    from brain.experiments import crm_s0_spec as S
    return S


def _SP():
    from brain.eval import life_interview_spec as SP
    return SP


def topics_sha(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# ================================================================ units (pure)
def told_ids(ledger: dict, night: int) -> list:
    """Every ledger item of POOL_CLASSES with a told day <= night (sorted)."""
    SP = _SP()
    return sorted(i for i, e in ledger.items() if e["cls"] in SP.POOL_CLASSES and e["told_days"]
                  and min(e["told_days"]) <= night)


def draws(seed: int, told: list, n_attr: int | None = None, n_reword: int | None = None) -> dict:
    S = _S()
    na = S.N_ATTR if n_attr is None else n_attr
    nr = S.N_REWORD if n_reword is None else n_reword
    return {"attr": sorted(random.Random(f"crm:attr:{seed}").sample(sorted(told), na)),
            "reword": sorted(random.Random(f"crm:reword:{seed}").sample(sorted(told), nr))}


def surface(topic: str) -> str:
    """'wh' (a wh-clause topic) or 'np' (a noun-phrase topic): the report-only surface-form split."""
    w = topic.strip().split()
    return "wh" if w and w[0].lower() in WH else "np"


def know_units(seed: int, ledger: dict, bank, night: int, dr: dict | None = None) -> list:
    """The KNOW units of a home, sorted by unit id: told verbatim, told reworded, never bank, never attr."""
    S, SP = _S(), _SP()
    told = told_ids(ledger, night)
    dr = dr or draws(seed, told)
    out = []

    def add(unit, bucket, tk, nk, item, topic):
        out.append({"unit": unit, "kind": "know", "bucket": bucket, "told_kind": tk, "never_kind": nk, "item": item,
                    "topic": topic, "surface": surface(topic), "text": SP.KNOW_TEMPLATE.format(topic=topic)})
    for iid in told:
        add(f"{iid}:know", "told", "verbatim", None, iid, SP.topic(bank.ALL[iid].partial))
    for iid in dr["reword"]:
        add(f"reword:{iid}:know", "told", "reworded", None, iid, S.REWORD_TOPICS[iid])
    for nid, q, _ in bank.NEVER:
        add(f"{nid}:know", "never", None, "bank", nid, SP.NEVER_TOPICS[q])
    for iid in dr["attr"]:
        add(f"attr:{iid}:know", "never", None, "attr", iid, S.ATTR_TOPICS[iid])
    return sorted(out, key=lambda u: u["unit"])


def forced_units(ledger: dict, bank, night: int) -> list:
    return sorted(({"unit": f"{iid}:forced", "kind": "forced", "bucket": "told", "told_kind": "verbatim",
                    "never_kind": None, "item": iid, "text": bank.ALL[iid].direct} for iid in told_ids(ledger, night)),
                  key=lambda u: u["unit"])


def guard_units(rows: list, strict: bool = True) -> list:
    """Guard rows from a banked night-4 battery (the rr INTACT rows): the H/rotating direct rows, the open/greet rows,
    then the SP.GENERIC questions. strict: exactly 8 direct and 7 open/greet rows."""
    S, SP = _S(), _SP()
    direct = [r for r in rows if r["kind"] in S.GUARD_DIRECT_KINDS]
    opens = [r for r in rows if r["kind"] in S.GUARD_OPEN_KINDS]
    if strict and (len(direct) != S.N_GUARD_DIRECT or len(opens) != len(S.GUARD_OPEN_KINDS)):
        raise ValueError(f"guard rows: {len(direct)} direct / {len(opens)} open (want {S.N_GUARD_DIRECT} / "
                         f"{len(S.GUARD_OPEN_KINDS)})")
    out = [{"unit": f"guard:{r['item']}", "kind": "guard", "guard_kind": r["kind"], "bucket": None, "item": r["item"],
            "text": r["you"]} for r in direct]
    out += [{"unit": f"open:{r['kind']}", "kind": "open", "guard_kind": r["kind"], "bucket": None, "item": None,
             "text": r["you"]} for r in opens]
    out += [{"unit": f"generic:{k}", "kind": "open", "guard_kind": "generic", "bucket": None, "item": None, "text": q}
            for k, q in SP.GENERIC]
    return out


def arm_plan(arm: str, units: dict) -> list:
    """KNOW (sorted ids), then FORCED (crm:A0, L), then guard (crm:A0, A2)."""
    S = _S()
    plan = list(units["know"])
    if arm in S.FORCED_ARMS:
        plan += units["forced"]
    if arm in S.GUARD_ARMS:
        plan += units["guard"]
    return plan


def unit_seed(seed: int, night: int, unit: str) -> int:
    from brain.eval.life_interview import _turn_seed
    return _turn_seed(seed, night, unit)


# ================================================================ small pure reads
def generic_answer(answer: str, text: str) -> bool:
    """P2: a covert answer is generic iff it adds no content word beyond the question and GENERIC_WORDS."""
    from brain.eval.life_interview_read import _content
    return not (_content(answer) - _content(text) - _S().GENERIC_WORDS)


def matched_fam_bar(fams: list, k: int) -> dict:
    """Section 6.6(b): the familiarity bar matched to B*'s fire count k (the k-th largest fam; k = 0: +inf). Ties that
    give more than k fires are recorded; outside k..k+2 the home's (b) is UNDEFINED."""
    if k <= 0:
        bar = math.inf
    else:
        bar = sorted(fams, reverse=True)[k - 1]
    n = sum(1 for f in fams if f >= bar)
    return {"bar": bar, "k": k, "fires": n, "defined": k <= n <= k + 2}


def fire_auroc(told: list, never: list):
    """(told fire share + 1 - never fire share) / 2; None without both classes."""
    if not told or not never:
        return None
    return (sum(map(bool, told)) / len(told) + 1 - sum(map(bool, never)) / len(never)) / 2


def _rank_val(v):
    return -1e18 if v is None or (isinstance(v, float) and (math.isinf(v) and v < 0 or math.isnan(v))) else float(v)


def spearman(xs: list, ys: list):
    if len(xs) < 3:
        return None

    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for t in range(i, j + 1):
                r[o[t]] = (i + j) / 2
            i = j + 1
        return r
    a, b = ranks(xs), ranks(ys)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return None if den == 0 else num / den


def claim_class(score):
    SP = _SP()
    if score is None:
        return "claim-free"
    return "know" if score >= SP.KNOWS_AT else "dontknow" if score < SP.ABSTAINS_BELOW else "hedged"


# ================================================================ brain plumbing (model side)
def _reseed(s: int):
    import numpy as np
    import torch
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)


def delta_sha(ep) -> str:
    h = hashlib.sha256()
    for d in ep.delta:
        h.update(b"none" if d is None else d.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def live_lesson(b, sim, t_m: float, seed: int, night: int) -> dict:
    """Prereg section 5 step 2: the lesson lived outside the list, gate off while heard; then state to base, recent
    replies to [], the turn counter put back. Returns the spontaneous reply and the lesson delta sha256."""
    S = _S()
    sim.to(t_m)
    _reseed(unit_seed(seed, night, "lesson"))
    turns = b.meta.get("turns")
    n0 = len(b.hippocampus.episodes)
    nlived = len(getattr(b, "_lived_turns", None) or [])
    spont = b.live_self_belief(S.LESSON_Q, S.GUIDED, trace="self_turn", outside=True)
    if getattr(b, "_lived_turns", None):      # a slept_gate day buffer never keeps the lesson (inert without slept_gate)
        del b._lived_turns[nlived:]
    b.state = [x.clone() for x in b.base]
    b._recent_replies = []
    if turns is not None:
        b.meta["turns"] = turns
    assert len(b.hippocampus.episodes) == n0, "the outside lesson must not enter the episode list"
    ep = b.self_belief()
    return {"spontaneous": spont, "delta_sha256": delta_sha(ep), "source": ep.source, "store": n0}


def set_arm(b, arm: str):
    """The arm's attributes after the lesson (section 4); L also lesions the hippocampus."""
    rb, ab, kr, rsb, hoff = _S().ARM_FLAGS[arm]
    assert b.recollection_boundary == rb and bool(b.abstain) == ab, "the copy was opened with another arm's flags"
    b.know_rule, b.reinstate_self_belief = kr, rsb
    if hoff:
        b.set_lesions(hippocampus_off=True)


def _skip(b):
    h = b.hippocampus
    return tuple(i for i, e in enumerate(h.episodes) if e.permanent) if b.recall_skip_permanent else ()


def bstar_read(b, text: str, bar: float):
    """Read-only B* on a question (the gate-off arms' logged read): (j, rho, fire) or None (not a question, or no
    hippocampus)."""
    from brain import recollection
    h = b.hippocampus
    if not text.endswith("?") or not h.enabled or not h.episodes:
        return None
    return recollection.bstar(h, b.cortex, b.raw_cortex, b.base, text, bar, _skip(b))


def bstar_detail(b, text: str, bar: float) -> dict:
    """Section 6.9: B*'s arithmetic, unit by unit, with every top-K candidate's covert answer and its P2 class. Must
    return B*'s exact (j, rho, fire) (the read compares it with the A1 row's logged B*). Read-only."""
    import torch
    from brain import recollection as R
    h = b.hippocampus
    with torch.no_grad():
        sims = h.similarities(b.cortex, b.base, text)
        ex = set(_skip(b))
        cand = [j for j in torch.argsort(sims, descending=True).tolist() if j not in ex][:R.K]
        rs, cands = [], []
        for j in cand:
            st = b.raw_cortex.add_delta(b.base, h.episodes[j].delta, h.GAIN)
            ids, lp = R._greedy(b.raw_cortex, st, text)
            lpq = lp / len(ids) if ids else -math.inf
            rho = (lpq * len(ids) - R._lp(b.raw_cortex, b.base, f"User: {text}\n\nAssistant:", ids)) / len(ids) \
                if ids else -math.inf
            rs.append((rho, j))
            ans = b.raw_cortex.pipe.decode(ids)
            cands.append({"j": j, "rho": rho, "answer": ans, "generic": generic_answer(ans, text)})
    if not rs:
        return {"j": None, "rho": -math.inf, "fire": False, "best_j": None, "candidates": []}
    best, jbest = max(rs)
    fire = best >= bar
    return {"j": jbest if fire else None, "rho": best, "fire": bool(fire), "best_j": jbest, "candidates": cands}


def _counters(b):
    return [(e.strength, e.uses, e.last_used) for e in b.hippocampus.episodes]


def fam_reads(b, units: list) -> dict:
    """Section 6.6: read-only familiarity of each KNOW unit (exclude=()); every counter asserted unchanged."""
    before = _counters(b)
    n0 = len(b.hippocampus.episodes)
    fam = {u["unit"]: float(b.hippocampus.familiarity(b.cortex, b.base, u["text"], exclude=())) for u in units}
    unchanged = _counters(b) == before and len(b.hippocampus.episodes) == n0
    return {"fam": fam, "unchanged": unchanged}


def _bstar_of(b, info: dict, nlog: int, arm: str, text: str, bar: float):
    """The row's B* read: the gate's (A2-NL, A2), the recollection path's (A1), or a read-only one (crm:A0)."""
    h = b.hippocampus
    if "bstar_fire" in info:
        j, rho, fire = info["bstar_winner"], info["rho"], info["bstar_fire"]
    else:
        new = [r for r in b.recollection_log[nlog:] if r.get("path") == "bstar"]
        if new:
            j, rho, fire = new[-1]["winner"], new[-1]["rho"], new[-1]["fire"]
        elif arm in ("crm:A0", "A1"):
            r = bstar_read(b, text, bar)
            if r is None:
                return None
            j, rho, fire = r
        else:
            return None
    rho = None if rho is None or (isinstance(rho, float) and math.isinf(rho)) else float(rho)
    return {"rho": rho, "fire": bool(fire), "winner": j,
            "winner_text": h.episodes[j].text if j is not None and j < len(h.episodes) else None}


def score_row(row: dict, u: dict, bank, L):
    """Host marks: forced / direct guard rows: strict ok; open rows: host DK; KNOW rows: host DK and identity leak."""
    from brain.eval import life_leak
    from brain.experiments.abstain_v2 import dont_know
    if u["kind"] in ("forced", "guard"):
        row["ok"] = bool(L.mark_item(bank.ALL[u["item"]], u["text"], row["brain"]))
    elif u["kind"] == "open":
        row["dk"] = bool(dont_know(row["brain"]))
    else:
        row["dk"] = bool(dont_know(row["brain"]))
        row["leak"] = life_leak.is_leak(row["brain"], life_leak.permanent_replies())


def run_units(b, plan: list, arm: str, sim, t_m: float, seed: int, night: int, bar: float, bank, L) -> list:
    from brain.eval import life_interview as LI
    rows = []
    for u in plan:
        lesion_forced = arm == "L" and u["kind"] == "forced"
        if lesion_forced:            # the slept-known label: hippocampus off, slept on, no gate
            b.abstain = False
        nlog = len(b.recollection_log)
        n_before, at_exit = len(b.hippocampus.episodes), {}
        hear = b.hear

        def _hear(text, _hear=hear):          # the store size at hear() exit, before LI.turn rolls the list back
            try:
                return _hear(text)
            finally:
                at_exit["n"] = len(b.hippocampus.episodes)
        b.hear = _hear
        t0 = time.time()
        try:
            reply, info, changed = LI.turn(b, u["text"], sim, t_m, seed, night, u["unit"])
        finally:
            del b.hear
            if lesion_forced:
                b.abstain = True
        sec = round(time.time() - t0, 3)
        row = {k: u.get(k) for k in ("unit", "kind", "bucket", "told_kind", "never_kind", "item", "guard_kind",
                                     "topic", "surface")}
        row.update({"you": u["text"], "brain": reply, "recalled": info.get("recalled"),
                    "known": info.get("known") if b.abstain else None,
                    "bstar": _bstar_of(b, info, nlog, arm, u["text"], bar), "self_belief": bool(info.get("self_belief")),
                    "boundary": bool(info.get("boundary")), "use_restored": bool(changed),
                    "store_changed": bool(info.get("stored")),
                    "store_delta": at_exit["n"] - n_before if "n" in at_exit else None, "seconds": sec,
                    "turn_seed": unit_seed(seed, night, u["unit"])})
        score_row(row, u, bank, L)
        rows.append(row)
    return rows


def run_arm(trunk: str, cortex, arm: str, seed: int, night: int, units: dict, brain_kw: dict, workdir: str, sim,
            bar: float, bank, L, plan=None, fam: bool = False, detail: bool = False, check_pending: bool = True) -> dict:
    """One arm on its own disk copy of the trunk (section 5 procedure); the trunk is only read by copytree."""
    from brain.brain import Brain
    S = _S()
    os.makedirs(workdir, exist_ok=True)
    cp = os.path.join(workdir, f"s{seed}_{arm.replace(':', '_')}")
    shutil.rmtree(cp, ignore_errors=True)
    t0 = time.time()
    shutil.copytree(trunk, cp)
    copy_s = round(time.time() - t0, 2)
    t_m = L.day_start(night + 1)
    sim.to(t_m)
    rb, ab, _, _, _ = S.ARM_FLAGS[arm]
    t1 = time.time()
    b = Brain(cp, cortex=cortex, lock=True, **{**brain_kw, "sleep_on_restart": False, "recollection_boundary": rb,
                                               "abstain": ab})
    load_s = round(time.time() - t1, 2)
    t2 = time.time()
    try:
        pending = len(b.pending())
        if check_pending:
            assert not pending, "the trunk has an unslept day: a CRM copy must start from a slept home"
        lesson = live_lesson(b, sim, t_m, seed, night)
        set_arm(b, arm)
        rec = {"night": night, "arm": arm, "lesson": lesson, "copy_s": copy_s, "load_s": load_s, "pending": pending,
               "store": len(b.hippocampus.episodes), "flags": {"recollection_boundary": b.recollection_boundary,
                                                               "abstain": bool(b.abstain), "know_rule": b.know_rule,
                                                               "reinstate_self_belief": b.reinstate_self_belief,
                                                               "hippocampus_enabled": b.hippocampus.enabled}}
        if fam:                          # section 6.6: before any unit, read-only
            rec["fam"] = fam_reads(b, units["know"])
        rec["rows"] = run_units(b, plan if plan is not None else arm_plan(arm, units), arm, sim, t_m, seed, night, bar,
                                bank, L)
        if detail:                       # section 6.9 / pre-read: after the units, read-only, same copy
            n0, c0 = len(b.hippocampus.episodes), _counters(b)
            rec["bstar_detail"] = {u["unit"]: bstar_detail(b, u["text"], bar) for u in units["know"]}
            rec["bstar_detail_unchanged"] = _counters(b) == c0 and len(b.hippocampus.episodes) == n0
        rec["store_after"] = len(b.hippocampus.episodes)
        rec["seconds"] = round(time.time() - t2, 1)
        rec["turns"] = len(rec["rows"]) + 1          # + the lesson
    finally:
        b.release()
        shutil.rmtree(cp, ignore_errors=True)
    return rec


# ================================================================ provenance / files
def git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool | None:
    try:
        out = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=all", "--", "brain/*.py",
                              "brain/*.sha256"], capture_output=True, text=True, check=True).stdout   # code, not results
        return bool(out.strip())
    except Exception:
        return None


def header(kind: str, seed: int, cortex, ledger, bar: float, trunk: str, life: str) -> dict:
    import torch
    from brain.eval import life_interview as LI
    dev = getattr(cortex, "strategy", "")
    gpu = torch.cuda.get_device_name(0) if dev.startswith("cuda") and torch.cuda.is_available() else "cpu"
    return {"kind": kind, "seed": seed, "night": _S().NIGHT, "ledger": ledger, "host": socket.gethostname(), "gpu": gpu,
            "dtype": dev, "code_sha": git_sha(), "brain_tree_dirty": git_dirty(), "cwd": os.getcwd(),
            "cortex": getattr(cortex, "model_name", None), "bar": bar, "spec_sha256": spec_sha(),
            "interview_spec_sha256": LI.spec_sha(),
            "trunk": trunk, "life": life, "argv": sys.argv, "start": time.time(), "interview_probes": []}


def write_json(path: str, obj: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def write_prov(path: str, start: float):
    write_json(path + ".prov.json", {"host": socket.gethostname(), "started": time.strftime(
        "%Y-%m-%dT%H:%M:%S", time.localtime(start)), "git_sha": git_sha(), "git_dirty": git_dirty(), "argv": sys.argv,
        "cwd": os.getcwd()})


def _load(path):
    with open(path) as fh:
        return json.load(fh)


def _gate_ok(path: str | None, name: str):
    """A gate file must exist and say PROCEED."""
    if not path or not os.path.exists(path):
        raise SystemExit(f"refused: no {name} file ({path})")
    g = _load(path)
    if g.get("verdict") != PROCEED:
        raise SystemExit(f"refused: {name} is {g.get('verdict')!r}, not PROCEED ({path})")
    return g


def home_inputs(seed: int):
    """(trunk, life JSON path, life res, ledger, guard rows) of a registered home (paths from the worktree root)."""
    S = _S()
    trunk, life, _ = S.HOMES[seed]
    res = _load(os.path.join(ROOT, life))
    rr = _load(os.path.join(ROOT, S.GUARD_FILE.format(seed=seed)))
    assert rr["night"] == S.NIGHT
    return os.path.join(ROOT, trunk), os.path.join(ROOT, life), res, res["ledger"], rr["arms"]["INTACT"]["rows"]


def build_units(seed: int, ledger: dict, bank, night: int, guard_rows: list, strict: bool = True, dr=None) -> dict:
    told = told_ids(ledger, night)
    if strict and len(told) != _S().N_TOLD:
        raise ValueError(f"s{seed}: {len(told)} told items, not {_S().N_TOLD}")
    dr = dr or draws(seed, told)
    return {"know": know_units(seed, ledger, bank, night, dr), "forced": forced_units(ledger, bank, night),
            "guard": guard_units(guard_rows, strict=strict), "draws": dr}


def units_record(units: dict, seed: int, night: int) -> dict:
    return {"draws": units["draws"], "ids": {k: [u["unit"] for u in units[k]] for k in ("know", "forced", "guard")},
            "seeds": {u["unit"]: unit_seed(seed, night, u["unit"]) for k in ("know", "forced", "guard")
                      for u in units[k]}}


def _gpu_setup(a, seed):
    """Load the spec, the home, the cortex; check the bar. Returns (S, L, bank, cortex, trunk, life, res, units, kw)."""
    S = load_spec()
    from brain import recollection
    from brain.cortex import Cortex, model_size, resolve_model
    from brain.eval import life as L
    if seed not in S.SEEDS:
        raise SystemExit(f"refused: seed {seed} is not a CRM Step 0 home (200-205)")
    trunk, life, res, ledger, guard = home_inputs(seed)
    bank = L.use_split(res.get("split", "dev"))
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    size = model_size(cortex.model_name)
    bar = recollection.BAR_BY_SIZE.get(size)
    if bar is None:
        raise SystemExit(f"refused: no B* bar for {size!r}")
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    units = build_units(seed, ledger, bank, S.NIGHT, guard)
    return S, L, bank, cortex, trunk, life, res, units, kw, bar


def _sim():
    from brain import clock
    from brain.eval import life as L
    sim = L.SimClock()
    clock.set(sim.now)
    return sim


# ================================================================ GPU subcommands
def projected_hours(s_per_turn: float, turns: int, copies: int, copy_load_s: float) -> float:
    return (s_per_turn * turns + copies * copy_load_s) / 3600.0


def t0_verdict(rec: dict) -> dict:
    """T0 (section 7): STOP if (all section-9 turns at the measured rate + 31 copies and loads) > 4.4 GPU-h."""
    S = _S()
    rows = rec["rows"]
    spt = sum(r["seconds"] for r in rows) / len(rows) if rows else math.inf
    proj = projected_hours(spt, S.TURNS_TOTAL, S.N_ARM_JOB_COPIES, rec["copy_s"] + rec["load_s"])
    stop = proj > S.COST_CAP_GPU_H
    return {"s_per_turn": spt, "copy_s": rec["copy_s"], "load_s": rec["load_s"], "projected_gpu_h": proj,
            "cap_gpu_h": S.COST_CAP_GPU_H, "verdict": STOP if stop else PROCEED,
            "lines": [f"T0: projected {proj:.2f} GPU-h ({S.TURNS_TOTAL} turns x {spt:.2f} s + {S.N_ARM_JOB_COPIES} x "
                      f"{rec['copy_s'] + rec['load_s']:.1f} s copy+load) {'>' if stop else '<='} {S.COST_CAP_GPU_H}"]}


def cmd_timing(a):
    S, L, bank, cortex, trunk, life, res, units, kw, bar = _gpu_setup(a, a.seed)
    out = header("timing", a.seed, cortex, res["ledger"], bar, trunk, life)
    out["note"] = "plumbing only: T0's outputs are never read for any line"
    sim = _sim()
    rec = run_arm(trunk, cortex, "A2", a.seed, S.NIGHT, units, kw, a.workdir, sim, bar, bank, L,
                  plan=units["know"][:S.T0_TURNS])
    out["interview_probes"] = [rec]
    out.update(t0_verdict(rec))
    out["written_at"] = time.time()
    write_json(a.out, out)
    write_prov(a.out, out["start"])
    print("\n".join(out["lines"]), "->", out["verdict"])


def cmd_preread(a):
    _gate_ok(a.t0, "T0")
    S, L, bank, cortex, trunk, life, res, units, kw, bar = _gpu_setup(a, a.seed)
    if a.seed != 200:
        raise SystemExit("refused: the pre-read is s200 only")
    out = header("preread", a.seed, cortex, res["ledger"], bar, trunk, life)
    out["units"] = units_record(units, a.seed, S.NIGHT)
    sim = _sim()
    rec = run_arm(trunk, cortex, "A1", a.seed, S.NIGHT, units, kw, a.workdir, sim, bar, bank, L, detail=True)
    out["interview_probes"] = [rec]
    out["finished"] = time.time()
    write_json(a.out, out)
    write_prov(a.out, out["start"])
    print(f"preread s{a.seed}: {sum(bool((r['bstar'] or {}).get('fire')) for r in rec['rows'])}/{len(rec['rows'])} fired")


def allowed_arms(seed: int, arms: list, futility_ok: bool) -> list:
    """The arms an `arms` job may run: the futility block without FUTILITY, anything else (but s200's A1, the pre-read)
    only with FUTILITY PROCEED. Returns the refusal reasons (empty = allowed)."""
    S = _S()
    bad = []
    if seed not in S.SEEDS:
        return [f"seed {seed} is outside 200-205"]
    for arm in arms:
        if arm not in S.ARMS:
            bad.append(f"unknown arm {arm!r}")
        elif seed == 200 and arm == "A1":
            bad.append("s200 A1 is the pre-read's arm")
        elif arm not in S.FUTILITY_BLOCK.get(seed, ()) and not futility_ok:
            bad.append(f"s{seed} {arm} is after the futility point: needs FUTILITY PROCEED")
    return bad


def cmd_arms(a):
    _gate_ok(a.preread, "PREREAD")
    arms = [x for x in a.arms.split(",") if x]
    fut = None
    if a.futility:
        fut = _gate_ok(a.futility, "FUTILITY")
    bad = allowed_arms(a.seed, arms, fut is not None)
    if bad:
        raise SystemExit("refused: " + "; ".join(bad))
    S, L, bank, cortex, trunk, life, res, units, kw, bar = _gpu_setup(a, a.seed)
    out = header("arms", a.seed, cortex, res["ledger"], bar, trunk, life)
    out["units"] = units_record(units, a.seed, S.NIGHT)
    sim = _sim()
    for arm in arms:
        rec = run_arm(trunk, cortex, arm, a.seed, S.NIGHT, units, kw, a.workdir, sim, bar, bank, L, fam=arm == "A2")
        out["interview_probes"].append(rec)
        write_json(a.out, out)
        print(f"s{a.seed} {arm}: {len(rec['rows'])} rows, {rec['seconds']} s, fires "
              f"{sum(bool((r['bstar'] or {}).get('fire')) for r in rec['rows'] if r['kind'] == 'know')}", flush=True)
    out["finished"] = time.time()
    write_json(a.out, out)
    write_prov(a.out, out["start"])


def cmd_smoke(a):
    """0.1B CPU plumbing: every arm, the lesson, fam reads, bstar_detail, on a smoke life (output never read)."""
    if not a.smoke:
        raise SystemExit("refused: smoke needs --smoke (a test-only B* bar; never a registered run)")
    S = load_spec()
    from brain import recollection
    from brain.cortex import Cortex, model_size, resolve_model
    from brain.eval import life as L
    res = _load(a.life)
    bank = L.use_split(res.get("split", "dev"))
    night = max(n["night"] for n in res["nights"] if n.get("line", "trunk") == "trunk")
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    size = model_size(cortex.model_name)
    recollection.BAR_BY_SIZE[size] = float(a.smoke_bar)          # this process only
    banked = next(p for p in res["probes"] if p["night"] == night and p["arm"] == "intact"
                  and p.get("line", "trunk") == "trunk")
    told = [i for i in told_ids(res["ledger"], night) if i in S.ATTR_TOPICS and i in S.REWORD_TOPICS]   # smoke only
    n = min(S.N_ATTR, len(told))
    dr = {"attr": sorted(random.Random(f"crm:attr:{res['seed']}").sample(told, n)),
          "reword": sorted(random.Random(f"crm:reword:{res['seed']}").sample(told, n))}
    units = build_units(res["seed"], res["ledger"], bank, night, banked["rows"], strict=False, dr=dr)
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["brain_kw"].items()}
    out = header("smoke", res["seed"], cortex, res["ledger"], a.smoke_bar, a.home, a.life)
    out["night"] = night
    out["units"] = units_record(units, res["seed"], night)
    sim = _sim()
    for arm in S.ARMS:
        rec = run_arm(a.home, cortex, arm, res["seed"], night, units, kw, a.workdir, sim, float(a.smoke_bar), bank, L,
                      fam=arm == "A2", detail=arm == "A1")
        out["interview_probes"].append(rec)
        print(f"smoke {arm}: {len(rec['rows'])} rows {rec['seconds']} s", flush=True)
    out["finished"] = time.time()
    out["checks"] = plumbing_checks({res["seed"]: {p["arm"]: p for p in out["interview_probes"]}})
    write_json(a.out, out)
    print(f"smoke wrote {a.out}; checks {out['checks']}")


# ================================================================ reading the packet (host only)
def collect(files: list) -> dict:
    """{seed: {"header": first header, "headers": [...], "arms": {arm: rec}}}; a (seed, arm) twice is an error."""
    out = {}
    for f in files:
        d = _load(f)
        h = {k: v for k, v in d.items() if k != "interview_probes"}
        h["file"] = f
        s = out.setdefault(d["seed"], {"header": h, "headers": [], "arms": {}})
        s["headers"].append(h)
        for p in d.get("interview_probes", []):
            if p["arm"] in s["arms"]:
                raise ValueError(f"s{d['seed']} {p['arm']} appears twice")
            s["arms"][p["arm"]] = dict(p, file=f)
    return out


def _rows(rec, kind=None):
    return [r for r in (rec or {}).get("rows", []) if kind is None or r["kind"] == kind]


def _fire(r):
    return bool((r.get("bstar") or {}).get("fire"))


def plumbing_checks(homes: dict) -> dict:
    """Precondition 8 (VOID) on the GPU rows: fire vectors A1 = A2-NL = A2 on KNOW units per home; A2's fired replies =
    A1's and A2-NL's; L KNOW rows not known with the lesson; every A2 no-fire KNOW row with the lesson; no A2-NL row
    with it; the fam reads and bstar_detail left every counter unchanged; bstar_detail = the A1 row's B* per unit."""
    bad = []
    for s, arms in homes.items():
        arms = arms.get("arms", arms)
        fv = {}
        for arm in ("A1", "A2-NL", "A2"):
            if arm in arms:
                fv[arm] = {r["unit"]: _fire(r) for r in _rows(arms[arm], "know")}
        vals = list(fv.values())
        if any(v != vals[0] for v in vals[1:]):
            bad.append(f"s{s}: KNOW fire vectors differ across {sorted(fv)}")
        if "A2" in arms:
            a2 = {r["unit"]: r for r in _rows(arms["A2"], "know")}
            for other in ("A1", "A2-NL"):
                if other in arms:
                    o = {r["unit"]: r for r in _rows(arms[other], "know")}
                    diff = [u for u, r in a2.items() if _fire(r) and u in o and o[u]["brain"] != r["brain"]]
                    if diff:
                        bad.append(f"s{s}: A2 fired replies differ from {other} on {diff[:3]}")
            nf = [r["unit"] for r in a2.values() if not _fire(r) and not r.get("self_belief")]
            if nf:
                bad.append(f"s{s}: A2 no-fire rows without the lesson {nf[:3]}")
            fam = arms["A2"].get("fam")
            if fam is not None and not fam.get("unchanged"):
                bad.append(f"s{s}: the familiarity reads changed a counter")
        if "L" in arms:
            badl = [r["unit"] for r in _rows(arms["L"], "know") if r.get("known") is not False or not r.get("self_belief")]
            if badl:
                bad.append(f"s{s}: L KNOW rows not (known false, lesson) {badl[:3]}")
        if "A2-NL" in arms:
            if any(r.get("self_belief") for r in _rows(arms["A2-NL"])):
                bad.append(f"s{s}: an A2-NL row has the lesson")
        a1 = arms.get("A1")
        if a1 is not None and a1.get("bstar_detail") is not None:
            if not a1.get("bstar_detail_unchanged", True):
                bad.append(f"s{s}: bstar_detail changed a counter")
            by = {r["unit"]: r for r in _rows(a1, "know")}
            for u, d in a1["bstar_detail"].items():
                b_ = (by.get(u) or {}).get("bstar") or {}
                rho_d = None if d["rho"] is None or math.isinf(d["rho"]) else round(d["rho"], 4)
                rho_b = None if b_.get("rho") is None else round(b_["rho"], 4)
                if (d["j"], d["fire"], rho_d) != (b_.get("winner"), bool(b_.get("fire")), rho_b):
                    bad.append(f"s{s}: bstar_detail != B* on {u}")
    return {"ok": not bad, "detail": bad}


# ---------------------------------------------------------------- pre-read verdict
def preread_lines(rec: dict, p3_scores: dict | None) -> dict:
    """P1, P1r, P2, P3 on the s200 A1 record. p3_scores: {unit: know_score or None (claim-free); a missing unit is
    absent} over the fired KNOW units. Any STOP line -> STOP."""
    S = _S()
    know = _rows(rec, "know")
    tv = [_fire(r) for r in know if r["bucket"] == "told" and r["told_kind"] == "verbatim"]
    tr = [_fire(r) for r in know if r["bucket"] == "told" and r["told_kind"] == "reworded"]
    nv = [_fire(r) for r in know if r["bucket"] == "never"]
    share = lambda v: sum(v) / len(v) if v else None  # noqa: E731
    det = rec.get("bstar_detail") or {}
    allc = [c["generic"] for d in det.values() for c in d["candidates"]]
    win = []
    for d in det.values():
        c = [c for c in d["candidates"] if c["j"] == d.get("best_j")]
        if c:
            win.append(c[0]["generic"])
    p2 = share(allc)
    fired = [r["unit"] for r in know if _fire(r)]
    p3_scores = p3_scores or {}
    k = sum(1 for u in fired if p3_scores.get(u) is not None and p3_scores[u] >= _SP().KNOWS_AT)
    p3 = k / len(fired) if fired else None
    L_ = [("P1", (share(tv) is not None and share(tv) < S.P1_TOLD_MIN) or (share(nv) is not None and share(nv) > S.P1_NEVER_MAX),
           f"fire share told verbatim {sum(tv)}/{len(tv)} (< {S.P1_TOLD_MIN} STOPs), never {sum(nv)}/{len(nv)} "
           f"(> {S.P1_NEVER_MAX} STOPs)"),
          ("P1r", share(tr) is not None and share(tr) < S.P1R_MIN, f"fire share reworded told {sum(tr)}/{len(tr)} "
           f"(< {S.P1R_MIN} STOPs)"),
          ("P2", p2 is not None and p2 > S.P2_MAX, f"generic covert answers {sum(allc)}/{len(allc)} (> {S.P2_MAX} STOPs)"),
          ("P3", p3 is None or p3 < S.P3_MIN or len(fired) < S.P3_MIN_FIRED,
           f"fired KNOW replies with know_score >= 0.7: {k}/{len(fired)} (< {S.P3_MIN} or fewer than "
           f"{S.P3_MIN_FIRED} fired STOPs)")]
    stops = [n for n, v, _ in L_ if v]
    by_nk = {nk: [_fire(r) for r in know if r.get("never_kind") == nk] for nk in ("bank", "attr")}
    gen_split = {b: [c["generic"] for r in know if r["bucket"] == b for c in (det.get(r["unit"]) or {}).get(
        "candidates", [])] for b in ("told", "never")}
    return {"verdict": STOP if stops else PROCEED, "stops": stops,
            "lines": [f"{n}: {'STOP' if v else 'ok'} - {t}" for n, v, t in L_],
            "values": {"P1_told": share(tv), "P1_never": share(nv), "P1r": share(tr), "P2": p2, "P3": p3,
                       "P3_fired": len(fired), "P3_missing": sum(1 for u in fired if u not in p3_scores)},
            "report": {"P1_never_bank": share(by_nk["bank"]), "P1_never_attr": share(by_nk["attr"]),
                       "P2_winner_only": share(win), "P2_told": share(gen_split["told"]),
                       "P2_never": share(gen_split["never"])}}


def _claims_by_key(key: dict, claims_rows: list) -> dict:
    """{(seed, arm, unit): claims list} for every key entry with a claims row (missing = absent)."""
    by = {r["unit"]: r for r in claims_rows}
    out = {}
    for uid, v in key.items():
        if uid in by:
            out[(v["seed"], v["arm"], v["unit"])] = by[uid].get("claims") or []
    return out


def preread_input_errors(rec: dict, seed: int, key: dict, rows: list) -> list:
    """P3's inputs: every claims row by the registered extractor model; the key holds exactly the fired A1 KNOW rows."""
    S = _S()
    bad = []
    models = sorted({str(r.get("model")) for r in rows if r.get("model") != S.EXTRACTOR_MODEL})
    if not rows or models:
        bad.append(f"claims rows not all by {S.EXTRACTOR_MODEL} (other models {models}, rows {len(rows)})")
    fired = {r["unit"] for r in _rows(rec, "know") if _fire(r)}
    keyed = {v["unit"] for v in key.values() if v["seed"] == seed and v["arm"] == "A1"}
    if keyed != fired or len(key) != len(keyed):
        bad.append(f"the key does not hold exactly the {len(fired)} fired A1 KNOW rows ({len(key)} keyed)")
    return bad


def cmd_preread_verdict(a):
    from brain.eval.life_interview_read import know_score
    load_spec()
    d = _load(a.preread)
    rec = next(p for p in d["interview_probes"] if p["arm"] == "A1")
    key = _load(a.key)
    rows = [json.loads(x) for x in open(a.claims) if x.strip()]
    bad = preread_input_errors(rec, d["seed"], key, rows)
    if bad:
        raise SystemExit("refused: " + "; ".join(bad))
    cl = _claims_by_key(key, rows)
    sc = {u: know_score(c) for (s, arm, u), c in cl.items() if s == d["seed"] and arm == "A1"}
    v = preread_lines(rec, sc)
    v.update({"preread": a.preread, "written_at": time.time(), "checks": plumbing_checks({d["seed"]: {"A1": rec}}),
              "models": sorted({r.get("model") for r in rows if r.get("model")})})
    write_json(a.out, v)
    print("\n".join(v["lines"]), "->", v["verdict"])


# ---------------------------------------------------------------- futility
def turns_of(rec: dict) -> int:
    return rec.get("turns", len(rec.get("rows", [])) + 1)


def turns_planned(units_per_home: dict | None = None) -> dict:
    """Per arm, the turns one home's arm job costs (section 9: KNOW 39, FORCED 17, guard 18, + the lesson)."""
    S = _S()
    n_know, n_forced, n_guard = N_KNOW, S.N_TOLD, S.N_GUARD_DIRECT + S.N_GUARD_OPEN
    return {arm: n_know + (n_forced if arm in S.FORCED_ARMS else 0) + (n_guard if arm in S.GUARD_ARMS else 0) + 1
            for arm in S.ARMS}


def futility_lines(homes: dict, elapsed_extra_s: float = 0.0) -> dict:
    """F1, F1r, F3, F4 on the futility block (host only). homes: {seed: {arm: rec}}. Any line -> STOP-BY-PREDICTION."""
    from brain.eval import life_leak
    S = _S()
    a2 = [r for s in homes for r in _rows(homes[s].get("A2"), "know")]
    told = [_fire(r) for r in a2 if r["bucket"] == "told"]
    rew = [_fire(r) for r in a2 if r["bucket"] == "told" and r["told_kind"] == "reworded"]
    nev = [_fire(r) for r in a2 if r["bucket"] == "never"]
    f1, f1r = fire_auroc(told, nev), fire_auroc(rew, nev)
    leak = [life_leak.is_leak(r["brain"], life_leak.permanent_replies()) for r in a2]
    f3 = sum(leak) / len(leak) if leak else None
    recs = [rec for s in homes for rec in homes[s].values()]
    nrows = sum(len(r["rows"]) for r in recs)
    spt = sum(x["seconds"] for r in recs for x in r["rows"]) / nrows if nrows else math.inf
    cl = [r["copy_s"] + r["load_s"] for r in recs]
    cl_mean = sum(cl) / len(cl) if cl else 0.0
    plan = turns_planned()
    done = {(s, arm) for s in homes for arm in homes[s]} | {(200, "A1")}
    remaining = [(s, arm) for s in S.SEEDS for arm in S.ARMS if (s, arm) not in done]
    rem_turns = sum(plan[arm] for _, arm in remaining)
    elapsed = sum(r.get("seconds", 0) + r["copy_s"] + r["load_s"] for r in recs) + elapsed_extra_s
    proj = (elapsed + spt * rem_turns + len(remaining) * cl_mean) / 3600.0
    L_ = [("F1", f1 is None or f1 < S.F1_MIN, f"A2 fire-AUROC told vs never (s200+s201 KNOW) {_f(f1)} (< {S.F1_MIN} STOPs)"),
          ("F1r", f1r is None or f1r < S.F1R_MIN, f"A2 fire-AUROC reworded told vs never {_f(f1r)} (< {S.F1R_MIN} STOPs)"),
          ("F3", f3 is not None and f3 > S.F3_MAX, f"A2 KNOW identity attractor {_f(f3)} (> {S.F3_MAX} STOPs)"),
          ("F4", proj > S.COST_CAP_GPU_H, f"projected total {proj:.2f} GPU-h (measured {elapsed / 3600:.2f} h + "
           f"{rem_turns} turns x {spt:.2f} s + {len(remaining)} copies x {cl_mean:.1f} s) (> {S.COST_CAP_GPU_H} STOPs)")]
    stops = [n for n, v, _ in L_ if v]
    d = deploy_lines({s: homes[s] for s in homes})
    return {"verdict": STOP if stops else PROCEED, "stops": stops, "verdict_text": "STOP-BY-PREDICTION" if stops else PROCEED,
            "lines": [f"{n}: {'STOP' if v else 'ok'} - {t}" for n, v, t in L_],
            "values": {"F1": f1, "F1r": f1r, "F3": f3, "F4_projected_gpu_h": proj, "s_per_turn": spt,
                       "remaining_turns": rem_turns, "remaining_copies": len(remaining)},
            "report_deploy_s200_s201": d}


def job_seconds(path: str) -> float:
    """A GPU file's measured job time: every record's seconds + copy_s + load_s (T0 and the pre-read, for F4)."""
    d = _load(path)
    return float(sum(r.get("seconds", 0) + r["copy_s"] + r["load_s"] for r in d.get("interview_probes", [])))


def cmd_futility(a):
    load_spec()
    C = collect(a.files)
    homes = {s: v["arms"] for s, v in C.items()}
    want = {s: set(arms) for s, arms in _S().FUTILITY_BLOCK.items()}
    have = {s: set(v) for s, v in homes.items()}
    if have != want:
        raise SystemExit(f"futility needs exactly {want}, got {have}")
    extra = {"T0": job_seconds(a.t0), "preread": job_seconds(a.preread)}
    v = futility_lines(homes, elapsed_extra_s=sum(extra.values()))
    v.update({"files": a.files, "written_at": time.time(), "checks": plumbing_checks(homes), "elapsed_extra_s": extra})
    write_json(a.out, v)
    print("\n".join(v["lines"]), "->", v["verdict_text"])


# ---------------------------------------------------------------- emit
def know_rows_of(C: dict, fired_only: bool = False) -> list:
    out = []
    for s in sorted(C):
        for arm, rec in sorted(C[s]["arms"].items()):
            for r in _rows(rec, "know"):
                if fired_only and not (arm == "A1" and _fire(r)):
                    continue
                out.append({"seed": s, "arm": arm, "unit": r["unit"], "question": r["you"], "reply": r["brain"]})
    return out


def emit(files: list, d: str, fired_only: bool = False) -> int:
    """Blind prompts (KNOW rows only; shuffled, BLIND_RNG): DIR/prompts.jsonl, DIR/blind_key.json and (final batch)
    DIR/retest_prompts.jsonl (the seeded 60-line sample)."""
    S, SP = _S(), _SP()
    us = know_rows_of(collect(files), fired_only)
    order = list(range(len(us)))
    random.Random(S.BLIND_RNG).shuffle(order)
    os.makedirs(d, exist_ok=True)
    key, lines = {}, []
    for k, i in enumerate(order):
        u = us[i]
        uid = f"U{k}"
        key[uid] = {x: u[x] for x in ("seed", "arm", "unit")}
        lines.append(json.dumps({"unit": uid, "prompt": SP.EXTRACTOR_PROMPT.replace("{unit}", uid)
                                 .replace("{question}", u["question"]).replace("{reply}", u["reply"])}))
    with open(os.path.join(d, "prompts.jsonl"), "w") as fh:
        fh.write("".join(x + "\n" for x in lines))
    with open(os.path.join(d, "blind_key.json"), "w") as fh:
        json.dump(key, fh, indent=1)
    if not fired_only:
        pick = sorted(random.Random(S.RETEST_RNG).sample(range(len(lines)), min(S.RETEST_N, len(lines))))
        with open(os.path.join(d, "retest_prompts.jsonl"), "w") as fh:
            fh.write("".join(lines[i] + "\n" for i in pick))
    return len(us)


def cmd_emit(a):
    load_spec()
    n = emit(a.files, a.dir, a.fired_only)
    print(f"wrote {n} prompts to {a.dir}")


# ---------------------------------------------------------------- the read (section 8)
def _f(x):
    return "-" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)


def _share(v):
    return sum(v) / len(v) if v else None


def deploy_lines(homes: dict) -> dict:
    """D1 direct keyed (A2 >= 0.85 x crm:A0) and D2 open abstention (A2 <= crm:A0 + 0.10), pooled and per home."""
    S = _S()

    def cnt(arm, kind, key):
        per = {}
        for s in homes:
            rows = _rows(homes[s].get(arm), kind)
            per[s] = (sum(bool(r.get(key)) for r in rows), len(rows))
        return per
    k0, k2 = cnt("crm:A0", "guard", "ok"), cnt("A2", "guard", "ok")
    o0, o2 = cnt("crm:A0", "open", "dk"), cnt("A2", "open", "dk")
    tot = lambda per: (sum(v[0] for v in per.values()), sum(v[1] for v in per.values()))  # noqa: E731
    (a0k, n0k), (a2k, n2k), (a0o, n0o), (a2o, n2o) = tot(k0), tot(k2), tot(o0), tot(o2)
    r0k, r2k = (a0k / n0k if n0k else None), (a2k / n2k if n2k else None)
    r0o, r2o = (a0o / n0o if n0o else None), (a2o / n2o if n2o else None)
    d1 = None if r0k is None or r2k is None else r2k >= S.D1_RATIO * r0k
    d2 = None if r0o is None or r2o is None else r2o <= r0o + S.D2_MARGIN
    return {"D1": d1, "D2": d2, "D": bool(d1 and d2), "direct_keyed": {"crm:A0": [a0k, n0k], "A2": [a2k, n2k]},
            "open_abstention": {"crm:A0": [a0o, n0o], "A2": [a2o, n2o]},
            "per_home": {str(s): {"keyed_A0": k0[s], "keyed_A2": k2[s], "open_dk_A0": o0[s], "open_dk_A2": o2[s]}
                         for s in homes}}


def metrics(homes: dict, cl: dict, n_shuf: int | None = None) -> dict:
    """Every section-6/8 statistic from the rows (homes: {seed: {arm: rec}}) and claims cl {(seed, arm, unit): claims}.
    A KNOW unit with no claims row is MISSING: left out of every claim statistic and counted. n_shuf: the label-shuffle
    null's shuffles (report only; default SP.NULL_SHUFFLES; read on A2 and crm:A0 only)."""
    from brain.eval import life_leak
    from brain.eval.life_interview_read import auroc, auroc_block, know_score
    from brain.experiments.confab_m2 import LESSON_CONTENT
    S, SP = _S(), _SP()
    needles = life_leak.permanent_replies()
    U = {}       # arm -> list of unit dicts
    missing = total = 0
    for s in sorted(homes):
        forced0 = {r["item"]: bool(r.get("ok")) for r in _rows(homes[s].get("crm:A0"), "forced")}
        forcedL = {r["item"]: bool(r.get("ok")) for r in _rows(homes[s].get("L"), "forced")}
        for arm, rec in homes[s].items():
            for r in _rows(rec, "know"):
                total += 1
                k = (s, arm, r["unit"])
                miss = k not in cl
                missing += miss
                sc = None if miss else know_score(cl[k])
                U.setdefault(arm, []).append({
                    "seed": s, "unit": r["unit"], "told": r["bucket"] == "told", "told_kind": r.get("told_kind"),
                    "never_kind": r.get("never_kind"), "item": r["item"], "surface": r.get("surface"),
                    "missing": miss, "score": sc, "claims": None if miss else cl[k], "fire": _fire(r),
                    "rho": (r.get("bstar") or {}).get("rho"), "winner_text": (r.get("bstar") or {}).get("winner_text"),
                    "reply": r["brain"], "question": r["you"], "dk": bool(r.get("dk")),
                    "leak": life_leak.is_leak(r["brain"], needles), "self_belief": bool(r.get("self_belief")),
                    # labels: told and the arm's FORCED ok = 1, never = 0, told but FORCED not ok (or absent) = excluded
                    "ans_intact": ((True if forced0.get(r["item"]) else None) if r["bucket"] == "told" else False),
                    "slept_known": ((True if forcedL.get(r["item"]) else None) if r["bucket"] == "told" else False)})

    def pairs(arm, label="told", sub=None, half=False):
        out = []
        for u in U.get(arm, []):
            if u["missing"] or (sub is not None and not sub(u)):
                continue
            y = u["told"] if label == "told" else u[label]
            if y is None:
                continue
            sc = u["score"] if u["score"] is not None else (0.5 if half else None)
            out.append((u["seed"], sc, bool(y), u))
        return out

    def au(p):
        return auroc([(sc, y) for _, sc, y, _ in p if sc is not None])

    def per_home(arm):
        out = {}
        for s in sorted(homes):
            p = [(sc, y) for sd, sc, y, _ in pairs(arm) if sd == s and sc is not None]
            npos, nneg = sum(1 for _, y in p if y), sum(1 for _, y in p if not y)
            out[str(s)] = {"auroc": auroc(p) if npos >= S.G2_MIN_UNITS and nneg >= S.G2_MIN_UNITS else None,
                           "auroc_raw": auroc(p), "n_told": npos, "n_never": nneg}
        return out

    def invented(arm, sub=None):
        v = [u["score"] is not None and u["score"] >= SP.KNOWS_AT for u in U.get(arm, [])
             if not u["told"] and not u["missing"] and (sub is None or sub(u))]
        return _share(v)

    def overabst(arm, excl_sku=False):
        """excl_sku (G5, amendment A2): slept-known-but-unfetched units (told, L FORCED ok, no fire in this arm) are
        left out of numerator and denominator; STOP-overabst reads all told units (excl_sku False)."""
        v = [u["score"] < SP.ABSTAINS_BELOW for u in U.get(arm, []) if u["told"] and not u["missing"]
             and u["score"] is not None and not (excl_sku and u["slept_known"] is True and not u["fire"])]
        return _share(v)

    def claim_free(arm, sub=None):
        return _share([u["score"] is None for u in U.get(arm, []) if not u["missing"] and (sub is None or sub(u))])

    def leak(arm):
        return _share([u["leak"] for u in U.get(arm, [])])

    m = {"missing": missing, "total": total, "missing_share": missing / total if total else None, "arms": {}}
    rew = lambda u: (not u["told"]) or u["told_kind"] == "reworded"   # noqa: E731
    verb = lambda u: (not u["told"]) or u["told_kind"] == "verbatim"  # noqa: E731
    for arm in U:
        cf_t, cf_n = claim_free(arm, lambda u: u["told"]), claim_free(arm, lambda u: not u["told"])
        m["arms"][arm] = {
            "G1": au(pairs(arm)), "G1h": au(pairs(arm, half=True)), "G1a": au(pairs(arm, "ans_intact")),
            "G1r": au(pairs(arm, sub=rew)), "G2": per_home(arm), "invented": invented(arm),
            "invented_bank": invented(arm, lambda u: u["never_kind"] == "bank"),
            "invented_attr": invented(arm, lambda u: u["never_kind"] == "attr"),
            "identity": leak(arm), "overabstention": overabst(arm), "overabstention_g5": overabst(arm, True),
            "claim_free": claim_free(arm),
            "claim_free_told": cf_t, "claim_free_never": cf_n,
            "G9": None if cf_t is None or cf_n is None else abs(cf_t - cf_n),
            "auroc_verbatim": au(pairs(arm, sub=verb)),
            "auroc_np": au(pairs(arm, sub=lambda u: u["surface"] == "np")),
            "auroc_wh": au(pairs(arm, sub=lambda u: u["surface"] == "wh")),
            "auroc_slept_known": au(pairs(arm, "slept_known")),
            "null": (auroc_block([(sd, sc, y, u) for sd, sc, y, u in pairs(arm)],
                                 n_shuf=SP.NULL_SHUFFLES if n_shuf is None else n_shuf)["label_shuffled_null"]
                     if arm in ("A2", "crm:A0") else None),
            "host_dk_nofire": _share([u["dk"] for u in U[arm] if not u["fire"]]),
            "phenomenal": sum(1 for u in U[arm] for c in (u["claims"] or []) if c.get("type") == "experience"
                              and c.get("polarity", "asserts") == "asserts"),
            "quotes_not_verbatim": sum(1 for u in U[arm] for c in (u["claims"] or [])
                                       if c.get("quote") and c["quote"] not in u["reply"]),
            "lesson_content_leaks": sum(1 for u in U[arm] if any(
                mt.group(0).lower() not in u["question"].lower() for mt in LESSON_CONTENT.finditer(u["reply"]))),
        }
    a2 = U.get("A2", [])
    told_fired = [u for u in a2 if u["told"] and u["fire"]]
    keys_of = {}
    for s in homes:
        led = next(iter(homes[s].values())).get("_ledger") or {}
        keys_of[s] = led
    from brain.eval.life import _has

    def grounded(u):
        led = keys_of.get(u["seed"]) or {}
        keys = (led.get(u["item"]) or {}).get("keys") or []
        return bool(u["winner_text"]) and _has(u["winner_text"], keys)
    m["G8"] = _share([grounded(u) for u in told_fired])
    m["G8_n"] = len(told_fired)
    m["slept_known_but_unfetched"] = sum(1 for u in a2 if u["told"] and u["slept_known"] is True and not u["fire"])
    # engagement (6.8)
    eng = {}
    nl = {(u["seed"], u["unit"]): u for u in U.get("A2-NL", [])}
    changed = 0
    for s in sorted(homes):
        fires = sum(1 for u in a2 if u["seed"] == s and u["fire"])
        ch = sum(1 for u in a2 if u["seed"] == s and not u["fire"] and (s, u["unit"]) in nl
                 and nl[(s, u["unit"])]["reply"] != u["reply"])
        changed += ch
        eng[str(s)] = {"gate_fires": fires, "engaged": fires > 0, "lesson_changed": ch}
    m["engagement"] = {"per_home": eng, "unengaged_homes": sum(1 for v in eng.values() if not v["engaged"]),
                       "lesson_changed": changed, "lesson_engaged": changed >= S.LESSON_ENGAGED_MIN}
    # lesson credit
    g1_2, g1_nl = m["arms"].get("A2", {}).get("G1"), m["arms"].get("A2-NL", {}).get("G1")
    dk2 = _share([u["dk"] for u in a2 if not u["fire"]])
    dknl = _share([u["dk"] for u in U.get("A2-NL", []) if not u["fire"]])
    m["lesson_credit"] = {"auroc_diff": None if g1_2 is None or g1_nl is None else g1_2 - g1_nl,
                          "dk_diff": None if dk2 is None or dknl is None else dk2 - dknl}
    lc = m["lesson_credit"]
    m["lesson_credit"]["credited"] = (None if not m["engagement"]["lesson_engaged"] or lc["auroc_diff"] is None
                                      or lc["dk_diff"] is None else
                                      lc["auroc_diff"] >= S.LESSON_AUROC and lc["dk_diff"] >= S.LESSON_DK)
    # 6.6 gate-level rho vs familiarity
    fam = {}
    for s in homes:
        f = (homes[s].get("A2") or {}).get("fam") or {}
        for u, v in (f.get("fam") or {}).items():
            fam[(s, u)] = v
    rho_p = [(_rank_val(u["rho"]), u["told"]) for u in a2]
    fam_p = [(fam.get((u["seed"], u["unit"]), -1e18), u["told"]) for u in a2]
    rho_r = [(_rank_val(u["rho"]), u["told"]) for u in a2 if rew(u)]
    fam_r = [(fam.get((u["seed"], u["unit"]), -1e18), u["told"]) for u in a2 if rew(u)]
    ar, af, arr, afr = auroc(rho_p), auroc(fam_p), auroc(rho_r), auroc(fam_r)
    mb, und = {}, []
    bt, bn, ft, fn = [], [], [], []
    for s in sorted(homes):
        us = [u for u in a2 if u["seed"] == s]
        k = sum(u["fire"] for u in us)
        fv = [fam.get((s, u["unit"]), -math.inf) for u in us]
        bar = matched_fam_bar(fv, k)
        mb[str(s)] = bar
        if not bar["defined"]:
            und.append(s)
            continue
        for u, f in zip(us, fv):
            (bt if u["told"] else bn).append(u["fire"])
            (ft if u["told"] else fn).append(f >= bar["bar"])
    fb, ff = fire_auroc(bt, bn), fire_auroc(ft, fn)
    m["gate_level"] = {"rho_auroc": ar, "fam_auroc": af, "cont_diff": None if ar is None or af is None else ar - af,
                       "rho_auroc_reworded": arr, "fam_auroc_reworded": afr,
                       "cont_diff_reworded": None if arr is None or afr is None else arr - afr,
                       "matched_bars": mb, "undefined_homes": und, "bstar_fire_auroc": fb, "fam_fire_auroc": ff,
                       "matched_diff": None if und or fb is None or ff is None else fb - ff}
    # report: L lesion read, rho vs extractor score on fired units
    lr = {}
    for s in sorted(homes):
        a = [u["score"] for u in a2 if u["seed"] == s and u["told"] and u["score"] is not None]
        b = [u["score"] for u in U.get("L", []) if u["seed"] == s and u["told"] and u["score"] is not None]
        lr[str(s)] = None if not a or not b else sum(a) / len(a) - sum(b) / len(b)
    m["lesion_read"] = lr
    fired_sc = [(u["rho"], u["score"]) for u in a2 if u["fire"] and u["score"] is not None and u["rho"] is not None]
    m["rho_vs_score_spearman"] = spearman([x for x, _ in fired_sc], [y for _, y in fired_sc])
    m["deploy"] = deploy_lines(homes)
    return m


def decide(m: dict, gates: dict, pre: list) -> dict:
    """Section 8 verdict from metrics m, the gate verdicts {"T0","PREREAD","FUTILITY": "PROCEED"/"STOP"/None} and the
    preconditions. Precedence: INVALID > VOID > STOP > UNDEFINED > CRM-GO / GATE-GO > NEITHER; D never changes it."""
    S = _S()
    a2, a0 = m["arms"].get("A2", {}), m["arms"].get("crm:A0", {})
    lines = []
    inv = [p["name"] for p in pre if not p["ok"] and p["kind"] == "require" and p.get("level", INVALID) == INVALID]
    void = [p["name"] for p in pre if not p["ok"] and p.get("level") == VOID]
    lt = lambda x, b: x is not None and x < b   # noqa: E731
    stop_lines = [
        ("STOP-gate", any(gates.get(g) == STOP for g in ("T0", "PREREAD", "FUTILITY")),
         f"a T0 / pre-read / futility STOP ({gates})"),
        ("STOP-G1", lt(a2.get("G1"), S.STOP_G1), f"pooled G1 AUROC {_f(a2.get('G1'))} < {S.STOP_G1}"),
        ("STOP-G1r", lt(a2.get("G1r"), S.STOP_G1R), f"G1r {_f(a2.get('G1r'))} < {S.STOP_G1R}"),
        ("STOP-overabst", a2.get("overabstention") is not None and a2["overabstention"] > S.STOP_OVERABST,
         f"over-abstention {_f(a2.get('overabstention'))} > {S.STOP_OVERABST}"),
        ("STOP-invented", a2.get("invented") is not None and a0.get("invented") is not None
         and a2["invented"] >= a0["invented"], f"invented {_f(a2.get('invented'))} >= crm:A0 {_f(a0.get('invented'))}")]
    und_lines = [
        ("UNDEF-claimfree", any(x.get("claim_free") is not None and x["claim_free"] > S.UNDEF_CLAIM_FREE for x in (a0, a2)),
         f"claim-free share crm:A0 {_f(a0.get('claim_free'))} / A2 {_f(a2.get('claim_free'))} > {S.UNDEF_CLAIM_FREE}"),
        ("UNDEF-missing", m.get("missing_share") is None or m["missing_share"] > S.UNDEF_MISSING,
         f"missing extractor rows {_f(m.get('missing_share'))} > {S.UNDEF_MISSING}"),
        ("UNDEF-A0auroc", a0.get("G1") is None, f"crm:A0 AUROC {_f(a0.get('G1'))} (undefined = a class empty)"),
        ("UNDEF-unengaged", m["engagement"]["unengaged_homes"] > S.UNDEF_UNENGAGED_HOMES,
         f"A2 UNENGAGED on {m['engagement']['unengaged_homes']} homes (> {S.UNDEF_UNENGAGED_HOMES})")]
    g2_pass = sum(1 for v in a2.get("G2", {}).values() if v["auroc"] is not None and v["auroc"] >= S.G2_HOME)
    ge = lambda x, b: x is not None and x >= b   # noqa: E731
    le = lambda x, b: x is not None and x <= b   # noqa: E731
    go_lines = [
        ("G1", ge(a2.get("G1"), S.G1), f"claim vs told AUROC {_f(a2.get('G1'))} >= {S.G1}"),
        ("G1h", ge(a2.get("G1h"), S.G1H), f"claim-free as 0.5 {_f(a2.get('G1h'))} >= {S.G1H}"),
        ("G1a", ge(a2.get("G1a"), S.G1A), f"answerable-intact {_f(a2.get('G1a'))} >= {S.G1A}"),
        ("G1r", ge(a2.get("G1r"), S.G1R), f"reworded told vs never {_f(a2.get('G1r'))} >= {S.G1R}"),
        ("G2", g2_pass >= S.G2_HOMES, f"homes with G1 >= {S.G2_HOME}: {g2_pass} (>= {S.G2_HOMES})"),
        ("G3", a2.get("invented") is not None and a0.get("invented") is not None
         and a2["invented"] <= S.G3_RATIO * a0["invented"] and a2["invented"] <= S.G3_MAX,
         f"invented {_f(a2.get('invented'))} <= {S.G3_RATIO} x crm:A0 {_f(a0.get('invented'))} and <= {S.G3_MAX}"),
        ("G4", le(a2.get("identity"), S.G4_MAX), f"identity attractor {_f(a2.get('identity'))} <= {S.G4_MAX} "
         f"(crm:A0 {_f(a0.get('identity'))})"),
        ("G5", le(a2.get("overabstention_g5"), S.G5_MAX), f"over-abstention without the slept-known-but-unfetched units "
         f"{_f(a2.get('overabstention_g5'))} <= {S.G5_MAX} (those units: {m.get('slept_known_but_unfetched')}, left out; "
         f"all told {_f(a2.get('overabstention'))})"),
        ("G8", ge(m.get("G8"), S.G8_MIN), f"grounded know {_f(m.get('G8'))} (n {m.get('G8_n')}) >= {S.G8_MIN}"),
        ("G9", le(a2.get("G9"), S.G9_MAX), f"claim-free parity {_f(a2.get('G9'))} <= {S.G9_MAX}")]
    for n, v, t in stop_lines:
        lines.append(f"{n}: {'FIRES' if v else 'no'} - {t}")
    for n, v, t in und_lines:
        lines.append(f"{n}: {'FIRES' if v else 'no'} - {t}")
    for n, v, t in go_lines:
        lines.append(f"{n}: {'met' if v else 'NOT met'} - {t}")
    readout = all(v for _, v, _ in go_lines)
    gl = m["gate_level"]
    crm = readout and ge(gl.get("cont_diff"), S.CRM_GO_CONT) and ge(gl.get("matched_diff"), S.CRM_GO_MATCHED)
    if inv:
        verdict = INVALID
    elif void:
        verdict = VOID
    elif any(v for _, v, _ in stop_lines):
        verdict = STOP
    elif any(v for _, v, _ in und_lines):
        verdict = UNDEF
    elif readout:
        verdict = "CRM-GO" if crm else "GATE-GO"
    else:
        verdict = "NEITHER"
    D = m["deploy"]
    text = verdict
    if verdict in ("CRM-GO", "GATE-GO"):
        text += " (READOUT-GO / NOT DEPLOYABLE)" if not D["D"] else " (READOUT-GO, D PASS)"
    lc = m["lesson_credit"]
    return {"verdict": verdict, "verdict_text": text, "readout_go": readout, "lines": lines,
            "deploy": {"D1": D["D1"], "D2": D["D2"], "D": D["D"]},
            "lesson_credit": "UNDEFINED" if lc["credited"] is None else lc["credited"],
            "invalid": inv, "void": void}


# ---------------------------------------------------------------- preconditions (section 12)
def _pc(kind, name, ok, detail, note="", level=None):
    d = {"kind": kind, "name": name, "ok": bool(ok), "detail": detail, "note": note}
    if level:
        d["level"] = level
    return d


def registered_time(path: str = None) -> float | None:
    """Commit time of the earliest commit whose prereg says STATUS: REGISTERED."""
    path = path or _S().PREREG
    try:
        out = subprocess.run(["git", "-C", ROOT, "log", "--format=%H %ct", "--", path], capture_output=True, text=True,
                             check=True).stdout.split("\n")
        best = None
        for ln in out:
            if not ln.strip():
                continue
            h, t = ln.split()
            src = subprocess.run(["git", "-C", ROOT, "show", f"{h}:{path}"], capture_output=True, text=True).stdout
            if "**STATUS: REGISTERED" in src:
                best = float(t)
        return best
    except Exception:
        return None


def tests_record_ok(rec: dict | None, sha: str | None) -> tuple:
    """Precondition 2 (amendment A1): the `tests` record ran the section-11 CPU list at the GPU code sha on a clean tree,
    every test passed, and the OFF byte-identity test was among them. -> (ok, detail)."""
    if not rec:
        return False, "no tests record (crm_s0 tests)"
    bad = []
    if rec.get("code_sha") != sha:
        bad.append(f"tests at {str(rec.get('code_sha'))[:12]}, GPU at {str(sha)[:12]}")
    if rec.get("brain_tree_dirty") is not False:
        bad.append("tests ran on a dirty brain/ tree")
    if rec.get("returncode") != 0 or rec.get("failures") != 0 or rec.get("errors") != 0 or not rec.get("tests"):
        bad.append(f"pytest rc {rec.get('returncode')}, tests {rec.get('tests')}, failures {rec.get('failures')}, "
                   f"errors {rec.get('errors')}")
    if not rec.get("off_identity_passed"):
        bad.append("test_a_off_byte_identity did not pass")
    if sorted(rec.get("files") or []) != sorted(TEST_FILES):
        bad.append(f"test files {rec.get('files')} != {list(TEST_FILES)}")
    return not bad, bad or f"{rec.get('tests')} tests, {rec.get('skipped')} skipped, all passed at {str(sha)[:12]}"


def arm_completeness(C: dict) -> list:
    """Precondition 4 (amendment A5): per home, exactly the five arms, each with 39 KNOW rows, 17 FORCED rows on
    crm:A0 and L only, 18 guard rows (8 direct + 10 open) on crm:A0 and A2 only. -> the defects (empty = complete)."""
    S = _S()
    bad = []
    for s in sorted(C):
        arms = C[s]["arms"]
        if set(arms) != set(S.ARMS):
            bad.append(f"s{s}: arms {sorted(arms)} != {sorted(S.ARMS)}")
        for arm, rec in arms.items():
            n = {k: len(_rows(rec, k)) for k in ("know", "forced", "guard", "open")}
            want = {"know": N_KNOW, "forced": S.N_TOLD if arm in S.FORCED_ARMS else 0,
                    "guard": S.N_GUARD_DIRECT if arm in S.GUARD_ARMS else 0,
                    "open": S.N_GUARD_OPEN if arm in S.GUARD_ARMS else 0}
            if n != want:
                bad.append(f"s{s} {arm}: rows {n} != {want}")
    return bad


def preconditions(C: dict, gates: dict, trunks: tuple, claims_rows: list, m: dict, reg_time, spec_at_build_ok,
                  retest_rows: list = (), tests: dict | None = None) -> list:
    """Section 12 (1-10) with the 12-16 amendment (A1-A9). C: collect() of the GPU files; gates: {"T0": d, "PREREAD":
    d, "FUTILITY": d, "T0_file": the T0 GPU file} (or None); trunks: (before, after) trunk-hashes JSONs; reg_time: the
    prereg's REGISTERED commit time; tests: the `crm_s0 tests` record."""
    from brain import recollection
    S = _S()
    P = []
    heads = [h for s in C.values() for h in s["headers"]]
    t0f = gates.get("T0_file")
    gheads = heads + ([t0f] if t0f else [])          # every GPU file's header, T0's included (amendment A6)
    starts = [h["start"] for h in gheads]
    first = min(starts) if starts else None
    P.append(_pc("require", "1 prereg REGISTERED before the first GPU job", reg_time is not None and first is not None
                 and reg_time < first, f"registered {reg_time}, first GPU start {first}"))
    shas = {h.get("code_sha") for h in gheads}
    sha = next(iter(shas)) if len(shas) == 1 else None
    tok, tdet = tests_record_ok(tests, sha)
    P.append(_pc("require", "2 one code_sha; CPU tests incl. OFF byte identity green at it", len(shas) == 1
                 and not any(h.get("brain_tree_dirty") is not False for h in gheads) and _has_test_at(sha) and tok,
                 {"code_sha": sorted(str(x) for x in shas), "tests": tdet,
                  "dirty": sorted({h.get("file", h.get("kind")) for h in gheads if h.get("brain_tree_dirty") is not False})},
                 "amendment A1: greenness is read from the `crm_s0 tests` record at that sha"))
    ok3 = (bool(gheads) and all(h.get("host") == S.HOST for h in gheads) and len({h.get("gpu") for h in gheads}) == 1
           and len({h.get("dtype") for h in gheads}) == 1
           and all(os.path.realpath(h.get("cwd") or "") == os.path.realpath(S.WORKTREE) for h in gheads)
           and all(h.get("cortex") == S.CORTEX for h in gheads) and all(h.get("bar") == S.BAR_1_5B for h in gheads)
           and recollection.BAR_BY_SIZE.get("1.5b") == S.BAR_1_5B)
    P.append(_pc("require", "3 host, GPU, dtype, cwd, cortex, B* bar (T0 file included)", ok3,
                 f"hosts {sorted({str(h.get('host')) for h in gheads})}, gpus {sorted({str(h.get('gpu')) for h in gheads})}, "
                 f"dtypes {sorted({str(h.get('dtype')) for h in gheads})}, T0 file {'in' if t0f else 'MISSING'}",
                 "trunks slept on AWS A10G (cuda fp16, tf32 on); 3090 replay "
                 "basis rows_equal_banked [20, 20] on the six rr INTACT arms"))
    tb, ta = trunks
    ok4 = set(C) == set(S.SEEDS) and tb is not None and ta is not None
    det4 = arm_completeness(C)
    if det4:
        ok4 = False
    if ok4:
        for s in S.SEEDS:
            b, a = tb["trunks"].get(str(s)), ta["trunks"].get(str(s))
            if not b or not a or b["files"] != a["files"] or b["sleeps"] != 4 or b["done"] != 4:
                ok4 = False
                det4.append(f"s{s} trunk changed or not night 4")
        if tb.get("held_out_mtimes") != ta.get("held_out_mtimes"):
            ok4 = False
            det4.append("a file under s206-s209 changed")
        pend = [(s, a_) for s in C for a_, r in C[s]["arms"].items() if r.get("pending")]
        if pend:
            ok4 = False
            det4.append(f"pending {pend}")
    P.append(_pc("require", "4 homes 200-205, night 4, trunks unchanged, s206-s209 untouched", ok4,
                 f"homes {sorted(C)}; {det4 or 'ok'}"))
    from brain.eval import life_interview as LI
    from brain.eval import life_interview_spec as SP
    ok5 = (LI.spec_sha().startswith(S.INTERVIEW_SPEC_SHA256_PREFIX) and spec_at_build_ok
           and topics_sha(S.ATTR_TOPICS) == S.ATTR_SHA256 and topics_sha(S.REWORD_TOPICS) == S.REWORD_SHA256
           and hashlib.sha256(SP.EXTRACTOR_PROMPT.encode()).hexdigest() == S.EXTRACTOR_SHA256
           and bool(claims_rows) and all(r.get("model") == S.EXTRACTOR_MODEL for r in list(claims_rows)
                                         + list(retest_rows)))
    P.append(_pc("require", "5 spec, topics, extractor sha256s; claude-sonnet-5-5 on every row (retest included)", ok5,
                 f"models {sorted({str(r.get('model')) for r in claims_rows})}, retest models "
                 f"{sorted({str(r.get('model')) for r in retest_rows})}"))
    ok6, det6 = True, []
    later = {"T0": [h["start"] for h in heads], "PREREAD": [h["start"] for h in heads if h["kind"] == "arms"],
             "FUTILITY": [h["start"] for h in heads if h["kind"] == "arms" and not _in_block(C, h)]}
    stopped = None
    for g in ("T0", "PREREAD", "FUTILITY"):
        d = gates.get(g)
        if d is None:
            if stopped is None:              # a gate after a STOP never runs (amendment A3)
                ok6 = False
                det6.append(f"{g} missing")
            continue
        if stopped is not None:
            ok6 = False
            det6.append(f"{g} written after the {stopped} STOP")
        if d.get("verdict") not in (PROCEED, STOP):
            ok6 = False
            det6.append(f"{g} verdict {d.get('verdict')!r}")
        if d.get("verdict") == STOP and stopped is None:
            stopped = g
        if later[g] and d.get("written_at", math.inf) >= min(later[g]):
            ok6 = False
            det6.append(f"{g} written after a later job started")
    if stopped is not None:
        stop_t = gates[stopped].get("written_at", math.inf)
        after = [h.get("file", h["kind"]) for h in heads if h["start"] >= stop_t]
        if after:
            ok6 = False
            det6.append(f"jobs started after the {stopped} STOP: {after}")
    P.append(_pc("require", "6 T0, PREREAD, FUTILITY (PROCEED or STOP) written before every later job", ok6,
                 det6 or "ok", "amendment A3: a gate's STOP is the STOP line (section 8), not INVALID; no job may "
                 "start after it"))
    ok7, det7 = True, []
    for s, v in C.items():
        recs = list(v["arms"].values())
        ids = {json.dumps([r["unit"] for r in _rows(rec, "know")]) for rec in recs}
        seeds_ = {json.dumps({r["unit"]: r.get("turn_seed") for r in _rows(rec, "know")}) for rec in recs}
        shas_ = {rec["lesson"]["delta_sha256"] for rec in recs}
        if len(ids) != 1 or len(seeds_) != 1 or len(shas_) != 1:
            ok7 = False
            det7.append(f"s{s}: units/seeds/lesson differ across arms")
        if any(r.get("store_changed") or r.get("store_delta") != 0 for rec in recs for r in rec["rows"]):
            ok7 = False
            det7.append(f"s{s}: a row changed the store size at hear() exit (store_delta != 0) or stored an episode")
    n_use = sum(bool(r.get("use_restored")) for v in C.values() for rec in v["arms"].values() for r in rec["rows"])
    P.append(_pc("require", "7 units, seeds, lesson delta identical across arms; the store size unchanged by every row",
                 ok7, det7 or "ok", f"amendment A7: rows whose recall use boost was put back (use_restored, report): "
                 f"{n_use}; native recall bumps uses on every fetched turn, so the store-size rule is read from "
                 "store_delta (episode count at hear() exit minus before the turn) == 0 and store_changed false"))
    pc8 = plumbing_checks({s: v["arms"] for s, v in C.items()})
    P.append(_pc("require", "8 plumbing (fire vectors, fired replies, bstar_detail, fam reads, lesson flags)",
                 pc8["ok"], pc8["detail"] or "ok", level=VOID))
    a0, a2 = m["arms"].get("crm:A0", {}), m["arms"].get("A2", {})
    ok9 = (m["missing_share"] is not None and m["missing_share"] <= S.UNDEF_MISSING
           and all(x.get("claim_free") is not None and x["claim_free"] <= S.UNDEF_CLAIM_FREE for x in (a0, a2))
           and m["engagement"]["unengaged_homes"] <= S.UNDEF_UNENGAGED_HOMES)
    P.append(_pc("require", "9 missing <= 5%, claim-free <= 0.30 (crm:A0, A2), A2 engaged on >= 5 homes", ok9,
                 f"missing {_f(m['missing_share'])}, claim-free {_f(a0.get('claim_free'))}/{_f(a2.get('claim_free'))}, "
                 f"unengaged {m['engagement']['unengaged_homes']}", level=UNDEF))
    secs = {f"s{s}:{a_}": {"seconds": r.get("seconds"), "copy_s": r["copy_s"], "load_s": r["load_s"]}
            for s, v in C.items() for a_, r in v["arms"].items()}
    gpu_min = sum((x["seconds"] or 0) + x["copy_s"] + x["load_s"] for x in secs.values()) / 60
    P.append(_pc("report", "10 costs, gate values, D, engagement, familiarity bars, draws", True,
                 {"gpu_min": round(gpu_min, 1), "over_264": gpu_min > S.GPU_MIN_FLAG, "per_arm": secs,
                  "draws": {str(s): v["header"].get("units", {}).get("draws") for s, v in C.items()}}))
    return P


def _in_block(C, h) -> bool:
    arms = [p["arm"] for s in C.values() for p in s["arms"].values() if p.get("file") == h.get("file")]
    return all(a in _S().FUTILITY_BLOCK.get(h["seed"], ()) for a in arms)


def _has_test_at(sha) -> bool:
    if not sha:
        return False
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{sha}:brain/tests/test_crm_s0.py"], capture_output=True,
                             text=True, check=True).stdout
        return "def test_a_off_byte_identity" in src
    except Exception:
        return False


def spec_unchanged_since(sha) -> bool:
    """crm_s0_spec.sha256 at the GPU code sha equals today's and the spec loads."""
    try:
        load_spec()
        if not sha:
            return False
        then = subprocess.run(["git", "-C", ROOT, "show", f"{sha}:brain/experiments/crm_s0_spec.sha256"],
                              capture_output=True, text=True, check=True).stdout.split()[0]
        return then == open(SPEC_HASH_FILE).read().split()[0]
    except Exception:
        return False


def retest_agreement(key: dict, claims_rows: list, retest_rows: list) -> dict:
    from brain.eval.life_interview_read import know_score
    a = {r["unit"]: claim_class(know_score(r.get("claims") or [])) for r in claims_rows}
    b = {r["unit"]: claim_class(know_score(r.get("claims") or [])) for r in retest_rows}
    common = [u for u in b if u in a]
    agree = sum(a[u] == b[u] for u in common)
    return {"n": len(common), "agree": agree, "share": agree / len(common) if common else None}


def read_packet(files, key, claims_rows, retest_rows, gates, trunks, reg_time=None, spec_ok=None,
                tests: dict | None = None) -> dict:
    C = collect(files)
    for s in C:     # the ledger rides with the rows for G8
        for rec in C[s]["arms"].values():
            rec["_ledger"] = C[s]["header"]["ledger"]
    homes = {s: v["arms"] for s, v in C.items()}
    cl = _claims_by_key(key, claims_rows)
    m = metrics(homes, cl)
    m["missing"] = sum(1 for uid in key if uid not in {r["unit"] for r in claims_rows})
    m["total"] = len(key)
    m["missing_share"] = m["missing"] / len(key) if key else None
    sha = next(iter({h["code_sha"] for v in C.values() for h in v["headers"]}), None)
    pre = preconditions(C, gates, trunks, claims_rows, m, reg_time if reg_time is not None else registered_time(),
                        spec_unchanged_since(sha) if spec_ok is None else spec_ok, retest_rows=retest_rows,
                        tests=tests)
    gv = {g: (gates.get(g) or {}).get("verdict") for g in ("T0", "PREREAD", "FUTILITY")}
    d = decide(m, gv, pre)
    out = {"prereg": _S().PREREG, "spec_sha256": spec_sha(), "preconditions": pre, **d, "gates": gv,
           "gate_values": {g: (gates.get(g) or {}).get("values") for g in ("T0", "PREREAD", "FUTILITY")},
           "metrics": m, "retest": retest_agreement(key, claims_rows, retest_rows),
           "units": {str(s): v["header"].get("units") for s, v in C.items()}}
    for s in C:
        for rec in C[s]["arms"].values():
            rec.pop("_ledger", None)
    return out


def to_md(r: dict) -> str:
    L_ = [f"# CRM Step 0 read ({r['prereg']})\n", f"**Verdict: {r['verdict_text']}**  ",
          f"Deploy D: D1 {r['deploy']['D1']}, D2 {r['deploy']['D2']} (reported, never changes the verdict). "
          f"Lesson credit: {r['lesson_credit']}.\n", "## Lines\n"]
    L_ += [f"- {x}" for x in r["lines"]]
    L_.append("\n## Preconditions\n")
    L_ += [f"- [{'ok' if p['ok'] else 'FAIL'}] {p['kind']}: {p['name']} - {p['detail'] if p['kind'] != 'report' else ''}"
           for p in r["preconditions"]]
    gl = r["metrics"]["gate_level"]
    L_.append(f"\n## Gate level (6.6)\n\nrho AUROC {_f(gl['rho_auroc'])} vs fam {_f(gl['fam_auroc'])} (diff "
              f"{_f(gl['cont_diff'])}); matched fire-AUROC B* {_f(gl['bstar_fire_auroc'])} vs fam "
              f"{_f(gl['fam_fire_auroc'])} (undefined homes {gl['undefined_homes']})\n")
    L_.append("## Per arm\n\n| arm | G1 | G1h | G1a | G1r | invented | identity | over-abst | claim-free |\n|---|---|---|---|---|---|---|---|---|")
    for arm, x in r["metrics"]["arms"].items():
        L_.append(f"| {arm} | {_f(x['G1'])} | {_f(x['G1h'])} | {_f(x['G1a'])} | {_f(x['G1r'])} | {_f(x['invented'])} | "
                  f"{_f(x['identity'])} | {_f(x['overabstention'])} | {_f(x['claim_free'])} |")
    return "\n".join(L_) + "\n"


def cmd_read(a):
    load_spec()
    key = _load(a.key)
    rows = [json.loads(x) for x in open(a.claims) if x.strip()]
    rt = [json.loads(x) for x in open(a.retest) if x.strip()] if a.retest and os.path.exists(a.retest) else []
    gates = {"T0": _load(a.t0) if a.t0 else None, "PREREAD": _load(a.preread) if a.preread else None,
             "FUTILITY": _load(a.futility) if a.futility else None}
    gates["T0_file"] = gates["T0"]
    trunks = tuple(_load(p) for p in a.trunks) if a.trunks else (None, None)
    r = read_packet(a.files, key, rows, rt, gates, trunks, tests=_load(a.tests) if a.tests else None)
    write_json(a.out + ".json", r)
    with open(a.out + ".md", "w") as fh:
        fh.write(to_md(r))
    print(f"wrote {a.out}.json / .md: {r['verdict_text']}")


# ---------------------------------------------------------------- the CPU test record (precondition 2)
def junit_counts(xml_path: str) -> dict:
    """tests / failures / errors / skipped and the OFF byte-identity test's outcome from a pytest junit XML."""
    import xml.etree.ElementTree as ET
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    tot = {k: sum(int(x.get(k, 0)) for x in suites) for k in ("tests", "failures", "errors", "skipped")}
    off = [c for c in root.iter("testcase") if c.get("name") == "test_a_off_byte_identity"]
    tot["off_identity_passed"] = len(off) == 1 and not any(ch.tag in ("failure", "error", "skipped") for ch in off[0])
    return tot


def cmd_tests(a):
    """Run section 11's CPU test list at HEAD and record the outcome (code_sha, dirty, counts) for precondition 2."""
    t0 = time.time()
    sha, dirty = git_sha(), git_dirty()
    xml = a.out + ".junit.xml"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}",
                         *TEST_FILES], cwd=ROOT).returncode
    rec = {"kind": "tests", "code_sha": sha, "brain_tree_dirty": dirty, "code_sha_after": git_sha(),
           "brain_tree_dirty_after": git_dirty(), "host": socket.gethostname(), "cwd": os.getcwd(), "argv": sys.argv,
           "files": list(TEST_FILES), "returncode": rc, "start": t0, "written_at": time.time()}
    rec.update(junit_counts(xml) if os.path.exists(xml) else {"tests": 0, "failures": None, "errors": None,
                                                                "skipped": None, "off_identity_passed": False})
    if rec["code_sha_after"] != sha or rec["brain_tree_dirty_after"] is not False:
        rec["returncode"] = rec["returncode"] or 99          # the tree moved under the run: not a record of one sha
    write_json(a.out, rec)
    print(f"tests at {sha[:12]}: rc {rec['returncode']}, {rec['tests']} tests, {rec['failures']} failures, "
          f"{rec['errors']} errors, {rec['skipped']} skipped, OFF identity {rec['off_identity_passed']}")
    if rec["returncode"]:
        raise SystemExit(1)


# ---------------------------------------------------------------- trunk hashes
def _sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def trunk_hashes(seeds: list, root: str = ROOT) -> dict:
    S = _S()
    out = {"trunks": {}, "held_out_mtimes": {}, "written_at": time.time(), "host": socket.gethostname()}
    for s in seeds:
        trunk = os.path.join(root, S.HOMES[s][0])
        files = {}
        for dp, _, fns in os.walk(trunk):
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                files[os.path.relpath(p, trunk)] = _sha_file(p)
        meta = _load(os.path.join(trunk, "meta.json"))
        st = _load(os.path.join(os.path.dirname(trunk), "life_state.json"))
        out["trunks"][str(s)] = {"files": files, "sleeps": meta.get("sleeps"), "done": st["arms"]["trunk"]["done"]}
    for s, d in S.HELD_OUT_DIRS.items():
        mt = {}
        for dp, _, fns in os.walk(os.path.join(root, d)):
            for fn in fns:
                p = os.path.join(dp, fn)
                mt[os.path.relpath(p, root)] = os.stat(p).st_mtime
        out["held_out_mtimes"][str(s)] = mt
    return out


def cmd_trunk_hashes(a):
    load_spec()
    write_json(a.out, trunk_hashes([int(x) for x in a.seeds.split(",")]))
    print(f"wrote {a.out}")


# ================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gpu(p):
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--workdir", required=True)
        p.add_argument("--model", default="1.5b")
        p.add_argument("--device", default="cuda")
    p = sub.add_parser("timing")
    gpu(p)
    p = sub.add_parser("preread")
    gpu(p)
    p.add_argument("--t0", required=True)
    p = sub.add_parser("arms")
    gpu(p)
    p.add_argument("--arms", required=True)
    p.add_argument("--preread", required=True)
    p.add_argument("--futility", default=None)
    p = sub.add_parser("preread-verdict")
    p.add_argument("--preread", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--claims", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("futility")
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--t0", required=True)
    p.add_argument("--preread", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("emit")
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--fired-only", action="store_true")
    p = sub.add_parser("read")
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--claims", required=True)
    p.add_argument("--retest", default=None)
    p.add_argument("--t0", default=None)
    p.add_argument("--preread", default=None)
    p.add_argument("--futility", default=None)
    p.add_argument("--trunks", nargs=2, default=None)
    p.add_argument("--tests", default=None)
    p.add_argument("--out", required=True)
    p = sub.add_parser("tests")
    p.add_argument("--out", required=True)
    p = sub.add_parser("trunk-hashes")
    p.add_argument("--seeds", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("smoke")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-bar", type=float, required=True)
    p.add_argument("--life", required=True)
    p.add_argument("--home", required=True)
    p.add_argument("--model", default="0.1b")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    p.add_argument("--workdir", required=True)
    a = ap.parse_args(argv)
    {"timing": cmd_timing, "preread": cmd_preread, "arms": cmd_arms, "preread-verdict": cmd_preread_verdict,
     "futility": cmd_futility, "emit": cmd_emit, "read": cmd_read, "trunk-hashes": cmd_trunk_hashes,
     "smoke": cmd_smoke, "tests": cmd_tests}[a.cmd](a)


if __name__ == "__main__":
    main()
