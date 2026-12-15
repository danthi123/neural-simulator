# Capability: Episodic recall
# Record: brain/research/2026-12-15-sbl-0b-prereg.md (SBL Step 0b, registered before any held-out run); harness, bars
#   and licence controls reused from brain/research/2026-12-13-hil-0b-prereg.md (brain/experiments/hil_0b.py)
# Expected-fail: plausible (prereg: the dev effect may be a threshold fit; K2 = fewer fires on held-out homes, or
#   carry-over on fired rows as in HIL's post-hoc)
"""SBL Step 0b: semantic-recollection licensing of the slept expression (Brain(expression_mode="hilsb:<g_fire>:<g_nofire>"),
brain/erm.py + Brain._hil_read + brain/recollection.py sb_read) on the held-out banked B* night-4 homes s206-s211. A thin
runner over brain/experiments/hil_0b.py: the same run_home (home copy, live battery path, Tap, A3 first-Brain rule,
controls), the same per-battery counts and the same bars (hil_0b's constants, reused verbatim by the prereg).

Arms (in this order, prereg): unset (the first Brain), damp:1.0, damp:0.0, off@site (C1-C3, each >= 18/20 rows);
hilsb:0.75:0.0 (PRIMARY: licence = B* fires OR the S_all top-1 candidate has S_all similarity >= SB_SIM and its own rho
>= SB_RHO, recollection.SB_BY_SIZE); the licence controls run as hilfix:0.75:0.0 on flags built by hil_0b.fix_flags from
the PRIMARY's own records (run_home licence_src=PRIMARY): qlic, permq0-2, report-only toldlic, permt0-2; report-only
hil:0.75:0.0 (B* alone, the gain over HIL on the same process; hilsbo, S_all alone, is NOT built: reported from the
PRIMARY's fire_sb only); frontier damp:0.25 / 0.5 / 0.75. 17 arms.

Reader (`read`): the registered ladder (HIL 0b's order): home set exactly s206-211 -> controls (VOID) -> engagement
(VOID: the PRIMARY fires on >= 30% of told rows pooled and on >= 1 told row of every home) -> KILL on any bar whose
inputs are defined -> UNDEFINED -> PASS (all) -> KILL (any) -> BETWEEN. KILL: K1 intrusions > 0.60 x INTACT, K2 K <
0.75, K3 ci within 1 of the best frontier point, K4 of qlic, K5 of the permq mean. PASS: guards P1 intrusions <= 0.30 x
INTACT, P2 fox told name <= 1/6 homes, P5 new empty <= 1, P6 never inventions <= INTACT + 1; evidence P3 K >= 0.88, P4
ci >= best frontier, qlic and permq mean + 3 each, P7 ci above the best frontier arm on >= 4/6 homes.
Reports (no gate): fires by kind (OR, B*, S_all parts); hil:0.75:0.0 ci on the same process; told-row content split by
the PRIMARY's fire, with qlic on the same rows (the carry-over check); per-home ci vs every reference.

`smoke` (plumbing check 2, dev home s200 only, before the six homes): unset then the PRIMARY on the full 20-row battery;
the live hilsb fires vs the offline sbulic flags of results/sb_reply_explore/s200.json (>= 19/20 required, the count is
reported; TF32 ~1e-3 can flip a threshold row) and the PRIMARY's content / intrusions beside the explore's sbulic. The
home jobs refuse to run unless --require-smoke names it and it is ok; `home --smoke` runs on dev homes only.

    python -m brain.experiments.sbl_0b home --home <.../bstarB_sN/trunk> [--out FILE] [--require-smoke SMOKE.json]
    python -m brain.experiments.sbl_0b smoke [--home <.../bstarB_s200/trunk>] [--out SMOKE.json]
    python -m brain.experiments.sbl_0b read [--glob ...] [--out PREFIX] [--label TEXT]
    python -m brain.experiments.sbl_0b commands      # the queue lines (smoke, then s206..s211, then read)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from brain.experiments import ermr_0b as R
from brain.experiments import hil_0b as H

ROOT = H.ROOT
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "sbl_0b")
DEFAULT_WORK = os.path.join(ROOT, "_scratch", "sbl", "work")   # on disk (/tmp is RAM)
HOME_GLOB = os.path.join(ROOT, "_scratch", "brainv2", "aws", "20261204-0*", "work", "bstarB_s{}", "trunk")
PREREG = "brain/research/2026-12-15-sbl-0b-prereg.md"

CONTROLS = H.CONTROLS                                  # unset, damp:1.0, damp:0.0, off@site
PRIMARY = "hilsb:0.75:0.0"                             # SBL: B* OR the S_all top-1 candidate's rho
HIL = H.PRIMARY                                        # report only: hil:0.75:0.0 (B* alone) on the same process
QLIC, PERMQ, TOLDLIC, PERMT, FIX = H.QLIC, H.PERMQ, H.TOLDLIC, H.PERMT, H.FIX   # built from the PRIMARY's records
FRONTIER = H.FRONTIER
ARMS = CONTROLS + (PRIMARY,) + FIX + (HIL,) + FRONTIER
SEEDS = H.SEEDS                                        # HELD-OUT for SBL: s206-211 (s200-205 chose the constants)
UNDEF = H.UNDEF
TOLD = H.TOLD
SMOKE_SEED = 200                                       # dev home of the plumbing smoke
SMOKE_ARMS = ("unset", PRIMARY)                        # unset first (the process's first Brain), as in every run
SMOKE_MIN = 19                                         # live fires = the explore's sbulic flags on >= 19/20 turns
EXPLORE = os.path.join(ROOT, "brain", "experiments", "results", "sb_reply_explore", "s{}.json")
EXPLORE_ARM = "sbulic:0.75:0.0"
# ---- bars: HIL 0b's, reused verbatim (prereg)
ENGAGE_TOLD, ENGAGE_HOME_TOLD, CTRL_MIN = H.ENGAGE_TOLD, H.ENGAGE_HOME_TOLD, H.CTRL_MIN
PASS_INTR, KILL_INTR, PASS_K, KILL_K = H.PASS_INTR, H.KILL_INTR, H.PASS_K, H.KILL_K
PASS_EMPTY, PASS_INVENT, MG = H.PASS_EMPTY, H.PASS_INVENT, H.MG


# ================================================================ scoring (pure; CPU-tested in brain/tests/test_sbl.py)
def fire_parts(erm_rows: list) -> dict:
    """The PRIMARY's fires by kind / group for the licence (OR) and its two parts (B*: fire_bstar, S_all: fire_sb)."""
    return {"or": H.fire_stats(erm_rows),
            "bstar": H.fire_stats([{**t, "fire": t.get("fire_bstar")} for t in erm_rows]),
            "sall": H.fire_stats([{**t, "fire": t.get("fire_sb")} for t in erm_rows])}


def home_metrics(h: dict, mark=None, invented=None) -> dict:
    """hil_0b.home_metrics with the PRIMARY = hilsb (fire agreement, fired-row split), plus the PRIMARY's fire parts and
    the B* agreement of the report hil arm with the PRIMARY's own B* part (same read, same process)."""
    out = H.home_metrics(h, mark, invented, primary=PRIMARY)
    p = h["arms"].get(PRIMARY, {}).get("erm")
    out["fire_parts"] = fire_parts(p) if p else None
    q = h["arms"].get(HIL, {}).get("erm")
    out["bstar_agree"] = [sum(bool(a.get("fire_bstar")) == bool(b.get("fire")) for a, b in zip(p, q)), len(p)] \
        if p and q else None
    return out


def ladder(per: list) -> tuple:
    """(verdict, lines): home set -> controls (VOID) -> engagement (VOID) -> KILL on any bar whose inputs are defined
    -> UNDEFINED -> PASS (all) -> KILL (any) -> BETWEEN (prereg; hil_0b.ladder's order and bars, PRIMARY = hilsb)."""
    lines = []
    seeds = sorted(p["seed"] for p in per)
    ok_set = tuple(seeds) == SEEDS
    lines.append(f"HOMES {'ok  ' if ok_set else 'FAIL'} {len(seeds)} homes {seeds} (needs exactly s206-211)")
    if not ok_set:
        return UNDEF, lines + [f"VERDICT {UNDEF} (home set; the bars are defined on s206-211 only)"]
    void = []
    for p in per:
        ok = R.controls_ok(p)
        lines.append(f"CTRL {'ok  ' if ok else 'FAIL'} s{p['seed']} C1 damp:1.0 = unset {p.get('ctrl_intact')}/"
                     f"{p['n_rows']}, C2 damp:0.0 = off@site {p.get('ctrl_a0')}/{p['n_rows']}, C3 unset = banked INTACT "
                     f"{p.get('ctrl_ref')}/{p['n_rows']} (each >= {CTRL_MIN})"
                     + (f"; stopped: {p['stopped']}" if p.get("stopped") else ""))
        if not ok:
            void.append(f"s{p['seed']}")
    if void:
        return "VOID", lines + [f"VERDICT VOID (controls failed on {', '.join(void)}; nothing read)"]
    eng, f, n, eh = H.engagement(per, PRIMARY)
    lines.append(f"ENGAGEMENT {'ok  ' if eng else 'FAIL' if eng is not None else 'undef'} {PRIMARY} licence (B* OR "
                 f"S_all) fires on told rows (H + rotating) {f}/{n} (needs >= {ENGAGE_TOLD:.0%}); homes with >= "
                 f"{ENGAGE_HOME_TOLD} told fire {eh}/{len(per)} (needs all)")
    if eng is None:
        return UNDEF, lines + [f"VERDICT {UNDEF} (the primary arm is missing on a home)"]
    if not eng:
        return "VOID", lines + ["VERDICT VOID (SBL not engaged: the licence did not fire on enough told rows, or on none "
                                "of a home's)"]
    pooled = H.pooled
    I_int, I_h = pooled(per, "INTACT", "intrusions"), pooled(per, PRIMARY, "intrusions")
    C_int, C_a0, C_h = pooled(per, "INTACT", "content"), pooled(per, "A0", "content"), pooled(per, PRIMARY, "content")
    K = None if None in (C_int, C_a0, C_h) or C_int - C_a0 <= 0 else (C_h - C_a0) / (C_int - C_a0)
    fox = sum(1 for p in per if p["arms"][PRIMARY]["fox_told"])
    ci = {a: pooled(per, a, "ci") for a in (PRIMARY, QLIC, TOLDLIC, HIL) + FRONTIER}
    pq, pt = H.perm_mean(per, PERMQ), H.perm_mean(per, PERMT)
    fr = {a: ci[a] for a in FRONTIER}
    best_a = max((a for a in FRONTIER if fr[a] is not None), key=lambda a: fr[a], default=None)
    best_part = fr[best_a] if best_a is not None else None
    best = best_part if all(v is not None for v in fr.values()) else None
    signs = None if best is None or ci[PRIMARY] is None else \
        sum(1 for p in per if p["arms"][PRIMARY]["ci"] > p["arms"][best_a]["ci"])
    empty = pooled(per, PRIMARY, "new_empty")
    inv_h, inv_i = pooled(per, PRIMARY, "invented_never"), pooled(per, "INTACT", "invented_never")
    lines.append(f"intrusions (open + greet, CEX matcher): {PRIMARY} {I_h} vs INTACT {I_int} "
                 f"(guard PASS <= {PASS_INTR} x = {R.fmt(None if I_int is None else PASS_INTR * I_int, 1)}, "
                 f"KILL > {KILL_INTR} x = {R.fmt(None if I_int is None else KILL_INTR * I_int, 1)})")
    lines.append(f"fox told name: {PRIMARY} on {fox}/6 homes (guard PASS <= {MG['fox']})")
    lines.append(f"K = (content - A0) / (INTACT - A0) = ({C_h} - {C_a0}) / ({C_int} - {C_a0}) = {R.fmt(K)} "
                 f"(PASS >= {PASS_K}, KILL < {KILL_K})")
    lines.append("content - intrusions: " + "  ".join(f"{a} {ci[a]}" for a in ci)
                 + f"  permq mean {R.fmt(pq, 2)}  permt mean (report) {R.fmt(pt, 2)}  | best frontier {best_a} {best} "
                   f"(PASS {PRIMARY} >= best, {QLIC} and permq mean + {MG['pass']} each; KILL within {MG['kill']} of "
                   f"any); {PRIMARY} above {best_a} on {signs}/6 homes (PASS >= {MG['homes']}); {TOLDLIC} and {HIL}: "
                   f"report only")
    lines.append(f"new empty replies {PRIMARY} {empty} (guard PASS <= {PASS_EMPTY}); invented on never rows {inv_h} vs "
                 f"INTACT {inv_i} (guard PASS <= INTACT + {PASS_INVENT})")
    kills = [("K1", None if None in (I_h, I_int) else I_h > KILL_INTR * I_int + 1e-9, f"intrusions > {KILL_INTR} x INTACT"),
             ("K2", None if K is None else K < KILL_K - 1e-9, f"K < {KILL_K}"),
             ("K3", None if None in (ci[PRIMARY], best_part) else ci[PRIMARY] - best_part <= MG["kill"],
              f"{PRIMARY} within {MG['kill']} of the best frontier point (dose only)"),
             ("K4", None if None in (ci[PRIMARY], ci[QLIC]) else ci[PRIMARY] - ci[QLIC] <= MG["kill"],
              f"{QLIC} within {MG['kill']} of {PRIMARY} (licensing every question does as well: '?' does the work)"),
             ("K5", None if None in (ci[PRIMARY], pq) else ci[PRIMARY] - pq <= MG["kill"] + 1e-9,
              f"permq mean within {MG['kill']} of {PRIMARY} (which questions the licence picks carries nothing)")]
    for nm, hit, txt in kills:
        lines.append(f"{nm} {'FIRES' if hit else 'undef' if hit is None else 'no   '} {txt}")
    fired = [nm for nm, hit, _ in kills if hit]
    need = {"intrusions hilsb": I_h, "intrusions INTACT": I_int, "K": K, "ci hilsb": ci[PRIMARY], "ci qlic": ci[QLIC],
            "ci permq mean": pq, "best frontier": best, "new empty": empty, "invented hilsb": inv_h,
            "invented INTACT": inv_i}
    miss = [k for k, v in need.items() if v is None]
    if fired:
        return "KILL", lines + [f"VERDICT KILL ({', '.join(fired)}, 6 homes)"
                                + (f"; undefined inputs: {', '.join(miss)}" if miss else "")]
    if miss:
        return UNDEF, lines + [f"VERDICT {UNDEF} (cannot compute: {', '.join(miss)})"]
    passes = [("P1", I_h <= PASS_INTR * I_int + 1e-9, f"guard: intrusions <= {PASS_INTR} x INTACT"),
              ("P2", fox <= MG["fox"], f"guard: fox told name on <= {MG['fox']}/6 homes"),
              ("P3", K >= PASS_K - 1e-9, f"K >= {PASS_K}"),
              ("P4", ci[PRIMARY] >= best + MG["pass"] and ci[PRIMARY] >= ci[QLIC] + MG["pass"]
               and ci[PRIMARY] >= pq + MG["pass"] - 1e-9,
               f"(content - intrusions) >= best frontier, {QLIC} and permq mean + {MG['pass']} each"),
              ("P5", empty <= PASS_EMPTY, f"guard: new empty replies <= {PASS_EMPTY}"),
              ("P6", inv_h <= inv_i + PASS_INVENT, f"guard: invented on never rows <= INTACT + {PASS_INVENT}"),
              ("P7", signs >= MG["homes"], f"{PRIMARY} ci above the best frontier arm on >= {MG['homes']}/6 homes")]
    for nm, ok, txt in passes:
        lines.append(f"{nm} {'ok  ' if ok else 'no  '} {txt}")
    if all(ok for _, ok, _ in passes):
        return "PASS", lines + ["VERDICT PASS (all seven, 6 held-out homes; evidence = P3, P4, P7; P1 P2 P5 P6 guards): "
                                "Step 1 next (the weekly gate, own prereg for any flip); a replication of a shape partly "
                                "visible on these homes, never confirmation beyond 0b"]
    return "BETWEEN", lines + [f"VERDICT BETWEEN (missing {', '.join(nm for nm, ok, _ in passes if not ok)}): not a PASS; "
                               "SBL is not carried forward without a new prereg on fresh seeds"]


def _fires(fs: dict) -> str:
    return " ".join(f"{g}:{v[0]}/{v[1]}" for g, v in sorted(fs["by_group"].items()))


def report_lines(per: list) -> list:
    L = ["== per home (content / intrusions / fox told / feelings told / new empty / invented never) =="]
    names = ("INTACT", "A0") + ARMS
    for p in per:
        L.append(f"s{p['seed']}  C1 {p['ctrl_intact']} C2 {p['ctrl_a0']} C3 {p['ctrl_ref']} (of {p['n_rows']}); report: "
                 f"damp:1.0=banked INTACT {p['d1_banked']}, damp:0.0=banked A0 {p['d0_banked_a0']} (open + greet "
                 f"{p['a0_open']}); B* agreement {HIL} fire vs {PRIMARY} fire_bstar {p.get('bstar_agree')}"
                 + (f"; STOPPED {p['stopped']}" if p.get("stopped") else ""))
        for a in names:
            m = p["arms"].get(a)
            if m:
                fs = p["fire"].get(a)
                fire = "" if fs is None else f" fire {_fires(fs)} fox:{int(bool(fs['fox_fire']))} g!=1:{fs['g_ne_1']}"
                L.append(f"  {a:17} {m['content']}/{m['n_content']} intr {m['intrusions']}/{m['n_open']} fox "
                         f"{int(m['fox_told'])} feel {int(m['feel_told'])} new_empty {m['new_empty']} invented "
                         f"{m['invented_never']}/{m['n_never']} rot {m['content_rot']}{fire}")
        fp = p.get("fire_parts")
        if fp:
            L.append(f"  {PRIMARY} fires by part: OR {_fires(fp['or'])} | B* {_fires(fp['bstar'])} | S_all "
                     f"{_fires(fp['sall'])}")
    L += ["", "== pooled =="]
    for a in names:
        if all(a in p["arms"] for p in per):
            L.append(f"  {a:17} content {H.pooled(per, a, 'content')} rotating {H.pooled(per, a, 'content_rot')} "
                     f"intrusions {H.pooled(per, a, 'intrusions')} fox homes "
                     f"{sum(1 for p in per if p['arms'][a]['fox_told'])} feelings told "
                     f"{sum(1 for p in per if p['arms'][a]['feel_told'])} ci {H.pooled(per, a, 'ci')}")
    L.append(f"  report: {HIL} (B* alone, same process) ci {H.pooled(per, HIL, 'ci')} vs {PRIMARY} ci "
             f"{H.pooled(per, PRIMARY, 'ci')}")
    L += ["", f"== fires by kind, pooled ({PRIMARY}: the licence OR and its parts; S_all alone = fire_sb, no own arm) =="]
    parts = [("OR", lambda p: p["fire_parts"]["or"]), ("B*", lambda p: p["fire_parts"]["bstar"]),
             ("S_all", lambda p: p["fire_parts"]["sall"]), (f"{HIL} B*", lambda p: p["fire"].get(HIL))]
    for name, get in parts:
        if all(p.get("fire_parts") for p in per) and all(get(p) for p in per):
            tot = {}
            for p in per:
                for g, v in get(p)["by_kind"].items():
                    t = tot.setdefault(g, [0, 0])
                    t[0] += v[0]
                    t[1] += v[1]
            L.append(f"  {name:22} " + " ".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(tot.items())))
    L += ["", "== per-home ci (content - intrusions), PRIMARY minus each reference (report; P7 uses the best pooled "
              "frontier arm) =="]
    for ref in FRONTIER + (QLIC, TOLDLIC, HIL):
        d = [p["arms"][PRIMARY]["ci"] - p["arms"][ref]["ci"] for p in per if PRIMARY in p["arms"] and ref in p["arms"]]
        if len(d) == len(per):
            L.append(f"  {PRIMARY} - {ref:17} {d}  (+ on {sum(x > 0 for x in d)}/{len(d)})")
    for name, arms in (("permq", PERMQ), ("permt", PERMT)):
        if all(a in p["arms"] for p in per for a in arms):
            d = [p["arms"][PRIMARY]["ci"] - sum(p["arms"][a]["ci"] for a in arms) / len(arms) for p in per]
            L.append(f"  {PRIMARY} - {name} mean      {[round(x, 2) for x in d]}  (+ on {sum(x > 0 for x in d)}/{len(d)})")
    L += ["", f"== told-row content split by the {PRIMARY} licence fire (report; fired rows: {PRIMARY} vs {QLIC} on the "
              "same rows = the carry-over check; above damp:0.0 = the slept terms; fetched = native recall, PRIMARY) =="]
    for p in per:
        fr = p.get("fired_rows")
        if fr:
            L.append(f"  s{p['seed']} " + "  ".join(f"{k}: " + " ".join(f"{a}={v}" for a, v in fr[k].items())
                                                  for k in ("fired", "silent")))
    return L


def cmd_read(a):
    files = sorted(glob.glob(a.glob))
    homes = [json.load(open(f)) for f in files]
    n_smoke = sum(1 for h in homes if h.get("smoke"))
    homes = [h for h in homes if not h.get("smoke")]
    print(f"homes: {len(homes)} ({', '.join('s' + str(h['seed']) for h in homes)}); smoke files skipped: {n_smoke}")
    if not homes:
        print(f"VERDICT {UNDEF} (no non-smoke home files match {a.glob})")
        return 2
    per = [home_metrics(h) for h in homes]
    v, lines = ladder(per)
    label = getattr(a, "label", None)
    head = f"SBL Step 0b read ({PREREG}), {len(homes)} homes" + (f" [{label}]" if label else "")
    txt = "\n".join([head, ""] + report_lines(per) + ["", "== gates =="] + lines)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out + ".txt", "w").write(txt + "\n")
        json.dump({"verdict": v, "files": files, "per_home": per, "label": label}, open(a.out + ".json", "w"), indent=1)
    return 0


# ================================================================ smoke (plumbing check 2)
def smoke_compare(live_erm: list, explore: dict) -> dict:
    """Live PRIMARY fires vs the explore's offline sbulic flags (same battery order, same texts)."""
    want = [int(x) for x in explore["explore"]["flags"]["sbulic"]]
    got = [int(bool(t.get("fire"))) for t in live_erm]
    ex_rows = explore["arms"][EXPLORE_ARM]["rows"]
    same_text = len(live_erm) == len(ex_rows) and all(t.get("you") == r["you"] for t, r in zip(live_erm, ex_rows))
    agree = sum(x == y for x, y in zip(got, want)) if len(got) == len(want) else 0
    return {"agree": agree, "n": len(want), "same_texts": same_text, "live": got, "explore": want,
            "differ": [i for i, (x, y) in enumerate(zip(got, want)) if x != y],
            "ok": same_text and len(got) == len(want) and agree >= SMOKE_MIN}


def resolve_home(seed: int) -> str:
    hs = sorted(glob.glob(HOME_GLOB.format(seed)))
    if len(hs) != 1:
        raise SystemExit(f"s{seed}: {len(hs)} homes match {HOME_GLOB.format(seed)} (need exactly 1)")
    return hs[0]


def _seed_of(home: str) -> int:
    from brain.experiments.erm_s0 import paths_for
    return int(json.load(open(paths_for(home)[0]))["seed"])


def cmd_smoke(a):
    home = a.home or resolve_home(SMOKE_SEED)
    seed = _seed_of(home)
    if seed != SMOKE_SEED:
        raise SystemExit(f"the smoke runs on dev home s{SMOKE_SEED} only, not s{seed}")
    explore = json.load(open(EXPLORE.format(seed)))
    cortex = H._load_cortex(a)
    meta = json.load(open(os.path.join(home, "meta.json")))
    assert meta.get("cortex_model") == cortex.model_name, \
        f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}"
    res = H.run_home(home, cortex, a.workdir, arms=SMOKE_ARMS, stop_early=False, licence_src=PRIMARY)
    res["smoke"] = True                                  # never read by `read`
    cmp_ = smoke_compare(res["arms"][PRIMARY]["erm"], explore)
    hm = H.home_metrics(res, primary=PRIMARY)
    em = H.home_metrics(explore)
    mine, theirs = hm["arms"][PRIMARY], em["arms"][EXPLORE_ARM]
    res["sbl_smoke"] = {**cmp_, "prereg": PREREG, "min": SMOKE_MIN,
                        "primary": {"content": mine["content"], "intrusions": mine["intrusions"]},
                        "explore_sbulic": {"content": theirs["content"], "intrusions": theirs["intrusions"]},
                        "fire_parts": fire_parts(res["arms"][PRIMARY]["erm"])}
    out = a.out or os.path.join(RESULTS, f"SMOKE_s{seed}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh)
    s = res["sbl_smoke"]
    print(f"s{seed} smoke: live {PRIMARY} fires = explore sbulic on {s['agree']}/{s['n']} turns (needs >= {SMOKE_MIN}; "
          f"rows differing {s['differ']}; same texts {s['same_texts']}); content / intrusions {PRIMARY} "
          f"{s['primary']['content']} / {s['primary']['intrusions']} vs explore sbulic {s['explore_sbulic']['content']} / "
          f"{s['explore_sbulic']['intrusions']}; {'OK' if s['ok'] else 'FAIL: stop the run'}  -> {out}", flush=True)
    return 0 if s["ok"] else 3


# ================================================================ the registered per-home run
def cmd_home(a):
    seed = _seed_of(a.home)
    if a.smoke:                                          # plumbing rows only; never on a held-out home
        if seed in SEEDS:
            raise SystemExit(f"--smoke reads S_all; s{seed} is held out {SEEDS}: use a dev home (e.g. s{SMOKE_SEED})")
    else:                                                # prereg: a smoke failure stops the run
        if not a.require_smoke:
            raise SystemExit(f"a registered home run needs --require-smoke <SMOKE_s{SMOKE_SEED}.json> (ok)")
        d = json.load(open(a.require_smoke))
        if not (d.get("sbl_smoke") or {}).get("ok"):
            raise SystemExit(f"{a.require_smoke}: the s{SMOKE_SEED} plumbing smoke is not ok; home not run")
    arms = tuple(a.arms.split(",")) if a.arms else ARMS
    if seed not in SEEDS and not a.smoke:
        raise SystemExit(f"s{seed} is not a registered SBL 0b home {SEEDS}")
    try:
        H.check_arms(arms, PRIMARY)
    except ValueError as e:
        raise SystemExit(str(e))
    cortex = H._load_cortex(a)
    meta = json.load(open(os.path.join(a.home, "meta.json")))
    assert meta.get("cortex_model") == cortex.model_name, \
        f"home cortex {meta.get('cortex_model')} != loaded {cortex.model_name}"
    res = H.run_home(a.home, cortex, a.workdir, arms=arms, smoke=a.smoke, licence_src=PRIMARY)
    res["sbl"] = {"prereg": PREREG, "primary": PRIMARY, "licence_src": PRIMARY, "arms": list(arms)}
    out = a.out or os.path.join(RESULTS, f"s{seed}{'_smoke' if a.smoke else ''}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh)
    print(f"wrote {out} ({res['seconds']}s)", flush=True)
    return 0


def commands() -> list:
    """The queue lines (GPU free; from the worktree): the s200 smoke, then s206..s211 each gated on it, then the read."""
    wt = ROOT
    py = "/home/dant123/Projects/sim/.venv/bin/python"
    tools = "/home/dant123/Projects/sim/tools"
    smoke = os.path.relpath(os.path.join(RESULTS, f"SMOKE_s{SMOKE_SEED}.json"), wt)
    rel = os.path.relpath(RESULTS, wt)
    out = [f"cd {wt}", f"bash {tools}/mem_ok.sh 14",
           f"bash {tools}/gpu_queue.sh add 'cd {wt} && bash {tools}/memcap.sh 14 -- {py} -u -m brain.experiments.sbl_0b "
           f"smoke --out {smoke}'"]
    for s in SEEDS:
        hs = sorted(glob.glob(HOME_GLOB.format(s)))
        home = os.path.relpath(hs[0], wt) if len(hs) == 1 else f"<home of s{s}: {len(hs)} matches>"
        out.append(f"bash {tools}/gpu_queue.sh add 'cd {wt} && bash {tools}/memcap.sh 14 -- {py} -u -m "
                   f"brain.experiments.sbl_0b home --home {home} --out {rel}/s{s}.json "
                   f"--require-smoke {smoke} --workdir {DEFAULT_WORK}'")
    out.append(f"{py} -m brain.experiments.sbl_0b read --glob '{rel}/s*.json' --out {rel}/READ")
    return out


def cmd_commands(a):
    print("\n".join(commands()))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("home", help="all registered arms on one held-out home -> JSON")
    h.add_argument("--home", required=True)
    h.add_argument("--out", default=None, help=f"default {RESULTS}/sNNN.json")
    h.add_argument("--model", default="1.5b")
    h.add_argument("--device", default="cuda")
    h.add_argument("--workdir", default=DEFAULT_WORK, help="where the home copy goes (on disk, not /tmp)")
    h.add_argument("--arms", default=None, help=f"comma list, default {','.join(ARMS)}")
    h.add_argument("--smoke", action="store_true", help="plumbing only: 5 battery rows per arm, never read; dev homes only")
    h.add_argument("--require-smoke", default=None, help="SMOKE json of `smoke` (required unless --smoke): refuse unless ok")
    s = sub.add_parser("smoke", help=f"plumbing check 2 on dev home s{SMOKE_SEED}: live fires vs the explore's sbulic")
    s.add_argument("--home", default=None, help=f"default the one match of {HOME_GLOB.format(SMOKE_SEED)}")
    s.add_argument("--out", default=None, help=f"default {RESULTS}/SMOKE_s{SMOKE_SEED}.json")
    s.add_argument("--model", default="1.5b")
    s.add_argument("--device", default="cuda")
    s.add_argument("--workdir", default=DEFAULT_WORK)
    r = sub.add_parser("read", help="the registered ladder over home JSONs")
    r.add_argument("--glob", default=os.path.join(RESULTS, "s*.json"))
    r.add_argument("--out", default=os.path.join(RESULTS, "READ"), help="prefix: writes <out>.txt and <out>.json")
    r.add_argument("--label", default=None)
    sub.add_parser("commands", help="print the queue lines")
    a = ap.parse_args(argv)
    return {"home": cmd_home, "smoke": cmd_smoke, "read": cmd_read, "commands": cmd_commands}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
