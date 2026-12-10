# Capability: Lifelong learning
# Record: brain/research/2026-12-09-silent-synapse-refill-step0-prereg.md (Result + exploratory addendum 12-10: forced gain
#   1 restores A' +1.34/+1.14 over X; the silent block recognises its content, AUC 1.0); prereg
#   brain/research/2026-12-10-recognition-gated-reinstatement-step0-prereg.md
# Expected-fail: recognition of verbatim re-tellings is shown; paraphrase is untested; forgetting is still the runner's hand
#   hold (no decay rule); a non-GO is a verdict on this METHOD (onset recognition + gain clamp), not on savings.
"""Recognition-gated reinstatement Step 0 (RGR): the SSR-2x2 pipeline (silent_blocks_step0) with three more night-5 arms
that sleep with Brain(block_recog="onset"):

  R  = T + recognition (A-script, the trunk's night-1 block released at gains 0)
  NR = N + recognition (E-script, the same block): recognition must NOT fire (E is not in block 1)
  FR = F + recognition (A-script, the norm-matched donor block): recognition must NOT fire (donor content is disjoint)

Everything else (plan, trunk days and nights 1-4, donor, G0, day-5 scripts, X and X0) is the SSR pipeline unchanged.
Two modes, set before any stage runs:
  dev  : seeds 7/8, arms R, NR, FR only, in a separate dir; X/X0/trunk reads come from the SSR run (exploratory).
  full : seeds 9/10 (registered), every arm (T X F N X0 R NR FR), FOIL_MIN = N_FOILS (the ab17 fix).
Usage: python -m brain.experiments.recog_blocks_step0 --mode dev|full <silent_blocks_step0 stage args...>
       python -m brain.experiments.recog_blocks_step0 --mode dev dev-init --dir D --src SSR_DIR
       python -m brain.experiments.recog_blocks_step0 --mode dev|full read --dir D [--src SSR_DIR]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys

from brain.experiments import silent_blocks_step0 as M
from brain.experiments import silent_step0 as S

SSR_ARMS = ("T", "X", "F", "N", "X0")
RGR_ARMS = ("R", "NR", "FR")
AS_SSR = {"R": "T", "NR": "N", "FR": "F"}   # the RGR arm read in the SSR arm's place by the lines
FULL_SEEDS, DEV_SEEDS = (9, 10), (7, 8)
REC_K = 0   # block 1 is the first block on every arm that holds it
# RGR lines (registered 12-10 before data; the SSR lines are read with R, NR, FR in place of T, N, F)
G6_TARGET = 0.5   # recognition fires on the re-telling: block-1 target on R >= 0.5, both seeds
K6_TARGET = 0.5   # recognition is not selective: target >= 0.5 on NR or FR, either seed
# REGISTERED primary lines (12-10, after the seed-7/8 dev read, before seeds 9/10): savings IN STEPS at the s=80 read
# (strict answers), harm at the end of the night (s=240). Counts are items of 8 (A1, A2) per seed.
S_ITEMS = 3    # S1-S3: strict A1 at s=80, R minus X / T / FR, >= 3 items
S_ENC = 2      # S1: r_enc(A1) at s=80, R minus X, >= 2
T1_ITEMS = 2   # T1 (secondary, transfer): strict A2 at s=80, R minus X, >= 2 items
KS_ITEMS = 1   # KS: strict A1 at s=80, R minus X, <= 1 item on both seeds = no savings
HARM = 1 / 8   # S5: Bp, C, D at s=240 not below X by more than 1/8; floor not above X by more than 1/8


def configure(mode: str):
    """Set the SSR runner's arm tables for this process (they are module globals read at call time)."""
    if mode not in ("dev", "full"):
        raise SystemExit("--mode dev|full")
    M.NIGHT_KW = {a: {"block_recog": "onset"} for a in RGR_ARMS}
    M.RELEASED_ARMS = ("T", "N", "R", "NR")
    M.REMOVED_ARMS = ("X", "X0")
    if mode == "dev":
        M.ARMS, M.A_ARMS, M.E_ARMS = RGR_ARMS, ("R", "FR"), ("NR",)
        M.KL_ARMS = ("R",)
        M.SEEDS = DEV_SEEDS
    else:
        M.ARMS = SSR_ARMS + RGR_ARMS
        M.A_ARMS, M.E_ARMS = ("T", "X", "F", "R", "FR"), ("N", "X0", "NR")
        M.KL_ARMS = ("T", "X", "R")
        M.SEEDS = FULL_SEEDS
        M.FOIL_MIN = S.N_FOILS


def _ssr_tables():
    M.ARMS, M.A_ARMS, M.E_ARMS = SSR_ARMS, ("T", "X", "F"), ("N", "X0")


# ---------------------------------------------------------------- dev setup (seeds 7/8, the SSR run's trunk)
def dev_init(d, src):
    """Copy what branch5 reads from the SSR run (plan, split, gate, trunk night-4 record and home, donor) into d."""
    os.makedirs(os.path.join(d, "homes"), exist_ok=True)
    for s in DEV_SEEDS:
        for f in (f"plan_{s}.json", f"split_{s}.json", f"donor_block_{s}.pt", f"night_trunk_{s}_4.json",
                  f"probe_trunk_{s}_1.json", f"night_donor_{s}_1.json"):
            shutil.copy2(os.path.join(src, f), os.path.join(d, f))
        h = os.path.join(d, "homes", f"trunk_{s}")
        if not os.path.exists(h):
            shutil.copytree(os.path.join(src, "homes", f"trunk_{s}"), h)
    shutil.copy2(os.path.join(src, "gate.json"), os.path.join(d, "gate.json"))
    print(f"dev-init: {d} from {src}")


# ---------------------------------------------------------------- RGR checks and lines
def rgr_checks(files, seed, problems):
    """VOID checks of the RGR arms (files: every key, RGR arms included)."""
    br = files[("branch5", "all", 5)]
    trunk_sha = (files[("night", "trunk", 1)].get("blocks_after") or [{}])[0].get("factor_sha")
    n_trunk = len(files[("night", "trunk", 4)].get("blocks_after") or [])
    donor_sha = files[("night", "donor", 1)].get("donor_export", {}).get("factor_sha")
    for a in RGR_ARMS:
        nt = files.get(("night", a, 5))
        if nt is None:
            problems.append(f"s{seed}: night {a} 5 missing")
            continue
        if nt.get("steps") != M.STEPS or nt.get("snap") != M.SNAP:
            problems.append(f"s{seed}: night {a} 5 ran {nt.get('steps')} steps (snap {nt.get('snap')})")
        if (nt.get("draws") or {}).get("observed") is not True:
            problems.append(f"s{seed}: night {a} 5 draws were reconstructed, not observed")
        bl = (br.get("arms", {}).get(a, {}).get("blocks") or [{}])
        lab = "donor" if a == "FR" else "night1"
        b0 = bl[0] if bl else {}
        if not (b0.get("label") == lab and b0.get("trainable") is True and b0.get("held") is False
                and b0.get("gain_min") == 0.0 and b0.get("gain_max") == 0.0 and len(bl) == n_trunk):
            problems.append(f"s{seed}: arm {a}'s block 1 is not the released {lab} block at gains 0")
        if (b0.get("factor_sha") == trunk_sha) != (a != "FR"):
            problems.append(f"s{seed}: arm {a}'s block 1 identity is wrong")
        if a == "FR":
            fa = br.get("arms", {}).get("FR", {})
            if not donor_sha or fa.get("donor_sha_file") != donor_sha or fa.get("donor_sha_recomputed") != donor_sha:
                problems.append(f"s{seed}: FR's donor block is not the exported donor block 1")
        rec = nt.get("block_recog")
        blk = (rec or {}).get("blocks") or []
        b1 = blk[REC_K] if blk else {}
        if not rec or b1.get("skipped") is not False or b1.get("label") != lab or b1.get("g_mean_before") != 0.0:
            problems.append(f"s{seed}: night {a} 5 has no engaged recognition record on block 1")
        elif any(not x.get("skipped") for x in blk[1:]):
            problems.append(f"s{seed}: night {a} 5 recognition touched a block other than block 1")
        t0 = (nt.get("trace") or [{}])[0]
        g = t0.get("g1") or {}
        tgt, gmin, gmax = b1.get("target"), g.get("min"), g.get("max")
        if t0.get("step") != 0 or tgt is None or gmin is None or gmax is None or abs(gmin - tgt) > 1e-3 or \
                abs(gmax - tgt) > 1e-3:
            problems.append(f"s{seed}: night {a} 5 did not start from g1 = the recognition target")
        # the per-file checks check_seed runs on the SSR arms: smoke, model, silent count, and every read complete
        if nt.get("n_silent") != 2 * M.SIZES["Ap"]:
            problems.append(f"s{seed}: night {a} 5 silent {nt.get('n_silent')}, want {2 * M.SIZES['Ap']}")
        plan = files[("plan", None, None)]
        split = files[("split", None, None)]
        sets_of = {"Ap": plan["Ap"], "Bp": plan["Bp"], "C": plan["C"], "D": plan["D"], "E": plan["E"],
                   "A1": split["A1"], "A2": split["A2"]}
        sets = ("A1", "A2", "D", "Bp", "C") + (("E",) if a == "NR" else ())
        for k in (("night", a, 5), ("probe", a, 5), ("probe", a, f"5s{M._snap()}")):
            f = files.get(k)
            if f is None:
                problems.append(f"s{seed}: {'_'.join(map(str, k))} missing")
                continue
            if f.get("smoke"):
                problems.append(f"s{seed}: smoke file {'_'.join(map(str, k))}")
            if "1.5b" not in str(f.get("model") or "").lower():
                problems.append(f"s{seed}: {'_'.join(map(str, k))} model {f.get('model')} is not the 1.5B cortex")
            if k[0] == "probe":
                if f.get("sleeps") != 5:
                    problems.append(f"s{seed}: read {a} {k[2]} is of a home that slept {f.get('sleeps')} nights")
                rows = f.get("rows") or []
                have = {(r["set"], r["item"]) for r in rows}
                want = {(st, i) for st in sets for i in sets_of[st]} | {("floor", i) for i in plan["floor"]}
                if have != want or any(r.get("logodds") is None for r in rows if r["set"] != "floor"):
                    problems.append(f"s{seed}: read {a} {k[2]} lacks an item (or its log-odds)")
    for a, ref in (("R", "T"), ("FR", "T"), ("NR", "N")):
        if ("night", ref, 5) not in files or ("night", a, 5) not in files:
            continue
        for key in ("list_hash", "draw_hash"):
            ha = files[("night", a, 5)].get("draws", {}).get(key)
            hr = files[("night", ref, 5)].get("draws", {}).get(key)
            if ha is None or ha != hr:
                problems.append(f"s{seed}: night-5 {key.replace('_', ' ')} of {a} differs from {ref}")


def _target(files, a):
    return ((files[("night", a, 5)].get("block_recog") or {}).get("blocks") or [{}])[REC_K].get("target")


def rgr_lines(files, seed) -> dict:
    """The SSR lines with R, NR, FR read in place of T, N, F; plus G6 / K6 (recognition fires / is not selective)."""
    mapped = dict(files)
    snap = f"5s{M._snap()}"
    for a, t in AS_SSR.items():
        for k in (("night", a, 5), ("probe", a, 5), ("probe", a, snap)):
            mapped[(k[0], t, k[2])] = files[k]
    saved = (M.ARMS, M.A_ARMS, M.E_ARMS)
    _ssr_tables()
    try:
        out = M.seed_lines(mapped, False)
    finally:
        M.ARMS, M.A_ARMS, M.E_ARMS = saved
    tg = {a: _target(files, a) for a in RGR_ARMS}
    out["go"]["G6"] = tg["R"] is not None and M._ge(tg["R"], G6_TARGET)
    out["kill"]["K6_seed"] = any(tg[a] is not None and M._ge(tg[a], K6_TARGET) for a in ("NR", "FR"))
    out["values"]["recog_target"] = tg
    out["values"]["recog_r_max"] = {a: ((files[("night", a, 5)].get("block_recog") or {}).get("blocks") or [{}])
                                    [REC_K].get("r_max") for a in RGR_ARMS}
    return out


def _strict(rows, st) -> int:
    return sum(1 for r in rows if r["set"] == st and r["ok"])


def registered_lines(files, seed) -> dict:
    """The REGISTERED lines (prereg 2026-12-10 RGR, section "Registered lines"): savings in steps at s=80, recognition
    specificity, content, selectivity, end-of-night harm, transfer; plus P, K1, K2 from the SSR lines."""
    snap = f"5s{M._snap()}"
    n1, n4 = M._rows(files, "trunk", 1), M._rows(files, "trunk", 4)
    enc = M._enc(n1)
    r80 = {a: M._rows(files, a, snap) for a in ("R", "X", "T", "FR")}
    r240 = {a: M._rows(files, a, 5) for a in ("R", "X")}
    a1 = {a: _strict(r80[a], "A1") for a in r80}
    a2 = {a: _strict(r80[a], "A2") for a in ("R", "X")}
    enc80 = {a: M.r_enc(r80[a], "A1", enc) for a in ("R", "X")}
    rt = {a: M.rates(r240[a]) for a in r240}
    tg = {a: _target(files, a) for a in RGR_ARMS}
    r1, r4 = M.rates(n1), M.rates(n4)
    harm = {st: M._ge(rt["R"][st], rt["X"][st] - HARM) for st in ("Bp", "C", "D")}
    harm["floor"] = M._le(rt["R"]["floor"], rt["X"]["floor"] + HARM)
    go = {"P": sum(1 for r in n4 if r["set"] == "Ap" and r["ok"]) <= M.P_MAX,
          "S1": a1["R"] - a1["X"] >= S_ITEMS and enc80["R"] - enc80["X"] >= S_ENC,
          "S2": a1["R"] - a1["T"] >= S_ITEMS,
          "S3": a1["R"] - a1["FR"] >= S_ITEMS,
          "S4": tg["R"] is not None and M._ge(tg["R"], G6_TARGET),
          "S5": all(harm.values())}
    kill = {"K1": M._le(r1["ApuBp"], r1["floor"] + M.K1_M), "K2": M._le(r4["C"], r4["floor"] + M.K2_M),
            "K6": any(tg[a] is not None and M._ge(tg[a], K6_TARGET) for a in ("NR", "FR")),
            "KS_seed": a1["R"] - a1["X"] <= KS_ITEMS}
    return {"go": go, "kill": kill, "T1": a2["R"] - a2["X"] >= T1_ITEMS,
            "values": {"strict_A1_s80": a1, "strict_A2_s80": a2, "r_enc_A1_s80": enc80, "target": tg,
                       "rates_s240": {a: {k: rt[a][k] for k in ("A1", "A2", "Bp", "C", "D", "floor")} for a in rt},
                       "harm": harm}}


def registered_verdict(L: dict, seeds) -> tuple:
    """VOID and STOP are decided upstream. KILL (K1, K2, K6 on either seed; KS on both), then GO (P, S1-S5 on both
    seeds; "GO+T" when T1 also holds on both), then OTHERWISE (report, no repeat)."""
    kills = {"K1": any(L[s]["kill"]["K1"] for s in seeds), "K2": any(L[s]["kill"]["K2"] for s in seeds),
             "K6": any(L[s]["kill"]["K6"] for s in seeds), "KS": all(L[s]["kill"]["KS_seed"] for s in seeds)}
    gos = {k: all(L[s]["go"][k] for s in seeds) for k in ("P", "S1", "S2", "S3", "S4", "S5")}
    t1 = all(L[s]["T1"] for s in seeds)
    if any(kills.values()):
        return "KILL", kills, gos, t1
    if all(gos.values()):
        return ("GO+T" if t1 else "GO"), kills, gos, t1
    return "OTHERWISE", kills, gos, t1


def rgr_verdict(L: dict, seeds) -> tuple:
    """(verdict, kills, gos). Precedence after VOID: KILL, GO, SAVINGS-ONLY, OTHERWISE (G0 STOP is checked upstream)."""
    g1_any = any(L[s]["go"]["G1"] for s in seeds)
    kills = {"K1": any(L[s]["kill"]["K1"] for s in seeds), "K2": any(L[s]["kill"]["K2"] for s in seeds),
             "K3": all(L[s]["kill"]["K3_seed"] for s in seeds),
             "K4": all(L[s]["kill"]["K4_seed"] for s in seeds) and g1_any,
             "K5": all(L[s]["kill"]["K5_seed"] for s in seeds) and g1_any,
             "K6": any(L[s]["kill"]["K6_seed"] for s in seeds)}
    gos = {k: all(L[s]["go"][k] for s in seeds) for k in ("P", "G1", "G2", "G3", "G4", "G5", "G6")}
    if any(kills.values()):
        return "KILL", kills, gos
    if all(gos.values()):
        return "GO", kills, gos
    if all(gos[k] for k in ("P", "G1", "G2", "G3", "G4", "G6")):
        return "SAVINGS-ONLY", kills, gos
    return "OTHERWISE", kills, gos


def _load_arm_files(d, seed, arms, files):
    snap = f"5s{M._snap()}"
    for a in arms:
        for k in (("night", a, 5), ("probe", a, 5), ("probe", a, snap)):
            p = M._path(d, *k[:2], seed, k[2])
            if os.path.exists(p):
                files[k] = M._load(p)
    p = M._path(d, "branch5", "all", seed, 5)
    if os.path.exists(p):
        files[("branch5", "all", 5)] = M._load(p)
    return files


def read_full(d) -> dict:
    """The registered read (seeds 9/10): every SSR check on the SSR arms, the RGR checks, then the RGR lines."""
    problems: list = []
    out = {"problems": problems, "mode": "full"}
    g = M._load(M._p(d, "gate.json")) if os.path.exists(M._p(d, "gate.json")) else None
    if g is None or any(str(s) not in g.get("seeds", {}) for s in FULL_SEEDS) or g.get("smoke"):
        problems.append("G0 not run on both seeds (or on smoke files)")
        out["verdict"] = "VOID"
        return out
    if g.get("verdict") == "STOP":
        out["verdict"] = "STOP"
        return out
    _ssr_tables()
    M.SEEDS = FULL_SEEDS
    per = {}
    for s in FULL_SEEDS:
        f = M.check_seed(d, s, False, problems)
        if f is not None:
            per[s] = _load_arm_files(d, s, RGR_ARMS, f)
            rgr_checks(per[s], s, problems)
    if len(per) == len(FULL_SEEDS):   # the gate recomputed from the reads must agree with gate.json (as the SSR reader)
        for s in FULL_SEEDS:
            again = M.gate_seed({"rows": M._rows(per[s], "trunk", 1)}, {"rows": M._rows(per[s], "trunk", 4)},
                                per[s][("probe", "oracle", 4)])["pass"]
            if g["seeds"][str(s)]["pass"] != again:
                problems.append(f"s{s}: gate.json disagrees with G0 recomputed from the reads")
    if problems or len(per) != len(FULL_SEEDS):
        out["verdict"] = "VOID"
        return out
    try:
        L = {s: rgr_lines(per[s], s) for s in FULL_SEEDS}
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as ex:
        problems.append(f"the lines could not be computed: {ex!r}")
        out["verdict"] = "VOID"
        return out
    try:
        reg = {s: registered_lines(per[s], s) for s in FULL_SEEDS}
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as ex:
        problems.append(f"the registered lines could not be computed: {ex!r}")
        out["verdict"] = "VOID"
        return out
    v, kills, gos, t1 = registered_verdict(reg, FULL_SEEDS)
    out.update(verdict=v, kills=kills, gos=gos, T1=t1, registered=reg)
    # report only: the SSR lines with R, NR, FR in place of T, N, F (s=240), and T's own SSR lines (no jump)
    out["seeds"] = L
    out["report_ssr_mapped"] = dict(zip(("verdict", "kills", "gos"), rgr_verdict(L, FULL_SEEDS)))
    out["ssr_T_report"] = {s: M.seed_lines(per[s], False)["values"] for s in FULL_SEEDS}
    return out


def read_dev(d, src) -> dict:
    """EXPLORATORY dev read (seeds 7/8): the SSR run's files (ab17's missing C log-odds dropped, as in its post-hoc read)
    with the dev dir's R, NR, FR, and the day-5 reproduction checked against the SSR branch record."""
    problems: list = []
    out = {"problems": problems, "mode": "dev (exploratory, not registered)"}
    _ssr_tables()
    M.SEEDS = DEV_SEEDS
    L, repro = {}, {}
    for s in DEV_SEEDS:
        mine: list = []
        f = M.check_seed(src, s, False, mine)
        problems.extend(p for p in mine if "lacks an item" not in p)
        f = _load_arm_files(d, s, RGR_ARMS, f)   # branch5 now the dev one (R, NR, FR)
        ssr_br = M._load(M._path(src, "branch5", "all", s, 5))
        dev_br = f[("branch5", "all", 5)]
        repro[s] = {"a5_night_list": dev_br["arms"]["R"]["night_list_hash"] == ssr_br["arms"]["T"]["night_list_hash"],
                    "e5_night_list": dev_br["arms"]["NR"]["night_list_hash"] == ssr_br["arms"]["N"]["night_list_hash"],
                    "dose": [dev_br["scripts"][k]["a2_keyword_episodes"] for k in ("A", "E")]
                    == [ssr_br["scripts"][k]["a2_keyword_episodes"] for k in ("A", "E")]}
        ssr_files = dict(f)
        for k in (("night", "T", 5), ("night", "N", 5)):
            ssr_files[k] = M._load(M._path(src, *k[:2], s, k[2]))
        mine = []
        rgr_checks(ssr_files, s, mine)
        # seed 7's plan holds the foil-less ab17 in set C (the SSR defect): drop only those lines, as the SSR post-hoc read
        problems.extend(p for p in mine if not ("lacks an item" in p and s == 7))
        orig = M._lo

        def _lo(rows, st, orig=orig):
            if st == "C":
                rows = [r for r in rows if not (r["set"] == "C" and r.get("logodds") is None)]
            return orig(rows, st)
        M._lo = _lo
        try:
            L[s] = rgr_lines(f, s)
        finally:
            M._lo = orig
    out["day5_reproduced"] = repro
    out["seeds"] = L
    v, kills, gos = rgr_verdict(L, DEV_SEEDS)
    out.update(verdict=v, kills=kills, gos=gos)
    devfiles = {}
    for s in DEV_SEEDS:   # the registered lines on the dev data (T from the SSR run)
        f = _load_arm_files(d, s, RGR_ARMS, M.check_seed(src, s, False, []))
        devfiles[s] = registered_lines(f, s)
    rv, rk, rg, rt1 = registered_verdict(devfiles, DEV_SEEDS)
    out["registered_lines_on_dev"] = {"verdict": rv, "kills": rk, "gos": rg, "T1": rt1, "seeds": devfiles}
    return out


def _print(o):
    print(f"RGR Step 0 [{o.get('mode')}] verdict: {o.get('verdict')}")
    reg = o.get("registered") or (o.get("registered_lines_on_dev") or {}).get("seeds")
    if reg:
        rv = o.get("registered_lines_on_dev") or o
        print(f"  registered lines: verdict {rv.get('verdict')} kills {rv.get('kills')} gos {rv.get('gos')} T1 {rv.get('T1')}")
        for s, v in reg.items():
            print(f"   s{s}: {json.dumps(v['values'], default=str)}")
    if "report_ssr_mapped" in o:
        print("  report (SSR lines, R/NR/FR for T/N/F, s=240):", o["report_ssr_mapped"])
    for p in o.get("problems", []):
        print("  VOID:", p)
    if "day5_reproduced" in o:
        print("  day-5 reproduced:", o["day5_reproduced"])
    if o.get("kills"):
        print("  kills:", o["kills"], "\n  gos:", o["gos"])
    for s, v in (o.get("seeds") or {}).items():
        vals = v["values"]
        print(f"  s{s}: go {v['go']} kill {v['kill']}")
        print(f"    recog target {vals['recog_target']} r_max {vals['recog_r_max']}")
        print(f"    R-X A1 {vals['T_minus_X_A1']:.3f} ({vals['n_dA1_pos']}/8 pos, r_enc {vals['r_enc_A1_T']} vs "
              f"{vals['r_enc_A1_X']}), R-FR {vals['T_minus_F_A1']:.3f}, inter A1 {vals['interaction_A1']:.3f}, "
              f"mean dA2 {vals['mean_dA2']:.3f}, inter A2 {vals['interaction_A2']:.3f}")
        print(f"    g1 R/NR {vals['g1_mean_T']} / {vals['g1_mean_N']}, KL R/X {vals['kl_T']} / {vals['kl_X']}, "
              f"D R/X {vals['D_T']} / {vals['D_X']}, floor R/X {vals['floor_T']} / {vals['floor_X']}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--mode", required=True)
    a, rest = ap.parse_known_args(argv)
    configure(a.mode)
    if rest and rest[0] in ("dev-init", "read"):
        bp = argparse.ArgumentParser()
        bp.add_argument("stage")
        bp.add_argument("--dir", required=True)
        bp.add_argument("--src", default=None)
        b = bp.parse_args(rest)
        if b.stage == "dev-init":
            if a.mode != "dev" or not b.src:
                raise SystemExit("dev-init: --mode dev --src SSR_DIR")
            return dev_init(b.dir, b.src)
        o = read_dev(b.dir, b.src) if a.mode == "dev" else read_full(b.dir)
        M._dump(M._p(b.dir, f"rgr_read_{a.mode}.json"), json.loads(json.dumps(o, default=str)))
        _print(o)
        return o
    return M.main(rest)


if __name__ == "__main__":
    main()
